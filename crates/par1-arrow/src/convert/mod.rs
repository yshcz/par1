//! Zero-copy conversion from `par1-ir` batches into Arrow `RecordBatch`es and
//! arrays.
//!
//! Because [`IrBatch`] and [`IrColumn`] enforce their payload invariants on
//! construction (offset monotonicity and bounds, UTF-8 validity, byte-view
//! bounds and inline tails, list-view spans, and in-range dictionary keys), conversion transfers owned
//! [`RawBuf`] backing storage straight into Arrow's unchecked array builders
//! after checking Arrow type compatibility and field nullability.
//!
//! Per-column converter state lives in `state`:
//! - [`ArrowBatchConverter`] / [`ArrowColumnConverter`]: drive conversion along
//!   a precomputed schema plan (`MAX_TYPE_DEPTH`-bounded for nested types).
//! - `SharedBufCache`: caches the `RawBuf -> arrow_buffer::Buffer` wrapper
//!   across consecutive batches slicing the same backing page, avoiding
//!   repeated wrapper allocation and ABA reuse.
//! - `DictionaryCache`: retains converted Arrow dictionary values keyed by
//!   monotonic dictionary identity without pinning the native column body.

use std::sync::Arc;

use arrow_array::types::*;
use arrow_array::{
    Array, ArrayRef, BooleanArray, DictionaryArray, FixedSizeBinaryArray, FixedSizeListArray,
    GenericByteArray, GenericByteViewArray, GenericListArray, GenericListViewArray, MapArray,
    NullArray, OffsetSizeTrait, PrimitiveArray, RecordBatch, RecordBatchOptions, StructArray,
};
use arrow_buffer::{
    ArrowNativeType, BooleanBuffer, Buffer, IntervalDayTime, IntervalMonthDayNano, NullBuffer,
    OffsetBuffer, ScalarBuffer, i256,
};
use arrow_schema::{
    ArrowError, DataType as A, FieldRef, Fields, IntervalUnit, SchemaRef, TimeUnit,
};
use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::column::{DayTime, Int256, MonthDayNano, Scalar};
use par1_ir::offset::Offset;
use par1_ir::offset::{ListViewRanges, Offsets};
use par1_ir::values::{DictKeys, Dictionary};
use par1_ir::{IrBatch, IrColumn, IrData, Validity};

use crate::schema::depth::{MAX_TYPE_DEPTH, next_depth};
pub use crate::schema::native_schema::{field_to_arrow, schema_to_arrow, type_to_arrow};

mod state;
use state::DictionaryCache;
pub use state::{
    ArrowBatchConverter, ArrowColumnConverter, bitmap_to_boolean_array, bitmap_to_boolean_buffer,
    boolean_array_to_bitmap, boolean_buffer_to_bitmap,
};

fn arrow_error(error: ArrowError) -> ParquetError {
    ParquetError::general(error.to_string())
}

fn invalid() -> ParquetError {
    ParquetError::general("IR column storage does not match the Arrow type")
}

#[inline]
fn raw_shared(values: RawBuf) -> Buffer {
    let bytes = values
        .as_bytes_if_bytes()
        .unwrap_or_else(|| bytes::Bytes::from_owner(values));
    Buffer::from(bytes)
}

/// One-entry per-column cache for `RawBuf -> arrow_buffer::Buffer` wrappers
/// across consecutive batches sharing a backing page allocation.
///
/// Retaining the cached `Buffer` keeps `[base_ptr .. base_ptr + base_len)`
/// alive at that exact address, preventing ABA reuse while cached, and
/// overwriting the single entry on page transition releases the previous page
/// immediately.
#[derive(Debug, Default)]
struct SharedBufCache {
    entry: Option<(usize, usize, Buffer)>,
}

impl SharedBufCache {
    #[inline]
    fn get_or_insert(&mut self, values: RawBuf) -> Buffer {
        let slice = values.as_bytes();
        let len = slice.len();
        if len == 0 {
            return Buffer::from_vec(Vec::<u8>::new());
        }
        let ptr = slice.as_ptr() as usize;
        if let Some((base_ptr, base_len, cached)) = &self.entry
            && let Some(rel) = ptr.checked_sub(*base_ptr)
            && rel.checked_add(len).is_some_and(|end| end <= *base_len)
        {
            return if rel == 0 && len == *base_len {
                cached.clone()
            } else {
                cached.slice_with_length(rel, len)
            };
        }
        if let Some(owner_bytes) = values.owner_bytes_if_bytes() {
            let owner_ptr = owner_bytes.as_ptr() as usize;
            let owner_len = owner_bytes.len();
            if let Some(rel) = ptr.checked_sub(owner_ptr)
                && rel.checked_add(len).is_some_and(|end| end <= owner_len)
            {
                let owner_buf = Buffer::from(owner_bytes);
                let out = if rel == 0 && len == owner_len {
                    owner_buf.clone()
                } else {
                    owner_buf.slice_with_length(rel, len)
                };
                self.entry = Some((owner_ptr, owner_len, owner_buf));
                return out;
            }
        }
        let buf = raw_shared(values);
        self.entry = Some((buf.as_ptr() as usize, buf.len(), buf.clone()));
        buf
    }
}

#[inline]
fn raw_shared_cached(values: RawBuf, buf_cache: Option<&mut SharedBufCache>) -> Buffer {
    match buf_cache {
        Some(cache) => cache.get_or_insert(values),
        None => raw_shared(values),
    }
}

#[inline]
fn raw_buffer_cached<T: ArrowNativeType + Scalar>(
    values: RawBuf,
    buf_cache: Option<&mut SharedBufCache>,
) -> Buffer {
    match values.try_into_vec::<T>() {
        Ok(vec) => Buffer::from_vec(vec),
        Err(raw) => raw_shared_cached(raw, buf_cache),
    }
}

#[inline]
fn raw_scalar_cached<T: ArrowNativeType + Scalar>(
    values: RawBuf,
    offset: usize,
    len: usize,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ScalarBuffer<T>> {
    if offset == 0 && len.checked_mul(size_of::<T>()) == Some(values.len()) {
        match values.try_into_vec::<T>() {
            Ok(vec) => Ok(ScalarBuffer::from(vec)),
            Err(raw) => scalar_from_buffer(raw_shared_cached(raw, buf_cache), 0, len),
        }
    } else {
        scalar_from_buffer(raw_buffer_cached::<T>(values, buf_cache), offset, len)
    }
}

#[inline]
fn typed_scalar_cached<T: ArrowNativeType + Scalar>(
    values: IrBuf<T>,
    offset: usize,
    len: usize,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ScalarBuffer<T>> {
    raw_scalar_cached(values.into_raw(), offset, len, buf_cache)
}

#[inline]
fn scalar_from_buffer<T: ArrowNativeType>(
    values: Buffer,
    offset: usize,
    len: usize,
) -> Result<ScalarBuffer<T>> {
    if offset
        .checked_add(len)
        .is_none_or(|end| end > values.len() / size_of::<T>())
    {
        return Err(invalid());
    }
    if !values.as_ptr().cast::<T>().is_aligned() {
        if len == 0 {
            // Zero-length fixed buffers need not have a pointer aligned for T.
            return Ok(ScalarBuffer::from(Vec::new()));
        }
        return Err(invalid());
    }
    Ok(ScalarBuffer::new(values, offset, len))
}

#[inline]
fn apply_window(
    offset: usize,
    len: usize,
    nulls: Option<Validity>,
    win: Option<(usize, usize)>,
) -> Result<(usize, usize, Option<Validity>)> {
    let Some((rel_off, rel_len)) = win else {
        return Ok((offset, len, nulls));
    };
    if rel_off.checked_add(rel_len).is_none_or(|end| end > len) {
        return Err(invalid());
    }
    let nulls = match nulls {
        Some(v) => v.into_slice_lazy(rel_off, rel_len).map_err(|_| invalid())?,
        None => None,
    };
    Ok((offset + rel_off, rel_len, nulls))
}

#[inline]
fn validity(nulls: Validity, buf_cache: Option<&mut SharedBufCache>) -> NullBuffer {
    let (bits, offset, len, count) = nulls.into_parts();
    let bits = BooleanBuffer::new(raw_buffer_cached::<u8>(bits, buf_cache), offset, len);
    if let Some(count) = count {
        debug_assert_eq!(len - bits.count_set_bits(), count.get());
        // SAFETY: `Validity` maintains an exact cached null count and clears it
        // whenever sliced lazily without recounting.
        unsafe { NullBuffer::new_unchecked(bits, count.get()) }
    } else {
        NullBuffer::new(bits)
    }
}

fn offsets_buffer<O: OffsetSizeTrait + Offset + Scalar>(
    offsets: Offsets<O>,
    nulls: Option<Validity>,
    win: Option<(usize, usize)>,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<(OffsetBuffer<O>, Option<NullBuffer>)> {
    let (buf, offset, len) = offsets.into_parts();
    let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
    let values = typed_scalar_cached(
        buf,
        offset,
        len.checked_add(1).ok_or_else(invalid)?,
        buf_cache,
    )?;
    debug_assert!(values[0] >= O::default() && values.windows(2).all(|w| w[0] <= w[1]));
    // SAFETY: `Offsets<O>` seals a non-empty window of non-negative,
    // monotonically non-decreasing offsets, preserved under any subwindow.
    let offsets = unsafe { OffsetBuffer::new_unchecked(values) };
    Ok((offsets, nulls.map(|n| validity(n, None))))
}

#[inline]
fn primitive_unchecked_type<T: ArrowPrimitiveType>(
    values: ScalarBuffer<T::Native>,
    len: usize,
    nulls: Option<NullBuffer>,
) -> PrimitiveArray<T> {
    debug_assert_eq!(values.len(), len);
    debug_assert!(nulls.as_ref().is_none_or(|n| n.len() == len));
    let _ = len;
    // SAFETY: `values` was windowed to `len` aligned elements and `nulls` (when
    // present) came from the same validated column window of length `len`.
    unsafe { PrimitiveArray::<T>::new_unchecked(values, nulls) }
}

fn byte_array<T: ByteArrayType>(
    offsets: Offsets<T::Offset>,
    values: RawBuf,
    nulls: Option<Validity>,
    win: Option<(usize, usize)>,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef>
where
    T::Offset: Offset + Scalar,
{
    let (offsets, nulls) = offsets_buffer(offsets, nulls, win, None)?;
    let values = raw_buffer_cached::<u8>(values, buf_cache);
    debug_assert!(
        GenericByteArray::<T>::try_new(offsets.clone(), values.clone(), nulls.clone()).is_ok()
    );
    // SAFETY: callers only pair `Utf8Values` with UTF-8 Arrow byte array types
    // and `BinaryValues` with binary Arrow byte array types. Both types
    // guarantee monotonic in-bounds offsets and valid UTF-8 on every element span.
    Ok(Arc::new(unsafe {
        GenericByteArray::<T>::new_unchecked(offsets, values, nulls)
    }))
}

fn view_array<T: ByteViewType>(
    views: IrBuf<u128>,
    buffers: Box<[RawBuf]>,
    offset: usize,
    len: usize,
    nulls: Option<Validity>,
    win: Option<(usize, usize)>,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef> {
    let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
    let views = typed_scalar_cached(views, offset, len, None)?;
    let buffers: Arc<[Buffer]> = match buf_cache {
        Some(cache) => {
            let mut out = Vec::with_capacity(buffers.len());
            for b in buffers {
                out.push(raw_buffer_cached::<u8>(b, Some(cache)));
            }
            Arc::from(out)
        }
        None => buffers
            .into_iter()
            .map(|b| raw_buffer_cached::<u8>(b, None))
            .collect(),
    };
    let nulls = nulls.map(|n| validity(n, None));
    debug_assert!(
        GenericByteViewArray::<T>::try_new(views.clone(), Arc::clone(&buffers), nulls.clone())
            .is_ok()
    );
    // SAFETY: callers only pair `Utf8Views` with `StringViewType` and
    // `BinaryViews` with `BinaryViewType`. Both types guarantee view
    // lengths, inline zero-padding, prefix bytes, buffer bounds, and UTF-8.
    Ok(Arc::new(unsafe {
        GenericByteViewArray::<T>::new_unchecked(views, buffers, nulls)
    }))
}

fn build_list<O: OffsetSizeTrait + Offset + Scalar>(
    field: &FieldRef,
    offsets: Offsets<O>,
    values: ArrayRef,
    nulls: Option<Validity>,
    win: Option<(usize, usize)>,
) -> Result<ArrayRef> {
    let (offsets, nulls) = offsets_buffer(offsets, nulls, win, None)?;
    let array = if (field.is_nullable() || values.logical_null_count() == 0)
        && values.data_type() == field.data_type()
    {
        debug_assert!(
            GenericListArray::<O>::try_new(
                Arc::clone(field),
                offsets.clone(),
                Arc::clone(&values),
                nulls.clone(),
            )
            .is_ok()
        );
        // SAFETY: `IrData::List`/`LargeList` guarantees monotonic offsets
        // bounded by `values.len()`, matching validity length, and the guard
        // above confirms element type equality and required-field nullability.
        unsafe { GenericListArray::<O>::new_unchecked(Arc::clone(field), offsets, values, nulls) }
    } else {
        GenericListArray::<O>::try_new(Arc::clone(field), offsets, values, nulls)
            .map_err(arrow_error)?
    };
    Ok(Arc::new(array))
}

fn build_list_view<O: OffsetSizeTrait + Offset + Scalar>(
    field: &FieldRef,
    ranges: ListViewRanges<O>,
    values: ArrayRef,
    nulls: Option<Validity>,
    win: Option<(usize, usize)>,
) -> Result<ArrayRef> {
    let (raw_off, raw_size, offset, len, _child_len) = ranges.into_parts();
    let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
    let offsets = typed_scalar_cached(raw_off, offset, len, None)?;
    let sizes = typed_scalar_cached(raw_size, offset, len, None)?;
    let nulls = nulls.map(|n| validity(n, None));
    let array = if (field.is_nullable() || values.logical_null_count() == 0)
        && values.data_type() == field.data_type()
    {
        debug_assert!(
            GenericListViewArray::<O>::try_new(
                Arc::clone(field),
                offsets.clone(),
                sizes.clone(),
                Arc::clone(&values),
                nulls.clone(),
            )
            .is_ok()
        );
        // SAFETY: `ListViewRanges<O>` guarantees non-negative offset/size pairs
        // staying within `values.len()`, matching validity length, and the guard
        // above confirms element type equality and required-field nullability.
        unsafe {
            GenericListViewArray::<O>::new_unchecked(
                Arc::clone(field),
                offsets,
                sizes,
                values,
                nulls,
            )
        }
    } else {
        GenericListViewArray::<O>::try_new(Arc::clone(field), offsets, sizes, values, nulls)
            .map_err(arrow_error)?
    };
    Ok(Arc::new(array))
}

fn build_fixed_size_list(
    field: &FieldRef,
    size: i32,
    child: ArrayRef,
    nulls: Option<NullBuffer>,
    len: usize,
) -> Result<ArrayRef> {
    let array = if (field.is_nullable() || child.logical_null_count() == 0)
        && child.data_type() == field.data_type()
    {
        debug_assert!(
            FixedSizeListArray::try_new_with_length(
                Arc::clone(field),
                size,
                Arc::clone(&child),
                nulls.clone(),
                len,
            )
            .is_ok()
        );
        // SAFETY: `child` was windowed to `len * size` validated elements,
        // `nulls` (when present) has length `len`, and the guard above confirms
        // element type equality and required-field nullability.
        unsafe { FixedSizeListArray::new_unchecked(Arc::clone(field), size, child, nulls, len) }
    } else {
        FixedSizeListArray::try_new_with_length(Arc::clone(field), size, child, nulls, len)
            .map_err(arrow_error)?
    };
    Ok(Arc::new(array))
}

fn build_struct(
    fields: &Fields,
    children: Vec<ArrayRef>,
    nulls: Option<NullBuffer>,
    len: usize,
) -> Result<StructArray> {
    if fields.len() == children.len()
        && fields.iter().zip(&children).all(|(field, child)| {
            child.len() == len
                && child.data_type() == field.data_type()
                && (field.is_nullable() || child.logical_null_count() == 0)
        })
    {
        debug_assert!(
            StructArray::try_new_with_length(fields.clone(), children.clone(), nulls.clone(), len)
                .is_ok()
        );
        // SAFETY: every child has length `len`, matches its declared field type,
        // `nulls` (when present) has length `len`, and required fields have no
        // logical nulls.
        Ok(unsafe { StructArray::new_unchecked_with_length(fields.clone(), children, nulls, len) })
    } else {
        StructArray::try_new_with_length(fields.clone(), children, nulls, len).map_err(arrow_error)
    }
}

fn build_map(
    field: &FieldRef,
    sorted: bool,
    offsets: OffsetBuffer<i32>,
    entries: StructArray,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef> {
    let array = if !field.is_nullable()
        && entries.null_count() == 0
        && entries.data_type() == field.data_type()
        && entries.fields().len() == 2
        && !entries.fields()[0].is_nullable()
    {
        debug_assert!(
            MapArray::try_new(
                Arc::clone(field),
                offsets.clone(),
                entries.clone(),
                nulls.clone(),
                sorted,
            )
            .is_ok()
        );
        // SAFETY: offsets come from a validated 32-bit `List` column bounded by
        // `entries.len()`, and the guard above confirms non-null entries, a
        // 2-field entry struct matching `field`, and a non-nullable key field.
        unsafe { MapArray::new_unchecked(Arc::clone(field), offsets, entries, nulls, sorted) }
    } else {
        MapArray::try_new(Arc::clone(field), offsets, entries, nulls, sorted)
            .map_err(arrow_error)?
    };
    Ok(Arc::new(array))
}

fn dictionary(
    leaf: Dictionary,
    key_type: &A,
    val_type: &A,
    remaining: usize,
    win: Option<(usize, usize)>,
    cache: &mut DictionaryCache,
) -> Result<ArrayRef> {
    let (keys, dict_values, offset, len, key_nulls) = leaf.into_parts();
    let (offset, len, key_nulls) = apply_window(offset, len, key_nulls, win)?;
    let values = cache.values(&dict_values, val_type, remaining)?;
    let nulls = key_nulls.map(|n| validity(n, None));
    macro_rules! dict {
        ($k:ty, $v:expr) => {{
            let keys = primitive_unchecked_type::<$k>(
                typed_scalar_cached($v, offset, len, None)?,
                len,
                nulls,
            );
            debug_assert!(
                DictionaryArray::<$k>::try_new(keys.clone(), Arc::clone(&values)).is_ok()
            );
            // SAFETY: `Dictionary` seals that every non-null key within
            // `offset..offset + len` indexes `0..dict_values.len() == values.len()`.
            Ok(Arc::new(unsafe {
                DictionaryArray::<$k>::new_unchecked(keys, values)
            }))
        }};
    }
    match (key_type, keys) {
        (A::Int8, DictKeys::I8(v)) => dict!(Int8Type, v),
        (A::Int16, DictKeys::I16(v)) => dict!(Int16Type, v),
        (A::Int32, DictKeys::I32(v)) => dict!(Int32Type, v),
        (A::Int64, DictKeys::I64(v)) => dict!(Int64Type, v),
        (A::UInt8, DictKeys::U8(v)) => dict!(UInt8Type, v),
        (A::UInt16, DictKeys::U16(v)) => dict!(UInt16Type, v),
        (A::UInt32, DictKeys::U32(v)) => dict!(UInt32Type, v),
        (A::UInt64, DictKeys::U64(v)) => dict!(UInt64Type, v),
        _ => Err(invalid()),
    }
}

fn decimal256_buffer(raw: RawBuf, buf_cache: Option<&mut SharedBufCache>) -> Buffer {
    // Both layouts are repr(C), with an unsigned low limb followed by a signed
    // high limb. Zero copy without retyping the allocation.
    const {
        assert!(size_of::<Int256>() == size_of::<i256>());
        assert!(align_of::<Int256>() == align_of::<i256>());
        assert!(std::mem::offset_of!(Int256, low) == 0);
        assert!(std::mem::offset_of!(Int256, high) == size_of::<u128>());
    }
    raw_shared_cached(raw, buf_cache)
}

fn day_time_buffer(raw: RawBuf, buf_cache: Option<&mut SharedBufCache>) -> Buffer {
    const {
        assert!(size_of::<DayTime>() == size_of::<IntervalDayTime>());
        assert!(align_of::<DayTime>() == align_of::<IntervalDayTime>());
        assert!(
            std::mem::offset_of!(DayTime, milliseconds)
                == std::mem::offset_of!(IntervalDayTime, milliseconds)
        );
    }
    raw_shared_cached(raw, buf_cache)
}

fn month_day_nano_buffer(raw: RawBuf, buf_cache: Option<&mut SharedBufCache>) -> Buffer {
    const {
        assert!(size_of::<MonthDayNano>() == size_of::<IntervalMonthDayNano>());
        assert!(align_of::<MonthDayNano>() == align_of::<IntervalMonthDayNano>());
        assert!(
            std::mem::offset_of!(MonthDayNano, days)
                == std::mem::offset_of!(IntervalMonthDayNano, days)
        );
        assert!(
            std::mem::offset_of!(MonthDayNano, nanoseconds)
                == std::mem::offset_of!(IntervalMonthDayNano, nanoseconds)
        );
    }
    raw_shared_cached(raw, buf_cache)
}

fn build_fixed_size_binary(
    w: i32,
    width: usize,
    data: RawBuf,
    offset: usize,
    len: usize,
    nulls: Option<NullBuffer>,
    buf_cache: Option<&mut SharedBufCache>,
) -> ArrayRef {
    let values =
        raw_buffer_cached::<u8>(data, buf_cache).slice_with_length(offset * width, len * width);
    debug_assert!(
        FixedSizeBinaryArray::try_new_with_len(w, values.clone(), nulls.clone(), len).is_ok()
    );
    // SAFETY: `IrData::FixedSizeBinary` validates buffer length for `width` bytes per
    // row; the slice holds exactly `len * width` bytes and matches `nulls`.
    Arc::new(unsafe { FixedSizeBinaryArray::new_unchecked(w, values, nulls, len) })
}

/// Pre-computed leaf conversion plan inside [`ColumnPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeafPlan {
    Null,
    Boolean,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float16,
    Float32,
    Float64,
    Date32,
    Date64,
    Time32Second,
    Time32Millisecond,
    Time64Microsecond,
    Time64Nanosecond,
    DurationSecond,
    DurationMillisecond,
    DurationMicrosecond,
    DurationNanosecond,
    TimestampSecond { has_tz: bool },
    TimestampMillisecond { has_tz: bool },
    TimestampMicrosecond { has_tz: bool },
    TimestampNanosecond { has_tz: bool },
    Decimal32,
    Decimal64,
    Decimal128,
    Decimal256,
    IntervalYearMonth,
    IntervalDayTime,
    IntervalMonthDayNano,
    Binary,
    Utf8,
    LargeBinary,
    LargeUtf8,
    BinaryView,
    Utf8View,
    FixedSizeBinary(i32),
}

/// Pre-computed recursive per-column conversion plan cached inside
/// [`ArrowBatchConverter`] and [`ArrowColumnConverter`].
#[derive(Debug, Clone)]
enum ColumnPlan {
    Leaf {
        plan: LeafPlan,
        cache_idx: usize,
    },
    Struct {
        fields: Fields,
        children: Vec<ColumnPlan>,
    },
    List {
        field: FieldRef,
        large: bool,
        view: bool,
        child: Box<ColumnPlan>,
    },
    FixedSizeList {
        field: FieldRef,
        size: i32,
        child: Box<ColumnPlan>,
    },
    Map {
        entries: FieldRef,
        fields: Fields,
        sorted: bool,
        key: Box<ColumnPlan>,
        value: Box<ColumnPlan>,
    },
    Complex {
        remaining: usize,
        cache_idx: usize,
    },
}

impl ColumnPlan {
    fn for_type(data_type: &A, next_cache: &mut usize) -> Self {
        Self::for_type_with_depth(data_type, MAX_TYPE_DEPTH, next_cache)
    }

    fn alloc_cache(next_cache: &mut usize) -> usize {
        let idx = *next_cache;
        *next_cache += 1;
        idx
    }

    fn for_type_with_depth(data_type: &A, remaining: usize, next_cache: &mut usize) -> Self {
        let Ok(child_remaining) = next_depth(remaining) else {
            return Self::Complex {
                remaining,
                cache_idx: Self::alloc_cache(next_cache),
            };
        };
        if let Some(plan) = LeafPlan::for_type(data_type) {
            return Self::Leaf {
                plan,
                cache_idx: Self::alloc_cache(next_cache),
            };
        }
        match data_type {
            A::Struct(fields) => {
                let children = fields
                    .iter()
                    .map(|f| Self::for_type_with_depth(f.data_type(), child_remaining, next_cache))
                    .collect();
                Self::Struct {
                    fields: fields.clone(),
                    children,
                }
            }
            A::List(field) => Self::List {
                field: Arc::clone(field),
                large: false,
                view: false,
                child: Box::new(Self::for_type_with_depth(
                    field.data_type(),
                    child_remaining,
                    next_cache,
                )),
            },
            A::LargeList(field) => Self::List {
                field: Arc::clone(field),
                large: true,
                view: false,
                child: Box::new(Self::for_type_with_depth(
                    field.data_type(),
                    child_remaining,
                    next_cache,
                )),
            },
            A::ListView(field) => Self::List {
                field: Arc::clone(field),
                large: false,
                view: true,
                child: Box::new(Self::for_type_with_depth(
                    field.data_type(),
                    child_remaining,
                    next_cache,
                )),
            },
            A::LargeListView(field) => Self::List {
                field: Arc::clone(field),
                large: true,
                view: true,
                child: Box::new(Self::for_type_with_depth(
                    field.data_type(),
                    child_remaining,
                    next_cache,
                )),
            },
            A::FixedSizeList(field, size) if u32::try_from(*size).is_ok() => Self::FixedSizeList {
                field: Arc::clone(field),
                size: *size,
                child: Box::new(Self::for_type_with_depth(
                    field.data_type(),
                    child_remaining,
                    next_cache,
                )),
            },
            A::Map(entries, sorted) => {
                if let A::Struct(fields) = entries.data_type()
                    && fields.len() == 2
                    && let Ok(entry_remaining) = next_depth(child_remaining)
                {
                    let key = Self::for_type_with_depth(
                        fields[0].data_type(),
                        entry_remaining,
                        next_cache,
                    );
                    let value = Self::for_type_with_depth(
                        fields[1].data_type(),
                        entry_remaining,
                        next_cache,
                    );
                    Self::Map {
                        entries: Arc::clone(entries),
                        fields: fields.clone(),
                        sorted: *sorted,
                        key: Box::new(key),
                        value: Box::new(value),
                    }
                } else {
                    Self::Complex {
                        remaining,
                        cache_idx: Self::alloc_cache(next_cache),
                    }
                }
            }
            _ => Self::Complex {
                remaining,
                cache_idx: Self::alloc_cache(next_cache),
            },
        }
    }
}

impl LeafPlan {
    fn for_type(data_type: &A) -> Option<Self> {
        Some(match data_type {
            A::Null => Self::Null,
            A::Boolean => Self::Boolean,
            A::Int8 => Self::Int8,
            A::Int16 => Self::Int16,
            A::Int32 => Self::Int32,
            A::Int64 => Self::Int64,
            A::UInt8 => Self::UInt8,
            A::UInt16 => Self::UInt16,
            A::UInt32 => Self::UInt32,
            A::UInt64 => Self::UInt64,
            A::Float16 => Self::Float16,
            A::Float32 => Self::Float32,
            A::Float64 => Self::Float64,
            A::Date32 => Self::Date32,
            A::Date64 => Self::Date64,
            A::Time32(TimeUnit::Second) => Self::Time32Second,
            A::Time32(TimeUnit::Millisecond) => Self::Time32Millisecond,
            A::Time64(TimeUnit::Microsecond) => Self::Time64Microsecond,
            A::Time64(TimeUnit::Nanosecond) => Self::Time64Nanosecond,
            A::Duration(TimeUnit::Second) => Self::DurationSecond,
            A::Duration(TimeUnit::Millisecond) => Self::DurationMillisecond,
            A::Duration(TimeUnit::Microsecond) => Self::DurationMicrosecond,
            A::Duration(TimeUnit::Nanosecond) => Self::DurationNanosecond,
            A::Timestamp(unit, tz) => {
                let has_tz = tz.is_some();
                match unit {
                    TimeUnit::Second => Self::TimestampSecond { has_tz },
                    TimeUnit::Millisecond => Self::TimestampMillisecond { has_tz },
                    TimeUnit::Microsecond => Self::TimestampMicrosecond { has_tz },
                    TimeUnit::Nanosecond => Self::TimestampNanosecond { has_tz },
                }
            }
            A::Decimal32(..) if PrimitiveArray::<Decimal32Type>::is_compatible(data_type) => {
                Self::Decimal32
            }
            A::Decimal64(..) if PrimitiveArray::<Decimal64Type>::is_compatible(data_type) => {
                Self::Decimal64
            }
            A::Decimal128(..) if PrimitiveArray::<Decimal128Type>::is_compatible(data_type) => {
                Self::Decimal128
            }
            A::Decimal256(..) if PrimitiveArray::<Decimal256Type>::is_compatible(data_type) => {
                Self::Decimal256
            }
            A::Interval(IntervalUnit::YearMonth) => Self::IntervalYearMonth,
            A::Interval(IntervalUnit::DayTime) => Self::IntervalDayTime,
            A::Interval(IntervalUnit::MonthDayNano) => Self::IntervalMonthDayNano,
            A::Binary => Self::Binary,
            A::Utf8 => Self::Utf8,
            A::LargeBinary => Self::LargeBinary,
            A::LargeUtf8 => Self::LargeUtf8,
            A::BinaryView => Self::BinaryView,
            A::Utf8View => Self::Utf8View,
            A::FixedSizeBinary(w) if u32::try_from(*w).is_ok() => Self::FixedSizeBinary(*w),
            _ => return None,
        })
    }
}

fn convert_planned(
    plan: &ColumnPlan,
    column: IrColumn,
    data_type: &A,
    win: Option<(usize, usize)>,
    dict_cache: &mut DictionaryCache,
    buf_caches: &mut [SharedBufCache],
) -> Result<ArrayRef> {
    match plan {
        ColumnPlan::Complex {
            remaining,
            cache_idx,
        } => convert(
            column,
            data_type,
            *remaining,
            win,
            dict_cache,
            buf_caches.get_mut(*cache_idx),
        ),
        ColumnPlan::Leaf { plan, cache_idx } => convert_leaf_planned(
            *plan,
            column,
            data_type,
            win,
            buf_caches.get_mut(*cache_idx),
        ),
        ColumnPlan::Struct { fields, children } => {
            let (IrData::Struct(ir_children), offset, len, nulls) = column.into_parts() else {
                return Err(invalid());
            };
            if ir_children.len() != children.len() {
                return Err(invalid());
            }
            let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
            let nulls = nulls.map(|n| validity(n, None));
            let mut out = Vec::with_capacity(ir_children.len());
            for ((child_col, child_plan), field) in
                ir_children.into_iter().zip(children).zip(fields.iter())
            {
                out.push(convert_planned(
                    child_plan,
                    child_col,
                    field.data_type(),
                    Some((offset, len)),
                    dict_cache,
                    buf_caches,
                )?);
            }
            Ok(Arc::new(build_struct(fields, out, nulls, len)?))
        }
        ColumnPlan::List {
            field,
            large,
            view,
            child,
        } => {
            let (data, _, _, nulls) = column.into_parts();
            match (*large, *view, data) {
                (
                    false,
                    false,
                    IrData::List {
                        offsets,
                        child: ir_child,
                    },
                ) => {
                    let values = convert_planned(
                        child,
                        *ir_child,
                        field.data_type(),
                        None,
                        dict_cache,
                        buf_caches,
                    )?;
                    build_list(field, offsets, values, nulls, win)
                }
                (
                    true,
                    false,
                    IrData::LargeList {
                        offsets,
                        child: ir_child,
                    },
                ) => {
                    let values = convert_planned(
                        child,
                        *ir_child,
                        field.data_type(),
                        None,
                        dict_cache,
                        buf_caches,
                    )?;
                    build_list(field, offsets, values, nulls, win)
                }
                (
                    false,
                    true,
                    IrData::ListView {
                        ranges,
                        child: ir_child,
                    },
                ) => {
                    let values = convert_planned(
                        child,
                        *ir_child,
                        field.data_type(),
                        None,
                        dict_cache,
                        buf_caches,
                    )?;
                    build_list_view(field, ranges, values, nulls, win)
                }
                (
                    true,
                    true,
                    IrData::LargeListView {
                        ranges,
                        child: ir_child,
                    },
                ) => {
                    let values = convert_planned(
                        child,
                        *ir_child,
                        field.data_type(),
                        None,
                        dict_cache,
                        buf_caches,
                    )?;
                    build_list_view(field, ranges, values, nulls, win)
                }
                _ => Err(invalid()),
            }
        }
        ColumnPlan::FixedSizeList { field, size, child } => {
            let (
                IrData::FixedSizeList {
                    size: ir_size,
                    child: ir_child,
                },
                offset,
                len,
                nulls,
            ) = column.into_parts()
            else {
                return Err(invalid());
            };
            if u32::try_from(*size) != Ok(ir_size) {
                return Err(invalid());
            }
            let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
            let nulls = nulls.map(|n| validity(n, None));
            let stride = ir_size as usize;
            let child_offset = offset.checked_mul(stride).ok_or_else(invalid)?;
            let child_len = len.checked_mul(stride).ok_or_else(invalid)?;
            let values = convert_planned(
                child,
                *ir_child,
                field.data_type(),
                Some((child_offset, child_len)),
                dict_cache,
                buf_caches,
            )?;
            build_fixed_size_list(field, *size, values, nulls, len)
        }
        ColumnPlan::Map {
            entries,
            fields,
            sorted,
            key,
            value,
        } => {
            let (IrData::List { offsets, child }, _, _, nulls) = column.into_parts() else {
                return Err(invalid());
            };
            let (offsets, nulls) = offsets_buffer(offsets, nulls, win, None)?;
            let (IrData::Struct(mut entry_children), child_offset, child_len, child_nulls) =
                child.into_parts()
            else {
                return Err(invalid());
            };
            if entry_children.len() != 2 {
                return Err(invalid());
            }
            let val_col = entry_children.pop().ok_or_else(invalid)?;
            let key_col = entry_children.pop().ok_or_else(invalid)?;
            let child_win = Some((child_offset, child_len));
            let keys = convert_planned(
                key,
                key_col,
                fields[0].data_type(),
                child_win,
                dict_cache,
                buf_caches,
            )?;
            let vals = convert_planned(
                value,
                val_col,
                fields[1].data_type(),
                child_win,
                dict_cache,
                buf_caches,
            )?;
            let child_nulls = child_nulls.map(|n| validity(n, None));
            let entries_struct = build_struct(fields, vec![keys, vals], child_nulls, child_len)?;
            build_map(entries, *sorted, offsets, entries_struct, nulls)
        }
    }
}

#[inline(never)]
fn convert_leaf_planned(
    plan: LeafPlan,
    column: IrColumn,
    data_type: &A,
    win: Option<(usize, usize)>,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef> {
    let (data, offset, len, nulls) = column.into_parts();
    macro_rules! flat_prim {
        ($t:ty, buffer = $buf:expr) => {{
            let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
            let nulls = nulls.map(|n| validity(n, None));
            Ok(Arc::new(primitive_unchecked_type::<$t>(
                scalar_from_buffer($buf, offset, len)?,
                len,
                nulls,
            )))
        }};
        ($t:ty, param_buffer = $buf:expr) => {{
            let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
            let nulls = nulls.map(|n| validity(n, None));
            let array =
                primitive_unchecked_type::<$t>(scalar_from_buffer($buf, offset, len)?, len, nulls);
            if *data_type != <$t as ArrowPrimitiveType>::DATA_TYPE {
                Ok(Arc::new(array.with_data_type(data_type.clone())))
            } else {
                Ok(Arc::new(array))
            }
        }};
        ($t:ty, param, $raw:expr) => {{
            let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
            let nulls = nulls.map(|n| validity(n, None));
            let array = primitive_unchecked_type::<$t>(
                raw_scalar_cached($raw, offset, len, buf_cache)?,
                len,
                nulls,
            );
            if *data_type != <$t as ArrowPrimitiveType>::DATA_TYPE {
                Ok(Arc::new(array.with_data_type(data_type.clone())))
            } else {
                Ok(Arc::new(array))
            }
        }};
        ($t:ty, $raw:expr) => {{
            let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
            let nulls = nulls.map(|n| validity(n, None));
            Ok(Arc::new(primitive_unchecked_type::<$t>(
                raw_scalar_cached($raw, offset, len, buf_cache)?,
                len,
                nulls,
            )))
        }};
    }
    match (plan, data) {
        (LeafPlan::Null, IrData::Null) => {
            let (_, len, _) = apply_window(0, len, None, win)?;
            Ok(Arc::new(NullArray::new(len)))
        }
        (LeafPlan::Boolean, IrData::Boolean(bits)) => {
            let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
            let values = BooleanBuffer::new(
                raw_buffer_cached::<u8>(bits.into_raw(), buf_cache),
                offset,
                len,
            );
            let nulls = nulls.map(|n| validity(n, None));
            debug_assert!(nulls.as_ref().is_none_or(|n| n.len() == len));
            // SAFETY: `values` and `nulls` span the same validated window length.
            Ok(Arc::new(unsafe {
                BooleanArray::new_unchecked(values, nulls)
            }))
        }
        (LeafPlan::Int8, IrData::Int8(b)) => flat_prim!(Int8Type, b.into_raw()),
        (LeafPlan::Int16, IrData::Int16(b)) => flat_prim!(Int16Type, b.into_raw()),
        (LeafPlan::Int32, IrData::Int32(b)) => flat_prim!(Int32Type, b.into_raw()),
        (LeafPlan::Int64, IrData::Int64(b)) => flat_prim!(Int64Type, b.into_raw()),
        (LeafPlan::UInt8, IrData::UInt8(b)) => flat_prim!(UInt8Type, b.into_raw()),
        (LeafPlan::UInt16, IrData::UInt16(b)) => flat_prim!(UInt16Type, b.into_raw()),
        (LeafPlan::UInt32, IrData::UInt32(b)) => flat_prim!(UInt32Type, b.into_raw()),
        (LeafPlan::UInt64, IrData::UInt64(b)) => flat_prim!(UInt64Type, b.into_raw()),
        (LeafPlan::Float16, IrData::UInt16(b)) => {
            flat_prim!(
                Float16Type,
                buffer = raw_buffer_cached::<u16>(b.into_raw(), buf_cache)
            )
        }
        (LeafPlan::Float32, IrData::Float32(b)) => flat_prim!(Float32Type, b.into_raw()),
        (LeafPlan::Float64, IrData::Float64(b)) => flat_prim!(Float64Type, b.into_raw()),
        (LeafPlan::Date32, IrData::Int32(b)) => flat_prim!(Date32Type, b.into_raw()),
        (LeafPlan::Date64, IrData::Int64(b)) => flat_prim!(Date64Type, b.into_raw()),
        (LeafPlan::Time32Second, IrData::Int32(b)) => flat_prim!(Time32SecondType, b.into_raw()),
        (LeafPlan::Time32Millisecond, IrData::Int32(b)) => {
            flat_prim!(Time32MillisecondType, b.into_raw())
        }
        (LeafPlan::Time64Microsecond, IrData::Int64(b)) => {
            flat_prim!(Time64MicrosecondType, b.into_raw())
        }
        (LeafPlan::Time64Nanosecond, IrData::Int64(b)) => {
            flat_prim!(Time64NanosecondType, b.into_raw())
        }
        (LeafPlan::DurationSecond, IrData::Int64(b)) => {
            flat_prim!(DurationSecondType, b.into_raw())
        }
        (LeafPlan::DurationMillisecond, IrData::Int64(b)) => {
            flat_prim!(DurationMillisecondType, b.into_raw())
        }
        (LeafPlan::DurationMicrosecond, IrData::Int64(b)) => {
            flat_prim!(DurationMicrosecondType, b.into_raw())
        }
        (LeafPlan::DurationNanosecond, IrData::Int64(b)) => {
            flat_prim!(DurationNanosecondType, b.into_raw())
        }
        (LeafPlan::TimestampSecond { has_tz: false }, IrData::Int64(b)) => {
            flat_prim!(TimestampSecondType, b.into_raw())
        }
        (LeafPlan::TimestampSecond { has_tz: true }, IrData::Int64(b)) => {
            flat_prim!(TimestampSecondType, param, b.into_raw())
        }
        (LeafPlan::TimestampMillisecond { has_tz: false }, IrData::Int64(b)) => {
            flat_prim!(TimestampMillisecondType, b.into_raw())
        }
        (LeafPlan::TimestampMillisecond { has_tz: true }, IrData::Int64(b)) => {
            flat_prim!(TimestampMillisecondType, param, b.into_raw())
        }
        (LeafPlan::TimestampMicrosecond { has_tz: false }, IrData::Int64(b)) => {
            flat_prim!(TimestampMicrosecondType, b.into_raw())
        }
        (LeafPlan::TimestampMicrosecond { has_tz: true }, IrData::Int64(b)) => {
            flat_prim!(TimestampMicrosecondType, param, b.into_raw())
        }
        (LeafPlan::TimestampNanosecond { has_tz: false }, IrData::Int64(b)) => {
            flat_prim!(TimestampNanosecondType, b.into_raw())
        }
        (LeafPlan::TimestampNanosecond { has_tz: true }, IrData::Int64(b)) => {
            flat_prim!(TimestampNanosecondType, param, b.into_raw())
        }
        (LeafPlan::Decimal32, IrData::Int32(b)) => flat_prim!(Decimal32Type, param, b.into_raw()),
        (LeafPlan::Decimal64, IrData::Int64(b)) => flat_prim!(Decimal64Type, param, b.into_raw()),
        (LeafPlan::Decimal128, IrData::Int128(b)) => {
            flat_prim!(Decimal128Type, param, b.into_raw())
        }
        (LeafPlan::Decimal256, IrData::Int256(b)) => {
            flat_prim!(
                Decimal256Type,
                param_buffer = decimal256_buffer(b.into_raw(), buf_cache)
            )
        }
        (LeafPlan::IntervalYearMonth, IrData::Int32(b)) => {
            flat_prim!(IntervalYearMonthType, b.into_raw())
        }
        (LeafPlan::IntervalDayTime, IrData::DayTime(b)) => {
            flat_prim!(
                IntervalDayTimeType,
                buffer = day_time_buffer(b.into_raw(), buf_cache)
            )
        }
        (LeafPlan::IntervalMonthDayNano, IrData::MonthDayNano(b)) => {
            flat_prim!(
                IntervalMonthDayNanoType,
                buffer = month_day_nano_buffer(b.into_raw(), buf_cache)
            )
        }
        (LeafPlan::FixedSizeBinary(w), IrData::FixedSizeBinary { width, values })
            if i32::try_from(width) == Ok(w) =>
        {
            let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
            let nulls = nulls.map(|n| validity(n, None));
            Ok(build_fixed_size_binary(
                w,
                width as usize,
                values,
                offset,
                len,
                nulls,
                buf_cache,
            ))
        }
        (LeafPlan::Binary, IrData::Binary(leaf)) => {
            let (offsets, values) = leaf.into_parts();
            byte_array::<BinaryType>(offsets, values, nulls, win, buf_cache)
        }
        (LeafPlan::Utf8, IrData::Utf8(leaf)) => {
            let (offsets, values) = leaf.into_parts();
            byte_array::<Utf8Type>(offsets, values, nulls, win, buf_cache)
        }
        (LeafPlan::LargeBinary, IrData::LargeBinary(leaf)) => {
            let (offsets, values) = leaf.into_parts();
            byte_array::<LargeBinaryType>(offsets, values, nulls, win, buf_cache)
        }
        (LeafPlan::LargeUtf8, IrData::LargeUtf8(leaf)) => {
            let (offsets, values) = leaf.into_parts();
            byte_array::<LargeUtf8Type>(offsets, values, nulls, win, buf_cache)
        }
        (LeafPlan::BinaryView, IrData::BinaryView(leaf)) => {
            let (views, buffers, offset, len) = leaf.into_parts();
            view_array::<BinaryViewType>(views, buffers, offset, len, nulls, win, buf_cache)
        }
        (LeafPlan::Utf8View, IrData::Utf8View(leaf)) => {
            let (views, buffers, offset, len) = leaf.into_parts();
            view_array::<StringViewType>(views, buffers, offset, len, nulls, win, buf_cache)
        }
        _ => Err(invalid()),
    }
}

fn convert(
    column: IrColumn,
    data_type: &A,
    remaining: usize,
    win: Option<(usize, usize)>,
    cache: &mut DictionaryCache,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef> {
    let remaining = next_depth(remaining)?;
    if let Some(plan) = LeafPlan::for_type(data_type) {
        return convert_leaf_planned(plan, column, data_type, win, buf_cache);
    }
    let (data, offset, len, nulls) = column.into_parts();
    match (data_type, data) {
        (A::List(f), IrData::List { offsets, child }) => {
            let values = convert(*child, f.data_type(), remaining, None, cache, None)?;
            build_list(f, offsets, values, nulls, win)
        }
        (A::LargeList(f), IrData::LargeList { offsets, child }) => {
            let values = convert(*child, f.data_type(), remaining, None, cache, None)?;
            build_list(f, offsets, values, nulls, win)
        }
        (A::ListView(f), IrData::ListView { ranges, child }) => {
            let values = convert(*child, f.data_type(), remaining, None, cache, None)?;
            build_list_view(f, ranges, values, nulls, win)
        }
        (A::LargeListView(f), IrData::LargeListView { ranges, child }) => {
            let values = convert(*child, f.data_type(), remaining, None, cache, None)?;
            build_list_view(f, ranges, values, nulls, win)
        }
        (A::FixedSizeList(field, n), IrData::FixedSizeList { size, child })
            if u32::try_from(*n) == Ok(size) =>
        {
            let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
            let nulls = nulls.map(|n| validity(n, None));
            let stride = size as usize;
            let child_offset = offset.checked_mul(stride).ok_or_else(invalid)?;
            let child_len = len.checked_mul(stride).ok_or_else(invalid)?;
            let values = convert(
                *child,
                field.data_type(),
                remaining,
                Some((child_offset, child_len)),
                cache,
                None,
            )?;
            build_fixed_size_list(field, *n, values, nulls, len)
        }
        (A::Struct(fields), IrData::Struct(children)) if fields.len() == children.len() => {
            let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
            let nulls = nulls.map(|n| validity(n, None));
            let mut out = Vec::with_capacity(children.len());
            for (child, field) in children.into_iter().zip(fields.iter()) {
                out.push(convert(
                    child,
                    field.data_type(),
                    remaining,
                    Some((offset, len)),
                    cache,
                    None,
                )?);
            }
            Ok(Arc::new(build_struct(fields, out, nulls, len)?))
        }
        (A::Map(field, sorted), IrData::List { offsets, child }) => {
            let (offsets, nulls) = offsets_buffer(offsets, nulls, win, None)?;
            let entries = convert(*child, field.data_type(), remaining, None, cache, None)?;
            let entries = entries
                .as_any()
                .downcast_ref::<StructArray>()
                .ok_or_else(invalid)?
                .clone();
            build_map(field, *sorted, offsets, entries, nulls)
        }
        (A::Dictionary(kt, vt), IrData::Dict(leaf)) => {
            dictionary(leaf, kt, vt, remaining, win, cache)
        }
        _ => Err(invalid()),
    }
}

/// Converts a validated IR column to Arrow, retaining its backing buffers.
pub fn column_to_arrow(column: IrColumn, data_type: &A) -> Result<ArrayRef> {
    convert(
        column,
        data_type,
        MAX_TYPE_DEPTH,
        None,
        &mut DictionaryCache::default(),
        None,
    )
}

/// Converts a validated IR batch to Arrow, retaining its backing buffers.
pub fn batch_to_arrow(batch: IrBatch) -> Result<RecordBatch> {
    let (ir_schema, columns, row_count) = batch.into_parts();
    let schema = schema_to_arrow(&ir_schema)?;
    if columns.len() != schema.fields().len() {
        return Err(invalid());
    }
    let mut cache = DictionaryCache::default();
    let mut arrays = Vec::with_capacity(columns.len());
    for (column, field) in columns.into_iter().zip(schema.fields()) {
        arrays.push(convert(
            column,
            field.data_type(),
            MAX_TYPE_DEPTH,
            None,
            &mut cache,
            None,
        )?);
    }
    finish_record_batch(schema, arrays, row_count)
}

fn finish_record_batch(
    schema: SchemaRef,
    columns: Vec<ArrayRef>,
    row_count: usize,
) -> Result<RecordBatch> {
    if columns.len() == schema.fields().len()
        && schema.fields().iter().zip(&columns).all(|(field, col)| {
            col.len() == row_count
                && col.data_type() == field.data_type()
                && (field.is_nullable() || col.logical_null_count() == 0)
        })
    {
        debug_assert!(
            RecordBatch::try_new_with_options(
                Arc::clone(&schema),
                columns.clone(),
                &RecordBatchOptions::new().with_row_count(Some(row_count)),
            )
            .is_ok()
        );
        // SAFETY: column count, lengths, types, and required-field nullability
        // were all verified above against `schema`.
        Ok(unsafe { RecordBatch::new_unchecked(schema, columns, row_count) })
    } else {
        RecordBatch::try_new_with_options(
            schema,
            columns,
            &RecordBatchOptions::new().with_row_count(Some(row_count)),
        )
        .map_err(arrow_error)
    }
}

fn batch_with_plans(
    batch: IrBatch,
    schema: SchemaRef,
    plans: &[ColumnPlan],
    dict_cache: &mut DictionaryCache,
    buf_caches: &mut [SharedBufCache],
) -> Result<RecordBatch> {
    let (_, columns, row_count) = batch.into_parts();
    if columns.len() != schema.fields().len() || columns.len() != plans.len() {
        return Err(invalid());
    }
    let mut arrays = Vec::with_capacity(columns.len());
    for ((column, field), plan) in columns.into_iter().zip(schema.fields()).zip(plans) {
        arrays.push(convert_planned(
            plan,
            column,
            field.data_type(),
            None,
            dict_cache,
            buf_caches,
        )?);
    }
    finish_record_batch(schema, arrays, row_count)
}

#[cfg(test)]
mod tests {
    use arrow_array::{BinaryArray, Decimal256Array};
    use par1_ir::offset::Offsets;
    use par1_ir::schema::{DictKey, IrField, IrMap, IrSchema, IrType};
    use par1_ir::values::{BinaryValues, DictKeys, Dictionary, SharedDict, Utf8Values};

    use super::*;

    #[test]
    fn scalar_owned_window_keeps_the_original_values_allocation() {
        for (offset, len) in [(0, 4), (0, 0), (1, 2)] {
            let source = vec![1i64, 2, 3, 4];
            let ptr = source[offset..].as_ptr();
            let want = source[offset..offset + len].to_vec();
            let array = typed_scalar_cached(IrBuf::from_vec(source), offset, len, None).unwrap();
            assert_eq!(array.as_ptr(), ptr);
            assert_eq!(array.as_ref(), want);
        }
        let empty = typed_scalar_cached(IrBuf::from_vec(Vec::<i64>::new()), 0, 0, None).unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn preserves_row_count_in_an_empty_projection() {
        let batch = IrBatch::try_new(Arc::new(IrSchema::new(vec![])), vec![], 7).unwrap();
        let converted = batch_to_arrow(batch).unwrap();
        assert_eq!(converted.num_columns(), 0);
        assert_eq!(converted.num_rows(), 7);
    }

    #[test]
    fn decimal_limb_conversion_keeps_a_sliced_allocation() {
        let data = vec![
            Int256 { low: 1, high: 0 },
            Int256 {
                low: u128::MAX,
                high: -1,
            },
            Int256 {
                low: 0,
                high: i128::MIN,
            },
            Int256 {
                low: u128::MAX,
                high: i128::MAX,
            },
        ];
        let ptr = data.as_ptr().wrapping_add(1);
        let column = IrColumn::from_fixed(
            &IrType::Decimal256(76, 0),
            IrBuf::from_vec(data).into_raw(),
            1,
            3,
            None,
        )
        .unwrap();
        let array = column_to_arrow(column, &A::Decimal256(76, 0)).unwrap();
        let array = array.as_any().downcast_ref::<Decimal256Array>().unwrap();
        assert_eq!(array.values().as_ptr().cast::<Int256>(), ptr);
        assert_eq!(
            array.values().as_ref(),
            &[i256::from_i128(-1), i256::MIN, i256::MAX]
        );
    }

    #[test]
    fn sliced_binary_values_keep_a_shared_non_bytes_owner() {
        let buffer = IrBuf::from_vec(b"-abxyz-".to_vec()).slice(1..6).into_raw();
        let ptr = buffer.as_bytes().as_ptr();
        let offsets = Offsets::try_new(IrBuf::from_vec(vec![0i32, 2, 5]), 1, 1).unwrap();
        let leaf = BinaryValues::try_new(offsets, buffer).unwrap();
        let column = IrColumn::from_binary(leaf, None).unwrap();
        let array = column_to_arrow(column, &A::Binary).unwrap();
        let array = array.as_any().downcast_ref::<BinaryArray>().unwrap();
        assert_eq!(array.value(0), b"xyz");
        assert_eq!(array.values().as_ptr(), ptr);
    }

    #[test]
    fn decoded_required_children_still_check_logical_nulls() {
        let child = IrColumn::all_null(&IrType::Null, 1).unwrap();
        let offsets = Offsets::try_new(IrBuf::from_vec(vec![0i32, 1]), 0, 1).unwrap();
        let column = IrColumn::from_list(offsets, child, None).unwrap();
        let field = Arc::new(arrow_schema::Field::new("element", A::Null, false));
        assert!(column_to_arrow(column, &A::List(field)).is_err());
    }

    #[test]
    fn dictionary_conversion_pins_multiply_owned_values_without_copying() {
        let data = vec![10i32, 20, 30];
        let ptr = data.as_ptr().wrapping_add(1);
        let values =
            IrColumn::from_typed(&IrType::Int32, IrBuf::from_vec(data), 1, 2, None).unwrap();
        let shared = SharedDict::new(values);
        let leaf = Dictionary::try_new(
            DictKeys::U8(IrBuf::from_vec(vec![1, 0])),
            shared.clone(),
            0,
            2,
            None,
        )
        .unwrap();
        let column = IrColumn::from_dict(leaf);
        let ty = A::Dictionary(Box::new(A::UInt8), Box::new(A::Int32));
        let array = column_to_arrow(column, &ty).unwrap();
        drop(shared);
        let dict = array
            .as_any()
            .downcast_ref::<DictionaryArray<UInt8Type>>()
            .unwrap();
        let values = dict
            .values()
            .as_any()
            .downcast_ref::<PrimitiveArray<Int32Type>>()
            .unwrap();
        assert_eq!(dict.keys().values().as_ref(), &[1, 0]);
        assert_eq!(values.values().as_ref(), &[20, 30]);
        assert_eq!(values.values().as_ptr(), ptr);
    }

    #[test]
    fn typed_null_columns_match_arrow_arrays() {
        use IrType as D;

        let field = |name, ty, nullable| Box::new(IrField::new(name, ty, nullable));
        let schema = IrSchema::new(
            [
                D::Null,
                D::Decimal256(76, 1),
                D::Utf8View,
                D::FixedSizeList(field("item", D::Int32, false), 2),
                D::Struct(vec![IrField::new("child", D::Utf8, false)].into_boxed_slice()),
                D::ListView(field("item", D::UInt16, true)),
                D::Map(Box::new(IrMap::new(
                    "entries",
                    IrField::new("key", D::Utf8, false),
                    IrField::new("value", D::Int32, true),
                    false,
                ))),
                D::Dict {
                    key: DictKey::U16,
                    value: Box::new(D::LargeUtf8),
                    ordered: false,
                },
            ]
            .into_iter()
            .map(|ty| IrField::new("column", ty, true))
            .collect(),
        );
        let arrow_schema = schema_to_arrow(&schema).unwrap();
        for (field, arrow_field) in schema.fields().iter().zip(arrow_schema.fields()) {
            let ty = field.data_type();
            let arrow_type = arrow_field.data_type();
            for len in [0, 9] {
                let array =
                    column_to_arrow(IrColumn::all_null(ty, len).unwrap(), arrow_type).unwrap();
                let expected = arrow_array::new_null_array(arrow_type, len);
                assert_eq!(array.as_ref(), expected.as_ref(), "{ty}");
            }
        }
    }

    #[test]
    fn leaf_constructors_reject_invalid_utf8_and_offsets() {
        for (offsets, bytes) in [
            (vec![0i32, 1], vec![0xff]),
            (vec![1, 0], vec![b'a']),
            (vec![0, 2], vec![b'a']),
        ] {
            let result = Offsets::try_new(IrBuf::from_vec(offsets), 0, 1)
                .and_then(|o| Utf8Values::try_new(o, RawBuf::from_vec(bytes)));
            assert!(result.is_err());
        }
    }
}
