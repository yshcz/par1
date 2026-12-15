//! Zero-copy conversion from decoded `par1-ir` batches into Arrow
//! `RecordBatch`es and arrays.
//!
//! Transfers owned `par1-ir` buffers directly into `arrow-buffer` / `arrow-array`
//! storage without copying payloads, while preserving cross-batch invariants via
//! per-column state (`state`):
//! - [`ArrowBatchConverter`] / [`ArrowColumnConverter`]: drive conversion along
//!   a precomputed schema plan (`MAX_TYPE_DEPTH`-bounded for nested types).
//! - `SharedBufCache`: caches the `IrBuf<u8> -> arrow_buffer::Buffer`
//!   wrapper across consecutive batches that slice the same backing page,
//!   preventing repeated wrapper allocation and ABA reuse.
//! - `DictionaryCache`: retains converted Arrow dictionary values arrays so
//!   consecutive batches from the same column chunk share dictionary identity.

use std::sync::Arc;

use arrow_array::types::*;
use arrow_array::{
    Array, ArrayRef, BooleanArray, DictionaryArray, FixedSizeBinaryArray, FixedSizeListArray,
    GenericByteArray, GenericByteViewArray, GenericListArray, GenericListViewArray, MapArray,
    NullArray, OffsetSizeTrait, PrimitiveArray, RecordBatch, RecordBatchOptions, RunArray,
    StructArray,
};
use arrow_buffer::{
    ArrowNativeType, BooleanBuffer, Buffer, IntervalDayTime, IntervalMonthDayNano, NullBuffer,
    OffsetBuffer, RunEndBuffer, ScalarBuffer, i256,
};
use arrow_schema::{
    ArrowError, DataType as A, FieldRef, Fields, IntervalUnit, SchemaRef, TimeUnit,
};
use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::IrBuf;
use par1_ir::column::{DayTime, Int256, IrData as C, MonthDayNano, Offsets, Scalar};
use par1_ir::{IrBatch, IrColumn, IrNulls};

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

fn shared(values: IrBuf<u8>) -> Buffer {
    let bytes = values
        .as_bytes_if_bytes()
        .unwrap_or_else(|| bytes::Bytes::from_owner(values));
    Buffer::from(bytes)
}

/// One-entry per-column cache for `IrBuf<u8> -> arrow_buffer::Buffer`
/// wrappers across consecutive batches sharing a backing page allocation.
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
    fn get_or_insert(&mut self, values: IrBuf<u8>) -> Buffer {
        let slice = values.bytes();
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
        let buf = shared(values);
        self.entry = Some((buf.as_ptr() as usize, buf.len(), buf.clone()));
        buf
    }
}

fn shared_cached(values: IrBuf<u8>, buf_cache: Option<&mut SharedBufCache>) -> Buffer {
    match buf_cache {
        Some(cache) => cache.get_or_insert(values),
        None => shared(values),
    }
}

fn buffer<T: ArrowNativeType + Scalar>(values: IrBuf<T>) -> Buffer {
    match values.try_into_vec() {
        Ok(values) => Buffer::from_vec(values),
        Err(values) => shared(values.into_byte_buf()),
    }
}

#[inline]
fn buffer_cached<T: ArrowNativeType + Scalar>(
    values: IrBuf<T>,
    buf_cache: Option<&mut SharedBufCache>,
) -> Buffer {
    match values.try_into_vec() {
        Ok(values) => Buffer::from_vec(values),
        Err(values) => shared_cached(values.into_byte_buf(), buf_cache),
    }
}

struct NativeOwner<T>(Vec<T>);

impl<T: Scalar> AsRef<[u8]> for NativeOwner<T> {
    fn as_ref(&self) -> &[u8] {
        T::as_bytes(&self.0)
    }
}

#[inline]
fn layout_buffer_cached<T: Scalar>(
    values: IrBuf<T>,
    buf_cache: Option<&mut SharedBufCache>,
) -> Buffer {
    match values.try_into_vec() {
        Ok(values) => Buffer::from(bytes::Bytes::from_owner(NativeOwner(values))),
        Err(values) => shared_cached(values.into_byte_buf(), buf_cache),
    }
}

#[inline]
fn scalar_cached<T: ArrowNativeType + Scalar>(
    values: IrBuf<T>,
    offset: usize,
    len: usize,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ScalarBuffer<T>> {
    if offset == 0 && len == values.len() {
        match values.try_into_vec() {
            Ok(values) => Ok(ScalarBuffer::from(values)),
            Err(values) => scalar_from_buffer(
                shared_cached(values.into_byte_buf(), buf_cache),
                offset,
                len,
            ),
        }
    } else {
        scalar_from_buffer(buffer_cached(values, buf_cache), offset, len)
    }
}

#[cfg(test)]
#[inline]
fn scalar<T: ArrowNativeType + Scalar>(
    values: IrBuf<T>,
    offset: usize,
    len: usize,
) -> Result<ScalarBuffer<T>> {
    scalar_cached(values, offset, len, None)
}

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
    if values.is_empty() {
        // Empty shared buffers need not have a pointer aligned for T.
        return Ok(ScalarBuffer::from(Vec::new()));
    }
    if !values.as_ptr().cast::<T>().is_aligned() {
        return Err(invalid());
    }
    Ok(ScalarBuffer::new(values, offset, len))
}

fn validity<const TRUSTED: bool>(
    nulls: IrNulls,
    buf_cache: Option<&mut SharedBufCache>,
) -> NullBuffer {
    let (bits, offset, len, count) = nulls.into_parts();
    let bits = BooleanBuffer::new(buffer_cached(bits, buf_cache), offset, len);
    if TRUSTED && let Some(count) = count {
        debug_assert_eq!(len - bits.count_set_bits(), count);
        // SAFETY: readers count nulls while building the bitmap; slices
        // drop that count so a partial window takes the checked path.
        unsafe { NullBuffer::new_unchecked(bits, count) }
    } else {
        NullBuffer::new(bits)
    }
}

fn offsets<const TRUSTED: bool, O: OffsetSizeTrait + Scalar>(
    values: IrBuf<O>,
    offset: usize,
    len: usize,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<OffsetBuffer<O>> {
    let values = scalar_cached(
        values,
        offset,
        len.checked_add(1).ok_or_else(invalid)?,
        buf_cache,
    )?;
    if !TRUSTED && (values[0] < O::default() || values.windows(2).any(|w| w[0] > w[1])) {
        return Err(invalid());
    }
    debug_assert!(values[0] >= O::default() && values.windows(2).all(|w| w[0] <= w[1]));
    // SAFETY: the window has at least one offset. The offsets are either
    // checked above or produced monotonically from decoded values or levels.
    Ok(unsafe { OffsetBuffer::new_unchecked(values) })
}

#[inline]
fn primitive_unchecked_type<const TRUSTED: bool, T: ArrowPrimitiveType>(
    values: ScalarBuffer<T::Native>,
    len: usize,
    nulls: Option<NullBuffer>,
) -> Result<PrimitiveArray<T>> {
    if TRUSTED {
        debug_assert_eq!(values.len(), len);
        debug_assert!(nulls.as_ref().is_none_or(|n| n.len() == len));
        // SAFETY: scalar validates the buffer window and the column has a
        // validity bitmap of the same length. All native patterns are valid.
        Ok(unsafe { PrimitiveArray::<T>::new_unchecked(values, nulls) })
    } else {
        PrimitiveArray::<T>::try_new(values, nulls).map_err(arrow_error)
    }
}

fn primitive<const TRUSTED: bool, T: ArrowPrimitiveType>(
    data_type: &A,
    values: ScalarBuffer<T::Native>,
    len: usize,
    nulls: Option<NullBuffer>,
) -> Result<PrimitiveArray<T>> {
    if !PrimitiveArray::<T>::is_compatible(data_type) {
        return Err(invalid());
    }
    let array = primitive_unchecked_type::<TRUSTED, T>(values, len, nulls)?;
    if *data_type != T::DATA_TYPE {
        return Ok(array.with_data_type(data_type.clone()));
    }
    Ok(array)
}

fn byte_array<const TRUSTED: bool, T: ByteArrayType>(
    offsets: IrBuf<T::Offset>,
    values: IrBuf<u8>,
    offset: usize,
    len: usize,
    nulls: Option<NullBuffer>,
    mut buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef>
where
    T::Offset: Scalar,
{
    let offsets = self::offsets::<TRUSTED, _>(offsets, offset, len, buf_cache.as_deref_mut())?;
    let values = buffer_cached(values, buf_cache);
    let array = if TRUSTED {
        debug_assert!(
            GenericByteArray::<T>::try_new(offsets.clone(), values.clone(), nulls.clone()).is_ok()
        );
        // SAFETY: page decoders check UTF-8 before appending strings, and
        // build nondecreasing in-bounds offsets; gather copies whole values.
        unsafe { GenericByteArray::<T>::new_unchecked(offsets, values, nulls) }
    } else {
        GenericByteArray::<T>::try_new(offsets, values, nulls).map_err(arrow_error)?
    };
    Ok(Arc::new(array))
}

fn view_array<const TRUSTED: bool, T: ByteViewType>(
    views: IrBuf<u128>,
    buffers: Vec<IrBuf<u8>>,
    offset: usize,
    len: usize,
    nulls: Option<NullBuffer>,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef> {
    let views = scalar_cached(views, offset, len, None)?;
    let buffers: Arc<[Buffer]> = match buf_cache {
        Some(cache) => {
            let mut out = Vec::with_capacity(buffers.len());
            for b in buffers {
                out.push(buffer_cached(b, Some(cache)));
            }
            Arc::from(out)
        }
        None => buffers.into_iter().map(buffer).collect(),
    };
    let array = if TRUSTED {
        debug_assert!(
            GenericByteViewArray::<T>::try_new(views.clone(), Arc::clone(&buffers), nulls.clone())
                .is_ok()
        );
        // SAFETY: decoders validate UTF-8, generate views only of complete
        // values, and pin every referenced buffer. Gather preserves them.
        unsafe { GenericByteViewArray::<T>::new_unchecked(views, buffers, nulls) }
    } else {
        GenericByteViewArray::<T>::try_new(views, buffers, nulls).map_err(arrow_error)?
    };
    Ok(Arc::new(array))
}

struct Window {
    remaining: usize,
    offset: usize,
    len: usize,
    nulls: Option<NullBuffer>,
}

fn build_list<const TRUSTED: bool, O: OffsetSizeTrait + Scalar>(
    field: &FieldRef,
    offsets: IrBuf<O>,
    sizes: Option<IrBuf<O>>,
    values: ArrayRef,
    offset: usize,
    len: usize,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef> {
    if let Some(sizes) = sizes {
        let offsets = scalar_cached(offsets, offset, len, None)?;
        let sizes = scalar_cached(sizes, offset, len, None)?;
        let array = if TRUSTED && (field.is_nullable() || values.logical_null_count() == 0) {
            debug_assert!(
                GenericListViewArray::<O>::try_new(
                    Arc::clone(field),
                    offsets.clone(),
                    sizes.clone(),
                    Arc::clone(&values),
                    nulls.clone()
                )
                .is_ok()
            );
            // SAFETY: offsets and lengths come from the same validated
            // runs of definition/repetition levels that produced `values`;
            // required fields have no logical nulls.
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
        return Ok(Arc::new(array));
    }
    let offsets = self::offsets::<TRUSTED, O>(offsets, offset, len, None)?;
    let array = if TRUSTED && (field.is_nullable() || values.logical_null_count() == 0) {
        debug_assert!(
            GenericListArray::<O>::try_new(
                Arc::clone(field),
                offsets.clone(),
                Arc::clone(&values),
                nulls.clone()
            )
            .is_ok()
        );
        // SAFETY: nested assembly checks the final offset against the child
        // length and constructs all preceding offsets monotonically;
        // required fields have no logical nulls.
        unsafe { GenericListArray::<O>::new_unchecked(Arc::clone(field), offsets, values, nulls) }
    } else {
        GenericListArray::<O>::try_new(Arc::clone(field), offsets, values, nulls)
            .map_err(arrow_error)?
    };
    Ok(Arc::new(array))
}

fn build_fixed_size_list<const TRUSTED: bool>(
    field: &FieldRef,
    size: i32,
    child: ArrayRef,
    nulls: Option<NullBuffer>,
    len: usize,
) -> Result<ArrayRef> {
    let array = if TRUSTED && (field.is_nullable() || child.logical_null_count() == 0) {
        debug_assert!(
            FixedSizeListArray::try_new_with_length(
                Arc::clone(field),
                size,
                Arc::clone(&child),
                nulls.clone(),
                len
            )
            .is_ok()
        );
        // SAFETY: assembly checked every list size, inserting valid
        // default elements where padding a non-nullable child; the
        // check above excludes unmasked logical nulls.
        unsafe { FixedSizeListArray::new_unchecked(Arc::clone(field), size, child, nulls, len) }
    } else {
        FixedSizeListArray::try_new_with_length(Arc::clone(field), size, child, nulls, len)
            .map_err(arrow_error)?
    };
    Ok(Arc::new(array))
}

fn build_struct<const TRUSTED: bool>(
    fields: &Fields,
    children: Vec<ArrayRef>,
    nulls: Option<NullBuffer>,
    len: usize,
) -> Result<StructArray> {
    if TRUSTED
        && fields
            .iter()
            .zip(&children)
            .all(|(field, child)| field.is_nullable() || child.logical_null_count() == 0)
    {
        debug_assert!(
            StructArray::try_new_with_length(fields.clone(), children.clone(), nulls.clone(), len)
                .is_ok()
        );
        // SAFETY: assembly checks child lengths and supplies required
        // child defaults at slots masked by a null ancestor;
        // required fields have no logical nulls.
        Ok(unsafe { StructArray::new_unchecked_with_length(fields.clone(), children, nulls, len) })
    } else {
        StructArray::try_new_with_length(fields.clone(), children, nulls, len).map_err(arrow_error)
    }
}

fn build_map<const TRUSTED: bool>(
    field: &FieldRef,
    sorted: bool,
    offsets: OffsetBuffer<i32>,
    entries: StructArray,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef> {
    let array = if TRUSTED
        && !field.is_nullable()
        && entries.null_count() == 0
        && entries.fields().first().is_some_and(|f| !f.is_nullable())
    {
        debug_assert!(
            MapArray::try_new(
                Arc::clone(field),
                offsets.clone(),
                entries.clone(),
                nulls.clone(),
                sorted
            )
            .is_ok()
        );
        // SAFETY: assembly validates entry lengths and rejects null
        // keys; neither the entries field nor key field is nullable.
        unsafe { MapArray::new_unchecked(Arc::clone(field), offsets, entries, nulls, sorted) }
    } else {
        MapArray::try_new(Arc::clone(field), offsets, entries, nulls, sorted)
            .map_err(arrow_error)?
    };
    Ok(Arc::new(array))
}

fn list<const TRUSTED: bool, O: OffsetSizeTrait + Scalar>(
    field: &FieldRef,
    offsets: IrBuf<O>,
    sizes: Option<IrBuf<O>>,
    child: IrColumn,
    window: Window,
    cache: &mut DictionaryCache,
) -> Result<ArrayRef> {
    let Window {
        remaining,
        offset,
        len,
        nulls,
    } = window;
    let values = convert::<TRUSTED>(child, field.data_type(), remaining, cache, None)?;
    build_list::<TRUSTED, O>(field, offsets, sizes, values, offset, len, nulls)
}

fn dictionary<const TRUSTED: bool>(
    keys: IrColumn,
    values: ArrayRef,
    key_type: &A,
    window: Window,
) -> Result<ArrayRef> {
    let Window {
        offset, len, nulls, ..
    } = window;
    let (keys, offset, _, key_nulls) = keys.slice(offset, len)?.into_parts();
    if nulls.is_some() && key_nulls.is_some() {
        return Err(invalid());
    }
    let nulls = nulls.or_else(|| key_nulls.map(|n| validity::<TRUSTED>(n, None)));
    macro_rules! dict {
        ($k:ty, $v:expr) => {{
            let keys = primitive::<TRUSTED, $k>(
                key_type,
                scalar_cached($v, offset, len, None)?,
                len,
                nulls,
            )?;
            let array = if TRUSTED {
                debug_assert!(
                    DictionaryArray::<$k>::try_new(keys.clone(), Arc::clone(&values)).is_ok()
                );
                // SAFETY: decoded keys were checked against their dictionary;
                // keys produced by interning/gathering index the gathered values.
                unsafe { DictionaryArray::<$k>::new_unchecked(keys, values) }
            } else {
                DictionaryArray::<$k>::try_new(keys, values).map_err(arrow_error)?
            };
            Ok(Arc::new(array))
        }};
    }
    match keys {
        C::Int8(v) => dict!(Int8Type, v),
        C::Int16(v) => dict!(Int16Type, v),
        C::Int32(v) => dict!(Int32Type, v),
        C::Int64(v) => dict!(Int64Type, v),
        C::UInt8(v) => dict!(UInt8Type, v),
        C::UInt16(v) => dict!(UInt16Type, v),
        C::UInt32(v) => dict!(UInt32Type, v),
        C::UInt64(v) => dict!(UInt64Type, v),
        _ => Err(invalid()),
    }
}

fn run_ends<T: RunEndIndexType>(
    data_type: &A,
    ends: &PrimitiveArray<T>,
    values: &dyn Array,
    offset: usize,
    len: usize,
) -> Result<ArrayRef> {
    let checked = RunArray::<T>::try_new(ends, values).map_err(arrow_error)?;
    if offset
        .checked_add(len)
        .is_none_or(|end| end > checked.len())
    {
        return Err(invalid());
    }
    let A::RunEndEncoded(ends_field, value_field) = data_type else {
        return Err(invalid());
    };
    if ends_field.is_nullable() || (!value_field.is_nullable() && values.null_count() > 0) {
        return Err(invalid());
    }
    let runs: RunEndBuffer<T::Native> = checked.run_ends().slice(offset, len);
    // SAFETY: the checked run array established positive, increasing run
    // ends and the matching value count; only the logical window changed.
    Ok(Arc::new(unsafe {
        RunArray::<T>::new_unchecked(data_type.clone(), runs, Arc::clone(checked.values()))
    }))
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
/// [`ArrowBatchConverter`] and [`ArrowColumnConverter`] so both flat and
/// nested columns dispatch directly without per-batch depth tracking,
/// compatibility checks, or `DataType::clone` on non-parameterized primitives,
/// while assigning every leaf its own [`SharedBufCache`] slot.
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
        let leaf = |plan: LeafPlan, next_cache: &mut usize| Self::Leaf {
            plan,
            cache_idx: Self::alloc_cache(next_cache),
        };
        match data_type {
            A::Null => leaf(LeafPlan::Null, next_cache),
            A::Boolean => leaf(LeafPlan::Boolean, next_cache),
            A::Int8 => leaf(LeafPlan::Int8, next_cache),
            A::Int16 => leaf(LeafPlan::Int16, next_cache),
            A::Int32 => leaf(LeafPlan::Int32, next_cache),
            A::Int64 => leaf(LeafPlan::Int64, next_cache),
            A::UInt8 => leaf(LeafPlan::UInt8, next_cache),
            A::UInt16 => leaf(LeafPlan::UInt16, next_cache),
            A::UInt32 => leaf(LeafPlan::UInt32, next_cache),
            A::UInt64 => leaf(LeafPlan::UInt64, next_cache),
            A::Float16 => leaf(LeafPlan::Float16, next_cache),
            A::Float32 => leaf(LeafPlan::Float32, next_cache),
            A::Float64 => leaf(LeafPlan::Float64, next_cache),
            A::Date32 => leaf(LeafPlan::Date32, next_cache),
            A::Date64 => leaf(LeafPlan::Date64, next_cache),
            A::Time32(TimeUnit::Second) => leaf(LeafPlan::Time32Second, next_cache),
            A::Time32(TimeUnit::Millisecond) => leaf(LeafPlan::Time32Millisecond, next_cache),
            A::Time64(TimeUnit::Microsecond) => leaf(LeafPlan::Time64Microsecond, next_cache),
            A::Time64(TimeUnit::Nanosecond) => leaf(LeafPlan::Time64Nanosecond, next_cache),
            A::Duration(TimeUnit::Second) => leaf(LeafPlan::DurationSecond, next_cache),
            A::Duration(TimeUnit::Millisecond) => leaf(LeafPlan::DurationMillisecond, next_cache),
            A::Duration(TimeUnit::Microsecond) => leaf(LeafPlan::DurationMicrosecond, next_cache),
            A::Duration(TimeUnit::Nanosecond) => leaf(LeafPlan::DurationNanosecond, next_cache),
            A::Timestamp(unit, tz) => {
                let has_tz = tz.is_some();
                let plan = match unit {
                    TimeUnit::Second => LeafPlan::TimestampSecond { has_tz },
                    TimeUnit::Millisecond => LeafPlan::TimestampMillisecond { has_tz },
                    TimeUnit::Microsecond => LeafPlan::TimestampMicrosecond { has_tz },
                    TimeUnit::Nanosecond => LeafPlan::TimestampNanosecond { has_tz },
                };
                leaf(plan, next_cache)
            }
            A::Decimal32(..) if PrimitiveArray::<Decimal32Type>::is_compatible(data_type) => {
                leaf(LeafPlan::Decimal32, next_cache)
            }
            A::Decimal64(..) if PrimitiveArray::<Decimal64Type>::is_compatible(data_type) => {
                leaf(LeafPlan::Decimal64, next_cache)
            }
            A::Decimal128(..) if PrimitiveArray::<Decimal128Type>::is_compatible(data_type) => {
                leaf(LeafPlan::Decimal128, next_cache)
            }
            A::Decimal256(..) if PrimitiveArray::<Decimal256Type>::is_compatible(data_type) => {
                leaf(LeafPlan::Decimal256, next_cache)
            }
            A::Interval(IntervalUnit::YearMonth) => leaf(LeafPlan::IntervalYearMonth, next_cache),
            A::Interval(IntervalUnit::DayTime) => leaf(LeafPlan::IntervalDayTime, next_cache),
            A::Interval(IntervalUnit::MonthDayNano) => {
                leaf(LeafPlan::IntervalMonthDayNano, next_cache)
            }
            A::Binary => leaf(LeafPlan::Binary, next_cache),
            A::Utf8 => leaf(LeafPlan::Utf8, next_cache),
            A::LargeBinary => leaf(LeafPlan::LargeBinary, next_cache),
            A::LargeUtf8 => leaf(LeafPlan::LargeUtf8, next_cache),
            A::BinaryView => leaf(LeafPlan::BinaryView, next_cache),
            A::Utf8View => leaf(LeafPlan::Utf8View, next_cache),
            A::FixedSizeBinary(w) if usize::try_from(*w).is_ok() => {
                leaf(LeafPlan::FixedSizeBinary(*w), next_cache)
            }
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
            A::FixedSizeList(field, size) if usize::try_from(*size).is_ok() => {
                Self::FixedSizeList {
                    field: Arc::clone(field),
                    size: *size,
                    child: Box::new(Self::for_type_with_depth(
                        field.data_type(),
                        child_remaining,
                        next_cache,
                    )),
                }
            }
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

/// Converts a single column (flat or nested) using its pre-computed
/// [`ColumnPlan`] and per-leaf [`SharedBufCache`] slice, bypassing depth
/// checks, compatibility checks, and `DataType::clone` on non-parameterized
/// primitives.
#[inline]
fn convert_planned<const TRUSTED: bool>(
    plan: &ColumnPlan,
    column: IrColumn,
    data_type: &A,
    dict_cache: &mut DictionaryCache,
    buf_caches: &mut [SharedBufCache],
) -> Result<ArrayRef> {
    match plan {
        ColumnPlan::Complex {
            remaining,
            cache_idx,
        } => convert::<TRUSTED>(
            column,
            data_type,
            *remaining,
            dict_cache,
            buf_caches.get_mut(*cache_idx),
        ),
        ColumnPlan::Leaf { plan, cache_idx } => convert_leaf_planned::<TRUSTED>(
            *plan,
            column,
            data_type,
            buf_caches.get_mut(*cache_idx),
        ),
        ColumnPlan::Struct { fields, children } => {
            let (data, offset, len, nulls) = column.into_parts();
            let C::Struct(ir_children) = data else {
                return Err(invalid());
            };
            if ir_children.len() != children.len() {
                return Err(invalid());
            }
            let nulls = nulls.map(|n| validity::<TRUSTED>(n, None));
            let mut out = Vec::with_capacity(ir_children.len());
            for ((child_col, child_plan), field) in
                ir_children.into_iter().zip(children).zip(fields.iter())
            {
                out.push(convert_planned::<TRUSTED>(
                    child_plan,
                    child_col.slice(offset, len)?,
                    field.data_type(),
                    dict_cache,
                    buf_caches,
                )?);
            }
            Ok(Arc::new(build_struct::<TRUSTED>(fields, out, nulls, len)?))
        }
        ColumnPlan::List {
            field,
            large,
            view,
            child,
        } => {
            let (data, offset, len, nulls) = column.into_parts();
            let nulls = nulls.map(|n| validity::<TRUSTED>(n, None));
            match (*large, *view, data) {
                (
                    false,
                    false,
                    C::List {
                        offsets: Offsets::I32(o),
                        sizes: None,
                        child: ir_child,
                    },
                ) => {
                    let values = convert_planned::<TRUSTED>(
                        child,
                        *ir_child,
                        field.data_type(),
                        dict_cache,
                        buf_caches,
                    )?;
                    build_list::<TRUSTED, i32>(field, o, None, values, offset, len, nulls)
                }
                (
                    true,
                    false,
                    C::List {
                        offsets: Offsets::I64(o),
                        sizes: None,
                        child: ir_child,
                    },
                ) => {
                    let values = convert_planned::<TRUSTED>(
                        child,
                        *ir_child,
                        field.data_type(),
                        dict_cache,
                        buf_caches,
                    )?;
                    build_list::<TRUSTED, i64>(field, o, None, values, offset, len, nulls)
                }
                (
                    false,
                    true,
                    C::List {
                        offsets: Offsets::I32(o),
                        sizes: Some(Offsets::I32(s)),
                        child: ir_child,
                    },
                ) => {
                    let values = convert_planned::<TRUSTED>(
                        child,
                        *ir_child,
                        field.data_type(),
                        dict_cache,
                        buf_caches,
                    )?;
                    build_list::<TRUSTED, i32>(field, o, Some(s), values, offset, len, nulls)
                }
                (
                    true,
                    true,
                    C::List {
                        offsets: Offsets::I64(o),
                        sizes: Some(Offsets::I64(s)),
                        child: ir_child,
                    },
                ) => {
                    let values = convert_planned::<TRUSTED>(
                        child,
                        *ir_child,
                        field.data_type(),
                        dict_cache,
                        buf_caches,
                    )?;
                    build_list::<TRUSTED, i64>(field, o, Some(s), values, offset, len, nulls)
                }
                _ => Err(invalid()),
            }
        }
        ColumnPlan::FixedSizeList { field, size, child } => {
            let (data, offset, len, nulls) = column.into_parts();
            let C::FixedSizeList {
                size: ir_size,
                child: ir_child,
            } = data
            else {
                return Err(invalid());
            };
            if usize::try_from(*size) != Ok(ir_size) {
                return Err(invalid());
            }
            let nulls = nulls.map(|n| validity::<TRUSTED>(n, None));
            let child_offset = offset.checked_mul(ir_size).ok_or_else(invalid)?;
            let child_len = len.checked_mul(ir_size).ok_or_else(invalid)?;
            let values = convert_planned::<TRUSTED>(
                child,
                ir_child.slice(child_offset, child_len)?,
                field.data_type(),
                dict_cache,
                buf_caches,
            )?;
            build_fixed_size_list::<TRUSTED>(field, *size, values, nulls, len)
        }
        ColumnPlan::Map {
            entries,
            fields,
            sorted,
            key,
            value,
        } => {
            let (data, offset, len, nulls) = column.into_parts();
            let C::List {
                offsets: Offsets::I32(o),
                sizes: None,
                child,
            } = data
            else {
                return Err(invalid());
            };
            let nulls = nulls.map(|n| validity::<TRUSTED>(n, None));
            let offsets = self::offsets::<TRUSTED, i32>(o, offset, len, None)?;
            let (child_data, child_offset, child_len, child_nulls) = child.into_parts();
            let C::Struct(mut entry_children) = child_data else {
                return Err(invalid());
            };
            if entry_children.len() != 2 {
                return Err(invalid());
            }
            let val_col = entry_children.pop().ok_or_else(invalid)?;
            let key_col = entry_children.pop().ok_or_else(invalid)?;
            let keys = convert_planned::<TRUSTED>(
                key,
                key_col.slice(child_offset, child_len)?,
                fields[0].data_type(),
                dict_cache,
                buf_caches,
            )?;
            let vals = convert_planned::<TRUSTED>(
                value,
                val_col.slice(child_offset, child_len)?,
                fields[1].data_type(),
                dict_cache,
                buf_caches,
            )?;
            let child_nulls = child_nulls.map(|n| validity::<TRUSTED>(n, None));
            let entries_struct =
                build_struct::<TRUSTED>(fields, vec![keys, vals], child_nulls, child_len)?;
            build_map::<TRUSTED>(entries, *sorted, offsets, entries_struct, nulls)
        }
    }
}

#[inline]
fn convert_leaf_planned<const TRUSTED: bool>(
    plan: LeafPlan,
    column: IrColumn,
    data_type: &A,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef> {
    let (data, offset, len, nulls) = column.into_parts();
    let nulls = nulls.map(|n| validity::<TRUSTED>(n, None));

    macro_rules! flat_prim {
        ($t:ty, buffer = $v:expr) => {
            Arc::new(primitive_unchecked_type::<TRUSTED, $t>(
                scalar_from_buffer($v, offset, len)?,
                len,
                nulls,
            )?)
        };
        ($t:ty, param = $v:expr) => {{
            let array = primitive_unchecked_type::<TRUSTED, $t>(
                scalar_cached($v, offset, len, buf_cache)?,
                len,
                nulls,
            )?;
            if *data_type != <$t as ArrowPrimitiveType>::DATA_TYPE {
                Arc::new(array.with_data_type(data_type.clone()))
            } else {
                Arc::new(array)
            }
        }};
        ($t:ty, param_buffer = $v:expr) => {{
            let array = primitive_unchecked_type::<TRUSTED, $t>(
                scalar_from_buffer($v, offset, len)?,
                len,
                nulls,
            )?;
            if *data_type != <$t as ArrowPrimitiveType>::DATA_TYPE {
                Arc::new(array.with_data_type(data_type.clone()))
            } else {
                Arc::new(array)
            }
        }};
        ($t:ty, $v:expr) => {
            Arc::new(primitive_unchecked_type::<TRUSTED, $t>(
                scalar_cached($v, offset, len, buf_cache)?,
                len,
                nulls,
            )?)
        };
    }

    let array: ArrayRef = match (plan, data) {
        (LeafPlan::Null, C::Null) => Arc::new(NullArray::new(len)),
        (LeafPlan::Boolean, C::Boolean(values)) => {
            let values = BooleanBuffer::new(buffer_cached(values, buf_cache), offset, len);
            let array = if TRUSTED {
                debug_assert!(nulls.as_ref().is_none_or(|n| n.len() == len));
                // SAFETY: value and validity windows have the same length.
                unsafe { BooleanArray::new_unchecked(values, nulls) }
            } else {
                BooleanArray::new(values, nulls)
            };
            Arc::new(array)
        }
        (LeafPlan::Int8, C::Int8(v)) => flat_prim!(Int8Type, v),
        (LeafPlan::Int16, C::Int16(v)) => flat_prim!(Int16Type, v),
        (LeafPlan::Int32, C::Int32(v)) => flat_prim!(Int32Type, v),
        (LeafPlan::Int64, C::Int64(v)) => flat_prim!(Int64Type, v),
        (LeafPlan::UInt8, C::UInt8(v)) => flat_prim!(UInt8Type, v),
        (LeafPlan::UInt16, C::UInt16(v)) => flat_prim!(UInt16Type, v),
        (LeafPlan::UInt32, C::UInt32(v)) => flat_prim!(UInt32Type, v),
        (LeafPlan::UInt64, C::UInt64(v)) => flat_prim!(UInt64Type, v),
        (LeafPlan::Float16, C::UInt16(v)) => {
            flat_prim!(Float16Type, buffer = buffer_cached(v, buf_cache))
        }
        (LeafPlan::Float32, C::Float32(v)) => flat_prim!(Float32Type, v),
        (LeafPlan::Float64, C::Float64(v)) => flat_prim!(Float64Type, v),
        (LeafPlan::Date32, C::Int32(v)) => flat_prim!(Date32Type, v),
        (LeafPlan::Date64, C::Int64(v)) => flat_prim!(Date64Type, v),
        (LeafPlan::Time32Second, C::Int32(v)) => flat_prim!(Time32SecondType, v),
        (LeafPlan::Time32Millisecond, C::Int32(v)) => flat_prim!(Time32MillisecondType, v),
        (LeafPlan::Time64Microsecond, C::Int64(v)) => flat_prim!(Time64MicrosecondType, v),
        (LeafPlan::Time64Nanosecond, C::Int64(v)) => flat_prim!(Time64NanosecondType, v),
        (LeafPlan::DurationSecond, C::Int64(v)) => flat_prim!(DurationSecondType, v),
        (LeafPlan::DurationMillisecond, C::Int64(v)) => flat_prim!(DurationMillisecondType, v),
        (LeafPlan::DurationMicrosecond, C::Int64(v)) => flat_prim!(DurationMicrosecondType, v),
        (LeafPlan::DurationNanosecond, C::Int64(v)) => flat_prim!(DurationNanosecondType, v),
        (LeafPlan::TimestampSecond { has_tz: false }, C::Int64(v)) => {
            flat_prim!(TimestampSecondType, v)
        }
        (LeafPlan::TimestampSecond { has_tz: true }, C::Int64(v)) => {
            flat_prim!(TimestampSecondType, param = v)
        }
        (LeafPlan::TimestampMillisecond { has_tz: false }, C::Int64(v)) => {
            flat_prim!(TimestampMillisecondType, v)
        }
        (LeafPlan::TimestampMillisecond { has_tz: true }, C::Int64(v)) => {
            flat_prim!(TimestampMillisecondType, param = v)
        }
        (LeafPlan::TimestampMicrosecond { has_tz: false }, C::Int64(v)) => {
            flat_prim!(TimestampMicrosecondType, v)
        }
        (LeafPlan::TimestampMicrosecond { has_tz: true }, C::Int64(v)) => {
            flat_prim!(TimestampMicrosecondType, param = v)
        }
        (LeafPlan::TimestampNanosecond { has_tz: false }, C::Int64(v)) => {
            flat_prim!(TimestampNanosecondType, v)
        }
        (LeafPlan::TimestampNanosecond { has_tz: true }, C::Int64(v)) => {
            flat_prim!(TimestampNanosecondType, param = v)
        }
        (LeafPlan::Decimal32, C::Int32(v)) => flat_prim!(Decimal32Type, param = v),
        (LeafPlan::Decimal64, C::Int64(v)) => flat_prim!(Decimal64Type, param = v),
        (LeafPlan::Decimal128, C::Int128(v)) => flat_prim!(Decimal128Type, param = v),
        (LeafPlan::Decimal256, C::Int256(v)) => {
            const {
                assert!(size_of::<Int256>() == size_of::<i256>());
                assert!(align_of::<Int256>() == align_of::<i256>());
                assert!(std::mem::offset_of!(Int256, low) == 0);
                assert!(std::mem::offset_of!(Int256, high) == size_of::<u128>());
            }
            flat_prim!(
                Decimal256Type,
                param_buffer = layout_buffer_cached(v, buf_cache)
            )
        }
        (LeafPlan::IntervalYearMonth, C::Int32(v)) => flat_prim!(IntervalYearMonthType, v),
        (LeafPlan::IntervalDayTime, C::DayTime(v)) => {
            const {
                assert!(size_of::<DayTime>() == size_of::<IntervalDayTime>());
                assert!(align_of::<DayTime>() == align_of::<IntervalDayTime>());
                assert!(
                    std::mem::offset_of!(DayTime, milliseconds)
                        == std::mem::offset_of!(IntervalDayTime, milliseconds)
                );
            }
            flat_prim!(
                IntervalDayTimeType,
                buffer = layout_buffer_cached(v, buf_cache)
            )
        }
        (LeafPlan::IntervalMonthDayNano, C::MonthDayNano(v)) => {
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
            flat_prim!(
                IntervalMonthDayNanoType,
                buffer = layout_buffer_cached(v, buf_cache)
            )
        }
        (
            LeafPlan::Binary,
            C::Binary {
                offsets: Offsets::I32(o),
                values,
            },
        ) => {
            return byte_array::<TRUSTED, BinaryType>(o, values, offset, len, nulls, buf_cache);
        }
        (
            LeafPlan::Utf8,
            C::Binary {
                offsets: Offsets::I32(o),
                values,
            },
        ) => {
            return byte_array::<TRUSTED, Utf8Type>(o, values, offset, len, nulls, buf_cache);
        }
        (
            LeafPlan::LargeBinary,
            C::Binary {
                offsets: Offsets::I64(o),
                values,
            },
        ) => {
            return byte_array::<TRUSTED, LargeBinaryType>(
                o, values, offset, len, nulls, buf_cache,
            );
        }
        (
            LeafPlan::LargeUtf8,
            C::Binary {
                offsets: Offsets::I64(o),
                values,
            },
        ) => {
            return byte_array::<TRUSTED, LargeUtf8Type>(o, values, offset, len, nulls, buf_cache);
        }
        (LeafPlan::BinaryView, C::View { views, buffers }) => {
            return view_array::<TRUSTED, BinaryViewType>(
                views, buffers, offset, len, nulls, buf_cache,
            );
        }
        (LeafPlan::Utf8View, C::View { views, buffers }) => {
            return view_array::<TRUSTED, StringViewType>(
                views, buffers, offset, len, nulls, buf_cache,
            );
        }
        (LeafPlan::FixedSizeBinary(w), C::FixedSizeBinary { width, values })
            if usize::try_from(w) == Ok(width) =>
        {
            let values =
                buffer_cached(values, buf_cache).slice_with_length(offset * width, len * width);
            let array = if TRUSTED {
                debug_assert!(
                    FixedSizeBinaryArray::try_new_with_len(w, values.clone(), nulls.clone(), len)
                        .is_ok()
                );
                // SAFETY: IR checked the storage length; the byte window
                // contains exactly the declared number of fixed-width rows.
                unsafe { FixedSizeBinaryArray::new_unchecked(w, values, nulls, len) }
            } else {
                FixedSizeBinaryArray::try_new_with_len(w, values, nulls, len)
                    .map_err(arrow_error)?
            };
            Arc::new(array)
        }
        _ => return Err(invalid()),
    };
    Ok(array)
}

fn convert<const TRUSTED: bool>(
    column: IrColumn,
    data_type: &A,
    remaining: usize,
    cache: &mut DictionaryCache,
    mut buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef> {
    let remaining = next_depth(remaining)?;
    let (data, offset, len, nulls) = column.into_parts();
    let nulls = nulls.map(|n| validity::<TRUSTED>(n, None));
    macro_rules! prim {
        ($t:ty, buffer = $v:expr) => {
            Arc::new(primitive::<TRUSTED, $t>(
                data_type,
                scalar_from_buffer($v, offset, len)?,
                len,
                nulls,
            )?)
        };
        ($t:ty, $v:expr) => {
            Arc::new(primitive::<TRUSTED, $t>(
                data_type,
                scalar_cached($v, offset, len, buf_cache.as_deref_mut())?,
                len,
                nulls,
            )?)
        };
    }
    macro_rules! window {
        () => {
            Window {
                remaining,
                offset,
                len,
                nulls,
            }
        };
    }
    let array: ArrayRef = match (data_type, data) {
        (A::Null, C::Null) => Arc::new(NullArray::new(len)),
        (A::Boolean, C::Boolean(values)) => {
            let values = BooleanBuffer::new(buffer_cached(values, buf_cache), offset, len);
            let array = if TRUSTED {
                debug_assert!(nulls.as_ref().is_none_or(|n| n.len() == len));
                // SAFETY: value and validity windows have the same length.
                unsafe { BooleanArray::new_unchecked(values, nulls) }
            } else {
                BooleanArray::new(values, nulls)
            };
            Arc::new(array)
        }
        (A::Int8, C::Int8(v)) => prim!(Int8Type, v),
        (A::Int16, C::Int16(v)) => prim!(Int16Type, v),
        (A::Int32, C::Int32(v)) => prim!(Int32Type, v),
        (A::Int64, C::Int64(v)) => prim!(Int64Type, v),
        (A::UInt8, C::UInt8(v)) => prim!(UInt8Type, v),
        (A::UInt16, C::UInt16(v)) => prim!(UInt16Type, v),
        (A::UInt32, C::UInt32(v)) => prim!(UInt32Type, v),
        (A::UInt64, C::UInt64(v)) => prim!(UInt64Type, v),
        (A::Float16, C::UInt16(v)) => {
            prim!(Float16Type, buffer = buffer_cached(v, buf_cache))
        }
        (A::Float32, C::Float32(v)) => prim!(Float32Type, v),
        (A::Float64, C::Float64(v)) => prim!(Float64Type, v),
        (A::Date32, C::Int32(v)) => prim!(Date32Type, v),
        (A::Date64, C::Int64(v)) => prim!(Date64Type, v),
        (A::Decimal32(..), C::Int32(v)) => prim!(Decimal32Type, v),
        (A::Decimal64(..), C::Int64(v)) => prim!(Decimal64Type, v),
        (A::Decimal128(..), C::Int128(v)) => prim!(Decimal128Type, v),
        (A::Decimal256(..), C::Int256(v)) => {
            // Both layouts are repr(C), with an unsigned low limb followed
            // by a signed high limb. No byte swap or allocation retyping.
            const {
                assert!(size_of::<Int256>() == size_of::<i256>());
                assert!(align_of::<Int256>() == align_of::<i256>());
                assert!(std::mem::offset_of!(Int256, low) == 0);
                assert!(std::mem::offset_of!(Int256, high) == size_of::<u128>());
            }
            prim!(Decimal256Type, buffer = layout_buffer_cached(v, buf_cache))
        }
        (A::Interval(IntervalUnit::YearMonth), C::Int32(v)) => {
            prim!(IntervalYearMonthType, v)
        }
        (A::Interval(IntervalUnit::DayTime), C::DayTime(v)) => {
            const {
                assert!(size_of::<DayTime>() == size_of::<IntervalDayTime>());
                assert!(align_of::<DayTime>() == align_of::<IntervalDayTime>());
                assert!(
                    std::mem::offset_of!(DayTime, milliseconds)
                        == std::mem::offset_of!(IntervalDayTime, milliseconds)
                );
            }
            prim!(
                IntervalDayTimeType,
                buffer = layout_buffer_cached(v, buf_cache)
            )
        }
        (A::Interval(IntervalUnit::MonthDayNano), C::MonthDayNano(v)) => {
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
            prim!(
                IntervalMonthDayNanoType,
                buffer = layout_buffer_cached(v, buf_cache)
            )
        }
        (A::Time32(TimeUnit::Second), C::Int32(v)) => prim!(Time32SecondType, v),
        (A::Time32(TimeUnit::Millisecond), C::Int32(v)) => prim!(Time32MillisecondType, v),
        (A::Time64(TimeUnit::Microsecond), C::Int64(v)) => prim!(Time64MicrosecondType, v),
        (A::Time64(TimeUnit::Nanosecond), C::Int64(v)) => prim!(Time64NanosecondType, v),
        (A::Duration(unit), C::Int64(v)) => match unit {
            TimeUnit::Second => prim!(DurationSecondType, v),
            TimeUnit::Millisecond => prim!(DurationMillisecondType, v),
            TimeUnit::Microsecond => prim!(DurationMicrosecondType, v),
            TimeUnit::Nanosecond => prim!(DurationNanosecondType, v),
        },
        (A::Timestamp(unit, _), C::Int64(v)) => match unit {
            TimeUnit::Second => prim!(TimestampSecondType, v),
            TimeUnit::Millisecond => prim!(TimestampMillisecondType, v),
            TimeUnit::Microsecond => prim!(TimestampMicrosecondType, v),
            TimeUnit::Nanosecond => prim!(TimestampNanosecondType, v),
        },
        (
            A::Binary,
            C::Binary {
                offsets: Offsets::I32(o),
                values,
            },
        ) => return byte_array::<TRUSTED, BinaryType>(o, values, offset, len, nulls, buf_cache),
        (
            A::Utf8,
            C::Binary {
                offsets: Offsets::I32(o),
                values,
            },
        ) => return byte_array::<TRUSTED, Utf8Type>(o, values, offset, len, nulls, buf_cache),
        (
            A::LargeBinary,
            C::Binary {
                offsets: Offsets::I64(o),
                values,
            },
        ) => {
            return byte_array::<TRUSTED, LargeBinaryType>(
                o, values, offset, len, nulls, buf_cache,
            );
        }
        (
            A::LargeUtf8,
            C::Binary {
                offsets: Offsets::I64(o),
                values,
            },
        ) => return byte_array::<TRUSTED, LargeUtf8Type>(o, values, offset, len, nulls, buf_cache),
        (A::BinaryView, C::View { views, buffers }) => {
            return view_array::<TRUSTED, BinaryViewType>(
                views, buffers, offset, len, nulls, buf_cache,
            );
        }
        (A::Utf8View, C::View { views, buffers }) => {
            return view_array::<TRUSTED, StringViewType>(
                views, buffers, offset, len, nulls, buf_cache,
            );
        }
        (A::FixedSizeBinary(w), C::FixedSizeBinary { width, values })
            if usize::try_from(*w) == Ok(width) =>
        {
            let values =
                buffer_cached(values, buf_cache).slice_with_length(offset * width, len * width);
            let array = if TRUSTED {
                debug_assert!(
                    FixedSizeBinaryArray::try_new_with_len(*w, values.clone(), nulls.clone(), len)
                        .is_ok()
                );
                // SAFETY: IR checked the storage length; the byte window
                // contains exactly the declared number of fixed-width rows.
                unsafe { FixedSizeBinaryArray::new_unchecked(*w, values, nulls, len) }
            } else {
                FixedSizeBinaryArray::try_new_with_len(*w, values, nulls, len)
                    .map_err(arrow_error)?
            };
            Arc::new(array)
        }
        (
            A::List(f),
            C::List {
                offsets: Offsets::I32(o),
                sizes: None,
                child,
            },
        ) => return list::<TRUSTED, i32>(f, o, None, *child, window!(), cache),
        (
            A::LargeList(f),
            C::List {
                offsets: Offsets::I64(o),
                sizes: None,
                child,
            },
        ) => return list::<TRUSTED, i64>(f, o, None, *child, window!(), cache),
        (
            A::ListView(f),
            C::List {
                offsets: Offsets::I32(o),
                sizes: Some(Offsets::I32(s)),
                child,
            },
        ) => return list::<TRUSTED, i32>(f, o, Some(s), *child, window!(), cache),
        (
            A::LargeListView(f),
            C::List {
                offsets: Offsets::I64(o),
                sizes: Some(Offsets::I64(s)),
                child,
            },
        ) => return list::<TRUSTED, i64>(f, o, Some(s), *child, window!(), cache),
        (A::FixedSizeList(field, n), C::FixedSizeList { size, child })
            if usize::try_from(*n) == Ok(size) =>
        {
            let offset = offset.checked_mul(size).ok_or_else(invalid)?;
            let count = len.checked_mul(size).ok_or_else(invalid)?;
            let child = convert::<TRUSTED>(
                child.slice(offset, count)?,
                field.data_type(),
                remaining,
                cache,
                None,
            )?;
            return build_fixed_size_list::<TRUSTED>(field, *n, child, nulls, len);
        }
        (A::Struct(fields), C::Struct(children)) if fields.len() == children.len() => {
            let mut out = Vec::with_capacity(children.len());
            for (child, field) in children.into_iter().zip(fields.iter()) {
                out.push(convert::<TRUSTED>(
                    child.slice(offset, len)?,
                    field.data_type(),
                    remaining,
                    cache,
                    None,
                )?);
            }
            Arc::new(build_struct::<TRUSTED>(fields, out, nulls, len)?)
        }
        (
            A::Map(field, sorted),
            C::List {
                offsets: Offsets::I32(o),
                sizes: None,
                child,
            },
        ) => {
            let offsets = offsets::<TRUSTED, i32>(o, offset, len, None)?;
            let entries = convert::<TRUSTED>(*child, field.data_type(), remaining, cache, None)?;
            let entries = entries
                .as_any()
                .downcast_ref::<StructArray>()
                .ok_or_else(invalid)?
                .clone();
            return build_map::<TRUSTED>(field, *sorted, offsets, entries, nulls);
        }
        (A::Dictionary(kt, vt), C::Dictionary { keys, values }) => {
            let values = cache.values::<TRUSTED>(values, vt, remaining)?;
            return dictionary::<TRUSTED>(*keys, values, kt, window!());
        }
        (
            A::RunEndEncoded(ends_field, values_field),
            C::RunEndEncoded {
                run_ends: ends,
                values,
            },
        ) if nulls.is_none() => {
            let ends = convert::<TRUSTED>(*ends, ends_field.data_type(), remaining, cache, None)?;
            let values =
                convert::<TRUSTED>(*values, values_field.data_type(), remaining, cache, None)?;
            macro_rules! run {
                ($t:ty) => {
                    return run_ends(
                        data_type,
                        ends.as_any()
                            .downcast_ref::<PrimitiveArray<$t>>()
                            .ok_or_else(invalid)?,
                        values.as_ref(),
                        offset,
                        len,
                    )
                };
            }
            match ends_field.data_type() {
                A::Int16 => run!(Int16Type),
                A::Int32 => run!(Int32Type),
                A::Int64 => run!(Int64Type),
                _ => return Err(invalid()),
            }
        }
        _ => return Err(invalid()),
    };
    Ok(array)
}

/// Converts a column to Arrow, validating its data and retaining its buffers.
pub fn column_to_arrow(column: IrColumn, data_type: &A) -> Result<ArrayRef> {
    convert::<false>(
        column,
        data_type,
        MAX_TYPE_DEPTH,
        &mut DictionaryCache::default(),
        None,
    )
}

/// Converts a batch to Arrow, validating its data and retaining its buffers.
pub fn batch_to_arrow(batch: IrBatch) -> Result<RecordBatch> {
    let schema = schema_to_arrow(batch.schema())?;
    batch_with_schema::<false>(batch, schema, &mut DictionaryCache::default())
}

fn finish_record_batch<const TRUSTED: bool>(
    schema: SchemaRef,
    columns: Vec<ArrayRef>,
    row_count: usize,
) -> Result<RecordBatch> {
    if TRUSTED {
        debug_assert!(
            RecordBatch::try_new_with_options(
                Arc::clone(&schema),
                columns.clone(),
                &RecordBatchOptions::new().with_row_count(Some(row_count))
            )
            .is_ok()
        );
        // SAFETY: reader batches validate shape and required top-level
        // columns; conversion uses the corresponding projected schema.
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

fn batch_with_schema<const TRUSTED: bool>(
    batch: IrBatch,
    schema: SchemaRef,
    cache: &mut DictionaryCache,
) -> Result<RecordBatch> {
    let (_, columns, row_count) = batch.into_parts();
    if columns.len() != schema.fields().len() {
        return Err(invalid());
    }
    let mut arrays = Vec::with_capacity(columns.len());
    for (column, field) in columns.into_iter().zip(schema.fields()) {
        arrays.push(convert::<TRUSTED>(
            column,
            field.data_type(),
            MAX_TYPE_DEPTH,
            cache,
            None,
        )?);
    }
    finish_record_batch::<TRUSTED>(schema, arrays, row_count)
}

fn batch_with_plans<const TRUSTED: bool>(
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
        arrays.push(convert_planned::<TRUSTED>(
            plan,
            column,
            field.data_type(),
            dict_cache,
            buf_caches,
        )?);
    }
    finish_record_batch::<TRUSTED>(schema, arrays, row_count)
}

#[cfg(test)]
mod tests {
    use arrow_array::{BinaryArray, Decimal256Array};

    use super::*;

    #[test]
    fn scalar_owned_window_keeps_the_original_values_allocation() {
        for (offset, len) in [(0, 4), (0, 0), (1, 2)] {
            let source = vec![1i64, 2, 3, 4];
            let ptr = source[offset..].as_ptr();
            let want = source[offset..offset + len].to_vec();
            let array = scalar(IrBuf::from_vec(source), offset, len).unwrap();
            assert_eq!(array.as_ptr(), ptr);
            assert_eq!(array.as_ref(), want);
        }
        let empty = scalar(IrBuf::from_vec(Vec::<i64>::new()), 0, 0).unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn preserves_row_count_in_an_empty_projection() {
        let schema = Arc::new(par1_ir::schema::IrSchema::new(vec![]));
        let batch = IrBatch::new(schema, vec![], 7).unwrap();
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
        let column = IrColumn::new(C::Int256(IrBuf::from_vec(data)), 1, 3, None).unwrap();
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
        let buffer = IrBuf::from_vec(b"-abxyz-".to_vec()).slice(1..6);
        let ptr = buffer.bytes().as_ptr();
        let data = C::Binary {
            offsets: Offsets::I32(IrBuf::from_vec(vec![0, 2, 5])),
            values: buffer,
        };
        let column = IrColumn::new(data, 1, 1, None).unwrap();
        let array = column_to_arrow(column, &A::Binary).unwrap();
        let array = array.as_any().downcast_ref::<BinaryArray>().unwrap();
        assert_eq!(array.value(0), b"xyz");
        assert_eq!(array.values().as_ptr(), ptr);
    }

    #[test]
    fn decoded_required_children_still_check_logical_nulls() {
        let child = IrColumn::new(C::Null, 0, 1, None).unwrap();
        let column = IrColumn::new(
            C::List {
                offsets: Offsets::I32(IrBuf::from_vec(vec![0, 1])),
                sizes: None,
                child: Box::new(child),
            },
            0,
            1,
            None,
        )
        .unwrap();
        let field = Arc::new(arrow_schema::Field::new("element", A::Null, false));
        assert!(
            convert::<true>(
                column,
                &A::List(field),
                MAX_TYPE_DEPTH,
                &mut DictionaryCache::default(),
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn dictionary_conversion_pins_multiply_owned_values_without_copying() {
        let data = vec![10, 20, 30];
        let ptr = data.as_ptr().wrapping_add(1);
        let values = Arc::new(IrColumn::new(C::Int32(IrBuf::from_vec(data)), 1, 2, None).unwrap());
        let keys = IrColumn::new(C::UInt8(IrBuf::from_vec(vec![1, 0])), 0, 2, None).unwrap();
        let column = IrColumn::new(
            C::Dictionary {
                keys: Box::new(keys),
                values: Arc::clone(&values),
            },
            0,
            2,
            None,
        )
        .unwrap();
        let ty = A::Dictionary(Box::new(A::UInt8), Box::new(A::Int32));
        let array = column_to_arrow(column, &ty).unwrap();
        drop(values);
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
        use par1_ir::schema::{IrField, IrType as D};

        let field = |name, ty, nullable| Box::new(IrField::new(name, ty, nullable));
        let schema = par1_ir::schema::IrSchema::new(
            [
                D::Null,
                D::Decimal256(76, 1),
                D::Utf8View,
                D::FixedSizeList(field("item", D::Int32, false), 2),
                D::Struct(vec![IrField::new("child", D::Utf8, false)]),
                D::ListView(field("item", D::UInt16, true)),
                D::Map(
                    field(
                        "entries",
                        D::Struct(vec![
                            IrField::new("key", D::Utf8, false),
                            IrField::new("value", D::Int32, true),
                        ]),
                        false,
                    ),
                    false,
                ),
                D::Dictionary(Box::new(D::UInt16), Box::new(D::LargeUtf8)),
                D::RunEndEncoded(
                    field("run_ends", D::Int16, false),
                    field("values", D::Int32, true),
                ),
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
                    column_to_arrow(IrColumn::new_null(ty, len).unwrap(), arrow_type).unwrap();
                let expected = arrow_array::new_null_array(arrow_type, len);
                assert_eq!(array.as_ref(), expected.as_ref(), "{ty}");
            }
        }
    }

    #[test]
    fn validating_conversion_rejects_invalid_utf8_and_offsets() {
        for (offsets, bytes) in [
            (vec![0, 1], vec![0xff]),
            (vec![1, 0], vec![b'a']),
            (vec![0, 2], vec![b'a']),
        ] {
            let data = C::Binary {
                offsets: Offsets::I32(IrBuf::from_vec(offsets)),
                values: IrBuf::from_vec(bytes),
            };
            let column = IrColumn::new(data, 0, 1, None).unwrap();
            assert!(column_to_arrow(column, &A::Utf8).is_err());
        }
    }
}
