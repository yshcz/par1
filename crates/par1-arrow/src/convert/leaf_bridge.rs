//! Safe zero-copy constructors bridging validated `par1-ir` witness types into
//! Arrow buffers and arrays without repeating O(n) payload validation scans.
//!
//! [`SharedBufCache`] lives in this module because the unchecked Arrow
//! builders below rely on buffer caching preserving the exact backing byte
//! identity of each sealed `RawBuf`.

use std::sync::Arc;

use arrow_array::types::{
    ArrowDictionaryKeyType, BinaryViewType, ByteArrayType, Int8Type, Int16Type, Int32Type,
    Int64Type, StringViewType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, GenericByteArray, GenericByteViewArray, GenericListViewArray,
    OffsetSizeTrait, PrimitiveArray,
};
use arrow_buffer::{
    ArrowNativeType, BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer,
};
use arrow_schema::{ArrowError, DataType as A, FieldRef};
use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::column::{DictKeys, Dictionary, Scalar, SharedDict};
use par1_ir::offset::{ListViewRanges, Offset, Offsets};
use par1_ir::{BinaryValues, BinaryViews, Utf8Values, Utf8Views, Validity};

#[inline]
pub(super) fn arrow_error(error: ArrowError) -> ParquetError {
    ParquetError::general(error.to_string())
}

#[inline]
pub(super) fn invalid() -> ParquetError {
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
pub(super) struct SharedBufCache {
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
pub(super) fn raw_shared_cached(values: RawBuf, buf_cache: Option<&mut SharedBufCache>) -> Buffer {
    match buf_cache {
        Some(cache) => cache.get_or_insert(values),
        None => raw_shared(values),
    }
}

#[inline]
pub(super) fn raw_buffer_cached<T: ArrowNativeType + Scalar>(
    values: RawBuf,
    buf_cache: Option<&mut SharedBufCache>,
) -> Buffer {
    match values.try_into_vec::<T>() {
        Ok(vec) => Buffer::from_vec(vec),
        Err(raw) => raw_shared_cached(raw, buf_cache),
    }
}

#[inline]
pub(super) fn raw_scalar_cached<T: ArrowNativeType + Scalar>(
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
pub(super) fn typed_scalar_cached<T: ArrowNativeType + Scalar>(
    values: IrBuf<T>,
    offset: usize,
    len: usize,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ScalarBuffer<T>> {
    raw_scalar_cached(values.into_raw(), offset, len, buf_cache)
}

#[inline]
pub(super) fn scalar_from_buffer<T: ArrowNativeType>(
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
pub(super) fn apply_window(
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
pub(super) fn validity(nulls: Validity, buf_cache: Option<&mut SharedBufCache>) -> NullBuffer {
    let (bits, offset, len, count) = nulls.into_parts();
    let bits = BooleanBuffer::new(raw_buffer_cached::<u8>(bits, buf_cache), offset, len);
    if let Some(count) = count {
        let null_count = count.get();
        debug_assert_eq!(len - bits.count_set_bits(), null_count);
        // SAFETY: [invariant] `Validity` maintains an exact cached null count
        // and clears it whenever sliced lazily without recounting.
        #[expect(
            unsafe_code,
            reason = "reuse validated null count without rescanning validity bitmap"
        )]
        unsafe {
            NullBuffer::new_unchecked(bits, null_count)
        }
    } else {
        NullBuffer::new(bits)
    }
}

#[inline]
pub(super) fn offsets_buffer<O: OffsetSizeTrait + Offset + Scalar>(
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
    // SAFETY: [invariant] `Offsets<O>` seals a non-empty window of
    // non-negative, monotonically non-decreasing offsets, preserved under any
    // subwindow.
    #[expect(
        unsafe_code,
        reason = "reuse validated Offsets<O> monotonicity without O(n) rescan"
    )]
    let offsets = unsafe { OffsetBuffer::new_unchecked(values) };
    Ok((offsets, nulls.map(|n| validity(n, None))))
}

#[inline]
fn byte_array_inner<T: ByteArrayType>(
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
    if nulls.as_ref().is_some_and(|n| n.len() != offsets.len() - 1) {
        return Err(invalid());
    }
    let values = raw_buffer_cached::<u8>(values, buf_cache);
    debug_assert!(
        GenericByteArray::<T>::try_new(offsets.clone(), values.clone(), nulls.clone()).is_ok()
    );
    // SAFETY: [invariant] only invoked by `binary_array` (with `BinaryValues`)
    // and `utf8_array` (with `Utf8Values`), which seal monotonic in-bounds
    // offsets and valid UTF-8 on every span, and `nulls` length matched above.
    #[expect(
        unsafe_code,
        reason = "reuse validated byte offsets and UTF-8 without O(n) rescan"
    )]
    let array = unsafe { GenericByteArray::<T>::new_unchecked(offsets, values, nulls) };
    Ok(Arc::new(array))
}

#[inline]
pub(super) fn binary_array<T: ByteArrayType<Native = [u8]>>(
    leaf: BinaryValues<T::Offset>,
    nulls: Option<Validity>,
    win: Option<(usize, usize)>,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef>
where
    T::Offset: Offset + Scalar,
{
    let (offsets, values) = leaf.into_parts();
    byte_array_inner::<T>(offsets, values, nulls, win, buf_cache)
}

#[inline]
pub(super) fn utf8_array<T: ByteArrayType<Native = str>>(
    leaf: Utf8Values<T::Offset>,
    nulls: Option<Validity>,
    win: Option<(usize, usize)>,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef>
where
    T::Offset: Offset + Scalar,
{
    let (offsets, values) = leaf.into_parts();
    byte_array_inner::<T>(offsets, values, nulls, win, buf_cache)
}

#[inline]
fn view_array_inner<T: arrow_array::types::ByteViewType>(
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
    if nulls.as_ref().is_some_and(|n| n.len() != len) {
        return Err(invalid());
    }
    debug_assert!(
        GenericByteViewArray::<T>::try_new(views.clone(), Arc::clone(&buffers), nulls.clone())
            .is_ok()
    );
    // SAFETY: [invariant] only invoked by `binary_view_array` (with
    // `BinaryViews`) and `utf8_view_array` (with `Utf8Views`), which seal view
    // lengths, inline zero-padding, prefix bytes, buffer bounds, and UTF-8,
    // and `nulls` length matched above.
    #[expect(
        unsafe_code,
        reason = "reuse validated byte views and UTF-8 without O(n) rescan"
    )]
    let array = unsafe { GenericByteViewArray::<T>::new_unchecked(views, buffers, nulls) };
    Ok(Arc::new(array))
}

#[inline]
pub(super) fn binary_view_array(
    leaf: BinaryViews,
    nulls: Option<Validity>,
    win: Option<(usize, usize)>,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef> {
    let (views, buffers, offset, len) = leaf.into_parts();
    view_array_inner::<BinaryViewType>(views, buffers, offset, len, nulls, win, buf_cache)
}

#[inline]
pub(super) fn utf8_view_array(
    leaf: Utf8Views,
    nulls: Option<Validity>,
    win: Option<(usize, usize)>,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef> {
    let (views, buffers, offset, len) = leaf.into_parts();
    view_array_inner::<StringViewType>(views, buffers, offset, len, nulls, win, buf_cache)
}

#[inline]
pub(super) fn build_list_view<O: OffsetSizeTrait + Offset + Scalar>(
    field: &FieldRef,
    ranges: ListViewRanges<O>,
    values: ArrayRef,
    nulls: Option<Validity>,
    win: Option<(usize, usize)>,
) -> Result<ArrayRef> {
    let (raw_off, raw_size, offset, len, child_len) = ranges.into_parts();
    let (offset, len, nulls) = apply_window(offset, len, nulls, win)?;
    let offsets = typed_scalar_cached(raw_off, offset, len, None)?;
    let sizes = typed_scalar_cached(raw_size, offset, len, None)?;
    let nulls = nulls.map(|n| validity(n, None));
    let array = if (field.is_nullable() || values.logical_null_count() == 0)
        && values.data_type() == field.data_type()
        && values.len() >= child_len
        && nulls.as_ref().is_none_or(|n| n.len() == len)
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
        // SAFETY: [invariant] `ListViewRanges<O>` guarantees non-negative
        // offset/size pairs staying within `child_len`, and the guard above
        // confirms `values.len() >= child_len`, matching validity length,
        // element type equality, and required-field nullability.
        #[expect(
            unsafe_code,
            reason = "reuse validated ListViewRanges<O> without O(n) rescan"
        )]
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

#[inline]
fn build_dict_array<K>(
    raw_keys: IrBuf<K::Native>,
    offset: usize,
    len: usize,
    nulls: Option<NullBuffer>,
    values: ArrayRef,
) -> Result<ArrayRef>
where
    K: ArrowDictionaryKeyType,
    K::Native: Scalar,
{
    let keys = PrimitiveArray::<K>::new(typed_scalar_cached(raw_keys, offset, len, None)?, nulls);
    debug_assert!(DictionaryArray::<K>::try_new(keys.clone(), Arc::clone(&values)).is_ok());
    // SAFETY: [invariant] only invoked by `dictionary` with keys extracted
    // from a sealed `Dictionary` after checking `values.len() ==
    // dict_values.len()` and `nulls.len() == len`, guaranteeing every non-null
    // key within `offset..offset + len` indexes `0..values.len()`.
    #[expect(
        unsafe_code,
        reason = "reuse validated Dictionary key bounds without O(n) rescan"
    )]
    let array = unsafe { DictionaryArray::<K>::new_unchecked(keys, values) };
    Ok(Arc::new(array))
}

#[inline]
pub(super) fn dictionary(
    leaf: Dictionary,
    key_nulls: Option<Validity>,
    key_type: &A,
    win: Option<(usize, usize)>,
    resolve_values: impl FnOnce(&SharedDict) -> Result<ArrayRef>,
) -> Result<ArrayRef> {
    let (keys, dict_values, offset, len) = leaf.into_parts();
    let (offset, len, key_nulls) = apply_window(offset, len, key_nulls, win)?;
    let values = resolve_values(&dict_values)?;
    if values.len() != dict_values.len() {
        return Err(invalid());
    }
    let nulls = key_nulls.map(|n| validity(n, None));
    if nulls.as_ref().is_some_and(|n| n.len() != len) {
        return Err(invalid());
    }
    match (key_type, keys) {
        (A::Int8, DictKeys::I8(v)) => build_dict_array::<Int8Type>(v, offset, len, nulls, values),
        (A::Int16, DictKeys::I16(v)) => {
            build_dict_array::<Int16Type>(v, offset, len, nulls, values)
        }
        (A::Int32, DictKeys::I32(v)) => {
            build_dict_array::<Int32Type>(v, offset, len, nulls, values)
        }
        (A::Int64, DictKeys::I64(v)) => {
            build_dict_array::<Int64Type>(v, offset, len, nulls, values)
        }
        (A::UInt8, DictKeys::U8(v)) => build_dict_array::<UInt8Type>(v, offset, len, nulls, values),
        (A::UInt16, DictKeys::U16(v)) => {
            build_dict_array::<UInt16Type>(v, offset, len, nulls, values)
        }
        (A::UInt32, DictKeys::U32(v)) => {
            build_dict_array::<UInt32Type>(v, offset, len, nulls, values)
        }
        (A::UInt64, DictKeys::U64(v)) => {
            build_dict_array::<UInt64Type>(v, offset, len, nulls, values)
        }
        _ => Err(invalid()),
    }
}
