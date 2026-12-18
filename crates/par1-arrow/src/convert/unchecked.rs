//! Zero-copy constructors bridging validated `par1-ir` leaves into Arrow's
//! unchecked array builders without repeating O(n) payload validation scans.

use std::sync::Arc;

use arrow_array::types::{
    ArrowDictionaryKeyType, ByteArrayType, ByteViewType, Int8Type, Int16Type, Int32Type, Int64Type,
    UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    ArrayRef, DictionaryArray, GenericByteArray, GenericByteViewArray, OffsetSizeTrait,
    PrimitiveArray,
};
use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer};
use arrow_schema::DataType as A;
use par1_format::errors::Result;
use par1_ir::buffer::IrBuf;
use par1_ir::column::{DictKeys, Dictionary, Scalar};
use par1_ir::offset::{Offset, Offsets};
use par1_ir::values::{ByteMode, ByteValues, ByteViews};

use super::buffers::{invalid, raw_shared_buf, raw_to_buffer, typed_to_scalar, window_range};
use super::state::{SharedBufCache, raw_shared_cached};

#[inline]
pub(super) fn offsets_buffer<O: OffsetSizeTrait + Offset + Scalar>(
    offsets: Offsets<O>,
    win: Option<(usize, usize)>,
) -> Result<OffsetBuffer<O>> {
    let (buf, offset, len) = offsets.into_parts();
    let (offset, len) = window_range(offset, len, win)?;
    let values = typed_to_scalar(
        buf,
        offset,
        len.checked_add(1).ok_or_else(invalid)?,
        raw_shared_buf,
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
    Ok(offsets)
}

#[inline]
pub(super) fn byte_array<T, M>(
    leaf: ByteValues<T::Offset, M>,
    nulls: Option<NullBuffer>,
    win: Option<(usize, usize)>,
    buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef>
where
    T: ByteArrayType<Native = M::Slice>,
    T::Offset: Offset + Scalar,
    M: ByteMode,
{
    let (offsets, values) = leaf.into_parts();
    let offsets = offsets_buffer(offsets, win)?;
    if nulls.as_ref().is_some_and(|n| n.len() != offsets.len() - 1) {
        return Err(invalid());
    }
    let values = raw_to_buffer::<u8>(values, |raw| raw_shared_cached(raw, buf_cache));
    debug_assert!(
        GenericByteArray::<T>::try_new(offsets.clone(), values.clone(), nulls.clone()).is_ok()
    );
    // SAFETY: [invariant] `ByteValues<T::Offset, M>` seals monotonic in-bounds
    // offsets and, when `M` is `Utf8` (`T::Native = str`), valid UTF-8 on every
    // span; `nulls` length matched above.
    #[expect(
        unsafe_code,
        reason = "reuse validated byte offsets and UTF-8 without O(n) rescan"
    )]
    let array = unsafe { GenericByteArray::<T>::new_unchecked(offsets, values, nulls) };
    Ok(Arc::new(array))
}

#[inline]
pub(super) fn view_array<T, M>(
    leaf: ByteViews<M>,
    nulls: Option<NullBuffer>,
    win: Option<(usize, usize)>,
    mut buf_cache: Option<&mut SharedBufCache>,
) -> Result<ArrayRef>
where
    T: ByteViewType<Native = M::Slice>,
    M: ByteMode,
{
    let (views, buffers, offset, len) = leaf.into_parts();
    let (offset, len) = window_range(offset, len, win)?;
    let views = typed_to_scalar(views, offset, len, raw_shared_buf)?;
    let buffers: Arc<[Buffer]> = buffers
        .into_iter()
        .map(|b| raw_to_buffer::<u8>(b, |raw| raw_shared_cached(raw, buf_cache.as_deref_mut())))
        .collect();
    if nulls.as_ref().is_some_and(|n| n.len() != len) {
        return Err(invalid());
    }
    debug_assert!(
        GenericByteViewArray::<T>::try_new(views.clone(), Arc::clone(&buffers), nulls.clone())
            .is_ok()
    );
    // SAFETY: [invariant] `ByteViews<M>` seals view lengths, inline
    // zero-padding, prefix bytes, buffer bounds, and (when `M` is `Utf8`,
    // `T::Native = str`) valid UTF-8; `nulls` length matched above.
    #[expect(
        unsafe_code,
        reason = "reuse validated byte views and UTF-8 without O(n) rescan"
    )]
    let array = unsafe { GenericByteViewArray::<T>::new_unchecked(views, buffers, nulls) };
    Ok(Arc::new(array))
}

#[inline]
fn dict_array<K>(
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
    let keys = PrimitiveArray::<K>::new(
        typed_to_scalar(raw_keys, offset, len, raw_shared_buf)?,
        nulls,
    );
    debug_assert!(DictionaryArray::<K>::try_new(keys.clone(), Arc::clone(&values)).is_ok());
    // SAFETY: [invariant] only invoked by `dictionary_array` with keys
    // extracted from a sealed `Dictionary` after checking `values.len() ==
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
pub(super) fn dictionary_array(
    leaf: Dictionary,
    nulls: Option<NullBuffer>,
    key_type: &A,
    win: Option<(usize, usize)>,
    values: ArrayRef,
) -> Result<ArrayRef> {
    let (keys, dict_values, offset, len) = leaf.into_parts();
    let (offset, len) = window_range(offset, len, win)?;
    if values.len() != dict_values.len() || nulls.as_ref().is_some_and(|n| n.len() != len) {
        return Err(invalid());
    }
    match (key_type, keys) {
        (A::Int8, DictKeys::I8(v)) => dict_array::<Int8Type>(v, offset, len, nulls, values),
        (A::Int16, DictKeys::I16(v)) => dict_array::<Int16Type>(v, offset, len, nulls, values),
        (A::Int32, DictKeys::I32(v)) => dict_array::<Int32Type>(v, offset, len, nulls, values),
        (A::Int64, DictKeys::I64(v)) => dict_array::<Int64Type>(v, offset, len, nulls, values),
        (A::UInt8, DictKeys::U8(v)) => dict_array::<UInt8Type>(v, offset, len, nulls, values),
        (A::UInt16, DictKeys::U16(v)) => dict_array::<UInt16Type>(v, offset, len, nulls, values),
        (A::UInt32, DictKeys::U32(v)) => dict_array::<UInt32Type>(v, offset, len, nulls, values),
        (A::UInt64, DictKeys::U64(v)) => dict_array::<UInt64Type>(v, offset, len, nulls, values),
        _ => Err(invalid()),
    }
}
