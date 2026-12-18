//! Safe buffer ownership transfer, scalar slicing, window projection, and
//! error helpers shared by Arrow conversion modules.

use arrow_buffer::{ArrowNativeType, BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};
use arrow_schema::ArrowError;
use par1_format::errors::{ParquetError, Result};
use par1_ir::Validity;
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::column::Scalar;

#[inline]
pub(super) fn arrow_error(error: ArrowError) -> ParquetError {
    ParquetError::general(error.to_string())
}

#[inline]
pub(super) fn invalid() -> ParquetError {
    ParquetError::general("IR column storage does not match the Arrow type")
}

#[inline]
pub(super) fn raw_to_buffer<T: ArrowNativeType + Scalar>(
    values: RawBuf,
    make_shared: impl FnOnce(RawBuf) -> Buffer,
) -> Buffer {
    match values.try_into_vec::<T>() {
        Ok(vec) => Buffer::from_vec(vec),
        Err(raw) => make_shared(raw),
    }
}

#[inline]
pub(super) fn raw_to_scalar<T: ArrowNativeType + Scalar>(
    values: RawBuf,
    offset: usize,
    len: usize,
    make_shared: impl FnOnce(RawBuf) -> Buffer,
) -> Result<ScalarBuffer<T>> {
    if offset == 0 && len.checked_mul(size_of::<T>()) == Some(values.len()) {
        match values.try_into_vec::<T>() {
            Ok(vec) => Ok(ScalarBuffer::from(vec)),
            Err(raw) => scalar_from_buffer(make_shared(raw), 0, len),
        }
    } else {
        scalar_from_buffer(raw_to_buffer::<T>(values, make_shared), offset, len)
    }
}

#[inline]
pub(super) fn typed_to_scalar<T: ArrowNativeType + Scalar>(
    values: IrBuf<T>,
    offset: usize,
    len: usize,
    make_shared: impl FnOnce(RawBuf) -> Buffer,
) -> Result<ScalarBuffer<T>> {
    raw_to_scalar(values.into_raw(), offset, len, make_shared)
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
pub(super) fn raw_shared_buf(values: RawBuf) -> Buffer {
    let bytes = values
        .as_bytes_if_bytes()
        .unwrap_or_else(|| bytes::Bytes::from_owner(values));
    Buffer::from(bytes)
}

#[inline]
pub(super) fn validity(nulls: Validity) -> NullBuffer {
    let (bits, offset, len, _count) = nulls.into_parts();
    let bits = BooleanBuffer::new(raw_to_buffer::<u8>(bits, raw_shared_buf), offset, len);
    NullBuffer::new(bits)
}

#[inline]
pub(super) fn window_range(
    offset: usize,
    len: usize,
    win: Option<(usize, usize)>,
) -> Result<(usize, usize)> {
    let Some((rel_off, rel_len)) = win else {
        return Ok((offset, len));
    };
    if rel_off.checked_add(rel_len).is_none_or(|end| end > len) {
        return Err(invalid());
    }
    Ok((offset + rel_off, rel_len))
}

#[inline]
pub(super) fn window_nulls(
    nulls: Option<Validity>,
    len: usize,
    win: Option<(usize, usize)>,
) -> Result<Option<NullBuffer>> {
    let nulls = match (nulls, win) {
        (Some(v), Some((rel_off, rel_len))) => {
            if rel_off.checked_add(rel_len).is_none_or(|end| end > len) {
                return Err(invalid());
            }
            v.into_slice_lazy(rel_off, rel_len).map_err(|_| invalid())?
        }
        (v, _) => v,
    };
    Ok(nulls.map(validity))
}

#[inline]
pub(super) fn apply_window(
    offset: usize,
    len: usize,
    nulls: Option<Validity>,
    win: Option<(usize, usize)>,
) -> Result<(usize, usize, Option<NullBuffer>)> {
    let (offset, next_len) = window_range(offset, len, win)?;
    let nulls = window_nulls(nulls, len, win)?;
    Ok((offset, next_len, nulls))
}
