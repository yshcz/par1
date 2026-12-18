//! Checked allocation helpers and offset/width utilities shared by buffer
//! writers.

use par1_format::errors::{ParquetError, Result};
use par1_ir::{Offset, Pod};

/// Returns `true` when `T`'s byte width matches one of the width-erased
/// scalar kernels (`1, 2, 4, 8, 12, 16, 32` bytes).
#[inline(always)]
pub(crate) const fn is_erased_width<T: Pod>() -> bool {
    matches!(size_of::<T>(), 1 | 2 | 4 | 8 | 12 | 16 | 32)
}

#[cold]
pub(crate) fn alloc_error(what: std::fmt::Arguments<'_>) -> ParquetError {
    ParquetError::general_fmt(format_args!("cannot allocate {what}"))
}

/// Reserves room for `additional` more elements in `v`, or returns an error
/// if the size overflows or the allocation fails.
#[inline]
pub(crate) fn reserve<T>(v: &mut Vec<T>, additional: usize) -> Result<()> {
    if v.capacity() - v.len() >= additional {
        return Ok(());
    }
    v.try_reserve(additional)
        .map_err(|e| alloc_error(format_args!("{additional} values: {e}")))
}

/// The largest offset `O` holds.
#[inline(always)]
pub(crate) fn max_offset<O: Offset>() -> usize {
    if O::IS_LARGE {
        usize::try_from(i64::MAX).unwrap_or(usize::MAX)
    } else {
        i32::MAX as usize
    }
}

/// The number of value bytes that may follow `base` bytes in an array of
/// offsets `O`, at most `max_bytes`.
pub(crate) fn offset_room<O: Offset>(base: usize, max_bytes: usize) -> usize {
    max_offset::<O>().saturating_sub(base).min(max_bytes)
}

#[cold]
pub(crate) fn stale_offsets<O>(last: Option<usize>, base: usize) -> ParquetError {
    match last {
        Some(last) if last != base => ParquetError::invalid_input_fmt(format_args!(
            "offsets end at {:?}, not at the {base} bytes of values",
            Some(last)
        )),
        _ => ParquetError::invalid_input_fmt(format_args!(
            "{base} bytes of values overflow {}-bit offsets",
            8 * size_of::<O>()
        )),
    }
}

#[cold]
pub(crate) fn past_source(len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!("value of {len} bytes past its source"))
}

/// Computes `len + count * stride`, panicking on arithmetic overflow.
#[inline(always)]
pub(crate) fn checked_window(len: usize, count: usize, stride: usize) -> usize {
    count
        .checked_mul(stride)
        .and_then(|total| len.checked_add(total))
        .expect("InitCursor length overflow")
}

/// Whether a test can expect [`reserve`] to fail for a size that fits
/// `isize::MAX` bytes but no memory. Natively the allocator refuses it; Miri
/// stops with "resource exhaustion" instead. Sizes past `isize::MAX` fail
/// before allocating, under Miri too.
#[cfg(test)]
pub(crate) const HUGE_RESERVATIONS_FAIL: bool = !cfg!(miri);
