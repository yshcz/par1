//! Shared safe types, allocation wrappers, and offset helpers used across
//! `col_ops` gather, compaction, and raw buffer modules.

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::RawBuf;
use par1_ir::column::Scalar;
use par1_ir::values::{BinaryValues, Utf8Values};
use par1_ir::{IrColumn, IrData, Offset, Validity};

/// A contiguous slice of rows from a validated column, or `None` for padding.
#[derive(Clone, Copy)]
pub(crate) struct Span<'a> {
    pub(crate) source: Option<(&'a IrColumn, usize)>,
    pub(crate) len: usize,
}

#[cold]
#[inline(never)]
pub(super) fn invalid() -> ParquetError {
    ParquetError::general("column layout or range does not match the gather")
}

#[cold]
#[inline(never)]
pub(super) fn invalid_layout() -> ParquetError {
    ParquetError::general("column layout does not match compaction")
}

#[cold]
#[inline(never)]
fn reserve_err(additional: usize, e: std::collections::TryReserveError) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "cannot allocate {additional} gathered values: {e}"
    ))
}

#[inline]
pub(crate) fn reserve<T>(values: &mut Vec<T>, additional: usize) -> Result<()> {
    values
        .try_reserve_exact(additional)
        .map_err(|e| reserve_err(additional, e))
}

fn alloc_zeroed_aligned<U: Scalar + Default>(
    byte_len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<()>,
) -> Result<RawBuf> {
    let unit = size_of::<U>();
    if !byte_len.is_multiple_of(unit) {
        return Err(invalid());
    }
    let count = byte_len / unit;
    let mut buf = Vec::<U>::new();
    reserve(&mut buf, count)?;
    buf.resize(count, U::default());
    fill(U::as_pod_bytes_mut(&mut buf))?;
    Ok(RawBuf::from_vec(buf))
}

/// Allocates a zero-initialized [`RawBuf`] of `byte_len` bytes aligned to
/// `1 << align_log2` and passes it to `fill` when `byte_len > 0`.
pub(crate) fn build_aligned_raw(
    byte_len: usize,
    align_log2: u8,
    fill: impl FnOnce(&mut [u8]) -> Result<()>,
) -> Result<RawBuf> {
    if byte_len == 0 {
        return Ok(RawBuf::empty());
    }
    match align_log2 {
        0 => alloc_zeroed_aligned::<u8>(byte_len, fill),
        1 => alloc_zeroed_aligned::<u16>(byte_len, fill),
        2 => alloc_zeroed_aligned::<u32>(byte_len, fill),
        3 => alloc_zeroed_aligned::<u64>(byte_len, fill),
        4 => alloc_zeroed_aligned::<u128>(byte_len, fill),
        _ => Err(invalid()),
    }
}

/// Signed list/byte offset integer supported by gather, compact, and coalesce.
pub(crate) trait GatherOffset: Offset + Scalar {
    fn from_len(len: usize) -> Result<Self>;
    fn checked_add_len(self, delta: usize) -> Result<Self>;
    fn max_usize() -> usize;
    fn bytes_parts(data: &IrData, is_utf8: bool) -> Option<(&[Self], &[u8])>;
    fn list_parts(data: &IrData) -> Option<(&[Self], &IrColumn)>;
    fn list_view_parts(data: &IrData) -> Option<(&[Self], &[Self], &IrColumn)>;
    fn into_utf8_column(leaf: Utf8Values<Self>, validity: Option<Validity>) -> Result<IrColumn>;
    fn into_binary_column(leaf: BinaryValues<Self>, validity: Option<Validity>)
    -> Result<IrColumn>;
}

impl GatherOffset for i32 {
    #[inline]
    fn from_len(len: usize) -> Result<Self> {
        Self::try_from(len).map_err(|_| {
            ParquetError::invalid_input_fmt(format_args!("offset {len} exceeds i32::MAX"))
        })
    }

    #[inline]
    fn checked_add_len(self, delta: usize) -> Result<Self> {
        let sum = self
            .as_usize()
            .checked_add(delta)
            .ok_or_else(|| ParquetError::invalid_input("i32 offset overflow"))?;
        Self::from_len(sum)
    }

    #[inline]
    fn max_usize() -> usize {
        Self::MAX as usize
    }

    #[inline]
    fn bytes_parts(data: &IrData, is_utf8: bool) -> Option<(&[Self], &[u8])> {
        let bin = match (data, is_utf8) {
            (IrData::Binary(leaf), false) => leaf,
            (IrData::Utf8(leaf), true) => leaf.as_binary(),
            _ => return None,
        };
        Some((bin.offsets().as_slice(), bin.values().as_bytes()))
    }

    #[inline]
    fn list_parts(data: &IrData) -> Option<(&[Self], &IrColumn)> {
        match data {
            IrData::List { offsets, child } => Some((offsets.as_slice(), child.as_ref())),
            _ => None,
        }
    }

    #[inline]
    fn list_view_parts(data: &IrData) -> Option<(&[Self], &[Self], &IrColumn)> {
        match data {
            IrData::ListView { ranges, child } => {
                Some((ranges.offsets_slice(), ranges.sizes_slice(), child.as_ref()))
            }
            _ => None,
        }
    }

    #[inline]
    fn into_utf8_column(leaf: Utf8Values<Self>, validity: Option<Validity>) -> Result<IrColumn> {
        Ok(IrColumn::from_utf8(leaf, validity)?)
    }

    #[inline]
    fn into_binary_column(
        leaf: BinaryValues<Self>,
        validity: Option<Validity>,
    ) -> Result<IrColumn> {
        Ok(IrColumn::from_binary(leaf, validity)?)
    }
}

impl GatherOffset for i64 {
    #[inline]
    fn from_len(len: usize) -> Result<Self> {
        Self::try_from(len).map_err(|_| {
            ParquetError::invalid_input_fmt(format_args!("offset {len} exceeds i64::MAX"))
        })
    }

    #[inline]
    fn checked_add_len(self, delta: usize) -> Result<Self> {
        let sum = self
            .as_usize()
            .checked_add(delta)
            .ok_or_else(|| ParquetError::invalid_input("i64 offset overflow"))?;
        Self::from_len(sum)
    }

    #[inline]
    fn max_usize() -> usize {
        Self::MAX as usize
    }

    #[inline]
    fn bytes_parts(data: &IrData, is_utf8: bool) -> Option<(&[Self], &[u8])> {
        let bin = match (data, is_utf8) {
            (IrData::LargeBinary(leaf), false) => leaf,
            (IrData::LargeUtf8(leaf), true) => leaf.as_binary(),
            _ => return None,
        };
        Some((bin.offsets().as_slice(), bin.values().as_bytes()))
    }

    #[inline]
    fn list_parts(data: &IrData) -> Option<(&[Self], &IrColumn)> {
        match data {
            IrData::LargeList { offsets, child } => Some((offsets.as_slice(), child.as_ref())),
            _ => None,
        }
    }

    #[inline]
    fn list_view_parts(data: &IrData) -> Option<(&[Self], &[Self], &IrColumn)> {
        match data {
            IrData::LargeListView { ranges, child } => {
                Some((ranges.offsets_slice(), ranges.sizes_slice(), child.as_ref()))
            }
            _ => None,
        }
    }

    #[inline]
    fn into_utf8_column(leaf: Utf8Values<Self>, validity: Option<Validity>) -> Result<IrColumn> {
        Ok(IrColumn::from_large_utf8(leaf, validity)?)
    }

    #[inline]
    fn into_binary_column(
        leaf: BinaryValues<Self>,
        validity: Option<Validity>,
    ) -> Result<IrColumn> {
        Ok(IrColumn::from_large_binary(leaf, validity)?)
    }
}

/// Projects `BinaryView` or `Utf8View` storage as `(is_utf8, views, buffers)`.
#[inline]
pub(crate) fn view_parts(data: &IrData) -> Option<(bool, &[u128], &[RawBuf])> {
    match data {
        IrData::BinaryView(leaf) => Some((false, leaf.as_slice(), leaf.buffers())),
        IrData::Utf8View(leaf) => {
            let bin = leaf.as_binary();
            Some((true, bin.as_slice(), bin.buffers()))
        }
        _ => None,
    }
}

/// Re-bases `source[start..=start + len]` onto the end of `out` (which must
/// already contain its leading offset) and returns the referenced source range.
pub(crate) fn append_list_offsets<O: GatherOffset>(
    source: &[O],
    start: usize,
    len: usize,
    out: &mut Vec<O>,
) -> Result<Range<usize>> {
    if len == 0 {
        return Ok(0..0);
    }
    let window = source.get(start..=start + len).ok_or_else(invalid)?;
    let first = window[0].as_usize();
    let last = window[len].as_usize();
    let base = *out.last().expect("offsets buffer seeded with zero");
    let _ = base.checked_add_len(last - first)?;
    for &raw in &window[1..] {
        out.push(base.checked_add_len(raw.as_usize() - first)?);
    }
    Ok(first..last)
}

/// Checks that every run lies inside `0..len` and their lengths sum to
/// `out_len`, returning whether the runs are monotonically non-overlapping.
pub(super) fn validate_runs(runs: &[Range<usize>], len: usize, out_len: usize) -> Result<bool> {
    let mut prev_end = 0usize;
    let mut monotonic = true;
    let mut sum = 0usize;
    for r in runs {
        if r.end < r.start || r.end > len {
            return Err(invalid_layout());
        }
        if r.start < prev_end {
            monotonic = false;
        }
        prev_end = r.end;
        sum = sum
            .checked_add(r.end - r.start)
            .ok_or_else(invalid_layout)?;
    }
    if sum != out_len {
        return Err(invalid_layout());
    }
    Ok(monotonic)
}
