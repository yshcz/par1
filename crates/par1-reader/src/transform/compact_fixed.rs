//! Fixed-width compaction loops shared by [`super::compact`].

use std::ops::Range;

use par1_format::errors::Result;
use par1_ir::buffer::{InitBuf, RawBuf, compact_bytes_in_place, compact_bytes_into};
use par1_ir::column::Scalar;
use par1_kernel::compact::{CompactPrimitive, compact_by_mask};

use super::common::{build_aligned_raw, invalid_layout, validate_runs, with_mask_chunks};
use crate::selection::MaskSlice;

/// Maximum uniquely-owned buffer capacity compacted in-place when `< 25%` of
/// entries survive; larger sparse allocations copy into a tight buffer.
pub(super) const INPLACE_SHRINK_BYTES: usize = 512 * 1024;

fn alloc_runs_aligned(
    src: &[u8],
    width: usize,
    align_log2: u8,
    runs: &[Range<usize>],
    out_len: usize,
) -> Result<RawBuf> {
    if align_log2 > 4 {
        return Err(invalid_layout());
    }
    let out_bytes = out_len.checked_mul(width).ok_or_else(invalid_layout)?;
    let align = 1usize << align_log2;
    if !out_bytes.is_multiple_of(align) {
        return Err(invalid_layout());
    }
    let mut out = InitBuf::try_with_capacity_aligned(out_bytes, align)?;
    for r in runs {
        let slice = src
            .get(r.start * width..r.end * width)
            .ok_or_else(invalid_layout)?;
        if slice.len() > out_bytes - out.len() {
            return Err(invalid_layout());
        }
        out.extend_from_slice(slice)?;
    }
    if out.len() != out_bytes {
        return Err(invalid_layout());
    }
    Ok(out.into_raw_buf())
}

/// Units up to which [`try_compact_runs_inplace_unit`] moves a run with
/// element copies instead of a `memmove` call.
const SHORT_RUN_UNITS: usize = 4;

fn try_compact_runs_inplace_unit<U: Scalar>(
    raw: RawBuf,
    width: usize,
    offset: usize,
    len: usize,
    runs: &[Range<usize>],
    out_len: usize,
) -> std::result::Result<RawBuf, RawBuf> {
    let keep_alloc =
        raw.allocation_size() <= INPLACE_SHRINK_BYTES || out_len.saturating_mul(4) >= len;
    if !keep_alloc {
        return Err(raw);
    }
    let mut vec = raw.try_into_vec::<U>()?;
    let unit = size_of::<U>();
    debug_assert!(width.is_multiple_of(unit));
    let lanes = width / unit;
    assert!(
        offset
            .checked_add(len)
            .and_then(|n| n.checked_mul(lanes))
            .is_some_and(|n| n <= vec.len())
    );
    let mut dst = 0usize;
    for r in runs {
        let count = r.end - r.start;
        if count != 0 {
            let src = offset + r.start;
            debug_assert!(dst <= src);
            if dst != src {
                let (s, d, n) = (src * lanes, dst * lanes, count * lanes);
                if n <= SHORT_RUN_UNITS && d < s {
                    // Ascending element copies match `copy_within` when the
                    // destination starts first, without a `memmove` call.
                    for i in 0..n {
                        vec[d + i] = vec[s + i];
                    }
                } else {
                    vec.copy_within(s..s + n, d);
                }
            }
            dst += count;
        }
    }
    vec.truncate(out_len * lanes);
    Ok(RawBuf::from_vec(vec))
}

/// Compacts a fixed-width buffer across `runs` totaling `out_len` rows,
/// rewriting uniquely-owned monotonic buffers in place when dense enough.
#[inline]
pub(super) fn compact_runs(
    raw: RawBuf,
    width: u32,
    align_log2: u8,
    offset: usize,
    len: usize,
    runs: &[Range<usize>],
    out_len: usize,
) -> Result<RawBuf> {
    let monotonic = validate_runs(runs, len, out_len)?;
    let w = width as usize;
    if w == 0 || out_len == 0 {
        return Ok(RawBuf::empty());
    }
    let raw = if monotonic {
        let attempt = match align_log2 {
            0 => try_compact_runs_inplace_unit::<u8>(raw, w, offset, len, runs, out_len),
            1 => try_compact_runs_inplace_unit::<u16>(raw, w, offset, len, runs, out_len),
            2 => try_compact_runs_inplace_unit::<u32>(raw, w, offset, len, runs, out_len),
            3 => try_compact_runs_inplace_unit::<u64>(raw, w, offset, len, runs, out_len),
            4 => try_compact_runs_inplace_unit::<u128>(raw, w, offset, len, runs, out_len),
            _ => return Err(invalid_layout()),
        };
        match attempt {
            Ok(in_place) => return Ok(in_place),
            Err(shared) => shared,
        }
    } else {
        raw
    };
    let src = &raw.as_bytes()[offset * w..(offset + len) * w];
    alloc_runs_aligned(src, w, align_log2, runs, out_len)
}

fn try_compact_inplace_unit<U: Scalar>(
    raw: RawBuf,
    width: usize,
    offset: usize,
    len: usize,
    mask: MaskSlice<'_>,
) -> std::result::Result<RawBuf, RawBuf> {
    let selected = mask.selected();
    let keep_alloc =
        raw.allocation_size() <= INPLACE_SHRINK_BYTES || selected.saturating_mul(4) >= len;
    if !keep_alloc {
        return Err(raw);
    }
    let mut vec = raw.try_into_vec::<U>()?;
    let unit = size_of::<U>();
    debug_assert!(width.is_multiple_of(unit));
    compact_inplace_bytes(U::as_pod_bytes_mut(&mut vec), width, offset, mask);
    vec.truncate(selected * (width / unit));
    Ok(RawBuf::from_vec(vec))
}

fn compact_aligned_kernel<T: CompactPrimitive + Scalar>(
    src_bytes: &[u8],
    len: usize,
    mask: MaskSlice<'_>,
) -> Result<Option<RawBuf>> {
    let Some(src) = T::try_from_pod_bytes(src_bytes) else {
        return Ok(None);
    };
    let mut out = Vec::<T>::new();
    let need = mask.selected().checked_add(8).ok_or_else(invalid_layout)?;
    out.try_reserve(need).map_err(|_| invalid_layout())?;
    let abs_bit = mask.bit_offset();
    if abs_bit.is_multiple_of(64) {
        let start = abs_bit / 64;
        let n_words = len.div_ceil(64);
        compact_by_mask(src, &mask.words()[start..start + n_words], &mut out);
    } else {
        let mut words = [0u64; 64];
        for (ci, chunk) in src.chunks(64 * 64).enumerate() {
            let base = ci * (64 * 64);
            let n_words = chunk.len().div_ceil(64);
            for (wi, slot) in words[..n_words].iter_mut().enumerate() {
                *slot = mask.word_at(base + wi * 64).0;
            }
            compact_by_mask(chunk, &words[..n_words], &mut out);
        }
    }
    Ok(Some(RawBuf::from_vec(out)))
}

/// Compacts a fixed-width buffer according to `mask`, rewriting uniquely-owned
/// allocations in place when dense enough.
#[inline]
pub(super) fn compact_fixed(
    raw: RawBuf,
    width: u32,
    align_log2: u8,
    offset: usize,
    len: usize,
    mask: MaskSlice<'_>,
) -> Result<RawBuf> {
    let w = width as usize;
    if w == 0 {
        return Ok(RawBuf::empty());
    }
    let raw = match align_log2 {
        0 => try_compact_inplace_unit::<u8>(raw, w, offset, len, mask),
        1 => try_compact_inplace_unit::<u16>(raw, w, offset, len, mask),
        2 => try_compact_inplace_unit::<u32>(raw, w, offset, len, mask),
        3 => try_compact_inplace_unit::<u64>(raw, w, offset, len, mask),
        4 => try_compact_inplace_unit::<u128>(raw, w, offset, len, mask),
        _ => return Err(invalid_layout()),
    };
    let raw = match raw {
        Ok(in_place) => return Ok(in_place),
        Err(shared) => shared,
    };
    let out_len = mask.selected();
    let out_bytes = out_len.checked_mul(w).ok_or_else(invalid_layout)?;
    let src = &raw.as_bytes()[offset * w..(offset + len) * w];
    if mask.avg_run_len() < 8.0 && align_log2 <= w.trailing_zeros() as u8 {
        let fast = match w {
            1 => compact_aligned_kernel::<u8>(src, len, mask)?,
            2 => compact_aligned_kernel::<u16>(src, len, mask)?,
            4 => compact_aligned_kernel::<u32>(src, len, mask)?,
            8 => compact_aligned_kernel::<u64>(src, len, mask)?,
            _ => None,
        };
        if let Some(compacted) = fast {
            return Ok(compacted);
        }
    }
    build_aligned_raw(out_bytes, align_log2, |dst| {
        copy_selected_fixed(src, w, mask, dst);
        Ok(())
    })
}

#[inline]
fn compact_inplace_runs(bytes: &mut [u8], width: usize, start: usize, mask: MaskSlice<'_>) {
    let mut dst = 0usize;
    for run in mask.iter_runs() {
        let src = start + run.start;
        let count = run.len();
        if dst != src && count != 0 {
            bytes.copy_within(src * width..(src + count) * width, dst * width);
        }
        dst += count;
    }
}

fn compact_inplace_bytes(bytes: &mut [u8], width: usize, start: usize, mask: MaskSlice<'_>) {
    assert!(
        start
            .checked_add(mask.len())
            .and_then(|n| n.checked_mul(width))
            .is_some_and(|n| n <= bytes.len())
    );
    if mask.avg_run_len() < 8.0 && matches!(width, 1 | 2 | 4 | 8 | 16 | 32) {
        with_mask_chunks(mask, |chunks| {
            let _ = compact_bytes_in_place(bytes, width, start, chunks);
        });
    } else {
        compact_inplace_runs(bytes, width, start, mask);
    }
}

fn copy_selected_fixed(src: &[u8], width: usize, mask: MaskSlice<'_>, mut dst: &mut [u8]) {
    assert!(
        mask.len()
            .checked_mul(width)
            .is_some_and(|n| n <= src.len())
    );
    assert!(
        mask.selected()
            .checked_mul(width)
            .is_some_and(|n| n <= dst.len())
    );
    if mask.avg_run_len() >= 8.0 || !matches!(width, 1 | 2 | 4 | 8 | 16 | 32) {
        for run in mask.iter_runs() {
            let bytes = run.len() * width;
            let (slot, rest) = dst.split_at_mut(bytes);
            slot.copy_from_slice(&src[run.start * width..run.end * width]);
            dst = rest;
        }
        return;
    }
    with_mask_chunks(mask, |chunks| {
        let _ = compact_bytes_into(src, width, chunks, dst);
    });
}

#[cfg(test)]
mod tests {
    use arrow_buffer::BooleanBuffer;

    use super::*;
    use crate::selection::WindowSelection;

    #[test]
    fn scattered_and_runs_compaction_matches_reference_across_widths() {
        let total = 210usize;
        let mask_words: [u64; 4] = [
            0x0F0F_0F0F_0F0F_0F0F, // overlap first word
            u64::MAX,              // full word bulk copy
            0x5555_5555_5555_5555, // non-overlapping split_at_mut word
            0x0000_0000_0003_FFFF, // remainder bits
        ];
        let bits: BooleanBuffer = (0..total)
            .map(|i| (mask_words[i / 64] >> (i % 64)) & 1 != 0)
            .collect();
        let sel = WindowSelection::from_boolean_buffer(&bits);
        let mask = sel.as_mask_slice().unwrap();

        for width in [1usize, 2, 4, 8, 16, 32] {
            let src: Vec<u8> = (0..total * width)
                .map(|i| ((i * 31 + width * 7) & 0xFF) as u8)
                .collect();
            let expected: Vec<u8> = (0..total)
                .filter(|&i| (mask_words[i / 64] >> (i % 64)) & 1 != 0)
                .flat_map(|i| src[i * width..(i + 1) * width].iter().copied())
                .collect();

            // Out-of-place scattered copy.
            let mut dst = vec![0u8; mask.selected() * width];
            copy_selected_fixed(&src, width, mask, &mut dst);
            assert_eq!(dst, expected);

            // In-place scattered copy (offset == 0).
            let mut inplace = src.clone();
            compact_inplace_bytes(&mut inplace, width, 0, mask);
            assert_eq!(&inplace[..expected.len()], expected.as_slice());

            // In-place scattered copy (offset > 0).
            let pad = 13usize;
            let mut padded = vec![0xAAu8; pad * width];
            padded.extend_from_slice(&src);
            compact_inplace_bytes(&mut padded, width, pad, mask);
            assert_eq!(&padded[..expected.len()], expected.as_slice());

            // Aligned runs allocation via InitBuf.
            let align_log2 = width.trailing_zeros().min(4) as u8;
            let runs = [0..5, 19..27, 100..150];
            let out_len: usize = runs.iter().map(Range::len).sum();
            let out_buf = alloc_runs_aligned(&src, width, align_log2, &runs, out_len).unwrap();
            let expected_runs: Vec<u8> = runs
                .iter()
                .flat_map(|r| src[r.start * width..r.end * width].iter().copied())
                .collect();
            assert_eq!(out_buf.as_bytes(), expected_runs.as_slice());
        }
    }
}
