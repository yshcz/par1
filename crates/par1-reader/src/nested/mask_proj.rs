//! Bitmask accumulation, gap scanning, level compaction, and level-to-value
//! mask projection helpers shared across nested leaf selective paths.

use par1_format::errors::Result;
use par1_ir::bit::low_bits;

use crate::selection::MaskSlice;

/// Levels decoded or batched per block.
pub(super) const SCAN_BLOCK: usize = 4096;

/// Metadata for a buffered batch of at most [`SCAN_BLOCK`] repeated levels
/// flushed by [`LevelWalk`].
pub(super) struct LevelBlock {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) rows: usize,
    pub(super) sel_rows: usize,
    pub(super) sel_levels: usize,
}

/// Consumer receiving batched level blocks or oversized single-row spans from
/// [`LevelWalk`].
pub(super) trait LevelWalkSink {
    fn flush_block(&mut self, block: LevelBlock, bits: &mut [u64; SCAN_BLOCK / 64]) -> Result<()>;

    fn flush_span(&mut self, start: usize, end: usize, rows: usize, selected: bool) -> Result<()>;
}

/// Stack walker for up to [`SCAN_BLOCK`] repeated levels during masked
/// selective decoding of a repeated leaf.
pub(super) struct LevelWalk {
    pub(super) start: usize,
    pub(super) rows: usize,
    pub(super) sel_rows: usize,
    pub(super) sel_levels: usize,
    pub(super) bits: [u64; SCAN_BLOCK / 64],
}

impl LevelWalk {
    #[inline]
    pub(super) fn new(start: usize) -> Self {
        Self {
            start,
            rows: 0,
            sel_rows: 0,
            sel_levels: 0,
            bits: [0u64; SCAN_BLOCK / 64],
        }
    }

    #[inline]
    pub(super) fn flush(&mut self, sink: &mut impl LevelWalkSink, cur: usize) -> Result<()> {
        if cur > self.start {
            sink.flush_block(
                LevelBlock {
                    start: self.start,
                    end: cur,
                    rows: self.rows,
                    sel_rows: self.sel_rows,
                    sel_levels: self.sel_levels,
                },
                &mut self.bits,
            )?;
            self.start = cur;
            self.rows = 0;
            self.sel_rows = 0;
            self.sel_levels = 0;
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn record_row(
        &mut self,
        sink: &mut impl LevelWalkSink,
        cur: usize,
        row_end: usize,
        want: bool,
    ) -> Result<()> {
        let rlen = row_end - cur;
        if row_end - self.start > SCAN_BLOCK {
            self.flush(sink, cur)?;
            if rlen > SCAN_BLOCK {
                sink.flush_span(cur, row_end, 1, want)?;
                self.start = row_end;
                return Ok(());
            }
        }
        if want {
            set_bit_range(&mut self.bits, cur - self.start, rlen);
            self.sel_rows += 1;
            self.sel_levels += rlen;
        }
        self.rows += 1;
        Ok(())
    }
}

/// ORs the low `count` (`<= 64`) bits of `bits` into `words` starting at bit
/// `start` (`start + count <= words.len() * 64`).
#[inline(always)]
pub(super) fn or_bits_at(words: &mut [u64], start: usize, bits: u64, count: usize) {
    debug_assert!(count <= 64 && start + count <= words.len() * 64);
    let wi = start >> 6;
    let bi = start & 63;
    words[wi] |= bits << bi;
    if bi + count > 64 {
        words[wi + 1] |= bits >> (64 - bi);
    }
}

/// Sets `count` consecutive bits starting at `start` in `words`.
#[inline(always)]
fn set_bit_range(words: &mut [u64], start: usize, count: usize) {
    if count == 0 {
        return;
    }
    let first_word = start >> 6;
    let first_bit = start & 63;
    if count <= 64 - first_bit {
        words[first_word] |= low_bits(count as u32) << first_bit;
        return;
    }
    set_bit_range_multi(words, start, count);
}

#[inline(never)]
fn set_bit_range_multi(words: &mut [u64], start: usize, count: usize) {
    let end = start + count;
    let first_word = start >> 6;
    let first_bit = start & 63;
    let last_word = (end - 1) >> 6;
    let last_bit = (end - 1) & 63;
    words[first_word] |= u64::MAX << first_bit;
    for w in &mut words[first_word + 1..last_word] {
        *w = u64::MAX;
    }
    words[last_word] |= low_bits((last_bit + 1) as u32);
}

/// Scans forward from `row` up to `max_scan` rows looking for a clustered gap
/// of at least 128 consecutive unselected rows, returning the row distance to
/// the start of that gap so masked repeated decoding avoids eagerly unpacking
/// trailing unselected levels into the gap.
#[inline]
pub(super) fn rows_before_zero_word(
    mask: &MaskSlice<'_>,
    row: usize,
    max_scan: usize,
) -> Option<usize> {
    let total_rem = mask.len().saturating_sub(row);
    let limit = total_rem.min(max_scan);
    let mut off = 0usize;
    let mut zero_run = 0usize;
    let mut gap_start = 0usize;
    while off < limit || (zero_run > 0 && off < total_rem) {
        let (w, width) = mask.word_at(row + off);
        if w == 0 {
            if zero_run == 0 {
                gap_start = off;
            }
            zero_run += width;
            if zero_run >= 128 {
                return Some(gap_start);
            }
        } else {
            let lead = w.trailing_zeros() as usize;
            if zero_run > 0 && zero_run + lead >= 128 {
                return Some(gap_start);
            }
            let trail = if width == 64 {
                w.leading_zeros() as usize
            } else {
                0
            };
            if trail > 0 {
                gap_start = off + (64 - trail);
                zero_run = trail;
            } else {
                zero_run = 0;
            }
        }
        off += width;
    }
    None
}

/// Packs selected `rep` (and optional `def`) bytes directly from aligned
/// 64-bit mask words into pre-reserved output buffers, handling full words in
/// one 64-byte copy and partial words via intra-word run copies.
///
/// # Safety
/// - When `src_def` is `Some(def)`, `def.len()` must equal `src_rep.len()`.
/// - Every set bit in `words` must address an index strictly less than
///   `src_rep.len()`.
/// - The total number of set bits across `words` must equal `expected`.
#[inline(never)]
pub(super) unsafe fn pack_levels(
    src_rep: &[u8],
    src_def: Option<&[u8]>,
    words: &[u64],
    expected: usize,
    dst_rep: &mut Vec<u8>,
    dst_def: &mut Vec<u8>,
) {
    debug_assert!(src_def.is_none_or(|d| d.len() == src_rep.len()));
    dst_rep.reserve(expected);
    let rep_old = dst_rep.len();
    let rep_dst = dst_rep.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    let rep_src = src_rep.as_ptr();

    let (def_old, def_dst, def_src) = match src_def {
        Some(def) => {
            dst_def.reserve(expected);
            (
                dst_def.len(),
                dst_def.spare_capacity_mut().as_mut_ptr().cast::<u8>(),
                Some(def.as_ptr()),
            )
        }
        None => (0, std::ptr::null_mut(), None),
    };

    let mut out = 0usize;
    for (wi, &word) in words.iter().enumerate() {
        if word == 0 {
            continue;
        }
        let base = wi * 64;
        if word == u64::MAX {
            debug_assert!(base + 64 <= src_rep.len());
            debug_assert!(out + 64 <= expected);
            // SAFETY: every set bit in `words` lies within `0..src_rep.len()`,
            // total set bits equal `expected`, and both destination vectors
            // reserved at least `expected` spare bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(rep_src.add(base), rep_dst.add(out), 64);
                if let Some(d_src) = def_src {
                    std::ptr::copy_nonoverlapping(d_src.add(base), def_dst.add(out), 64);
                }
            }
            out += 64;
            continue;
        }
        let mut w = word;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            let shifted = w >> tz;
            let run = shifted.trailing_ones() as usize;
            debug_assert!(base + tz + run <= src_rep.len());
            debug_assert!(out + run <= expected);
            // SAFETY: as above; `base + tz..base + tz + run` lies within `src_rep`
            // (and `src_def` when present) and `out..out + run` within reserved spare capacity.
            unsafe {
                std::ptr::copy_nonoverlapping(rep_src.add(base + tz), rep_dst.add(out), run);
                if let Some(d_src) = def_src {
                    std::ptr::copy_nonoverlapping(d_src.add(base + tz), def_dst.add(out), run);
                }
            }
            out += run;
            if tz + run >= 64 {
                break;
            }
            w = (shifted >> run) << (tz + run);
        }
    }
    debug_assert_eq!(out, expected);
    // SAFETY: exactly `out` bytes were initialized at `dst_rep[rep_old..]`
    // (and `dst_def[def_old..]` when `src_def.is_some()`).
    unsafe {
        dst_rep.set_len(rep_old + out);
        if def_src.is_some() {
            dst_def.set_len(def_old + out);
        }
    }
}

#[cfg(test)]
mod tests {
    use rand::prelude::*;

    use super::*;
    use crate::leaf::mask::count_mask_runs;

    #[test]
    fn pack_levels_and_bit_ops_match_reference() {
        let mut rng = StdRng::seed_from_u64(99);
        for len in [0usize, 1, 63, 64, 65, 192, 257] {
            let mut words = vec![0u64; len.div_ceil(64)];
            let mut ref_bits = vec![false; len];
            let mut pos = 0usize;
            while pos < len {
                let step = rng.random_range(1..=70).min(len - pos);
                match rng.random_range(0..3) {
                    0 => {
                        set_bit_range(&mut words, pos, step);
                        ref_bits[pos..pos + step].fill(true);
                    }
                    1 => {
                        let cnt = step.min(64);
                        let raw: u64 = rng.random::<u64>() & low_bits(cnt as u32);
                        or_bits_at(&mut words, pos, raw, cnt);
                        for k in 0..cnt {
                            if (raw >> k) & 1 != 0 {
                                ref_bits[pos + k] = true;
                            }
                        }
                    }
                    _ => {}
                }
                pos += step;
            }
            for (i, &want) in ref_bits.iter().enumerate() {
                let got = (words[i >> 6] >> (i & 63)) & 1 != 0;
                assert_eq!(got, want, "len={len} i={i}");
            }

            let src_rep: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(3)).collect();
            let src_def: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(5)).collect();
            let expected_rep: Vec<u8> = src_rep
                .iter()
                .zip(&ref_bits)
                .filter_map(|(&v, &b)| b.then_some(v))
                .collect();
            let expected_def: Vec<u8> = src_def
                .iter()
                .zip(&ref_bits)
                .filter_map(|(&v, &b)| b.then_some(v))
                .collect();

            let mut dst_rep = Vec::new();
            let mut dst_def = Vec::new();
            // SAFETY: `src_def.len() == src_rep.len() == len`, `words` only sets
            // bits in `0..len`, and `expected_rep.len()` counts those set bits.
            unsafe {
                pack_levels(
                    &src_rep,
                    Some(&src_def),
                    &words,
                    expected_rep.len(),
                    &mut dst_rep,
                    &mut dst_def,
                );
            }
            assert_eq!(dst_rep, expected_rep);
            assert_eq!(dst_def, expected_def);

            let mask = MaskSlice::from_words(&words, len);
            let want_runs = ref_bits
                .iter()
                .enumerate()
                .filter(|&(i, &b)| b && (i == 0 || !ref_bits[i - 1]))
                .count();
            assert_eq!(count_mask_runs(&mask), want_runs);
        }
    }
}
