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

#[cold]
#[inline(never)]
fn pack_levels_bounds_error() -> ! {
    panic!("level pack mask exceeds source or reserved output bounds");
}

/// Packs selected `rep` (and optional `def`) bytes directly from aligned
/// 64-bit mask words into pre-reserved output buffers, handling full words in
/// one 64-byte copy and partial words via intra-word run copies.
#[inline(never)]
pub(super) fn pack_levels(
    src_rep: &[u8],
    src_def: Option<&[u8]>,
    words: &[u64],
    expected: usize,
    dst_rep: &mut Vec<u8>,
    dst_def: &mut Vec<u8>,
) {
    if src_def.is_some_and(|def| def.len() != src_rep.len()) {
        pack_levels_bounds_error();
    }
    if let Some(last_wi) = words.iter().rposition(|&w| w != 0) {
        let used = 64 - words[last_wi].leading_zeros() as usize;
        let Some(max_bit) = last_wi
            .checked_mul(64)
            .and_then(|base| base.checked_add(used))
        else {
            pack_levels_bounds_error();
        };
        if max_bit > src_rep.len() {
            pack_levels_bounds_error();
        }
    }
    let total: usize = words.iter().map(|&w| w.count_ones() as usize).sum();
    if total > expected {
        pack_levels_bounds_error();
    }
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
            // SAFETY: [local] the `last_wi` check guarantees `base + 64 <= src_rep.len()`
            // (and matching `src_def.len()` when present), `total <= expected` keeps
            // every written set bit inside reserved spare capacity, and source/dest
            // do not overlap.
            #[expect(
                unsafe_code,
                reason = "copies full 64-byte level chunks into reserved spare capacity without per-run grow checks"
            )]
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
            // SAFETY: [local] the `last_wi` check guarantees `base + tz + run <= src_rep.len()`
            // (and matching `src_def.len()` when present), and `total <= expected` keeps
            // every written set bit inside reserved spare capacity.
            #[expect(
                unsafe_code,
                reason = "copies short masked level runs into reserved spare capacity without per-run grow checks"
            )]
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
    // SAFETY: [local] every slot in `0..out` (with `out <= expected`) was initialized
    // in `dst_rep` (and in `dst_def` whenever `src_def.is_some()`).
    #[expect(
        unsafe_code,
        reason = "commits packed level bytes initialized in reserved spare capacity"
    )]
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
            pack_levels(
                &src_rep,
                Some(&src_def),
                &words,
                expected_rep.len(),
                &mut dst_rep,
                &mut dst_def,
            );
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
