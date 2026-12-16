//! Bitmask accumulation, gap scanning, level compaction, and level-to-value
//! mask projection helpers shared across nested leaf selective paths.

use par1_format::errors::Result;
use par1_ir::bit::{BitWordWriter, low_bits};
use par1_ir::bitmap::BitBufferBuilder;
use par1_kernel::bitops::{BitOps, BitOpsRunner, dispatch_bitops};
use par1_kernel::levels::mask;
#[cfg(target_endian = "little")]
use par1_kernel::validity::compact_copy_into;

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

/// ORs the low `count` (`< 64`) bits of `bits` into `words` starting at bit
/// `start` (`start + count <= words.len() * 64`).
#[inline(always)]
pub(super) fn or_bits_at(words: &mut [u64], start: usize, bits: u64, count: usize) {
    debug_assert!(count < 64 && start + count <= words.len() * 64);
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

/// Counts maximal contiguous runs of `1` bits in `mask`.
#[inline]
pub(super) fn count_mask_runs(mask: &MaskSlice<'_>) -> usize {
    let len = mask.len();
    let mut runs = 0usize;
    let mut prev_msb = 0u64;
    let mut pos = 0usize;
    while pos < len {
        let (w, width) = mask.word_at(pos);
        let shifted = (w << 1) | prev_msb;
        runs += (w & !shifted).count_ones() as usize;
        prev_msb = if width == 64 { w >> 63 } else { 0 };
        pos += width;
    }
    runs
}

/// Result of projecting `(def, level_mask)` to value coordinates.
pub(super) struct ProjectedMask {
    pub(super) total_vals: usize,
    pub(super) sel_vals: usize,
    pub(super) total_slots: usize,
    pub(super) all_slots_valid: bool,
}

struct ProjectMask<'a, 'b> {
    def: &'a [u8],
    level_mask: &'a MaskSlice<'b>,
    max_def: u8,
    slot_def: u8,
    value_mask_words: &'a mut Vec<u64>,
    slot_val_bits: &'a mut BitBufferBuilder,
}

impl BitOpsRunner for ProjectMask<'_, '_> {
    type Output = ProjectedMask;

    #[inline(always)]
    fn run<B: BitOps>(self, ops: B) -> ProjectedMask {
        let len = self.def.len();
        debug_assert_eq!(len, self.level_mask.len());
        self.value_mask_words.clear();
        let mut vm = BitWordWriter::new(self.value_mask_words);
        let mut total_vals = 0usize;
        let mut sel_vals = 0usize;
        let need_slots = self.max_def > self.slot_def;
        let mut total_slots = 0usize;
        let mut all_slots_valid = true;

        let mut i = 0usize;
        while i < len {
            let rem = len - i;
            let (sel_word, width) = self.level_mask.word_at(i);
            debug_assert_eq!(width, rem.min(64));
            let (val_word, slot_word) = if rem >= 64 {
                let chunk: &[u8; 64] = self.def[i..i + 64].try_into().expect("rem >= 64");
                let vw = mask::eq(chunk, self.max_def);
                let sw = if !need_slots {
                    vw
                } else if self.slot_def == 0 {
                    u64::MAX
                } else {
                    mask::ge(chunk, self.slot_def)
                };
                (vw, sw)
            } else {
                let (chunk, valid_bits) = mask::pad(&self.def[i..len]);
                let vw = mask::eq(&chunk, self.max_def) & valid_bits;
                let sw = if !need_slots {
                    vw
                } else if self.slot_def == 0 {
                    valid_bits
                } else {
                    mask::ge(&chunk, self.slot_def) & valid_bits
                };
                (vw, sw)
            };

            let width_mask = low_bits(width as u32);
            if val_word == width_mask {
                vm.push_bits(sel_word, width as u32);
                total_vals += width;
                sel_vals += sel_word.count_ones() as usize;
            } else if val_word != 0 {
                let val_cnt = val_word.count_ones();
                total_vals += val_cnt as usize;
                if sel_word == 0 {
                    vm.push_bits(0, val_cnt);
                } else if sel_word == width_mask {
                    vm.push_bits(low_bits(val_cnt), val_cnt);
                    sel_vals += val_cnt as usize;
                } else {
                    let bits = ops.pext_u64(sel_word, val_word);
                    vm.push_bits(bits, val_cnt);
                    sel_vals += bits.count_ones() as usize;
                }
            }

            if need_slots {
                let sel_slot = sel_word & slot_word;
                if sel_slot != 0 {
                    let slot_cnt = sel_slot.count_ones() as usize;
                    let sel_valid = sel_slot & val_word;
                    if sel_valid == sel_slot {
                        if !all_slots_valid {
                            self.slot_val_bits.append_n(slot_cnt, true);
                        }
                    } else {
                        if all_slots_valid {
                            self.slot_val_bits.truncate(0);
                            self.slot_val_bits.append_n(total_slots, true);
                            all_slots_valid = false;
                        }
                        if sel_valid == 0 {
                            self.slot_val_bits.append_n(slot_cnt, false);
                        } else {
                            let sbits = ops.pext_u64(val_word, sel_slot);
                            self.slot_val_bits.append_word(sbits, slot_cnt);
                        }
                    }
                    total_slots += slot_cnt;
                }
            }

            i += width;
        }

        vm.finish();
        if !need_slots {
            total_slots = sel_vals;
        }
        debug_assert!(!all_slots_valid || total_slots == sel_vals);
        ProjectedMask {
            total_vals,
            sel_vals,
            total_slots,
            all_slots_valid,
        }
    }
}

/// Projects `level_mask` across `def` (`max_def > 0`) into packed value-selection
/// words (`value_mask_words`) and surviving slot validity (`slot_val_bits` when
/// `max_def > slot_def` and at least one surviving slot is null).
#[inline(never)]
pub(super) fn project_mask(
    def: &[u8],
    level_mask: &MaskSlice<'_>,
    max_def: u8,
    slot_def: u8,
    value_mask_words: &mut Vec<u64>,
    slot_val_bits: &mut BitBufferBuilder,
) -> ProjectedMask {
    dispatch_bitops(ProjectMask {
        def,
        level_mask,
        max_def,
        slot_def,
        value_mask_words,
        slot_val_bits,
    })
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

/// Copies the bytes of `src` at bit positions selected by `mask` into `dst`.
#[inline]
pub(super) fn copy_selected_bytes(src: &[u8], mask: &MaskSlice<'_>, dst: &mut Vec<u8>) {
    #[cfg(target_endian = "little")]
    {
        compact_copy_into(src, &mask.bit_chunks(), dst);
    }
    #[cfg(not(target_endian = "little"))]
    {
        dst.reserve(mask.selected());
        for run in mask.runs_in(0, src.len()) {
            dst.extend_from_slice(&src[run.start..run.end]);
        }
    }
}

#[cfg(test)]
mod tests {
    use par1_kernel::bitops::PortableBitOps;
    use rand::prelude::*;

    use super::*;

    #[test]
    fn project_mask_matches_reference() {
        let mut rng = StdRng::seed_from_u64(1337);
        let lengths = [0usize, 1, 7, 63, 64, 65, 127, 128, 129, 195];
        for &len in &lengths {
            for trial in 0..24 {
                let bit_off = rng.random_range(0..64usize);
                let total_bits = bit_off + len;
                let mut raw_words = vec![0u64; total_bits.div_ceil(64).max(1)];
                let p_sel = [0.0, 0.05, 0.5, 0.95, 1.0][trial % 5];
                for i in 0..total_bits {
                    if rng.random_bool(p_sel) {
                        raw_words[i >> 6] |= 1u64 << (i & 63);
                    }
                }
                let full = MaskSlice::from_words(&raw_words, total_bits);
                let lmask = full.subslice(bit_off, len);

                let max_def = rng.random_range(1..=4u8);
                let slot_def = match trial % 3 {
                    0 => 0,
                    1 => max_def,
                    _ => rng.random_range(0..max_def),
                };
                let def: Vec<u8> = (0..len)
                    .map(|_| match trial % 4 {
                        0 => max_def,
                        1 => 0,
                        _ => rng.random_range(0..=max_def),
                    })
                    .collect();

                let mut ref_val_bits = Vec::new();
                let mut ref_slot_valid = Vec::new();
                for (i, &d) in def.iter().enumerate() {
                    let sel = lmask.bit(i);
                    if d == max_def {
                        ref_val_bits.push(sel);
                    }
                    if max_def > slot_def && sel && d >= slot_def {
                        ref_slot_valid.push(d == max_def);
                    }
                }
                let ref_sel_vals = ref_val_bits.iter().filter(|&&b| b).count();
                let ref_total_slots = if max_def > slot_def {
                    ref_slot_valid.len()
                } else {
                    ref_sel_vals
                };
                let ref_all_valid = if max_def > slot_def {
                    ref_slot_valid.iter().all(|&v| v)
                } else {
                    true
                };

                for use_dispatched in [true, false] {
                    let mut vm_words = Vec::new();
                    let mut slot_bits = BitBufferBuilder::new(0);
                    let proj = if use_dispatched {
                        project_mask(
                            &def,
                            &lmask,
                            max_def,
                            slot_def,
                            &mut vm_words,
                            &mut slot_bits,
                        )
                    } else {
                        ProjectMask {
                            def: &def,
                            level_mask: &lmask,
                            max_def,
                            slot_def,
                            value_mask_words: &mut vm_words,
                            slot_val_bits: &mut slot_bits,
                        }
                        .run(PortableBitOps)
                    };
                    assert_eq!(proj.total_vals, ref_val_bits.len());
                    assert_eq!(proj.sel_vals, ref_sel_vals);
                    assert_eq!(proj.total_slots, ref_total_slots);
                    assert_eq!(proj.all_slots_valid, ref_all_valid);

                    let got_vm = MaskSlice::from_words(&vm_words, proj.total_vals);
                    assert_eq!(got_vm.selected(), ref_sel_vals);
                    for (vi, &want) in ref_val_bits.iter().enumerate() {
                        assert_eq!(got_vm.bit(vi), want, "len={len} trial={trial} vi={vi}");
                    }
                    if !proj.all_slots_valid {
                        let sslice = slot_bits.as_slice();
                        assert_eq!(slot_bits.len(), ref_slot_valid.len());
                        for (si, &want) in ref_slot_valid.iter().enumerate() {
                            let got = (sslice[si >> 3] >> (si & 7)) & 1 != 0;
                            assert_eq!(got, want, "len={len} trial={trial} si={si}");
                        }
                    }
                }
            }
        }
    }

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
                        let cnt = step.min(63);
                        let raw: u64 = rng.random::<u64>() & ((1u64 << cnt) - 1);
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
