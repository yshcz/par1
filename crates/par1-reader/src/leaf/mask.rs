//! Selection run counting, byte-level compaction, and definition-level-to-value
//! mask projection shared by row-aligned and repeated leaf selective reads.

use par1_ir::bit::{BitWordWriter, low_bits};
use par1_ir::bitmap::BitBuilder;
use par1_kernel::bitops::{BitOps, BitOpsRunner, dispatch_bitops};
use par1_kernel::levels::mask;
#[cfg(target_endian = "little")]
use par1_kernel::validity::compact_copy_into;

use crate::selection::MaskSlice;

/// Counts maximal contiguous runs of `1` bits in `mask`.
#[inline]
pub(crate) fn count_mask_runs(mask: &MaskSlice<'_>) -> usize {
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
pub(crate) struct ProjectedMask {
    pub(crate) total_vals: usize,
    pub(crate) sel_vals: usize,
    pub(crate) total_slots: usize,
    pub(crate) all_slots_valid: bool,
}

#[inline(always)]
fn push_slot_bits(out: &mut BitBuilder, acc: &mut u64, bits: &mut usize, word: u64, cnt: usize) {
    debug_assert!(cnt <= 64 && (cnt == 64 || (word >> cnt) == 0));
    let total = *bits + cnt;
    *acc |= word << *bits;
    if total >= 64 {
        out.append_word(*acc, 64);
        *acc = if *bits == 0 { 0 } else { word >> (64 - *bits) };
        *bits = total - 64;
    } else {
        *bits = total;
    }
}

struct ProjectMask<'a, 'b> {
    def: &'a [u8],
    level_mask: &'a MaskSlice<'b>,
    max_def: u8,
    slot_def: u8,
    value_mask_words: &'a mut Vec<u64>,
    slot_val_bits: &'a mut BitBuilder,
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
        let mut slot_acc = 0u64;
        let mut slot_acc_bits = 0usize;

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
                            push_slot_bits(
                                self.slot_val_bits,
                                &mut slot_acc,
                                &mut slot_acc_bits,
                                low_bits(slot_cnt as u32),
                                slot_cnt,
                            );
                        }
                    } else {
                        if all_slots_valid {
                            self.slot_val_bits.truncate(0);
                            self.slot_val_bits.reserve(len);
                            self.slot_val_bits.append_n(total_slots, true);
                            all_slots_valid = false;
                        }
                        let sbits = if sel_valid == 0 {
                            0
                        } else {
                            ops.pext_u64(val_word, sel_slot)
                        };
                        push_slot_bits(
                            self.slot_val_bits,
                            &mut slot_acc,
                            &mut slot_acc_bits,
                            sbits,
                            slot_cnt,
                        );
                    }
                    total_slots += slot_cnt;
                }
            }

            i += width;
        }

        if !all_slots_valid && slot_acc_bits > 0 {
            self.slot_val_bits.append_word(slot_acc, slot_acc_bits);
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

/// Projects `level_mask` across `def` (`max_def > 0`) into packed
/// value-selection words (`value_mask_words`) and surviving slot validity
/// (`slot_val_bits` when `max_def > slot_def` and at least one surviving slot
/// is null).
#[inline(never)]
pub(crate) fn project_mask(
    def: &[u8],
    level_mask: &MaskSlice<'_>,
    max_def: u8,
    slot_def: u8,
    value_mask_words: &mut Vec<u64>,
    slot_val_bits: &mut BitBuilder,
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

/// Copies the bytes of `src` at bit positions selected by `mask` into `dst`.
#[inline]
pub(crate) fn copy_selected_bytes(src: &[u8], mask: &MaskSlice<'_>, dst: &mut Vec<u8>) {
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
                    let mut slot_bits = BitBuilder::new(0);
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
}
