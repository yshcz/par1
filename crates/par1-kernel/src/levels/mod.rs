//! Definition levels of flat nullable columns, encoded straight from validity
//! bitmaps, multi-bit levels of nested columns, and [`LevelDecoder`], which
//! decodes levels of either kind back to levels, validity or counts.
//!
//! The levels are one bit wide, and both `par1-ir` bitmaps and Parquet
//! bit-packed runs are LSB-first, so a mixed 64-bit word of a bitmap is copied
//! as eight bit-packed bytes, and all-valid / all-null words become RLE runs.

use par1_ir::BitSlice;
use par1_ir::bit::BitChunks;

use crate::bitpack::low_bits;
use crate::dispatch::{CpuToken, KernelRunner};

mod decode;
pub mod mask;
pub mod nested;

pub use crate::rle::Checkpoint;
pub use decode::{BoundLevel, LevelDecoder, LevelState};

/// Streaming FIFO reservoir of validity bits filtered by an optional reachability bitmap.
struct BitReservoir<I> {
    v_iter: I,
    r_iter: Option<I>,
    v_rem: u64,
    r_rem: u64,
    rem_len: usize,
    rem_fed: bool,
    buf: u128,
    avail: u32,
}

#[inline(always)]
fn new_reservoir<'a>(
    reach: Option<BitSlice<'a>>,
    valid: BitSlice<'a>,
) -> BitReservoir<impl Iterator<Item = u64> + 'a> {
    let vc = BitChunks::new(valid.bytes(), valid.offset(), valid.len());
    let (r_iter, r_rem) = match reach {
        Some(r) => {
            assert_eq!(r.len(), valid.len(), "reach and valid length mismatch");
            let rc = BitChunks::new(r.bytes(), r.offset(), r.len());
            (Some(rc.iter()), rc.remainder_bits())
        }
        None => (None, 0),
    };
    BitReservoir {
        v_iter: vc.iter(),
        r_iter,
        v_rem: vc.remainder_bits(),
        r_rem,
        rem_len: vc.remainder_len(),
        rem_fed: false,
        buf: 0,
        avail: 0,
    }
}

impl<I: Iterator<Item = u64>> BitReservoir<I> {
    #[inline(always)]
    fn refill<C: CpuToken>(&mut self, need: u32, token: C) {
        debug_assert!(need <= 32);
        while self.avail < need {
            let (bits, count) = if let Some(vw) = self.v_iter.next() {
                if let Some(r_iter) = &mut self.r_iter {
                    let rw = r_iter.next().expect("reach and valid have equal length");
                    if rw == 0 {
                        continue;
                    }
                    if rw == u64::MAX {
                        (vw, 64)
                    } else {
                        (token.pext_u64(vw, rw), rw.count_ones())
                    }
                } else {
                    (vw, 64)
                }
            } else {
                assert!(!self.rem_fed, "each reached entry has a slot");
                self.rem_fed = true;
                let mask = if self.rem_len == 0 {
                    0
                } else {
                    (1u64 << self.rem_len) - 1
                };
                let vw = self.v_rem & mask;
                if self.r_iter.is_some() {
                    let rw = self.r_rem & mask;
                    (token.pext_u64(vw, rw), rw.count_ones())
                } else {
                    (vw, self.rem_len as u32)
                }
            };
            debug_assert!(self.avail + count <= 128);
            self.buf |= u128::from(bits) << self.avail;
            self.avail += count;
        }
    }

    #[inline(always)]
    fn take<C: CpuToken>(&mut self, need: u32, token: C) -> u32 {
        debug_assert!((1..=32).contains(&need));
        if self.avail < need {
            self.refill(need, token);
        }
        let raw = self.buf as u32;
        self.buf >>= need;
        self.avail -= need;
        if need == 32 {
            raw
        } else {
            raw & ((1u32 << need) - 1)
        }
    }

    #[cfg(debug_assertions)]
    fn is_exhausted(&mut self) -> bool {
        if self.avail != 0 {
            return false;
        }
        for _ in self.v_iter.by_ref() {
            if let Some(r_iter) = &mut self.r_iter {
                if r_iter.next().unwrap_or(0) != 0 {
                    return false;
                }
            } else {
                return false;
            }
        }
        if !self.rem_fed && self.rem_len != 0 {
            let mask = (1u64 << self.rem_len) - 1;
            return self.r_iter.is_some() && (self.r_rem & mask) == 0;
        }
        true
    }
}

static BYTE_SPREAD: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut i = 0;
    while i < 256 {
        let mut bit = 0;
        while bit < 8 {
            table[i] |= (((i >> bit) & 1) as u64) << (bit * 8);
            bit += 1;
        }
        i += 1;
    }
    table
};

#[inline(always)]
fn eq_marker_bytes(word: u64, marker: u8) -> u64 {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let x = word ^ (u64::from(marker) * ONES);
    let high = !(((x & LOW) + LOW) | x | LOW);
    (high >> 7) * 0xff
}

#[inline(always)]
fn fill_reached_scalar<I: Iterator<Item = u64>, C: CpuToken>(
    def: &mut [u8],
    marker: u8,
    reservoir: &mut BitReservoir<I>,
    levels: [u8; 2],
    token: C,
) {
    const ONES: u64 = 0x0101_0101_0101_0101;
    let base = u64::from(levels[0]) * ONES;
    let (chunks, tail) = def.as_chunks_mut::<8>();
    for chunk in chunks {
        let eq = eq_marker_bytes(u64::from_le_bytes(*chunk), marker);
        if eq == 0 {
            continue;
        }
        if eq == u64::MAX {
            let byte = reservoir.take(8, token) as usize;
            let sel = BYTE_SPREAD[byte] * 0xff;
            let hi = u64::from(levels[1]) * ONES;
            *chunk = ((base & !sel) | (hi & sel)).to_le_bytes();
            continue;
        }
        let need = (eq & ONES).count_ones();
        let bits = reservoir.take(need, token);
        let mut used = 0u32;
        for d in chunk {
            let hit = *d == marker;
            if hit {
                *d = levels[((bits >> used) & 1) as usize];
                used += 1;
            }
        }
    }
    for d in tail {
        if *d == marker {
            *d = levels[reservoir.take(1, token) as usize];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,bmi2")]
#[inline]
fn fill_reached_avx2_bmi2<I: Iterator<Item = u64>, C: CpuToken>(
    def: &mut [u8],
    marker: u8,
    reservoir: &mut BitReservoir<I>,
    levels: [u8; 2],
    token: C,
) {
    use std::arch::x86_64::*;

    let (chunks, tail) = def.as_chunks_mut::<32>();
    let marker_v = _mm256_set1_epi8(marker.cast_signed());
    let lo_v = _mm256_set1_epi8(levels[0].cast_signed());
    let hi_v = _mm256_set1_epi8(levels[1].cast_signed());
    let byte_shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64.cast_signed());
    for chunk in chunks {
        let cur = crate::simd::x86::load_m256i(chunk);
        let is_reached = _mm256_cmpeq_epi8(cur, marker_v);
        let reached_mask = _mm256_movemask_epi8(is_reached) as u32;
        if reached_mask == 0 {
            continue;
        }
        let bits = reservoir.take(reached_mask.count_ones(), token);
        let placed = if reached_mask == u32::MAX {
            bits
        } else {
            token.pdep_u64(u64::from(bits), u64::from(reached_mask)) as u32
        };
        let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(placed.cast_signed()), byte_shuf);
        let bit_set = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit_mask), bit_mask);
        let filled = _mm256_blendv_epi8(lo_v, hi_v, bit_set);
        let out = _mm256_blendv_epi8(cur, filled, is_reached);
        crate::simd::x86::store_m256i(chunk, out);
    }
    fill_reached_scalar(tail, marker, reservoir, levels, token);
}

/// Replaces each byte in `def` equal to `reached_marker` with `levels[bit]` drawn
/// sequentially from the validity bits of `valid` at positions where `reach` is set
/// (or every position of `valid` when `reach` is `None`).
///
/// # Panics
///
/// Panics if `reach` is present with a different length than `valid`, or if `def`
/// contains more `reached_marker` bytes than reached slots in `valid`.
pub fn fill_reached_levels(
    def: &mut [u8],
    reached_marker: u8,
    reach: Option<BitSlice<'_>>,
    valid: BitSlice<'_>,
    levels: [u8; 2],
) {
    struct Runner<'a> {
        def: &'a mut [u8],
        marker: u8,
        reach: Option<BitSlice<'a>>,
        valid: BitSlice<'a>,
        levels: [u8; 2],
    }
    impl KernelRunner for Runner<'_> {
        type Output = ();

        #[inline(always)]
        fn run<C: CpuToken>(self, token: C) {
            let mut reservoir = new_reservoir(self.reach, self.valid);
            #[cfg(target_arch = "x86_64")]
            if C::HAS_FAST_BMI2 {
                #[expect(unsafe_code, reason = "AVX2/POPCNT/BMI2 witness dispatch")]
                // SAFETY: [cpu-feature] `C::HAS_FAST_BMI2` certifies `avx2,popcnt,bmi2`.
                unsafe {
                    fill_reached_avx2_bmi2(
                        self.def,
                        self.marker,
                        &mut reservoir,
                        self.levels,
                        token,
                    );
                }
                #[cfg(debug_assertions)]
                assert!(reservoir.is_exhausted(), "unconsumed reached slots");
                return;
            }
            fill_reached_scalar(self.def, self.marker, &mut reservoir, self.levels, token);
            #[cfg(debug_assertions)]
            assert!(reservoir.is_exhausted(), "unconsumed reached slots");
        }
    }
    let use_simd = !cfg!(miri) && def.len() >= 32;
    crate::dispatch_tiers!(
        Runner {
            def,
            marker: reached_marker,
            reach,
            valid,
            levels,
        };
        when use_simd => Avx2FastBmi2, Baseline
    );
}

/// Position of the `k`th row start after `from`, or `rep.len()` if there
/// are fewer. Level `from` starts the first row skipped; `k == 0` returns
/// `from` unchanged.
#[must_use]
pub fn skip_rows(rep: &[u8], from: usize, k: usize) -> usize {
    if k == 0 {
        return from;
    }
    const BLOCK: usize = 256;
    let start = from.saturating_add(1).min(rep.len());
    let (blocks, tail) = rep[start..].as_chunks::<BLOCK>();
    let (mut pos, mut left) = (start, k - 1);
    for block in blocks {
        let zeros = block
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| count_zero_bytes(u64::from_ne_bytes(*word)))
            .sum::<usize>();
        if zeros > left {
            return pos + find_zero(block, left).expect("counted row starts");
        }
        pos += BLOCK;
        left -= zeros;
    }
    find_zero(tail, left).map_or(rep.len(), |index| pos + index)
}

// Adding 0x7f to the low seven bits of each byte sets its high bit iff
// those low bits are nonzero, without any carry into the next byte. OR
// with the original word to account for bytes that already had bit 7 set.
#[inline]
fn count_zero_bytes(word: u64) -> usize {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let nonzero = ((word & LOW) + LOW) | word;
    ((!nonzero) & !LOW).count_ones() as usize
}

/// Finds the zero byte with the given zero-based rank in a block.
fn find_zero(block: &[u8], rank: usize) -> Option<usize> {
    block
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v == 0)
        .nth(rank)
        .map(|(i, _)| i)
}

/// Streaming RLE / bit-packed hybrid encoder of 1-bit definition levels.
///
/// Values arrive through [`Self::push_bitmap`] and [`Self::push_constant`]
/// in any lengths, are regrouped into 64-value words, and leave as runs.
/// Runs switch between RLE and bit-packed only at multiples of 64 values,
/// except for the last run of the page.
#[derive(Debug, Default)]
pub struct DefLevelEncoder {
    out: Vec<u8>,
    /// Pending bit-packed bytes, one per 8 values.
    packed: Vec<u8>,
    /// Pending RLE run: length in values, and the repeated bit. Never pending
    /// together with `packed`.
    rle_len: usize,
    rle_value: bool,
    /// The last `acc_len` (< 64) values, LSB-first, not yet part of a word.
    acc: u64,
    acc_len: u32,
}

impl DefLevelEncoder {
    /// Resets the encoder for a new page, retaining allocated buffers.
    pub fn clear(&mut self) {
        self.out.clear();
        self.packed.clear();
        self.rle_len = 0;
        self.acc = 0;
        self.acc_len = 0;
    }

    /// Appends the `len` validity bits of `bitmap` starting at bit `offset`.
    pub fn push_bitmap(&mut self, bitmap: &[u8], offset: usize, len: usize) {
        let chunks = BitChunks::new(bitmap, offset, len);

        if self.acc_len == 0 {
            for word in &chunks {
                self.push_word(word);
            }
        } else {
            for word in &chunks {
                self.push_bits(word, 64);
            }
        }

        let remainder = chunks.remainder_len() as u32;

        if remainder > 0 {
            self.push_bits(chunks.remainder_bits(), remainder);
        }
    }

    /// Appends `len` copies of `valid`.
    pub fn push_constant(&mut self, valid: bool, mut len: usize) {
        let word = if valid { u64::MAX } else { 0 };

        if self.acc_len > 0 && len > 0 {
            let fill = len.min((64 - self.acc_len) as usize);
            self.push_bits(word & low_bits(fill as u32), fill as u32);
            len -= fill;
        }

        let whole = len & !63;

        if whole > 0 {
            self.push_run(valid, whole);
        }

        let remainder = (len & 63) as u32;

        if remainder > 0 {
            self.push_bits(word & low_bits(remainder), remainder);
        }
    }

    /// Writes the levels pushed since the last [`Self::clear`] to `dst` as a
    /// Data Page v1 level block (4-byte little-endian length prefix), then
    /// clears the encoder.
    pub fn finish_into(&mut self, dst: &mut Vec<u8>) {
        self.finalize();
        dst.extend_from_slice(&(self.out.len() as u32).to_le_bytes());
        dst.extend_from_slice(&self.out);
        self.clear();
    }

    /// The length of the level block [`Self::finish_into`] writes for the
    /// levels pushed so far. No levels can be pushed afterwards.
    pub fn finished_len(&mut self) -> usize {
        self.finalize();
        4 + self.out.len()
    }

    /// The levels pushed so far as a Data Page v2 level block, which has no
    /// length prefix. No levels can be pushed until [`Self::clear`].
    pub fn v2_block(&mut self) -> &[u8] {
        self.finalize();
        &self.out
    }

    fn finalize(&mut self) {
        let remainder = self.acc_len;
        let bits = std::mem::take(&mut self.acc);
        self.acc_len = 0;

        if remainder > 0 {
            if bits == 0 {
                self.push_run(false, remainder as usize);
            } else if bits == low_bits(remainder) {
                self.push_run(true, remainder as usize);
            } else {
                self.flush_rle();
                let bytes = remainder.div_ceil(8) as usize;
                self.packed.extend_from_slice(&bits.to_le_bytes()[..bytes]);
            }
        }

        self.flush_rle();
        self.flush_packed();
    }

    /// Appends the low `n` bits of `bits` (whose higher bits are zero).
    #[inline]
    fn push_bits(&mut self, bits: u64, n: u32) {
        debug_assert!(n > 0 && n <= 64 && (n == 64 || bits >> n == 0));
        let have = self.acc_len;

        if have == 0 && n == 64 {
            self.push_word(bits);
            return;
        }

        self.acc |= bits << have;
        let total = have + n;

        if total >= 64 {
            let word = self.acc;
            self.acc = if have == 0 { 0 } else { bits >> (64 - have) };
            self.acc_len = total - 64;
            self.push_word(word);
        } else {
            self.acc_len = total;
        }
    }

    #[inline]
    fn push_word(&mut self, word: u64) {
        if word == 0 || word == u64::MAX {
            self.push_run(word != 0, 64);
        } else {
            self.flush_rle();
            self.packed.extend_from_slice(&word.to_le_bytes());
        }
    }

    /// `len` is a multiple of 64 unless this is the last run of the page.
    #[inline]
    fn push_run(&mut self, value: bool, len: usize) {
        if self.rle_len > 0 && self.rle_value == value {
            self.rle_len += len;
        } else {
            self.flush_rle();
            self.flush_packed();
            self.rle_value = value;
            self.rle_len = len;
        }
    }

    fn flush_rle(&mut self) {
        let value = u8::from(self.rle_value);
        while self.rle_len > 0 {
            let run = self.rle_len.min(crate::rle::MAX_RUN);
            write_uleb128(&mut self.out, (run as u64) << 1);
            self.out.push(value);
            self.rle_len -= run;
        }
    }

    fn flush_packed(&mut self) {
        for chunk in self.packed.chunks(crate::rle::MAX_RUN) {
            // One byte holds one group of 8 values at bit width 1.
            write_uleb128(&mut self.out, ((chunk.len() as u64) << 1) | 1);
            self.out.extend_from_slice(chunk);
        }
        self.packed.clear();
    }
}

/// Bits of the levels `0..=max`.
pub fn level_bit_width(max: u8) -> u8 {
    (u8::BITS - max.leading_zeros()) as u8
}

/// The number of `levels` equal to `v`.
#[inline]
pub fn count_eq(levels: &[u8], v: u8) -> usize {
    // Byte counters per chunk, so that the comparisons vectorize
    let (chunks, rest) = levels.as_chunks::<64>();
    let mut n = 0;
    for c in chunks {
        n += c.iter().map(|&x| u8::from(x == v)).sum::<u8>() as usize;
    }

    n + rest.iter().map(|&x| usize::from(x == v)).sum::<usize>()
}

/// Adds the levels' counts by level to `histogram`, which has a bin for
/// every level.
pub fn add_histogram(levels: &[u8], histogram: &mut [i64]) {
    // A vectorized pass costs a fraction of a cycle per level, an increment
    // of a counter about a cycle, so passes win up to about 8 bins.
    if histogram.len() <= 8 {
        let mut rest = levels.len();
        for (level, bin) in histogram.iter_mut().enumerate().skip(1) {
            let n = count_eq(levels, level as u8);
            *bin += n as i64;
            rest -= n;
        }

        histogram[0] += rest as i64;
    } else {
        // Most levels are equal, and increments of one counter wait on each
        // other: interleaved partial histograms keep four chains apart.
        let mut partial = [[0usize; 256]; 4];
        let (chunks, rest) = levels.as_chunks::<4>();
        for c in chunks {
            for (counts, &l) in partial.iter_mut().zip(c) {
                counts[l as usize] += 1;
            }
        }

        for &l in rest {
            partial[0][l as usize] += 1;
        }

        for (level, bin) in histogram.iter_mut().enumerate().take(256) {
            *bin += partial.iter().map(|counts| counts[level]).sum::<usize>() as i64;
        }
    }
}

/// What may still be added to the open page of a nested column.
#[derive(Debug, Clone, Copy)]
pub struct PageBudget {
    /// Maximum top-level rows remaining in the page.
    pub rows: usize,
    /// Maximum level slots remaining in the page.
    pub levels: usize,
    /// Estimated encoded bits of levels and fixed-width values.
    pub bits: u64,
    /// Bits of the definition and repetition level of each level.
    pub level_bits: u64,
    /// Bits of each value, for fixed-width PLAIN values, else 0.
    pub value_bits: u64,
}

impl PageBudget {
    #[inline]
    fn spent(&self, rows: usize, levels: usize, values: usize) -> bool {
        rows >= self.rows
            || levels >= self.levels
            || levels as u64 * self.level_bits + values as u64 * self.value_bits >= self.bits
    }
}

/// A run of whole rows of a nested column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Planned {
    /// Top-level rows in the run.
    pub rows: usize,
    /// Level slots in the run.
    pub levels: usize,
    /// Levels at the maximum definition level, which have a value.
    pub values: usize,
    /// Whether the run spends the budget, so that the page ends after it.
    pub full: bool,
}

/// Plans the rows from level `start`, a row start, to `end`, a row start
/// or the end of the levels: the run ends at the first row start where the
/// rows so far spend `budget`, or at `end`.
///
/// `rep` is `None` without repetition levels, when each level is a row.
pub fn plan(
    def: &[u8],
    rep: Option<&[u8]>,
    max_def: u8,
    start: usize,
    end: usize,
    budget: &PageBudget,
) -> Planned {
    const BLOCK: usize = 64;
    let (mut rows, mut values) = (0, 0);
    let mut pos = start;
    while pos < end {
        let block = (end - pos).min(BLOCK);
        let r = rep.map_or(block, |rep| count_eq(&rep[pos..pos + block], 0));
        let v = count_eq(&def[pos..pos + block], max_def);

        // The budget only grows more spent, so it is not spent at any row
        // start of this block if it is not spent with all of it.
        if !budget.spent(rows + r, pos + block - start, values + v) {
            rows += r;
            values += v;
            pos += block;
            continue;
        }

        for i in pos..pos + block {
            let row_start = rep.is_none_or(|rep| rep[i] == 0);

            if row_start && i > start && budget.spent(rows, i - start, values) {
                return Planned {
                    rows,
                    levels: i - start,
                    values,
                    full: true,
                };
            }

            rows += usize::from(row_start);
            values += usize::from(def[i] == max_def);
        }

        pos += block;
    }

    Planned {
        rows,
        levels: end - start,
        values,
        full: end > start && budget.spent(rows, end - start, values),
    }
}

/// Hybrid encoder of the multi-bit definition and repetition levels of the
/// pages of nested columns.
#[derive(Debug, Default)]
pub struct NestedLevelEncoder {
    rep: Vec<u8>,
    def: Vec<u8>,
    scratch: Vec<u8>,
}

impl NestedLevelEncoder {
    /// Encodes the levels of a page, given as runs of definition levels and,
    /// if `rep_bits > 0`, the repetition levels of each run.
    pub fn encode<'a>(
        &mut self,
        runs: impl Iterator<Item = (&'a [u8], &'a [u8])> + Clone,
        def_bits: u8,
        rep_bits: u8,
    ) -> par1_format::errors::Result<()> {
        self.rep.clear();
        self.def.clear();

        if rep_bits > 0 {
            let levels = gather(&mut self.scratch, runs.clone().map(|(_, r)| r));
            crate::rle::encode_levels(levels, rep_bits, &mut self.rep)?;
        }

        let levels = gather(&mut self.scratch, runs.map(|(d, _)| d));
        crate::rle::encode_levels(levels, def_bits, &mut self.def)
    }

    /// The encoded repetition and definition levels.
    pub fn blocks(&self) -> (&[u8], &[u8]) {
        (&self.rep, &self.def)
    }

    /// The length of the Data Page v1 level blocks, see [`Self::write_v1`].
    pub fn v1_len(&self, has_rep: bool) -> usize {
        let rep = if has_rep { 4 + self.rep.len() } else { 0 };
        rep + 4 + self.def.len()
    }

    /// Appends the Data Page v1 level blocks: the repetition levels if
    /// `has_rep`, then the definition levels, each behind its 4-byte
    /// little-endian length.
    pub fn write_v1(&self, has_rep: bool, dst: &mut Vec<u8>) {
        if has_rep {
            dst.extend_from_slice(&(self.rep.len() as u32).to_le_bytes());
            dst.extend_from_slice(&self.rep);
        }

        dst.extend_from_slice(&(self.def.len() as u32).to_le_bytes());
        dst.extend_from_slice(&self.def);
    }
}

/// The concatenation of `runs`, borrowed if there is only one.
fn gather<'s, 'a: 's>(
    scratch: &'s mut Vec<u8>,
    mut runs: impl Iterator<Item = &'a [u8]>,
) -> &'s [u8] {
    let Some(first) = runs.next() else {
        return &[];
    };

    let Some(second) = runs.next() else {
        return first;
    };

    scratch.clear();
    scratch.extend_from_slice(first);
    scratch.extend_from_slice(second);

    for r in runs {
        scratch.extend_from_slice(r);
    }

    scratch
}

fn write_uleb128(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::{self, StdRng, or_miri};
    use rand::{RngExt, SeedableRng};

    /// Decodes a level block written by [`DefLevelEncoder::finish_into`].
    fn decode(block: &[u8], num_values: usize) -> Vec<bool> {
        let len = u32::from_le_bytes(block[..4].try_into().unwrap()) as usize;
        let mut data = &block[4..4 + len];
        assert_eq!(block.len(), 4 + len);
        let mut out = Vec::with_capacity(num_values);
        while !data.is_empty() {
            let mut header = 0u64;
            let mut shift = 0;
            loop {
                let b = data[0];
                data = &data[1..];
                header |= ((b & 0x7f) as u64) << shift;
                shift += 7;

                if b < 0x80 {
                    break;
                }
            }

            if header & 1 == 1 {
                let groups = (header >> 1) as usize;

                for byte in &data[..groups] {
                    for i in 0..8 {
                        out.push((byte >> i) & 1 == 1);
                    }
                }

                data = &data[groups..];
            } else {
                let n = (header >> 1) as usize;
                let v = data[0];
                assert!(v <= 1);
                data = &data[1..];
                out.extend(std::iter::repeat_n(v == 1, n));
            }
        }

        assert!(out.len() >= num_values, "{} < {num_values}", out.len());
        assert!(out.len() < num_values + 8, "trailing padding too long");
        out.truncate(num_values);
        out
    }

    fn bitmap(bits: &[bool]) -> Vec<u8> {
        let mut out = vec![0u8; bits.len().div_ceil(8)];
        for (i, b) in bits.iter().enumerate() {
            out[i / 8] |= (*b as u8) << (i % 8);
        }
        out
    }

    #[test]
    fn random_pushes_roundtrip() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut enc = DefLevelEncoder::default();
        for iter in 0..or_miri(2000, 10) {
            let mut expected = vec![];
            let pushes = rng.random_range(0..6);

            for _ in 0..pushes {
                let len = match rng.random_range(0..4) {
                    0 => rng.random_range(0..10),
                    1 => rng.random_range(0..200),
                    _ => rng.random_range(0..or_miri(3000, 600)),
                };

                match rng.random_range(0..4) {
                    0 => {
                        let v = rng.random_bool(0.5);
                        enc.push_constant(v, len);
                        expected.extend(std::iter::repeat_n(v, len));
                    }
                    k => {
                        let density = [0.0, 0.02, 0.5, 0.98, 1.0][rng.random_range(0..5)];
                        let offset = rng.random_range(0..20);
                        let runs = k == 1;
                        let mut bits: Vec<bool> = Vec::with_capacity(offset + len);
                        while bits.len() < offset + len {
                            let v = rng.random_bool(density);
                            let n = if runs { rng.random_range(1..300) } else { 1 };
                            bits.extend(std::iter::repeat_n(v, n));
                        }

                        bits.truncate(offset + len);
                        enc.push_bitmap(&bitmap(&bits), offset, len);
                        expected.extend_from_slice(&bits[offset..]);
                    }
                }
            }

            let mut block = vec![];
            enc.finish_into(&mut block);
            assert_eq!(decode(&block, expected.len()), expected, "iteration {iter}");
        }
    }

    /// Reference [`plan`]: one level at a time.
    fn plan_reference(
        def: &[u8],
        rep: Option<&[u8]>,
        max_def: u8,
        start: usize,
        end: usize,
        b: &PageBudget,
    ) -> Planned {
        let (mut rows, mut values) = (0, 0);

        for i in start..end {
            let row_start = rep.is_none_or(|r| r[i] == 0);

            if row_start && i > start && b.spent(rows, i - start, values) {
                return Planned {
                    rows,
                    levels: i - start,
                    values,
                    full: true,
                };
            }

            rows += usize::from(row_start);
            values += usize::from(def[i] == max_def);
        }

        Planned {
            rows,
            levels: end - start,
            values,
            full: end > start && b.spent(rows, end - start, values),
        }
    }

    #[test]
    fn plans_match_the_reference() {
        let mut rng = StdRng::seed_from_u64(9);
        for _ in 0..or_miri(3000, 10) {
            let n = rng.random_range(0..600);
            let max_def = rng.random_range(1..4u8);
            let def: Vec<u8> = (0..n).map(|_| rng.random_range(0..=max_def)).collect();
            let p_row = [0.0, 0.05, 0.5, 1.0][rng.random_range(0..4)];
            let mut rep: Vec<u8> = (0..n).map(|_| u8::from(!rng.random_bool(p_row))).collect();

            if let Some(r) = rep.first_mut() {
                *r = 0;
            }

            let starts: Vec<usize> = (0..n).filter(|&i| rep[i] == 0).chain([n]).collect();
            let start = starts[rng.random_range(0..starts.len())];
            let b = PageBudget {
                rows: rng.random_range(0..50),
                levels: rng.random_range(0..400),
                bits: rng.random_range(0..3000),
                level_bits: rng.random_range(0..4),
                value_bits: [0, 1, 32][rng.random_range(0..3)],
            };

            for rep in [Some(rep.as_slice()), None] {
                let got = plan(&def, rep, max_def, start, n, &b);
                assert_eq!(got, plan_reference(&def, rep, max_def, start, n, &b));
            }

            // Skipping rows lands on row starts
            let k = rng.random_range(0..starts.len());
            let from = starts[0];

            if n > 0 {
                assert_eq!(skip_rows(&rep, from, k), starts[k]);
            }

            let mut h = vec![0i64; max_def as usize + 1];
            add_histogram(&def, &mut h);

            for (l, c) in h.iter().enumerate() {
                assert_eq!(
                    *c as usize,
                    def.iter()
                        .map(|&d| usize::from(d == l as u8))
                        .sum::<usize>()
                );
            }
        }
    }

    #[test]
    fn histograms_match_a_scan() {
        let mut rng = StdRng::seed_from_u64(11);
        let long = or_miri(
            vec![63, 64, 65, 127, 128, 129, 255, 256, 257, 1000, 5000],
            vec![65],
        );
        let lengths = test_sizes::lengths(0..=or_miri(20, 9))
            .into_iter()
            .chain(long);
        let bin_counts: &[usize] = or_miri(
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 255, 256],
            &[1, 2, 8, 16, 256],
        );
        for len in lengths {
            for &bins in bin_counts {
                let max = (bins - 1) as u8;

                for skew in [0.0, 0.9, 1.0] {
                    let levels: Vec<u8> = (0..len)
                        .map(|_| match rng.random_bool(skew) {
                            true => max,
                            false => rng.random_range(0..=max),
                        })
                        .collect();

                    let mut expected = vec![3i64; bins];
                    for &l in &levels {
                        expected[l as usize] += 1;
                    }

                    let mut h = vec![3i64; bins];
                    add_histogram(&levels, &mut h);
                    assert_eq!(h, expected, "{len} levels, {bins} bins, skew {skew}");
                }
            }
        }
    }

    #[test]
    fn uniform_runs_are_compact() {
        let mut enc = DefLevelEncoder::default();
        enc.push_constant(true, 20_000);
        let mut block = vec![];
        enc.finish_into(&mut block);
        assert_eq!(block.len(), 4 + 3 + 1);

        enc.push_bitmap(&[0xFF; 1000], 3, 7000);
        enc.push_constant(true, 40);
        enc.push_bitmap(&[0; 10], 0, 70);
        block.clear();
        enc.finish_into(&mut block);

        // 7040 valid as one RLE run, 70 null as another
        assert_eq!(block.len(), 4 + 3 + 3);
        let mut expected = vec![true; 7040];
        expected.extend(vec![false; 70]);
        assert_eq!(decode(&block, expected.len()), expected);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn def_level_encoder_splits_rle_runs_at_max_run() {
        let mut enc = DefLevelEncoder::default();
        enc.push_constant(true, crate::rle::MAX_RUN + 5);
        assert_eq!(enc.v2_block(), [0xFE, 0xFF, 0xFF, 0xFF, 0x0F, 1, 0x0A, 1]);
    }

    #[test]
    fn skips_rows_from_nonzero_positions() {
        let rep = [0, 1, 0, 0, 1, 0];
        assert_eq!(skip_rows(&rep, 2, 0), 2);
        assert_eq!(skip_rows(&rep, 2, 1), 3);
        assert_eq!(skip_rows(&rep, 2, 2), 5);
        assert_eq!(skip_rows(&rep, 2, 3), 6);
        assert_eq!(skip_rows(&rep, 6, 1), 6);
    }

    #[test]
    fn zero_byte_count_handles_every_adjacent_byte_pair() {
        let bytes: Vec<u8> = if cfg!(miri) {
            vec![0, 1, 2, 0x7e, 0x7f, 0x80, 0x81, 0xfe, 0xff]
        } else {
            (0..=u8::MAX).collect()
        };
        for &a in &bytes {
            for &b in &bytes {
                let word = [0xff, a, b, 1, 0, 1, 0x80, 0x7f];
                let zeros = 1 + usize::from(a == 0) + usize::from(b == 0);
                assert_eq!(count_zero_bytes(u64::from_ne_bytes(word)), zeros);
            }
        }
    }

    #[test]
    fn block_row_skips_match_the_scalar_model() {
        let lens: &[usize] = or_miri(
            &[0, 1, 7, 8, 9, 255, 256, 257, 258, 511, 512, 513, 1025],
            &[0, 8, 255, 256, 257],
        );
        let patterns: &[usize] = or_miri(&[0, 1, 2, 3, 4], &[0, 2, 4]);
        for &len in lens {
            for &pattern in patterns {
                let rep: Vec<u8> = (0..len)
                    .map(|i| match pattern {
                        0 => 0,
                        1 => 1,
                        2 => (i % 2 != 0).into(),
                        3 => (i % 263 != 0).into(),
                        _ => {
                            if i % 7 < 3 {
                                0
                            } else {
                                u8::MAX
                            }
                        }
                    })
                    .collect();
                let start_positions: Vec<usize> = if cfg!(miri) {
                    let mut pos = vec![0, 8, 255, 256, len.saturating_sub(1), len, usize::MAX];
                    pos.retain(|&p| p <= len || p == usize::MAX);
                    pos.sort_unstable();
                    pos.dedup();
                    pos
                } else {
                    (0..=10)
                        .chain(250..=262)
                        .chain(505..=519)
                        .chain([len.saturating_sub(1), len, len + 1, usize::MAX])
                        .collect()
                };
                for from in start_positions {
                    let starts: Vec<_> = rep
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &level)| (i > from && level == 0).then_some(i))
                        .collect();
                    let ks: Vec<usize> = if cfg!(miri) {
                        let mut v = vec![0, 1, 2, starts.len(), starts.len() + 1, usize::MAX];
                        v.sort_unstable();
                        v.dedup();
                        v
                    } else {
                        test_sizes::lengths(0..=starts.len() + 2)
                            .into_iter()
                            .chain([usize::MAX])
                            .collect()
                    };
                    for k in ks {
                        let expected = if k == 0 {
                            from
                        } else {
                            starts.get(k - 1).copied().unwrap_or(len)
                        };
                        assert_eq!(
                            skip_rows(&rep, from, k),
                            expected,
                            "len={len}, pattern={pattern}, from={from}, k={k}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fill_reached_levels_matches_scalar() {
        const MARKER: u8 = u8::MAX;
        let fill_ref =
            |def: &mut [u8], reach: Option<BitSlice<'_>>, valid: BitSlice<'_>, lv: [u8; 2]| {
                let mut slots = (0..valid.len()).filter(|&i| reach.is_none_or(|r| r.is_valid(i)));
                for d in def.iter_mut().filter(|d| **d == MARKER) {
                    let s = slots.next().unwrap();
                    *d = lv[usize::from(valid.is_valid(s))];
                }
                assert_eq!(slots.next(), None);
            };
        let def_lens: &[usize] = or_miri(
            &[0, 1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 130, 317],
            &[0, 1, 32, 64, 65, 130],
        );
        let v_offs: &[usize] = or_miri(&[0, 3, 7], &[0, 7]);
        for &def_len in def_lens {
            for &v_off in v_offs {
                for r_off in [0, 5] {
                    for mode in [0u8, 1, 2, 3] {
                        let base_def: Vec<u8> = (0..def_len)
                            .map(|i| match mode {
                                0 => MARKER,
                                1 => 1,
                                2 if (i * 7 + 3) % 5 != 0 => MARKER,
                                3 if (i * 13 + 1) % 11 == 0 => MARKER,
                                _ => (i % 4) as u8,
                            })
                            .collect();
                        let reached_cnt = base_def
                            .iter()
                            .fold(0usize, |n, &d| n + usize::from(d == MARKER));
                        // Dense (`reach = None`).
                        let v_bytes: Vec<u8> = (0..(v_off + reached_cnt).div_ceil(8) + 1)
                            .map(|i| ((i * 53 + 17) & 0xff) as u8)
                            .collect();
                        let valid = BitSlice::try_new(&v_bytes, v_off, reached_cnt).unwrap();
                        let mut got = base_def.clone();
                        let mut want = base_def.clone();
                        fill_reached_levels(&mut got, MARKER, None, valid, [2, 3]);
                        fill_ref(&mut want, None, valid, [2, 3]);
                        assert_eq!(got, want, "dense len={def_len} v_off={v_off} mode={mode}");

                        // Filtered (`reach = Some`, including reversed level pair and all-zero words).
                        let mut reach_bits = Vec::new();
                        let mut placed = 0usize;
                        let mut idx = 0usize;
                        while placed < reached_cnt {
                            let set = if idx / 64 == 1 {
                                false
                            } else {
                                !(idx * 11 + 3).is_multiple_of(3)
                            };
                            reach_bits.push(set);
                            placed += usize::from(set);
                            idx += 1;
                        }
                        reach_bits.extend([false; 9]);
                        let slot_len = reach_bits.len();
                        let mut r_bytes = vec![0u8; (r_off + slot_len).div_ceil(8) + 1];
                        for (i, &bit) in reach_bits.iter().enumerate() {
                            if bit {
                                r_bytes[(r_off + i) >> 3] |= 1 << ((r_off + i) & 7);
                            }
                        }
                        let v_bytes2: Vec<u8> = (0..(v_off + slot_len).div_ceil(8) + 1)
                            .map(|i| ((i * 97 + 11) & 0xff) as u8)
                            .collect();
                        let reach = BitSlice::try_new(&r_bytes, r_off, slot_len).unwrap();
                        let valid2 = BitSlice::try_new(&v_bytes2, v_off, slot_len).unwrap();
                        let mut got2 = base_def.clone();
                        let mut want2 = base_def.clone();
                        fill_reached_levels(&mut got2, MARKER, Some(reach), valid2, [5, 2]);
                        fill_ref(&mut want2, Some(reach), valid2, [5, 2]);
                        assert_eq!(
                            got2, want2,
                            "reach len={def_len} v_off={v_off} r_off={r_off}"
                        );
                    }
                }
            }
        }
    }
}
