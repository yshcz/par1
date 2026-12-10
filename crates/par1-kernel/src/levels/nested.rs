//! Kernels of the levels of nested columns, under the
//! [decoding contract](crate#decoding-contract): the repetition levels of a
//! page and where its rows start ([`RepDecoder`], [`find_row_start`]),
//! whether the levels of a leaf fit the lists above it, which levels are
//! slots of a node of the Arrow array being assembled and whether those are
//! valid, and the offsets of lists.
//!
//! Levels arrive decoded to bytes ([`LevelDecoder::decode`](super::LevelDecoder::decode)),
//! one definition level and (with repetition) one repetition level each. A
//! node has a slot at a level whose definition level is at least the node's
//! *slot level* (the element level of the innermost list above it, 0 at the
//! top: a lower level is a null or empty list above, with no slot here) and
//! whose repetition level is at most the node's *slot repetition level* (the
//! repetition level of that list, 0 at the top: a higher one continues a list
//! inside the node).
//!
//! A definition level of `None` stands for levels all at the maximum, at or
//! above every level a kernel compares them with.

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::Offset;
use par1_ir::bitmap::BitBufferBuilder;

use crate::bitpack::{read_u64_le, unpack_into};
use crate::buffers::reserve;
use crate::levels::decode::BitSink;
use crate::levels::{LevelDecoder, count_eq, level_bit_width, mask};
use crate::rle::{HybridDecoder, Run, split_length_prefixed};

/// Decoder of the repetition levels of a data page, which skips rows a run
/// at a time ([`Self::skip_rows`]).
///
/// The levels are RLE / bit-packing hybrid encoded, but for the deprecated
/// `BIT_PACKED` encoding of Data Page v1 (decoded by a [`LevelDecoder`]), in
/// which every level takes its bits in the page.
#[derive(Debug, Clone)]
pub struct RepDecoder<'a> {
    inner: RepInner<'a>,
    max_level: u8,
}

#[derive(Debug, Clone)]
enum RepInner<'a> {
    Hybrid(HybridDecoder<'a>),
    Levels(LevelDecoder<'a>),
}

/// What [`RepDecoder::skip_rows`] passed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowSkip {
    /// The levels skipped.
    pub levels: usize,
    /// The levels of repetition level 0 among them: the rows started.
    pub rows: usize,
    /// Whether the skip ended before a level of repetition level 0, rather
    /// than at the end of the levels it was given.
    pub at_row_start: bool,
}

/// Levels unpacked at a time by [`RepDecoder::skip_rows`] outside RLE runs.
const SKIP_BLOCK: usize = 256;

impl<'a> RepDecoder<'a> {
    /// A decoder of levels up to `max_level` RLE / bit-packing hybrid
    /// encoded in `data`, without length prefix: a Data Page v2 level block.
    pub fn rle(data: &'a [u8], max_level: u8) -> Result<Self> {
        let inner = match max_level {
            0 => RepInner::Levels(LevelDecoder::rle(data, 0)?),
            _ => RepInner::Hybrid(HybridDecoder::new(data, level_bit_width(max_level))?),
        };
        Ok(Self { inner, max_level })
    }

    /// A decoder of the `num_values` levels up to `max_level` at the start
    /// of the data `data` of a Data Page v1, in `encoding` (`RLE` or
    /// `BIT_PACKED`), and the bytes after them, as [`LevelDecoder::v1`].
    pub fn v1(
        encoding: Encoding,
        data: &'a [u8],
        max_level: u8,
        num_values: usize,
    ) -> Result<(Self, &'a [u8])> {
        if max_level > 0 && encoding == Encoding::RLE {
            let (block, rest) = split_length_prefixed(data, "levels")?;
            return Ok((Self::rle(block, max_level)?, rest));
        }
        let (levels, rest) = LevelDecoder::v1(encoding, data, max_level, num_values)?;
        let inner = RepInner::Levels(levels);
        Ok((Self { inner, max_level }, rest))
    }

    /// Appends the next `n` levels to `out`; fails if fewer levels remain,
    /// or a level exceeds the maximum.
    pub fn decode(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        let decoder = match &mut self.inner {
            RepInner::Levels(levels) => return levels.decode(n, out),
            RepInner::Hybrid(decoder) => decoder,
        };
        reserve(out, n)?;
        let len = out.len();
        let dst = &mut out.spare_capacity_mut()[..n];
        if u32::from(self.max_level) == (1u32 << decoder.bit_width()) - 1 {
            decoder.decode_to::<u8, false>(dst)?;
        } else {
            let top = decoder.decode_to::<u8, true>(dst)?;
            if top > u32::from(self.max_level) {
                return Err(level_error(top, self.max_level));
            }
        }
        // SAFETY: `decode_to` succeeded, so it wrote the `n` elements after
        // the first `len`
        unsafe { out.set_len(len + n) };
        Ok(())
    }

    /// Skips the next `n` levels.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        match &mut self.inner {
            RepInner::Levels(levels) => levels.skip(n),
            RepInner::Hybrid(decoder) => decoder.skip(n),
        }
    }

    /// Skips levels, at most `max`, up to the level that starts row `rows`
    /// (from 0, counting the next level of repetition level 0 as the start
    /// of row 0): `rows` rows if the next level starts a row.
    ///
    /// Costs a few operations per RLE run, whatever its length, and unpacks
    /// bit-packed levels in blocks of a fixed size: the work is bounded by
    /// the bytes of the levels and by `rows`, not by the number of levels a
    /// run stands for. Fails on a level above the maximum, or if fewer than
    /// the levels to skip remain.
    pub fn skip_rows(&mut self, rows: usize, max: usize) -> Result<RowSkip> {
        let mut skip = RowSkip {
            levels: 0,
            rows: 0,
            at_row_start: false,
        };
        if self.max_level == 0 {
            let take = rows.min(max);
            self.skip(take)?;
            skip.levels = take;
            skip.rows = take;
            skip.at_row_start = rows < max;
            return Ok(skip);
        }
        match &mut self.inner {
            RepInner::Hybrid(decoder) => {
                let bit_width = decoder.bit_width();
                let max_level = self.max_level;
                if bit_width == 1 && max_level >= 1 {
                    return skip_rows_bw1(decoder, max_level, rows, max);
                }
                if bit_width == 2 && max_level >= 2 {
                    return skip_rows_bw2(decoder, max_level, rows, max);
                }

                let mut block = [0u8; SKIP_BLOCK];
                let exact_width = u32::from(max_level) == (1u32 << bit_width) - 1;
                while skip.levels < max {
                    if let Some((value, len)) = decoder.peek_rle()? {
                        if value > u32::from(max_level) {
                            return Err(level_error(value, max_level));
                        }
                        let len = len.min(max - skip.levels);
                        let k = match value {
                            0 => len.min(rows - skip.rows),
                            _ => len,
                        };
                        if k == 0 {
                            skip.at_row_start = true;
                            return Ok(skip);
                        }
                        decoder.skip(k)?;
                        skip.levels += k;
                        if value == 0 {
                            skip.rows += k;
                        }
                        continue;
                    }

                    let k = (max - skip.levels).min(SKIP_BLOCK);
                    let saved = decoder.clone();
                    let Some(run) = decoder.next_run(k)? else {
                        return Err(ParquetError::EOF(format!("expected {k} repetition levels")));
                    };
                    let len = match run {
                        Run::BitPacked { data, offset, len } => {
                            if exact_width {
                                unpack_into::<u8, false>(
                                    bit_width,
                                    data.data(),
                                    offset,
                                    &mut block[..len],
                                );
                            } else {
                                let top = unpack_into::<u8, true>(
                                    bit_width,
                                    data.data(),
                                    offset,
                                    &mut block[..len],
                                );
                                if top > u32::from(max_level) {
                                    return Err(level_error(top, max_level));
                                }
                            }
                            len
                        }
                        Run::Rle { value, len } => {
                            if value > u32::from(max_level) {
                                return Err(level_error(value, max_level));
                            }
                            block[..len].fill(value as u8);
                            len
                        }
                    };
                    match find_row_start(&block[..len], rows - skip.rows) {
                        Ok(pos) => {
                            *decoder = saved;
                            decoder.skip(pos)?;
                            skip.levels += pos;
                            skip.rows = rows;
                            skip.at_row_start = true;
                            return Ok(skip);
                        }
                        Err(zeros) => {
                            skip.levels += len;
                            skip.rows += zeros;
                        }
                    }
                }
            }
            RepInner::Levels(levels) => {
                let mut block = Vec::new();
                while skip.levels < max {
                    let k = (max - skip.levels).min(SKIP_BLOCK);
                    let saved = levels.clone();
                    block.clear();
                    levels.decode(k, &mut block)?;
                    match find_row_start(&block, rows - skip.rows) {
                        Ok(pos) => {
                            *levels = saved;
                            levels.skip(pos)?;
                            skip.levels += pos;
                            skip.rows = rows;
                            skip.at_row_start = true;
                            return Ok(skip);
                        }
                        Err(zeros) => {
                            skip.levels += k;
                            skip.rows += zeros;
                        }
                    }
                }
            }
        }
        Ok(skip)
    }
}

#[cold]
fn level_error(level: u32, max: u8) -> ParquetError {
    ParquetError::General(format!("level {level} exceeds the maximum level {max}"))
}

/// Bit index (`0..64`) of the `n`-th set bit (0-indexed) in `mask`.
#[inline(always)]
fn select_nth_bit_portable(mut mask: u64, mut n: usize) -> usize {
    debug_assert!(n < mask.count_ones() as usize);
    while n > 0 {
        mask &= mask - 1;
        n -= 1;
    }
    mask.trailing_zeros() as usize
}

/// BMI2 `pdep`-accelerated `select_nth_bit`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "bmi2")]
#[inline]
fn select_nth_bit_bmi2(mask: u64, n: usize) -> usize {
    debug_assert!(n < mask.count_ones() as usize);
    std::arch::x86_64::_pdep_u64(1u64 << n, mask).trailing_zeros() as usize
}

/// Direct bit-word row skipping for `bit_width == 1` (`max_level >= 1`).
#[inline(always)]
fn skip_rows_bw1_impl<const BMI2: bool>(
    decoder: &mut HybridDecoder<'_>,
    max_level: u8,
    rows: usize,
    max: usize,
) -> Result<RowSkip> {
    let mut skip = RowSkip {
        levels: 0,
        rows: 0,
        at_row_start: false,
    };
    while skip.levels < max {
        let want = max - skip.levels;
        let Some(run) = decoder.peek_run(want)? else {
            return Err(ParquetError::EOF(format!(
                "expected {want} repetition levels"
            )));
        };
        match run {
            Run::Rle { value, len } => {
                if value > u32::from(max_level) {
                    return Err(level_error(value, max_level));
                }
                let k = match value {
                    0 => len.min(rows - skip.rows),
                    _ => len,
                };
                if k == 0 {
                    skip.at_row_start = true;
                    return Ok(skip);
                }
                decoder.skip(k)?;
                skip.levels += k;
                if value == 0 {
                    skip.rows += k;
                }
            }
            Run::BitPacked { data, offset, len } => {
                let bytes = data.data();
                let mut done = 0usize;
                let mut rem = rows - skip.rows;
                let mut bit_pos = offset;
                while done < len {
                    let byte_idx = bit_pos / 8;
                    let bit_shift = bit_pos % 8;
                    let take = (len - done).min(64 - bit_shift);
                    let raw = if byte_idx + 8 <= bytes.len() {
                        u64::from_le_bytes(
                            bytes[byte_idx..byte_idx + 8]
                                .try_into()
                                .expect("8 bytes in bounds"),
                        )
                    } else {
                        read_u64_le(bytes, byte_idx)
                    };
                    let word = raw >> bit_shift;
                    let valid_mask = if take == 64 {
                        u64::MAX
                    } else {
                        (1u64 << take) - 1
                    };
                    let zeros = (!word) & valid_mask;
                    let zc = zeros.count_ones() as usize;
                    if zc > rem {
                        let bit_idx = {
                            #[cfg(all(target_arch = "x86_64", not(miri)))]
                            {
                                if BMI2 {
                                    // SAFETY: `BMI2 == true` is only instantiated
                                    // inside `skip_rows_bw1_popcnt_bmi2`.
                                    unsafe { select_nth_bit_bmi2(zeros, rem) }
                                } else {
                                    select_nth_bit_portable(zeros, rem)
                                }
                            }
                            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
                            {
                                let _ = BMI2;
                                select_nth_bit_portable(zeros, rem)
                            }
                        };
                        let pos = done + bit_idx;
                        decoder.skip(pos)?;
                        skip.levels += pos;
                        skip.rows = rows;
                        skip.at_row_start = true;
                        return Ok(skip);
                    }
                    rem -= zc;
                    done += take;
                    bit_pos += take;
                }
                decoder.skip(len)?;
                skip.levels += len;
                skip.rows = rows - rem;
            }
        }
    }
    Ok(skip)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "popcnt,bmi2")]
fn skip_rows_bw1_popcnt_bmi2(
    decoder: &mut HybridDecoder<'_>,
    max_level: u8,
    rows: usize,
    max: usize,
) -> Result<RowSkip> {
    skip_rows_bw1_impl::<true>(decoder, max_level, rows, max)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "popcnt")]
fn skip_rows_bw1_popcnt(
    decoder: &mut HybridDecoder<'_>,
    max_level: u8,
    rows: usize,
    max: usize,
) -> Result<RowSkip> {
    skip_rows_bw1_impl::<false>(decoder, max_level, rows, max)
}

fn skip_rows_bw1(
    decoder: &mut HybridDecoder<'_>,
    max_level: u8,
    rows: usize,
    max: usize,
) -> Result<RowSkip> {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if std::is_x86_feature_detected!("popcnt") {
        if crate::cpu::has_fast_bmi2() {
            // SAFETY: `popcnt` and fast `bmi2` verified above.
            return unsafe { skip_rows_bw1_popcnt_bmi2(decoder, max_level, rows, max) };
        }
        // SAFETY: `popcnt` verified above.
        return unsafe { skip_rows_bw1_popcnt(decoder, max_level, rows, max) };
    }
    skip_rows_bw1_impl::<false>(decoder, max_level, rows, max)
}

/// Direct 2-bit SWAR row skipping for `bit_width == 2` (`max_level >= 2`).
#[inline(always)]
fn skip_rows_bw2_impl<const BMI2: bool>(
    decoder: &mut HybridDecoder<'_>,
    max_level: u8,
    rows: usize,
    max: usize,
) -> Result<RowSkip> {
    const EVEN_BITS: u64 = 0x5555_5555_5555_5555;
    let exact_width = max_level >= 3;

    let mut skip = RowSkip {
        levels: 0,
        rows: 0,
        at_row_start: false,
    };
    while skip.levels < max {
        let want = max - skip.levels;
        let Some(run) = decoder.peek_run(want)? else {
            return Err(ParquetError::EOF(format!(
                "expected {want} repetition levels"
            )));
        };
        match run {
            Run::Rle { value, len } => {
                if value > u32::from(max_level) {
                    return Err(level_error(value, max_level));
                }
                let k = match value {
                    0 => len.min(rows - skip.rows),
                    _ => len,
                };
                if k == 0 {
                    skip.at_row_start = true;
                    return Ok(skip);
                }
                decoder.skip(k)?;
                skip.levels += k;
                if value == 0 {
                    skip.rows += k;
                }
            }
            Run::BitPacked { data, offset, len } => {
                let bytes = data.data();
                let mut done = 0usize;
                let mut rem = rows - skip.rows;
                let mut bit_pos = offset * 2;
                while done < len {
                    let byte_idx = bit_pos / 8;
                    let bit_shift = bit_pos % 8;
                    let take = (len - done).min((64 - bit_shift) / 2);
                    let raw = if byte_idx + 8 <= bytes.len() {
                        u64::from_le_bytes(
                            bytes[byte_idx..byte_idx + 8]
                                .try_into()
                                .expect("8 bytes in bounds"),
                        )
                    } else {
                        read_u64_le(bytes, byte_idx)
                    };
                    let word = raw >> bit_shift;
                    let valid_even = if take == 32 {
                        EVEN_BITS
                    } else {
                        EVEN_BITS & ((1u64 << (2 * take)) - 1)
                    };
                    let bad = if exact_width {
                        0
                    } else {
                        word & (word >> 1) & valid_even
                    };
                    let zeros = !(word | (word >> 1)) & valid_even;
                    let zc = zeros.count_ones() as usize;
                    if zc > rem {
                        let bit_idx = {
                            #[cfg(all(target_arch = "x86_64", not(miri)))]
                            {
                                if BMI2 {
                                    // SAFETY: `BMI2 == true` is only instantiated
                                    // inside `skip_rows_bw2_popcnt_bmi2`.
                                    unsafe { select_nth_bit_bmi2(zeros, rem) }
                                } else {
                                    select_nth_bit_portable(zeros, rem)
                                }
                            }
                            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
                            {
                                let _ = BMI2;
                                select_nth_bit_portable(zeros, rem)
                            }
                        };
                        if bad != 0 {
                            let prefix_mask = if bit_idx == 0 {
                                0
                            } else {
                                (1u64 << bit_idx) - 1
                            };
                            if (bad & prefix_mask) != 0 {
                                return Err(level_error(3, max_level));
                            }
                        }
                        let pos = done + (bit_idx >> 1);
                        decoder.skip(pos)?;
                        skip.levels += pos;
                        skip.rows = rows;
                        skip.at_row_start = true;
                        return Ok(skip);
                    }
                    if bad != 0 {
                        return Err(level_error(3, max_level));
                    }
                    rem -= zc;
                    done += take;
                    bit_pos += take * 2;
                }
                decoder.skip(len)?;
                skip.levels += len;
                skip.rows = rows - rem;
            }
        }
    }
    Ok(skip)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "popcnt,bmi2")]
fn skip_rows_bw2_popcnt_bmi2(
    decoder: &mut HybridDecoder<'_>,
    max_level: u8,
    rows: usize,
    max: usize,
) -> Result<RowSkip> {
    skip_rows_bw2_impl::<true>(decoder, max_level, rows, max)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "popcnt")]
fn skip_rows_bw2_popcnt(
    decoder: &mut HybridDecoder<'_>,
    max_level: u8,
    rows: usize,
    max: usize,
) -> Result<RowSkip> {
    skip_rows_bw2_impl::<false>(decoder, max_level, rows, max)
}

fn skip_rows_bw2(
    decoder: &mut HybridDecoder<'_>,
    max_level: u8,
    rows: usize,
    max: usize,
) -> Result<RowSkip> {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if std::is_x86_feature_detected!("popcnt") {
        if crate::cpu::has_fast_bmi2() {
            // SAFETY: `popcnt` and fast `bmi2` verified above.
            return unsafe { skip_rows_bw2_popcnt_bmi2(decoder, max_level, rows, max) };
        }
        // SAFETY: `popcnt` verified above.
        return unsafe { skip_rows_bw2_popcnt(decoder, max_level, rows, max) };
    }
    skip_rows_bw2_impl::<false>(decoder, max_level, rows, max)
}

/// The number of `levels` at or above `v`.
#[inline]
pub fn count_ge(levels: &[u8], v: u8) -> usize {
    // Byte counters per chunk, so that the comparisons vectorize
    let (chunks, rest) = levels.as_chunks::<64>();
    let mut n = 0;
    for c in chunks {
        n += c.iter().map(|&x| u8::from(x >= v)).sum::<u8>() as usize;
    }
    n + rest.iter().map(|&x| usize::from(x >= v)).sum::<usize>()
}

/// The number of `levels` below `v`.
#[inline]
fn count_lt(levels: &[u8], v: u8) -> usize {
    levels.len() - count_ge(levels, v)
}

/// The number of pairs of `def` and `rep` (of one length) for which `f`
/// holds, counted in bytes per chunk so that the comparisons vectorize.
#[inline(always)]
fn count_pairs(def: &[u8], rep: &[u8], f: impl Fn(u8, u8) -> bool) -> usize {
    let (dc, dr) = def.as_chunks::<64>();
    let (rc, rr) = rep.as_chunks::<64>();
    let mut n = 0;
    for (d, r) in dc.iter().zip(rc) {
        n += d
            .iter()
            .zip(r)
            .map(|(&d, &r)| u8::from(f(d, r)))
            .sum::<u8>() as usize;
    }
    n + dr
        .iter()
        .zip(rr)
        .map(|(&d, &r)| usize::from(f(d, r)))
        .sum::<usize>()
}

/// The position in `rep` of its `k`th repetition level 0 (from 0): the start
/// of row `k` of levels that start a row. `Err` with the number of 0s when
/// `rep` has `k` or fewer.
pub fn find_row_start(rep: &[u8], k: usize) -> core::result::Result<usize, usize> {
    const BLOCK: usize = 256;
    let mut left = k;
    for (b, block) in rep.chunks(BLOCK).enumerate() {
        let zeros = count_eq(block, 0);
        if zeros > left {
            let found = block
                .iter()
                .enumerate()
                .filter(|(_, r)| **r == 0)
                .nth(left)
                .map(|(i, _)| i);
            if let Some(i) = found {
                return Ok(b * BLOCK + i);
            }
        }
        left -= zeros.min(left);
    }
    Err(k - left)
}

#[cold]
fn length_error(def: usize, rep: usize) -> ParquetError {
    ParquetError::General(format!(
        "{def} definition levels for {rep} repetition levels"
    ))
}

/// Checks that the levels of a leaf fit the lists above it: a level of
/// repetition level `r > 0` is a new element of the list of repetition level
/// `r`, so the list has elements, and that level and the one before it are
/// at least at the element level of that list. `list_defs[r - 1]` is the
/// element level of the list of repetition level `r`; `prev_def` is the
/// definition level of the level before the first (any, if the first has
/// repetition level 0).
///
/// A repetition level past the lists of `list_defs` is an error too.
pub fn check_nesting(def: &[u8], rep: &[u8], list_defs: &[u8], prev_def: u8) -> Result<()> {
    check_nesting_inner::<false>(def, rep, list_defs, prev_def)
}

/// Same as [`check_nesting`] when the caller has already verified that every
/// entry in `rep` is at most `list_defs.len()` (e.g. from [`RepDecoder::decode`]).
pub fn check_nesting_bounded(def: &[u8], rep: &[u8], list_defs: &[u8], prev_def: u8) -> Result<()> {
    check_nesting_inner::<true>(def, rep, list_defs, prev_def)
}

#[inline(always)]
fn mask_eq<const AVX2: bool>(levels: &[u8; 64], v: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if AVX2 {
        // SAFETY: `AVX2 == true` is only instantiated inside a caller with AVX2 enabled.
        return unsafe { mask::avx2::eq(levels, v) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = AVX2;
    mask::eq(levels, v)
}

#[inline(always)]
fn mask_ge<const AVX2: bool>(levels: &[u8; 64], v: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if AVX2 {
        // SAFETY: `AVX2 == true` is only instantiated inside a caller with AVX2 enabled.
        return unsafe { mask::avx2::ge(levels, v) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = AVX2;
    mask::ge(levels, v)
}

#[inline(always)]
fn mask_le<const AVX2: bool>(levels: &[u8; 64], v: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if AVX2 {
        // SAFETY: `AVX2 == true` is only instantiated inside a caller with AVX2 enabled.
        return unsafe { mask::avx2::le(levels, v) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = AVX2;
    mask::le(levels, v)
}

#[inline(always)]
fn low_bits(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

#[inline(always)]
fn all_ge_impl<const AVX2: bool>(levels: &[u8], v: u8) -> bool {
    let (chunks, rest) = levels.as_chunks::<64>();
    for c in chunks {
        if mask_ge::<AVX2>(c, v) != u64::MAX {
            return false;
        }
    }
    rest.iter().all(|&x| x >= v)
}

#[inline(always)]
fn check_nesting_fast<const BOUNDED: bool, const AVX2: bool>(
    def: &[u8],
    rep: &[u8],
    list_defs: &[u8],
    prev_def: u8,
) -> bool {
    let top_need = *list_defs.last().unwrap();
    if BOUNDED && prev_def >= top_need && all_ge_impl::<AVX2>(def, top_need) {
        return false;
    }
    match *list_defs {
        [l0] => nesting_bad_1_impl::<BOUNDED, AVX2>(def, rep, l0, prev_def),
        [l0, l1] => nesting_bad_2_impl::<BOUNDED, AVX2>(def, rep, l0, l1, prev_def),
        _ => nesting_bad_ascending(def, rep, list_defs, prev_def),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn check_nesting_fast_avx2<const BOUNDED: bool>(
    def: &[u8],
    rep: &[u8],
    list_defs: &[u8],
    prev_def: u8,
) -> bool {
    check_nesting_fast::<BOUNDED, true>(def, rep, list_defs, prev_def)
}

fn check_nesting_inner<const BOUNDED: bool>(
    def: &[u8],
    rep: &[u8],
    list_defs: &[u8],
    prev_def: u8,
) -> Result<()> {
    if def.len() != rep.len() {
        return Err(length_error(def.len(), rep.len()));
    }
    if def.is_empty() {
        return Ok(());
    }
    if BOUNDED {
        debug_assert!(rep.iter().all(|&r| usize::from(r) <= list_defs.len()));
    }
    if list_defs.is_empty() {
        return if BOUNDED || count_ge(rep, 1) == 0 {
            Ok(())
        } else {
            check_nesting_slow(def, rep, list_defs, prev_def)
        };
    }
    let ascending = list_defs.windows(2).all(|w| w[0] < w[1]);
    if !ascending || list_defs.len() > 8 {
        return check_nesting_slow(def, rep, list_defs, prev_def);
    }

    let bad = {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified above.
            unsafe { check_nesting_fast_avx2::<BOUNDED>(def, rep, list_defs, prev_def) }
        } else {
            check_nesting_fast::<BOUNDED, false>(def, rep, list_defs, prev_def)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            check_nesting_fast::<BOUNDED, false>(def, rep, list_defs, prev_def)
        }
    };
    if !bad {
        return Ok(());
    }
    check_nesting_slow(def, rep, list_defs, prev_def)
}

#[cold]
#[inline(never)]
fn check_nesting_slow(def: &[u8], rep: &[u8], list_defs: &[u8], prev_def: u8) -> Result<()> {
    let mut need = [u16::MAX; 256];
    need[0] = 0;
    for (slot, &d) in need.iter_mut().skip(1).zip(list_defs) {
        *slot = u16::from(d);
    }
    let mut prev = prev_def;
    for (i, (&d, &r)) in def.iter().zip(rep).enumerate() {
        let n = need[usize::from(r)];
        if u16::from(d.min(prev)) < n {
            return Err(ParquetError::General(format!(
                "level {i} (definition {d}, repetition {r}, after definition {prev}) does not fit \
                 the lists above the column"
            )));
        }
        prev = d;
    }
    Ok(())
}

/// 64-byte SIMD bitmask nesting check for a single list level `[l0]`.
#[inline(always)]
fn nesting_bad_1_impl<const BOUNDED: bool, const AVX2: bool>(
    def: &[u8],
    rep: &[u8],
    l0: u8,
    prev_def: u8,
) -> bool {
    let mut prev_ge = u64::from(prev_def >= l0);
    let (def_chunks, def_rest) = def.as_chunks::<64>();
    let (rep_chunks, rep_rest) = rep.as_chunks::<64>();
    for (d, r) in def_chunks.iter().zip(rep_chunks) {
        let ge = mask_ge::<AVX2>(d, l0);
        let ok = ge & ((ge << 1) | prev_ge);
        let bad = if BOUNDED {
            mask_ge::<AVX2>(r, 1) & !ok
        } else {
            (mask_eq::<AVX2>(r, 1) & !ok) | mask_ge::<AVX2>(r, 2)
        };
        if bad != 0 {
            return true;
        }
        prev_ge = ge >> 63;
    }
    if def_rest.is_empty() {
        return false;
    }
    let (d, bits) = mask::pad(def_rest);
    let (r, _) = mask::pad(rep_rest);
    let ge = mask_ge::<AVX2>(&d, l0);
    let ok = ge & ((ge << 1) | prev_ge);
    let bad = if BOUNDED {
        mask_ge::<AVX2>(&r, 1) & !ok
    } else {
        (mask_eq::<AVX2>(&r, 1) & !ok) | mask_ge::<AVX2>(&r, 2)
    };
    (bad & bits) != 0
}

/// 64-byte SIMD bitmask nesting check for two ascending list levels `[l0, l1]`.
#[inline(always)]
fn nesting_bad_2_impl<const BOUNDED: bool, const AVX2: bool>(
    def: &[u8],
    rep: &[u8],
    l0: u8,
    l1: u8,
    prev_def: u8,
) -> bool {
    let mut prev_ge0 = u64::from(prev_def >= l0);
    let mut prev_ge1 = u64::from(prev_def >= l1);
    let (def_chunks, def_rest) = def.as_chunks::<64>();
    let (rep_chunks, rep_rest) = rep.as_chunks::<64>();
    for (d, r) in def_chunks.iter().zip(rep_chunks) {
        let ge0 = mask_ge::<AVX2>(d, l0);
        let ok0 = ge0 & ((ge0 << 1) | prev_ge0);
        let ge1 = mask_ge::<AVX2>(d, l1);
        let ok1 = ge1 & ((ge1 << 1) | prev_ge1);
        let bad = (mask_ge::<AVX2>(r, 1) & !ok0)
            | (mask_ge::<AVX2>(r, 2) & !ok1)
            | if BOUNDED { 0 } else { mask_ge::<AVX2>(r, 3) };
        if bad != 0 {
            return true;
        }
        prev_ge0 = ge0 >> 63;
        prev_ge1 = ge1 >> 63;
    }
    if def_rest.is_empty() {
        return false;
    }
    let (d, bits) = mask::pad(def_rest);
    let (r, _) = mask::pad(rep_rest);
    let ge0 = mask_ge::<AVX2>(&d, l0);
    let ok0 = ge0 & ((ge0 << 1) | prev_ge0);
    let ge1 = mask_ge::<AVX2>(&d, l1);
    let ok1 = ge1 & ((ge1 << 1) | prev_ge1);
    let bad = (mask_ge::<AVX2>(&r, 1) & !ok0)
        | (mask_ge::<AVX2>(&r, 2) & !ok1)
        | if BOUNDED { 0 } else { mask_ge::<AVX2>(&r, 3) };
    (bad & bits) != 0
}

/// General chunked nesting check for 3..=8 ascending list levels.
fn nesting_bad_ascending(def: &[u8], rep: &[u8], list_defs: &[u8], prev_def: u8) -> bool {
    const CHUNK: usize = 64;
    let fits = |d: &[u8], prev: &[u8], r: &[u8]| {
        let mut bad = 0u8;
        let mut lists = [0u8; CHUNK];
        for &l in list_defs {
            for ((n, &d), &p) in lists.iter_mut().zip(d).zip(prev) {
                *n += u8::from(d.min(p) >= l);
            }
        }
        for (&r, &n) in r.iter().zip(&lists) {
            bad |= u8::from(r > n);
        }
        bad == 0
    };
    let mut prev = prev_def;
    let (def_chunks, def_rest) = def.as_chunks::<CHUNK>();
    let (rep_chunks, rep_rest) = rep.as_chunks::<CHUNK>();
    let mut before = [0u8; CHUNK];
    for (d, r) in def_chunks.iter().zip(rep_chunks) {
        before[0] = prev;
        before[1..].copy_from_slice(&d[..CHUNK - 1]);
        if !fits(d, &before, r) {
            return true;
        }
        prev = d[CHUNK - 1];
    }
    let n = def_rest.len();
    if n == 0 {
        return false;
    }
    before[0] = prev;
    before[1..n].copy_from_slice(&def_rest[..n - 1]);
    !fits(def_rest, &before[..n], rep_rest)
}

/// The slots of a node among some levels: those whose definition level is at
/// least `slot_def` and, if `rep` holds the repetition levels, whose
/// repetition level is at most `slot_rep`.
#[derive(Debug, Clone, Copy)]
pub struct SlotLevels<'a> {
    /// The number of levels.
    pub len: usize,
    /// The definition levels, `len` of them; `None` if they are all at the
    /// maximum.
    pub def: Option<&'a [u8]>,
    /// The repetition levels, `len` of them; `None` if the column has none
    /// or no level can be above `slot_rep`.
    pub rep: Option<&'a [u8]>,
    /// Definition level at which a slot of this node is present.
    pub slot_def: u8,
    /// Repetition level at which a new slot of this node starts.
    pub slot_rep: u8,
}

impl SlotLevels<'_> {
    /// The number of levels, after checking that the definition and
    /// repetition levels have that many.
    fn len(&self) -> Result<usize> {
        for levels in [self.def, self.rep].into_iter().flatten() {
            if levels.len() != self.len {
                return Err(ParquetError::General(format!(
                    "{} levels where {} are expected",
                    levels.len(),
                    self.len
                )));
            }
        }
        Ok(self.len)
    }
}

/// Appends at most `n` bits to `out` through the writer `f` is given, a
/// word at a time, and returns what `f` does with the number of bits it
/// wrote: room for `n` bits is made first, and cut to those written after.
#[inline(always)]
fn append_words<R>(
    out: &mut BitBufferBuilder,
    n: usize,
    f: impl FnOnce(&mut BitSink<'_>) -> (R, usize),
) -> R {
    let start = out.len();
    out.append_n(n, false);
    let mut sink = BitSink::new(out.as_slice_mut(), start);
    let (r, written) = f(&mut sink);
    sink.finish();
    debug_assert!(written <= n);
    out.truncate(start + written);
    r
}

/// Appends to `out` one bit per slot of `levels` (see [`SlotLevels`]), set
/// when its definition level is at least `level`, and returns the number of
/// slots and of bits set.
///
/// With `level` the maximum definition level of a leaf these are the
/// validity of its values; with the definition level at which a struct is
/// present, the struct's.
///
/// `levels` must give definition levels, or repetition levels, or both of
/// one length.
pub fn slot_bits(
    levels: &SlotLevels<'_>,
    level: u8,
    out: &mut BitBufferBuilder,
) -> Result<(usize, usize)> {
    let n = levels.len()?;
    let Some(def) = levels.def else {
        let slots = count_slots(levels)?;
        out.try_reserve(slots)?;
        out.append_n(slots, true);
        return Ok((slots, slots));
    };
    out.try_reserve(n)?;

    let slot_def = levels.slot_def;
    if slot_def == 0 && levels.rep.is_none() {
        // Every level is a slot: whole words of comparisons
        return Ok(append_words(out, n, |out| {
            let r = slot_bits_all_slots(def, level, out);
            (r, n)
        }));
    }

    let slot_rep = levels.slot_rep;
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("popcnt") {
        let avx2 = std::is_x86_feature_detected!("avx2");
        let bmi2 = crate::cpu::has_fast_bmi2();
        return Ok(append_words(out, n, |out| {
            let r = match (avx2, bmi2) {
                // SAFETY: AVX2, fast BMI2, and POPCNT verified above.
                (true, true) => unsafe {
                    slot_bits_avx2_pext(def, levels.rep, slot_def, slot_rep, level, out)
                },
                // SAFETY: AVX2 and POPCNT verified above.
                (true, false) => unsafe {
                    slot_bits_avx2_swar(def, levels.rep, slot_def, slot_rep, level, out)
                },
                // SAFETY: fast BMI2 and POPCNT verified above.
                (false, true) => unsafe {
                    slot_bits_pext(def, levels.rep, slot_def, slot_rep, level, out)
                },
                // SAFETY: POPCNT verified above.
                (false, false) => unsafe {
                    slot_bits_popcnt(def, levels.rep, slot_def, slot_rep, level, out)
                },
            };
            (r, r.0)
        }));
    }

    // Portable SIMD + SWAR bit-compression, a chunk of 64 levels at a time
    Ok(append_words(out, n, |out| {
        let r = slot_bits_impl::<false, false>(def, levels.rep, slot_def, slot_rep, level, out);
        (r, r.0)
    }))
}

#[inline(always)]
fn slot_bits_all_slots_impl<const AVX2: bool>(
    def: &[u8],
    level: u8,
    out: &mut BitSink<'_>,
) -> (usize, usize) {
    let (chunks, rest) = def.as_chunks::<64>();
    let mut set = 0;
    for c in chunks {
        let word = mask_ge::<AVX2>(c, level);
        set += word.count_ones() as usize;
        out.push(word, 64);
    }
    if !rest.is_empty() {
        let (c, bits) = mask::pad(rest);
        let word = mask_ge::<AVX2>(&c, level) & bits;
        set += word.count_ones() as usize;
        out.push(word, rest.len());
    }
    (def.len(), set)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
fn slot_bits_all_slots_avx2(def: &[u8], level: u8, out: &mut BitSink<'_>) -> (usize, usize) {
    slot_bits_all_slots_impl::<true>(def, level, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
fn slot_bits_all_slots_popcnt(def: &[u8], level: u8, out: &mut BitSink<'_>) -> (usize, usize) {
    slot_bits_all_slots_impl::<false>(def, level, out)
}

#[inline]
fn slot_bits_all_slots(def: &[u8], level: u8, out: &mut BitSink<'_>) -> (usize, usize) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("popcnt") {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 and POPCNT verified above.
            return unsafe { slot_bits_all_slots_avx2(def, level, out) };
        }
        // SAFETY: POPCNT verified above.
        return unsafe { slot_bits_all_slots_popcnt(def, level, out) };
    }
    slot_bits_all_slots_impl::<false>(def, level, out)
}

/// Extracts the bits of `x` selected by `m` and packs them into the low
/// `m.count_ones()` bits of the result (portable SWAR equivalent of BMI2
/// `PEXT`, using Hacker's Delight 6-stage parallel prefix-XOR bit compression).
#[inline(always)]
fn compress_bits_u64(mut x: u64, mut m: u64) -> u64 {
    if m == u64::MAX {
        return x;
    }
    if m == 0 {
        return 0;
    }
    x &= m;
    let mut mk = !m << 1;
    for shift in [1u32, 2, 4, 8, 16, 32] {
        let mut mp = mk ^ (mk << 1);
        mp ^= mp << 2;
        mp ^= mp << 4;
        mp ^= mp << 8;
        mp ^= mp << 16;
        mp ^= mp << 32;
        let mv = mp & m;
        m = (m ^ mv) | (mv >> shift);
        let t = x & mv;
        x = (x ^ t) | (t >> shift);
        mk &= !mp;
    }
    x
}

/// The compaction of [`slot_bits`], parameterized by BMI2 `PEXT` and AVX2
/// 32-byte level mask comparisons.
#[inline(always)]
fn slot_bits_impl<const PEXT: bool, const AVX2: bool>(
    def: &[u8],
    rep: Option<&[u8]>,
    slot_def: u8,
    slot_rep: u8,
    level: u8,
    out: &mut BitSink<'_>,
) -> (usize, usize) {
    let mut acc = (0, 0);
    let (chunks, rest) = def.as_chunks::<64>();
    match rep {
        None => {
            for d in chunks {
                let is_slot = mask_ge::<AVX2>(d, slot_def);
                slot_bits_chunk::<PEXT, AVX2>(d, is_slot, level, &mut acc, out);
            }
            if !rest.is_empty() {
                let (d, bits) = mask::pad(rest);
                let is_slot = mask_ge::<AVX2>(&d, slot_def) & bits;
                slot_bits_chunk::<PEXT, AVX2>(&d, is_slot, level, &mut acc, out);
            }
        }
        Some(rep) => {
            let (rep_chunks, rep_rest) = rep.as_chunks::<64>();
            for (d, r) in chunks.iter().zip(rep_chunks) {
                let is_slot = mask_ge::<AVX2>(d, slot_def) & mask_le::<AVX2>(r, slot_rep);
                slot_bits_chunk::<PEXT, AVX2>(d, is_slot, level, &mut acc, out);
            }
            if !rest.is_empty() {
                let (d, bits) = mask::pad(rest);
                let (r, _) = mask::pad(rep_rest);
                let is_slot = mask_ge::<AVX2>(&d, slot_def) & mask_le::<AVX2>(&r, slot_rep) & bits;
                slot_bits_chunk::<PEXT, AVX2>(&d, is_slot, level, &mut acc, out);
            }
        }
    }
    acc
}

/// A chunk of [`slot_bits_impl`], its slots `is_slot`: adds its slots and
/// bits set to `acc`.
#[inline(always)]
fn slot_bits_chunk<const PEXT: bool, const AVX2: bool>(
    d: &[u8; 64],
    is_slot: u64,
    level: u8,
    acc: &mut (usize, usize),
    out: &mut BitSink<'_>,
) {
    #[cfg(target_arch = "x86_64")]
    if PEXT {
        let valid = mask_ge::<AVX2>(d, level);
        // SAFETY: `PEXT == true` is only instantiated with BMI2 enabled.
        let word = unsafe { std::arch::x86_64::_pext_u64(valid, is_slot) };
        let k = is_slot.count_ones() as usize;
        acc.0 += k;
        acc.1 += word.count_ones() as usize;
        out.push(word, k);
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = PEXT;

    if is_slot == 0 {
        return;
    }
    let valid = mask_ge::<AVX2>(d, level);
    if is_slot == u64::MAX {
        acc.0 += 64;
        acc.1 += valid.count_ones() as usize;
        out.push(valid, 64);
        return;
    }
    let k = is_slot.count_ones() as usize;
    acc.0 += k;
    if (valid & is_slot) == is_slot {
        acc.1 += k;
        out.push(low_bits(k), k);
        return;
    }
    let word = compress_bits_u64(valid, is_slot);
    acc.1 += word.count_ones() as usize;
    out.push(word, k);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2,popcnt")]
fn slot_bits_avx2_pext(
    def: &[u8],
    rep: Option<&[u8]>,
    slot_def: u8,
    slot_rep: u8,
    level: u8,
    out: &mut BitSink<'_>,
) -> (usize, usize) {
    slot_bits_impl::<true, true>(def, rep, slot_def, slot_rep, level, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
fn slot_bits_avx2_swar(
    def: &[u8],
    rep: Option<&[u8]>,
    slot_def: u8,
    slot_rep: u8,
    level: u8,
    out: &mut BitSink<'_>,
) -> (usize, usize) {
    slot_bits_impl::<false, true>(def, rep, slot_def, slot_rep, level, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,popcnt")]
fn slot_bits_pext(
    def: &[u8],
    rep: Option<&[u8]>,
    slot_def: u8,
    slot_rep: u8,
    level: u8,
    out: &mut BitSink<'_>,
) -> (usize, usize) {
    slot_bits_impl::<true, false>(def, rep, slot_def, slot_rep, level, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
fn slot_bits_popcnt(
    def: &[u8],
    rep: Option<&[u8]>,
    slot_def: u8,
    slot_rep: u8,
    level: u8,
    out: &mut BitSink<'_>,
) -> (usize, usize) {
    slot_bits_impl::<false, false>(def, rep, slot_def, slot_rep, level, out)
}

/// The number of slots of `levels` (see [`SlotLevels`]).
pub fn count_slots(levels: &SlotLevels<'_>) -> Result<usize> {
    let n = levels.len()?;
    Ok(match (levels.def, levels.rep) {
        (None, None) => n,
        (Some(def), None) => count_ge(def, levels.slot_def),
        (None, Some(rep)) => match levels.slot_rep.checked_add(1) {
            Some(above) => count_lt(rep, above),
            None => n,
        },
        (Some(def), Some(rep)) => {
            let (slot_def, slot_rep) = (levels.slot_def, levels.slot_rep);
            count_pairs(def, rep, |d, r| (d >= slot_def) & (r <= slot_rep))
        }
    })
}

/// The levels of a list node: its slots (see [`SlotLevels`]: here the list
/// slots start at a repetition level below `rep`), and its elements.
#[derive(Debug, Clone, Copy)]
pub struct ListLevels {
    /// The slot level of the list.
    pub slot_def: u8,
    /// The definition level at which an element exists; one below, the list
    /// is empty; two below, null.
    pub elem_def: u8,
    /// The repetition level of the elements.
    pub rep: u8,
}

/// Maximum level count for single-pass [`list_offsets`], reserving up to
/// `rep.len()` slots directly instead of running a separate start-counting pass.
const LIST_OFFSETS_ONE_PASS_MAX: usize = 16_384;

/// Appends the offsets of the lists of the levels `def` and `rep` of a leaf
/// below a list node to `offsets`, and their validity (set when a list is
/// not null, empty or not) to `validity` if given, and returns the number of
/// lists.
///
/// `offsets` must hold at least one offset, the start of the first list; one
/// end offset is appended per list. A list starts at a level that is a slot
/// with a repetition level below the elements'; an element is a level at or
/// above the element level whose repetition level is at most the
/// elements'. Elements before the first list start belong to the first
/// list (they cannot occur in levels that [`check_nesting`] accepts and
/// that start with a repetition level of 0).
///
/// The offsets are of the width of `O`, that of the list array (`i32` or
/// `i64`). Fails if `def` and `rep` differ in length, if the last offset is
/// negative, or if the offsets could pass the largest `O`.
pub fn list_offsets<O: Offset>(
    def: Option<&[u8]>,
    rep: &[u8],
    list: ListLevels,
    mut validity: Option<&mut BitBufferBuilder>,
    offsets: &mut Vec<O>,
) -> Result<usize> {
    if let Some(def) = def
        && def.len() != rep.len()
    {
        return Err(length_error(def.len(), rep.len()));
    }
    let base = offsets
        .last()
        .filter(|&&o| O::from_usize(o.as_usize()) == Some(o))
        .map(|o| o.as_usize())
        .ok_or_else(|| ParquetError::General("list offsets without a start".to_string()))?;
    if base
        .checked_add(rep.len())
        .and_then(O::from_usize)
        .is_none()
    {
        return Err(ParquetError::General(format!(
            "{} levels after offset {base} overflow {}-bit list offsets",
            rep.len(),
            8 * size_of::<O>()
        )));
    }
    if rep.is_empty() {
        return Ok(0);
    }

    if rep.len() <= LIST_OFFSETS_ONE_PASS_MAX {
        reserve(offsets, rep.len())?;
        if let Some(v) = validity.as_deref_mut() {
            v.try_reserve(rep.len())?;
        }
        let len = offsets.len();
        offsets.truncate(len - 1);
        let window = offsets.spare_capacity_mut();
        let lists = match validity.as_deref_mut() {
            Some(v) => offset_window_for::<O, true>(def, rep, list, base, window, v),
            None => offset_window_for::<O, false>(def, rep, list, base, window, &mut DummyBits),
        };
        if lists == 0 {
            offsets.push(O::usize_as(base));
            return Ok(0);
        }
        debug_assert!(lists <= rep.len());
        if let Some(first) = window.first_mut() {
            first.write(O::usize_as(base));
        }
        // SAFETY: `offset_window_for` wrote `window[0..=lists]`, and
        // `reserve(offsets, rep.len())` ensured capacity for at least
        // `1 + rep.len() >= 1 + lists` slots past `len - 1`.
        unsafe { offsets.set_len(len + lists) };
        return Ok(lists);
    }

    let (slot_def, list_rep) = (list.slot_def, list.rep);
    let starts = match def {
        // Every level at the maximum is a slot
        None => count_lt(rep, list_rep),
        Some(def) => count_pairs(def, rep, |d, r| (d >= slot_def) & (r < list_rep)),
    };
    if starts == 0 {
        return Ok(0);
    }
    reserve(offsets, starts)?;
    if let Some(v) = validity.as_deref_mut() {
        v.try_reserve(starts)?;
    }

    // The offset at each list start is written to the next free slot of a
    // window that begins at the last offset (the start of the first list),
    // whatever the level, and the slot taken only at a start: no branch per
    // level. The window's first slot, the elements before the first start,
    // is then given back the base
    let len = offsets.len();
    let bits = validity.as_deref().map(BitBufferBuilder::len);
    offsets.truncate(len - 1);
    let window = offsets.spare_capacity_mut();
    let lists = match validity.as_deref_mut() {
        Some(v) => offset_window_for::<O, true>(def, rep, list, base, window, v),
        None => offset_window_for::<O, false>(def, rep, list, base, window, &mut DummyBits),
    };
    if lists != starts {
        // Unreachable: the levels counted as starts above are the starts
        // taken. The window's slots are not all written: the offsets and
        // the validity are left as they were
        offsets.push(O::usize_as(base));
        if let (Some(v), Some(bits)) = (validity, bits) {
            v.truncate(bits);
        }
        return Err(ParquetError::General("list starts miscounted".to_string()));
    }
    if let Some(first) = window.first_mut() {
        first.write(O::usize_as(base));
    }
    // SAFETY: `offset_window` wrote every slot of the window from 0 to
    // `starts` (each start takes the slot it wrote, and it wrote the last
    // after the levels), and `reserve` made room for them: the slot of the
    // old last offset and `starts` more
    unsafe { offsets.set_len(len + starts) };
    Ok(starts)
}

/// A sink of validity bits, for [`offset_window`] with and without one.
trait Bits {
    fn word(&mut self, word: u64, k: usize);
}

impl Bits for BitBufferBuilder {
    #[inline(always)]
    fn word(&mut self, word: u64, k: usize) {
        self.append_packed_range(0..k, &word.to_le_bytes());
    }
}

struct DummyBits;

impl Bits for DummyBits {
    #[inline(always)]
    fn word(&mut self, _word: u64, _k: usize) {}
}

/// [`offset_window`], with AVX2, POPCNT (a count per list start), and BMI2 if
/// available (`pext` for the validity of a chunk's lists), on x86_64.
#[inline(always)]
fn offset_window_for<O: Offset, const VALID: bool>(
    def: Option<&[u8]>,
    rep: &[u8],
    list: ListLevels,
    base: usize,
    window: &mut [std::mem::MaybeUninit<O>],
    bits_out: &mut impl Bits,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,bmi2,popcnt")]
        fn avx2_bmi2<O: Offset, const VALID: bool>(
            def: Option<&[u8]>,
            rep: &[u8],
            list: ListLevels,
            base: usize,
            window: &mut [std::mem::MaybeUninit<O>],
            bits_out: &mut impl Bits,
        ) -> usize {
            offset_window::<O, VALID, true, true>(def, rep, list, base, window, bits_out)
        }
        #[target_feature(enable = "avx2,popcnt")]
        fn avx2_popcnt<O: Offset, const VALID: bool>(
            def: Option<&[u8]>,
            rep: &[u8],
            list: ListLevels,
            base: usize,
            window: &mut [std::mem::MaybeUninit<O>],
            bits_out: &mut impl Bits,
        ) -> usize {
            offset_window::<O, VALID, false, true>(def, rep, list, base, window, bits_out)
        }
        #[target_feature(enable = "bmi2,popcnt")]
        fn bmi2<O: Offset, const VALID: bool>(
            def: Option<&[u8]>,
            rep: &[u8],
            list: ListLevels,
            base: usize,
            window: &mut [std::mem::MaybeUninit<O>],
            bits_out: &mut impl Bits,
        ) -> usize {
            offset_window::<O, VALID, true, false>(def, rep, list, base, window, bits_out)
        }
        #[target_feature(enable = "popcnt")]
        fn popcnt<O: Offset, const VALID: bool>(
            def: Option<&[u8]>,
            rep: &[u8],
            list: ListLevels,
            base: usize,
            window: &mut [std::mem::MaybeUninit<O>],
            bits_out: &mut impl Bits,
        ) -> usize {
            offset_window::<O, VALID, false, false>(def, rep, list, base, window, bits_out)
        }
        if std::is_x86_feature_detected!("popcnt") {
            let avx2 = std::is_x86_feature_detected!("avx2");
            let use_bmi2 = VALID && crate::cpu::has_fast_bmi2();
            return match (avx2, use_bmi2) {
                // SAFETY: AVX2, fast BMI2, and POPCNT are available
                (true, true) => unsafe {
                    avx2_bmi2::<O, VALID>(def, rep, list, base, window, bits_out)
                },
                // SAFETY: AVX2 and POPCNT are available
                (true, false) => unsafe {
                    avx2_popcnt::<O, VALID>(def, rep, list, base, window, bits_out)
                },
                // SAFETY: fast BMI2 and POPCNT are available
                (false, true) => unsafe {
                    bmi2::<O, VALID>(def, rep, list, base, window, bits_out)
                },
                // SAFETY: POPCNT is available
                (false, false) => unsafe {
                    popcnt::<O, VALID>(def, rep, list, base, window, bits_out)
                },
            };
        }
    }
    offset_window::<O, VALID, false, false>(def, rep, list, base, window, bits_out)
}

/// The loop of [`list_offsets`]: writes the elements before each list start
/// to `window[k]`, `k` the starts before it, and the elements after the
/// levels to `window[starts]`; appends the validity of the lists to `bits`
/// if `VALID`. Returns the starts. Writes no slot past `window`.
///
/// A chunk of 64 levels at a time: masks of the levels that start a list,
/// that are an element and that are present (compared a chunk at a time,
/// which vectorizes), then a step per list start, its offset the elements
/// before it.
#[inline(always)]
fn offset_window<O: Offset, const VALID: bool, const PEXT: bool, const AVX2: bool>(
    def: Option<&[u8]>,
    rep: &[u8],
    list: ListLevels,
    base: usize,
    window: &mut [std::mem::MaybeUninit<O>],
    bits_out: &mut impl Bits,
) -> usize {
    let ListLevels {
        slot_def,
        elem_def,
        rep: list_rep,
    } = list;
    let present_def = elem_def.saturating_sub(1);
    let mut w = Window {
        elems: base,
        k: 0,
        acc: 0,
        bits: 0,
    };
    match def {
        // Every level at the maximum: a slot, present, and an element if
        // its repetition level is at most the elements'
        None => {
            let (chunks, rest) = rep.as_chunks::<64>();
            for r in chunks {
                let start = !mask_ge::<AVX2>(r, list_rep);
                let elem = mask_le::<AVX2>(r, list_rep);
                w.chunk::<O, VALID, PEXT>((start, elem, u64::MAX), window, bits_out);
            }
            if !rest.is_empty() {
                let (r, bits) = mask::pad(rest);
                let start = !mask_ge::<AVX2>(&r, list_rep) & bits;
                let elem = mask_le::<AVX2>(&r, list_rep) & bits;
                w.chunk::<O, VALID, PEXT>((start, elem, u64::MAX), window, bits_out);
            }
        }
        Some(def) => {
            let (chunks, rest) = def.as_chunks::<64>();
            let (rep_chunks, rep_rest) = rep.as_chunks::<64>();
            for (d, r) in chunks.iter().zip(rep_chunks) {
                let start = mask_ge::<AVX2>(d, slot_def) & !mask_ge::<AVX2>(r, list_rep);
                let elem = mask_ge::<AVX2>(d, elem_def) & mask_le::<AVX2>(r, list_rep);
                let present = if VALID && start != 0 {
                    mask_ge::<AVX2>(d, present_def)
                } else {
                    0
                };
                w.chunk::<O, VALID, PEXT>((start, elem, present), window, bits_out);
            }
            if !rest.is_empty() {
                let (d, bits) = mask::pad(rest);
                let (r, _) = mask::pad(rep_rest);
                let start = mask_ge::<AVX2>(&d, slot_def) & !mask_ge::<AVX2>(&r, list_rep) & bits;
                let elem = mask_ge::<AVX2>(&d, elem_def) & mask_le::<AVX2>(&r, list_rep) & bits;
                let present = if VALID && start != 0 {
                    mask_ge::<AVX2>(&d, present_def)
                } else {
                    0
                };
                w.chunk::<O, VALID, PEXT>((start, elem, present), window, bits_out);
            }
        }
    }
    if let Some(slot) = window.get_mut(w.k) {
        slot.write(O::usize_as(w.elems));
    }
    if VALID {
        bits_out.word(w.acc, w.bits);
    }
    w.k
}

/// The state of [`offset_window`] between chunks.
struct Window {
    /// The elements before the chunk.
    elems: usize,
    /// The list starts before the chunk.
    k: usize,
    /// The validity bits not appended yet, and how many.
    acc: u64,
    bits: usize,
}

impl Window {
    /// Takes the list starts of a chunk whose masks are `(start, elem,
    /// present)`; with `PEXT`, gathers their validity with `pext` (which
    /// the caller has).
    #[inline(always)]
    fn chunk<O: Offset, const VALID: bool, const PEXT: bool>(
        &mut self,
        (start, elem, present): (u64, u64, u64),
        window: &mut [std::mem::MaybeUninit<O>],
        bits_out: &mut impl Bits,
    ) {
        if start == 0 {
            self.elems += elem.count_ones() as usize;
            return;
        }
        let n = start.count_ones() as usize;
        let elems = self.elems;
        // The slots of the chunk's starts, all in the window, as the
        // caller reserved room for them; none is written if they were not
        if let Some(slots) = window.get_mut(self.k..self.k + n) {
            if elem == 0 {
                let off = O::usize_as(elems);
                for slot in slots.iter_mut() {
                    slot.write(off);
                }
            } else if start == u64::MAX && elem == u64::MAX {
                for (i, slot) in slots.iter_mut().enumerate() {
                    slot.write(O::usize_as(elems + i));
                }
            } else {
                let mut m = start;
                for slot in slots.iter_mut() {
                    // `isolate_lowest_one` keeps only the lowest set bit (`blsi`);
                    // subtracting 1 masks every strictly lower bit.
                    let before_mask = m.isolate_lowest_one().wrapping_sub(1);
                    let before = (elem & before_mask).count_ones() as usize;
                    // At most `base + rep.len()`, checked by the caller to fit `O`
                    slot.write(O::usize_as(elems + before));
                    m &= m - 1;
                }
            }
        }
        self.k += n;
        if VALID {
            let valid = if start == u64::MAX {
                present
            } else if (present & start) == start {
                low_bits(n)
            } else {
                #[cfg(target_arch = "x86_64")]
                if PEXT {
                    // SAFETY: the caller has BMI2 with `PEXT`
                    unsafe { std::arch::x86_64::_pext_u64(present, start) }
                } else {
                    compress_bits_u64(present, start)
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = PEXT;
                    compress_bits_u64(present, start)
                }
            };
            self.push(valid, n, bits_out);
        }
        self.elems += elem.count_ones() as usize;
    }

    /// Appends the low `n` (at most 64) bits of `word`, none above set.
    #[inline(always)]
    fn push(&mut self, word: u64, n: usize, bits_out: &mut impl Bits) {
        if n == 0 {
            return;
        }
        let total = self.bits + n;
        self.acc |= word << self.bits;
        if total < 64 {
            self.bits = total;
            return;
        }
        bits_out.word(self.acc, 64);
        self.acc = match self.bits {
            0 => 0,
            b => word >> (64 - b),
        };
        self.bits = total - 64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::{StdRng, or_miri};
    use rand::prelude::*;

    /// Random well-formed levels of a leaf under lists whose element levels
    /// are `list_defs` (and up to `max_def`), `rows` rows.
    fn nested_levels(
        rng: &mut StdRng,
        rows: usize,
        list_defs: &[u8],
        max_def: u8,
    ) -> (Vec<u8>, Vec<u8>) {
        fn value(
            rng: &mut StdRng,
            depth: usize,
            list_defs: &[u8],
            max_def: u8,
            first_rep: u8,
            out: &mut (Vec<u8>, Vec<u8>),
        ) {
            // Below the list of `depth` (0: the leaf's top), or the leaf
            let floor = match depth {
                0 => 0,
                d => list_defs[d - 1],
            };
            match list_defs.get(depth) {
                None => {
                    let d = rng.random_range(floor..=max_def);
                    out.0.push(d);
                    out.1.push(first_rep);
                }
                Some(&elem) => {
                    // Null or empty list (or a null above it), or elements
                    let d = rng.random_range(floor..=elem);
                    if d < elem {
                        out.0.push(d);
                        out.1.push(first_rep);
                        return;
                    }
                    let n = rng.random_range(1..4);
                    for e in 0..n {
                        let r = if e == 0 { first_rep } else { depth as u8 + 1 };
                        value(rng, depth + 1, list_defs, max_def, r, out);
                    }
                }
            }
        }
        let mut out = (Vec::new(), Vec::new());
        for _ in 0..rows {
            value(rng, 0, list_defs, max_def, 0, &mut out);
        }
        out
    }

    fn bits(b: &BitBufferBuilder) -> Vec<bool> {
        (0..b.len()).map(|i| b.get_bit(i)).collect()
    }

    #[test]
    fn counts_and_row_starts() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..or_miri(500, 12) {
            let n = rng.random_range(0..700);
            let levels: Vec<u8> = (0..n).map(|_| rng.random_range(0..4)).collect();
            let v = rng.random_range(0..5);
            assert_eq!(
                count_ge(&levels, v),
                levels.iter().filter(|&&l| l >= v).count()
            );
            let zeros: Vec<usize> = (0..n).filter(|&i| levels[i] == 0).collect();
            for k in [0, 1, 2, zeros.len().saturating_sub(1), zeros.len(), 1000] {
                let want = zeros.get(k).copied().ok_or(zeros.len());
                assert_eq!(find_row_start(&levels, k), want);
            }
        }
    }

    #[test]
    fn nesting_accepts_well_formed_levels_and_rejects_others() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..or_miri(300, 20) {
            let depth = rng.random_range(1..4);
            let mut list_defs = Vec::new();
            let mut d = 0u8;
            for _ in 0..depth {
                d += rng.random_range(1..3);
                list_defs.push(d);
            }
            let max_def = d + rng.random_range(0..3);
            let rows = rng.random_range(0..50);
            let (def, rep) = nested_levels(&mut rng, rows, &list_defs, max_def);
            check_nesting(&def, &rep, &list_defs, 0).unwrap();
            // Split anywhere, with the definition level before the split
            if !def.is_empty() {
                let at = rng.random_range(0..def.len());
                let prev = if at == 0 { 0 } else { def[at - 1] };
                check_nesting(&def[at..], &rep[at..], &list_defs, prev).unwrap();
            }
            // A repetition level past the lists, or continuing an empty list
            let mut bad = rep.clone();
            if let Some(r) = bad.last_mut() {
                *r = depth as u8 + 1;
                assert!(check_nesting(&def, &bad, &list_defs, 0).is_err());
            }
            let empty = list_defs[0] - 1;
            let def2 = vec![empty, list_defs[0]];
            assert!(check_nesting(&def2, &[0, 1], &list_defs, 0).is_err());
        }
        assert!(check_nesting(&[1], &[], &[1], 0).is_err());
    }

    #[test]
    fn nesting_check_matches_the_reference() {
        // The rule of `check_nesting`, a level at a time
        fn fits(def: &[u8], rep: &[u8], list_defs: &[u8], prev_def: u8) -> bool {
            let mut prev = prev_def;
            def.iter().zip(rep).all(|(&d, &r)| {
                let need = match r {
                    0 => Some(0),
                    r => list_defs.get(usize::from(r) - 1).copied(),
                };
                let ok = need.is_some_and(|n| d.min(prev) >= n);
                prev = d;
                ok
            })
        }
        let mut rng = StdRng::seed_from_u64(6);
        for _ in 0..or_miri(3000, 12) {
            let depth = rng.random_range(1..11);
            let mut list_defs = Vec::new();
            let mut d = 0u8;
            for _ in 0..depth {
                // Mostly ascending, as nested lists are; sometimes not
                d = match rng.random_bool(0.05) {
                    true => rng.random_range(0..=d.max(1)),
                    false => d + rng.random_range(1..3),
                };
                list_defs.push(d);
            }
            let max_def = d.max(1) + 1;
            let n = rng.random_range(0..300);
            let def: Vec<u8> = (0..n).map(|_| rng.random_range(0..=max_def)).collect();
            // Mostly well-formed repetition levels
            let rep: Vec<u8> = (0..n)
                .map(|_| match rng.random_bool(0.002) {
                    true => rng.random_range(0..=255),
                    false => rng.random_range(0..=depth as u8),
                })
                .collect();
            let prev = rng.random_range(0..=max_def);
            let want = fits(&def, &rep, &list_defs, prev);
            assert_eq!(check_nesting(&def, &rep, &list_defs, prev).is_ok(), want);
            // Levels that fit, then one that may not, anywhere
            if !list_defs.windows(2).all(|w| w[0] < w[1]) {
                continue;
            }
            let (def, rep) = nested_levels(&mut rng, 60, &list_defs, max_def);
            check_nesting(&def, &rep, &list_defs, 0).unwrap();
            if !def.is_empty() {
                let mut bad = rep.clone();
                let at = rng.random_range(0..bad.len());
                bad[at] = rng.random_range(1..=255);
                let want = fits(&def, &bad, &list_defs, 0);
                assert_eq!(check_nesting(&def, &bad, &list_defs, 0).is_ok(), want);
            }
        }
    }

    /// Reference [`slot_bits`].
    fn slot_bits_reference(levels: &SlotLevels<'_>, level: u8, n: usize) -> Vec<bool> {
        (0..n)
            .filter_map(|i| {
                let d = levels.def.map_or(u8::MAX, |d| d[i]);
                let r = levels.rep.map_or(0, |r| r[i]);
                ((d >= levels.slot_def) && (r <= levels.slot_rep)).then_some(d >= level)
            })
            .collect()
    }

    #[test]
    fn slot_bits_match_the_reference() {
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..or_miri(2000, 25) {
            let n = rng.random_range(0..300);
            let def: Vec<u8> = (0..n).map(|_| rng.random_range(0..5)).collect();
            let rep: Vec<u8> = (0..n).map(|_| rng.random_range(0..3)).collect();
            let levels = SlotLevels {
                len: n,
                def: rng.random_bool(0.8).then_some(def.as_slice()),
                rep: rng.random_bool(0.5).then_some(rep.as_slice()),
                slot_def: rng.random_range(0..3),
                slot_rep: rng.random_range(0..3),
            };
            let level = rng.random_range(0..6);
            let want = slot_bits_reference(&levels, level, n);
            let mut out = BitBufferBuilder::new(0);
            let lead = rng.random_range(0..70);
            out.append_n(lead, true);
            let (slots, set) = slot_bits(&levels, level, &mut out).unwrap();
            assert_eq!(slots, want.len());
            assert_eq!(set, want.iter().filter(|&&b| b).count());
            assert_eq!(bits(&out)[lead..], want);
            assert_eq!(count_slots(&levels).unwrap(), want.len());
        }
        let levels = SlotLevels {
            len: 2,
            def: Some(&[1, 2]),
            rep: Some(&[0]),
            slot_def: 0,
            slot_rep: 0,
        };
        let mut out = BitBufferBuilder::new(0);
        assert!(slot_bits(&levels, 1, &mut out).is_err());
        assert!(count_slots(&levels).is_err());
        assert_eq!(out.len(), 0);
    }

    /// Reference [`list_offsets`], after arrow-rs's list reader.
    fn list_reference(
        def: Option<&[u8]>,
        rep: &[u8],
        list: ListLevels,
        base: i32,
    ) -> (Vec<i32>, Vec<bool>) {
        let mut offsets = vec![base];
        let mut validity = Vec::new();
        let mut elems = base;
        let mut open = false;
        for (i, &r) in rep.iter().enumerate() {
            let d = def.map_or(u8::MAX, |d| d[i]);
            if d >= list.slot_def && r < list.rep {
                if open {
                    offsets.push(elems);
                }
                open = true;
                validity.push(d + 1 >= list.elem_def);
            }
            if d >= list.elem_def && r <= list.rep {
                elems += 1;
            }
        }
        if open {
            offsets.push(elems);
        }
        (offsets, validity)
    }

    #[test]
    fn list_offsets_match_the_reference() {
        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..or_miri(2000, 30) {
            let depth = rng.random_range(1..4);
            let mut list_defs = Vec::new();
            let mut d = 0u8;
            for _ in 0..depth {
                d += rng.random_range(1..3);
                list_defs.push(d);
            }
            let max_def = d + rng.random_range(0..2);
            let rows = rng.random_range(0..80);
            let (def, rep) = nested_levels(&mut rng, rows, &list_defs, max_def);
            let k = rng.random_range(0..depth);
            let list = ListLevels {
                slot_def: if k == 0 { 0 } else { list_defs[k - 1] },
                elem_def: list_defs[k],
                rep: k as u8 + 1,
            };
            let all_max = rng.random_bool(0.2);
            let max = vec![max_def; def.len()];
            let def = if all_max { None } else { Some(def.as_slice()) };
            let base = rng.random_range(0..5);
            let (want_offsets, want_validity) =
                list_reference(def.or_else(|| all_max.then_some(&max)), &rep, list, base);
            let mut offsets = vec![base];
            let mut validity = BitBufferBuilder::new(0);
            let lists = list_offsets(def, &rep, list, Some(&mut validity), &mut offsets).unwrap();
            assert_eq!(offsets, want_offsets);
            assert_eq!(bits(&validity), want_validity);
            assert_eq!(lists, want_validity.len());
            let mut wide = vec![i64::from(base)];
            list_offsets(def, &rep, list, None, &mut wide).unwrap();
            assert!(
                wide.iter()
                    .map(|&o| o as i32)
                    .eq(want_offsets.iter().copied())
            );
            // The element count of the list is the slot count of its element
            let child = SlotLevels {
                len: rep.len(),
                def,
                rep: Some(&rep),
                slot_def: list.elem_def,
                slot_rep: list.rep,
            };
            let last = *offsets.last().unwrap();
            assert_eq!(count_slots(&child).unwrap(), (last - base) as usize);
        }
    }

    /// Levels of `bits` bits packed MSB-first, as the deprecated
    /// `BIT_PACKED` encoding stores them.
    fn msb_packed(levels: &[u8], bits: u8) -> Vec<u8> {
        let mut out = vec![0u8; (levels.len() * usize::from(bits)).div_ceil(8)];
        for (i, &l) in levels.iter().enumerate() {
            for b in 0..usize::from(bits) {
                if (l >> (usize::from(bits) - 1 - b)) & 1 == 1 {
                    let at = i * usize::from(bits) + b;
                    out[at / 8] |= 0x80 >> (at % 8);
                }
            }
        }
        out
    }

    #[test]
    fn rep_decoder_skips_rows_as_the_reference() {
        let mut rng = StdRng::seed_from_u64(5);
        for case in 0..or_miri(400, 9) {
            let max = rng.random_range(1..4u8);
            let n = rng.random_range(0..or_miri(2000, 600));
            // Long runs of one level and stretches of random ones
            let mut levels = Vec::new();
            while levels.len() < n {
                let v = rng.random_range(0..=max);
                match rng.random_bool(0.5) {
                    true => levels.extend(std::iter::repeat_n(v, rng.random_range(1..300))),
                    false => levels
                        .extend((0..rng.random_range(1..40)).map(|_| rng.random_range(0..=max))),
                }
            }
            levels.truncate(n);
            let bits = level_bit_width(max);
            let data = match case % 3 {
                2 => msb_packed(&levels, bits),
                _ => {
                    let mut data = Vec::new();
                    crate::rle::encode_levels(&levels, bits, &mut data).unwrap();
                    data
                }
            };
            let mut prefixed = (data.len() as u32).to_le_bytes().to_vec();
            prefixed.extend(&data);
            prefixed.push(0xAB);
            let mut decoder = match case % 3 {
                0 => RepDecoder::rle(&data, max).unwrap(),
                1 => {
                    let (d, rest) = RepDecoder::v1(Encoding::RLE, &prefixed, max, n).unwrap();
                    assert_eq!(rest, [0xAB]);
                    d
                }
                _ => {
                    #[expect(deprecated, reason = "BIT_PACKED levels are still read")]
                    let encoding = Encoding::BIT_PACKED;
                    RepDecoder::v1(encoding, &data, max, n).unwrap().0
                }
            };
            let mut at = 0;
            while at < n {
                let max_levels = rng.random_range(1..=n - at);
                if rng.random_bool(0.3) {
                    let mut out = vec![9];
                    decoder.decode(max_levels, &mut out).unwrap();
                    assert_eq!(out[1..], levels[at..at + max_levels], "{case}");
                    at += max_levels;
                    continue;
                }
                let rows = rng.random_range(0..20);
                let got = decoder.skip_rows(rows, max_levels).unwrap();
                let window = &levels[at..at + max_levels];
                let want = match find_row_start(window, rows) {
                    Ok(pos) => RowSkip {
                        levels: pos,
                        rows,
                        at_row_start: true,
                    },
                    Err(zeros) => RowSkip {
                        levels: max_levels,
                        rows: zeros,
                        at_row_start: false,
                    },
                };
                assert_eq!(got, want, "{case}");
                at += got.levels;
            }
        }
    }

    #[test]
    fn rep_decoder_skips_giant_runs_in_constant_time() {
        // RLE runs of 2^31 - 1 levels of 1, then of 0
        let mut data = Vec::new();
        for value in [1u8, 1, 0] {
            let mut v = ((1u64 << 31) - 1) << 1;
            while v >= 0x80 {
                data.push((v as u8) | 0x80);
                v >>= 7;
            }
            data.push(v as u8);
            data.push(value);
        }
        let mut d = RepDecoder::rle(&data, 1).unwrap();
        let run = (1usize << 31) - 1;
        let start = std::time::Instant::now();
        let got = d.skip_rows(3, 2 * run).unwrap();
        assert_eq!(
            (got.levels, got.rows, got.at_row_start),
            (2 * run, 0, false)
        );
        let got = d.skip_rows(1 << 30, run).unwrap();
        assert_eq!(
            (got.levels, got.rows, got.at_row_start),
            (1 << 30, 1 << 30, true)
        );
        let got = d.skip_rows(5, run).unwrap();
        assert_eq!((got.levels, got.rows, got.at_row_start), (5, 5, true));
        assert!(start.elapsed().as_secs() < 1);
        // A level above the maximum, and levels that end early
        let mut d = RepDecoder::rle(&[0b10, 3], 1).unwrap();
        assert!(d.skip_rows(1, 1).is_err());
        let mut d = RepDecoder::rle(&[0b10, 3], 3).unwrap();
        assert!(d.skip_rows(9, 2).is_err());
        let mut out = vec![7];
        let mut d = RepDecoder::rle(&[0b100, 3], 2).unwrap();
        assert!(d.decode(2, &mut out).is_err());
        assert_eq!(out, [7]);
    }

    #[test]
    fn list_offsets_reject_bad_input() {
        let list = ListLevels {
            slot_def: 0,
            elem_def: 1,
            rep: 1,
        };
        let mut offsets = Vec::<i32>::new();
        assert!(list_offsets(None, &[0], list, None, &mut offsets).is_err());
        let mut offsets = vec![-1];
        assert!(list_offsets(None, &[0], list, None, &mut offsets).is_err());
        let mut offsets = vec![i32::MAX];
        assert!(list_offsets(None, &[0], list, None, &mut offsets).is_err());
        // 64-bit offsets go past `i32::MAX`
        let mut offsets = vec![i64::from(i32::MAX)];
        list_offsets(None, &[0, 1], list, None, &mut offsets).unwrap();
        assert_eq!(offsets, [i64::from(i32::MAX), i64::from(i32::MAX) + 2]);
        let mut offsets = vec![i64::MAX];
        assert!(list_offsets(None, &[0], list, None, &mut offsets).is_err());
        let mut offsets = vec![0];
        assert!(list_offsets(Some(&[1, 1]), &[0], list, None, &mut offsets).is_err());
        assert_eq!(offsets, [0]);
        // Repetition levels of any value never index out of bounds
        let rep: Vec<u8> = (0..=255).collect();
        let def: Vec<u8> = (0..=255).rev().collect();
        let mut offsets = vec![0];
        let mut validity = BitBufferBuilder::new(0);
        list_offsets(Some(&def), &rep, list, Some(&mut validity), &mut offsets).unwrap();
        assert!(check_nesting(&def, &rep, &[1, 2, 3], 0).is_err());
    }

    #[test]
    fn compress_bits_u64_matches_reference() {
        let reference = |x: u64, m: u64| -> u64 {
            let mut out = 0u64;
            let mut dst = 0u32;
            for i in 0..64u32 {
                if (m >> i) & 1 != 0 {
                    out |= ((x >> i) & 1) << dst;
                    dst += 1;
                }
            }
            out
        };

        let edge_cases = [
            0u64,
            u64::MAX,
            1,
            1 << 63,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x0F0F_0F0F_0F0F_0F0F,
            0xF0F0_F0F0_F0F0_F0F0,
            0x0000_0000_FFFF_FFFF,
            0xFFFF_FFFF_0000_0000,
            0x8000_0000_0000_0001,
        ];
        for &x in &edge_cases {
            for &m in &edge_cases {
                assert_eq!(
                    compress_bits_u64(x, m),
                    reference(x, m),
                    "x={x:#x} m={m:#x}"
                );
            }
        }

        let mut rng = StdRng::seed_from_u64(99);
        for _ in 0..or_miri(10_000, 200) {
            let x: u64 = rng.random();
            let m: u64 = rng.random();
            let got = compress_bits_u64(x, m);
            assert_eq!(got, reference(x, m), "x={x:#x} m={m:#x}");
        }
    }

    #[test]
    fn check_nesting_fast_paths_match_scalar_reference() {
        let mut rng = StdRng::seed_from_u64(101);
        let list_cases: &[&[u8]] = &[
            &[],
            &[2],
            &[1, 3],
            &[2, 5],
            &[1, 3, 5],
            &[1, 2, 3, 4, 5, 6, 7, 8, 9],
            &[3, 2],
        ];
        for &list_defs in list_cases {
            let max_rep = list_defs.len() as u8;
            let max_def = list_defs.iter().copied().max().unwrap_or(0) + 2;
            for case in 0..or_miri(120, 8) {
                let n = rng.random_range(0..or_miri(200, 70));
                let prev_def = rng.random_range(0..=max_def);
                let mut def = Vec::with_capacity(n);
                let mut rep = Vec::with_capacity(n);
                match case % 4 {
                    // Valid all-high def levels (hits all_ge fast path).
                    0 => {
                        let top = list_defs.iter().copied().max().unwrap_or(0);
                        for _ in 0..n {
                            def.push(rng.random_range(top..=max_def));
                            rep.push(rng.random_range(0..=max_rep));
                        }
                    }
                    // Valid mixed nested levels.
                    1 => {
                        let mut prev = prev_def;
                        for _ in 0..n {
                            let d = rng.random_range(0..=max_def);
                            let mut valid_r = 0u8;
                            while usize::from(valid_r) < list_defs.len()
                                && d.min(prev) >= list_defs[usize::from(valid_r)]
                            {
                                valid_r += 1;
                            }
                            let r = if valid_r == 0 {
                                0
                            } else {
                                rng.random_range(0..=valid_r)
                            };
                            def.push(d);
                            rep.push(r);
                            prev = d;
                        }
                    }
                    // Random bounded levels (mix of valid and invalid).
                    2 => {
                        for _ in 0..n {
                            def.push(rng.random_range(0..=max_def));
                            rep.push(rng.random_range(0..=max_rep));
                        }
                    }
                    // Random unbounded levels (includes r > max_rep).
                    _ => {
                        for _ in 0..n {
                            def.push(rng.random_range(0..=max_def));
                            rep.push(rng.random_range(0..=max_rep.saturating_add(2)));
                        }
                    }
                }
                let want = check_nesting_slow(&def, &rep, list_defs, prev_def).is_ok();
                assert_eq!(
                    check_nesting(&def, &rep, list_defs, prev_def).is_ok(),
                    want,
                    "list_defs={list_defs:?} case={case} n={n}"
                );
                if rep.iter().all(|&r| r <= max_rep) {
                    assert_eq!(
                        check_nesting_bounded(&def, &rep, list_defs, prev_def).is_ok(),
                        want,
                        "bounded list_defs={list_defs:?} case={case} n={n}"
                    );
                }
            }
        }
    }

    #[test]
    fn skip_rows_bw1_and_bw2_matches_reference_across_offsets_tails_and_errors() {
        let mut rng = StdRng::seed_from_u64(0x5119_0012);
        for max_level in [1u8, 2, 3] {
            let bw = level_bit_width(max_level);
            for len in [1usize, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 130, 300] {
                let mut levels = Vec::with_capacity(len);
                for _ in 0..len {
                    let r = if rng.random_bool(0.25) {
                        0
                    } else {
                        rng.random_range(1..=max_level)
                    };
                    levels.push(r);
                }
                let mut encoded = Vec::new();
                crate::rle::encode_levels(&levels, bw, &mut encoded).unwrap();

                // Test random multi-step skips (including unaligned bit offsets).
                let mut dec = RepDecoder::rle(&encoded, max_level).unwrap();
                let mut pos = 0usize;
                while pos < len {
                    let rem_levels = len - pos;
                    let want_rows = rng.random_range(0..=12usize);
                    let cap = rng.random_range(1..=rem_levels);
                    let got = dec.skip_rows(want_rows, cap).unwrap();
                    let slice = &levels[pos..pos + cap];
                    match find_row_start(slice, want_rows) {
                        Ok(found) => {
                            assert_eq!(
                                got,
                                RowSkip {
                                    levels: found,
                                    rows: want_rows,
                                    at_row_start: true,
                                },
                                "max={max_level} len={len} pos={pos} rows={want_rows} cap={cap}"
                            );
                            pos += found;
                            // Consume the starting zero level so we advance past it.
                            let mut one = Vec::new();
                            dec.decode(1, &mut one).unwrap();
                            assert_eq!(one, vec![0]);
                            pos += 1;
                        }
                        Err(zeros) => {
                            assert_eq!(
                                got,
                                RowSkip {
                                    levels: cap,
                                    rows: zeros,
                                    at_row_start: false,
                                },
                                "max={max_level} len={len} pos={pos} rows={want_rows} cap={cap}"
                            );
                            pos += cap;
                        }
                    }
                }
            }
        }

        // For `bw == 2, max_level == 2`, a level of `3` before the stop point
        // MUST return an error.
        for bad_pos in [0usize, 1, 7, 15, 31, 32, 35] {
            let total = bad_pos + 20;
            let mut levels = vec![1u8; total];
            levels[bad_pos] = 3;
            levels[total - 1] = 0;
            let mut encoded = Vec::new();
            crate::rle::encode_levels(&levels, 2, &mut encoded).unwrap();
            let mut dec = RepDecoder::rle(&encoded, 2).unwrap();
            assert!(
                dec.skip_rows(1, total).is_err(),
                "expected invalid level 3 error at bad_pos={bad_pos}"
            );
        }
    }

    #[test]
    fn list_offsets_one_pass_and_chunk_fast_paths_match_reference() {
        fn ref_list_offsets(
            def: Option<&[u8]>,
            rep: &[u8],
            list: ListLevels,
            base: i32,
        ) -> (Vec<i32>, Vec<bool>) {
            let mut offs = vec![base];
            let mut valid = Vec::new();
            let mut elems = base;
            let mut started = false;
            let present_def = list.elem_def.saturating_sub(1);
            for i in 0..rep.len() {
                let d = def.map_or(u8::MAX, |s| s[i]);
                let r = rep[i];
                if d >= list.slot_def && r < list.rep {
                    if started {
                        offs.push(elems);
                    }
                    started = true;
                    valid.push(d >= present_def);
                }
                if d >= list.elem_def && r <= list.rep {
                    elems += 1;
                }
            }
            if started {
                offs.push(elems);
            }
            (offs, valid)
        }

        let list = ListLevels {
            slot_def: 1,
            elem_def: 3,
            rep: 1,
        };

        // 1. Zero starts (`start == 0` everywhere) must leave offsets and validity untouched.
        let def_zero_starts = vec![0u8; 200];
        let rep_zero_starts = vec![0u8; 200];
        let mut offs = vec![7i32];
        let mut val = BitBufferBuilder::new(0);
        val.append(true);
        let n = list_offsets(
            Some(&def_zero_starts),
            &rep_zero_starts,
            list,
            Some(&mut val),
            &mut offs,
        )
        .unwrap();
        assert_eq!(n, 0);
        assert_eq!(offs, vec![7i32]);
        assert_eq!(bits(&val), vec![true]);

        // 2. All empty/null lists (`elem == 0` fast path), all 1-element lists
        //    (`start == u64::MAX && elem == u64::MAX` fast path), and long
        //    multi-element lists (`start == 0` continuation chunks).
        let patterns: Vec<(Option<Vec<u8>>, Vec<u8>)> = vec![
            (Some(vec![1u8; 256]), vec![0u8; 256]), // all null lists (`elem == 0`)
            (Some(vec![2u8; 256]), vec![0u8; 256]), // all empty lists (`elem == 0`)
            (Some(vec![3u8; 256]), vec![0u8; 256]), // 1-elem per list (`start == elem == MAX`)
            (None, vec![0u8; 256]),                 // def=None, 1-elem per list
            (Some(vec![3u8; 256]), {
                let mut r = vec![1u8; 256];
                r[0] = 0;
                r[192] = 0;
                r
            }), // long continuation chunks (`start == 0`)
        ];
        for (def, rep) in &patterns {
            let (want_offs, want_val) = ref_list_offsets(def.as_deref(), rep, list, 5);
            let mut got_offs = vec![5i32];
            let mut got_val = BitBufferBuilder::new(0);
            let count =
                list_offsets(def.as_deref(), rep, list, Some(&mut got_val), &mut got_offs).unwrap();
            assert_eq!(count, want_val.len());
            assert_eq!(got_offs, want_offs);
            assert_eq!(bits(&got_val), want_val);
        }

        // 3. Exact 1-pass / 2-pass boundary (`LIST_OFFSETS_ONE_PASS_MAX` and `+ 1`).
        let mut rng = StdRng::seed_from_u64(0xB416_0004);
        for len in [
            LIST_OFFSETS_ONE_PASS_MAX - 1,
            LIST_OFFSETS_ONE_PASS_MAX,
            LIST_OFFSETS_ONE_PASS_MAX + 1,
        ] {
            let mut def = Vec::with_capacity(len);
            let mut rep = Vec::with_capacity(len);
            for i in 0..len {
                let d = rng.random_range(0..=3u8);
                let r = if i == 0 || d < 3 {
                    0
                } else {
                    rng.random_range(0..=1u8)
                };
                def.push(d);
                rep.push(r);
            }
            let (want_offs, want_val) = ref_list_offsets(Some(&def), &rep, list, 11);
            let mut got_offs = vec![11i32];
            let mut got_val = BitBufferBuilder::new(0);
            let count =
                list_offsets(Some(&def), &rep, list, Some(&mut got_val), &mut got_offs).unwrap();
            assert_eq!(count, want_val.len(), "len={len}");
            assert_eq!(got_offs, want_offs, "len={len}");
            assert_eq!(bits(&got_val), want_val, "len={len}");
        }
    }

    #[test]
    fn slot_bits_chunk_fast_paths_match_reference() {
        // Exercise `is_slot == 0`, `is_slot == u64::MAX`, all-valid slots
        // `(valid & is_slot) == is_slot`, and mixed chunks with tails.
        let mut def = Vec::new();
        let mut rep = Vec::new();
        // Chunk 0: is_slot == 0 (all def < slot_def)
        def.extend(std::iter::repeat_n(0u8, 64));
        rep.extend(std::iter::repeat_n(0u8, 64));
        // Chunk 1: is_slot == u64::MAX, mixed validity
        for i in 0..64u8 {
            def.push(if i % 3 == 0 { 1 } else { 2 });
            rep.push(0);
        }
        // Chunk 2: partial slots, all slots valid (`(valid & is_slot) == is_slot`)
        for i in 0..64u8 {
            def.push(2);
            rep.push(u8::from(i % 2 != 0));
        }
        // Tail: 17 mixed levels
        for i in 0..17u8 {
            def.push(i % 3);
            rep.push(i % 2);
        }

        let levels = SlotLevels {
            len: def.len(),
            def: Some(&def),
            rep: Some(&rep),
            slot_def: 1,
            slot_rep: 0,
        };
        let mut got = BitBufferBuilder::new(0);
        let (slots, set) = slot_bits(&levels, 2, &mut got).unwrap();

        let want: Vec<bool> = def
            .iter()
            .zip(&rep)
            .filter(|&(&d, &r)| d >= 1 && r == 0)
            .map(|(&d, _)| d >= 2)
            .collect();
        assert_eq!(slots, want.len());
        assert_eq!(set, want.iter().filter(|&&b| b).count());
        assert_eq!(bits(&got), want);
    }
}
