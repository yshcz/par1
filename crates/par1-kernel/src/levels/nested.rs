//! Kernels of the levels of nested columns, under the
//! [decoding contract](crate#decoding-contract): the repetition levels of a
//! page and where its rows start ([`RepDecoder`], [`find_row_start`]),
//! whether the levels of a leaf fit the lists above it, which levels are
//! slots of a node of the `par1-ir` column being assembled and whether those
//! are valid, and the offsets of lists.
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

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::Offset;
use par1_ir::bitmap::{BitBuilder, BitWriter};

use crate::bitpack::{read_u64_le, unpack_into};
use crate::buffers::reserve;
use crate::dispatch::{CpuToken, KernelRunner};
use crate::levels::{BoundLevel, LevelDecoder, LevelState, count_eq, level_bit_width, mask};
use crate::rle::{BoundHybrid, Checkpoint, HybridDecoder, HybridState, Run, split_length_prefixed};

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

/// Live repetition-level decoder borrowing a [`RepState`]'s cursor directly
/// alongside its backing slice.
#[derive(Debug)]
pub struct BoundRep<'a> {
    inner: BoundRepInner<'a>,
    max_level: u8,
}

#[derive(Debug)]
enum BoundRepInner<'a> {
    Hybrid(BoundHybrid<'a>),
    Levels(BoundLevel<'a>),
}

impl<'a> BoundRep<'a> {
    /// Maximum repetition level accepted by this decoder.
    #[inline(always)]
    pub fn max_level(&self) -> u8 {
        self.max_level
    }

    /// Clones the current stream view and cursor into an independent owned
    /// [`RepDecoder`] for read-only lookahead.
    #[inline(always)]
    pub fn fork(&self) -> RepDecoder<'a> {
        let inner = match &self.inner {
            BoundRepInner::Hybrid(h) => RepInner::Hybrid(h.fork()),
            BoundRepInner::Levels(l) => RepInner::Levels(l.fork()),
        };
        RepDecoder {
            inner,
            max_level: self.max_level,
        }
    }

    /// Appends the next `n` levels to `out`; fails if fewer levels remain,
    /// or a level exceeds the maximum.
    pub fn decode(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        let decoder = match &mut self.inner {
            BoundRepInner::Levels(levels) => return levels.decode(n, out),
            BoundRepInner::Hybrid(decoder) => decoder,
        };
        let max_level = self.max_level;
        if u32::from(max_level) == (1u32 << decoder.bit_width()) - 1 {
            decoder.decode_vec::<u8, false>(n, out, |_| Ok(()))?;
        } else {
            decoder.decode_vec::<u8, true>(n, out, |top| {
                if top > u32::from(max_level) {
                    Err(level_error(top, max_level))
                } else {
                    Ok(())
                }
            })?;
        }
        Ok(())
    }

    /// Skips the next `n` levels.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        match &mut self.inner {
            BoundRepInner::Levels(levels) => levels.skip(n),
            BoundRepInner::Hybrid(decoder) => decoder.skip(n),
        }
    }

    /// Skips levels, at most `max`, up to the level that starts row `rows`
    /// (from 0, counting the next level of repetition level 0 as the start
    /// of row 0): `rows` rows if the next level starts a row.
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
            BoundRepInner::Hybrid(decoder) => {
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
                    let found = decoder.checkpoint(|decoder| {
                        let Some(run) = decoder.next_run(k)? else {
                            return Err(ParquetError::eof_fmt(format_args!(
                                "expected {k} repetition levels"
                            )));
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
                                skip.levels += pos;
                                skip.rows = rows;
                                skip.at_row_start = true;
                                Ok(Checkpoint::Rewind {
                                    advance: pos,
                                    value: true,
                                })
                            }
                            Err(zeros) => {
                                skip.levels += len;
                                skip.rows += zeros;
                                Ok(Checkpoint::Keep(false))
                            }
                        }
                    })?;
                    if found {
                        return Ok(skip);
                    }
                }
            }
            BoundRepInner::Levels(levels) => {
                let mut block = Vec::new();
                while skip.levels < max {
                    let k = (max - skip.levels).min(SKIP_BLOCK);
                    let found = levels.checkpoint(|levels| {
                        block.clear();
                        levels.decode(k, &mut block)?;
                        match find_row_start(&block, rows - skip.rows) {
                            Ok(pos) => {
                                skip.levels += pos;
                                skip.rows = rows;
                                skip.at_row_start = true;
                                Ok(Checkpoint::Rewind {
                                    advance: pos,
                                    value: true,
                                })
                            }
                            Err(zeros) => {
                                skip.levels += k;
                                skip.rows += zeros;
                                Ok(Checkpoint::Keep(false))
                            }
                        }
                    })?;
                    if found {
                        return Ok(skip);
                    }
                }
            }
        }
        Ok(skip)
    }
}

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

    /// Maximum repetition level accepted by this decoder.
    #[inline(always)]
    pub fn max_level(&self) -> u8 {
        self.max_level
    }

    /// Borrows this decoder as a [`BoundRep`].
    #[inline(always)]
    pub fn as_bound(&mut self) -> BoundRep<'_> {
        let inner = match &mut self.inner {
            RepInner::Hybrid(h) => BoundRepInner::Hybrid(h.as_bound()),
            RepInner::Levels(l) => BoundRepInner::Levels(l.as_bound()),
        };
        BoundRep {
            inner,
            max_level: self.max_level,
        }
    }

    /// Appends the next `n` levels to `out`; fails if fewer levels remain,
    /// or a level exceeds the maximum.
    #[inline(always)]
    pub fn decode(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        self.as_bound().decode(n, out)
    }

    /// Skips the next `n` levels.
    #[inline(always)]
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.as_bound().skip(n)
    }

    /// Skips levels, at most `max`, up to the level that starts row `rows`.
    #[inline(always)]
    pub fn skip_rows(&mut self, rows: usize, max: usize) -> Result<RowSkip> {
        self.as_bound().skip_rows(rows, max)
    }
}

/// Lifetime-free cursor state for [`RepDecoder`], storing byte offsets into an
/// external page buffer rather than borrowing `&'a [u8]`.
#[derive(Debug, Clone)]
pub struct RepState {
    inner: RepInnerState,
    max_level: u8,
}

#[derive(Debug, Clone)]
enum RepInnerState {
    Hybrid(HybridState),
    Levels(LevelState),
}

impl RepState {
    /// Creates a state for RLE / bit-packing hybrid repetition levels up to
    /// `max_level` stored in `buf[range]` (without a length prefix).
    pub fn rle_range(buf: &[u8], range: Range<usize>, max_level: u8) -> Result<Self> {
        let inner = match max_level {
            0 => RepInnerState::Levels(LevelState::rle_range(buf, range, 0)?),
            _ => RepInnerState::Hybrid(HybridState::new(buf, range, level_bit_width(max_level))?),
        };
        Ok(Self { inner, max_level })
    }

    /// Creates a state for RLE / bit-packing hybrid repetition levels up to
    /// `max_level` covering all of `data` (without a length prefix).
    pub fn rle(data: &[u8], max_level: u8) -> Result<Self> {
        Self::rle_range(data, 0..data.len(), max_level)
    }

    /// Creates a state for `num_values` Data Page v1 repetition levels up to
    /// `max_level` starting at `offset` in `buf`, returning `(state, end_offset)`.
    pub fn v1_at(
        encoding: Encoding,
        buf: &[u8],
        offset: usize,
        max_level: u8,
        num_values: usize,
    ) -> Result<(Self, usize)> {
        if max_level > 0 && encoding == Encoding::RLE {
            let data = buf.get(offset..).unwrap_or_default();
            let (block, _) = split_length_prefixed(data, "levels")?;
            let start = offset + 4;
            let end = start + block.len();
            return Ok((Self::rle_range(buf, start..end, max_level)?, end));
        }
        let (levels, end) = LevelState::v1_at(encoding, buf, offset, max_level, num_values)?;
        Ok((
            Self {
                inner: RepInnerState::Levels(levels),
                max_level,
            },
            end,
        ))
    }

    /// Creates a state for `num_values` Data Page v1 repetition levels up to
    /// `max_level` at the start of `data`, returning `(state, bytes_consumed)`.
    pub fn v1(
        encoding: Encoding,
        data: &[u8],
        max_level: u8,
        num_values: usize,
    ) -> Result<(Self, usize)> {
        Self::v1_at(encoding, data, 0, max_level, num_values)
    }

    /// Maximum repetition level accepted by this decoder.
    #[inline(always)]
    pub fn max_level(&self) -> u8 {
        self.max_level
    }

    /// Binds this state to its backing `buf`, returning a live [`BoundRep`].
    #[inline(always)]
    pub fn bind<'a>(&'a mut self, buf: &'a [u8]) -> BoundRep<'a> {
        let inner = match &mut self.inner {
            RepInnerState::Hybrid(h) => BoundRepInner::Hybrid(h.bind(buf)),
            RepInnerState::Levels(l) => BoundRepInner::Levels(l.bind(buf)),
        };
        BoundRep {
            inner,
            max_level: self.max_level,
        }
    }
}

#[cold]
fn level_error(level: u32, max: u8) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "level {level} exceeds the maximum level {max}"
    ))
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

#[inline(always)]
fn select_nth_bit<C: CpuToken>(tok: C, mask: u64, n: usize) -> usize {
    if C::HAS_FAST_BMI2 {
        debug_assert!(n < mask.count_ones() as usize);
        tok.pdep_u64(1u64 << n, mask).trailing_zeros() as usize
    } else {
        select_nth_bit_portable(mask, n)
    }
}

/// Direct bit-word row skipping for `bit_width == 1` (`max_level >= 1`).
#[inline(always)]
fn skip_rows_bw1_impl<C: CpuToken>(
    tok: C,
    decoder: &mut BoundHybrid<'_>,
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
            return Err(ParquetError::eof_fmt(format_args!(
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
                        let bit_idx = select_nth_bit(tok, zeros, rem);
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

fn skip_rows_bw1(
    decoder: &mut BoundHybrid<'_>,
    max_level: u8,
    rows: usize,
    max: usize,
) -> Result<RowSkip> {
    struct Runner<'a, 'b> {
        decoder: &'a mut BoundHybrid<'b>,
        max_level: u8,
        rows: usize,
        max: usize,
    }
    impl KernelRunner for Runner<'_, '_> {
        type Output = Result<RowSkip>;

        #[inline(always)]
        fn run<C: CpuToken>(self, tok: C) -> Result<RowSkip> {
            skip_rows_bw1_impl(tok, self.decoder, self.max_level, self.rows, self.max)
        }
    }
    crate::dispatch_tiers!(
        Runner {
            decoder,
            max_level,
            rows,
            max,
        };
        when cfg!(not(miri)) => Avx2FastBmi2,
        Popcnt,
        Baseline
    )
}

/// Direct 2-bit SWAR row skipping for `bit_width == 2` (`max_level >= 2`).
#[inline(always)]
fn skip_rows_bw2_impl<C: CpuToken>(
    tok: C,
    decoder: &mut BoundHybrid<'_>,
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
            return Err(ParquetError::eof_fmt(format_args!(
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
                        let bit_idx = select_nth_bit(tok, zeros, rem);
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

fn skip_rows_bw2(
    decoder: &mut BoundHybrid<'_>,
    max_level: u8,
    rows: usize,
    max: usize,
) -> Result<RowSkip> {
    struct Runner<'a, 'b> {
        decoder: &'a mut BoundHybrid<'b>,
        max_level: u8,
        rows: usize,
        max: usize,
    }
    impl KernelRunner for Runner<'_, '_> {
        type Output = Result<RowSkip>;

        #[inline(always)]
        fn run<C: CpuToken>(self, tok: C) -> Result<RowSkip> {
            skip_rows_bw2_impl(tok, self.decoder, self.max_level, self.rows, self.max)
        }
    }
    crate::dispatch_tiers!(
        Runner {
            decoder,
            max_level,
            rows,
            max,
        };
        when cfg!(not(miri)) => Avx2FastBmi2,
        Popcnt,
        Baseline
    )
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
    ParquetError::general_fmt(format_args!(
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
fn mask_eq<C: CpuToken>(tok: C, levels: &[u8; 64], v: u8) -> u64 {
    mask::eq_with(tok, levels, v)
}

#[inline(always)]
fn mask_ge<C: CpuToken>(tok: C, levels: &[u8; 64], v: u8) -> u64 {
    mask::ge_with(tok, levels, v)
}

#[inline(always)]
fn mask_le<C: CpuToken>(tok: C, levels: &[u8; 64], v: u8) -> u64 {
    mask::le_with(tok, levels, v)
}

#[inline(always)]
fn low_bits(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

#[inline(always)]
fn all_ge_impl<C: CpuToken>(tok: C, levels: &[u8], v: u8) -> bool {
    let (chunks, rest) = levels.as_chunks::<64>();
    for c in chunks {
        if mask_ge(tok, c, v) != u64::MAX {
            return false;
        }
    }
    rest.iter().all(|&x| x >= v)
}

#[inline(always)]
fn check_nesting_fast<const BOUNDED: bool, C: CpuToken>(
    tok: C,
    def: &[u8],
    rep: &[u8],
    list_defs: &[u8],
    prev_def: u8,
) -> bool {
    let top_need = *list_defs.last().unwrap();
    if BOUNDED && prev_def >= top_need && all_ge_impl(tok, def, top_need) {
        return false;
    }
    match *list_defs {
        [l0] => nesting_bad_1_impl::<BOUNDED, C>(tok, def, rep, l0, prev_def),
        [l0, l1] => nesting_bad_2_impl::<BOUNDED, C>(tok, def, rep, l0, l1, prev_def),
        _ => nesting_bad_ascending(def, rep, list_defs, prev_def),
    }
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

    struct Runner<'a, const B: bool> {
        def: &'a [u8],
        rep: &'a [u8],
        list_defs: &'a [u8],
        prev_def: u8,
    }
    impl<const B: bool> KernelRunner for Runner<'_, B> {
        type Output = bool;

        #[inline(always)]
        fn run<C: CpuToken>(self, tok: C) -> bool {
            check_nesting_fast::<B, C>(tok, self.def, self.rep, self.list_defs, self.prev_def)
        }
    }
    let bad = crate::dispatch_tiers!(
        Runner::<BOUNDED> {
            def,
            rep,
            list_defs,
            prev_def,
        };
        Avx2Popcnt,
        Baseline
    );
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
            return Err(ParquetError::general_fmt(format_args!(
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
fn nesting_bad_1_impl<const BOUNDED: bool, C: CpuToken>(
    tok: C,
    def: &[u8],
    rep: &[u8],
    l0: u8,
    prev_def: u8,
) -> bool {
    let mut prev_ge = u64::from(prev_def >= l0);
    let (def_chunks, def_rest) = def.as_chunks::<64>();
    let (rep_chunks, rep_rest) = rep.as_chunks::<64>();
    for (d, r) in def_chunks.iter().zip(rep_chunks) {
        let ge = mask_ge(tok, d, l0);
        let ok = ge & ((ge << 1) | prev_ge);
        let bad = if BOUNDED {
            mask_ge(tok, r, 1) & !ok
        } else {
            (mask_eq(tok, r, 1) & !ok) | mask_ge(tok, r, 2)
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
    let ge = mask_ge(tok, &d, l0);
    let ok = ge & ((ge << 1) | prev_ge);
    let bad = if BOUNDED {
        mask_ge(tok, &r, 1) & !ok
    } else {
        (mask_eq(tok, &r, 1) & !ok) | mask_ge(tok, &r, 2)
    };
    (bad & bits) != 0
}

/// 64-byte SIMD bitmask nesting check for two ascending list levels `[l0, l1]`.
#[inline(always)]
fn nesting_bad_2_impl<const BOUNDED: bool, C: CpuToken>(
    tok: C,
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
        let ge0 = mask_ge(tok, d, l0);
        let ok0 = ge0 & ((ge0 << 1) | prev_ge0);
        let ge1 = mask_ge(tok, d, l1);
        let ok1 = ge1 & ((ge1 << 1) | prev_ge1);
        let bad = (mask_ge(tok, r, 1) & !ok0)
            | (mask_ge(tok, r, 2) & !ok1)
            | if BOUNDED { 0 } else { mask_ge(tok, r, 3) };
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
    let ge0 = mask_ge(tok, &d, l0);
    let ok0 = ge0 & ((ge0 << 1) | prev_ge0);
    let ge1 = mask_ge(tok, &d, l1);
    let ok1 = ge1 & ((ge1 << 1) | prev_ge1);
    let bad = (mask_ge(tok, &r, 1) & !ok0)
        | (mask_ge(tok, &r, 2) & !ok1)
        | if BOUNDED { 0 } else { mask_ge(tok, &r, 3) };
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
                return Err(ParquetError::general_fmt(format_args!(
                    "{} levels where {} are expected",
                    levels.len(),
                    self.len
                )));
            }
        }
        Ok(self.len)
    }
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
    out: &mut BitBuilder,
) -> Result<(usize, usize)> {
    let n = levels.len()?;
    if n == 0 {
        return Ok((0, 0));
    }
    let slot_def = levels.slot_def;
    let def = match levels.def {
        Some(def) if level > slot_def => def,
        _ => {
            let slots = count_slots(levels)?;
            out.try_reserve(slots)?;
            out.append_n(slots, true);
            return Ok((slots, slots));
        }
    };
    out.try_reserve(n)?;

    if slot_def == 0 && levels.rep.is_none() {
        // Every level is a slot: whole words of comparisons
        return Ok(out.append_counted(n, |writer| {
            slot_bits_all_slots(def, level, writer);
            (writer.written(), writer.ones())
        }));
    }

    let slot_rep = levels.slot_rep;
    let rep = levels.rep;
    struct Runner<'a, 'b> {
        def: &'a [u8],
        rep: Option<&'a [u8]>,
        slot_def: u8,
        slot_rep: u8,
        level: u8,
        out: &'a mut BitWriter<'b>,
    }
    impl KernelRunner for Runner<'_, '_> {
        type Output = ();

        #[inline(always)]
        fn run<C: CpuToken>(self, tok: C) {
            slot_bits_impl(
                tok,
                self.def,
                self.rep,
                self.slot_def,
                self.slot_rep,
                self.level,
                self.out,
            );
        }
    }
    Ok(out.append_counted(n, |writer| {
        crate::dispatch_tiers!(
            Runner {
                def,
                rep,
                slot_def,
                slot_rep,
                level,
                out: writer,
            };
            Avx2FastBmi2,
            Avx2Popcnt,
            Baseline
        );
        (writer.written(), writer.ones())
    }))
}

#[inline(always)]
fn slot_bits_all_slots_impl<C: CpuToken>(tok: C, def: &[u8], level: u8, out: &mut BitWriter<'_>) {
    let (chunks, rest) = def.as_chunks::<64>();
    for c in chunks {
        out.push_word(mask_ge(tok, c, level));
    }
    if !rest.is_empty() {
        let (c, bits) = mask::pad(rest);
        out.push(mask_ge(tok, &c, level) & bits, rest.len());
    }
}

#[inline]
fn slot_bits_all_slots(def: &[u8], level: u8, out: &mut BitWriter<'_>) {
    struct Runner<'a, 'b> {
        def: &'a [u8],
        level: u8,
        out: &'a mut BitWriter<'b>,
    }
    impl KernelRunner for Runner<'_, '_> {
        type Output = ();

        #[inline(always)]
        fn run<C: CpuToken>(self, tok: C) {
            slot_bits_all_slots_impl(tok, self.def, self.level, self.out);
        }
    }
    crate::dispatch_tiers!(Runner { def, level, out }; Avx2Popcnt, Popcnt, Baseline)
}

/// Extracts the bits of `x` selected by `m` and packs them into the low
/// `m.count_ones()` bits of the result (portable SWAR equivalent of BMI2
/// `PEXT`, using Hacker's Delight 6-stage parallel prefix-XOR bit compression).
#[inline(never)]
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
fn slot_bits_impl<C: CpuToken>(
    tok: C,
    def: &[u8],
    rep: Option<&[u8]>,
    slot_def: u8,
    slot_rep: u8,
    level: u8,
    out: &mut BitWriter<'_>,
) {
    match rep {
        None => {
            let (chunks, rest) = def.as_chunks::<64>();
            for d in chunks {
                let is_slot = mask_ge(tok, d, slot_def);
                slot_bits_chunk(tok, d, is_slot, level, out);
            }
            if !rest.is_empty() {
                let (d, bits) = mask::pad(rest);
                let is_slot = mask_ge(tok, &d, slot_def) & bits;
                slot_bits_chunk(tok, &d, is_slot, level, out);
            }
        }
        Some(rep) => match (slot_def == 0, slot_rep == 0) {
            (true, true) => {
                slot_bits_with_rep::<C, true, true>(tok, def, rep, slot_def, slot_rep, level, out);
            }
            (true, false) => {
                slot_bits_with_rep::<C, true, false>(tok, def, rep, slot_def, slot_rep, level, out);
            }
            (false, true) => {
                slot_bits_with_rep::<C, false, true>(tok, def, rep, slot_def, slot_rep, level, out);
            }
            (false, false) => {
                slot_bits_with_rep::<C, false, false>(
                    tok, def, rep, slot_def, slot_rep, level, out,
                );
            }
        },
    }
}

#[inline(always)]
fn slot_bits_with_rep<C: CpuToken, const SLOT_DEF_ZERO: bool, const SLOT_REP_ZERO: bool>(
    tok: C,
    def: &[u8],
    rep: &[u8],
    slot_def: u8,
    slot_rep: u8,
    level: u8,
    out: &mut BitWriter<'_>,
) {
    let (chunks, rest) = def.as_chunks::<64>();
    let (rep_chunks, rep_rest) = rep.as_chunks::<64>();
    for (d, r) in chunks.iter().zip(rep_chunks) {
        let r_mask = if SLOT_REP_ZERO {
            mask_eq(tok, r, 0)
        } else {
            mask_le(tok, r, slot_rep)
        };
        let is_slot = if SLOT_DEF_ZERO {
            r_mask
        } else {
            mask_ge(tok, d, slot_def) & r_mask
        };
        slot_bits_chunk(tok, d, is_slot, level, out);
    }
    if !rest.is_empty() {
        let (d, bits) = mask::pad(rest);
        let (r, _) = mask::pad(rep_rest);
        let r_mask = if SLOT_REP_ZERO {
            mask_eq(tok, &r, 0)
        } else {
            mask_le(tok, &r, slot_rep)
        };
        let is_slot = if SLOT_DEF_ZERO {
            r_mask & bits
        } else {
            mask_ge(tok, &d, slot_def) & r_mask & bits
        };
        slot_bits_chunk(tok, &d, is_slot, level, out);
    }
}

/// A chunk of [`slot_bits_impl`], its slots `is_slot`: writes the validity
/// bits of each surviving slot into `out`.
#[inline(always)]
fn slot_bits_chunk<C: CpuToken>(
    tok: C,
    d: &[u8; 64],
    is_slot: u64,
    level: u8,
    out: &mut BitWriter<'_>,
) {
    if C::HAS_FAST_BMI2 {
        let valid = mask_ge(tok, d, level);
        let word = tok.pext_u64(valid, is_slot);
        let k = is_slot.count_ones() as usize;
        out.push(word, k);
        return;
    }

    if is_slot == 0 {
        return;
    }
    let valid = mask_ge(tok, d, level);
    if is_slot == u64::MAX {
        out.push_word(valid);
        return;
    }
    let k = is_slot.count_ones() as usize;
    if (valid & is_slot) == is_slot {
        out.push_ones(k);
        return;
    }
    out.push(compress_bits_u64(valid, is_slot), k);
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
const LIST_OFFSETS_ONE_PASS_MAX: usize = if cfg!(miri) { 256 } else { 16_384 };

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
    mut validity: Option<&mut BitBuilder>,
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
        .ok_or_else(|| ParquetError::general("list offsets without a start"))?;
    if base
        .checked_add(rep.len())
        .and_then(O::from_usize)
        .is_none()
    {
        return Err(ParquetError::general_fmt(format_args!(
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
        let lists = crate::buffers::extend_with(offsets, rep.len() + 1, |window| {
            let lists = fill_offset_window(
                def,
                rep,
                list,
                base,
                rep.len(),
                window,
                validity.as_deref_mut(),
            );
            debug_assert!(lists <= rep.len());
            window.set_init(0, O::usize_as(base));
            lists
        });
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

    let len = offsets.len();
    let bits = validity.as_deref().map(BitBuilder::len);
    offsets.truncate(len - 1);
    let res = crate::buffers::try_extend_with(offsets, starts + 1, |window| {
        let lists = fill_offset_window(
            def,
            rep,
            list,
            base,
            starts,
            window,
            validity.as_deref_mut(),
        );
        if lists != starts || window.len() != starts + 1 {
            return Err(ParquetError::general("list starts miscounted"));
        }
        window.set_init(0, O::usize_as(base));
        Ok(starts)
    });
    if let Err(err) = res {
        offsets.push(O::usize_as(base));
        if let (Some(v), Some(bits)) = (validity, bits) {
            v.truncate(bits);
        }
        return Err(err);
    }
    res
}

#[inline(always)]
fn compress_slot_mask<C: CpuToken>(tok: C, present: u64, start: u64, n: usize) -> u64 {
    if C::HAS_FAST_BMI2 {
        tok.pext_u64(present, start)
    } else if start == u64::MAX {
        present
    } else if (present & start) == start {
        low_bits(n)
    } else {
        compress_bits_u64(present, start)
    }
}

#[inline(always)]
fn write_offset_slots<O: Offset>(
    window: &mut crate::buffers::InitCursor<'_, O>,
    n: usize,
    start: u64,
    elem: u64,
    elems: usize,
) {
    if elem == 0 {
        let off = O::usize_as(elems);
        window.try_write_n(n, |_| off);
    } else if elem == start {
        window.try_write_n(n, |i| O::usize_as(elems + i));
    } else {
        let mut m = start;
        window.try_write_n(n, |_| {
            // `m & m.wrapping_neg()` isolates the lowest set bit (`blsi`);
            // subtracting 1 masks every strictly lower bit.
            let before_mask = (m & m.wrapping_neg()).wrapping_sub(1);
            let before = (elem & before_mask).count_ones() as usize;
            m &= m - 1;
            // At most `base + rep.len()`, checked by the caller to fit `O`.
            O::usize_as(elems + before)
        });
    }
}

/// Dispatches [`offset_window_erased`], routing `def == None` without per-chunk
/// validity writes and bulk-appending all-true validity bits.
#[inline(never)]
fn fill_offset_window<O: Offset>(
    def: Option<&[u8]>,
    rep: &[u8],
    list: ListLevels,
    base: usize,
    max_lists: usize,
    window: &mut crate::buffers::InitCursor<'_, O>,
    validity: Option<&mut BitBuilder>,
) -> usize {
    match (def, validity) {
        (None, Some(v)) => {
            let lists = offset_window_erased(None, rep, list, base, window, None);
            v.append_n(lists, true);
            lists
        }
        (Some(_), Some(v)) => v.append_uncounted(max_lists, |sink| {
            offset_window_erased(def, rep, list, base, window, Some(sink))
        }),
        (_, None) => offset_window_erased(def, rep, list, base, window, None),
    }
}

/// [`offset_window_typed`], with AVX2, POPCNT (a count per list start), and
/// fast BMI2 (`pext` for compressed list validity) on x86_64.
#[inline(never)]
fn offset_window_erased<O: Offset>(
    def: Option<&[u8]>,
    rep: &[u8],
    list: ListLevels,
    base: usize,
    window: &mut crate::buffers::InitCursor<'_, O>,
    bits_out: Option<&mut BitWriter<'_, false>>,
) -> usize {
    struct Runner<'a, 'b, 'c, O: Offset> {
        def: Option<&'a [u8]>,
        rep: &'a [u8],
        list: ListLevels,
        base: usize,
        window: &'a mut crate::buffers::InitCursor<'b, O>,
        bits_out: Option<&'a mut BitWriter<'c, false>>,
    }
    impl<O: Offset> KernelRunner for Runner<'_, '_, '_, O> {
        type Output = usize;

        #[inline(always)]
        fn run<C: CpuToken>(self, tok: C) -> usize {
            offset_window_typed(
                tok,
                self.def,
                self.rep,
                self.list,
                self.base,
                self.window,
                self.bits_out,
            )
        }
    }
    crate::dispatch_tiers!(
        Runner {
            def,
            rep,
            list,
            base,
            window,
            bits_out,
        };
        Avx2FastBmi2,
        Avx2Popcnt,
        Baseline
    )
}

/// The loop of [`list_offsets`]: writes the elements before each list start
/// to `window`, and the elements after the levels; appends the validity of the
/// lists to `bits_out` if `Some`. Returns the starts. Writes no slot past
/// `window`.
#[inline(always)]
fn offset_window_typed<C: CpuToken, O: Offset>(
    tok: C,
    def: Option<&[u8]>,
    rep: &[u8],
    list: ListLevels,
    base: usize,
    window: &mut crate::buffers::InitCursor<'_, O>,
    bits_out: Option<&mut BitWriter<'_, false>>,
) -> usize {
    let Some(def) = def else {
        return if list.rep == 1 {
            offset_window_none::<C, O, true>(tok, rep, list.rep, base, window)
        } else {
            offset_window_none::<C, O, false>(tok, rep, list.rep, base, window)
        };
    };
    match (bits_out.is_some(), list.slot_def == 0, list.rep == 1) {
        (true, true, true) => offset_window_some::<C, O, true, true, true>(
            tok, def, rep, list, base, window, bits_out,
        ),
        (true, false, true) => offset_window_some::<C, O, true, false, true>(
            tok, def, rep, list, base, window, bits_out,
        ),
        (true, _, false) => offset_window_some::<C, O, true, false, false>(
            tok, def, rep, list, base, window, bits_out,
        ),
        (false, true, true) => offset_window_some::<C, O, false, true, true>(
            tok, def, rep, list, base, window, bits_out,
        ),
        (false, false, true) => offset_window_some::<C, O, false, false, true>(
            tok, def, rep, list, base, window, bits_out,
        ),
        (false, _, false) => offset_window_some::<C, O, false, false, false>(
            tok, def, rep, list, base, window, bits_out,
        ),
    }
}

#[inline(always)]
fn offset_window_none<C: CpuToken, O: Offset, const LIST_REP_ONE: bool>(
    tok: C,
    rep: &[u8],
    list_rep: u8,
    base: usize,
    window: &mut crate::buffers::InitCursor<'_, O>,
) -> usize {
    let mut elems = base;
    let mut k = 0;
    let (chunks, rest) = rep.as_chunks::<64>();
    for r in chunks {
        let start = if LIST_REP_ONE {
            mask_eq(tok, r, 0)
        } else {
            !mask_ge(tok, r, list_rep)
        };
        let elem = mask_le(tok, r, list_rep);
        if start != 0 {
            let n = start.count_ones() as usize;
            write_offset_slots(window, n, start, elem, elems);
            k += n;
        }
        elems += elem.count_ones() as usize;
    }
    if !rest.is_empty() {
        let (r, bits) = mask::pad(rest);
        let start = if LIST_REP_ONE {
            mask_eq(tok, &r, 0)
        } else {
            !mask_ge(tok, &r, list_rep)
        } & bits;
        let elem = mask_le(tok, &r, list_rep) & bits;
        if start != 0 {
            let n = start.count_ones() as usize;
            write_offset_slots(window, n, start, elem, elems);
            k += n;
        }
        elems += elem.count_ones() as usize;
    }
    window.try_push(O::usize_as(elems));
    k
}

#[inline(always)]
fn offset_window_some<
    C: CpuToken,
    O: Offset,
    const HAS_VALID: bool,
    const SLOT_DEF_ZERO: bool,
    const LIST_REP_ONE: bool,
>(
    tok: C,
    def: &[u8],
    rep: &[u8],
    list: ListLevels,
    base: usize,
    window: &mut crate::buffers::InitCursor<'_, O>,
    mut bits_out: Option<&mut BitWriter<'_, false>>,
) -> usize {
    let present_def = list.elem_def.saturating_sub(1);
    let mut elems = base;
    let mut k = 0;
    let (chunks, rest) = def.as_chunks::<64>();
    let (rep_chunks, rep_rest) = rep.as_chunks::<64>();
    for (d, r) in chunks.iter().zip(rep_chunks) {
        let start_rep = if LIST_REP_ONE {
            mask_eq(tok, r, 0)
        } else {
            !mask_ge(tok, r, list.rep)
        };
        let start = if SLOT_DEF_ZERO {
            start_rep
        } else {
            mask_ge(tok, d, list.slot_def) & start_rep
        };
        let elem = mask_ge(tok, d, list.elem_def) & mask_le(tok, r, list.rep);
        if start != 0 {
            let n = start.count_ones() as usize;
            write_offset_slots(window, n, start, elem, elems);
            k += n;
            if HAS_VALID && let Some(sink) = bits_out.as_deref_mut() {
                let present = mask_ge(tok, d, present_def);
                if (present & start) == start {
                    sink.push_ones(n);
                } else {
                    let valid = compress_slot_mask(tok, present, start, n);
                    sink.push(valid, n);
                }
            }
        }
        elems += elem.count_ones() as usize;
    }
    if !rest.is_empty() {
        let (d, bits) = mask::pad(rest);
        let (r, _) = mask::pad(rep_rest);
        let start_rep = if LIST_REP_ONE {
            mask_eq(tok, &r, 0)
        } else {
            !mask_ge(tok, &r, list.rep)
        };
        let start = if SLOT_DEF_ZERO {
            start_rep
        } else {
            mask_ge(tok, &d, list.slot_def) & start_rep
        } & bits;
        let elem = mask_ge(tok, &d, list.elem_def) & mask_le(tok, &r, list.rep) & bits;
        if start != 0 {
            let n = start.count_ones() as usize;
            write_offset_slots(window, n, start, elem, elems);
            k += n;
            if HAS_VALID && let Some(sink) = bits_out {
                let present = mask_ge(tok, &d, present_def);
                if (present & start) == start {
                    sink.push_ones(n);
                } else {
                    let valid = compress_slot_mask(tok, present, start, n);
                    sink.push(valid, n);
                }
            }
        }
        elems += elem.count_ones() as usize;
    }
    window.try_push(O::usize_as(elems));
    k
}

/// Row ends recorded inside a contiguous block of up to 64 scanned levels.
#[derive(Debug, Clone, Copy)]
pub struct RowEndBlock {
    /// Stream offset of the first level represented by `starts`.
    pub at: u64,
    /// Bit `j` is set when a row ends immediately before level `at + j`.
    pub starts: u64,
    /// Running hard estimated bits immediately before `at`.
    pub bits: u64,
    /// Running soft estimated bits immediately before `at`.
    pub soft: u64,
    /// Number of row ends preceding this block.
    pub first: usize,
}

impl RowEndBlock {
    /// Returns the number of row ends recorded in this block.
    #[inline(always)]
    #[must_use]
    pub const fn ends(&self) -> usize {
        self.starts.count_ones() as usize
    }
}

/// Linearly separable per-level cost tables for [`scan_separable_costs`].
#[derive(Debug, Clone, Copy)]
pub struct SeparableCost<'a> {
    /// Base bits charged per level.
    pub base: u64,
    /// Per-definition-level cost lookup indexed by definition level.
    pub by_def: &'a [u64; 256],
    /// Per-repetition-level credit lookup indexed by repetition level.
    pub by_rep: &'a [u64; 256],
    /// Cost at definition level 0 (`by_def[0]`).
    pub def_base: u64,
    /// Non-zero `(d, by_def[d] - by_def[d - 1])` steps strictly below `max_def`.
    pub def_steps: &'a [(u8, i64)],
    /// Step delta at `max_def` (`0` when `max_def == 0` or unchanged).
    pub def_max_delta: i64,
    /// Credit at repetition level 0 (`by_rep[0]`).
    pub rep_base: u64,
    /// Non-zero `(r, by_rep[r] - by_rep[r - 1])` steps for `1..=max_rep`.
    pub rep_steps: &'a [(u8, i64)],
    /// Estimated value bits charged when a level equals `max_def`.
    pub value: u64,
    /// Estimated bits charged for each completed row end.
    pub row_end_bits: u64,
    /// Maximum valid definition level present in `def`.
    pub max_def: u8,
    /// Maximum valid repetition level present in `rep`.
    pub max_rep: u8,
}

/// Mutable scan state updated by [`scan_separable_costs`].
#[derive(Debug, Clone, Copy)]
pub struct SeparableScanState {
    /// Stream offset of index `0` of the input `rep` and `def` slices.
    pub base_at: u64,
    /// Running hard estimated bits.
    pub bits: u64,
    /// Running soft estimated bits.
    pub soft: u64,
    /// Whether a row is currently open before the next unscanned level.
    pub open: bool,
    /// Total number of rows begun so far in the row group.
    pub rows_begun: u64,
    /// Running count of row ends recorded in the output block vector.
    pub ends_len: usize,
}

/// Stopping bounds evaluated by [`scan_separable_costs`].
#[derive(Debug, Clone, Copy)]
pub struct SeparableScanLimits {
    /// Target total `ends_len` at which scanning stops with [`SeparableScanStop::Rows`].
    pub target_ends: usize,
    /// Maximum hard estimated bits allowed before requesting scalar fallback.
    pub stop_hard: u64,
    /// Maximum soft estimated bits allowed before requesting scalar fallback.
    pub stop_soft: u64,
    /// Maximum rows allowed in the row group.
    pub num_rows: u64,
}

/// Reason [`scan_separable_costs`] stopped at the returned level offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeparableScanStop {
    /// Reached `target_ends` completed rows exactly at the returned offset.
    Rows,
    /// Consumed every level of the input slices within all active limits.
    More,
    /// The chunk starting at the returned offset reaches a cost ceiling or
    /// `num_rows` limit and should be finished with the scalar level scanner.
    Fallback,
}

#[inline(always)]
fn separable_sum<C: CpuToken, const FULL: bool>(
    tok: C,
    rep: &[u8; 64],
    def: &[u8; 64],
    c0: u64,
    (valid_mask, len): (u64, u64),
    spec: &SeparableCost<'_>,
) -> (u64, u64) {
    let max_mask = mask_eq(tok, def, spec.max_def);
    let c_max_def = if FULL {
        max_mask
    } else {
        max_mask & valid_mask
    }
    .count_ones() as u64;

    let sum_def = if spec.def_steps.is_empty() {
        ((len as i64) * (spec.def_base as i64) + spec.def_max_delta * (c_max_def as i64)) as u64
    } else if c_max_def == len {
        len * spec.by_def[usize::from(spec.max_def)]
    } else if spec.def_steps.len() > 1 && {
        let first_mask = mask_eq(tok, def, def[0]);
        if FULL {
            first_mask == u64::MAX
        } else {
            (first_mask & valid_mask) == valid_mask
        }
    } {
        len * spec.by_def[usize::from(def[0])]
    } else {
        let mut acc =
            (len as i64) * (spec.def_base as i64) + spec.def_max_delta * (c_max_def as i64);
        for &(threshold, delta) in spec.def_steps {
            let m = mask_ge(tok, def, threshold);
            let c = if FULL { m } else { m & valid_mask }.count_ones() as i64;
            acc += delta * c;
        }
        acc as u64
    };

    let sum_rep = match spec.max_rep {
        0 => len * spec.by_rep[0],
        1 => c0 * spec.by_rep[0] + (len - c0) * spec.by_rep[1],
        2 => {
            if c0 == len {
                len * spec.by_rep[0]
            } else {
                let m2 = mask_eq(tok, rep, 2);
                let c2 = if FULL { m2 } else { m2 & valid_mask }.count_ones() as u64;
                let c1 = len - c0 - c2;
                c0 * spec.by_rep[0] + c1 * spec.by_rep[1] + c2 * spec.by_rep[2]
            }
        }
        _ => {
            if c0 == len {
                len * spec.by_rep[0]
            } else {
                let mut acc = (len as i64) * (spec.rep_base as i64);
                for &(threshold, delta) in spec.rep_steps {
                    let m = mask_ge(tok, rep, threshold);
                    let c = if FULL { m } else { m & valid_mask }.count_ones() as i64;
                    acc += delta * c;
                }
                acc as u64
            }
        }
    };

    (len * spec.base + sum_def - sum_rep, c_max_def)
}

#[inline(always)]
fn scan_separable_chunk<C: CpuToken, const FULL: bool>(
    tok: C,
    (r, d): (&[u8; 64], &[u8; 64]),
    (i, chunk_len, valid_mask): (usize, usize, u64),
    spec: &SeparableCost<'_>,
    limits: SeparableScanLimits,
    state: &mut SeparableScanState,
    blocks: &mut Vec<RowEndBlock>,
) -> Option<(usize, SeparableScanStop)> {
    let raw_starts = mask_eq(tok, r, 0);
    let row_starts_all = if FULL {
        raw_starts
    } else {
        raw_starts & valid_mask
    };
    let dropped_first = u64::from(!state.open) & row_starts_all;
    let row_ends = row_starts_all ^ dropped_first;
    let ends_in_chunk = row_ends.count_ones() as usize;
    let need = limits.target_ends - state.ends_len;

    if ends_in_chunk < need {
        let starts = ends_in_chunk as u64 + dropped_first;
        if starts > limits.num_rows.saturating_sub(state.rows_begun) {
            return Some((i, SeparableScanStop::Fallback));
        }
        let (sum, c_max_def) =
            separable_sum::<C, FULL>(tok, r, d, starts, (valid_mask, chunk_len as u64), spec);
        let own = sum + (ends_in_chunk as u64) * spec.row_end_bits;
        let next_bits = state.bits + own;
        let next_soft = state.soft + own + spec.value * c_max_def;
        if next_bits > limits.stop_hard || next_soft > limits.stop_soft {
            return Some((i, SeparableScanStop::Fallback));
        }
        if row_ends != 0 {
            blocks.push(RowEndBlock {
                at: state.base_at + i as u64,
                starts: row_ends,
                bits: state.bits,
                soft: state.soft,
                first: state.ends_len,
            });
            state.ends_len += ends_in_chunk;
        }
        state.bits = next_bits;
        state.soft = next_soft;
        state.open = true;
        state.rows_begun += starts;
        return None;
    }

    let pos = select_nth_bit(tok, row_ends, need - 1);
    let prefix_mask = low_bits(pos);
    let starts_before = (row_starts_all & prefix_mask).count_ones() as u64;
    if starts_before >= limits.num_rows.saturating_sub(state.rows_begun) {
        return Some((i, SeparableScanStop::Fallback));
    }
    let (sum, c_max_def) = if pos == 0 {
        (0, 0)
    } else {
        separable_sum::<C, false>(tok, r, d, starts_before, (prefix_mask, pos as u64), spec)
    };
    let own = sum + (need as u64) * spec.row_end_bits;
    let next_bits = state.bits + own;
    let next_soft = state.soft + own + spec.value * c_max_def;
    if next_bits > limits.stop_hard || next_soft > limits.stop_soft {
        return Some((i, SeparableScanStop::Fallback));
    }
    let ends_mask = row_ends & (prefix_mask | (1u64 << pos));
    blocks.push(RowEndBlock {
        at: state.base_at + i as u64,
        starts: ends_mask,
        bits: state.bits,
        soft: state.soft,
        first: state.ends_len,
    });
    state.ends_len += need;
    state.bits = next_bits;
    state.soft = next_soft;
    state.open = false;
    state.rows_begun += starts_before;
    Some((i + pos, SeparableScanStop::Rows))
}

#[inline(always)]
fn scan_separable_costs_impl<C: CpuToken>(
    tok: C,
    rep: &[u8],
    def: &[u8],
    spec: &SeparableCost<'_>,
    limits: SeparableScanLimits,
    state: &mut SeparableScanState,
    blocks: &mut Vec<RowEndBlock>,
) -> (usize, SeparableScanStop) {
    let (rep_chunks, rep_rest) = rep.as_chunks::<64>();
    let (def_chunks, def_rest) = def.as_chunks::<64>();
    let mut i = 0;
    for (r, d) in rep_chunks.iter().zip(def_chunks) {
        if let Some(done) = scan_separable_chunk::<C, true>(
            tok,
            (r, d),
            (i, 64, u64::MAX),
            spec,
            limits,
            state,
            blocks,
        ) {
            return done;
        }
        i += 64;
    }
    if !rep_rest.is_empty() {
        let (r, valid_mask) = mask::pad(rep_rest);
        let (d, _) = mask::pad(def_rest);
        if let Some(done) = scan_separable_chunk::<C, false>(
            tok,
            (&r, &d),
            (i, rep_rest.len(), valid_mask),
            spec,
            limits,
            state,
            blocks,
        ) {
            return done;
        }
    }
    (rep.len(), SeparableScanStop::More)
}

/// Scans linearly separable repetition and definition level costs 64 levels at
/// a time using runtime-dispatched SIMD comparisons, appending completed row
/// ends to `blocks` until `limits.target_ends` is met, the input ends, or a
/// ceiling triggers [`SeparableScanStop::Fallback`].
///
/// Callers must ensure every byte of `def` is at most `spec.max_def`, every
/// byte of `rep` is at most `spec.max_rep`, `by_def[d] >= by_rep[r]` for all
/// paired entries, and running bit totals cannot overflow `u64` across `rep`.
pub fn scan_separable_costs(
    rep: &[u8],
    def: &[u8],
    spec: &SeparableCost<'_>,
    limits: SeparableScanLimits,
    state: &mut SeparableScanState,
    blocks: &mut Vec<RowEndBlock>,
) -> (usize, SeparableScanStop) {
    let total = rep.len().min(def.len());
    if total == 0 {
        return (0, SeparableScanStop::More);
    }
    let need = match limits.target_ends.checked_sub(state.ends_len) {
        Some(n) if n > 0 => n,
        _ => return (0, SeparableScanStop::Fallback),
    };
    let (rep, def) = (&rep[..total], &def[..total]);
    blocks.reserve(total.div_ceil(64).min(need));

    struct Runner<'a, 'b> {
        rep: &'a [u8],
        def: &'a [u8],
        spec: &'a SeparableCost<'b>,
        limits: SeparableScanLimits,
        state: &'a mut SeparableScanState,
        blocks: &'a mut Vec<RowEndBlock>,
    }
    impl KernelRunner for Runner<'_, '_> {
        type Output = (usize, SeparableScanStop);

        #[inline(always)]
        fn run<C: CpuToken>(self, tok: C) -> (usize, SeparableScanStop) {
            scan_separable_costs_impl(
                tok,
                self.rep,
                self.def,
                self.spec,
                self.limits,
                self.state,
                self.blocks,
            )
        }
    }
    crate::dispatch_tiers!(
        Runner {
            rep,
            def,
            spec,
            limits,
            state,
            blocks,
        };
        Avx2FastBmi2,
        Avx2Popcnt,
        Popcnt,
        Baseline
    )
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

    fn bits(b: &BitBuilder) -> Vec<bool> {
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
            let mut out = BitBuilder::new(0);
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
        let mut out = BitBuilder::new(0);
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
            let mut validity = BitBuilder::new(0);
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
        let mut validity = BitBuilder::new(0);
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

    #[test]
    fn list_offsets_one_pass_and_chunk_fast_paths_match_reference() {
        let list = ListLevels {
            slot_def: 1,
            elem_def: 3,
            rep: 1,
        };

        // 1. Zero starts (`start == 0` everywhere) must leave offsets and validity untouched.
        let def_zero_starts = vec![0u8; 200];
        let rep_zero_starts = vec![0u8; 200];
        let mut offs = vec![7i32];
        let mut val = BitBuilder::new(0);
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
            let mut got_val = BitBuilder::new(0);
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
            let mut got_val = BitBuilder::new(0);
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
        let mut got = BitBuilder::new(0);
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

    #[test]
    fn fast_bit_sink_and_specialized_arms_match_reference() {
        let mut rng = StdRng::seed_from_u64(0x5107_B175);
        let prefix_lens: &[usize] = or_miri(&[0, 1, 7, 8, 13, 63, 64, 65], &[0, 7, 63]);
        let lens: &[usize] = or_miri(&[0, 1, 63, 64, 65, 193], &[0, 1, 65]);
        let slot_defs: &[u8] = or_miri(&[0, 1, 2], &[0, 1]);
        let slot_reps: &[u8] = or_miri(&[0, 1, 2], &[0, 1]);
        for &prefix_len in prefix_lens {
            let prefix: Vec<bool> = (0..prefix_len).map(|i| (i * 5 + 1) % 3 == 0).collect();
            for &len in lens {
                let def: Vec<u8> = (0..len).map(|_| rng.random_range(0..=4u8)).collect();
                let rep: Vec<u8> = (0..len).map(|_| rng.random_range(0..=2u8)).collect();
                for &slot_def in slot_defs {
                    for &slot_rep in slot_reps {
                        let levels_to_check = or_miri(
                            vec![0u8, slot_def, slot_def + 1, 4],
                            vec![slot_def, slot_def + 1],
                        );
                        for level in levels_to_check {
                            let levels = SlotLevels {
                                len,
                                def: Some(&def),
                                rep: Some(&rep),
                                slot_def,
                                slot_rep,
                            };
                            let mut got = BitBuilder::new(0);
                            got.append_slice(&prefix);
                            let (slots, set) = slot_bits(&levels, level, &mut got).unwrap();
                            let tail: Vec<bool> = def
                                .iter()
                                .zip(&rep)
                                .filter(|&(&d, &r)| d >= slot_def && r <= slot_rep)
                                .map(|(&d, _)| d >= level)
                                .collect();
                            let mut want = prefix.clone();
                            want.extend_from_slice(&tail);
                            assert_eq!(slots, tail.len());
                            assert_eq!(set, tail.iter().filter(|&&b| b).count());
                            assert_eq!(bits(&got), want);
                        }
                    }
                }
                let list_reps: &[u8] = or_miri(&[0, 1, 2], &[0, 1]);
                for &list_rep in list_reps {
                    for slot_def in [0u8, 1] {
                        let list = ListLevels {
                            slot_def,
                            elem_def: slot_def + 2,
                            rep: list_rep,
                        };
                        let (want_offs, want_tail) = ref_list_offsets(Some(&def), &rep, list, 3);
                        let mut got_offs32 = vec![3i32];
                        let mut got_val32 = BitBuilder::new(0);
                        got_val32.append_slice(&prefix);
                        let c32 = list_offsets(
                            Some(&def),
                            &rep,
                            list,
                            Some(&mut got_val32),
                            &mut got_offs32,
                        )
                        .unwrap();
                        let mut want_val = prefix.clone();
                        want_val.extend_from_slice(&want_tail);
                        assert_eq!(c32, want_tail.len());
                        assert_eq!(got_offs32, want_offs);
                        assert_eq!(bits(&got_val32), want_val);

                        let mut got_offs64 = vec![3i64];
                        let c64 =
                            list_offsets(Some(&def), &rep, list, None, &mut got_offs64).unwrap();
                        assert_eq!(c64, want_tail.len());
                        assert_eq!(
                            got_offs64,
                            want_offs.iter().map(|&o| i64::from(o)).collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
        // Sparse `elem == start` fast path (non-full `start` mask where every slot has 1 element).
        let def: Vec<u8> = (0..130).map(|i| if i % 3 == 0 { 3 } else { 0 }).collect();
        let rep = vec![0u8; 130];
        let list = ListLevels {
            slot_def: 1,
            elem_def: 3,
            rep: 1,
        };
        let (want_offs, want_val) = ref_list_offsets(Some(&def), &rep, list, 0);
        let mut got_offs = vec![0i32];
        let mut got_val = BitBuilder::new(0);
        let count =
            list_offsets(Some(&def), &rep, list, Some(&mut got_val), &mut got_offs).unwrap();
        assert_eq!(count, want_val.len());
        assert_eq!(got_offs, want_offs);
        assert_eq!(bits(&got_val), want_val);
    }

    #[test]
    fn rep_bound_swap_fork_and_short_slice() {
        let rep1 = vec![0u8, 1, 1, 0, 1, 0, 0, 1, 1, 0];
        let rep5 = vec![0u8, 1, 2, 3, 4, 5, 0, 2, 0, 5, 1, 0];
        let mut b1 = Vec::new();
        crate::rle::encode_levels(&rep1, 1, &mut b1).unwrap();
        let mut b5 = Vec::new();
        crate::rle::encode_levels(&rep5, 3, &mut b5).unwrap();

        let mut st1 = RepState::rle_range(&b1, 0..b1.len(), 1).unwrap();
        let mut st5 = RepState::rle_range(&b5, 0..b5.len(), 5).unwrap();
        {
            let mut r1 = st1.bind(&b1);
            let mut r5 = st5.bind(&b5);
            let mut peek = Vec::new();
            r1.fork().decode(3, &mut peek).unwrap();
            assert_eq!(peek, rep1[..3]);

            std::mem::swap(&mut r1, &mut r5);
            // r1 now borrows st5 (max_rep=5), r5 borrows st1 (max_rep=1)
            let s5 = r1.skip_rows(1, rep5.len()).unwrap();
            assert_eq!(s5.levels, 6);
            assert_eq!(s5.rows, 1);
            let s1 = r5.skip_rows(1, rep1.len()).unwrap();
            assert_eq!(s1.levels, 3);
            assert_eq!(s1.rows, 1);
        }
        let mut tail1 = Vec::new();
        st1.bind(&b1).decode(rep1.len() - 3, &mut tail1).unwrap();
        assert_eq!(tail1, rep1[3..]);
        let mut tail5 = Vec::new();
        st5.bind(&b5).decode(rep5.len() - 6, &mut tail5).unwrap();
        assert_eq!(tail5, rep5[6..]);

        let mut short_st = RepState::rle_range(&b5, 0..b5.len(), 5).unwrap();
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = short_st.bind(&b5[..b5.len() - 1]);
            }))
            .is_err()
        );
    }
}
