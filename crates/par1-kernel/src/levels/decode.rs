//! Decoders of definition and repetition levels: to `u8` levels, to validity
//! bitmaps, and to counts, under the [decoding contract](crate#decoding-contract).
//!
//! Levels are RLE / bit-packing hybrid encoded (with a 4-byte length prefix in Data
//! Page v1, without in v2), or in the deprecated `BIT_PACKED` encoding of v1 pages:
//! `ceil(num_values * bit_width / 8)` bytes of values packed from the most
//! significant bit of each byte down, without prefix.
//!
//! A run of 5 bytes stands for up to `2^31 - 1` levels, and a maximum level of 0
//! for any number, so callers bound the counts they ask for by their batch size.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::bit::UnalignedBitChunk;
use par1_ir::bitmap::BitBuilder;

use crate::bitpack::{low_bits, packed_len, read_u64_le, unpack_into};
use crate::buffers::{as_uninit, reserve};
use crate::levels::{level_bit_width, mask};
use crate::rle::{BitRuns, HybridDecoder, Run, split_length_prefixed};

/// Levels unpacked at a time to compute validity or counts.
const BLOCK: usize = 64;

/// Decoder of the definition or repetition levels of a page.
///
/// With a maximum level of 0 there are no level bytes: every level is 0, as many as
/// asked for. The caller bounds the counts it asks for by its batch size.
#[derive(Debug, Clone)]
pub struct LevelDecoder<'a> {
    inner: Inner<'a>,
    max_level: u8,
}

#[derive(Debug, Clone)]
enum Inner<'a> {
    Zero,
    Hybrid(HybridDecoder<'a>),
    /// `left` values of `bit_width` bits, packed MSB-first, from value `pos` of
    /// `data`, which holds all their bits.
    BitPacked {
        data: &'a [u8],
        bit_width: u8,
        pos: usize,
        left: usize,
    },
}

/// Consecutive levels as validity, set at the levels at the maximum.
enum Piece<'a> {
    /// `len` levels, all at the maximum or none.
    Const(bool, usize),
    /// The low `k` bits of a word.
    Word(u64, usize),
    /// The bits `offset..offset + len` of a bitmap: levels of 1 bit as they
    /// are. The bitmap may go on past them, as the stream does.
    Bits(&'a [u8], usize, usize),
}

fn level_error(level: u32, max: u8) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "level {level} exceeds the maximum level {max}"
    ))
}

fn eof(n: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!("levels end before {n} more levels"))
}

impl<'a> LevelDecoder<'a> {
    /// A decoder of levels up to `max_level` RLE / bit-packing hybrid encoded in
    /// `data`, without length prefix: a Data Page v2 level block.
    pub fn rle(data: &'a [u8], max_level: u8) -> Result<Self> {
        let inner = match max_level {
            0 => Inner::Zero,
            _ => Inner::Hybrid(HybridDecoder::new(data, level_bit_width(max_level))?),
        };

        Ok(Self { inner, max_level })
    }

    /// A decoder of `num_values` levels up to `max_level` in the deprecated
    /// `BIT_PACKED` encoding at the start of `data`. Bytes after them are ignored.
    pub fn bit_packed(data: &'a [u8], max_level: u8, num_values: usize) -> Result<Self> {
        let bit_width = level_bit_width(max_level);
        let len = packed_len(num_values, bit_width).filter(|&len| len <= data.len());
        let Some(data) = len.and_then(|len| data.get(..len)) else {
            return Err(ParquetError::eof_fmt(format_args!(
                "{num_values} bit-packed levels of {bit_width} bits overrun {} bytes",
                data.len()
            )));
        };

        let inner = match max_level {
            0 => Inner::Zero,
            _ => Inner::BitPacked {
                data,
                bit_width,
                pos: 0,
                left: num_values,
            },
        };

        Ok(Self { inner, max_level })
    }

    /// A decoder of the `num_values` levels up to `max_level` at the start of the
    /// data `data` of a Data Page v1, in `encoding` (`RLE` or `BIT_PACKED`), and the
    /// bytes after them. With a maximum level of 0 the page holds no levels.
    #[expect(deprecated, reason = "BIT_PACKED levels are still read")]
    pub fn v1(
        encoding: Encoding,
        data: &'a [u8],
        max_level: u8,
        num_values: usize,
    ) -> Result<(Self, &'a [u8])> {
        if max_level == 0 {
            return Ok((Self::rle(&[], 0)?, data));
        }

        match encoding {
            Encoding::RLE => {
                let (block, rest) = split_length_prefixed(data, "levels")?;
                Ok((Self::rle(block, max_level)?, rest))
            }
            Encoding::BIT_PACKED => {
                let decoder = Self::bit_packed(data, max_level, num_values)?;
                let len = match &decoder.inner {
                    Inner::BitPacked { data, .. } => data.len(),
                    _ => 0,
                };
                Ok((decoder, data.get(len..).unwrap_or_default()))
            }
            _ => Err(ParquetError::general_fmt(format_args!(
                "invalid level encoding {encoding}"
            ))),
        }
    }

    /// Maximum level value accepted by this decoder.
    pub fn max_level(&self) -> u8 {
        self.max_level
    }

    /// Writes the next `dst.len()` levels to `dst`; on success every element of
    /// `dst` is written.
    fn levels_to(&mut self, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        let max_level = self.max_level;
        let top = match &mut self.inner {
            Inner::Zero => {
                dst.fill(MaybeUninit::new(0));
                0
            }
            Inner::Hybrid(decoder) => {
                if u32::from(max_level) == (1u32 << decoder.bit_width()) - 1 {
                    decoder.decode_to::<u8, false>(dst)?;
                    0
                } else {
                    decoder.decode_to::<u8, true>(dst)?
                }
            }
            Inner::BitPacked {
                data,
                bit_width,
                pos,
                left,
            } => {
                if dst.len() > *left {
                    return Err(eof(dst.len()));
                }

                let top = unpack_msb(data, *bit_width, *pos, dst);
                *pos += dst.len();
                *left -= dst.len();
                top.into()
            }
        };

        if top > u32::from(max_level) {
            return Err(level_error(top, max_level));
        }

        Ok(())
    }

    /// Appends the next `n` levels to `out`; fails if fewer levels remain, or a
    /// level exceeds the maximum.
    pub fn decode(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        reserve(out, n)?;
        let len = out.len();
        self.levels_to(&mut out.spare_capacity_mut()[..n])?;
        // SAFETY: `levels_to` succeeded, so it wrote the `n` elements after
        // the first `len`
        unsafe { out.set_len(len + n) };
        Ok(())
    }

    /// Skips the next `n` levels.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        match &mut self.inner {
            Inner::Zero => Ok(()),
            Inner::Hybrid(decoder) => decoder.skip(n),
            Inner::BitPacked { pos, left, .. } => {
                if n > *left {
                    return Err(eof(n));
                }

                *pos += n;
                *left -= n;
                Ok(())
            }
        }
    }

    /// Consumes the next `n` levels, handing them to `f` as validity in order.
    fn for_each_piece(&mut self, n: usize, mut f: impl FnMut(Piece<'_>)) -> Result<()> {
        let max = self.max_level;
        let mut block = [0u8; BLOCK];
        if matches!(self.inner, Inner::BitPacked { .. }) {
            let mut left = n;
            while left > 0 {
                let k = left.min(BLOCK);
                // SAFETY: `levels_to` writes only initialized values
                self.levels_to(unsafe { as_uninit(&mut block[..k]) })?;
                f(Piece::Word(validity_word(&block, k, max), k));
                left -= k;
            }

            return Ok(());
        }

        let Inner::Hybrid(decoder) = &mut self.inner else {
            f(Piece::Const(true, n));
            return Ok(());
        };

        let bit_width = decoder.bit_width();
        let mut left = n;
        while left > 0 {
            let Some(run) = decoder.next_run(left)? else {
                return Err(eof(left));
            };

            match run {
                Run::Rle { value, len } => {
                    if value > u32::from(max) {
                        return Err(level_error(value, max));
                    }

                    f(Piece::Const(value == u32::from(max), len));
                }
                // Levels of 1 bit cannot exceed the maximum of 1
                Run::BitPacked { data, offset, len } if bit_width == 1 => {
                    f(Piece::Bits(data.stream(), offset, len));
                }
                Run::BitPacked { data, offset, len } => {
                    let bytes = data.data();
                    let mut done = 0;
                    while done < len {
                        let k = (len - done).min(BLOCK);
                        let levels = &mut block[..k];
                        let top = unpack_into::<u8, true>(bit_width, bytes, offset + done, levels);
                        if top > u32::from(max) {
                            return Err(level_error(top, max));
                        }

                        f(Piece::Word(validity_word(&block, k, max), k));
                        done += k;
                    }
                }
            }

            left -= run.len();
        }

        Ok(())
    }

    /// Consumes the next `n` levels and returns how many equal the maximum level:
    /// for definition levels, the number of values they hold.
    pub fn count_max(&mut self, n: usize) -> Result<usize> {
        let max = self.max_level;
        if let Inner::Hybrid(decoder) = &mut self.inner {
            let bw = decoder.bit_width();
            if bw == 1 && max == 1 {
                return count_max_bw1(decoder, max, n);
            }
            if bw == 2 && (1..=3).contains(&max) {
                return count_max_bw2(decoder, max, n);
            }
            if bw == 3 && (4..=7).contains(&max) {
                return count_max_bw3(decoder, max, n);
            }
        }
        let mut count = 0;
        self.for_each_piece(n, |piece| {
            count += match piece {
                Piece::Const(valid, len) => usize::from(valid) * len,
                Piece::Word(word, _) => word.count_ones() as usize,
                Piece::Bits(data, offset, len) => {
                    UnalignedBitChunk::new(data, offset, len).count_ones()
                }
            };
        })?;

        Ok(count)
    }

    /// Appends the validity of the next `n` levels to `out`, set where a level
    /// equals the maximum level, and returns the number of unset bits: for the
    /// definition levels of a flat nullable column, its null count.
    ///
    /// Bit-packed runs of 1-bit levels are copied as they are.
    pub fn decode_validity(&mut self, n: usize, out: &mut BitBuilder) -> Result<usize> {
        out.try_append_with(n, |dst, start| {
            let valid = match &mut self.inner {
                // Levels of 1 bit (a maximum of 1) are their validity.
                Inner::Hybrid(decoder) if decoder.bit_width() == 1 => {
                    validity_bits(decoder, n, dst, start)?
                }
                _ => {
                    let mut to = ValidityOut::new(dst, start);
                    self.for_each_piece(n, |piece| to.piece(piece))?;
                    to.finish()
                }
            };
            Ok(n - valid)
        })
    }

    /// Consumes the levels at the maximum level that come next in RLE runs, at most
    /// `limit`, and returns their number: `limit` means that the next `limit`
    /// levels are all at the maximum, such as a page without nulls, and the caller
    /// needs no validity for them.
    ///
    /// Costs a few operations per run, and never unpacks; levels at the maximum in
    /// bit-packed runs are not counted.
    pub fn skip_max_runs(&mut self, limit: usize) -> Result<usize> {
        let decoder = match &mut self.inner {
            Inner::Zero => return Ok(limit),
            Inner::Hybrid(decoder) => decoder,
            Inner::BitPacked { .. } => return Ok(0),
        };

        let mut done = 0;
        while done < limit {
            match decoder.peek_rle()? {
                Some((value, len)) if value == u32::from(self.max_level) => {
                    let k = len.min(limit - done);
                    decoder.skip(k)?;
                    done += k;
                }
                _ => break,
            }
        }

        Ok(done)
    }
}

/// Writes the next `n` levels of `decoder`, of 1 bit, to the bits of `out`
/// from bit `start` on, as they are, and returns how many are set.
///
/// The loop of [`LevelDecoder::decode_validity`] for the levels of a flat
/// nullable column, with the writer in registers.
fn validity_bits(
    decoder: &mut HybridDecoder<'_>,
    n: usize,
    out: &mut [u8],
    start: usize,
) -> Result<usize> {
    let mut to = ValidityOut::new(out, start);
    decoder.for_each_bit_run(n, &mut to)?;
    Ok(to.finish())
}

/// The validity that [`LevelDecoder::decode_validity`] writes, from runs of
/// 1-bit levels or from pieces, and the number of its set bits.
struct ValidityOut<'s> {
    sink: BitSink<'s>,
    valid: usize,
}

impl<'s> ValidityOut<'s> {
    /// The writer of the bits of `out` from bit `start` on.
    fn new(out: &'s mut [u8], start: usize) -> Self {
        Self {
            sink: BitSink::new(out, start),
            valid: 0,
        }
    }

    #[inline(always)]
    fn piece(&mut self, piece: Piece<'_>) {
        match piece {
            Piece::Const(value, len) => self.fill(value, len),
            Piece::Word(word, k) => {
                self.sink.push(word, k);
                self.valid += word.count_ones() as usize;
            }
            Piece::Bits(data, offset, len) => self.bits(data, offset, len),
        }
    }

    /// Writes the bits not written yet, and returns the number of set bits.
    fn finish(self) -> usize {
        self.sink.finish();
        self.valid
    }
}

impl BitRuns for ValidityOut<'_> {
    #[inline(always)]
    fn fill(&mut self, value: bool, len: usize) {
        self.sink.fill(value, len);
        self.valid += usize::from(value) * len;
    }

    #[inline(always)]
    fn bits(&mut self, data: &[u8], offset: usize, len: usize) {
        self.valid += self.sink.copy(data, offset, len);
    }
}

/// A writer of bits into a bitmap from a bit position on, a word at a time:
/// the bits pushed are gathered in a word, written whole once it fills.
pub(super) struct BitSink<'a> {
    out: &'a mut [u8],
    /// The byte of `out` where `acc` goes.
    byte: usize,
    /// The bits from `byte` on not written yet, `bits` of them.
    acc: u64,
    bits: usize,
}

impl<'a> BitSink<'a> {
    /// The writer of the bits of `out` from bit `start` on, which keeps those
    /// before it. The caller pushes no bit past the end of `out` (checked in
    /// debug builds; a release build drops such bits).
    pub(super) fn new(out: &'a mut [u8], start: usize) -> Self {
        let (byte, bits) = (start / 8, start % 8);
        let acc = out
            .get(byte)
            .map_or(0, |&b| u64::from(b) & low_bits(bits as u32));
        Self {
            out,
            byte,
            acc,
            bits,
        }
    }

    /// Appends the low `k` (at most 64) bits of `word`, which has no bits at
    /// or above `k`.
    #[inline(always)]
    pub(super) fn push(&mut self, word: u64, k: usize) {
        debug_assert!(k <= 64 && (k == 64 || word >> k == 0));
        let total = self.bits + k;
        debug_assert!(
            self.byte + total.div_ceil(8) <= self.out.len(),
            "bits pushed past the end of the bitmap"
        );
        self.acc |= word << self.bits;
        if total < 64 {
            self.bits = total;
            return;
        }
        if let Some(dst) = self.out.get_mut(self.byte..self.byte + 8) {
            dst.copy_from_slice(&self.acc.to_le_bytes());
        }
        self.byte += 8;
        self.acc = match self.bits {
            0 => 0,
            b => word >> (64 - b),
        };
        self.bits = total - 64;
    }

    /// Appends `len` bits of `value`.
    #[inline(always)]
    fn fill(&mut self, value: bool, len: usize) {
        let word = if value { u64::MAX } else { 0 };
        let mut left = len;
        while left >= 64 {
            self.push(word, 64);
            left -= 64;
        }
        if left > 0 {
            self.push(word & low_bits(left as u32), left);
        }
    }

    /// Appends the bits `offset..offset + len` of `data`, which may hold
    /// more bytes after them, and returns how many are set.
    #[inline(always)]
    fn copy(&mut self, data: &[u8], offset: usize, len: usize) -> usize {
        // 56 bits at a time from where they start a byte, so that a word read
        // from that byte holds them
        let (mut at, mut left, mut set) = (offset, len, 0);
        while left > 0 {
            let k = left.min(56);
            let word = (read_u64_le(data, at / 8) >> (at % 8)) & low_bits(k as u32);
            self.push(word, k);
            set += word.count_ones() as usize;
            (at, left) = (at + k, left - k);
        }
        set
    }

    /// Writes the bits not written yet.
    pub(super) fn finish(self) {
        let bytes = self.bits.div_ceil(8);
        if let Some(dst) = self.out.get_mut(self.byte..self.byte + bytes) {
            dst.copy_from_slice(&self.acc.to_le_bytes()[..bytes]);
        }
    }
}

/// Writes the `BIT_PACKED` levels of `bit_width` (1 to 8) bits from level `pos` of
/// `data` to every element of `dst`, and returns their maximum. Levels past the end
/// of `data` read as zeros.
fn unpack_msb(data: &[u8], bit_width: u8, pos: usize, dst: &mut [MaybeUninit<u8>]) -> u8 {
    let w = usize::from(bit_width.clamp(1, 8));
    let mask = low_bits(w as u32) as u16;
    let byte = |k: usize| data.get(k).copied().unwrap_or(0);
    let mut max = 0;
    for (i, l) in dst.iter_mut().enumerate() {
        let bit = pos.saturating_add(i).saturating_mul(w);
        let window = u16::from_be_bytes([byte(bit / 8), byte(bit / 8 + 1)]);
        let v = ((window >> (16 - bit % 8 - w)) & mask) as u8;
        l.write(v);
        max = max.max(v);
    }

    max
}

/// The bits of the first `k` (at most 64) levels of `block` equal to `max`.
#[inline]
fn validity_word(block: &[u8; BLOCK], k: usize, max: u8) -> u64 {
    mask::eq(block, max) & low_bits(k as u32)
}

/// Direct safe SWAR + `POPCNT` `count_max` for `bit_width == 2` (`max` in `1..=3`),
/// validating `<= max` and counting `== max` 32 levels at a time without
/// unpacking to `[u8; 64]`.
#[inline(always)]
fn count_max_bw2_impl(decoder: &mut HybridDecoder<'_>, max: u8, n: usize) -> Result<usize> {
    const EVEN_BITS: u64 = 0x5555_5555_5555_5555;
    let mut left = n;
    let mut count = 0usize;
    while left > 0 {
        let Some(run) = decoder.next_run(left)? else {
            return Err(eof(left));
        };
        match run {
            Run::Rle { value, len } => {
                if value > u32::from(max) {
                    return Err(level_error(value, max));
                }
                if value == u32::from(max) {
                    count += len;
                }
            }
            Run::BitPacked { data, offset, len } => {
                let bytes = data.data();
                let mut done = 0usize;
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
                    let lo = word & valid_even;
                    let hi = (word >> 1) & valid_even;
                    match max {
                        3 => {
                            count += (lo & hi).count_ones() as usize;
                        }
                        2 => {
                            if (lo & hi) != 0 {
                                return Err(level_error(3, 2));
                            }
                            count += hi.count_ones() as usize;
                        }
                        1 => {
                            if hi != 0 {
                                let bad = if (lo & hi) != 0 { 3 } else { 2 };
                                return Err(level_error(bad, 1));
                            }
                            count += lo.count_ones() as usize;
                        }
                        _ => unreachable!("max is 1..=3"),
                    }
                    done += take;
                    bit_pos += take * 2;
                }
            }
        }
        left -= run.len();
    }
    Ok(count)
}

#[inline(always)]
fn dispatch_count_max<'b>(
    decoder: &mut HybridDecoder<'b>,
    max: u8,
    n: usize,
    f: impl FnOnce(&mut HybridDecoder<'b>, u8, usize) -> Result<usize>,
) -> Result<usize> {
    struct Runner<'a, 'b, F> {
        decoder: &'a mut HybridDecoder<'b>,
        max: u8,
        n: usize,
        f: F,
    }
    impl<'b, F: FnOnce(&mut HybridDecoder<'b>, u8, usize) -> Result<usize>>
        crate::dispatch::KernelRunner for Runner<'_, 'b, F>
    {
        type Output = Result<usize>;

        #[inline(always)]
        fn run<C: crate::dispatch::CpuToken>(self, _token: C) -> Result<usize> {
            (self.f)(self.decoder, self.max, self.n)
        }
    }
    crate::dispatch_tiers!(
        Runner { decoder, max, n, f };
        when cfg!(not(miri)) => Popcnt,
        Baseline
    )
}

/// Direct `POPCNT`-dispatched `count_max` for `bit_width == 1` (`max == 1`),
/// scanning 64-bit little-endian words without constructing `UnalignedBitChunk`.
#[inline(always)]
fn count_max_bw1_impl(decoder: &mut HybridDecoder<'_>, _max: u8, n: usize) -> Result<usize> {
    let mut left = n;
    let mut count = 0usize;
    while left > 0 {
        let Some(run) = decoder.next_run(left)? else {
            return Err(eof(left));
        };
        match run {
            Run::Rle { value, len } => {
                if value > 1 {
                    return Err(level_error(value, 1));
                }
                if value == 1 {
                    count += len;
                }
            }
            Run::BitPacked { data, offset, len } => {
                let bytes = data.stream();
                let mut done = 0usize;
                let mut bit_pos = offset;
                let lead_shift = bit_pos & 7;
                if lead_shift != 0 && done < len {
                    let byte_idx = bit_pos >> 3;
                    let take = len.min(64 - lead_shift);
                    let raw = if byte_idx + 8 <= bytes.len() {
                        u64::from_le_bytes(
                            bytes[byte_idx..byte_idx + 8]
                                .try_into()
                                .expect("8 bytes in bounds"),
                        )
                    } else {
                        read_u64_le(bytes, byte_idx)
                    };
                    let word = (raw >> lead_shift) & low_bits(take as u32);
                    count += word.count_ones() as usize;
                    done += take;
                    bit_pos += take;
                }
                let rem = len - done;
                let full_bytes = (rem / 64) * 8;
                let byte_idx = bit_pos >> 3;
                if full_bytes > 0 && byte_idx + full_bytes <= bytes.len() {
                    let (chunks, _) = bytes[byte_idx..byte_idx + full_bytes].as_chunks::<8>();
                    for chunk in chunks {
                        count += u64::from_le_bytes(*chunk).count_ones() as usize;
                    }
                    done += full_bytes * 8;
                    bit_pos += full_bytes * 8;
                }
                while done < len {
                    let byte_idx = bit_pos >> 3;
                    let take = (len - done).min(64);
                    let raw = if byte_idx + 8 <= bytes.len() {
                        u64::from_le_bytes(
                            bytes[byte_idx..byte_idx + 8]
                                .try_into()
                                .expect("8 bytes in bounds"),
                        )
                    } else {
                        read_u64_le(bytes, byte_idx)
                    };
                    let word = raw & low_bits(take as u32);
                    count += word.count_ones() as usize;
                    done += take;
                    bit_pos += take;
                }
            }
        }
        left -= run.len();
    }
    Ok(count)
}

fn count_max_bw1(decoder: &mut HybridDecoder<'_>, max: u8, n: usize) -> Result<usize> {
    dispatch_count_max(decoder, max, n, count_max_bw1_impl)
}

fn count_max_bw2(decoder: &mut HybridDecoder<'_>, max: u8, n: usize) -> Result<usize> {
    dispatch_count_max(decoder, max, n, count_max_bw2_impl)
}

/// Direct safe SWAR + `POPCNT` `count_max` for `bit_width == 3` (`max` in `4..=7`),
/// validating `<= max` and counting `== max` 16 levels (48 bits) at a time
/// without unpacking to `[u8; 64]`.
#[inline(always)]
fn count_max_bw3_impl(decoder: &mut HybridDecoder<'_>, max: u8, n: usize) -> Result<usize> {
    // Low bit of each of the 16 3-bit lanes in bits `0..48` (`0, 3, 6, ..., 45`).
    const LANE0: u64 = 0x0000_2492_4924_9249;
    let mut left = n;
    let mut count = 0usize;
    while left > 0 {
        let Some(run) = decoder.next_run(left)? else {
            return Err(eof(left));
        };
        match run {
            Run::Rle { value, len } => {
                if value > u32::from(max) {
                    return Err(level_error(value, max));
                }
                if value == u32::from(max) {
                    count += len;
                }
            }
            Run::BitPacked { data, offset, len } => {
                let bytes = data.data();
                let mut done = 0usize;
                let mut bit_pos = offset * 3;
                while done < len {
                    let byte_idx = bit_pos / 8;
                    let bit_shift = bit_pos % 8;
                    // `bit_shift <= 7`, so `bit_shift + 48 <= 55 <= 64`: one
                    // `u64` load always covers all 16 full 3-bit lanes.
                    let take = (len - done).min(16);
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
                    let lane_mask = if take == 16 {
                        LANE0
                    } else {
                        LANE0 & ((1u64 << (3 * take)) - 1)
                    };
                    let b0 = word & lane_mask;
                    let b1 = (word >> 1) & lane_mask;
                    let b2 = (word >> 2) & lane_mask;
                    match max {
                        7 => {
                            count += (b2 & b1 & b0).count_ones() as usize;
                        }
                        6 => {
                            if (b2 & b1 & b0) != 0 {
                                return Err(level_error(7, 6));
                            }
                            count += (b2 & b1).count_ones() as usize;
                        }
                        5 => {
                            if (b2 & b1) != 0 {
                                let bad = if (b2 & b1 & b0) != 0 { 7 } else { 6 };
                                return Err(level_error(bad, 5));
                            }
                            count += (b2 & b0).count_ones() as usize;
                        }
                        4 => {
                            if (b2 & (b1 | b0)) != 0 {
                                let bad = if (b2 & b1 & b0) != 0 {
                                    7
                                } else if (b2 & b1) != 0 {
                                    6
                                } else {
                                    5
                                };
                                return Err(level_error(bad, 4));
                            }
                            count += b2.count_ones() as usize;
                        }
                        _ => unreachable!("max is 4..=7"),
                    }
                    done += take;
                    bit_pos += take * 3;
                }
            }
        }
        left -= run.len();
    }
    Ok(count)
}

fn count_max_bw3(decoder: &mut HybridDecoder<'_>, max: u8, n: usize) -> Result<usize> {
    dispatch_count_max(decoder, max, n, count_max_bw3_impl)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::levels::{DefLevelEncoder, NestedLevelEncoder, count_eq};
    use crate::rle::encode_levels;
    use crate::test_sizes::{StdRng, lengths, or_miri};
    use rand::prelude::*;

    fn gen_levels(rng: &mut StdRng, n: usize, max: u8) -> Vec<u8> {
        let mut v = Vec::with_capacity(n);
        let kind = rng.random_range(0..4);
        while v.len() < n {
            let rem = n - v.len();
            let len = rng.random_range(1..120).min(rem);
            match kind {
                0 => v.extend((0..len).map(|_| rng.random_range(0..=max))),
                1 => v.extend(std::iter::repeat_n(rng.random_range(0..=max), len)),
                2 => v.extend((0..len).map(|i| if i % 2 == 0 { 0 } else { max })),
                _ if rng.random_bool(0.5) => v.extend(std::iter::repeat_n(max, len)),
                _ => v.extend((0..len).map(|_| rng.random_range(0..=max))),
            }
        }

        v
    }

    /// The `BIT_PACKED` encoding of `levels`, MSB first.
    fn bit_packed(levels: &[u8], bit_width: u8) -> Vec<u8> {
        let w = bit_width as usize;
        let mut out = vec![0u8; (levels.len() * w).div_ceil(8)];
        for (i, &l) in levels.iter().enumerate() {
            for b in 0..w {
                let bit = (l >> (w - 1 - b)) & 1;
                let pos = i * w + b;
                out[pos / 8] |= bit << (7 - pos % 8);
            }
        }

        out
    }

    /// Exercises every method of a decoder of `levels` at random split points.
    fn check_decoder(rng: &mut StdRng, mut dec: LevelDecoder<'_>, levels: &[u8]) {
        let max = dec.max_level();
        let n = levels.len();
        let mut pos = 0;
        while pos < n {
            let k = match rng.random_range(0..3) {
                0 => rng.random_range(1..10),
                1 => rng.random_range(1..100),
                _ => rng.random_range(1..1000),
            }
            .min(n - pos);
            let expected = &levels[pos..pos + k];

            match rng.random_range(0..5) {
                0 => {
                    let mut out = vec![1];
                    dec.decode(k, &mut out).unwrap();
                    assert_eq!(out[1..], *expected);
                }
                1 => dec.skip(k).unwrap(),
                2 => assert_eq!(dec.count_max(k).unwrap(), count_eq(expected, max)),
                3 => {
                    let mut out = BitBuilder::new(0);
                    let lead = rng.random_range(0..9);
                    out.append_n(lead, true);
                    let nulls = dec.decode_validity(k, &mut out).unwrap();
                    assert_eq!(nulls, k - count_eq(expected, max));
                    let bits = out;
                    assert!(
                        bits.iter()
                            .skip(lead)
                            .eq(expected.iter().map(|&l| l == max))
                    );
                }
                _ => {
                    let skipped = dec.skip_max_runs(k).unwrap();
                    assert!(expected[..skipped].iter().all(|&l| l == max));
                    assert!(
                        skipped == k || matches!(dec.inner, Inner::BitPacked { .. }) || {
                            // Stopped at a level not at the maximum or a bit-packed run
                            let mut probe = dec.clone();
                            probe.peek_not_max_rle()
                        }
                    );
                    pos += skipped;
                    continue;
                }
            }

            pos += k;
        }
    }

    impl LevelDecoder<'_> {
        /// Whether the next level is not in an RLE run at the maximum.
        fn peek_not_max_rle(&mut self) -> bool {
            match &mut self.inner {
                Inner::Hybrid(d) => d
                    .peek_rle()
                    .unwrap()
                    .is_none_or(|(v, _)| v != u32::from(self.max_level)),
                _ => false,
            }
        }
    }

    #[test]
    fn rle_levels_round_trip() {
        let mut rng = StdRng::seed_from_u64(1);
        for max in [1u8, 2, 3, 4, 7, 8, 15, 16, 100, 127, 128, 255] {
            let long = or_miri(vec![63, 64, 65, 511, 512, 513, 3000], vec![65]);
            for n in lengths(0..=20).into_iter().chain(long) {
                let levels = gen_levels(&mut rng, n, max);
                let mut block = Vec::new();
                encode_levels(&levels, level_bit_width(max), &mut block).unwrap();
                check_decoder(&mut rng, LevelDecoder::rle(&block, max).unwrap(), &levels);

                // Through the v1 framing, with value bytes after it
                let mut page = (block.len() as u32).to_le_bytes().to_vec();
                page.extend_from_slice(&block);
                page.extend_from_slice(b"values");
                let (dec, rest) = LevelDecoder::v1(Encoding::RLE, &page, max, n).unwrap();
                assert_eq!(rest, b"values");
                check_decoder(&mut rng, dec, &levels);
            }
        }
    }

    #[test]
    #[expect(deprecated, reason = "BIT_PACKED levels are still read")]
    fn bit_packed_levels() {
        // The example of the specification: 0 through 7 at bit width 3
        let data = [0b0000_0101, 0b0011_1001, 0b0111_0111];
        let mut out = Vec::new();
        LevelDecoder::bit_packed(&data, 7, 8)
            .unwrap()
            .decode(8, &mut out)
            .unwrap();
        assert_eq!(out, [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(bit_packed(&out, 3), data);

        let mut rng = StdRng::seed_from_u64(2);
        for max in [1u8, 2, 3, 5, 7, 8, 100, 255] {
            for n in or_miri(
                vec![0, 1, 7, 8, 9, 63, 64, 65, 200, 1000],
                vec![0, 1, 7, 8, 9, 63, 64, 65, 200],
            ) {
                let levels = gen_levels(&mut rng, n, max);
                let mut page = bit_packed(&levels, level_bit_width(max));
                check_decoder(
                    &mut rng,
                    LevelDecoder::bit_packed(&page, max, n).unwrap(),
                    &levels,
                );

                page.extend_from_slice(b"values");
                let (dec, rest) = LevelDecoder::v1(Encoding::BIT_PACKED, &page, max, n).unwrap();
                assert_eq!(rest, b"values");
                check_decoder(&mut rng, dec, &levels);

                let short = &page[..packed_len(n, level_bit_width(max)).unwrap()];
                if !short.is_empty() {
                    assert!(LevelDecoder::bit_packed(&short[..short.len() - 1], max, n).is_err());
                }
                let mut dec = LevelDecoder::bit_packed(short, max, n).unwrap();
                assert!(dec.skip(n + 1).is_err());
                assert!(dec.decode(n + 1, &mut Vec::new()).is_err());
            }
        }

        // Levels above the maximum
        let data = bit_packed(&[3, 0, 1], 2);
        assert!(
            LevelDecoder::bit_packed(&data, 2, 3)
                .unwrap()
                .decode(3, &mut Vec::new())
                .is_err()
        );
        assert!(
            LevelDecoder::bit_packed(&data, 2, 3)
                .unwrap()
                .count_max(3)
                .is_err()
        );
        assert!(
            LevelDecoder::bit_packed(&data, 2, 3)
                .unwrap()
                .decode_validity(3, &mut BitBuilder::new(0))
                .is_err()
        );
        assert!(LevelDecoder::bit_packed(&[], 1, usize::MAX).is_err());
    }

    /// The bytes parquet-mr 1.15.2 writes for `BIT_PACKED` levels.
    #[test]
    #[expect(deprecated, reason = "BIT_PACKED levels are still read")]
    fn parquet_mr_bit_packed_levels() {
        let cases: [(&[u8], u8, &[u8]); 2] = [
            (
                &[0, 1, 2, 3, 4, 5, 6, 7],
                7,
                &[0b0000_0101, 0b0011_1001, 0b0111_0111],
            ),
            (&[1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0], 1, &[0x80, 0xC0]),
        ];
        for (levels, max, bytes) in cases {
            assert_eq!(bit_packed(levels, level_bit_width(max)), bytes);
            let n = levels.len();
            let mut page = bytes.to_vec();
            page.push(0xAB);
            let (mut dec, rest) = LevelDecoder::v1(Encoding::BIT_PACKED, &page, max, n).unwrap();
            assert_eq!(rest, [0xAB]);
            let mut out = Vec::new();
            dec.clone().decode(n, &mut out).unwrap();
            assert_eq!(out, levels);
            let mut validity = BitBuilder::new(0);
            let nulls = dec.clone().decode_validity(n, &mut validity).unwrap();
            assert_eq!(nulls, n - count_eq(levels, max));
            assert!(validity.iter().eq(levels.iter().map(|&l| l == max)));
            assert_eq!(dec.count_max(n).unwrap(), count_eq(levels, max));
        }
    }

    /// Contract A: on every error the outputs are as they were, and no count
    /// panics.
    #[test]
    fn errors_leave_outputs_unchanged() {
        let mut block = Vec::new();
        encode_levels(&[0, 1, 2, 3, 0, 1, 2, 0, 0, 1, 2, 2], 2, &mut block).unwrap();
        let bad = bit_packed(&[1, 0, 3, 2, 1], 2);
        let decoders = [
            LevelDecoder::rle(&block, 2).unwrap(),
            LevelDecoder::rle(&block, 3).unwrap(),
            LevelDecoder::bit_packed(&bad, 2, 5).unwrap(),
            LevelDecoder::bit_packed(&bad, 3, 5).unwrap(),
            LevelDecoder::rle(&[], 0).unwrap(),
            LevelDecoder::rle(&[0b11, 0b1010_1010], 1).unwrap(),
        ];
        for dec in decoders {
            for n in [5, 12, 17, 1000, usize::MAX / 2, usize::MAX] {
                let mut out = vec![7u8, 7];
                if dec.clone().decode(n, &mut out).is_err() {
                    assert_eq!(out, [7, 7]);
                }
                let mut bits = BitBuilder::new(0);
                bits.append_slice(&[true, false, true]);
                // Bits in 2^60 bytes
                let huge_fails = crate::buffers::HUGE_RESERVATIONS_FAIL || n != usize::MAX / 2;
                if huge_fails && dec.clone().decode_validity(n, &mut bits).is_err() {
                    assert_eq!(bits.len(), 3);
                    assert_eq!(bits.as_slice(), [0b101]);
                }
                let _ = dec.clone().count_max(n);
                let _ = dec.clone().skip(n);
                let _ = dec.clone().skip_max_runs(n);
            }
        }

        // The level 3 of the maximum 2 fails at any count that reaches it
        let dec = LevelDecoder::rle(&block, 2).unwrap();
        let mut out = vec![7u8];
        assert!(dec.clone().decode(4, &mut out).is_err());
        assert_eq!(out, [7]);
        dec.clone().decode(3, &mut out).unwrap();
        assert_eq!(out, [7, 0, 1, 2]);
        let mut out = vec![7u8];
        assert!(
            LevelDecoder::bit_packed(&bad, 2, 5)
                .unwrap()
                .decode(3, &mut out)
                .is_err()
        );
        assert_eq!(out, [7]);
        assert!(
            LevelDecoder::rle(&[], 0)
                .unwrap()
                .decode(usize::MAX, &mut out)
                .is_err()
        );
        assert_eq!(
            LevelDecoder::rle(&[], 0)
                .unwrap()
                .count_max(usize::MAX)
                .unwrap(),
            usize::MAX
        );
    }

    #[test]
    fn def_level_encoder_round_trip() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut enc = DefLevelEncoder::default();
        for _ in 0..or_miri(300, 8) {
            let n = rng.random_range(0..or_miri(5000, 1200));
            let density = [0.0, 0.01, 0.5, 0.99, 1.0][rng.random_range(0..5)];
            let run = [1, 10, 100, 1000][rng.random_range(0..4)];
            let mut levels = Vec::with_capacity(n);
            while levels.len() < n {
                let k = rng.random_range(1..=run).min(n - levels.len());
                levels.extend(std::iter::repeat_n(u8::from(rng.random_bool(density)), k));
            }

            let bitmap: Vec<u8> = levels
                .chunks(8)
                .map(|c| c.iter().enumerate().fold(0, |a, (j, &b)| a | (b << j)))
                .collect();
            enc.push_bitmap(&bitmap, 0, n);
            let mut page = Vec::new();
            enc.finish_into(&mut page);
            let (dec, rest) = LevelDecoder::v1(Encoding::RLE, &page, 1, n).unwrap();
            assert!(rest.is_empty());
            check_decoder(&mut rng, dec.clone(), &levels);

            // A page without nulls is one RLE run
            let mut whole = dec.clone();
            let all_valid = whole.skip_max_runs(n).unwrap() == n;
            assert_eq!(
                all_valid,
                density == 1.0 || n == 0 || levels.iter().all(|&l| l == 1)
            );

            enc.push_bitmap(&bitmap, 0, n);
            let block = enc.v2_block().to_vec();
            enc.clear();
            check_decoder(&mut rng, LevelDecoder::rle(&block, 1).unwrap(), &levels);
        }
    }

    #[test]
    fn nested_level_encoder_round_trip() {
        let mut rng = StdRng::seed_from_u64(4);
        let mut enc = NestedLevelEncoder::default();
        for _ in 0..or_miri(200, 5) {
            let max_def = rng.random_range(1..=9u8);
            let max_rep = rng.random_range(1..=4u8);
            let n = rng.random_range(0..or_miri(2000, 600));
            let def = gen_levels(&mut rng, n, max_def);
            let rep = gen_levels(&mut rng, n, max_rep);
            let split = rng.random_range(0..=n);
            let runs = [
                (&def[..split], &rep[..split]),
                (&def[split..], &rep[split..]),
            ];
            enc.encode(
                runs.into_iter(),
                level_bit_width(max_def),
                level_bit_width(max_rep),
            )
            .unwrap();

            let mut page = Vec::new();
            enc.write_v1(true, &mut page);
            let (rep_dec, rest) = LevelDecoder::v1(Encoding::RLE, &page, max_rep, n).unwrap();
            let (def_dec, rest) = LevelDecoder::v1(Encoding::RLE, rest, max_def, n).unwrap();
            assert!(rest.is_empty());
            check_decoder(&mut rng, rep_dec, &rep);
            check_decoder(&mut rng, def_dec, &def);

            let (rep_block, def_block) = enc.blocks();
            check_decoder(
                &mut rng,
                LevelDecoder::rle(rep_block, max_rep).unwrap(),
                &rep,
            );
            check_decoder(
                &mut rng,
                LevelDecoder::rle(def_block, max_def).unwrap(),
                &def,
            );
        }
    }

    #[test]
    fn zero_max_level() {
        let mut rng = StdRng::seed_from_u64(5);
        let (dec, rest) = LevelDecoder::v1(Encoding::RLE, b"values", 0, 10).unwrap();
        assert_eq!(rest, b"values");
        check_decoder(&mut rng, dec, &[0; 1000]);
        check_decoder(&mut rng, LevelDecoder::rle(&[], 0).unwrap(), &[0; 1000]);
    }

    /// The validity of 1-bit levels from the streams of other writers (RLE
    /// runs of any length, cut and empty bit-packed runs, long headers),
    /// appended after any number of bits, in pieces, and of 2-bit levels
    /// through the general path.
    #[test]
    fn validity_of_foreign_streams() {
        let mut rng = StdRng::seed_from_u64(9);
        for _ in 0..or_miri(300, 10) {
            let max = [1u8, 1, 1, 2, 3][rng.random_range(0..5)];
            let n = rng.random_range(0..or_miri(3000, 1000));
            let (stream, values) =
                crate::rle::foreign_stream(&mut rng, n, level_bit_width(max), u32::from(max));
            let mut dec = LevelDecoder::rle(&stream, max).unwrap();
            let lead = rng.random_range(0..200);
            let mut out = BitBuilder::new(0);
            out.append_n(lead, true);
            let (mut pos, mut nulls) = (0, 0);
            while pos < n {
                let k = rng.random_range(1..700).min(n - pos);
                nulls += dec.decode_validity(k, &mut out).unwrap();
                pos += k;
            }
            let bits = out;
            assert_eq!(bits.len(), lead + n);
            assert!(bits.iter().take(lead).all(|b| b));
            let want = values[..n].iter().map(|&v| v == u32::from(max));
            assert!(bits.iter().skip(lead).eq(want));
            assert_eq!(
                nulls,
                values[..n].iter().filter(|&&v| v != u32::from(max)).count()
            );
            // Past the end of the stream: an error, and the bits as they were.
            // A cut last group holds at most 7 values past those of `values`,
            // the rest of its last byte
            let mut out = BitBuilder::new(0);
            out.append_n(lead, false);
            let past = values.len() + 8 + rng.random_range(0..9);
            assert!(
                LevelDecoder::rle(&stream, max)
                    .unwrap()
                    .decode_validity(past, &mut out)
                    .is_err()
            );
            assert_eq!(out.len(), lead);
            assert!(out.iter().all(|b| !b));
        }
    }

    /// The validity of the next `n` levels of `dec` through
    /// [`LevelDecoder::for_each_piece`], the path of every maximum level but 1.
    fn validity_by_pieces(dec: &mut LevelDecoder<'_>, n: usize) -> Result<Vec<bool>> {
        let mut bytes = vec![0u8; n.div_ceil(8)];
        let mut to = ValidityOut::new(&mut bytes, 0);
        dec.for_each_piece(n, |piece| to.piece(piece))?;
        let valid = to.finish();
        let bits: Vec<bool> = (0..n).map(|i| (bytes[i / 8] >> (i % 8)) & 1 == 1).collect();
        assert_eq!(valid, bits.iter().filter(|&&b| b).count());
        Ok(bits)
    }

    /// The validity of 1-bit levels, which goes through
    /// [`HybridDecoder::for_each_bit_run`], against that of the run path over
    /// the same hostile streams, with runs left half-consumed by either and
    /// continued through `count_max`, `decode`, `skip` and `skip_max_runs`.
    #[test]
    fn bit_runs_agree_with_the_run_path() {
        let mut rng = StdRng::seed_from_u64(10);
        for _ in 0..or_miri(1500, 6) {
            let data = crate::rle::hostile_bit_stream(&mut rng);
            let mut a = LevelDecoder::rle(&data, 1).unwrap();
            let mut b = a.clone();
            for _ in 0..30 {
                let k = match rng.random_range(0..4) {
                    0 => rng.random_range(1..10),
                    1 => rng.random_range(1..100),
                    2 => rng.random_range(1..1000),
                    _ => rng.random_range(1..10_000),
                };
                // `a` writes validity through `for_each_bit_run`, `b` through
                // the pieces; both take the other steps the same way
                let (ra, rb): (Result<Vec<bool>>, Result<Vec<bool>>) = match rng.random_range(0..6)
                {
                    0 | 1 => {
                        let lead = rng.random_range(0..70);
                        let mut out = BitBuilder::new(0);
                        out.append_n(lead, true);
                        let ra = a.decode_validity(k, &mut out).map(|nulls| {
                            let bits: Vec<bool> = out.iter().collect();
                            assert!(bits[..lead].iter().all(|&b| b));
                            assert_eq!(nulls, bits[lead..].iter().filter(|&&b| !b).count());
                            bits[lead..].to_vec()
                        });
                        (ra, validity_by_pieces(&mut b, k))
                    }
                    2 => (
                        a.count_max(k).map(|c| vec![true; c]),
                        b.count_max(k).map(|c| vec![true; c]),
                    ),
                    3 => {
                        let (mut x, mut y) = (Vec::new(), Vec::new());
                        (
                            a.decode(k, &mut x)
                                .map(|()| x.iter().map(|&l| l == 1).collect()),
                            b.decode(k, &mut y)
                                .map(|()| y.iter().map(|&l| l == 1).collect()),
                        )
                    }
                    4 => (a.skip(k).map(|()| vec![]), b.skip(k).map(|()| vec![])),
                    _ => (
                        a.skip_max_runs(k).map(|c| vec![true; c]),
                        b.skip_max_runs(k).map(|c| vec![true; c]),
                    ),
                };
                match (ra, rb) {
                    (Ok(x), Ok(y)) => assert_eq!(x, y, "{data:?}"),
                    (Err(_), Err(_)) => break,
                    (x, y) => panic!("{x:?} against {y:?} on {data:?}"),
                }
            }
        }
    }

    #[test]
    fn hand_built_validity() {
        // Bit-packed runs of 1-bit levels copied to an unaligned position, RLE runs
        // at odd places, an empty bit-packed run, and a short final group
        let mut block = vec![0b11, 0b1010_1010, 6, 1, 1, 0b101, 0xFF, 0x0F, 7, 0];
        let mut expected: Vec<u8> = (0..8).map(|i| i % 2).collect();
        expected.extend([1; 3]);
        expected.extend([1; 12]);
        expected.extend([0; 12]);
        let mut rng = StdRng::seed_from_u64(6);
        for _ in 0..50 {
            check_decoder(&mut rng, LevelDecoder::rle(&block, 1).unwrap(), &expected);
        }

        // Levels above the maximum
        block = vec![2, 3];
        assert!(
            LevelDecoder::rle(&block, 2)
                .unwrap()
                .decode(1, &mut Vec::new())
                .is_err()
        );
        assert!(LevelDecoder::rle(&block, 2).unwrap().count_max(1).is_err());
        assert!(
            LevelDecoder::rle(&block, 2)
                .unwrap()
                .decode_validity(1, &mut BitBuilder::new(0))
                .is_err()
        );
        let mut block = Vec::new();
        crate::rle::encode_hybrid(&[0, 1, 2, 3, 0, 1, 2, 0, 0, 1], 2, &mut block).unwrap();
        assert!(
            LevelDecoder::rle(&block, 2)
                .unwrap()
                .decode(10, &mut Vec::new())
                .is_err()
        );
        assert!(LevelDecoder::rle(&block, 2).unwrap().count_max(10).is_err());
        assert!(
            LevelDecoder::rle(&block, 2)
                .unwrap()
                .decode_validity(10, &mut BitBuilder::new(0))
                .is_err()
        );
        assert!(
            LevelDecoder::rle(&block, 3)
                .unwrap()
                .decode(10, &mut Vec::new())
                .is_ok()
        );
    }

    #[test]
    #[expect(deprecated, reason = "BIT_PACKED levels are still read")]
    fn malformed_level_blocks() {
        let split = |data| split_length_prefixed(data, "levels");
        assert!(split(&[1, 0]).is_err());
        assert!(split(&[1, 0, 0, 0]).is_err());
        assert!(split(&[0xFF, 0xFF, 0xFF, 0xFF, 1]).is_err());
        assert_eq!(split(&[1, 0, 0, 0, 7, 8]).unwrap(), (&[7][..], &[8][..]));
        assert!(LevelDecoder::v1(Encoding::PLAIN, &[0; 8], 1, 1).is_err());
        assert!(LevelDecoder::v1(Encoding::BIT_PACKED, &[0; 8], 1, 65).is_err());

        let mut rng = StdRng::seed_from_u64(7);
        let n = or_miri(700, 300);
        for max in [1u8, 3, 200] {
            let levels = gen_levels(&mut rng, n, max);
            let mut block = Vec::new();
            encode_levels(&levels, level_bit_width(max), &mut block).unwrap();
            for len in lengths(0..block.len()) {
                let short = &block[..len];
                let mut out = Vec::new();
                let r = LevelDecoder::rle(short, max).unwrap().decode(n, &mut out);
                assert_eq!(out[..], levels[..out.len()]);
                assert!(r.is_err() || out == levels);
                let _ = LevelDecoder::rle(short, max).unwrap().count_max(n);
                let _ = LevelDecoder::rle(short, max)
                    .unwrap()
                    .decode_validity(n, &mut BitBuilder::new(0));
                let _ = LevelDecoder::rle(short, max).unwrap().skip(n);
                let _ = LevelDecoder::rle(short, max).unwrap().skip_max_runs(n);
            }

            for _ in 0..or_miri(300, 5) {
                let mut bad = block.clone();
                for _ in 0..rng.random_range(1..4) {
                    let i = rng.random_range(0..bad.len());
                    bad[i] ^= 1 << rng.random_range(0..8);
                }

                let mut dec = LevelDecoder::rle(&bad, max).unwrap();
                let _ = dec.clone().decode(n, &mut Vec::new());
                let _ = dec.clone().count_max(n);
                let _ = dec.clone().decode_validity(n, &mut BitBuilder::new(0));
                let _ = dec.skip_max_runs(n);
                let _ = dec.skip(n);
            }
        }
    }

    #[test]
    fn count_max_swar_bw2_and_bw3_matches_decode_and_rejects_out_of_range() {
        let mut rng = StdRng::seed_from_u64(0xC007_0023);
        for max in 1u8..=7 {
            let bw = level_bit_width(max);
            for len in [0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257] {
                let levels = gen_levels(&mut rng, len, max);
                let mut block = Vec::new();
                encode_levels(&levels, bw, &mut block).unwrap();
                let mut dec = LevelDecoder::rle(&block, max).unwrap();
                let mut ref_dec = LevelDecoder::rle(&block, max).unwrap();
                // Consume in unaligned chunk steps to exercise every bit offset.
                let mut pos = 0usize;
                while pos < len {
                    let step = rng.random_range(1..=23).min(len - pos);
                    let got = dec.count_max(step).unwrap();
                    let mut decoded = Vec::new();
                    ref_dec.decode(step, &mut decoded).unwrap();
                    let want = count_eq(&decoded, max);
                    assert_eq!(
                        got, want,
                        "max={max} bw={bw} len={len} pos={pos} step={step}"
                    );
                    pos += step;
                }
            }

            // Inject an out-of-range level when `max < (1 << bw) - 1`.
            let max_code = (1u8 << bw) - 1;
            if max < max_code {
                for bad_pos in [0usize, 1, 7, 15, 16, 31, 32, 47] {
                    let total = bad_pos + 19;
                    let mut levels = vec![0u8; total];
                    for (i, l) in levels.iter_mut().enumerate() {
                        *l = (i as u8) % (max + 1);
                    }
                    levels[bad_pos] = max + 1;
                    let mut block = Vec::new();
                    encode_levels(&levels, bw, &mut block).unwrap();
                    let mut dec = LevelDecoder::rle(&block, max).unwrap();
                    assert!(
                        dec.count_max(total).is_err(),
                        "expected out-of-range error for max={max} bw={bw} bad_pos={bad_pos}"
                    );
                }
            }
        }
    }
}
