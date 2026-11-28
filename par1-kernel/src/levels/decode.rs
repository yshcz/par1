//! Decoders of definition and repetition levels: to `u8` levels, to validity
//! bitmaps, and to counts.
//!
//! Levels are RLE / bit-packing hybrid encoded (with a 4-byte length prefix in Data
//! Page v1, without in v2), or in the deprecated `BIT_PACKED` encoding of v1 pages:
//! `ceil(num_values * bit_width / 8)` bytes of values packed from the most
//! significant bit of each byte down, without prefix.

use arrow_buffer::BooleanBufferBuilder;
use arrow_buffer::bit_chunk_iterator::UnalignedBitChunk;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;

use crate::bitpack::{for_each_chunk, low_bits, packed_len, with_bit_width};
use crate::levels::{count_eq, level_bit_width};
use crate::rle::{HybridDecoder, Run};

/// Splits a Data Page v1 RLE level block, behind its 4-byte little-endian length,
/// off the front of `data`: returns the block, without the length, and the bytes
/// after it.
pub fn split_v1_levels(data: &[u8]) -> Result<(&[u8], &[u8])> {
    let Some((len, rest)) = data.split_first_chunk::<4>() else {
        return Err(ParquetError::EOF(
            "page ends before the length of its levels".to_string(),
        ));
    };

    let len = u32::from_le_bytes(*len);
    usize::try_from(len)
        .ok()
        .and_then(|len| rest.split_at_checked(len))
        .ok_or_else(|| {
            ParquetError::EOF(format!(
                "levels of {len} bytes overrun the {} bytes of the page",
                rest.len()
            ))
        })
}

/// Levels decoded at a time from `BIT_PACKED` data.
const BLOCK: usize = 64;

/// Decoder of the definition or repetition levels of a page.
///
/// With a maximum level of 0 there are no level bytes: every level is 0, as many as
/// asked for.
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

fn level_error(level: u32, max: u8) -> ParquetError {
    ParquetError::General(format!("level {level} exceeds the maximum level {max}"))
}

fn eof(n: usize) -> ParquetError {
    ParquetError::EOF(format!("levels end before {n} more levels"))
}

impl<'a> LevelDecoder<'a> {
    /// A decoder of levels up to `max_level` RLE / bit-packing hybrid encoded in
    /// `data`, without length prefix: a Data Page v2 level block, or a v1 block
    /// after [`split_v1_levels`].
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
            return Err(ParquetError::EOF(format!(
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
                let (block, rest) = split_v1_levels(data)?;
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
            _ => Err(ParquetError::General(format!(
                "invalid level encoding {encoding}"
            ))),
        }
    }

    /// The maximum level.
    pub fn max_level(&self) -> u8 {
        self.max_level
    }

    /// Writes the next `levels.len()` (at most [`BLOCK`]) `BIT_PACKED` levels to
    /// `levels`.
    fn bit_packed_block(&mut self, levels: &mut [u8]) -> Result<()> {
        let Inner::BitPacked {
            data,
            bit_width,
            pos,
            left,
        } = &mut self.inner
        else {
            return Ok(());
        };

        if levels.len() > *left {
            return Err(eof(levels.len()));
        }

        let w = *bit_width as usize;
        let mask = low_bits(w as u32) as u16;
        let mut max = 0;
        for (i, l) in levels.iter_mut().enumerate() {
            // Within `data`, which holds the bits of the `left` levels from `pos`
            let bit = (*pos + i) * w;
            let byte = |k| data.get(k).copied().unwrap_or(0);
            let window = u16::from_be_bytes([byte(bit / 8), byte(bit / 8 + 1)]);
            *l = ((window >> (16 - bit % 8 - w)) & mask) as u8;
            max = max.max(*l);
        }

        if max > self.max_level {
            return Err(level_error(max.into(), self.max_level));
        }

        *pos += levels.len();
        *left -= levels.len();
        Ok(())
    }

    /// Appends the next `n` levels to `out`.
    ///
    /// Fails if fewer levels remain, or a level exceeds the maximum; `out` then
    /// holds the levels decoded before.
    pub fn decode(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        match &mut self.inner {
            Inner::Zero => out.resize(out.len() + n, 0),
            Inner::Hybrid(decoder) => {
                let max = decoder.decode_into::<u8, true>(n, out)?;

                if max > u32::from(self.max_level) {
                    return Err(level_error(max, self.max_level));
                }
            }
            Inner::BitPacked { .. } => {
                let mut left = n;
                let mut block = [0; BLOCK];
                while left > 0 {
                    let k = left.min(BLOCK);
                    self.bit_packed_block(&mut block[..k])?;
                    out.extend_from_slice(&block[..k]);
                    left -= k;
                }
            }
        }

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

    /// Consumes the next `n` levels and returns how many equal the maximum level:
    /// for definition levels, the number of values they hold.
    pub fn count_max(&mut self, n: usize) -> Result<usize> {
        let max = self.max_level;
        let decoder = match &mut self.inner {
            Inner::Zero => return Ok(n),
            Inner::Hybrid(decoder) => decoder,
            Inner::BitPacked { .. } => {
                let (mut left, mut count) = (n, 0);
                let mut block = [0; BLOCK];
                while left > 0 {
                    let k = left.min(BLOCK);
                    self.bit_packed_block(&mut block[..k])?;
                    count += count_eq(&block[..k], max);
                    left -= k;
                }

                return Ok(count);
            }
        };

        let bit_width = decoder.bit_width();
        let (mut left, mut count) = (n, 0);
        while left > 0 {
            let Some(run) = decoder.next_run(left)? else {
                return Err(eof(left));
            };

            match run {
                Run::Rle { value, len } => {
                    if value > u32::from(max) {
                        return Err(level_error(value, max));
                    }

                    count += if value == u32::from(max) { len } else { 0 };
                }
                // Levels of 1 bit cannot exceed the maximum of 1
                Run::BitPacked { data, offset, len } if bit_width == 1 => {
                    count += UnalignedBitChunk::new(data, offset, len).count_ones();
                }
                Run::BitPacked { data, offset, len } => {
                    let mut top = 0;
                    with_bit_width!(bit_width, [2 3 4 5 6 7 8], W => {
                        for_each_chunk::<W>(data, offset, len, |values| {
                            for &v in values {
                                count += usize::from(v == u32::from(max));
                                top = top.max(v);
                            }
                        });
                    }, _ => {});

                    if top > u32::from(max) {
                        return Err(level_error(top, max));
                    }
                }
            }

            left -= run.len();
        }

        Ok(count)
    }

    /// Appends the validity of the next `n` levels to `out`, set where a level
    /// equals the maximum level, and returns the number of unset bits: for the
    /// definition levels of a flat nullable column, its null count.
    ///
    /// Bit-packed runs of 1-bit levels are copied as they are.
    pub fn decode_validity(&mut self, n: usize, out: &mut BooleanBufferBuilder) -> Result<usize> {
        let max = self.max_level;
        let decoder = match &mut self.inner {
            Inner::Zero => {
                out.append_n(n, true);
                return Ok(0);
            }
            Inner::Hybrid(decoder) if decoder.bit_width() == 1 => {
                let valid = decoder.decode_bits(n, out)?;
                return Ok(n - valid);
            }
            Inner::Hybrid(decoder) => decoder,
            Inner::BitPacked { .. } => {
                let (mut left, mut nulls) = (n, 0);
                let mut block = [0; BLOCK];
                while left > 0 {
                    let k = left.min(BLOCK);
                    self.bit_packed_block(&mut block[..k])?;
                    let word = validity_word(&block[..k], max);
                    out.append_word(word, k);
                    nulls += k - word.count_ones() as usize;
                    left -= k;
                }

                return Ok(nulls);
            }
        };

        let bit_width = decoder.bit_width();
        let (mut left, mut nulls) = (n, 0);
        while left > 0 {
            let Some(run) = decoder.next_run(left)? else {
                return Err(eof(left));
            };

            match run {
                Run::Rle { value, len } => {
                    if value > u32::from(max) {
                        return Err(level_error(value, max));
                    }

                    let valid = value == u32::from(max);
                    out.append_n(len, valid);
                    nulls += if valid { 0 } else { len };
                }
                Run::BitPacked { data, offset, len } => {
                    let mut top = 0;
                    with_bit_width!(bit_width, [2 3 4 5 6 7 8], W => {
                        for_each_chunk::<W>(data, offset, len, |values| {
                            let mut word = 0u64;
                            for (i, &v) in values.iter().enumerate() {
                                word |= u64::from(v == u32::from(max)) << i;
                                top = top.max(v);
                            }

                            out.append_word(word, values.len());
                            nulls += values.len() - word.count_ones() as usize;
                        });
                    }, _ => {});

                    if top > u32::from(max) {
                        return Err(level_error(top, max));
                    }
                }
            }

            left -= run.len();
        }

        Ok(nulls)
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

/// The bits of `levels` (at most 64) equal to `max`.
#[inline]
fn validity_word(levels: &[u8], max: u8) -> u64 {
    levels
        .iter()
        .enumerate()
        .fold(0, |w, (i, &l)| w | (u64::from(l == max) << i))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::levels::{DefLevelEncoder, NestedLevelEncoder};
    use crate::rle::encode_levels;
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
                    let mut out = BooleanBufferBuilder::new(0);
                    let lead = rng.random_range(0..9);
                    out.append_n(lead, true);
                    let nulls = dec.decode_validity(k, &mut out).unwrap();
                    assert_eq!(nulls, k - count_eq(expected, max));
                    let bits = out.finish();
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
            for n in (0..=20).chain([63, 64, 65, 511, 512, 513, 3000]) {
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
            for n in [0, 1, 7, 8, 9, 63, 64, 65, 200, 1000] {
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
                .decode_validity(3, &mut BooleanBufferBuilder::new(0))
                .is_err()
        );
        assert!(LevelDecoder::bit_packed(&[], 1, usize::MAX).is_err());
    }

    #[test]
    fn def_level_encoder_round_trip() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut enc = DefLevelEncoder::default();
        for _ in 0..300 {
            let n = rng.random_range(0..5000);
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
        for _ in 0..200 {
            let max_def = rng.random_range(1..=9u8);
            let max_rep = rng.random_range(1..=4u8);
            let n = rng.random_range(0..2000);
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
                .decode_validity(1, &mut BooleanBufferBuilder::new(0))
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
                .decode_validity(10, &mut BooleanBufferBuilder::new(0))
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
        assert!(split_v1_levels(&[1, 0]).is_err());
        assert!(split_v1_levels(&[1, 0, 0, 0]).is_err());
        assert!(split_v1_levels(&[0xFF, 0xFF, 0xFF, 0xFF, 1]).is_err());
        assert_eq!(
            split_v1_levels(&[1, 0, 0, 0, 7, 8]).unwrap(),
            (&[7][..], &[8][..])
        );
        assert!(LevelDecoder::v1(Encoding::PLAIN, &[0; 8], 1, 1).is_err());
        assert!(LevelDecoder::v1(Encoding::BIT_PACKED, &[0; 8], 1, 65).is_err());

        let mut rng = StdRng::seed_from_u64(7);
        for max in [1u8, 3, 200] {
            let levels = gen_levels(&mut rng, 700, max);
            let mut block = Vec::new();
            encode_levels(&levels, level_bit_width(max), &mut block).unwrap();
            for len in 0..block.len() {
                let short = &block[..len];
                let mut out = Vec::new();
                let r = LevelDecoder::rle(short, max).unwrap().decode(700, &mut out);
                assert_eq!(out[..], levels[..out.len()]);
                assert!(r.is_err() || out == levels);
                let _ = LevelDecoder::rle(short, max).unwrap().count_max(700);
                let _ = LevelDecoder::rle(short, max)
                    .unwrap()
                    .decode_validity(700, &mut BooleanBufferBuilder::new(0));
                let _ = LevelDecoder::rle(short, max).unwrap().skip(700);
                let _ = LevelDecoder::rle(short, max).unwrap().skip_max_runs(700);
            }

            for _ in 0..300 {
                let mut bad = block.clone();
                for _ in 0..rng.random_range(1..4) {
                    let i = rng.random_range(0..bad.len());
                    bad[i] ^= 1 << rng.random_range(0..8);
                }

                let mut dec = LevelDecoder::rle(&bad, max).unwrap();
                let _ = dec.clone().decode(700, &mut Vec::new());
                let _ = dec.clone().count_max(700);
                let _ = dec
                    .clone()
                    .decode_validity(700, &mut BooleanBufferBuilder::new(0));
                let _ = dec.skip_max_runs(700);
                let _ = dec.skip(700);
            }
        }
    }
}
