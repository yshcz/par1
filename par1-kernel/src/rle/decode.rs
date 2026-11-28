//! Decoder of the Parquet RLE / bit-packing hybrid encoding.
//!
//! [`HybridDecoder::next_run`] hands out the stream run by run, so that callers can
//! turn RLE runs into fills; the batch methods decode, skip and validate values on
//! top of it.
//!
//! Behaviour on inputs the format does not allow, chosen so that nothing a writer is
//! known to produce fails:
//!
//! - A bit-packed run declares whole groups of 8 values, and so may announce more
//!   values than remain; a read past the values the caller expects reads padding.
//! - A bit-packed run whose bytes end before its declared groups do (some writers
//!   omit the bytes of the padding) holds the values whose bits are all present.
//! - A run header of 0 (an RLE run of length 0) ends the stream, as in arrow-rs and
//!   Arrow C++: fastparquet pads pages with zeros. Bit-packed runs of 0 groups are
//!   skipped; each consumes its header byte, so the decoder always progresses.
//! - Run headers above `u32::MAX` (run lengths above the `2^31 - 1` that the format
//!   allows), varints longer than 10 bytes, RLE values wider than the bit width,
//!   and bit widths above 32 are errors.

use std::mem::MaybeUninit;

use arrow_buffer::BooleanBufferBuilder;
use arrow_buffer::bit_chunk_iterator::UnalignedBitChunk;
use par1_format::errors::{ParquetError, Result};

use crate::bitpack::{Lane, low_bits};

/// The next values of a hybrid stream, as handed out by [`HybridDecoder::next_run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Run<'a> {
    /// `len` copies of `value`.
    Rle {
        /// The repeated value.
        value: u32,
        /// The number of copies, at least 1.
        len: usize,
    },
    /// The values `offset..offset + len` of the values packed LSB-first in `data`,
    /// at the decoder's bit width each, as [`crate::bitpack::unpack`] reads them.
    ///
    /// `offset` is below 8, so at bit width 1 `data` is a bitmap and `offset` a
    /// bit offset into it. `data` holds exactly the bytes up to the last value's
    /// last bit: `ceil((offset + len) * bit_width / 8)`, none at bit width 0.
    BitPacked {
        /// The packed bytes, starting at the group of 8 values holding the first.
        data: &'a [u8],
        /// The position of the first value in `data`.
        offset: usize,
        /// The number of values, at least 1.
        len: usize,
    },
}

impl Run<'_> {
    /// The number of values of the run.
    pub fn len(&self) -> usize {
        match *self {
            Self::Rle { len, .. } | Self::BitPacked { len, .. } => len,
        }
    }

    /// Whether the run holds no values; never true for a run handed out by
    /// [`HybridDecoder::next_run`].
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Decoder of a stream of values in the RLE / bit-packing hybrid encoding, without
/// length prefix, at a fixed bit width of at most 32.
#[derive(Debug, Clone)]
pub struct HybridDecoder<'a> {
    /// The bytes after the current run.
    data: &'a [u8],
    bit_width: u8,
    /// Values left in the current RLE run.
    rle_left: usize,
    rle_value: u32,
    /// The present bytes of the current bit-packed run, the position of its next
    /// value, and the number of its values left, all of whose bits are in `packed`.
    packed: &'a [u8],
    packed_pos: usize,
    packed_left: usize,
}

fn eof(what: &str) -> ParquetError {
    ParquetError::EOF(format!("RLE / bit-packed stream ends before {what}"))
}

impl<'a> HybridDecoder<'a> {
    /// A decoder of the stream `data` of values of `bit_width` bits.
    pub fn new(data: &'a [u8], bit_width: u8) -> Result<Self> {
        if bit_width > 32 {
            return Err(ParquetError::General(format!(
                "invalid RLE bit width {bit_width}"
            )));
        }

        // Bit positions within `data` must fit in `usize`
        if data.len() > usize::MAX / 8 {
            return Err(ParquetError::General("RLE stream too long".to_string()));
        }

        Ok(Self {
            data,
            bit_width,
            rle_left: 0,
            rle_value: 0,
            packed: &[],
            packed_pos: 0,
            packed_left: 0,
        })
    }

    /// The bit width of the values.
    pub fn bit_width(&self) -> u8 {
        self.bit_width
    }

    /// Reads the ULEB128 header of the next run.
    fn read_header(&mut self) -> Result<u32> {
        let mut v = 0u64;
        for (i, &b) in self.data.iter().take(10).enumerate() {
            if i == 9 && b > 1 {
                break;
            }

            v |= u64::from(b & 0x7F) << (7 * i);

            if b & 0x80 == 0 {
                self.data = self.data.get(i + 1..).unwrap_or_default();
                return u32::try_from(v)
                    .map_err(|_| ParquetError::General(format!("RLE run header {v} exceeds u32")));
            }
        }

        if self.data.len() < 10 && self.data.iter().all(|&b| b & 0x80 != 0) {
            Err(eof("a run header ends"))
        } else {
            Err(ParquetError::General(
                "RLE run header overflows u64".to_string(),
            ))
        }
    }

    /// Starts the next run, or returns `false` at the end of the stream.
    fn load_run(&mut self) -> Result<bool> {
        if self.data.is_empty() {
            return Ok(false);
        }

        let header = self.read_header()?;

        if header == 0 {
            self.data = &[];
            return Ok(false);
        }

        let count = u64::from(header >> 1);
        let w = u64::from(self.bit_width);

        if header & 1 == 1 {
            let declared = count * w;
            let avail = declared.min(self.data.len() as u64) as usize;
            // Bit width 0 has no payload: every declared value is present
            let values = (avail as u64 * 8)
                .checked_div(w)
                .map_or(count * 8, |present| present.min(count * 8));

            let (packed, rest) = self.data.split_at(avail);
            self.packed = packed;
            self.data = rest;
            self.packed_pos = 0;
            self.packed_left = usize::try_from(values).unwrap_or(usize::MAX);
        } else {
            let nb = self.bit_width.div_ceil(8) as usize;
            let Some((bytes, rest)) = self.data.split_at_checked(nb) else {
                return Err(eof("an RLE run value ends"));
            };

            let mut buf = [0u8; 4];
            buf[..bytes.len()].copy_from_slice(bytes);
            let value = u32::from_le_bytes(buf);

            if u64::from(value) > low_bits(self.bit_width.into()) {
                return Err(ParquetError::General(format!(
                    "RLE run value {value} exceeds bit width {}",
                    self.bit_width
                )));
            }

            self.data = rest;
            self.rle_value = value;
            self.rle_left = usize::try_from(count).unwrap_or(usize::MAX);
        }

        Ok(true)
    }

    /// Consumes and returns at most `max` values of the current run, starting the
    /// next run if the current one is exhausted, or `None` at the end of the stream
    /// or if `max` is 0.
    pub fn next_run(&mut self, max: usize) -> Result<Option<Run<'a>>> {
        if max == 0 {
            return Ok(None);
        }

        loop {
            if self.rle_left > 0 {
                let len = max.min(self.rle_left);
                self.rle_left -= len;
                return Ok(Some(Run::Rle {
                    value: self.rle_value,
                    len,
                }));
            }

            if self.packed_left > 0 {
                let len = max.min(self.packed_left);
                let w = self.bit_width as usize;
                let pos = self.packed_pos;

                // In bounds and without overflow: the bits of the run's values are
                // all in `packed`, whose length in bits fits in `usize`
                let start = pos / 8 * w;
                let end = ((pos + len) * w).div_ceil(8);
                let data = self
                    .packed
                    .get(start..end)
                    .ok_or_else(|| eof("a bit-packed run ends"))?;

                self.packed_pos += len;
                self.packed_left -= len;
                return Ok(Some(Run::BitPacked {
                    data,
                    offset: pos % 8,
                    len,
                }));
            }

            if !self.load_run()? {
                return Ok(None);
            }
        }
    }

    /// If the next value is in an RLE run, that run's value and number of values
    /// left. Starts the next run if the current one is exhausted, and consumes no
    /// value.
    pub fn peek_rle(&mut self) -> Result<Option<(u32, usize)>> {
        while self.rle_left == 0 && self.packed_left == 0 {
            if !self.load_run()? {
                return Ok(None);
            }
        }

        Ok((self.rle_left > 0).then_some((self.rle_value, self.rle_left)))
    }

    /// Appends the next `n` values to `out`.
    ///
    /// Fails if the stream holds fewer values; `out` then holds those that were
    /// decoded.
    pub fn decode(&mut self, n: usize, out: &mut Vec<u32>) -> Result<()> {
        self.decode_into::<u32, false>(n, out).map(|_| ())
    }

    /// Appends the next `n` values to `out` and returns their maximum, 0 if `n` is 0.
    pub fn decode_max(&mut self, n: usize, out: &mut Vec<u32>) -> Result<u32> {
        self.decode_into::<u32, true>(n, out)
    }

    /// Appends the next `n` values to `out`, failing if one of them is not below
    /// `bound`, such as dictionary indices and the length of the dictionary.
    ///
    /// On failure `out` may hold values that are not below `bound`.
    pub fn decode_checked(&mut self, n: usize, bound: u32, out: &mut Vec<u32>) -> Result<()> {
        let max = self.decode_max(n, out)?;

        if n > 0 && max >= bound {
            return Err(ParquetError::General(format!(
                "RLE value {max} out of bounds of {bound}"
            )));
        }

        Ok(())
    }

    /// Appends the next `n` values, of a bit width of at most 8, to `out`.
    pub fn decode_u8(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        self.decode_into::<u8, false>(n, out).map(|_| ())
    }

    /// Appends the next `n` values to `out`, and returns their maximum if `MAX`.
    #[inline]
    pub(crate) fn decode_into<T: Lane, const MAX: bool>(
        &mut self,
        n: usize,
        out: &mut Vec<T>,
    ) -> Result<u32> {
        if self.bit_width > T::MAX_WIDTH {
            return Err(ParquetError::General(format!(
                "bit width {} exceeds {} bits",
                self.bit_width,
                T::MAX_WIDTH
            )));
        }

        let mut max = 0;
        let mut left = n;
        while left > 0 {
            let Some(run) = self.next_run(left)? else {
                return Err(eof(&format!("{n} values")));
            };

            let len = run.len();
            out.reserve(len);
            let dst = &mut out.spare_capacity_mut()[..len];
            match run {
                Run::Rle { value, .. } => {
                    dst.fill(MaybeUninit::new(T::from_u32(value)));
                    max = max.max(value);
                }
                Run::BitPacked { data, offset, .. } => {
                    let m = T::unpack_uninit::<MAX>(self.bit_width, data, offset, dst);
                    max = max.max(m);
                }
            }

            // SAFETY: both arms wrote the `len` elements after the end of `out`
            unsafe { out.set_len(out.len() + len) };
            left -= len;
        }

        Ok(max)
    }

    /// Appends the next `n` values, of bit width 1, to `out` as bits, and returns how
    /// many are set.
    pub fn decode_bits(&mut self, n: usize, out: &mut BooleanBufferBuilder) -> Result<usize> {
        if self.bit_width != 1 {
            return Err(ParquetError::General(format!(
                "bit width {} is not 1",
                self.bit_width
            )));
        }

        let mut ones = 0;
        let mut left = n;
        while left > 0 {
            let Some(run) = self.next_run(left)? else {
                return Err(eof(&format!("{n} values")));
            };

            match run {
                Run::Rle { value, len } => {
                    out.append_n(len, value != 0);
                    ones += if value != 0 { len } else { 0 };
                }
                Run::BitPacked { data, offset, len } => {
                    // `data` holds the `ceil((offset + len) / 8)` bytes both need
                    out.append_packed_range(offset..offset + len, data);
                    ones += UnalignedBitChunk::new(data, offset, len).count_ones();
                }
            }

            left -= run.len();
        }

        Ok(ones)
    }

    /// Skips the next `n` values; bit-packed values are skipped without unpacking.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        let mut left = n;
        while left > 0 {
            if self.rle_left > 0 {
                let k = left.min(self.rle_left);
                self.rle_left -= k;
                left -= k;
            } else if self.packed_left > 0 {
                let k = left.min(self.packed_left);
                self.packed_pos += k;
                self.packed_left -= k;
                left -= k;
            } else if !self.load_run()? {
                return Err(eof(&format!("{n} values")));
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rle::encode_hybrid;
    use rand::prelude::*;

    fn max_value(bit_width: u8) -> u32 {
        low_bits(bit_width.into()) as u32
    }

    /// Random values: uniform, runs, or a mix of both.
    pub(crate) fn gen_values(rng: &mut StdRng, n: usize, bit_width: u8) -> Vec<u32> {
        let max = max_value(bit_width);
        let mut v = Vec::with_capacity(n);
        let kind = rng.random_range(0..4);
        while v.len() < n {
            let rem = n - v.len();
            let runs = match kind {
                0 => false,
                1 => true,
                _ => rng.random_bool(0.5),
            };

            if runs {
                let x = rng.random_range(0..=max);
                let len = rng.random_range(1..80).min(rem);
                v.extend(std::iter::repeat_n(x, len));
            } else {
                let len = rng.random_range(1..50).min(rem);
                v.extend((0..len).map(|_| rng.random_range(0..=max)));
            }
        }

        if kind == 3 && n > 0 {
            // Alternating extremes
            for (i, x) in v.iter_mut().enumerate() {
                *x = if i % 2 == 0 { 0 } else { max };
            }
        }

        v
    }

    fn encoded(values: &[u32], bit_width: u8) -> Vec<u8> {
        let mut out = Vec::new();
        encode_hybrid(values, bit_width, &mut out).unwrap();
        out
    }

    fn decode_all(data: &[u8], bit_width: u8, n: usize) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        HybridDecoder::new(data, bit_width)?.decode(n, &mut out)?;
        Ok(out)
    }

    /// Values of `data` through [`HybridDecoder::next_run`] with runs cut at `max`.
    fn by_runs(data: &[u8], bit_width: u8, max: usize) -> Vec<u32> {
        let mut dec = HybridDecoder::new(data, bit_width).unwrap();
        let mut out = Vec::new();
        while let Some(run) = dec.next_run(max).unwrap() {
            assert!(!run.is_empty() && run.len() <= max);
            match run {
                Run::Rle { value, len } => out.extend(std::iter::repeat_n(value, len)),
                Run::BitPacked { data, offset, len } => {
                    assert!(offset < 8);
                    assert_eq!(
                        Some(data.len()),
                        crate::bitpack::packed_len(offset + len, bit_width)
                    );
                    crate::bitpack::unpack(bit_width, data, offset, len, &mut out).unwrap();
                }
            }
        }

        out
    }

    #[test]
    fn round_trip_all_widths() {
        let mut rng = StdRng::seed_from_u64(1);
        for bit_width in 0..=32u8 {
            for n in (0..=40).chain([63, 64, 65, 503, 504, 505, 511, 512, 513, 3000]) {
                let values = gen_values(&mut rng, n, bit_width);
                let data = encoded(&values, bit_width);
                assert_eq!(
                    decode_all(&data, bit_width, n).unwrap(),
                    values,
                    "w={bit_width} n={n}"
                );

                let mut dec = HybridDecoder::new(&data, bit_width).unwrap();
                let mut out = vec![];
                assert_eq!(
                    dec.decode_max(n, &mut out).unwrap(),
                    values.iter().copied().max().unwrap_or(0)
                );

                // Past the end: only the padding of the last group
                let all = by_runs(&data, bit_width, usize::MAX);
                assert_eq!(all[..n], values);
                assert!(all.len() < n + 8);
                let max = rng.random_range(1..20);
                assert_eq!(by_runs(&data, bit_width, max), all);

                if bit_width <= 8 {
                    let mut out = vec![9u8];
                    HybridDecoder::new(&data, bit_width)
                        .unwrap()
                        .decode_u8(n, &mut out)
                        .unwrap();
                    assert!(
                        out[1..]
                            .iter()
                            .zip(&values)
                            .all(|(&a, &b)| u32::from(a) == b)
                    );
                }
            }
        }
    }

    #[test]
    fn split_reads_and_skips() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..600 {
            let bit_width = rng.random_range(0..=32u8);
            let n = rng.random_range(0..2000);
            let values = gen_values(&mut rng, n, bit_width);
            let data = encoded(&values, bit_width);
            let mut dec = HybridDecoder::new(&data, bit_width).unwrap();
            let mut pos = 0;
            let mut out = Vec::new();
            while pos < n {
                let k = match rng.random_range(0..3) {
                    0 => rng.random_range(1..10),
                    1 => rng.random_range(1..100),
                    _ => rng.random_range(1..700),
                }
                .min(n - pos);

                match rng.random_range(0..4) {
                    0 => dec.skip(k).unwrap(),
                    1 => {
                        let before = out.len();
                        let m = dec.decode_max(k, &mut out).unwrap();
                        assert_eq!(out[before..], values[pos..pos + k]);
                        assert_eq!(m, values[pos..pos + k].iter().copied().max().unwrap());
                    }
                    2 => {
                        let before = out.len();
                        dec.decode(k, &mut out).unwrap();
                        assert_eq!(out[before..], values[pos..pos + k]);
                    }
                    _ => {
                        let max = values[pos..pos + k].iter().copied().max().unwrap();
                        assert!(dec.clone().decode_checked(k, max, &mut Vec::new()).is_err());

                        if let Some(bound) = max.checked_add(1) {
                            dec.clone()
                                .decode_checked(k, bound, &mut Vec::new())
                                .unwrap();
                        }

                        dec.skip(k).unwrap();
                    }
                }

                pos += k;
            }

            // Past the last value, at most the padding of the last group
            let mut rest = Vec::new();
            while let Some(run) = dec.next_run(usize::MAX).unwrap() {
                rest.push(run.len());
            }
            assert!(rest.iter().sum::<usize>() < 8, "{rest:?}");
        }
    }

    /// A ULEB128 varint.
    fn varint(mut v: u64, out: &mut Vec<u8>) {
        while v >= 0x80 {
            out.push(v as u8 | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    fn rle(out: &mut Vec<u8>, len: u64, value: u32, bit_width: u8) {
        varint(len << 1, out);
        out.extend_from_slice(&value.to_le_bytes()[..bit_width.div_ceil(8) as usize]);
    }

    fn packed(out: &mut Vec<u8>, values: &[u32], bit_width: u8) {
        let groups = values.len().div_ceil(8);
        varint(((groups as u64) << 1) | 1, out);
        let mut padded = values.to_vec();
        padded.resize(groups * 8, 0);
        let start = out.len();
        out.resize(start + groups * bit_width as usize, 0);
        for (i, &v) in padded.iter().enumerate() {
            for b in 0..bit_width as usize {
                let pos = i * bit_width as usize + b;
                out[start + pos / 8] |= (((v >> b) & 1) as u8) << (pos % 8);
            }
        }
    }

    #[test]
    fn hand_built_streams() {
        let mut rng = StdRng::seed_from_u64(3);
        for bit_width in 0..=32u8 {
            let max = max_value(bit_width);
            // RLE runs of odd lengths between bit-packed runs, back-to-back bit-packed
            // runs, zero-length runs, a long RLE run with a multi-byte header
            let mut data = Vec::new();
            let mut expected = Vec::new();
            for _ in 0..30 {
                match rng.random_range(0..5) {
                    0 | 1 => {
                        let len = rng.random_range(1..20);
                        let v = rng.random_range(0..=max);
                        rle(&mut data, len, v, bit_width);
                        expected.extend(std::iter::repeat_n(v, len as usize));
                    }
                    2 | 3 => {
                        let len = rng.random_range(1..4) * 8;
                        let v: Vec<u32> = (0..len).map(|_| rng.random_range(0..=max)).collect();
                        packed(&mut data, &v, bit_width);
                        expected.extend(v);
                    }
                    _ => varint(1, &mut data),
                }
            }

            rle(&mut data, 100_000, max, bit_width);
            expected.extend(std::iter::repeat_n(max, 100_000));
            assert_eq!(
                decode_all(&data, bit_width, expected.len()).unwrap(),
                expected
            );
            assert_eq!(by_runs(&data, bit_width, 7), expected);
            assert!(decode_all(&data, bit_width, expected.len() + 1).is_err());

            // A short final group: the stream ends after the last value's bytes
            let v: Vec<u32> = (0..13).map(|_| rng.random_range(0..=max)).collect();
            let mut data = Vec::new();
            packed(&mut data, &v, bit_width);
            let used = (13 * bit_width as usize).div_ceil(8);
            data.truncate(1 + used);
            assert_eq!(
                decode_all(&data, bit_width, 13).unwrap(),
                v,
                "w={bit_width}"
            );
            let present = match bit_width {
                0 => 16,
                w => (used * 8 / w as usize).min(16),
            };
            let mut dec = HybridDecoder::new(&data, bit_width).unwrap();
            dec.skip(13).unwrap();
            dec.clone().decode(present - 13, &mut Vec::new()).unwrap();
            assert!(dec.decode(present - 12, &mut Vec::new()).is_err());

            // Truncated in the middle of a declared group
            if bit_width > 0 {
                data.truncate(1 + used - 1);
                assert!(decode_all(&data, bit_width, 13).is_err());
                assert_eq!(decode_all(&data, bit_width, 8).unwrap(), v[..8]);
            }
        }

        // Bit width 0: runs without payload
        let mut data = Vec::new();
        rle(&mut data, 5, 0, 0);
        varint((3 << 1) | 1, &mut data);
        assert_eq!(data, [10, 7]);
        assert_eq!(decode_all(&data, 0, 29).unwrap(), vec![0; 29]);
        assert!(decode_all(&data, 0, 30).is_err());
        assert_eq!(decode_all(&[], 0, 0).unwrap(), Vec::<u32>::new());
        assert!(decode_all(&[], 0, 1).is_err());
    }

    #[test]
    fn spec_example() {
        // The values 0 through 7 at bit width 3
        let data = [0b11, 0b1000_1000, 0b1100_0110, 0b1111_1010];
        assert_eq!(decode_all(&data, 3, 8).unwrap(), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn decode_bits_matches_values() {
        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..300 {
            let n = rng.random_range(0..1500);
            let values = gen_values(&mut rng, n, 1);
            let data = encoded(&values, 1);
            let mut dec = HybridDecoder::new(&data, 1).unwrap();
            let mut out = BooleanBufferBuilder::new(0);
            let lead = rng.random_range(0..9);
            out.append_n(lead, true);
            let mut pos = 0;
            while pos < n {
                let k = rng.random_range(1..200).min(n - pos);
                let ones = dec.decode_bits(k, &mut out).unwrap();
                assert_eq!(ones, values[pos..pos + k].iter().sum::<u32>() as usize);
                pos += k;
            }

            let bits = out.finish();
            assert_eq!(bits.len(), lead + n);
            assert!(
                bits.iter()
                    .skip(lead)
                    .zip(&values)
                    .all(|(b, &v)| b == (v == 1))
            );
        }

        let mut dec = HybridDecoder::new(&[2, 1], 2).unwrap();
        assert!(
            dec.decode_bits(1, &mut BooleanBufferBuilder::new(0))
                .is_err()
        );
    }

    #[test]
    fn bounds_are_checked() {
        let values = [0, 1, 2, 3, 4, 5, 6, 7, 6, 5, 4];
        let data = encoded(&values, 3);
        let mut out = Vec::new();
        HybridDecoder::new(&data, 3)
            .unwrap()
            .decode_checked(11, 8, &mut out)
            .unwrap();
        assert_eq!(out, values);
        assert!(
            HybridDecoder::new(&data, 3)
                .unwrap()
                .decode_checked(11, 7, &mut out)
                .is_err()
        );
        assert!(
            HybridDecoder::new(&data, 3)
                .unwrap()
                .decode_checked(0, 0, &mut out)
                .is_ok()
        );

        let data = encoded(&[5; 20], 3);
        assert!(
            HybridDecoder::new(&data, 3)
                .unwrap()
                .decode_checked(20, 5, &mut out)
                .is_err()
        );
        HybridDecoder::new(&data, 3)
            .unwrap()
            .decode_checked(20, 6, &mut out)
            .unwrap();
    }

    #[test]
    fn malformed_headers() {
        assert!(HybridDecoder::new(&[], 33).is_err());

        // A varint that never ends, or overflows
        for len in 1..=12 {
            let data = vec![0xFF; len];
            assert!(decode_all(&data, 4, 1).is_err());
            let mut data = vec![0x80; len];
            data.push(0x02);
            let r = decode_all(&data, 4, 1);
            assert!(r.is_err(), "{len}");
        }

        // Run lengths beyond u32
        let mut data = Vec::new();
        varint(u64::from(u32::MAX) + 1, &mut data);
        data.push(0);
        assert!(decode_all(&data, 4, 1).is_err());

        // The largest run lengths the headers allow, but not the bytes behind them
        let mut data = Vec::new();
        varint(u64::from(u32::MAX), &mut data);
        assert!(decode_all(&data, 32, 1).is_err());
        let mut dec = HybridDecoder::new(&data, 0).unwrap();
        dec.skip(((1 << 31) - 1) * 8).unwrap();
        assert!(dec.skip(1).is_err());
        let mut data = Vec::new();
        varint(u64::from(u32::MAX - 1), &mut data);
        data.push(1);
        let mut dec = HybridDecoder::new(&data, 1).unwrap();
        dec.skip((1 << 31) - 2).unwrap();
        assert_eq!(
            dec.next_run(usize::MAX).unwrap(),
            Some(Run::Rle { value: 1, len: 1 })
        );
        assert_eq!(dec.next_run(usize::MAX).unwrap(), None);

        // RLE values wider than the bit width, and truncated values
        assert!(decode_all(&[2, 4], 2, 1).is_err());
        assert!(decode_all(&[2, 0xFF, 0x02], 9, 1).is_err());
        assert_eq!(decode_all(&[2, 0xFF, 0x01], 9, 1).unwrap(), [0x1FF]);
        assert_eq!(decode_all(&[2, 0xFF, 0x01], 10, 1).unwrap(), [0x1FF]);
        assert!(decode_all(&[2, 0xFF], 10, 1).is_err());
        assert!(decode_all(&[2, 0xFF, 0xFF, 0xFF], 32, 1).is_err());

        // Only zero-length runs
        let data = [1, 1, 1, 0, 2, 0];
        assert!(decode_all(&data, 0, 1).is_err());
        assert!(decode_all(&data, 8, 1).is_err());

        // Zero padding after the values ends the stream
        let mut data = encoded(&[3, 1, 4, 1, 5], 3);
        data.extend_from_slice(&[0, 0, 2, 0xFF, 0x80]);
        assert_eq!(decode_all(&data, 3, 5).unwrap(), [3, 1, 4, 1, 5]);
        let mut dec = HybridDecoder::new(&data, 3).unwrap();
        dec.skip(8).unwrap();
        assert_eq!(dec.next_run(1).unwrap(), None);
        assert_eq!(dec.peek_rle().unwrap(), None);
    }

    #[test]
    fn truncated_and_flipped_streams() {
        let mut rng = StdRng::seed_from_u64(5);
        for bit_width in [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32] {
            let n = 300;
            let values = gen_values(&mut rng, n, bit_width);
            let data = encoded(&values, bit_width);

            for len in 0..data.len() {
                let short = &data[..len];
                let mut dec = HybridDecoder::new(short, bit_width).unwrap();
                let mut out = Vec::new();
                let r = dec.decode(n, &mut out);
                // Values that were decoded are right
                assert_eq!(out[..out.len().min(n)], values[..out.len().min(n)]);
                if r.is_ok() {
                    assert_eq!(out, values);
                }

                let _ = HybridDecoder::new(short, bit_width).unwrap().skip(n);
                let _ = by_runs_checked(short, bit_width);
            }

            for _ in 0..300 {
                let mut bad = data.clone();
                for _ in 0..rng.random_range(1..4) {
                    if bad.is_empty() {
                        break;
                    }
                    let i = rng.random_range(0..bad.len());
                    bad[i] ^= 1 << rng.random_range(0..8);
                }

                let mut dec = HybridDecoder::new(&bad, bit_width).unwrap();
                let _ = dec.decode_checked(n, 17, &mut Vec::new());
                let _ = HybridDecoder::new(&bad, bit_width).unwrap().skip(n * 2);
                if bit_width <= 8 {
                    let _ = HybridDecoder::new(&bad, bit_width)
                        .unwrap()
                        .decode_u8(n, &mut Vec::new());
                }
                if bit_width == 1 {
                    let _ = HybridDecoder::new(&bad, 1)
                        .unwrap()
                        .decode_bits(n, &mut BooleanBufferBuilder::new(0));
                }
                let _ = by_runs_checked(&bad, bit_width);
            }
        }
    }

    /// [`by_runs`] that stops at the first error, and checks the run invariants.
    fn by_runs_checked(data: &[u8], bit_width: u8) -> usize {
        let mut dec = HybridDecoder::new(data, bit_width).unwrap();
        let mut total = 0;
        while let Ok(Some(run)) = dec.next_run(1000) {
            if let Run::BitPacked { data, offset, len } = run {
                assert!(offset < 8);
                assert_eq!(
                    Some(data.len()),
                    crate::bitpack::packed_len(offset + len, bit_width)
                );
            }
            total += run.len();
        }
        total
    }

    #[test]
    fn peek_rle_consumes_nothing() {
        let mut data = Vec::new();
        varint(1, &mut data);
        rle(&mut data, 10, 5, 3);
        packed(&mut data, &[1, 2, 3, 4, 5, 6, 7, 0], 3);
        let mut dec = HybridDecoder::new(&data, 3).unwrap();
        assert_eq!(dec.peek_rle().unwrap(), Some((5, 10)));
        dec.skip(4).unwrap();
        assert_eq!(dec.peek_rle().unwrap(), Some((5, 6)));
        dec.skip(6).unwrap();
        assert_eq!(dec.peek_rle().unwrap(), None);
        let mut out = Vec::new();
        dec.decode(8, &mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 0]);
        assert_eq!(dec.peek_rle().unwrap(), None);
    }
}
