//! `BOOLEAN` columns: PLAIN bit-packed values, or `RLE`. Booleans have no
//! dictionary encoding, and default to PLAIN in Data Page v1 and `RLE` in v2
//! unless the properties select an encoding.
//!
//! PLAIN booleans are LSB-first like Arrow bitmaps, so the values of a run
//! without nulls are a byte copy, or a shifted copy of 64-bit words when
//! unaligned. With nulls, each 64-bit word of values is compacted to its
//! valid bits with a branch-free parallel bit extraction. `RLE` pages take
//! the same words. The statistics follow from counting set bits.

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::statistics::Statistics;
use par1_format::types::Encoding;
use par1_ir::IrColumn;
use par1_ir::bit::{BitChunks, count_set_bits};
use par1_ir::column::{ColumnData, Values};

use super::Segment;
use super::bloom::{ChunkHashes, ChunkSummary};
use super::encoding::fallback_encoding;
use super::values::{PageStats, Step, ValueEncoder, ValuesPage, page_row_limit, plain_page_rows};
use crate::properties::{EnabledStatistics, WriterProperties};
use crate::stats::{IndexOrder, bytes_greater};
use par1_kernel::bitpack::low_bits;
use par1_kernel::rle::RleBoolEncoder;

/// Encoder of the values of a `BOOLEAN` column.
#[derive(Debug)]
pub(crate) struct BoolEncoder {
    page_rows: usize,
    /// `None` for PLAIN.
    rle: Option<RleBoolEncoder>,
    statistics: EnabledStatistics,
    header_statistics: bool,
    /// Whether the chunk has a false and a true value.
    chunk: Option<(bool, bool)>,
    hashes: Option<Box<ChunkHashes>>,
}

impl BoolEncoder {
    pub(crate) fn try_new(descr: &ColumnDescriptor, props: &WriterProperties) -> Result<Self> {
        let path = descr.path();
        let statistics = props.statistics_enabled(path);
        let (rle, page_rows) = match fallback_encoding(descr, props) {
            Encoding::PLAIN => (None, plain_page_rows(props, path, 1)),
            Encoding::RLE => {
                // Pages within the size limit even if every run is short
                let limit = props.column_data_page_size_limit(path);
                let fits = (limit.saturating_sub(6) / 2).saturating_mul(8).max(1);
                let rows = fits.min(page_row_limit(props, path));
                (Some(RleBoolEncoder::new()), rows)
            }
            e => {
                return Err(ParquetError::NYI(format!(
                    "par1 cannot write BOOLEAN as {e}"
                )));
            }
        };

        Ok(Self {
            page_rows,
            rle,
            statistics,
            header_statistics: statistics == EnabledStatistics::Page
                && props.write_page_header_statistics(path),
            chunk: None,
            hashes: None,
        })
    }
}

fn downcast_bool(array: &IrColumn) -> Result<&Values<u8>> {
    match array.data() {
        ColumnData::Boolean(values) => Ok(values),
        _ => Err(ParquetError::InvalidInput(
            "expected Boolean leaf storage".into(),
        )),
    }
}

impl ValueEncoder for BoolEncoder {
    fn uses_native_input(&self) -> bool {
        true
    }

    fn check_array(&mut self, array: &super::PreparedInput) -> Result<()> {
        downcast_bool(array.native()?).map(drop)
    }

    fn page_rows(&self) -> usize {
        self.page_rows
    }

    fn step(
        &mut self,
        array: &super::PreparedInput,
        offset: usize,
        rows: usize,
        _force: bool,
    ) -> Result<Step> {
        let array = array.native()?;
        Ok(Step::Took {
            rows,
            values: array.nulls().map_or(Ok(rows), |nulls| {
                nulls
                    .mask()
                    .window(offset, rows)
                    .map(|mask| mask.valid_count())
            })?,
        })
    }

    /// The most bits per value of an `RLE` page.
    fn plain_value_bits(&self) -> u64 {
        if self.rle.is_some() { 2 } else { 1 }
    }

    fn estimated_page_bytes(&self, values: usize) -> usize {
        match self.rle {
            None => values.div_ceil(8),
            Some(_) => RleBoolEncoder::max_encoded_len(values),
        }
    }

    fn header_value_len(&self) -> Option<usize> {
        self.header_statistics.then_some(1)
    }

    fn index_order(&self) -> IndexOrder {
        bytes_greater
    }

    fn encode_page(
        &mut self,
        segments: &[Segment],
        null_count: usize,
        out: &mut Vec<u8>,
    ) -> Result<ValuesPage> {
        let (valid, ones) = match &mut self.rle {
            None => encode_plain(segments, out)?,
            Some(rle) => encode_rle(rle, segments, out)?,
        };

        // Each value hashes alike, so each is inserted once.
        if let Some(hashes) = &mut self.hashes {
            if ones > 0 {
                hashes.insert_bool(true)?;
            }

            if ones < valid {
                hashes.insert_bool(false)?;
            }
        }

        let stats = (self.statistics != EnabledStatistics::None && valid > 0).then(|| {
            // The page has a false value unless all are true
            let (min, max) = (ones == valid, ones > 0);
            let (has_false, has_true) = self.chunk.unwrap_or((false, false));
            self.chunk = Some((has_false || !min, has_true || max));
            let header = self.header_statistics.then(|| {
                Statistics::new(Some(min.into()), Some(max.into()))
                    .with_null_count(Some(null_count as u64))
            });

            PageStats {
                min: vec![u8::from(min)],
                max: vec![u8::from(max)],
                nan_count: None,
                header,
            }
        });

        Ok(ValuesPage {
            encoding: match self.rle {
                None => Encoding::PLAIN,
                Some(_) => Encoding::RLE,
            },
            stats,
            unencoded_bytes: None,
        })
    }

    fn borrow_page<'a>(
        &mut self,
        segments: &'a [Segment],
        null_count: usize,
    ) -> Result<Option<(&'a [u8], ValuesPage)>> {
        if self.rle.is_some() {
            return Ok(None);
        }

        let [s] = segments else {
            return Ok(None);
        };

        if s.nulls > 0 {
            return Ok(None);
        }

        let array = s.array.native()?;
        let values = downcast_bool(array)?;
        let start = array.offset() + s.offset;

        if !start.is_multiple_of(8) || !s.len.is_multiple_of(8) {
            return Ok(None);
        }

        let Some(bytes) = values.bytes().get(start / 8..(start + s.len) / 8) else {
            return Ok(None);
        };
        let valid = s.len;
        let ones = count_ones(bytes);

        if let Some(hashes) = &mut self.hashes {
            if ones > 0 {
                hashes.insert_bool(true)?;
            }

            if ones < valid {
                hashes.insert_bool(false)?;
            }
        }

        let stats = (self.statistics != EnabledStatistics::None && valid > 0).then(|| {
            let (min, max) = (ones == valid, ones > 0);
            let (has_false, has_true) = self.chunk.unwrap_or((false, false));
            self.chunk = Some((has_false || !min, has_true || max));
            let header = self.header_statistics.then(|| {
                Statistics::new(Some(min.into()), Some(max.into()))
                    .with_null_count(Some(null_count as u64))
            });

            PageStats {
                min: vec![u8::from(min)],
                max: vec![u8::from(max)],
                nan_count: None,
                header,
            }
        });

        Ok(Some((
            bytes,
            ValuesPage {
                encoding: Encoding::PLAIN,
                stats,
                unencoded_bytes: None,
            },
        )))
    }

    fn take_chunk_statistics(
        &mut self,
        null_count: u64,
        signed: bool,
        distinct: Option<u64>,
    ) -> Statistics {
        let (min, max) = match self.chunk.take() {
            Some((has_false, has_true)) => (Some(!has_false), Some(has_true)),
            None => (None, None),
        };

        let (min, max) = (min.map(bool::into), max.map(bool::into));
        let encoding = if signed {
            par1_format::statistics::MinMaxEncoding::CurrentAndDeprecated
        } else {
            par1_format::statistics::MinMaxEncoding::Current
        };
        Statistics::new(min, max)
            .with_distinct_count(distinct)
            .with_null_count(Some(null_count))
            .with_min_max_encoding(encoding)
    }

    fn set_hashes(&mut self, hashes: Box<ChunkHashes>) {
        self.hashes = Some(hashes);
    }

    fn hashes(&self) -> Option<&ChunkHashes> {
        self.hashes.as_deref()
    }

    fn take_summary(&mut self, bloom: bool) -> Result<ChunkSummary> {
        match &mut self.hashes {
            Some(hashes) => hashes.finish(bloom, None, |_| Ok(())),
            None => Ok(ChunkSummary::default()),
        }
    }

    fn reset(&mut self) {
        self.chunk = None;
        if let Some(hashes) = &mut self.hashes {
            hashes.clear();
        }
    }
}

/// Appends the PLAIN encoding of the valid values of `segments` to `out`,
/// and returns how many there are and how many of them are true.
fn encode_plain(segments: &[Segment], out: &mut Vec<u8>) -> Result<(usize, usize)> {
    let mut bits = BitAppender::new(out);
    for s in segments {
        let array = s.array.native()?;
        let values = downcast_bool(array)?.bytes();
        let start = array.offset() + s.offset;

        match array
            .nulls()
            .map(par1_ir::IrNulls::mask)
            .filter(|_| s.nulls > 0)
        {
            None => bits.copy(values, start, s.len),
            Some(n) => bits.compact(values, n.bytes(), start, n.offset() + s.offset, s.len),
        }
    }

    Ok(bits.finish())
}

/// Appends the `RLE` encoding of the valid values of `segments` to `out`,
/// and returns how many there are and how many of them are true.
fn encode_rle(
    rle: &mut RleBoolEncoder,
    segments: &[Segment],
    out: &mut Vec<u8>,
) -> Result<(usize, usize)> {
    rle.begin(out);
    let mut ones = 0;
    for s in segments {
        let array = s.array.native()?;
        let values = downcast_bool(array)?.bytes();
        let start = array.offset() + s.offset;

        match array
            .nulls()
            .map(par1_ir::IrNulls::mask)
            .filter(|_| s.nulls > 0)
        {
            None => {
                rle.push_bitmap(out, values, start, s.len);
                ones += count_set_bits(values, start, s.len);
            }
            Some(n) => {
                let v = BitChunks::new(values, start, s.len);
                let m = BitChunks::new(n.bytes(), n.offset() + s.offset, s.len);
                let words = v.iter().zip(m.iter());
                let last = (v.remainder_bits(), m.remainder_bits());

                for (v, m) in words.chain(std::iter::once(last)).filter(|w| w.1 != 0) {
                    let bits = compress(v, m);
                    ones += bits.count_ones() as usize;
                    rle.push_bits(out, bits, m.count_ones());
                }
            }
        }
    }

    let valid = rle.len();
    rle.finish(out);

    Ok((valid, ones))
}

/// Appends bits LSB-first to a byte buffer, in 64-bit words.
struct BitAppender<'a> {
    out: &'a mut Vec<u8>,
    /// The last `len` (< 64) bits, not yet written.
    acc: u64,
    len: u32,
    /// Bits appended, and how many of them are set.
    total: usize,
    ones: usize,
}

impl<'a> BitAppender<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            acc: 0,
            len: 0,
            total: 0,
            ones: 0,
        }
    }

    /// Appends the low `n` bits of `bits`, whose higher bits are zero.
    #[inline(always)]
    fn push(&mut self, bits: u64, n: u32) {
        debug_assert!(n <= 64 && (n == 64 || bits >> n == 0));
        self.total += n as usize;
        self.ones += bits.count_ones() as usize;
        let have = self.len;
        self.acc |= bits << have;
        let total = have + n;

        if total >= 64 {
            self.out.extend_from_slice(&self.acc.to_le_bytes());
            // `have` < 64, and bits past `n` are zero
            self.acc = if have == 0 { 0 } else { bits >> (64 - have) };
            self.len = total - 64;
        } else {
            self.len = total;
        }
    }

    /// Appends the `len` bits of `buf` from bit `offset`.
    fn copy(&mut self, buf: &[u8], offset: usize, len: usize) {
        if self.len == 0 && offset.is_multiple_of(8) {
            let bytes = &buf[offset / 8..][..len / 8];
            self.out.extend_from_slice(bytes);
            self.total += 8 * bytes.len();
            self.ones += count_ones(bytes);
            let rest = (len % 8) as u32;

            if rest > 0 {
                self.push(u64::from(buf[(offset + len) / 8]) & low_bits(rest), rest);
            }

            return;
        }

        let chunks = BitChunks::new(buf, offset, len);

        for word in &chunks {
            self.push(word, 64);
        }

        let rest = chunks.remainder_len() as u32;

        if rest > 0 {
            self.push(chunks.remainder_bits(), rest);
        }
    }

    /// Appends the bits of `values` from bit `offset` whose bit in `valid`
    /// from bit `valid_offset` is set, of `len` bits each.
    fn compact(
        &mut self,
        values: &[u8],
        valid: &[u8],
        offset: usize,
        valid_offset: usize,
        len: usize,
    ) {
        let v = BitChunks::new(values, offset, len);
        let m = BitChunks::new(valid, valid_offset, len);

        for (v, m) in v.iter().zip(m.iter()) {
            match m {
                0 => {}
                u64::MAX => self.push(v, 64),
                m => self.push(compress(v, m), m.count_ones()),
            }
        }

        let rest = v.remainder_len();

        if rest > 0 {
            let m = m.remainder_bits();
            self.push(compress(v.remainder_bits(), m), m.count_ones());
        }
    }

    /// Writes the pending bits, zero-padded to a byte, and returns how many
    /// bits were appended and how many of them are set.
    fn finish(self) -> (usize, usize) {
        let bytes = self.len.div_ceil(8) as usize;
        self.out.extend_from_slice(&self.acc.to_le_bytes()[..bytes]);
        (self.total, self.ones)
    }
}

fn count_ones(bytes: &[u8]) -> usize {
    let (words, rest) = bytes.as_chunks::<8>();
    let words: usize = words
        .iter()
        .map(|w| u64::from_le_bytes(*w).count_ones() as usize)
        .sum();

    words + rest.iter().map(|b| b.count_ones() as usize).sum::<usize>()
}

/// The bits of `x` where `m` is set, moved to the low end in order: the
/// `compress` of Hacker's Delight (7-4), in six rounds of shifts and masks.
#[inline(always)]
fn compress(x: u64, mut m: u64) -> u64 {
    let mut x = x & m;
    let mut mk = !m << 1;
    for i in 0..6 {
        let mut mp = mk ^ (mk << 1);
        mp ^= mp << 2;
        mp ^= mp << 4;
        mp ^= mp << 8;
        mp ^= mp << 16;
        mp ^= mp << 32;
        let mv = mp & m;
        m = (m ^ mv) | (mv >> (1 << i));
        let t = x & mv;
        x = (x ^ t) | (t >> (1 << i));
        mk &= !mp;
    }

    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;

    fn reference_compress(x: u64, m: u64) -> u64 {
        let mut out = 0;
        let mut k = 0;
        for i in 0..64 {
            if (m >> i) & 1 == 1 {
                out |= ((x >> i) & 1) << k;
                k += 1;
            }
        }

        out
    }

    #[test]
    fn compress_matches_reference() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..20_000 {
            let x: u64 = rng.random();
            let m: u64 = match rng.random_range(0..4) {
                0 => rng.random(),
                1 => rng.random::<u64>() & rng.random::<u64>(),
                2 => !(1 << rng.random_range(0..64)),
                _ => rng.random::<u64>() | rng.random::<u64>(),
            };

            assert_eq!(compress(x, m), reference_compress(x, m));
        }

        assert_eq!(compress(u64::MAX, 0), 0);
        assert_eq!(compress(u64::MAX, u64::MAX), u64::MAX);
    }

    fn bitmap(bits: &[bool]) -> Vec<u8> {
        let mut out = vec![0u8; bits.len().div_ceil(8) + 1];
        for (i, b) in bits.iter().enumerate() {
            out[i / 8] |= u8::from(*b) << (i % 8);
        }
        out
    }

    #[test]
    fn appends_match_reference() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..3000 {
            let mut out = vec![0xAB];
            let mut appender = BitAppender::new(&mut out);
            let mut expected = vec![];
            for _ in 0..rng.random_range(0..5) {
                let len = rng.random_range(0..300);
                let offset = rng.random_range(0..70);
                let values: Vec<bool> = (0..offset + len).map(|_| rng.random()).collect();
                let density = [0.0, 0.1, 0.5, 1.0][rng.random_range(0..4)];
                let valid: Vec<bool> = (0..offset + len)
                    .map(|_| !rng.random_bool(density))
                    .collect();

                let valid_offset = rng.random_range(0..=offset);

                if rng.random_bool(0.5) {
                    appender.copy(&bitmap(&values), offset, len);
                    expected.extend_from_slice(&values[offset..]);
                } else {
                    // Validity starting at another offset than the values
                    let shifted = &valid[offset - valid_offset..];
                    appender.compact(
                        &bitmap(&values),
                        &bitmap(shifted),
                        offset,
                        valid_offset,
                        len,
                    );

                    for i in 0..len {
                        if shifted[valid_offset + i] {
                            expected.push(values[offset + i]);
                        }
                    }
                }
            }

            let (total, ones) = appender.finish();
            assert_eq!(total, expected.len());
            assert_eq!(ones, expected.iter().filter(|b| **b).count());
            let mut packed = bitmap(&expected);
            packed.truncate(expected.len().div_ceil(8));
            assert_eq!(out[0], 0xAB);
            assert_eq!(&out[1..], packed.as_slice());
        }
    }
}
