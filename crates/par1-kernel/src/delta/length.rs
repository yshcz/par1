//! `DELTA_LENGTH_BYTE_ARRAY` encoding of byte arrays: the lengths of the
//! values `DELTA_BINARY_PACKED`, then the values back to back.

use arrow_array::OffsetSizeTrait;
use par1_format::errors::{ParquetError, Result};

use super::binary_packed::{DeltaBitPackEncoder, DeltaLayout};
use crate::plain::bytes::{Pairs, Spans, Window, check_offsets, check_pairs};

/// Lengths converted per call of the length encoder.
const CHUNK: usize = 256;

/// Encoder of pages of `DELTA_LENGTH_BYTE_ARRAY` values.
///
/// The lengths precede the bytes, so the values of a page are appended in two
/// passes over the same runs, in any number of runs: first
/// [`Self::put_lengths`] of every run, which reads only offsets, then
/// [`Self::put_bytes`] of every run, one copy per run of an offsets window.
/// The `_pairs` and `_slices` variants take value ranges and separate values.
/// Both passes append to the same `out`.
#[derive(Debug, Clone)]
pub struct DeltaLengthEncoder {
    lengths: DeltaBitPackEncoder<i32>,
    /// Bytes of the finished lengths, once the bytes are being appended.
    lengths_len: Option<usize>,
    /// Sum of the lengths so far, and bytes appended so far.
    expected: usize,
    appended: usize,
}

impl DeltaLengthEncoder {
    /// Creates an encoder with the given block layout for value lengths.
    pub fn new(layout: DeltaLayout) -> Self {
        Self {
            lengths: DeltaBitPackEncoder::new(layout),
            lengths_len: None,
            expected: 0,
            appended: 0,
        }
    }

    /// Upper bound of the bytes of a page of `num_values` values of
    /// `data_bytes` bytes in total.
    pub fn max_encoded_len(&self, num_values: usize, data_bytes: usize) -> usize {
        self.lengths
            .max_encoded_len(num_values)
            .saturating_add(data_bytes)
    }

    /// Starts a page of `num_values` values, dropping any unfinished page.
    pub fn begin(&mut self, num_values: usize) {
        self.lengths.begin(num_values);
        self.lengths_len = None;
        self.expected = 0;
        self.appended = 0;
    }

    /// Upper bound of the page's bytes for the lengths appended so far,
    /// within one block of the length encoder of the actual size (see
    /// [`DeltaBitPackEncoder::estimated_len`]).
    pub fn estimated_len(&self) -> usize {
        self.lengths_len
            .unwrap_or_else(|| self.lengths.estimated_len())
            + self.expected
    }

    /// Appends the lengths of the values `data[offsets[i]..offsets[i + 1]]`.
    pub fn put_lengths<O: OffsetSizeTrait>(
        &mut self,
        out: &mut Vec<u8>,
        offsets: &[O],
        data: &[u8],
    ) -> Result<()> {
        check_offsets(offsets, data)?;
        self.put_spans(out, Window(offsets))
    }

    /// Appends the lengths of the values `data[s..e]` of `pairs`.
    pub fn put_lengths_pairs(
        &mut self,
        out: &mut Vec<u8>,
        pairs: &[[u32; 2]],
        data: &[u8],
    ) -> Result<()> {
        check_pairs(pairs, data)?;
        self.put_spans(out, Pairs(pairs))
    }

    fn put_spans<S: Spans>(&mut self, out: &mut Vec<u8>, spans: S) -> Result<()> {
        if self.lengths_len.is_some() {
            return Err(ParquetError::General(
                "DELTA_LENGTH_BYTE_ARRAY lengths after bytes".to_string(),
            ));
        }

        let total = spans.data_len();

        if total > i32::MAX as usize && spans.iter().any(|(s, e)| e - s > i32::MAX as usize) {
            return Err(ParquetError::General(
                "byte array value longer than i32::MAX bytes".to_string(),
            ));
        }

        let mut buf = [0i32; CHUNK];
        let n = spans.count();
        let mut i = 0;
        while i < n {
            let end = n.min(i + CHUNK);

            for (b, (s, e)) in buf.iter_mut().zip(spans.sub(i, end).iter()) {
                *b = (e - s) as i32;
            }

            self.lengths.put(out, &buf[..end - i]);
            i = end;
        }

        self.expected += total;

        Ok(())
    }

    /// Appends the lengths of `values`, for values that are not in one
    /// buffer, such as those of a view array.
    pub fn put_lengths_slices<'a>(
        &mut self,
        out: &mut Vec<u8>,
        values: impl IntoIterator<Item = &'a [u8]>,
    ) -> Result<()> {
        if self.lengths_len.is_some() {
            return Err(ParquetError::General(
                "DELTA_LENGTH_BYTE_ARRAY lengths after bytes".to_string(),
            ));
        }

        let mut buf = [0i32; CHUNK];
        let mut k = 0;
        for value in values {
            if value.len() > i32::MAX as usize {
                return Err(ParquetError::General(
                    "byte array value longer than i32::MAX bytes".to_string(),
                ));
            }

            buf[k] = value.len() as i32;
            self.expected += value.len();
            k += 1;

            if k == CHUNK {
                self.lengths.put(out, &buf);
                k = 0;
            }
        }

        self.lengths.put(out, &buf[..k]);

        Ok(())
    }

    /// Appends `values`, finishing the lengths on the first call.
    pub fn put_bytes_slices<'a>(
        &mut self,
        out: &mut Vec<u8>,
        values: impl IntoIterator<Item = &'a [u8]>,
    ) -> Result<()> {
        self.finish_lengths(out)?;

        for value in values {
            out.extend_from_slice(value);
            self.appended += value.len();
        }

        Ok(())
    }

    fn finish_lengths(&mut self, out: &mut Vec<u8>) -> Result<()> {
        if self.lengths_len.is_none() {
            let estimate = self.lengths.estimated_len();
            let start = out.len();
            self.lengths.finish(out)?;
            debug_assert!(out.len() - start <= estimate);
            self.lengths_len = Some(out.len() - start);
        }

        Ok(())
    }

    /// Appends the values `data[offsets[i]..offsets[i + 1]]`, finishing the
    /// lengths on the first call.
    pub fn put_bytes<O: OffsetSizeTrait>(
        &mut self,
        out: &mut Vec<u8>,
        offsets: &[O],
        data: &[u8],
    ) -> Result<()> {
        let (first, last) = check_offsets(offsets, data)?;
        self.finish_lengths(out)?;
        out.extend_from_slice(&data[first..last]);
        self.appended += last - first;
        Ok(())
    }

    /// Appends the values `data[s..e]` of `pairs`, finishing the lengths on
    /// the first call.
    pub fn put_bytes_pairs(
        &mut self,
        out: &mut Vec<u8>,
        pairs: &[[u32; 2]],
        data: &[u8],
    ) -> Result<()> {
        check_pairs(pairs, data)?;
        self.finish_lengths(out)?;
        for &[s, e] in pairs {
            append_value(out, data, s as usize, e as usize);
        }
        self.appended += Pairs(pairs).data_len();
        Ok(())
    }

    /// Writes the rest of the page. Returns an error, leaving an invalid
    /// page, unless the values match those of the lengths, and their number
    /// the one given to [`Self::begin`].
    pub fn finish(&mut self, out: &mut Vec<u8>) -> Result<()> {
        self.finish_lengths(out)?;
        let ok = self.appended == self.expected;
        self.begin(0);

        if !ok {
            return Err(ParquetError::General(
                "DELTA_LENGTH_BYTE_ARRAY bytes differ from the lengths".to_string(),
            ));
        }

        Ok(())
    }

    /// Writes a page of the values of an offsets window.
    pub fn encode<O: OffsetSizeTrait>(
        &mut self,
        out: &mut Vec<u8>,
        offsets: &[O],
        data: &[u8],
    ) -> Result<()> {
        self.begin(offsets.len().saturating_sub(1));
        self.put_lengths(out, offsets, data)?;
        self.put_bytes(out, offsets, data)?;
        self.finish(out)
    }
}

/// Appends `data[s..e]` to `out`, with one 16-byte copy when it is short.
#[inline(always)]
pub(super) fn append_value(out: &mut Vec<u8>, data: &[u8], s: usize, e: usize) {
    if e - s <= 16 && s + 16 <= data.len() {
        let at = out.len();
        out.extend_from_slice(&data[s..s + 16]);
        out.truncate(at + e - s);
    } else {
        out.extend_from_slice(&data[s..e]);
    }
}
