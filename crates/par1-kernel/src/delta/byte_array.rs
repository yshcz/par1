//! `DELTA_BYTE_ARRAY` encoding of byte arrays and fixed-length byte arrays:
//! the length of the prefix each value shares with the previous one and the
//! length of the rest, both `DELTA_BINARY_PACKED`, then the rests back to
//! back.

use par1_format::errors::{ParquetError, Result};
use par1_ir::Offset;

use super::binary_packed::{DeltaBitPackEncoder, DeltaLayout};
use super::length::append_value;
use crate::plain::bytes::{Pairs, Spans, Window, check_offsets, check_pairs};

/// Values whose lengths are passed per call of the length encoders.
const CHUNK: usize = 256;

/// Encoder of pages of `DELTA_BYTE_ARRAY` values.
///
/// For each page: [`Self::begin`] with the number of values, any number of
/// [`Self::put`], [`Self::put_pairs`], [`Self::put_slices`] or
/// [`Self::put_fixed`] of runs of the values, [`Self::finish`]. The prefix lengths, first in the page, go
/// straight to `out`; the suffix lengths and the suffixes, which follow them,
/// are kept in buffers of the encoder until [`Self::finish`] appends them.
///
/// For a page whose number of values is not known up front,
/// [`Self::begin_open`] instead of [`Self::begin`]: the appends then take a
/// staging buffer for the prefix lengths in place of `out`, and
/// [`Self::finish_open`] writes the page from it.
#[derive(Debug, Clone)]
pub struct DeltaByteArrayEncoder {
    prefixes: DeltaBitPackEncoder<i32>,
    suffixes: DeltaBitPackEncoder<i32>,
    suffix_lengths: Vec<u8>,
    suffix_bytes: Vec<u8>,
    /// The last value of the previous run of the page.
    prev: Vec<u8>,
}

impl DeltaByteArrayEncoder {
    /// Creates an encoder with the given block layout for prefix and suffix lengths.
    pub fn new(layout: DeltaLayout) -> Self {
        Self {
            prefixes: DeltaBitPackEncoder::new(layout),
            suffixes: DeltaBitPackEncoder::new(layout),
            suffix_lengths: Vec::new(),
            suffix_bytes: Vec::new(),
            prev: Vec::new(),
        }
    }

    /// Upper bound of the bytes of a page of `num_values` values of
    /// `data_bytes` bytes in total.
    pub fn max_encoded_len(&self, num_values: usize, data_bytes: usize) -> usize {
        self.prefixes
            .max_encoded_len(num_values)
            .saturating_mul(2)
            .saturating_add(data_bytes)
    }

    /// Starts a page of `num_values` values, dropping any unfinished page.
    pub fn begin(&mut self, num_values: usize) {
        self.prefixes.begin(num_values);
        self.suffixes.begin(num_values);
        self.suffix_lengths.clear();
        self.suffix_bytes.clear();
        self.prev.clear();
    }

    /// Starts a page whose number of values is known only at
    /// [`Self::finish_open`], dropping any unfinished page.
    pub fn begin_open(&mut self) {
        self.begin(0);
        self.prefixes.begin_open();
        self.suffixes.begin_open();
    }

    /// Writes a page begun with [`Self::begin_open`] to `out`, from the
    /// buffer `staged` that the appends took, which is left empty.
    pub fn finish_open(&mut self, staged: &mut Vec<u8>, out: &mut Vec<u8>) {
        self.prefixes.finish_open(staged, out);
        out.extend_from_slice(staged);
        staged.clear();
        self.suffixes.finish_open(&mut self.suffix_lengths, out);
        out.extend_from_slice(&self.suffix_lengths);
        out.extend_from_slice(&self.suffix_bytes);
        self.begin(0);
    }

    /// Upper bound of the page's bytes for the values appended so far,
    /// within one block of each length encoder of the actual size (see
    /// [`DeltaBitPackEncoder::estimated_len`]).
    pub fn estimated_len(&self) -> usize {
        self.prefixes.estimated_len() + self.suffixes.estimated_len() + self.suffix_bytes.len()
    }

    /// Appends the values `data[offsets[i]..offsets[i + 1]]`.
    pub fn put<O: Offset>(&mut self, out: &mut Vec<u8>, offsets: &[O], data: &[u8]) -> Result<()> {
        check_offsets(offsets, data)?;
        self.put_spans(out, Window::new(offsets), data)
    }

    /// Appends the values `data[s..e]` of `pairs`.
    pub fn put_pairs(&mut self, out: &mut Vec<u8>, pairs: &[[u32; 2]], data: &[u8]) -> Result<()> {
        check_pairs(pairs, data)?;
        self.put_spans(out, Pairs(pairs), data)
    }

    /// Appends the values of `width` bytes each of `values`.
    pub fn put_fixed(&mut self, out: &mut Vec<u8>, values: &[u8], width: usize) -> Result<()> {
        if width == 0 || width > i32::MAX as usize || !values.len().is_multiple_of(width) {
            return Err(ParquetError::general_fmt(format_args!(
                "invalid fixed-length byte array values: {} bytes of width {width}",
                values.len()
            )));
        }

        self.put_spans(
            out,
            Fixed {
                start: 0,
                count: values.len() / width,
                width,
            },
            values,
        )
    }

    #[inline(always)]
    fn put_spans<S: Spans>(&mut self, out: &mut Vec<u8>, spans: S, data: &[u8]) -> Result<()> {
        let n = spans.count();

        if n == 0 {
            return Ok(());
        }

        if spans.data_len() > i32::MAX as usize
            && spans.iter().any(|(s, e)| e - s > i32::MAX as usize)
        {
            return Err(ParquetError::general(
                "byte array value longer than i32::MAX bytes",
            ));
        }

        let mut prefix_buf = [0i32; CHUNK];
        let mut suffix_buf = [0i32; CHUNK];
        let suffix_bytes = &mut self.suffix_bytes;
        suffix_bytes.reserve(spans.data_len() + 16);
        let mut prev: &[u8] = &self.prev;
        let mut i = 0;
        while i < n {
            let end = n.min(i + CHUNK);
            let lens = prefix_buf.iter_mut().zip(suffix_buf.iter_mut());

            for ((s, e), (p, l)) in spans.sub(i, end).iter().zip(lens) {
                let value = &data[s..e];
                let prefix = common_prefix(prev, value);
                *p = prefix as i32;
                *l = (e - s - prefix) as i32;
                append_value(suffix_bytes, data, s + prefix, e);
                prev = value;
            }

            self.prefixes.put(out, &prefix_buf[..end - i]);
            self.suffixes
                .put(&mut self.suffix_lengths, &suffix_buf[..end - i]);
            i = end;
        }

        let (s, e) = spans.span(n - 1);
        self.prev.clear();
        self.prev.extend_from_slice(&data[s..e]);

        Ok(())
    }

    /// Appends `values`, for values that are not in one buffer, such as
    /// those of a view array.
    pub fn put_slices<'a>(
        &mut self,
        out: &mut Vec<u8>,
        values: impl IntoIterator<Item = &'a [u8]>,
    ) -> Result<()> {
        let mut prefix_buf = [0i32; CHUNK];
        let mut suffix_buf = [0i32; CHUNK];
        let mut prev: &[u8] = &self.prev;
        let mut last = None;
        let mut k = 0;
        for value in values {
            if value.len() > i32::MAX as usize {
                return Err(ParquetError::general(
                    "byte array value longer than i32::MAX bytes",
                ));
            }

            let prefix = common_prefix(prev, value);
            prefix_buf[k] = prefix as i32;
            suffix_buf[k] = (value.len() - prefix) as i32;
            self.suffix_bytes.extend_from_slice(&value[prefix..]);
            prev = value;
            last = Some(value);
            k += 1;

            if k == CHUNK {
                self.prefixes.put(out, &prefix_buf);
                self.suffixes.put(&mut self.suffix_lengths, &suffix_buf);
                k = 0;
            }
        }

        self.prefixes.put(out, &prefix_buf[..k]);
        self.suffixes
            .put(&mut self.suffix_lengths, &suffix_buf[..k]);

        if let Some(last) = last {
            self.prev.clear();
            self.prev.extend_from_slice(last);
        }

        Ok(())
    }

    /// Writes the rest of the page. Returns an error, leaving an invalid
    /// page, if the number of values differs from the one given to
    /// [`Self::begin`].
    pub fn finish(&mut self, out: &mut Vec<u8>) -> Result<()> {
        let prefixes = self.prefixes.finish(out);
        let suffixes = self.suffixes.finish(&mut self.suffix_lengths);
        out.extend_from_slice(&self.suffix_lengths);
        out.extend_from_slice(&self.suffix_bytes);
        self.begin(0);
        prefixes.and(suffixes)
    }

    /// Writes a page of the values of an offsets window.
    pub fn encode<O: Offset>(
        &mut self,
        out: &mut Vec<u8>,
        offsets: &[O],
        data: &[u8],
    ) -> Result<()> {
        self.begin(offsets.len().saturating_sub(1));
        self.put(out, offsets, data)?;
        self.finish(out)
    }
}

/// The values `start..start + count` of `width` bytes each.
#[derive(Debug, Clone, Copy)]
struct Fixed {
    start: usize,
    count: usize,
    width: usize,
}

impl Spans for Fixed {
    #[inline(always)]
    fn count(&self) -> usize {
        self.count
    }

    #[inline(always)]
    fn span(&self, i: usize) -> (usize, usize) {
        let s = (self.start + i) * self.width;
        (s, s + self.width)
    }

    fn sub(&self, start: usize, end: usize) -> Self {
        Self {
            start: self.start + start,
            count: end - start,
            width: self.width,
        }
    }

    fn iter(&self) -> impl Iterator<Item = (usize, usize)> {
        (0..self.count).map(|i| self.span(i))
    }

    fn data_len(&self) -> usize {
        self.count * self.width
    }

    fn start_bound(&self) -> usize {
        (self.start + self.count) * self.width
    }
}

/// Length of the longest common prefix of `a` and `b`, compared 16 and 8
/// bytes at a time.
#[inline(always)]
fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut i = 0;
    while i + 16 <= n {
        let x = u128::from_le_bytes(a[i..i + 16].try_into().unwrap())
            ^ u128::from_le_bytes(b[i..i + 16].try_into().unwrap());

        if x != 0 {
            return i + (x.trailing_zeros() / 8) as usize;
        }

        i += 16;
    }

    if n >= 8 {
        // The bytes before `i` are equal, so the last 8, which may overlap
        // them, find the first difference at or after `i`
        let at = if i + 8 <= n { i } else { n - 8 };
        let x = u64::from_le_bytes(a[at..at + 8].try_into().unwrap())
            ^ u64::from_le_bytes(b[at..at + 8].try_into().unwrap());

        if x != 0 {
            return at + (x.trailing_zeros() / 8) as usize;
        }

        if at + 8 == n {
            return n;
        }

        let at = n - 8;
        let x = u64::from_le_bytes(a[at..].try_into().unwrap())
            ^ u64::from_le_bytes(b[at..].try_into().unwrap());

        return if x == 0 {
            n
        } else {
            at + (x.trailing_zeros() / 8) as usize
        };
    }

    while i < n && a[i] == b[i] {
        i += 1;
    }

    i
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::lengths;

    #[test]
    fn common_prefix_matches_naive() {
        let naive = |a: &[u8], b: &[u8]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
        let base: Vec<u8> = (0..80u8).collect();
        let lens: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33]
        } else {
            lengths(0..48)
        };

        for &la in &lens {
            for &lb in &lens {
                let diffs: Vec<usize> = if cfg!(miri) {
                    let top = la.max(lb);
                    let mut d = vec![
                        0,
                        1,
                        7,
                        8,
                        15,
                        16,
                        la.min(lb).saturating_sub(1),
                        la.min(lb),
                        top,
                    ];
                    d.retain(|&x| x <= top);
                    d.sort_unstable();
                    d.dedup();
                    d
                } else {
                    lengths(0..la.max(lb) + 1)
                };
                for diff in diffs {
                    let a = &base[..la];
                    let mut b = base[..lb].to_vec();

                    if diff < lb {
                        b[diff] ^= 0x40;
                    }

                    assert_eq!(common_prefix(a, &b), naive(a, &b), "{la} {lb} {diff}");
                }
            }
        }
    }
}
