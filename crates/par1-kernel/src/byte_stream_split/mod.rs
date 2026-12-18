//! `BYTE_STREAM_SPLIT` encoding and decoding for `FLOAT`, `DOUBLE`, `INT32`,
//! `INT64`, and `FIXED_LEN_BYTE_ARRAY`.
//!
//! A page of `n` values of `width` bytes is stored transposed into `width`
//! contiguous byte planes: stream `k` holds byte `k` of every value at offset
//! `k * n`. Because every plane has fixed stride `1`, [`ByteStreamSplitDecoder`]
//! supports both dense interleaving (AVX2 on `x86_64` and auto-vectorized
//! portable paths for 4- and 8-byte values) and O(1) direct plane gathering for
//! sparse row selections without decoding skipped rows.
//!
//! # Example
//!
//! ```
//! use par1_kernel::byte_stream_split::{ByteStreamSplitDecoder, ByteStreamSplitEncoder};
//!
//! let input = [1.5_f32, -2.25, 3.75, 0.0];
//! let mut enc = ByteStreamSplitEncoder::try_new(size_of::<f32>())?;
//! let mut page = Vec::new();
//! enc.begin(&mut page, input.len());
//! enc.put_values(&mut page, &input)?;
//! enc.finish()?;
//!
//! let mut dec = ByteStreamSplitDecoder::try_new(&page, size_of::<f32>())?;
//! let mut decoded = Vec::new();
//! dec.decode::<f32>(input.len(), &mut decoded)?;
//! assert_eq!(decoded, input);
//! # Ok::<(), par1_format::errors::ParquetError>(())
//! ```

pub mod decode;

use crate::plain::PlainValue;
use par1_format::errors::{ParquetError, Result};

pub use decode::{BoundByteStreamSplit, ByteStreamSplitDecoder, ByteStreamSplitState};

/// Values converted per call of the kernel by [`ByteStreamSplitEncoder::put_map`].
const CHUNK: usize = 256;

/// Encoder of pages of `BYTE_STREAM_SPLIT` values of `width` bytes each.
///
/// Stream `k` of a page of `n` values starts at byte `k * n`, so the number
/// of values is given first: [`Self::begin`] sizes the page in `out`, any
/// number of [`Self::put`], [`Self::put_values`] or [`Self::put_map`]
/// scatter runs of values into it, and [`Self::finish`] checks the count.
#[derive(Debug, Clone)]
pub struct ByteStreamSplitEncoder {
    width: usize,
    /// Position of the page in `out`.
    start: usize,
    count: usize,
    written: usize,
}

impl ByteStreamSplitEncoder {
    /// An encoder of values of `width` (at least 1) bytes.
    pub fn try_new(width: usize) -> Result<Self> {
        if width == 0 {
            return Err(ParquetError::general(
                "BYTE_STREAM_SPLIT of zero-width values",
            ));
        }

        Ok(Self {
            width,
            start: 0,
            count: 0,
            written: 0,
        })
    }

    /// Width of each encoded value in bytes.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The bytes of a page of `num_values` values, exactly.
    pub fn max_encoded_len(&self, num_values: usize) -> usize {
        num_values.saturating_mul(self.width)
    }

    /// Starts a page of `num_values` values at the end of `out`.
    pub fn begin(&mut self, out: &mut Vec<u8>, num_values: usize) {
        self.start = out.len();
        self.count = num_values;
        self.written = 0;
        out.resize(self.start + num_values * self.width, 0);
    }

    /// Appends the values of `width` bytes each, little-endian, of `values`.
    pub fn put(&mut self, out: &mut [u8], values: &[u8]) -> Result<()> {
        let w = self.width;
        let n = values.len() / w;
        let end = self.start + self.count * w;

        if !values.len().is_multiple_of(w) || self.written + n > self.count || out.len() != end {
            return Err(ParquetError::general_fmt(format_args!(
                "BYTE_STREAM_SPLIT page of {} values of {w} bytes got {} more bytes after {} values",
                self.count,
                values.len(),
                self.written
            )));
        }

        if n == 0 {
            return Ok(());
        }

        let page = &mut out[self.start..end];
        let (count, at) = (self.count, self.written);

        match w {
            1 => page[at..at + n].copy_from_slice(values),
            2 => split2(values, page, count, at),
            4 => split4(values, page, count, at),
            8 => split8(values, page, count, at),
            16 => split::<16>(values, page, count, at),
            _ => split_any(values, page, w, count, at),
        }

        self.written += n;

        Ok(())
    }

    /// Appends `values`, whose type has the width of the encoder.
    pub fn put_values<T: PlainValue>(&mut self, out: &mut [u8], values: &[T]) -> Result<()> {
        if size_of::<T>() != self.width {
            return Err(width_mismatch(self.width, size_of::<T>()));
        }

        let bytes = T::le_slice(values)
            .ok_or_else(|| ParquetError::nyi("BYTE_STREAM_SPLIT on big-endian targets"))?;
        self.put(out, bytes)
    }

    /// Appends `map(v)`, the little-endian bytes of a value, for each of
    /// `values`.
    pub fn put_map<S: Copy, const W: usize>(
        &mut self,
        out: &mut [u8],
        values: &[S],
        map: impl Fn(S) -> [u8; W],
    ) -> Result<()> {
        if W != self.width {
            return Err(width_mismatch(self.width, W));
        }
        let mut buf = [[0u8; W]; CHUNK];
        for chunk in values.chunks(CHUNK) {
            for (b, &v) in buf.iter_mut().zip(chunk) {
                *b = map(v);
            }
            self.put(out, buf[..chunk.len()].as_flattened())?;
        }
        Ok(())
    }

    /// Ends the page. Returns an error, leaving an invalid page, if the
    /// number of values differs from the one given to [`Self::begin`].
    pub fn finish(&mut self) -> Result<()> {
        let (count, written) = (self.count, self.written);
        self.count = 0;
        self.written = 0;

        if count != written {
            return Err(ParquetError::general_fmt(format_args!(
                "BYTE_STREAM_SPLIT page of {count} values got {written}"
            )));
        }

        Ok(())
    }
}

fn width_mismatch(width: usize, got: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "BYTE_STREAM_SPLIT of {width}-byte values got {got}-byte values"
    ))
}

/// Writes byte `k` of value `i` of `src` to `page[k * count + at + i]`.
#[inline(never)]
fn split<const W: usize>(src: &[u8], page: &mut [u8], count: usize, at: usize) {
    let n = src.len() / W;
    let mut rows = page.chunks_exact_mut(count);
    let mut streams: [&mut [u8]; W] =
        std::array::from_fn(|_| &mut rows.next().unwrap()[at..at + n]);
    let (values, _) = src.as_chunks::<W>();
    let (groups, tail) = values.as_chunks::<16>();

    for (g, group) in groups.iter().enumerate() {
        for (k, stream) in streams.iter_mut().enumerate() {
            let lane: [u8; 16] = std::array::from_fn(|j| group[j][k]);
            stream[16 * g..16 * g + 16].copy_from_slice(&lane);
        }
    }

    let done = 16 * groups.len();

    for (i, v) in tail.iter().enumerate() {
        for (k, stream) in streams.iter_mut().enumerate() {
            stream[done + i] = v[k];
        }
    }
}

#[inline(never)]
fn split4(src: &[u8], page: &mut [u8], count: usize, at: usize) {
    let n = src.len() / 4;
    let (s0, rest) = page.split_at_mut(count);
    let (s1, rest) = rest.split_at_mut(count);
    let (s2, s3) = rest.split_at_mut(count);
    let (values, _) = src.as_chunks::<4>();

    for ((((v, a), b), c), d) in values
        .iter()
        .zip(&mut s0[at..at + n])
        .zip(&mut s1[at..at + n])
        .zip(&mut s2[at..at + n])
        .zip(&mut s3[at..at + n])
    {
        *a = v[0];
        *b = v[1];
        *c = v[2];
        *d = v[3];
    }
}

#[inline(never)]
fn split2(src: &[u8], page: &mut [u8], count: usize, at: usize) {
    let n = src.len() / 2;
    let (s0, s1) = page.split_at_mut(count);
    let (values, _) = src.as_chunks::<2>();

    for ((v, a), b) in values
        .iter()
        .zip(&mut s0[at..at + n])
        .zip(&mut s1[at..at + n])
    {
        *a = v[0];
        *b = v[1];
    }
}

/// Values per block of [`split8`].
const BLOCK8: usize = 256;

/// [`split`] for 8-byte values in two passes per block, which LLVM turns into
/// 4-way and 2-way de-interleaving loads: the 4-byte halves of the values
/// split into 4 streams of byte pairs, then each of those into 2 streams.
#[inline(never)]
fn split8(src: &[u8], page: &mut [u8], count: usize, at: usize) {
    let n = src.len() / 8;
    let mut rows = page.chunks_exact_mut(count);
    let mut streams: [&mut [u8]; 8] =
        std::array::from_fn(|_| &mut rows.next().unwrap()[at..at + n]);
    let mut pairs = [[0u8; 2 * BLOCK8]; 4];
    for (b, block) in src.chunks(8 * BLOCK8).enumerate() {
        let len = block.len() / 8;
        let [p0, p1, p2, p3] = &mut pairs;
        let (halves, _) = block.as_chunks::<4>();

        for ((((h, a), b), c), d) in halves
            .iter()
            .zip(p0.iter_mut())
            .zip(p1.iter_mut())
            .zip(p2.iter_mut())
            .zip(p3.iter_mut())
        {
            *a = h[0];
            *b = h[1];
            *c = h[2];
            *d = h[3];
        }

        let at = b * BLOCK8;
        let (low, high) = streams.split_at_mut(4);

        for ((p, lo), hi) in pairs.iter().zip(low).zip(high) {
            let (p, _) = p[..2 * len].as_chunks::<2>();

            for ((pair, l), h) in p
                .iter()
                .zip(&mut lo[at..at + len])
                .zip(&mut hi[at..at + len])
            {
                *l = pair[0];
                *h = pair[1];
            }
        }
    }
}

/// [`split`] for any width.
fn split_any(src: &[u8], page: &mut [u8], width: usize, count: usize, at: usize) {
    let n = src.len() / width;

    for (k, stream) in page.chunks_exact_mut(count).enumerate() {
        for (d, v) in stream[at..at + n].iter_mut().zip(src.chunks_exact(width)) {
            *d = v[k];
        }
    }
}
