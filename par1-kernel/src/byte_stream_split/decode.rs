//! `BYTE_STREAM_SPLIT` decoding of `FLOAT`, `DOUBLE`, `INT32`, `INT64` and
//! `FIXED_LEN_BYTE_ARRAY` values, under the
//! [decoding contract](crate#decoding-contract).
//!
//! A page of `count` values of `width` bytes is `width` streams of `count`
//! bytes: byte `k` of value `i` is at `k * count + i`. The section must hold a
//! whole number of values, so its length is a multiple of the width, as
//! arrow-rs and Arrow C++ require; the number of values is that of the
//! section, not one of the page header.
//!
//! [`ByteStreamSplitDecoder`] gathers the values `pos..pos + n` back from the
//! streams, from any position of the page: widths 2 and 4 in one loop over
//! the streams zipped, which LLVM turns into interleaving stores; width 8 in
//! two such passes per block (pairs of streams, then 4 streams of pairs);
//! widths 3, 5, 6, 7, 12, 16 and 32 a group of 16 values at a time with the
//! width known at compile time; and any other width a stream at a time over
//! blocks of values.
//!
//! The outputs are those of PLAIN decoding ([`crate::plain::decode`]), so
//! that a reader converts the values of both encodings the same way: values
//! as they are ([`ByteStreamSplitDecoder::decode`], for the floats, the
//! integers and `Float16` as `u16`), cast
//! ([`ByteStreamSplitDecoder::decode_map`]), the bytes of
//! `FIXED_LEN_BYTE_ARRAY` values ([`ByteStreamSplitDecoder::decode_fixed`]),
//! mapped from their bytes ([`ByteStreamSplitDecoder::decode_fixed_map`],
//! for intervals) and decimals ([`ByteStreamSplitDecoder::decode_decimal`]).

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};

use crate::buffers::{as_uninit, reserve};
use crate::plain::PlainValue;
use crate::plain::decode::{DecimalNative, decode_decimal};

/// Values gathered at a time by the conversions through a buffer.
const CHUNK: usize = 256;

/// Values per block of the passes of [`gather8`] and [`gather_any`].
const BLOCK: usize = 256;

/// Bytes of values gathered at a time for [`ByteStreamSplitDecoder::decode_decimal`].
const DECIMAL_BYTES: usize = 4096;

/// Decoder of a page of `BYTE_STREAM_SPLIT` values of `width` bytes, a batch
/// at a time: see the [module documentation](self).
#[derive(Debug, Clone)]
pub struct ByteStreamSplitDecoder<'a> {
    /// The streams, `count * width` bytes.
    data: &'a [u8],
    width: usize,
    count: usize,
    /// The index of the next value.
    pos: usize,
    /// Values gathered for a conversion that reads them from a buffer.
    scratch: Vec<u8>,
}

impl<'a> ByteStreamSplitDecoder<'a> {
    /// A decoder of the values section `data` of a page of values of `width`
    /// (at least 1) bytes, whose length must be a multiple of `width`.
    pub fn try_new(data: &'a [u8], width: usize) -> Result<Self> {
        if width == 0 || !data.len().is_multiple_of(width) {
            return Err(ParquetError::General(format!(
                "BYTE_STREAM_SPLIT section of {} bytes is not of values of {width} bytes",
                data.len()
            )));
        }
        Ok(Self {
            data,
            width,
            count: data.len() / width,
            pos: 0,
            scratch: Vec::new(),
        })
    }

    /// The width of the values, in bytes.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The number of values left.
    pub fn len(&self) -> usize {
        self.count - self.pos
    }

    /// Whether no value is left.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn check_count(&self, n: usize) -> Result<()> {
        if n > self.len() {
            return Err(ParquetError::EOF(format!(
                "{n} BYTE_STREAM_SPLIT values requested of the {} left",
                self.len()
            )));
        }
        Ok(())
    }

    fn check_width(&self, width: usize) -> Result<()> {
        if width != self.width {
            return Err(ParquetError::General(format!(
                "BYTE_STREAM_SPLIT values of {} bytes read as values of {width} bytes",
                self.width
            )));
        }
        Ok(())
    }

    /// Writes the next `dst.len() / width` values, their bytes back to back,
    /// to `dst`, every element of which it writes, and moves past them.
    ///
    /// The caller checks that `dst.len()` is a multiple of the width and
    /// that the values are left.
    #[inline]
    fn gather(&mut self, dst: &mut [MaybeUninit<u8>]) {
        let n = dst.len() / self.width;
        debug_assert!(n * self.width == dst.len() && n <= self.len());
        let (page, count, at) = (self.data, self.count, self.pos);
        match self.width {
            1 => gather1(&page[at..at + n], dst),
            2 => gather2(page, count, at, dst),
            3 => gather_w::<3>(page, count, at, dst),
            4 => gather4(page, count, at, dst),
            5 => gather_w::<5>(page, count, at, dst),
            6 => gather_w::<6>(page, count, at, dst),
            7 => gather_w::<7>(page, count, at, dst),
            8 => gather8(page, count, at, dst),
            12 => gather_w::<12>(page, count, at, dst),
            16 => gather_w::<16>(page, count, at, dst),
            32 => gather_w::<32>(page, count, at, dst),
            w => gather_any(page, w, count, at, dst),
        }
        self.pos += n;
    }

    /// Appends the next `n` values to `out`, whose type has the width of the
    /// values: `f32`, `f64`, `i32`, `u32`, `i64`, `u64`, or `u16` for the bits
    /// of `Float16`.
    pub fn decode<T: PlainValue>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        #[cfg(target_endian = "little")]
        {
            const { assert!(size_of::<T>() == size_of::<T::PlainBytes>()) };
            self.check_width(T::WIDTH)?;
            self.check_count(n)?;
            reserve(out, n)?;
            let spare = out
                .spare_capacity_mut()
                .as_mut_ptr()
                .cast::<MaybeUninit<u8>>();
            // SAFETY: the reserve makes the spare capacity hold `n` values of
            // `T`, `n * T::WIDTH` bytes, viewed as possibly uninitialized
            // bytes
            let dst = unsafe { std::slice::from_raw_parts_mut(spare, n * T::WIDTH) };
            self.gather(dst);
            // SAFETY: `gather` initialized the bytes of the `n` values after
            // the length; the little-endian bytes of a `T` are its value, and
            // any bytes are a value of the sealed `T`
            unsafe { out.set_len(out.len() + n) };
            Ok(())
        }

        #[cfg(not(target_endian = "little"))]
        self.decode_map(n, out, |v: T| v)
    }

    /// Appends `f(v)` for each of the next `n` values `v` of `P` to `out`,
    /// for the casts of the values to the Arrow types, as `|v: i32| v as i64`.
    pub fn decode_map<P: PlainValue, T>(
        &mut self,
        n: usize,
        out: &mut Vec<T>,
        f: impl Fn(P) -> T,
    ) -> Result<()> {
        const { assert!(size_of::<P::PlainBytes>() <= 8) };
        self.check_width(P::WIDTH)?;
        self.check_count(n)?;
        reserve(out, n)?;
        let mut buf = [0u8; 8 * CHUNK];
        for dst in out.spare_capacity_mut()[..n].chunks_mut(CHUNK) {
            let bytes = &mut buf[..dst.len() * P::WIDTH];
            // SAFETY: `gather` writes only initialized bytes
            self.gather(unsafe { as_uninit(bytes) });
            let src = bytes.as_ptr();
            for (i, d) in dst.iter_mut().enumerate() {
                // SAFETY: `bytes` holds `dst.len()` values of `P::WIDTH`
                // bytes, which are a `P::PlainBytes`, as any bytes are
                let v = unsafe {
                    src.add(i * P::WIDTH)
                        .cast::<P::PlainBytes>()
                        .read_unaligned()
                };
                d.write(f(P::from_plain_bytes(v)));
            }
        }
        // SAFETY: the loop initialized the `n` values after the length
        unsafe { out.set_len(out.len() + n) };
        Ok(())
    }

    /// Appends the bytes of the next `n` values to `out`, the values buffer of
    /// a `FixedSizeBinary` array.
    pub fn decode_fixed(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        self.check_count(n)?;
        // At most the bytes of the page
        let bytes = n * self.width;
        reserve(out, bytes)?;
        self.gather(&mut out.spare_capacity_mut()[..bytes]);
        // SAFETY: `gather` initialized the `bytes` bytes after the length
        unsafe { out.set_len(out.len() + bytes) };
        Ok(())
    }

    /// Appends `f(v)` for each of the next `n` values `v`, the `W` bytes of a
    /// `FIXED_LEN_BYTE_ARRAY(W)` value, to `out`, as
    /// [`crate::plain::decode::decode_fixed_map`] does: for intervals, say.
    pub fn decode_fixed_map<const W: usize, T>(
        &mut self,
        n: usize,
        out: &mut Vec<T>,
        mut f: impl FnMut([u8; W]) -> T,
    ) -> Result<()> {
        const { assert!(W > 0) };
        self.check_width(W)?;
        self.check_count(n)?;
        reserve(out, n)?;
        let mut buf = [[0u8; W]; 64];
        for dst in out.spare_capacity_mut()[..n].chunks_mut(64) {
            let values = &mut buf[..dst.len()];
            // SAFETY: `gather` writes only initialized bytes
            self.gather(unsafe { as_uninit(values.as_flattened_mut()) });
            for (d, &v) in dst.iter_mut().zip(values.iter()) {
                d.write(f(v));
            }
        }
        // SAFETY: the loop initialized the `n` values after the length
        unsafe { out.set_len(out.len() + n) };
        Ok(())
    }

    /// Appends the next `n` values, `FIXED_LEN_BYTE_ARRAY` decimals in
    /// big-endian two's complement, to `out` as `T`, as
    /// [`crate::plain::decode::decode_decimal`] does: a decimal wider than
    /// `T` is accepted when its extra leading bytes only repeat the sign.
    pub fn decode_decimal<T: DecimalNative>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        self.check_count(n)?;
        reserve(out, n)?;
        let had = out.len();
        let per_chunk = (DECIMAL_BYTES / self.width).max(1);
        let mut scratch = std::mem::take(&mut self.scratch);
        let mut left = n;
        let mut r = Ok(());
        while left > 0 && r.is_ok() {
            let k = left.min(per_chunk);
            let bytes = k * self.width;
            scratch.clear();
            r = reserve(&mut scratch, bytes).and_then(|()| {
                self.gather(&mut scratch.spare_capacity_mut()[..bytes]);
                // SAFETY: `gather` initialized the `bytes` bytes after the
                // empty length
                unsafe { scratch.set_len(bytes) };
                decode_decimal(&scratch, k, self.width, out).map(|_| ())
            });
            left -= k;
        }
        self.scratch = scratch;
        if r.is_err() {
            out.truncate(had);
        }
        r
    }

    /// Skips the next `n` values.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.check_count(n)?;
        self.pos += n;
        Ok(())
    }
}

fn gather1(src: &[u8], dst: &mut [MaybeUninit<u8>]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        d.write(s);
    }
}

/// The bytes of values `at..at + n` of stream `k` of a page of `count`
/// values, which the caller checked are within it.
#[inline(always)]
fn stream(page: &[u8], count: usize, k: usize, at: usize, n: usize) -> &[u8] {
    &page[k * count + at..k * count + at + n]
}

#[inline(never)]
fn gather2(page: &[u8], count: usize, at: usize, dst: &mut [MaybeUninit<u8>]) {
    let n = dst.len() / 2;
    let (s0, s1) = (stream(page, count, 0, at, n), stream(page, count, 1, at, n));
    for ((v, &a), &b) in dst.as_chunks_mut::<2>().0.iter_mut().zip(s0).zip(s1) {
        *v = [MaybeUninit::new(a), MaybeUninit::new(b)];
    }
}

#[inline(never)]
fn gather4(page: &[u8], count: usize, at: usize, dst: &mut [MaybeUninit<u8>]) {
    let n = dst.len() / 4;
    let s: [&[u8]; 4] = std::array::from_fn(|k| stream(page, count, k, at, n));
    let values = dst.as_chunks_mut::<4>().0.iter_mut();
    for ((((v, &a), &b), &c), &d) in values.zip(s[0]).zip(s[1]).zip(s[2]).zip(s[3]) {
        *v = [a, b, c, d].map(MaybeUninit::new);
    }
}

/// [`gather_w`] for 8-byte values in two passes per block, which LLVM turns
/// into 2-way and 4-way interleaving stores: streams `k` and `k + 4` into
/// pairs, then the 4 streams of pairs into the values, whose 4-byte halves
/// are byte `j` of each of them in turn.
#[inline(never)]
fn gather8(page: &[u8], count: usize, at: usize, dst: &mut [MaybeUninit<u8>]) {
    let n = dst.len() / 8;
    let s: [&[u8]; 8] = std::array::from_fn(|k| stream(page, count, k, at, n));
    let mut pairs = [[0u8; 2 * BLOCK]; 4];
    for (b, block) in dst.chunks_mut(8 * BLOCK).enumerate() {
        let len = block.len() / 8;
        let start = b * BLOCK;
        for (k, p) in pairs.iter_mut().enumerate() {
            let (lo, hi) = (&s[k][start..start + len], &s[k + 4][start..start + len]);
            for ((pair, &l), &h) in p.as_chunks_mut::<2>().0.iter_mut().zip(lo).zip(hi) {
                *pair = [l, h];
            }
        }

        let [p0, p1, p2, p3] = &pairs;
        let halves = block.as_chunks_mut::<4>().0.iter_mut();
        for ((((h, &a), &b), &c), &d) in halves.zip(p0).zip(p1).zip(p2).zip(p3) {
            *h = [a, b, c, d].map(MaybeUninit::new);
        }
    }
}

/// Writes byte `k` of value `i` of the page, `page[k * count + at + i]`, to
/// `dst[i * W + k]`, for the `dst.len() / W` values from `at`: a group of 16
/// values of every stream at a time.
#[inline(never)]
fn gather_w<const W: usize>(page: &[u8], count: usize, at: usize, dst: &mut [MaybeUninit<u8>]) {
    let n = dst.len() / W;
    let s: [&[u8]; W] = std::array::from_fn(|k| stream(page, count, k, at, n));
    let (values, _) = dst.as_chunks_mut::<W>();
    let (groups, tail) = values.as_chunks_mut::<16>();

    for (g, group) in groups.iter_mut().enumerate() {
        for (k, st) in s.iter().enumerate() {
            let lane = &st[16 * g..16 * g + 16];
            for (v, &b) in group.iter_mut().zip(lane) {
                v[k].write(b);
            }
        }
    }

    let done = 16 * groups.len();
    for (i, v) in tail.iter_mut().enumerate() {
        for (k, st) in s.iter().enumerate() {
            v[k].write(st[done + i]);
        }
    }
}

/// [`gather_w`] for any width: a stream at a time over blocks of values.
#[inline(never)]
fn gather_any(page: &[u8], width: usize, count: usize, at: usize, dst: &mut [MaybeUninit<u8>]) {
    for (b, block) in dst.chunks_mut(width * BLOCK).enumerate() {
        let len = block.len() / width;
        for k in 0..width {
            let src = stream(page, count, k, at + b * BLOCK, len);
            for (v, &byte) in block.chunks_exact_mut(width).zip(src) {
                v[k].write(byte);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::byte_stream_split::ByteStreamSplitEncoder;
    use crate::plain::decode as plain;
    use arrow_buffer::i256;
    use rand::prelude::*;

    fn encode(flat: &[u8], width: usize) -> Vec<u8> {
        let mut enc = ByteStreamSplitEncoder::try_new(width).unwrap();
        let mut page = Vec::new();
        enc.begin(&mut page, flat.len() / width);
        enc.put(&mut page, flat).unwrap();
        enc.finish().unwrap();
        page
    }

    #[test]
    fn round_trips_of_every_width() {
        let mut rng = StdRng::seed_from_u64(1);
        for width in (1..=17).chain([24, 31, 32, 33, 100]) {
            for _ in 0..20 {
                let n = match rng.random_range(0..3) {
                    0 => rng.random_range(0..20),
                    _ => rng.random_range(0..1200),
                };
                let flat: Vec<u8> = (0..n * width).map(|_| rng.random()).collect();
                let page = encode(&flat, width);
                let mut d = ByteStreamSplitDecoder::try_new(&page, width).unwrap();
                assert_eq!((d.len(), d.width()), (n, width));
                let mut out = vec![7u8];
                let mut at = 0;
                while at < n {
                    let k = match rng.random_range(0..3) {
                        0 => rng.random_range(1..20),
                        _ => rng.random_range(1..700),
                    }
                    .min(n - at);
                    if rng.random_ratio(1, 4) {
                        d.skip(k).unwrap();
                        out.extend_from_slice(&flat[at * width..(at + k) * width]);
                    } else {
                        d.decode_fixed(k, &mut out).unwrap();
                    }
                    at += k;
                }
                assert!(d.is_empty());
                assert_eq!(out[0], 7);
                assert_eq!(out[1..], flat, "width {width} n {n}");
                assert!(d.decode_fixed(1, &mut out).is_err());
            }
        }
    }

    /// Typed values against PLAIN decoding of the same bytes, from every
    /// position of a page.
    fn check_typed<T: PlainValue + PartialEq + std::fmt::Debug>(rng: &mut StdRng) {
        let w = T::WIDTH;
        let n = rng.random_range(0..2000);
        let flat: Vec<u8> = (0..n * w).map(|_| rng.random()).collect();
        let mut want: Vec<T> = Vec::new();
        plain::decode(&flat, n, &mut want).unwrap();
        let page = encode(&flat, w);
        for _ in 0..20 {
            let start = rng.random_range(0..=n);
            let k = rng.random_range(0..=n - start);
            let mut d = ByteStreamSplitDecoder::try_new(&page, w).unwrap();
            d.skip(start).unwrap();
            let mut got: Vec<T> = Vec::new();
            d.decode(k, &mut got).unwrap();
            let bits = |v: &[T]| -> Vec<u8> {
                let mut b = vec![0u8; v.len() * w];
                for (c, &x) in b.chunks_mut(w).zip(v) {
                    x.write_le(c);
                }
                b
            };
            assert_eq!(bits(&got), bits(&want[start..start + k]));
            let mut d = ByteStreamSplitDecoder::try_new(&page, w).unwrap();
            d.skip(start).unwrap();
            let mut mapped: Vec<T> = vec![];
            d.decode_map(k, &mut mapped, |v: T| v).unwrap();
            assert_eq!(bits(&mapped), bits(&got));
        }
    }

    #[test]
    fn typed_values() {
        let mut rng = StdRng::seed_from_u64(2);
        check_typed::<f32>(&mut rng);
        check_typed::<f64>(&mut rng);
        check_typed::<i32>(&mut rng);
        check_typed::<u32>(&mut rng);
        check_typed::<i64>(&mut rng);
        check_typed::<u64>(&mut rng);
        check_typed::<u16>(&mut rng);
    }

    #[test]
    fn casts_and_maps() {
        let values = [0i32, -1, i32::MIN, i32::MAX, 1 << 20];
        let flat: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let page = encode(&flat, 4);
        let mut d = ByteStreamSplitDecoder::try_new(&page, 4).unwrap();
        let mut out = vec![9i64];
        d.decode_map(5, &mut out, |v: i32| i64::from(v) * 2)
            .unwrap();
        assert_eq!(
            out,
            [
                9,
                0,
                -2,
                i64::from(i32::MIN) * 2,
                i64::from(i32::MAX) * 2,
                1 << 21
            ]
        );

        // Intervals of 12 bytes
        let mut flat = Vec::new();
        for (m, d, ms) in [(1i32, 2i32, 3i32), (-1, i32::MAX, i32::MIN), (5, 6, 7)] {
            flat.extend(m.to_le_bytes());
            flat.extend(d.to_le_bytes());
            flat.extend(ms.to_le_bytes());
        }
        let page = encode(&flat, 12);
        let mut d = ByteStreamSplitDecoder::try_new(&page, 12).unwrap();
        let mut days = Vec::new();
        d.skip(1).unwrap();
        d.decode_fixed_map(2, &mut days, |v: [u8; 12]| {
            i32::from_le_bytes(v[4..8].try_into().unwrap())
        })
        .unwrap();
        assert_eq!(days, [i32::MAX, 6]);
        // A map of another width is an error
        let mut d = ByteStreamSplitDecoder::try_new(&page, 12).unwrap();
        let mut out = vec![1u8];
        assert!(d.decode_fixed_map(1, &mut out, |v: [u8; 4]| v[0]).is_err());
        assert!(d.decode::<u32>(1, &mut Vec::new()).is_err());
        assert!(d.decode_map(1, &mut out, |v: u32| v as u8).is_err());
        assert_eq!(out, [1]);
        assert_eq!(d.len(), 3);
    }

    #[test]
    fn decimals_of_every_width() {
        let mut rng = StdRng::seed_from_u64(3);
        for width in 1..=40 {
            let n = rng.random_range(0..3000);
            let flat: Vec<u8> = (0..n * width)
                .map(|i| match (i % width, width > 16) {
                    // Sign extension beyond 16 bytes, so that i128 fits
                    (j, true) if j < width - 16 => 0,
                    _ => rng.random(),
                })
                .collect();
            let page = encode(&flat, width);
            let mut want: Vec<i128> = vec![1];
            let ok = plain::decode_decimal(&flat, n, width, &mut want).is_ok();
            let mut d = ByteStreamSplitDecoder::try_new(&page, width).unwrap();
            let mut got: Vec<i128> = vec![1];
            assert_eq!(d.decode_decimal(n, &mut got).is_ok(), ok);
            if ok {
                assert_eq!(got, want);
            } else {
                assert_eq!(got, [1]);
            }
            let mut wide: Vec<i256> = Vec::new();
            let mut d = ByteStreamSplitDecoder::try_new(&page, width).unwrap();
            let mut want: Vec<i256> = Vec::new();
            if width <= 32 {
                d.decode_decimal(n, &mut wide).unwrap();
                plain::decode_decimal(&flat, n, width, &mut want).unwrap();
                assert_eq!(wide, want);
            }
        }
    }

    #[test]
    fn invalid_sections_and_counts() {
        assert!(ByteStreamSplitDecoder::try_new(&[1, 2, 3], 0).is_err());
        assert!(ByteStreamSplitDecoder::try_new(&[], 0).is_err());
        assert!(ByteStreamSplitDecoder::try_new(&[1, 2, 3], 2).is_err());
        assert!(ByteStreamSplitDecoder::try_new(&[1, 2, 3], 4).is_err());
        assert!(ByteStreamSplitDecoder::try_new(&[1, 2, 3], usize::MAX).is_err());
        let d = ByteStreamSplitDecoder::try_new(&[], 1 << 40).unwrap();
        assert!(d.is_empty());

        let page = encode(&[5; 40], 4);
        let mut d = ByteStreamSplitDecoder::try_new(&page, 4).unwrap();
        d.skip(3).unwrap();
        for n in [8, 1000, usize::MAX / 4, usize::MAX] {
            let mut out = vec![1.5f32];
            assert!(d.decode(n, &mut out).is_err());
            assert!(d.decode_map(n, &mut out, |v: f32| v).is_err());
            assert_eq!(out, [1.5]);
            let mut bytes = vec![2u8];
            assert!(d.decode_fixed(n, &mut bytes).is_err());
            assert!(
                d.decode_fixed_map(n, &mut bytes, |v: [u8; 4]| v[0])
                    .is_err()
            );
            assert_eq!(bytes, [2]);
            let mut dec = vec![3i64];
            assert!(d.decode_decimal(n, &mut dec).is_err());
            assert_eq!(dec, [3]);
            assert!(d.skip(n).is_err());
        }
        let mut out = Vec::new();
        d.decode_fixed(7, &mut out).unwrap();
        assert_eq!(out, [5; 28]);
    }
}
