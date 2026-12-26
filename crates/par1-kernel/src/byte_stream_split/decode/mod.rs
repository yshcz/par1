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
//! streams, from any position of the page: width 1 as a direct slice copy;
//! widths 2 and 4 in one loop over the streams zipped (plus AVX2 on `x86_64`
//! for width 4), with no bounds check or branch in the inner loop so the
//! compiler vectorizes into interleaving stores; width 8 in two such passes per
//! block (pairs of streams, then 4 streams of pairs, plus AVX2 on `x86_64`);
//! width 16 a group of 16 values at a time with compile-time width; and any
//! other width a stream at a time over blocks of values.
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
use par1_ir::bit::WordMask;

use crate::buffers::{InitCursor, reserve, try_extend_with};
#[cfg(target_endian = "little")]
use crate::buffers::{try_extend_pod_bytes, try_extend_spare};
#[cfg(target_endian = "little")]
use crate::compact::{CompactPrimitive, compact_word_cursor};
#[cfg(target_endian = "little")]
use crate::dispatch::{CpuToken, KernelRunner};
use crate::plain::PlainValue;
use crate::plain::decode::{DecimalNative, MAX_DECIMAL_LEN, decimal_error, decode_decimal};

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2;

/// Values gathered at a time by the conversions through a buffer.
const CHUNK: usize = 256;

/// Values per block of the passes of [`gather8`] and [`gather_any`].
const BLOCK: usize = 256;

/// Bytes of values gathered at a time for [`ByteStreamSplitDecoder::decode_decimal`].
const DECIMAL_BYTES: usize = 4096;

/// Mutable value cursor inside a `BYTE_STREAM_SPLIT` page.
#[derive(Debug, Clone, Copy)]
struct ByteStreamSplitCursor {
    /// Index of the next value.
    pos: usize,
}

/// Live decoder holding a working copy of a [`ByteStreamSplitState`]'s cursor
/// inline alongside a direct mutable borrow written back once in [`Drop`].
#[derive(Debug)]
pub struct BoundByteStreamSplit<'a> {
    /// The streams, `count * width` bytes.
    data: &'a [u8],
    width: usize,
    count: usize,
    cursor: ByteStreamSplitCursor,
    out: &'a mut ByteStreamSplitCursor,
}

impl Drop for BoundByteStreamSplit<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        *self.out = self.cursor;
    }
}

/// Decoder of a page of `BYTE_STREAM_SPLIT` values of `width` bytes, a batch
/// at a time: see the [module documentation](self).
#[derive(Debug, Clone)]
pub struct ByteStreamSplitDecoder<'a> {
    /// The streams, `count * width` bytes.
    data: &'a [u8],
    width: usize,
    count: usize,
    cursor: ByteStreamSplitCursor,
}

impl<'a> BoundByteStreamSplit<'a> {
    /// The width of the values, in bytes.
    #[inline(always)]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The number of values left.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.count - self.cursor.pos
    }

    /// Whether no value is left.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clones the current stream view and cursor into an independent owned
    /// [`ByteStreamSplitDecoder`] for read-only lookahead.
    #[inline(always)]
    pub fn fork(&self) -> ByteStreamSplitDecoder<'a> {
        ByteStreamSplitDecoder {
            data: self.data,
            width: self.width,
            count: self.count,
            cursor: self.cursor,
        }
    }

    fn check_count(&self, n: usize) -> Result<()> {
        if n > self.len() {
            return Err(ParquetError::eof_fmt(format_args!(
                "{n} BYTE_STREAM_SPLIT values requested of the {} left",
                self.len()
            )));
        }
        Ok(())
    }

    fn check_width(&self, width: usize) -> Result<()> {
        if width != self.width {
            return Err(ParquetError::general_fmt(format_args!(
                "BYTE_STREAM_SPLIT values of {} bytes read as values of {width} bytes",
                self.width
            )));
        }
        Ok(())
    }

    /// Writes the next `n` values, their bytes back to back, to `dst` and moves
    /// past them. Caller checks `n <= self.len()`.
    #[inline(never)]
    fn gather(&mut self, n: usize, dst: &mut InitCursor<'_, u8>) {
        debug_assert!(n <= self.len());
        let (page, count, at) = (self.data, self.count, self.cursor.pos);
        match self.width {
            1 => dst.write_slice(&page[at..at + n]),
            2 => gather2(page, count, at, n, dst),
            4 => gather4(page, count, at, n, dst),
            8 => gather8(page, count, at, n, dst),
            16 => gather_w::<16>(page, count, at, n, dst),
            w => gather_any(page, w, count, at, n, dst),
        }
        self.cursor.pos += n;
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
            try_extend_pod_bytes(out, n, |dst| {
                self.gather(n, dst);
                Ok(())
            })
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
        mut f: impl FnMut(P) -> T,
    ) -> Result<()> {
        const { assert!(size_of::<P::PlainBytes>() <= 8) };
        self.check_width(P::WIDTH)?;
        self.check_count(n)?;
        try_extend_with::<_, _, ParquetError>(out, n, |dst| {
            let mut buf = [MaybeUninit::<u8>::uninit(); 8 * CHUNK];
            let mut left = n;
            while left > 0 {
                let k = left.min(CHUNK);
                let mut cur = InitCursor::new(&mut buf[..k * P::WIDTH]);
                self.gather(k, &mut cur);
                dst.write_map(P::plain_chunks(cur.as_slice()), |raw| {
                    f(P::from_plain_bytes(raw))
                });
                left -= k;
            }
            Ok(())
        })
    }

    /// Appends the bytes of the next `n` values to `out`, the values buffer of
    /// a `FixedSizeBinary` array.
    pub fn decode_fixed(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        self.check_count(n)?;
        let bytes = n * self.width;
        try_extend_with::<_, _, ParquetError>(out, bytes, |dst| {
            self.gather(n, dst);
            Ok(())
        })
    }

    /// Appends `f(v)` for each of the next `n` values `v`, the `W` bytes of a
    /// `FIXED_LEN_BYTE_ARRAY(W)` value, to `out`.
    pub fn decode_fixed_map<const W: usize, T>(
        &mut self,
        n: usize,
        out: &mut Vec<T>,
        mut f: impl FnMut([u8; W]) -> T,
    ) -> Result<()> {
        const { assert!(W > 0) };
        self.check_width(W)?;
        self.check_count(n)?;
        try_extend_with::<_, _, ParquetError>(out, n, |dst| {
            let mut buf = [[MaybeUninit::<u8>::uninit(); W]; 64];
            let mut left = n;
            while left > 0 {
                let k = left.min(64);
                let mut cur = InitCursor::new(buf[..k].as_flattened_mut());
                self.gather(k, &mut cur);
                dst.write_map(cur.as_slice().as_chunks::<W>().0, &mut f);
                left -= k;
            }
            Ok(())
        })
    }

    /// Appends the next `n` values, `FIXED_LEN_BYTE_ARRAY` decimals in
    /// big-endian two's complement, to `out` as `T`.
    pub fn decode_decimal<T: DecimalNative>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        self.check_count(n)?;
        if self.width > MAX_DECIMAL_LEN {
            return Err(decimal_error::<T>(self.width));
        }
        reserve(out, n)?;
        let had = out.len();
        let mut buf = [MaybeUninit::<u8>::uninit(); DECIMAL_BYTES];
        let r = self.decimals_through(n, &mut buf, out);
        if r.is_err() {
            out.truncate(had);
        }
        r
    }

    fn decimals_through<T: DecimalNative>(
        &mut self,
        n: usize,
        buf: &mut [MaybeUninit<u8>],
        out: &mut Vec<T>,
    ) -> Result<()> {
        let per_chunk = buf.len() / self.width;
        let mut left = n;
        while left > 0 {
            let k = left.min(per_chunk);
            let mut cur = InitCursor::new(&mut buf[..k * self.width]);
            self.gather(k, &mut cur);
            decode_decimal(cur.as_slice(), k, self.width, out)?;
            left -= k;
        }
        Ok(())
    }

    /// Skips the next `n` values.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.check_count(n)?;
        self.cursor.pos += n;
        Ok(())
    }

    /// Appends the values selected by `mask` to `out` and advances `self` by
    /// `mask.len()` values.
    #[inline]
    pub fn select_dense_into<T: PlainValue + CompactPrimitive + Default>(
        &mut self,
        mask: WordMask<'_>,
        out: &mut Vec<T>,
    ) -> Result<()> {
        #[cfg(target_endian = "little")]
        {
            const {
                assert!(size_of::<T>() == size_of::<T::PlainBytes>());
                assert!(align_of::<T>() == size_of::<T>());
            }
            let len = mask.len();
            self.check_width(T::WIDTH)?;
            self.check_count(len)?;
            let selected = mask.valid_count();
            if selected == 0 {
                self.cursor.pos += len;
                return Ok(());
            }
            self.select_dense_unit(mask, selected, out)
        }

        #[cfg(not(target_endian = "little"))]
        self.select_dense_map_into(mask, out, |v: T| v)
    }

    /// Appends the `selected == mask.valid_count()` values selected by `mask`
    /// into `out` and advances `self` by `mask.len()` values.
    #[cfg(target_endian = "little")]
    #[inline(never)]
    fn select_dense_unit<T: PlainValue + CompactPrimitive + Default>(
        &mut self,
        mask: WordMask<'_>,
        selected: usize,
        out: &mut Vec<T>,
    ) -> Result<()> {
        let len = mask.len();
        if selected.saturating_mul(8) <= len {
            let page = self.data;
            let count = self.count;
            let base = self.cursor.pos;
            try_extend_with::<_, _, ParquetError>(out, selected, |dst| {
                emit_sparse::<T>(page, count, base, mask, |v| dst.push(v));
                debug_assert_eq!(dst.len(), selected);
                Ok(())
            })?;
            self.cursor.pos += len;
            return Ok(());
        }

        struct DenseRunner<'a, 'b, 'c, 'm, T> {
            decoder: &'b mut BoundByteStreamSplit<'a>,
            mask: WordMask<'m>,
            writer: &'b mut InitCursor<'c, T>,
        }
        impl<T: PlainValue + CompactPrimitive + Default> KernelRunner for DenseRunner<'_, '_, '_, '_, T> {
            type Output = ();

            #[inline(always)]
            fn run<C: CpuToken>(self, token: C) {
                let len = self.mask.len();
                let mut raw = [MaybeUninit::<u8>::uninit(); 8 * CHUNK];
                let mut buf = [T::default(); CHUNK];
                let mut done = 0usize;
                while done < len {
                    let k = (len - done).min(CHUNK);
                    let mut mwords = [0u64; CHUNK / 64];
                    let nw = k.div_ceil(64);
                    let mut any = 0u64;
                    for (wi, slot) in mwords[..nw].iter_mut().enumerate() {
                        let (w, _) = self.mask.word_at_bounded(done + wi * 64, k - wi * 64);
                        *slot = w;
                        any |= w;
                    }
                    if any == 0 {
                        self.decoder.cursor.pos += k;
                        done += k;
                        continue;
                    }
                    let mut cur = InitCursor::new(&mut raw[..k * T::WIDTH]);
                    self.decoder.gather(k, &mut cur);
                    for (d, &b) in buf[..k].iter_mut().zip(T::plain_chunks(cur.as_slice())) {
                        *d = T::from_plain_bytes(b);
                    }
                    for (wi, &w) in mwords[..nw].iter().enumerate() {
                        if w == 0 {
                            continue;
                        }
                        let start_i = wi * 64;
                        let end_i = (start_i + 64).min(k);
                        compact_word_cursor(&buf[start_i..end_i], w, self.writer, token);
                    }
                    done += k;
                }
            }
        }
        // Reserve 8 extra slack slots for dense SIMD compaction so wide
        // compress-store writes stay within spare capacity on every block.
        try_extend_spare(out, selected.saturating_add(8), |writer| {
            crate::dispatch_tiers!(
                DenseRunner {
                    decoder: self,
                    mask,
                    writer,
                };
                when cfg!(not(miri)) => Avx2Popcnt,
                Baseline
            );
            debug_assert_eq!(writer.len(), selected);
            Ok(())
        })
    }

    /// Appends `f(v)` for each value `v` of type `P` selected by `mask` to
    /// `out`, advancing `self` by `mask.len()` values.
    pub fn select_dense_map_into<P: PlainValue, T: Copy>(
        &mut self,
        mask: WordMask<'_>,
        out: &mut Vec<T>,
        f: impl FnMut(P) -> T,
    ) -> Result<()> {
        const { assert!(size_of::<P::PlainBytes>() <= 8) };
        let len = mask.len();
        self.check_width(P::WIDTH)?;
        self.check_count(len)?;
        let selected = mask.valid_count();
        if selected == 0 {
            self.cursor.pos += len;
            return Ok(());
        }
        try_extend_with::<_, _, ParquetError>(out, selected, |dst| {
            self.select_dense_map_with(mask, selected, |v| dst.push(v), f);
            Ok(())
        })
    }

    /// Writes `f(v)` for each value `v` of type `P` selected by `mask` into
    /// `out[..mask.valid_count()]` without heap allocation, advancing `self` by
    /// `mask.len()` values.
    ///
    /// # Panics
    ///
    /// Panics if `out.len() < mask.valid_count()`.
    pub fn select_dense_map_slice<P: PlainValue, T: Copy>(
        &mut self,
        mask: WordMask<'_>,
        out: &mut [T],
        f: impl FnMut(P) -> T,
    ) -> Result<()> {
        const { assert!(size_of::<P::PlainBytes>() <= 8) };
        let len = mask.len();
        let selected = mask.valid_count();
        assert!(
            out.len() >= selected,
            "output slice of {} elements is shorter than selected {selected}",
            out.len()
        );
        self.check_width(P::WIDTH)?;
        self.check_count(len)?;
        let mut slots = out[..selected].iter_mut();
        self.select_dense_map_with(
            mask,
            selected,
            |v| {
                if let Some(slot) = slots.next() {
                    *slot = v;
                }
            },
            f,
        );
        Ok(())
    }

    /// Shared mapped selection driver emitting `selected` elements selected by
    /// `mask` via `emit` and advancing `self` by `mask.len()`.
    #[inline(always)]
    fn select_dense_map_with<P: PlainValue, T: Copy>(
        &mut self,
        mask: WordMask<'_>,
        selected: usize,
        mut emit: impl FnMut(T),
        mut f: impl FnMut(P) -> T,
    ) {
        let len = mask.len();
        if selected == 0 {
            self.cursor.pos += len;
            return;
        }
        if selected.saturating_mul(8) <= len {
            let page = self.data;
            let count = self.count;
            let base = self.cursor.pos;
            let mut row = 0usize;
            while row < len {
                let (mut w, width) = mask.word_at(row);
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    emit(f(gather_sparse_value::<P>(page, count, base + row + bit)));
                }
                row += width;
            }
            self.cursor.pos += len;
            return;
        }

        let mut buf = [MaybeUninit::<u8>::uninit(); 8 * CHUNK];
        let mut done = 0usize;
        while done < len {
            let k = (len - done).min(CHUNK);
            let mut mwords = [0u64; CHUNK / 64];
            let nw = k.div_ceil(64);
            let mut any = 0u64;
            for (wi, slot) in mwords[..nw].iter_mut().enumerate() {
                let (w, _) = mask.word_at_bounded(done + wi * 64, k - wi * 64);
                *slot = w;
                any |= w;
            }
            if any == 0 {
                self.cursor.pos += k;
                done += k;
                continue;
            }
            let mut cur = InitCursor::new(&mut buf[..k * P::WIDTH]);
            self.gather(k, &mut cur);
            let values = P::plain_chunks(cur.as_slice());
            for (wi, &word) in mwords[..nw].iter().enumerate() {
                let mut w = word;
                let base_i = wi * 64;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    emit(f(P::from_plain_bytes(values[base_i + bit])));
                }
            }
            done += k;
        }
    }
}

impl<'a> ByteStreamSplitDecoder<'a> {
    /// A decoder of the values section `data` of a page of values of `width`
    /// (at least 1) bytes, whose length must be a multiple of `width`.
    pub fn try_new(data: &'a [u8], width: usize) -> Result<Self> {
        if width == 0 || !data.len().is_multiple_of(width) {
            return Err(ParquetError::general_fmt(format_args!(
                "BYTE_STREAM_SPLIT section of {} bytes is not of values of {width} bytes",
                data.len()
            )));
        }
        Ok(Self {
            data,
            width,
            count: data.len() / width,
            cursor: ByteStreamSplitCursor { pos: 0 },
        })
    }

    /// The width of the values, in bytes.
    #[inline(always)]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The number of values left.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.count - self.cursor.pos
    }

    /// Whether no value is left.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows this decoder as a [`BoundByteStreamSplit`].
    #[inline(always)]
    pub fn as_bound(&mut self) -> BoundByteStreamSplit<'_> {
        let cursor = self.cursor;
        BoundByteStreamSplit {
            data: self.data,
            width: self.width,
            count: self.count,
            cursor,
            out: &mut self.cursor,
        }
    }

    /// Appends the next `n` values to `out`.
    #[inline(always)]
    pub fn decode<T: PlainValue>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        self.as_bound().decode(n, out)
    }

    /// Appends `f(v)` for each of the next `n` values `v` of `P` to `out`.
    #[inline(always)]
    pub fn decode_map<P: PlainValue, T>(
        &mut self,
        n: usize,
        out: &mut Vec<T>,
        f: impl FnMut(P) -> T,
    ) -> Result<()> {
        self.as_bound().decode_map(n, out, f)
    }

    /// Appends the bytes of the next `n` values to `out`.
    #[inline(always)]
    pub fn decode_fixed(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        self.as_bound().decode_fixed(n, out)
    }

    /// Appends `f(v)` for each of the next `n` values `v` of `W` bytes to `out`.
    #[inline(always)]
    pub fn decode_fixed_map<const W: usize, T>(
        &mut self,
        n: usize,
        out: &mut Vec<T>,
        f: impl FnMut([u8; W]) -> T,
    ) -> Result<()> {
        self.as_bound().decode_fixed_map(n, out, f)
    }

    /// Appends the next `n` decimal values to `out`.
    #[inline(always)]
    pub fn decode_decimal<T: DecimalNative>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        self.as_bound().decode_decimal(n, out)
    }

    /// Skips the next `n` values.
    #[inline(always)]
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.as_bound().skip(n)
    }

    /// Appends the values selected by `mask` to `out`.
    #[inline(always)]
    pub fn select_dense_into<T: PlainValue + CompactPrimitive + Default>(
        &mut self,
        mask: WordMask<'_>,
        out: &mut Vec<T>,
    ) -> Result<()> {
        self.as_bound().select_dense_into(mask, out)
    }

    /// Appends `f(v)` for each value selected by `mask` to `out`.
    #[inline(always)]
    pub fn select_dense_map_into<P: PlainValue, T: Copy>(
        &mut self,
        mask: WordMask<'_>,
        out: &mut Vec<T>,
        f: impl FnMut(P) -> T,
    ) -> Result<()> {
        self.as_bound().select_dense_map_into(mask, out, f)
    }

    /// Writes `f(v)` for each value selected by `mask` into `out`.
    #[inline(always)]
    pub fn select_dense_map_slice<P: PlainValue, T: Copy>(
        &mut self,
        mask: WordMask<'_>,
        out: &mut [T],
        f: impl FnMut(P) -> T,
    ) -> Result<()> {
        self.as_bound().select_dense_map_slice(mask, out, f)
    }
}

/// Lifetime-free cursor state for [`ByteStreamSplitDecoder`].
#[derive(Debug, Clone, Copy)]
pub struct ByteStreamSplitState {
    width: usize,
    count: usize,
    cursor: ByteStreamSplitCursor,
}

impl ByteStreamSplitState {
    /// Creates a state for the `BYTE_STREAM_SPLIT` values section `data` of
    /// `width`-byte values.
    pub fn try_new(data: &[u8], width: usize) -> Result<Self> {
        let dec = ByteStreamSplitDecoder::try_new(data, width)?;
        Ok(Self {
            width: dec.width,
            count: dec.count,
            cursor: dec.cursor,
        })
    }

    /// Width of each value, in bytes.
    #[inline(always)]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Number of values left in the stream.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.count - self.cursor.pos
    }

    /// Whether no values remain in the stream.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Binds this state to its backing values section `data`, returning a live
    /// [`BoundByteStreamSplit`].
    #[inline(always)]
    pub fn bind<'a>(&'a mut self, data: &'a [u8]) -> BoundByteStreamSplit<'a> {
        let byte_len = self.count * self.width;
        let cursor = self.cursor;
        BoundByteStreamSplit {
            data: &data[..byte_len],
            width: self.width,
            count: self.count,
            cursor,
            out: &mut self.cursor,
        }
    }
}

/// Gathers sparse mask-selected `BYTE_STREAM_SPLIT` values with byte plane
/// slices hoisted once outside the bit loop.
#[inline(always)]
fn emit_sparse<P: PlainValue>(
    page: &[u8],
    count: usize,
    base: usize,
    mask: WordMask<'_>,
    mut emit: impl FnMut(P),
) {
    let len = mask.len();
    let mut raw = [0u8; 8];
    match P::WIDTH {
        2 => {
            let s0 = &page[base..base + len];
            let s1 = &page[count + base..count + base + len];
            let mut row = 0usize;
            while row < len {
                let (mut w, width) = mask.word_at(row);
                while w != 0 {
                    let i = row + w.trailing_zeros() as usize;
                    w &= w - 1;
                    raw[0] = s0[i];
                    raw[1] = s1[i];
                    emit(P::from_plain_bytes(P::plain_chunks(&raw[..2])[0]));
                }
                row += width;
            }
        }
        4 => {
            let s0 = &page[base..base + len];
            let s1 = &page[count + base..count + base + len];
            let s2 = &page[2 * count + base..2 * count + base + len];
            let s3 = &page[3 * count + base..3 * count + base + len];
            let mut row = 0usize;
            while row < len {
                let (mut w, width) = mask.word_at(row);
                while w != 0 {
                    let i = row + w.trailing_zeros() as usize;
                    w &= w - 1;
                    raw[0] = s0[i];
                    raw[1] = s1[i];
                    raw[2] = s2[i];
                    raw[3] = s3[i];
                    emit(P::from_plain_bytes(P::plain_chunks(&raw[..4])[0]));
                }
                row += width;
            }
        }
        8 => {
            let s: [&[u8]; 8] =
                std::array::from_fn(|k| &page[k * count + base..k * count + base + len]);
            let mut row = 0usize;
            while row < len {
                let (mut w, width) = mask.word_at(row);
                while w != 0 {
                    let i = row + w.trailing_zeros() as usize;
                    w &= w - 1;
                    raw = [
                        s[0][i], s[1][i], s[2][i], s[3][i], s[4][i], s[5][i], s[6][i], s[7][i],
                    ];
                    emit(P::from_plain_bytes(P::plain_chunks(&raw)[0]));
                }
                row += width;
            }
        }
        _ => {
            let mut row = 0usize;
            while row < len {
                let (mut w, width) = mask.word_at(row);
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    emit(gather_sparse_value::<P>(page, count, base + row + bit));
                }
                row += width;
            }
        }
    }
}

/// Reads a single `BYTE_STREAM_SPLIT` value at index `idx` directly from the
/// `P::WIDTH` byte planes without transposing neighboring values.
#[inline(always)]
fn gather_sparse_value<P: PlainValue>(page: &[u8], count: usize, idx: usize) -> P {
    const {
        assert!(P::WIDTH > 0 && size_of::<P::PlainBytes>() <= 8);
    }
    let page = &page[..(P::WIDTH - 1) * count + idx + 1];
    let mut raw = [0u8; 8];
    match P::WIDTH {
        2 => {
            raw[0] = page[idx];
            raw[1] = page[count + idx];
        }
        4 => {
            raw[0] = page[idx];
            raw[1] = page[count + idx];
            raw[2] = page[2 * count + idx];
            raw[3] = page[3 * count + idx];
        }
        8 => {
            raw[0] = page[idx];
            raw[1] = page[count + idx];
            raw[2] = page[2 * count + idx];
            raw[3] = page[3 * count + idx];
            raw[4] = page[4 * count + idx];
            raw[5] = page[5 * count + idx];
            raw[6] = page[6 * count + idx];
            raw[7] = page[7 * count + idx];
        }
        w => {
            for (k, slot) in raw.iter_mut().take(w).enumerate() {
                *slot = page[k * count + idx];
            }
        }
    }
    P::from_plain_bytes(P::plain_chunks(&raw[..P::WIDTH])[0])
}

/// The bytes of values `at..at + n` of stream `k` of a page of `count`
/// values, which the caller checked are within it.
#[inline(always)]
fn stream(page: &[u8], count: usize, k: usize, at: usize, n: usize) -> &[u8] {
    &page[k * count + at..k * count + at + n]
}

#[inline(never)]
fn gather2(page: &[u8], count: usize, at: usize, n: usize, dst: &mut InitCursor<'_, u8>) {
    let (s0, s1) = (stream(page, count, 0, at, n), stream(page, count, 1, at, n));
    for (&a, &b) in s0.iter().zip(s1) {
        dst.write_array(&[a, b]);
    }
}

#[inline(always)]
pub(super) fn gather4_lanes<const LANES: usize, const BYTES: usize>(
    s: [&[u8]; 4],
    dst: &mut InitCursor<'_, u8>,
) -> usize {
    const { assert!(BYTES == 4 * LANES) };
    let (c0, _) = s[0].as_chunks::<LANES>();
    let (c1, _) = s[1].as_chunks::<LANES>();
    let (c2, _) = s[2].as_chunks::<LANES>();
    let (c3, _) = s[3].as_chunks::<LANES>();
    let groups = c0.len().min(c1.len()).min(c2.len()).min(c3.len());
    let (c0, c1, c2, c3) = (&c0[..groups], &c1[..groups], &c2[..groups], &c3[..groups]);
    dst.write_arrays_with::<BYTES>(groups, |g| {
        let (a, b, c, d) = (&c0[g], &c1[g], &c2[g], &c3[g]);
        let mut tmp = [0u8; BYTES];
        for i in 0..LANES {
            tmp[4 * i] = a[i];
            tmp[4 * i + 1] = b[i];
            tmp[4 * i + 2] = c[i];
            tmp[4 * i + 3] = d[i];
        }
        tmp
    });
    LANES * groups
}

#[inline(always)]
fn gather4_tail(s: [&[u8]; 4], dst: &mut InitCursor<'_, u8>) {
    for (((&a, &b), &c), &d) in s[0].iter().zip(s[1]).zip(s[2]).zip(s[3]) {
        dst.write_array(&[a, b, c, d]);
    }
}

#[inline(never)]
fn gather4(page: &[u8], count: usize, at: usize, n: usize, dst: &mut InitCursor<'_, u8>) {
    let s: [&[u8]; 4] = std::array::from_fn(|k| stream(page, count, k, at, n));
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let s = {
        let done = avx2::try_gather4_avx2(s, n, dst);
        s.map(|st| &st[done..])
    };
    let done = gather4_lanes::<16, 64>(s, dst);
    gather4_tail(s.map(|st| &st[done..]), dst);
}

#[inline(always)]
fn zip_pairs<const LANES: usize, const PAIRS: usize>(lo: &[u8], hi: &[u8], dst: &mut [u8]) {
    const { assert!(PAIRS == 2 * LANES) };
    let (lc, lr) = lo.as_chunks::<LANES>();
    let (hc, hr) = hi.as_chunks::<LANES>();
    let (dc, dr) = dst.as_chunks_mut::<PAIRS>();
    for ((out, a), b) in dc.iter_mut().zip(lc).zip(hc) {
        for i in 0..LANES {
            out[2 * i] = a[i];
            out[2 * i + 1] = b[i];
        }
    }
    for ((out, &a), &b) in dr.as_chunks_mut::<2>().0.iter_mut().zip(lr).zip(hr) {
        *out = [a, b];
    }
}

#[inline(always)]
fn gather8_with<const LANES: usize, const PAIRS: usize, const BYTES: usize>(
    s: [&[u8]; 8],
    n: usize,
    dst: &mut InitCursor<'_, u8>,
) {
    let mut pairs = [[0u8; 2 * BLOCK]; 4];
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(BLOCK);
        for (k, p) in pairs.iter_mut().enumerate() {
            zip_pairs::<LANES, PAIRS>(
                &s[k][start..start + len],
                &s[k + 4][start..start + len],
                &mut p[..2 * len],
            );
        }
        let ps = [
            &pairs[0][..2 * len],
            &pairs[1][..2 * len],
            &pairs[2][..2 * len],
            &pairs[3][..2 * len],
        ];
        let done = gather4_lanes::<LANES, BYTES>(ps, dst);
        gather4_tail(ps.map(|st| &st[done..]), dst);
        start += len;
    }
}

/// [`gather_w`] for 8-byte values: single-pass AVX2 interleave on `x86_64` and
/// two-pass chunked L1-resident pair interleaving elsewhere (and for tails).
#[inline(never)]
fn gather8(page: &[u8], count: usize, at: usize, n: usize, dst: &mut InitCursor<'_, u8>) {
    let s: [&[u8]; 8] = std::array::from_fn(|k| stream(page, count, k, at, n));
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let (s, n) = {
        let done = avx2::try_gather8_avx2(s, n, dst);
        (s.map(|st| &st[done..]), n - done)
    };
    if n > 0 {
        gather8_with::<16, 32, 64>(s, n, dst);
    }
}

/// Writes byte `k` of value `i` of the page, `page[k * count + at + i]`, for
/// `n` values starting at `at`, 16 values of every stream at a time.
#[inline(never)]
fn gather_w<const W: usize>(
    page: &[u8],
    count: usize,
    at: usize,
    n: usize,
    dst: &mut InitCursor<'_, u8>,
) {
    let s: [&[u8]; W] = std::array::from_fn(|k| stream(page, count, k, at, n));
    let groups = n / 16;
    let mut group = [[0u8; W]; 16];
    for g in 0..groups {
        for (k, st) in s.iter().enumerate() {
            for (v, &b) in group.iter_mut().zip(&st[16 * g..16 * g + 16]) {
                v[k] = b;
            }
        }
        dst.write_slice(group.as_flattened());
    }
    let rem = n - 16 * groups;
    if rem > 0 {
        let done = 16 * groups;
        for (k, st) in s.iter().enumerate() {
            for (v, &b) in group[..rem].iter_mut().zip(&st[done..]) {
                v[k] = b;
            }
        }
        dst.write_slice(group[..rem].as_flattened());
    }
}

/// [`gather_w`] for any width: a stream at a time over stack-buffered blocks.
#[inline(never)]
fn gather_any(
    page: &[u8],
    width: usize,
    count: usize,
    at: usize,
    n: usize,
    dst: &mut InitCursor<'_, u8>,
) {
    let mut buf = [0u8; DECIMAL_BYTES];
    let per = (buf.len() / width).min(BLOCK);
    if per == 0 {
        for i in 0..n {
            for k in 0..width {
                dst.push(page[k * count + at + i]);
            }
        }
        return;
    }
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(per);
        let block = &mut buf[..len * width];
        for k in 0..width {
            let src = stream(page, count, k, at + start, len);
            for (v, &byte) in block.chunks_exact_mut(width).zip(src) {
                v[k] = byte;
            }
        }
        dst.write_slice(block);
        start += len;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::byte_stream_split::ByteStreamSplitEncoder;
    use crate::plain::decode as plain;
    use crate::test_sizes::{StdRng, or_miri, random_bytes};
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
        let widths: Vec<usize> = if cfg!(miri) {
            vec![1, 2, 3, 4, 8, 12, 16, 17, 32, 100]
        } else {
            (1..=17).chain([24, 31, 32, 33, 100]).collect()
        };
        for width in widths {
            for _ in 0..or_miri(20, 1) {
                let n = match rng.random_range(0..3) {
                    0 => rng.random_range(0..20),
                    _ => rng.random_range(0..or_miri(1200, 48)),
                };
                let flat = random_bytes(&mut rng, n * width);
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
        let n = rng.random_range(0..or_miri(2000, 600));
        let flat = random_bytes(rng, n * w);
        let mut want: Vec<T> = Vec::new();
        plain::decode(&flat, n, &mut want).unwrap();
        let page = encode(&flat, w);
        for _ in 0..or_miri(20, 4) {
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
        let widths: Vec<usize> = if cfg!(miri) {
            vec![1, 2, 4, 8, 15, 16, 17, 24, 32, 33, 40]
        } else {
            (1..=40).collect()
        };
        for width in widths {
            let n = rng.random_range(0..or_miri(3000, 20));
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
            let mut wide: Vec<[u8; 32]> = Vec::new();
            let mut d = ByteStreamSplitDecoder::try_new(&page, width).unwrap();
            let mut want: Vec<[u8; 32]> = Vec::new();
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
    /// The `INT32` column `ints` of `byte_stream_split.parquet` (DuckDB
    /// parquet-testing), Arrow C++ 24.0.0, as arrow-rs reads it: bytes this
    /// crate's encoder did not write.
    const ARROW_CPP_BSS_INT32: &[u8] = &[
        57, 219, 44, 113, 128, 153, 75, 246, 49, 140, 184, 189, 56, 28, 106, 247, 85, 13, 246, 33,
        69, 77, 131, 96, 233, 91, 12, 9, 184, 202, 33, 237, 219, 219, 52, 195, 180, 77, 127, 235,
        158, 200, 3, 204, 45, 191, 128, 190, 251, 42, 59, 255, 196, 143, 199, 55, 156, 104, 41,
        103, 186, 3, 117, 201, 232, 117, 120, 142, 100, 223, 65, 107, 232, 79, 234, 214, 157, 136,
        104, 41, 232, 171, 230, 31, 221, 30, 254, 76, 212, 182, 133, 75, 112, 151, 241, 71, 43,
        222, 234, 115, 143, 167, 151, 129, 172, 180, 229, 142, 97, 90, 213, 88, 172, 92, 118, 249,
        149, 56, 66, 44, 23, 187, 246, 87, 47, 235, 163, 84, 14, 244, 56, 186, 10, 45, 121, 172,
        34, 151, 231, 36, 188, 171, 107, 123, 219, 4, 93, 230, 44, 60, 189, 104, 43, 82, 105, 251,
        144, 203, 169, 150, 40, 57, 162, 216, 163, 139, 33, 136, 87, 42, 3, 132, 21, 253, 74, 12,
        242, 3, 85, 35, 233, 95, 27, 108, 223, 230, 123, 227, 61, 196, 182, 78, 247, 3, 212, 163,
        17, 143, 76, 201, 63, 214, 106, 0, 166, 42, 97, 242, 204, 227, 163, 44, 102, 97, 107, 127,
        166, 254, 21, 125, 186, 94, 27, 88, 2, 25, 141, 211, 98, 119, 120, 36, 187, 159, 40, 232,
        146, 161, 145, 19, 220, 82, 236, 157, 3, 213, 71, 0, 253, 109, 51, 82, 67, 31, 61, 221,
        162, 121, 103, 105, 184, 252, 68, 217, 146, 233, 225, 39, 146, 190, 109, 41, 152, 125, 37,
        226, 83, 37, 201, 27, 243, 213, 122, 136, 15, 8, 194, 51, 96, 67, 163, 84, 129, 182, 75,
        231, 255, 181, 15, 193, 119, 209, 76, 176, 220, 44, 20, 177, 40, 19, 107, 26, 98, 118, 150,
        146, 0, 255, 14, 62, 208, 173, 46, 227, 110, 144, 53, 57, 197, 150, 209, 229, 122, 95, 187,
        248, 25, 105, 162, 68, 108, 106, 198, 160, 24, 146, 161, 146, 181, 94, 44, 34, 124, 255,
        138, 169, 194, 44, 219, 209, 156, 53, 134, 245, 62, 1, 47, 74, 185, 151, 142, 20, 195, 178,
        60, 78, 116, 253, 5, 125, 0, 174, 193, 118, 139, 77, 37, 251, 85, 80, 240, 26, 67, 39, 252,
        105, 97, 144, 12, 85,
    ];
    const ARROW_CPP_BSS_INT32_VALUES: &[i32] = &[
        2000654137,
        -774461477,
        1282053932,
        -1342144143,
        -593056640,
        740996249,
        341960011,
        -1309503754,
        684482865,
        333666956,
        1805899192,
        439113917,
        1650895928,
        1986092060,
        -1771342230,
        -1837106697,
        10917205,
        -116723,
        236274422,
        1048390689,
        -793110715,
        -1386300595,
        773584515,
        -480749728,
        1845637097,
        -1877349541,
        898474764,
        970150921,
        -983429448,
        -1770523446,
        -780650463,
        -450577683,
        2059078363,
        1604267483,
        -1154975436,
        -118969149,
        429007540,
        1772197709,
        -1567496321,
        1142105323,
        1826405534,
        1783802824,
        -957584637,
        -1600291892,
        402905901,
        -1831533377,
        -1589158528,
        -1845434690,
        -1241699077,
        1584217130,
        741588283,
        575826175,
        2084776900,
        -14724465,
        -1975686713,
        -1445070025,
        -1029533540,
        746179432,
        -613963479,
        -781609369,
        -1665652550,
        905722115,
        -2042322315,
        -170272567,
        1049797608,
        32082805,
        803283320,
        1244104846,
        -1181591708,
        -1749144865,
        -1905458367,
        338265195,
        -1013443096,
        -1300366001,
        1009076970,
        1323437270,
        1951658653,
        -47905912,
        97080680,
        2098930473,
        15985128,
        -1361748053,
        -1048962074,
        1988652063,
        -1961893923,
        1292428830,
        633502718,
        -80485556,
        1432370644,
        1346618550,
        -257706363,
        441732683,
        1132590960,
        666239895,
        -62139151,
        1776788295,
        1644106027,
        -1867149346,
        202329322,
        1438763379,
    ];

    #[test]
    fn values_of_arrow_cpp() {
        let mut d = ByteStreamSplitDecoder::try_new(ARROW_CPP_BSS_INT32, 4).unwrap();
        let mut got: Vec<i32> = Vec::new();
        d.decode(100, &mut got).unwrap();
        assert_eq!(got, ARROW_CPP_BSS_INT32_VALUES);
        // A narrowing that folds a check over the values it maps
        let mut d = ByteStreamSplitDecoder::try_new(ARROW_CPP_BSS_INT32, 4).unwrap();
        d.skip(7).unwrap();
        let (mut lo, mut hi) = (0i32, 0i32);
        let mut low: Vec<i16> = Vec::new();
        d.decode_map(93, &mut low, |v: i32| {
            lo = lo.min(v);
            hi = hi.max(v);
            v as i16
        })
        .unwrap();
        let want = &ARROW_CPP_BSS_INT32_VALUES[7..];
        assert_eq!(
            (lo, hi),
            (*want.iter().min().unwrap(), *want.iter().max().unwrap())
        );
        assert!(low.iter().zip(want).all(|(&l, &v)| l == v as i16));
    }

    /// Decimals of the widest width a decimal may take, and an error past
    /// it.
    #[test]
    fn decimals_of_every_width_up_to_the_bound() {
        let widths: &[usize] = or_miri(&[16, 17, 64, 65, 4096], &[16, 17, 64, 65, 256]);
        for &width in widths {
            let mut flat = Vec::new();
            for v in [-3i128, 7, i128::MIN] {
                let sign = if v < 0 { 0xff } else { 0 };
                flat.extend(std::iter::repeat_n(sign, width - 16));
                flat.extend(v.to_be_bytes());
            }
            let page = encode(&flat, width);
            let mut d = ByteStreamSplitDecoder::try_new(&page, width).unwrap();
            let mut out: Vec<i128> = vec![1];
            let r = d.decode_decimal(3, &mut out);
            match width <= MAX_DECIMAL_LEN {
                true => {
                    r.unwrap();
                    assert_eq!(out, [1, -3, 7, i128::MIN]);
                }
                false => {
                    let e = r.unwrap_err().to_string();
                    assert!(e.contains("longer than"), "{e}");
                    assert_eq!(out, [1]);
                }
            }
            // Wider than `i64`: an error, and the output as it was
            let mut d = ByteStreamSplitDecoder::try_new(&page, width).unwrap();
            let mut out: Vec<i64> = vec![1];
            assert!(d.decode_decimal(3, &mut out).is_err());
            assert_eq!(out, [1]);
        }
    }

    #[test]
    fn simd_gather4_and_gather8_match_portable_across_lengths_and_offsets() {
        let mut rng = StdRng::seed_from_u64(0xB55_4848);
        let count = or_miri(310usize, 140usize);
        let ats: &[usize] = or_miri(&[0, 1, 7, 15, 16, 17, 31, 32, 33], &[0, 1, 15, 32]);
        let ns: &[usize] = or_miri(
            &[
                0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 260,
            ],
            &[0, 1, 15, 16, 32, 33, 65],
        );
        for width in [4usize, 8] {
            let flat = random_bytes(&mut rng, count * width);
            let page = encode(&flat, width);
            for &at in ats {
                for &n in ns {
                    if at + n > count {
                        continue;
                    }
                    let mut dec = ByteStreamSplitDecoder::try_new(&page, width).unwrap();
                    dec.skip(at).unwrap();
                    let mut got = Vec::new();
                    dec.decode_fixed(n, &mut got).unwrap();
                    assert_eq!(
                        got,
                        flat[at * width..(at + n) * width],
                        "width={width} at={at} n={n}"
                    );
                }
            }
        }
    }

    #[test]
    fn select_dense_sparse_and_dense_match_full_decode_including_float_bits() {
        fn check_select<T: PlainValue + CompactPrimitive + Default>(
            rng: &mut StdRng,
            flat: &[u8],
            count: usize,
        ) {
            let w = T::WIDTH;
            let page = encode(flat, w);
            let mut full_dec = ByteStreamSplitDecoder::try_new(&page, w).unwrap();
            let mut full: Vec<T> = Vec::new();
            full_dec.decode(count, &mut full).unwrap();

            let to_bytes = |vals: &[T]| -> Vec<u8> {
                let mut b = vec![0u8; vals.len() * w];
                for (c, &x) in b.chunks_mut(w).zip(vals) {
                    x.write_le(c);
                }
                b
            };

            let starts = or_miri(&[0usize, 3, 19][..], &[3usize][..]);
            let lens = or_miri(
                &[0usize, 1, 7, 64, 65, 255, 256, 270][..],
                &[0usize, 1, 65][..],
            );
            let bit_offsets = or_miri(&[0usize, 1, 13, 63, 64, 71][..], &[0usize, 63][..]);
            let densities = or_miri(
                &[0usize, 1, 5, 12, 13, 50, 99, 100][..],
                &[0usize, 5, 50, 100][..],
            );
            for &start in starts {
                for &len in lens {
                    if start + len > count {
                        continue;
                    }
                    for &bit_offset in bit_offsets {
                        for &density_pct in densities {
                            let total_bits = bit_offset + len;
                            let mut words = vec![0u64; total_bits.div_ceil(64).max(1)];
                            let mut expected: Vec<T> = Vec::new();
                            for i in 0..len {
                                let set = match density_pct {
                                    0 => false,
                                    100 => true,
                                    p => rng.random_range(0..100) < p,
                                };
                                if set {
                                    let bit = bit_offset + i;
                                    words[bit / 64] |= 1u64 << (bit % 64);
                                    expected.push(full[start + i]);
                                }
                            }
                            let selected = expected.len();
                            let mask = WordMask::try_new(&words, bit_offset, len).unwrap();
                            assert_eq!(mask.valid_count(), selected);

                            let mut dec = ByteStreamSplitDecoder::try_new(&page, w).unwrap();
                            dec.skip(start).unwrap();
                            let mut got: Vec<T> = Vec::new();
                            dec.select_dense_into(mask, &mut got).unwrap();
                            assert_eq!(dec.len(), count - start - len);
                            assert_eq!(
                                to_bytes(&got),
                                to_bytes(&expected),
                                "select_dense_into w={w} start={start} len={len} off={bit_offset} pct={density_pct}"
                            );

                            if !cfg!(miri) || len == 65 {
                                let mut dec_prefixed =
                                    ByteStreamSplitDecoder::try_new(&page, w).unwrap();
                                dec_prefixed.skip(start).unwrap();
                                let mut got_prefixed = vec![T::default()];
                                dec_prefixed
                                    .select_dense_into(mask, &mut got_prefixed)
                                    .unwrap();
                                assert_eq!(to_bytes(&got_prefixed[1..]), to_bytes(&expected));
                            }

                            let mut dec2 = ByteStreamSplitDecoder::try_new(&page, w).unwrap();
                            dec2.skip(start).unwrap();
                            let mut got_map: Vec<T> = Vec::new();
                            dec2.select_dense_map_into(mask, &mut got_map, |v: T| v)
                                .unwrap();
                            assert_eq!(to_bytes(&got_map), to_bytes(&expected));

                            let mut dec3 = ByteStreamSplitDecoder::try_new(&page, w).unwrap();
                            dec3.skip(start).unwrap();
                            let mut got_slice = vec![T::default(); selected];
                            dec3.select_dense_map_slice(mask, &mut got_slice, |v: T| v)
                                .unwrap();
                            assert_eq!(to_bytes(&got_slice), to_bytes(&expected));
                        }
                    }
                }
            }
        }

        let mut rng = StdRng::seed_from_u64(0x5E1E_C7B5);
        let count = or_miri(300usize, 70usize);
        let flat2 = random_bytes(&mut rng, count * 2);
        let flat4 = random_bytes(&mut rng, count * 4);
        let flat8 = random_bytes(&mut rng, count * 8);
        check_select::<u16>(&mut rng, &flat2, count);
        if !cfg!(miri) {
            check_select::<i32>(&mut rng, &flat4, count);
            check_select::<u32>(&mut rng, &flat4, count);
            check_select::<i64>(&mut rng, &flat8, count);
            check_select::<u64>(&mut rng, &flat8, count);
        }

        let page4 = encode(&flat4[..16], 4);
        let mut err_dec = ByteStreamSplitDecoder::try_new(&page4, 4).unwrap();
        let words = [0b1011u64];
        let mask_ok = WordMask::try_new(&words, 0, 4).unwrap();
        let mask_long = WordMask::try_new(&words, 0, 5).unwrap();
        let mut out_u64 = vec![77u64];
        assert!(err_dec.select_dense_into(mask_ok, &mut out_u64).is_err());
        assert_eq!(out_u64, [77]);
        let mut out_u32 = vec![88u32];
        assert!(err_dec.select_dense_into(mask_long, &mut out_u32).is_err());
        assert_eq!(out_u32, [88]);
        assert_eq!(err_dec.len(), 4);

        // Floats with exact IEEE 754 bit patterns: -0.0, +0.0, infinities,
        // subnormals, and custom quiet/signaling NaN payloads.
        let mut f32_flat = Vec::with_capacity(count * 4);
        let f32_edges = [
            0x0000_0000u32,
            0x8000_0000,
            0x7F80_0000,
            0xFF80_0000,
            0x7FC0_1234,
            0xFFC0_ABCD,
            0x7F80_0001,
            0x0000_0001,
        ];
        for i in 0..count {
            let bits = if i < f32_edges.len() {
                f32_edges[i]
            } else {
                rng.random::<u32>()
            };
            f32_flat.extend_from_slice(&bits.to_le_bytes());
        }
        check_select::<f32>(&mut rng, &f32_flat, count);

        let mut f64_flat = Vec::with_capacity(count * 8);
        let f64_edges = [
            0x0000_0000_0000_0000u64,
            0x8000_0000_0000_0000,
            0x7FF0_0000_0000_0000,
            0xFFF0_0000_0000_0000,
            0x7FF8_1234_5678_9ABCu64,
            0xFFF8_FEDC_BA98_7654u64,
            0x7FF0_0000_0000_0001,
            0x0000_0000_0000_0001,
        ];
        for i in 0..count {
            let bits = if i < f64_edges.len() {
                f64_edges[i]
            } else {
                rng.random::<u64>()
            };
            f64_flat.extend_from_slice(&bits.to_le_bytes());
        }
        check_select::<f64>(&mut rng, &f64_flat, count);
    }

    #[test]
    fn bss_bound_swap_fork_and_short_slice() {
        let v4: Vec<u32> = vec![10, 20, 30, 40, 50, 60];
        let f4: Vec<u8> = v4.iter().flat_map(|v| v.to_le_bytes()).collect();
        let p4 = encode(&f4, 4);

        let v8: Vec<u64> = vec![100, 200, 300, 400, 500, 600, 700, 800];
        let f8: Vec<u8> = v8.iter().flat_map(|v| v.to_le_bytes()).collect();
        let p8 = encode(&f8, 8);

        let mut st4 = ByteStreamSplitState::try_new(&p4, 4).unwrap();
        let mut st8 = ByteStreamSplitState::try_new(&p8, 8).unwrap();
        {
            let mut b4 = st4.bind(&p4);
            let mut b8 = st8.bind(&p8);
            let mut peek = Vec::new();
            b4.fork().decode::<u32>(2, &mut peek).unwrap();
            assert_eq!(peek, [10, 20]);

            std::mem::swap(&mut b4, &mut b8);
            assert_eq!(b4.width(), 8);
            assert_eq!(b8.width(), 4);
            let mut o8 = Vec::new();
            b4.decode::<u64>(3, &mut o8).unwrap();
            assert_eq!(o8, [100, 200, 300]);
            let mut o4 = Vec::new();
            b8.decode::<u32>(2, &mut o4).unwrap();
            assert_eq!(o4, [10, 20]);
        }
        let mut rem4 = Vec::new();
        st4.bind(&p4).decode::<u32>(4, &mut rem4).unwrap();
        assert_eq!(rem4, [30, 40, 50, 60]);
        let mut rem8 = Vec::new();
        st8.bind(&p8).decode::<u64>(5, &mut rem8).unwrap();
        assert_eq!(rem8, [400, 500, 600, 700, 800]);

        let mut short_st = ByteStreamSplitState::try_new(&p8, 8).unwrap();
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = short_st.bind(&p8[..p8.len() - 1]);
            }))
            .is_err()
        );
    }
}
