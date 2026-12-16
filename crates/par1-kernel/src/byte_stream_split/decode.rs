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
//! the streams zipped, a byte stored at a time, with no bounds check or
//! branch in it, the shape the compiler vectorizes into interleaving
//! stores; width 8 in two such passes per block (pairs of streams, then 4
//! streams of pairs);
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
use par1_ir::bit::WordMask;

use crate::buffers::{as_uninit, reserve};
use crate::compact::CompactPrimitive;
#[cfg(target_endian = "little")]
use crate::dispatch::{CpuToken, KernelRunner};
use crate::plain::PlainValue;
use crate::plain::decode::{DecimalNative, MAX_DECIMAL_LEN, decimal_error, decode_decimal};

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
            pos: 0,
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

    /// Writes the next `dst.len() / width` values, their bytes back to back,
    /// to `dst`, every element of which it writes, and moves past them.
    ///
    /// The caller checks that `dst.len()` is a multiple of the width and
    /// that the values are left.
    #[inline(never)]
    fn gather(&mut self, dst: &mut [MaybeUninit<u8>]) {
        let n = dst.len() / self.width;
        debug_assert!(n * self.width == dst.len() && n <= self.len());
        let (page, count, at) = (self.data, self.count, self.pos);
        match self.width {
            1 => gather1(&page[at..at + n], dst),
            2 => gather2(page, count, at, dst),
            4 => gather4(page, count, at, dst),
            8 => gather8(page, count, at, dst),
            16 => gather_w::<16>(page, count, at, dst),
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
    ///
    /// `f` is called once per value, in order, so that a closure can fold a
    /// check over the values (a range, for a narrowing).
    pub fn decode_map<P: PlainValue, T>(
        &mut self,
        n: usize,
        out: &mut Vec<T>,
        mut f: impl FnMut(P) -> T,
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
    /// `T` is accepted when its extra leading bytes only repeat the sign,
    /// and a decimal of more than [`MAX_DECIMAL_LEN`] bytes is an error.
    ///
    /// The values are gathered 4096 bytes at a time into a buffer on the
    /// stack.
    pub fn decode_decimal<T: DecimalNative>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        self.check_count(n)?;
        if self.width > MAX_DECIMAL_LEN {
            return Err(decimal_error::<T>(self.width));
        }
        reserve(out, n)?;
        let had = out.len();
        let mut buf = [0u8; DECIMAL_BYTES];
        let r = self.decimals_through(n, &mut buf, out);
        if r.is_err() {
            out.truncate(had);
        }
        r
    }

    /// The decimals of [`Self::decode_decimal`], gathered into `buf`, of at
    /// least one value.
    fn decimals_through<T: DecimalNative>(
        &mut self,
        n: usize,
        buf: &mut [u8],
        out: &mut Vec<T>,
    ) -> Result<()> {
        let per_chunk = buf.len() / self.width;
        let mut left = n;
        while left > 0 {
            let k = left.min(per_chunk);
            let bytes = &mut buf[..k * self.width];
            // SAFETY: `gather` writes only initialized bytes
            self.gather(unsafe { as_uninit(bytes) });
            decode_decimal(bytes, k, self.width, out)?;
            left -= k;
        }
        Ok(())
    }

    /// Skips the next `n` values.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.check_count(n)?;
        self.pos += n;
        Ok(())
    }

    /// Appends the values selected by `mask` to `out` and advances `self` by
    /// `mask.len()` values.
    ///
    /// When selectivity is at most 12.5% (`selected * 8 <= len`), gathers only
    /// the selected bytes directly from each plane without transposing
    /// unselected rows. Otherwise transposes active 256-value chunks on the
    /// stack and compacts selected lanes directly into `out`'s spare capacity.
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
                self.pos += len;
                return Ok(());
            }
            // Reserve 8 extra slack slots for dense SIMD compaction so wide
            // compress-store writes stay within spare capacity on every block.
            let extra = if selected.saturating_mul(8) <= len {
                selected
            } else {
                selected.saturating_add(8)
            };
            reserve(out, extra)?;
            let spare = out.spare_capacity_mut();
            let spare_cap = spare.len();
            let dst = spare.as_mut_ptr();
            // SAFETY: `PlainValue` is sealed to `{u16, i32, u32, f32, i64, u64, f64}`,
            // all padding-free with `align == size`. `check_width` and `check_count`
            // succeeded above, `selected == mask.valid_count()`, and `dst` holds
            // `spare_cap >= selected` writable aligned slots.
            unsafe {
                match size_of::<T>() {
                    2 => self.select_dense_u16(mask, selected, dst.cast::<u16>(), spare_cap),
                    4 => self.select_dense_u32(mask, selected, dst.cast::<u32>(), spare_cap),
                    8 => self.select_dense_u64(mask, selected, dst.cast::<u64>(), spare_cap),
                    _ => unreachable!("unsupported PlainValue width"),
                }
            }
            // SAFETY: `select_dense_*` initialized exactly `selected` elements after `out.len()`.
            unsafe { out.set_len(out.len() + selected) };
            Ok(())
        }

        #[cfg(not(target_endian = "little"))]
        self.select_dense_map_into(mask, out, |v: T| v)
    }

    #[cfg(target_endian = "little")]
    #[inline(never)]
    unsafe fn select_dense_u16(
        &mut self,
        mask: WordMask<'_>,
        selected: usize,
        dst: *mut u16,
        spare_cap: usize,
    ) {
        // SAFETY: forwarded from `select_dense_into`.
        unsafe { self.select_dense_unit(mask, selected, dst, spare_cap) };
    }

    #[cfg(target_endian = "little")]
    #[inline(never)]
    unsafe fn select_dense_u32(
        &mut self,
        mask: WordMask<'_>,
        selected: usize,
        dst: *mut u32,
        spare_cap: usize,
    ) {
        // SAFETY: forwarded from `select_dense_into`.
        unsafe { self.select_dense_unit(mask, selected, dst, spare_cap) };
    }

    #[cfg(target_endian = "little")]
    #[inline(never)]
    unsafe fn select_dense_u64(
        &mut self,
        mask: WordMask<'_>,
        selected: usize,
        dst: *mut u64,
        spare_cap: usize,
    ) {
        // SAFETY: forwarded from `select_dense_into`.
        unsafe { self.select_dense_unit(mask, selected, dst, spare_cap) };
    }

    /// Writes the `selected == mask.valid_count()` values selected by `mask`
    /// into `dst` (writable for `spare_cap >= selected` aligned elements) and
    /// advances `self` by `mask.len()` values.
    #[cfg(target_endian = "little")]
    unsafe fn select_dense_unit<T: PlainValue + CompactPrimitive + Default>(
        &mut self,
        mask: WordMask<'_>,
        selected: usize,
        dst: *mut T,
        spare_cap: usize,
    ) {
        let len = mask.len();
        debug_assert_eq!(self.width, T::WIDTH);
        debug_assert!(len <= self.len());
        debug_assert!(spare_cap >= selected);
        if selected.saturating_mul(8) <= len {
            let page = self.data;
            let count = self.count;
            let base = self.pos;
            let mut write = 0usize;
            let mut row = 0usize;
            while row < len {
                let (mut w, width) = mask.word_at(row);
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let idx = base + row + bit;
                    // SAFETY: `write < selected <= spare_cap` because `selected`
                    // equals the verified set-bit count of `mask`.
                    unsafe {
                        dst.add(write)
                            .write(gather_sparse_value::<T>(page, count, idx));
                    }
                    write += 1;
                }
                row += width;
            }
            debug_assert_eq!(write, selected);
            self.pos += len;
            return;
        }

        struct DenseRunner<'a, 'b, 'm, T> {
            decoder: &'b mut ByteStreamSplitDecoder<'a>,
            mask: WordMask<'m>,
            dst: *mut T,
            spare_cap: usize,
        }
        impl<T: PlainValue + CompactPrimitive + Default> KernelRunner for DenseRunner<'_, '_, '_, T> {
            type Output = usize;

            #[inline(always)]
            fn run<C: CpuToken>(self, token: C) -> usize {
                let len = self.mask.len();
                let mut buf = [T::default(); CHUNK];
                let mut done = 0usize;
                let mut written = 0usize;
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
                        self.decoder.pos += k;
                        done += k;
                        continue;
                    }
                    // SAFETY: `buf` holds `k` values of `T` (`k * T::WIDTH` bytes);
                    // `gather` initializes every byte of `raw_dst` and never writes
                    // uninitialized bytes.
                    let raw_dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            buf.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                            k * T::WIDTH,
                        )
                    };
                    self.decoder.gather(raw_dst);
                    for (wi, &w) in mwords[..nw].iter().enumerate() {
                        if w == 0 {
                            continue;
                        }
                        let start_i = wi * 64;
                        let end_i = (start_i + 64).min(k);
                        // SAFETY: `end_i - start_i <= 64`, `w` has zero bits at
                        // positions `>= end_i - start_i`, `buf` is disjoint from
                        // `self.dst`, and `self.spare_cap - written` covers all
                        // remaining selected elements.
                        let wrote = unsafe {
                            T::compact_chunk_with(
                                &buf[start_i..end_i],
                                w,
                                self.dst.add(written),
                                self.spare_cap - written,
                                token,
                            )
                        };
                        written += wrote;
                    }
                    done += k;
                }
                written
            }
        }
        let written = crate::dispatch_tiers!(
            DenseRunner {
                decoder: self,
                mask,
                dst,
                spare_cap,
            };
            when cfg!(not(miri)) => Avx2Popcnt,
            Baseline
        );
        debug_assert_eq!(written, selected);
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
            self.pos += len;
            return Ok(());
        }
        reserve(out, selected)?;
        self.select_dense_map_uninit(mask, &mut out.spare_capacity_mut()[..selected], f);
        // SAFETY: `select_dense_map_uninit` initialized all `selected` elements.
        unsafe { out.set_len(out.len() + selected) };
        Ok(())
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
        // SAFETY: `select_dense_map_uninit` writes only initialized `T` values.
        self.select_dense_map_uninit(mask, unsafe { as_uninit(&mut out[..selected]) }, f);
        Ok(())
    }

    /// Shared mapped selection driver writing exactly `dst.len()` initialized
    /// elements selected by `mask` and advancing `self` by `mask.len()`.
    #[inline(always)]
    fn select_dense_map_uninit<P: PlainValue, T: Copy>(
        &mut self,
        mask: WordMask<'_>,
        dst: &mut [MaybeUninit<T>],
        mut f: impl FnMut(P) -> T,
    ) {
        let len = mask.len();
        let selected = dst.len();
        if selected == 0 {
            self.pos += len;
            return;
        }
        let mut write = 0usize;
        if selected.saturating_mul(8) <= len {
            let page = self.data;
            let count = self.count;
            let base = self.pos;
            let mut row = 0usize;
            while row < len {
                let (mut w, width) = mask.word_at(row);
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let idx = base + row + bit;
                    dst[write].write(f(gather_sparse_value::<P>(page, count, idx)));
                    write += 1;
                }
                row += width;
            }
            debug_assert_eq!(write, selected);
            self.pos += len;
            return;
        }

        let mut buf = [0u8; 8 * CHUNK];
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
                self.pos += k;
                done += k;
                continue;
            }
            let bytes = &mut buf[..k * P::WIDTH];
            // SAFETY: `gather` writes only initialized bytes.
            self.gather(unsafe { as_uninit(bytes) });
            let src = bytes.as_ptr();
            for (wi, &word) in mwords[..nw].iter().enumerate() {
                let mut w = word;
                let base_i = wi * 64;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    // SAFETY: `base_i + bit < k`, so `(base_i + bit) * P::WIDTH`
                    // lies within `bytes` and holds a valid `P::PlainBytes`.
                    let raw = unsafe {
                        src.add((base_i + bit) * P::WIDTH)
                            .cast::<P::PlainBytes>()
                            .read_unaligned()
                    };
                    dst[write].write(f(P::from_plain_bytes(raw)));
                    write += 1;
                }
            }
            done += k;
        }
        debug_assert_eq!(write, selected);
    }
}

/// Reads a single `BYTE_STREAM_SPLIT` value at index `idx` directly from the
/// `P::WIDTH` byte planes without transposing neighboring values.
#[inline(always)]
fn gather_sparse_value<P: PlainValue>(page: &[u8], count: usize, idx: usize) -> P {
    const { assert!(size_of::<P::PlainBytes>() <= 8) };
    debug_assert!(idx < count);
    debug_assert_eq!(page.len(), count * P::WIDTH);
    let mut raw = [0u8; 8];
    let base = page.as_ptr();
    // SAFETY: caller verified `idx < count` and `page.len() == count * P::WIDTH`,
    // so `k * count + idx < page.len()` for all `k < P::WIDTH`.
    unsafe {
        match P::WIDTH {
            2 => {
                raw[0] = *base.add(idx);
                raw[1] = *base.add(count + idx);
            }
            4 => {
                raw[0] = *base.add(idx);
                raw[1] = *base.add(count + idx);
                raw[2] = *base.add(2 * count + idx);
                raw[3] = *base.add(3 * count + idx);
            }
            8 => {
                raw[0] = *base.add(idx);
                raw[1] = *base.add(count + idx);
                raw[2] = *base.add(2 * count + idx);
                raw[3] = *base.add(3 * count + idx);
                raw[4] = *base.add(4 * count + idx);
                raw[5] = *base.add(5 * count + idx);
                raw[6] = *base.add(6 * count + idx);
                raw[7] = *base.add(7 * count + idx);
            }
            w => {
                for (k, slot) in raw.iter_mut().take(w).enumerate() {
                    *slot = *base.add(k * count + idx);
                }
            }
        }
        let bytes = raw.as_ptr().cast::<P::PlainBytes>().read_unaligned();
        P::from_plain_bytes(bytes)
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
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let (s, dst) = {
        let done = if n >= 32 && crate::dispatch::has_avx2() {
            // SAFETY: AVX2 availability was checked immediately above.
            unsafe { avx2::gather4(&s, dst) }
        } else {
            0usize
        };
        let s = s.map(|st| &st[done..]);
        let dst = &mut dst[4 * done..];
        let done_sse = sse2::gather4(&s, dst);
        (s.map(|st| &st[done_sse..]), &mut dst[4 * done_sse..])
    };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    let (s, dst) = {
        let done = neon::gather4(&s, dst);
        (s.map(|st| &st[done..]), &mut dst[4 * done..])
    };
    gather4_portable(&s, dst);
}

#[inline(always)]
fn gather4_portable(s: &[&[u8]; 4], dst: &mut [MaybeUninit<u8>]) {
    let values = dst.as_chunks_mut::<4>().0.iter_mut();
    // Four stores of a byte each, not one of the 4 bytes as an array: the
    // first is the shape that vectorized into interleaving stores when
    // measured, the second was built out of shifts. The zips bound the
    // loop: no index may be added to it
    for ((((v, &a), &b), &c), &d) in values.zip(s[0]).zip(s[1]).zip(s[2]).zip(s[3]) {
        v[0].write(a);
        v[1].write(b);
        v[2].write(c);
        v[3].write(d);
    }
}

/// [`gather_w`] for 8-byte values in two passes per block, each of the
/// shape of [`gather4`] (zipped streams, a byte or a pair stored at a time,
/// no bounds check in the loop), which vectorizes into 2-way and 4-way
/// interleaving stores: streams `k` and `k + 4` into pairs, then the 4
/// streams of pairs into the values, whose 4-byte halves are byte `j` of
/// each of them in turn.
#[inline(never)]
fn gather8(page: &[u8], count: usize, at: usize, dst: &mut [MaybeUninit<u8>]) {
    let n = dst.len() / 8;
    let s: [&[u8]; 8] = std::array::from_fn(|k| stream(page, count, k, at, n));
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let (s, dst) = {
        let done = if n >= 32 && crate::dispatch::has_avx2() {
            // SAFETY: AVX2 availability was checked immediately above.
            unsafe { avx2::gather8(&s, dst) }
        } else {
            0usize
        };
        let s = s.map(|st| &st[done..]);
        let dst = &mut dst[8 * done..];
        let done_sse = sse2::gather8(&s, dst);
        (s.map(|st| &st[done_sse..]), &mut dst[8 * done_sse..])
    };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    let (s, dst) = {
        let done = neon::gather8(&s, dst);
        (s.map(|st| &st[done..]), &mut dst[8 * done..])
    };
    gather8_portable(&s, dst);
}

#[inline(always)]
fn gather8_portable(s: &[&[u8]; 8], dst: &mut [MaybeUninit<u8>]) {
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
        // A byte at a time, as in `gather4`
        for ((((h, &a), &b), &c), &d) in halves.zip(p0).zip(p1).zip(p2).zip(p3) {
            h[0].write(a);
            h[1].write(b);
            h[2].write(c);
            h[3].write(d);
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

/// SSE2 interleaving of 16 values of every stream at a time, for widths 4
/// and 8: the unpacks of bytes, then of pairs (then of 4-byte halves) of
/// two streams, as Arrow C++ does. The x86_64 baseline has SSE2, and the
/// compiler does not vectorize the portable loops into these.
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod sse2 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpackhi_epi16,
        _mm_unpackhi_epi32, _mm_unpacklo_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi32,
    };
    use std::mem::MaybeUninit;

    /// Writes the first `16 * (n / 16)` of the `n = s[0].len()` values of
    /// the 4 streams `s`, all of length `n`, to `dst`, of `4 * n` bytes, and
    /// returns their number.
    pub(super) fn gather4(s: &[&[u8]; 4], dst: &mut [MaybeUninit<u8>]) -> usize {
        let n = s[0].len();
        assert!(s.iter().all(|st| st.len() == n) && dst.len() == 4 * n);
        let groups = n / 16;
        let out = dst.as_mut_ptr();
        for g in 0..groups {
            // SAFETY: the 16 bytes from `16 * g` are within every stream of
            // `n` values, and the 64 bytes from `64 * g` within `dst`, as
            // `16 * g + 16 <= n`; the loads and stores are unaligned; SSE2 is
            // part of the x86_64 baseline
            unsafe {
                // No `array::map`: it was not inlined
                let at = |k: usize| _mm_loadu_si128(s[k].as_ptr().add(16 * g).cast());
                let (a, b, c, d) = (at(0), at(1), at(2), at(3));
                let (ab_lo, ab_hi) = (_mm_unpacklo_epi8(a, b), _mm_unpackhi_epi8(a, b));
                let (cd_lo, cd_hi) = (_mm_unpacklo_epi8(c, d), _mm_unpackhi_epi8(c, d));
                let o = out.add(64 * g);
                _mm_storeu_si128(o.cast(), _mm_unpacklo_epi16(ab_lo, cd_lo));
                _mm_storeu_si128(o.add(16).cast(), _mm_unpackhi_epi16(ab_lo, cd_lo));
                _mm_storeu_si128(o.add(32).cast(), _mm_unpacklo_epi16(ab_hi, cd_hi));
                _mm_storeu_si128(o.add(48).cast(), _mm_unpackhi_epi16(ab_hi, cd_hi));
            }
        }
        16 * groups
    }

    /// [`gather4`] for the 8 streams `s` and `dst` of `8 * n` bytes.
    pub(super) fn gather8(s: &[&[u8]; 8], dst: &mut [MaybeUninit<u8>]) -> usize {
        let n = s[0].len();
        assert!(s.iter().all(|st| st.len() == n) && dst.len() == 8 * n);
        let groups = n / 16;
        let out = dst.as_mut_ptr();
        for g in 0..groups {
            // SAFETY: as in `gather4`, with the 128 bytes from `128 * g`
            // within `dst`
            unsafe {
                // No `array::map`: it was not inlined
                let at = |k: usize| _mm_loadu_si128(s[k].as_ptr().add(16 * g).cast());
                let (v0, v1, v2, v3) = (at(0), at(1), at(2), at(3));
                let (v4, v5, v6, v7) = (at(4), at(5), at(6), at(7));
                let lo = [
                    _mm_unpacklo_epi8(v0, v1),
                    _mm_unpacklo_epi8(v2, v3),
                    _mm_unpacklo_epi8(v4, v5),
                    _mm_unpacklo_epi8(v6, v7),
                ];
                let hi = [
                    _mm_unpackhi_epi8(v0, v1),
                    _mm_unpackhi_epi8(v2, v3),
                    _mm_unpackhi_epi8(v4, v5),
                    _mm_unpackhi_epi8(v6, v7),
                ];
                // Values 0..8 from the low halves, 8..16 from the high ones
                let o = out.add(128 * g);
                store_values8(o, lo);
                store_values8(o.add(64), hi);
            }
        }
        16 * groups
    }

    /// Stores the 8 values of 8 bytes whose byte pairs `2k, 2k + 1` are
    /// `p[k]` to the 64 bytes at `o`.
    ///
    /// # Safety
    ///
    /// `o` is writable for 64 bytes.
    #[inline(always)]
    unsafe fn store_values8(o: *mut MaybeUninit<u8>, p: [__m128i; 4]) {
        // SAFETY: the caller's; SSE2 is part of the x86_64 baseline
        unsafe {
            let (q0, q1) = (
                _mm_unpacklo_epi16(p[0], p[1]),
                _mm_unpackhi_epi16(p[0], p[1]),
            );
            let (r0, r1) = (
                _mm_unpacklo_epi16(p[2], p[3]),
                _mm_unpackhi_epi16(p[2], p[3]),
            );
            _mm_storeu_si128(o.cast(), _mm_unpacklo_epi32(q0, r0));
            _mm_storeu_si128(o.add(16).cast(), _mm_unpackhi_epi32(q0, r0));
            _mm_storeu_si128(o.add(32).cast(), _mm_unpacklo_epi32(q1, r1));
            _mm_storeu_si128(o.add(48).cast(), _mm_unpackhi_epi32(q1, r1));
        }
    }
}

/// Runtime-dispatched AVX2 interleaving of 32 values per iteration for widths
/// 4 (128 bytes) and 8 (256 bytes).
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2 {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_storeu_si256,
        _mm256_unpackhi_epi8, _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpacklo_epi8,
        _mm256_unpacklo_epi16, _mm256_unpacklo_epi32,
    };
    use std::mem::MaybeUninit;

    /// Interleaves `32 * (n / 32)` 4-byte values from 4 streams into `dst`.
    ///
    /// # Safety
    ///
    /// AVX2 must be available on the current CPU.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gather4(s: &[&[u8]; 4], dst: &mut [MaybeUninit<u8>]) -> usize {
        let n = s[0].len();
        assert!(s.iter().all(|st| st.len() == n) && dst.len() == 4 * n);
        let groups = n / 32;
        let out = dst.as_mut_ptr();
        for g in 0..groups {
            // SAFETY: AVX2 is active; `32 * g + 32 <= n` so 32-byte loads from
            // every stream and 128-byte stores at `128 * g` are in bounds.
            unsafe {
                let a = _mm256_loadu_si256(s[0].as_ptr().add(32 * g).cast());
                let b = _mm256_loadu_si256(s[1].as_ptr().add(32 * g).cast());
                let c = _mm256_loadu_si256(s[2].as_ptr().add(32 * g).cast());
                let d = _mm256_loadu_si256(s[3].as_ptr().add(32 * g).cast());
                let ab_lo = _mm256_unpacklo_epi8(a, b);
                let ab_hi = _mm256_unpackhi_epi8(a, b);
                let cd_lo = _mm256_unpacklo_epi8(c, d);
                let cd_hi = _mm256_unpackhi_epi8(c, d);
                let t0 = _mm256_unpacklo_epi16(ab_lo, cd_lo);
                let t1 = _mm256_unpackhi_epi16(ab_lo, cd_lo);
                let t2 = _mm256_unpacklo_epi16(ab_hi, cd_hi);
                let t3 = _mm256_unpackhi_epi16(ab_hi, cd_hi);
                let o = out.add(128 * g);
                _mm256_storeu_si256(o.cast(), _mm256_permute2x128_si256::<0x20>(t0, t1));
                _mm256_storeu_si256(o.add(32).cast(), _mm256_permute2x128_si256::<0x20>(t2, t3));
                _mm256_storeu_si256(o.add(64).cast(), _mm256_permute2x128_si256::<0x31>(t0, t1));
                _mm256_storeu_si256(o.add(96).cast(), _mm256_permute2x128_si256::<0x31>(t2, t3));
            }
        }
        32 * groups
    }

    /// Interleaves `32 * (n / 32)` 8-byte values from 8 streams into `dst`.
    ///
    /// # Safety
    ///
    /// AVX2 must be available on the current CPU.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gather8(s: &[&[u8]; 8], dst: &mut [MaybeUninit<u8>]) -> usize {
        let n = s[0].len();
        assert!(s.iter().all(|st| st.len() == n) && dst.len() == 8 * n);
        let groups = n / 32;
        let out = dst.as_mut_ptr();
        for g in 0..groups {
            // SAFETY: AVX2 is active; `32 * g + 32 <= n` so 32-byte loads from
            // every stream and 256-byte stores at `256 * g` are in bounds.
            unsafe {
                let v0 = _mm256_loadu_si256(s[0].as_ptr().add(32 * g).cast());
                let v1 = _mm256_loadu_si256(s[1].as_ptr().add(32 * g).cast());
                let v2 = _mm256_loadu_si256(s[2].as_ptr().add(32 * g).cast());
                let v3 = _mm256_loadu_si256(s[3].as_ptr().add(32 * g).cast());
                let v4 = _mm256_loadu_si256(s[4].as_ptr().add(32 * g).cast());
                let v5 = _mm256_loadu_si256(s[5].as_ptr().add(32 * g).cast());
                let v6 = _mm256_loadu_si256(s[6].as_ptr().add(32 * g).cast());
                let v7 = _mm256_loadu_si256(s[7].as_ptr().add(32 * g).cast());
                let lo = [
                    _mm256_unpacklo_epi8(v0, v1),
                    _mm256_unpacklo_epi8(v2, v3),
                    _mm256_unpacklo_epi8(v4, v5),
                    _mm256_unpacklo_epi8(v6, v7),
                ];
                let hi = [
                    _mm256_unpackhi_epi8(v0, v1),
                    _mm256_unpackhi_epi8(v2, v3),
                    _mm256_unpackhi_epi8(v4, v5),
                    _mm256_unpackhi_epi8(v6, v7),
                ];
                let o = out.add(256 * g);
                store_values8(o, o.add(128), lo);
                store_values8(o.add(64), o.add(192), hi);
            }
        }
        32 * groups
    }

    /// Stores values `0..8` to `o_lo` (64 bytes) and `16..24` to `o_hi` (64
    /// bytes) from in-lane interleaved byte pairs `p`.
    ///
    /// # Safety
    ///
    /// AVX2 must be active, and `o_lo` and `o_hi` must each be writable for 64
    /// bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_values8(
        o_lo: *mut MaybeUninit<u8>,
        o_hi: *mut MaybeUninit<u8>,
        p: [__m256i; 4],
    ) {
        // SAFETY: caller guarantees AVX2 and 64-byte writable ranges at `o_lo` / `o_hi`.
        unsafe {
            let q0 = _mm256_unpacklo_epi16(p[0], p[1]);
            let q1 = _mm256_unpackhi_epi16(p[0], p[1]);
            let r0 = _mm256_unpacklo_epi16(p[2], p[3]);
            let r1 = _mm256_unpackhi_epi16(p[2], p[3]);
            let w0 = _mm256_unpacklo_epi32(q0, r0);
            let w1 = _mm256_unpackhi_epi32(q0, r0);
            let w2 = _mm256_unpacklo_epi32(q1, r1);
            let w3 = _mm256_unpackhi_epi32(q1, r1);
            _mm256_storeu_si256(o_lo.cast(), _mm256_permute2x128_si256::<0x20>(w0, w1));
            _mm256_storeu_si256(
                o_lo.add(32).cast(),
                _mm256_permute2x128_si256::<0x20>(w2, w3),
            );
            _mm256_storeu_si256(o_hi.cast(), _mm256_permute2x128_si256::<0x31>(w0, w1));
            _mm256_storeu_si256(
                o_hi.add(32).cast(),
                _mm256_permute2x128_si256::<0x31>(w2, w3),
            );
        }
    }
}

/// Baseline NEON interleaving of 16 values per iteration for widths 4 and 8 on
/// `aarch64`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon {
    use std::arch::aarch64::{
        uint8x16_t, uint8x16x4_t, vld1q_u8, vreinterpretq_u8_u32, vreinterpretq_u16_u8,
        vreinterpretq_u32_u16, vst1q_u8, vst4q_u8, vzip1q_u8, vzip1q_u16, vzip1q_u32, vzip2q_u8,
        vzip2q_u16, vzip2q_u32,
    };
    use std::mem::MaybeUninit;

    /// Interleaves `16 * (n / 16)` 4-byte values from 4 streams using `st4`.
    pub(super) fn gather4(s: &[&[u8]; 4], dst: &mut [MaybeUninit<u8>]) -> usize {
        let n = s[0].len();
        assert!(s.iter().all(|st| st.len() == n) && dst.len() == 4 * n);
        let groups = n / 16;
        let out = dst.as_mut_ptr().cast::<u8>();
        for g in 0..groups {
            // SAFETY: baseline NEON on aarch64; `16 * g + 16 <= n` so 16-byte
            // loads and the 64-byte `vst4q_u8` store at `64 * g` are in bounds.
            unsafe {
                let a = vld1q_u8(s[0].as_ptr().add(16 * g));
                let b = vld1q_u8(s[1].as_ptr().add(16 * g));
                let c = vld1q_u8(s[2].as_ptr().add(16 * g));
                let d = vld1q_u8(s[3].as_ptr().add(16 * g));
                vst4q_u8(out.add(64 * g), uint8x16x4_t(a, b, c, d));
            }
        }
        16 * groups
    }

    /// Interleaves `16 * (n / 16)` 8-byte values from 8 streams using NEON zip.
    pub(super) fn gather8(s: &[&[u8]; 8], dst: &mut [MaybeUninit<u8>]) -> usize {
        let n = s[0].len();
        assert!(s.iter().all(|st| st.len() == n) && dst.len() == 8 * n);
        let groups = n / 16;
        let out = dst.as_mut_ptr().cast::<u8>();
        for g in 0..groups {
            // SAFETY: baseline NEON on aarch64; `16 * g + 16 <= n` so 16-byte
            // loads and 128-byte stores at `128 * g` are in bounds.
            unsafe {
                let v0 = vld1q_u8(s[0].as_ptr().add(16 * g));
                let v1 = vld1q_u8(s[1].as_ptr().add(16 * g));
                let v2 = vld1q_u8(s[2].as_ptr().add(16 * g));
                let v3 = vld1q_u8(s[3].as_ptr().add(16 * g));
                let v4 = vld1q_u8(s[4].as_ptr().add(16 * g));
                let v5 = vld1q_u8(s[5].as_ptr().add(16 * g));
                let v6 = vld1q_u8(s[6].as_ptr().add(16 * g));
                let v7 = vld1q_u8(s[7].as_ptr().add(16 * g));
                let lo = [
                    vzip1q_u8(v0, v1),
                    vzip1q_u8(v2, v3),
                    vzip1q_u8(v4, v5),
                    vzip1q_u8(v6, v7),
                ];
                let hi = [
                    vzip2q_u8(v0, v1),
                    vzip2q_u8(v2, v3),
                    vzip2q_u8(v4, v5),
                    vzip2q_u8(v6, v7),
                ];
                let o = out.add(128 * g);
                store_values8(o, lo);
                store_values8(o.add(64), hi);
            }
        }
        16 * groups
    }

    /// Stores 8 interleaved 8-byte values (64 bytes) from byte pairs `p`.
    ///
    /// # Safety
    ///
    /// `o` must be writable for 64 bytes.
    #[inline(always)]
    unsafe fn store_values8(o: *mut u8, p: [uint8x16_t; 4]) {
        // SAFETY: baseline NEON on aarch64; caller guarantees 64 writable bytes at `o`.
        unsafe {
            let p0 = vreinterpretq_u16_u8(p[0]);
            let p1 = vreinterpretq_u16_u8(p[1]);
            let p2 = vreinterpretq_u16_u8(p[2]);
            let p3 = vreinterpretq_u16_u8(p[3]);
            let q0 = vreinterpretq_u32_u16(vzip1q_u16(p0, p1));
            let q1 = vreinterpretq_u32_u16(vzip2q_u16(p0, p1));
            let r0 = vreinterpretq_u32_u16(vzip1q_u16(p2, p3));
            let r1 = vreinterpretq_u32_u16(vzip2q_u16(p2, p3));
            vst1q_u8(o, vreinterpretq_u8_u32(vzip1q_u32(q0, r0)));
            vst1q_u8(o.add(16), vreinterpretq_u8_u32(vzip2q_u32(q0, r0)));
            vst1q_u8(o.add(32), vreinterpretq_u8_u32(vzip1q_u32(q1, r1)));
            vst1q_u8(o.add(48), vreinterpretq_u8_u32(vzip2q_u32(q1, r1)));
        }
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
        for width in (1..=17).chain([24, 31, 32, 33, 100]) {
            for _ in 0..or_miri(20, 2) {
                let n = match rng.random_range(0..3) {
                    0 => rng.random_range(0..20),
                    _ => rng.random_range(0..or_miri(1200, 100)),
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
        for width in 1..=40 {
            let n = rng.random_range(0..or_miri(3000, 24));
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
        for width in [16, 17, 64, 65, 4096] {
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
        for width in [4usize, 8] {
            let count = 310usize;
            let flat = random_bytes(&mut rng, count * width);
            let page = encode(&flat, width);
            for &at in &[0usize, 1, 7, 15, 16, 17, 31, 32, 33] {
                for &n in &[
                    0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 260,
                ] {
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

            let starts = or_miri(&[0usize, 3, 19][..], &[0usize, 3][..]);
            let lens = or_miri(
                &[0usize, 1, 7, 64, 65, 255, 256, 270][..],
                &[0usize, 1, 65, 270][..],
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
                            // SAFETY: `selected` was tallied directly from the set bits in `mask`.
                            let counted = unsafe { mask.with_valid_unchecked(selected) };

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

                            let mut dec_counted =
                                ByteStreamSplitDecoder::try_new(&page, w).unwrap();
                            dec_counted.skip(start).unwrap();
                            let mut got_counted = vec![T::default()];
                            dec_counted
                                .select_dense_into(counted, &mut got_counted)
                                .unwrap();
                            assert_eq!(to_bytes(&got_counted[1..]), to_bytes(&expected));

                            let mut dec2 = ByteStreamSplitDecoder::try_new(&page, w).unwrap();
                            dec2.skip(start).unwrap();
                            let mut got_map: Vec<T> = Vec::new();
                            dec2.select_dense_map_into(mask, &mut got_map, |v: T| v)
                                .unwrap();
                            assert_eq!(to_bytes(&got_map), to_bytes(&expected));

                            let mut dec3 = ByteStreamSplitDecoder::try_new(&page, w).unwrap();
                            dec3.skip(start).unwrap();
                            let mut got_slice = vec![T::default(); selected];
                            dec3.select_dense_map_slice(counted, &mut got_slice, |v: T| v)
                                .unwrap();
                            assert_eq!(to_bytes(&got_slice), to_bytes(&expected));
                        }
                    }
                }
            }
        }

        let mut rng = StdRng::seed_from_u64(0x5E1E_C7B5);
        let count = 300usize;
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
}
