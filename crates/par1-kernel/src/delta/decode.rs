//! `DELTA_BINARY_PACKED` decoding of `INT32` and `INT64` values, under the
//! [decoding contract](crate#decoding-contract).
//!
//! [`DeltaBitPackDecoder`] decodes a page `n` values at a time. A miniblock is
//! unpacked up to 128 deltas per call of the unpack kernel, then turned into
//! values by a prefix sum over the unpacked deltas; a miniblock of bit width
//! 0, whose deltas are all the min delta, is a fill or an arithmetic
//! progression without unpacking.
//!
//! The constructor walks the block headers of the whole page, without
//! unpacking anything, so that it knows the exact end of the encoded values
//! ([`DeltaBitPackDecoder::end`], where the bytes of `DELTA_LENGTH_BYTE_ARRAY`
//! and the suffix lengths of `DELTA_BYTE_ARRAY` start), and every later read
//! is within the bytes present.
//!
//! What is accepted, chosen so that nothing a writer is known to produce
//! fails:
//!
//! - Arithmetic wraps in the width of the values, as the format specifies. For
//!   `INT32`, a first value or min delta outside the range of `i32` is taken
//!   modulo `2^32`, and deltas may be packed in up to 64 bits, of which the
//!   low 32 count: a writer that computes the deltas of `INT32` values in 64
//!   bits needs 33.
//! - The bit widths of the miniblocks after the last value are neither checked
//!   nor used, as the format allows any value there.
//! - The last miniblock is padded to its full length, as the format requires
//!   and as parquet-java, Arrow C++, arrow-go, arrow-rs, DuckDB, polars and
//!   par1 write it. Where the stream ends depends on that padding, and the
//!   rule depends on what follows the stream in its section:
//!   - A stream that ends its section ([`DeltaBitPackDecoder::try_new`]: the
//!     values of a `DELTA_BINARY_PACKED` page) may lack the padding: if the
//!     input ends before the padding does, the stream ends after the bytes of
//!     the last value. Nothing is read after it, so this decodes the values
//!     of a writer that does not pad without changing those of one that does.
//!   - A stream that other bytes follow
//!     ([`DeltaBitPackDecoder::try_new_followed`]: the lengths of
//!     `DELTA_LENGTH_BYTE_ARRAY`, the prefix and suffix lengths of
//!     `DELTA_BYTE_ARRAY`) is always taken as padded, and a section too short
//!     for the padding is an error. Taking it as unpadded there only when the
//!     section is too short would decode a writer that does not pad right on
//!     small pages and wrong, silently, on the others, where the bytes after
//!     the stream fill in for the padding.
//! - The layout must have miniblocks of a positive multiple of 32 values,
//!   which the unpacking needs, but blocks need not be a multiple of 128
//!   values. It is checked in a page of at most one value too, which has no
//!   block: every writer writes its usual layout there as well (128 values
//!   in 4 miniblocks for parquet-java, Arrow C++, arrow-go and arrow-rs, 2048
//!   in 8 for DuckDB), so a header of zero miniblocks or a zero block size is
//!   no writer's.
//! - An empty input is a page of no values, as some writers leave for a page
//!   of nulls only. Bytes after the end are ignored.
//!
//! Errors: varints longer than 10 bytes or above `u64::MAX`, counts and
//! layouts that do not fit `usize`, zero miniblocks, miniblocks of a length
//! that is not a multiple of 32, a bit width above 64 in a miniblock that
//! holds values, blocks that end past the input, and a last miniblock
//! without its padding in a stream that other bytes follow.
//!
//! A block of bit width 0 of a few bytes stands for any number of values, so
//! the caller bounds the counts it asks for by its batch size.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};

use super::binary_packed::DeltaInt;
#[cfg(target_arch = "x86_64")]
use crate::bitpack::avx2;
use crate::bitpack::unpack_groups_u32;
use crate::buffers::{as_uninit, reserve};

/// Deltas unpacked per call of the unpack kernel: 4 groups of 32.
const CHUNK: usize = 128;

/// The widest bit width of a delta.
const MAX_WIDTH: u8 = 64;

mod sealed {
    use std::mem::MaybeUninit;

    use par1_format::errors::Result;

    use super::{DeltaBitPackDecoder, DeltaValue};

    pub trait Sealed: Sized {
        /// The unsigned integer of the width of the type, in which the arithmetic
        /// wraps.
        type Lane: Copy + Default + PartialEq + Send + Sync + std::fmt::Debug + 'static;

        /// The low bits of `v`.
        fn lane(v: u64) -> Self::Lane;

        fn add(a: Self::Lane, b: Self::Lane) -> Self::Lane;

        /// `a * k`, wrapping.
        fn mul(a: Self::Lane, k: usize) -> Self::Lane;

        fn value(lane: Self::Lane) -> Self;

        /// Unpacks the `out.len() / 32` groups of 32 values of `width` (1 to 64)
        /// bits at the front of `src` to `out`, the low bits of each; bytes past
        /// the end of `src` read as zeros.
        fn unpack(width: u8, src: &[u8], out: &mut [Self::Lane]);

        /// Decodes `dst.len()` identity-mapped values directly into `dst`.
        #[inline(always)]
        fn fill_native(
            dec: &mut DeltaBitPackDecoder<'_, Self>,
            dst: &mut [MaybeUninit<Self>],
        ) -> Result<()>
        where
            Self: DeltaValue,
        {
            dec.fill(dst, &mut |v| v)
        }
    }
}

/// A physical type that [`DeltaBitPackDecoder`] decodes: `i32` or `i64`.
pub trait DeltaValue: DeltaInt + sealed::Sealed {}

/// The bytes of `src` from `start` on, at most 256, padded with zeros to 256:
/// a group of 32 values of at most 64 bits.
#[cold]
#[inline(never)]
fn padded(src: &[u8], start: usize) -> [u8; 256] {
    let mut buf = [0u8; 256];
    let tail = src.get(start..).unwrap_or_default();
    let k = tail.len().min(buf.len());
    buf[..k].copy_from_slice(&tail[..k]);
    buf
}

/// Unpacks 32 values of `w` (`33..=63`) bits each from the first `4 * w` bytes
/// of `input`, LSB first, directly from unaligned loads without a stack copy.
#[expect(unsafe_code)]
fn unpack32_wide_dyn(w: usize, input: &[u8], dst: &mut [MaybeUninit<u64>; 32]) {
    debug_assert!((33..=63).contains(&w));
    let total = 4 * w;
    let ptr = input[..total].as_ptr();
    let mask = u64::MAX >> (64 - w);
    let mut bit = 0usize;
    if w <= 57 {
        // `s <= 7` and `w <= 57` imply `s + w <= 64`, so one 8-byte load covers
        // every bit of each value.
        for slot in &mut dst[..31] {
            let byte = bit >> 3;
            let s = (bit & 7) as u32;
            // SAFETY: [local] for `i <= 30` and `w >= 33`, `bit <= 32 * w - 66`, so
            // `byte <= 4 * w - 9` and `byte + 8 < total`.
            let lo = u64::from_le(unsafe { ptr.add(byte).cast::<u64>().read_unaligned() });
            slot.write((lo >> s) & mask);
            bit += w;
        }
    } else {
        for slot in &mut dst[..31] {
            let byte = bit >> 3;
            let s = (bit & 7) as u32;
            // SAFETY: [local] for `i <= 30` and `w >= 58`, `byte <= 4 * w - 15`, so
            // `byte + 8 < total`. When `s == 0`, `(hi << 1) << 63 == 0`.
            let (lo, hi) = unsafe {
                (
                    u64::from_le(ptr.add(byte).cast::<u64>().read_unaligned()),
                    u64::from(*ptr.add(byte + 8)),
                )
            };
            slot.write(((lo >> s) | ((hi << 1) << (63 - s))) & mask);
            bit += w;
        }
    }
    let last = u64::from_le_bytes(input[total - 8..total].try_into().unwrap());
    dst[31].write(last >> (64 - w));
}

/// Unpacks `dst.len()` 32-value groups of `width` (`1..=32`) bits into `dst`,
/// zero-padding any trailing group whose bytes extend past `src`.
fn unpack_narrow_u32_uninit(width: u8, src: &[u8], dst: &mut [[MaybeUninit<u32>; 32]]) {
    let stride = 4 * usize::from(width);
    let full = if dst
        .len()
        .checked_mul(stride)
        .is_some_and(|need| need <= src.len())
    {
        dst.len()
    } else {
        src.len() / stride
    };
    if full > 0 {
        unpack_groups_u32(width, &src[..full * stride], &mut dst[..full]);
    }
    for (g, slot) in dst.iter_mut().enumerate().skip(full) {
        let pad = padded(src, g * stride);
        unpack_groups_u32(width, &pad[..stride], std::slice::from_mut(slot));
    }
}

/// Unpacks `out.len() / 32` groups of `width` (`1..=32`) bits into `out`,
/// zero-padding any trailing group whose bytes extend past `src`.
#[expect(unsafe_code)]
fn unpack_narrow_u32(width: u8, src: &[u8], out: &mut [u32]) {
    let (chunks, _) = out.as_chunks_mut::<32>();
    // SAFETY: [local] `MaybeUninit<u32>` matches `u32` layout and `unpack_groups_u32`
    // writes initialized values into every slot.
    let dst = unsafe {
        std::slice::from_raw_parts_mut(
            chunks.as_mut_ptr().cast::<[MaybeUninit<u32>; 32]>(),
            chunks.len(),
        )
    };
    unpack_narrow_u32_uninit(width, src, dst);
}

/// Unpacks `dst.len()` groups of `width` (`33..=64`) bits into `dst`,
/// zero-padding any trailing group whose bytes extend past `src`.
fn unpack_wide_u64_uninit(width: u8, src: &[u8], dst: &mut [[MaybeUninit<u64>; 32]]) {
    let w = usize::from(width);
    let stride = 4 * w;
    if w == 64 {
        for (g, slot) in dst.iter_mut().enumerate() {
            let start = g * 256;
            let bytes = src.get(start..start + 256);
            let pad;
            let block = match bytes {
                Some(b) => b,
                None => {
                    pad = padded(src, start);
                    &pad[..]
                }
            };
            for (d, c) in slot.iter_mut().zip(block.as_chunks::<8>().0) {
                d.write(u64::from_le_bytes(*c));
            }
        }
        return;
    }
    for (g, slot) in dst.iter_mut().enumerate() {
        let start = g * stride;
        match src.get(start..start + stride) {
            Some(bytes) => unpack32_wide_dyn(w, bytes, slot),
            None => unpack32_wide_dyn(w, &padded(src, start), slot),
        }
    }
}

/// Unpacks `out.len() / 32` groups of `width` (`33..=64`) bits into `out`,
/// zero-padding any trailing group whose bytes extend past `src`.
#[expect(unsafe_code)]
fn unpack_wide_u64(width: u8, src: &[u8], out: &mut [u64]) {
    let (chunks, _) = out.as_chunks_mut::<32>();
    // SAFETY: [local] `MaybeUninit<u64>` matches `u64` layout and `unpack_wide_u64_uninit`
    // writes initialized values into every slot.
    let dst = unsafe {
        std::slice::from_raw_parts_mut(
            chunks.as_mut_ptr().cast::<[MaybeUninit<u64>; 32]>(),
            chunks.len(),
        )
    };
    unpack_wide_u64_uninit(width, src, dst);
}

/// Portable fallback for `i32::unpack` across `width` in `0..=64`.
fn unpack_i32_portable(width: u8, src: &[u8], out: &mut [u32]) {
    match width {
        1..=32 => unpack_narrow_u32(width, src, out),
        33..=64 => {
            let w = usize::from(width);
            let mut tmp = [0u64; 32];
            for (g, dst) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                let slice = src.get(g * 4 * w..).unwrap_or_default();
                unpack_wide_u64(width, slice, &mut tmp);
                for (d, &v) in dst.iter_mut().zip(&tmp) {
                    *d = v as u32;
                }
            }
        }
        _ => out.fill(0),
    }
}

/// Portable fallback for `i64::unpack` across `width` in `0..=64`.
#[expect(unsafe_code)]
fn unpack_i64_portable(width: u8, src: &[u8], out: &mut [u64]) {
    match width {
        1..=32 => {
            let w = usize::from(width);
            let mut tmp = [[const { MaybeUninit::<u32>::uninit() }; 32]; CHUNK / 32];
            let mut done = 0usize;
            for dst in out.chunks_mut(CHUNK) {
                let groups = dst.len() / 32;
                let n = groups * 32;
                let slice = src.get((done / 8).saturating_mul(w)..).unwrap_or_default();
                unpack_narrow_u32_uninit(width, slice, &mut tmp[..groups]);
                // SAFETY: [local] `unpack_narrow_u32_uninit` initialized all `n` `u32` slots.
                let init = unsafe { std::slice::from_raw_parts(tmp.as_ptr().cast::<u32>(), n) };
                for (d, &v) in dst[..n].iter_mut().zip(init) {
                    *d = u64::from(v);
                }
                done += n;
            }
        }
        33..=64 => unpack_wide_u64(width, src, out),
        _ => out.fill(0),
    }
}

impl DeltaValue for i32 {}

impl sealed::Sealed for i32 {
    type Lane = u32;

    #[inline(always)]
    fn lane(v: u64) -> u32 {
        v as u32
    }

    #[inline(always)]
    fn add(a: u32, b: u32) -> u32 {
        a.wrapping_add(b)
    }

    #[inline(always)]
    fn mul(a: u32, k: usize) -> u32 {
        a.wrapping_mul(k as u32)
    }

    #[inline(always)]
    fn value(lane: u32) -> i32 {
        lane as i32
    }

    #[inline(never)]
    fn unpack(width: u8, src: &[u8], out: &mut [u32]) {
        #[cfg(target_arch = "x86_64")]
        let done = {
            let w = usize::from(width);
            if (1..=avx2::MAX_WIDTH).contains(&w) {
                let safe32 = avx2::safe_groups32_dyn(w, src, 0, out.len() / 32);
                if safe32 > 0 {
                    let avx_n = 32 * safe32;
                    // SAFETY: [cpu-feature] `safe_groups32_dyn` verified AVX2 support.
                    #[expect(unsafe_code)]
                    unsafe {
                        avx2::unpack_u32(w, src, &mut out[..avx_n]);
                    }
                    avx_n
                } else {
                    0
                }
            } else {
                0
            }
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done = 0usize;
        if done < out.len() {
            let rest_src = if done == 0 {
                src
            } else {
                src.get((done / 8).saturating_mul(usize::from(width))..)
                    .unwrap_or_default()
            };
            unpack_i32_portable(width, rest_src, &mut out[done..]);
        }
    }

    #[inline(never)]
    fn fill_native(
        dec: &mut DeltaBitPackDecoder<'_, Self>,
        dst: &mut [MaybeUninit<Self>],
    ) -> Result<()> {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if dst.len() >= 32 && crate::dispatch::has_avx2_popcnt() {
            // SAFETY: [cpu-feature] AVX2 availability verified immediately above.
            #[expect(unsafe_code)]
            return unsafe { fill_i32_avx2(dec, dst) };
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        if dst.len() >= 32 {
            // SAFETY: [cpu-feature] NEON is statically enabled under `target_feature = "neon"`.
            #[expect(unsafe_code)]
            return unsafe { fill_i32_neon(dec, dst) };
        }
        dec.fill_scalar(dst)
    }
}

impl DeltaValue for i64 {}

impl sealed::Sealed for i64 {
    type Lane = u64;

    #[inline(always)]
    fn lane(v: u64) -> u64 {
        v
    }

    #[inline(always)]
    fn add(a: u64, b: u64) -> u64 {
        a.wrapping_add(b)
    }

    #[inline(always)]
    fn mul(a: u64, k: usize) -> u64 {
        a.wrapping_mul(k as u64)
    }

    #[inline(always)]
    fn value(lane: u64) -> i64 {
        lane as i64
    }

    #[inline(never)]
    fn unpack(width: u8, src: &[u8], out: &mut [u64]) {
        #[cfg(target_arch = "x86_64")]
        let done = {
            let w = usize::from(width);
            if (1..=avx2::MAX_WIDTH).contains(&w) {
                let safe32 = avx2::safe_groups32_dyn(w, src, 0, out.len() / 32);
                if safe32 > 0 {
                    let avx_n = 32 * safe32;
                    // SAFETY: [cpu-feature] `safe_groups32_dyn` verified AVX2 support.
                    #[expect(unsafe_code)]
                    unsafe {
                        avx2::unpack_u64(w, src, &mut out[..avx_n]);
                    }
                    avx_n
                } else {
                    0
                }
            } else if w > avx2::MAX_WIDTH && w <= avx2::MAX_WIDTH_U64 {
                let safe32 = avx2::safe_groups32_u64_dyn(w, src, 0, out.len() / 32);
                if safe32 > 0 {
                    let avx_n = 32 * safe32;
                    // SAFETY: [cpu-feature] `safe_groups32_u64_dyn` verified AVX2 support.
                    #[expect(unsafe_code)]
                    unsafe {
                        avx2::unpack_u64_wide(w, src, &mut out[..avx_n]);
                    }
                    avx_n
                } else {
                    0
                }
            } else {
                0
            }
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done = 0usize;
        if done < out.len() {
            let rest_src = if done == 0 {
                src
            } else {
                src.get((done / 8).saturating_mul(usize::from(width))..)
                    .unwrap_or_default()
            };
            unpack_i64_portable(width, rest_src, &mut out[done..]);
        }
    }

    #[inline(never)]
    fn fill_native(
        dec: &mut DeltaBitPackDecoder<'_, Self>,
        dst: &mut [MaybeUninit<Self>],
    ) -> Result<()> {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if dst.len() >= 32 && crate::dispatch::has_avx2_popcnt() {
            // SAFETY: [cpu-feature] AVX2 availability verified immediately above.
            #[expect(unsafe_code)]
            return unsafe { fill_i64_avx2(dec, dst) };
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        if dst.len() >= 32 {
            // SAFETY: [cpu-feature] NEON is statically enabled under `target_feature = "neon"`.
            #[expect(unsafe_code)]
            return unsafe { fill_i64_neon(dec, dst) };
        }
        dec.fill_scalar(dst)
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
#[expect(unsafe_code)]
fn store_i32x8_avx2(dst: &mut [MaybeUninit<i32>; 8], v: std::arch::x86_64::__m256i) {
    // SAFETY: [local] `dst` is 8 contiguous `MaybeUninit<i32>` slots (32 writable bytes).
    unsafe { std::arch::x86_64::_mm256_storeu_si256(dst.as_mut_ptr().cast(), v) };
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
#[expect(unsafe_code)]
fn store_i64x4_avx2(dst: &mut [MaybeUninit<i64>; 4], v: std::arch::x86_64::__m256i) {
    // SAFETY: [local] `dst` is 4 contiguous `MaybeUninit<i64>` slots (32 writable bytes).
    unsafe { std::arch::x86_64::_mm256_storeu_si256(dst.as_mut_ptr().cast(), v) };
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
fn fused_unpack_prefix_i32_avx2(
    width: usize,
    src: &[u8],
    min: u32,
    last: u32,
    dst: &mut [MaybeUninit<i32>],
) -> u32 {
    use std::arch::x86_64::{
        _mm_cvtsi128_si32, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_permute2x128_si256,
        _mm256_permutevar8x32_epi32, _mm256_set1_epi32, _mm256_shuffle_epi32, _mm256_slli_si256,
    };
    assert!(dst.len().is_multiple_of(8));
    let (chunks, _) = dst.as_chunks_mut::<8>();
    let min_v = _mm256_set1_epi32(min as i32);
    let mut carry = _mm256_set1_epi32(last as i32);
    let sevens = _mm256_set1_epi32(7);
    avx2::for_each8(width, src, chunks.len(), |k, raw| {
        let d = _mm256_add_epi32(raw, min_v);
        let s1 = _mm256_add_epi32(d, _mm256_slli_si256::<4>(d));
        let s2 = _mm256_add_epi32(s1, _mm256_slli_si256::<8>(s1));
        let lo_sum = _mm256_shuffle_epi32::<0xFF>(s2);
        let cross = _mm256_permute2x128_si256::<0x08>(lo_sum, lo_sum);
        let prefix = _mm256_add_epi32(s2, cross);
        let vals = _mm256_add_epi32(prefix, carry);
        store_i32x8_avx2(&mut chunks[k], vals);
        let total = _mm256_permutevar8x32_epi32(prefix, sevens);
        carry = _mm256_add_epi32(carry, total);
    });
    _mm_cvtsi128_si32(_mm256_castsi256_si128(carry)) as u32
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
fn fill_i32_avx2(
    dec: &mut DeltaBitPackDecoder<'_, i32>,
    mut dst: &mut [MaybeUninit<i32>],
) -> Result<()> {
    if dec.first
        && let Some((d, rest)) = std::mem::take(&mut dst).split_first_mut()
    {
        d.write(dec.last as i32);
        dec.first = false;
        dec.left -= 1;
        dst = rest;
    }

    let mut buf = [0u32; CHUNK];
    while !dst.is_empty() {
        if dec.index == dec.miniblock_len {
            dec.next_miniblock()?;
        }
        let k = dst.len().min(dec.miniblock_len - dec.index);
        if dec.width == 0 {
            let (head, rest) = std::mem::take(&mut dst).split_at_mut(k);
            dec.run(head);
            dec.index += k;
            dec.left -= k;
            dst = rest;
            continue;
        }
        let w = usize::from(dec.width);
        if dec.index == 0 && k >= 32 && w <= avx2::MAX_WIDTH {
            let full32 = (k / 32) * 32;
            let groups8 = full32 / 8;
            if avx2::safe_groups8_unchecked_dyn(w, dec.data.len(), dec.at, groups8) == groups8 {
                let (head, rest) = std::mem::take(&mut dst).split_at_mut(full32);
                dec.last =
                    fused_unpack_prefix_i32_avx2(w, &dec.data[dec.at..], dec.min, dec.last, head);
                dec.index += full32;
                dec.left -= full32;
                dst = rest;
                continue;
            }
        }
        let (head, rest) = std::mem::take(&mut dst).split_at_mut(k);
        dec.packed(head, &mut buf);
        dec.index += k;
        dec.left -= k;
        dst = rest;
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
fn prefix_step_u64x4_avx2(
    raw: std::arch::x86_64::__m256i,
    min_v: std::arch::x86_64::__m256i,
    carry: &mut std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_permute2x128_si256, _mm256_permute4x64_epi64, _mm256_slli_si256,
        _mm256_unpackhi_epi64,
    };
    let d = _mm256_add_epi64(raw, min_v);
    let s1 = _mm256_add_epi64(d, _mm256_slli_si256::<8>(d));
    let lo_sum = _mm256_unpackhi_epi64(s1, s1);
    let cross = _mm256_permute2x128_si256::<0x08>(lo_sum, lo_sum);
    let prefix = _mm256_add_epi64(s1, cross);
    let vals = _mm256_add_epi64(prefix, *carry);
    let total = _mm256_permute4x64_epi64::<0xFF>(prefix);
    *carry = _mm256_add_epi64(*carry, total);
    vals
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
fn fused_unpack_prefix_i64_narrow_avx2(
    width: usize,
    src: &[u8],
    min: u64,
    last: u64,
    dst: &mut [MaybeUninit<i64>],
) -> u64 {
    use std::arch::x86_64::{
        _mm_cvtsi128_si64, _mm256_castsi256_si128, _mm256_cvtepu32_epi64, _mm256_extracti128_si256,
        _mm256_set1_epi64x,
    };
    assert!(dst.len().is_multiple_of(8));
    let (chunks, _) = dst.as_chunks_mut::<8>();
    let min_v = _mm256_set1_epi64x(min as i64);
    let mut carry = _mm256_set1_epi64x(last as i64);
    avx2::for_each8(width, src, chunks.len(), |k, v| {
        let lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(v));
        let hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(v));
        let out_lo = prefix_step_u64x4_avx2(lo, min_v, &mut carry);
        let out_hi = prefix_step_u64x4_avx2(hi, min_v, &mut carry);
        let (halves, _) = chunks[k].as_chunks_mut::<4>();
        store_i64x4_avx2(&mut halves[0], out_lo);
        store_i64x4_avx2(&mut halves[1], out_hi);
    });
    _mm_cvtsi128_si64(_mm256_castsi256_si128(carry)) as u64
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
fn fused_unpack_prefix_i64_wide_avx2(
    width: usize,
    src: &[u8],
    min: u64,
    last: u64,
    dst: &mut [MaybeUninit<i64>],
) -> u64 {
    use std::arch::x86_64::{_mm_cvtsi128_si64, _mm256_castsi256_si128, _mm256_set1_epi64x};
    assert!(dst.len().is_multiple_of(8));
    let (chunks, _) = dst.as_chunks_mut::<8>();
    let min_v = _mm256_set1_epi64x(min as i64);
    let mut carry = _mm256_set1_epi64x(last as i64);
    avx2::for_each8_u64(width, src, chunks.len(), |k, lo, hi| {
        let out_lo = prefix_step_u64x4_avx2(lo, min_v, &mut carry);
        let out_hi = prefix_step_u64x4_avx2(hi, min_v, &mut carry);
        let (halves, _) = chunks[k].as_chunks_mut::<4>();
        store_i64x4_avx2(&mut halves[0], out_lo);
        store_i64x4_avx2(&mut halves[1], out_hi);
    });
    _mm_cvtsi128_si64(_mm256_castsi256_si128(carry)) as u64
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
fn fill_i64_avx2(
    dec: &mut DeltaBitPackDecoder<'_, i64>,
    mut dst: &mut [MaybeUninit<i64>],
) -> Result<()> {
    if dec.first
        && let Some((d, rest)) = std::mem::take(&mut dst).split_first_mut()
    {
        d.write(dec.last as i64);
        dec.first = false;
        dec.left -= 1;
        dst = rest;
    }

    let mut buf = [0u64; CHUNK];
    while !dst.is_empty() {
        if dec.index == dec.miniblock_len {
            dec.next_miniblock()?;
        }
        let k = dst.len().min(dec.miniblock_len - dec.index);
        if dec.width == 0 {
            let (head, rest) = std::mem::take(&mut dst).split_at_mut(k);
            dec.run(head);
            dec.index += k;
            dec.left -= k;
            dst = rest;
            continue;
        }
        let w = usize::from(dec.width);
        if dec.index == 0 && k >= 32 && w <= avx2::MAX_WIDTH_U64 {
            let full32 = (k / 32) * 32;
            let groups8 = full32 / 8;
            if w <= avx2::MAX_WIDTH
                && avx2::safe_groups8_unchecked_dyn(w, dec.data.len(), dec.at, groups8) == groups8
            {
                let (head, rest) = std::mem::take(&mut dst).split_at_mut(full32);
                dec.last = fused_unpack_prefix_i64_narrow_avx2(
                    w,
                    &dec.data[dec.at..],
                    dec.min,
                    dec.last,
                    head,
                );
                dec.index += full32;
                dec.left -= full32;
                dst = rest;
                continue;
            }
            if w > avx2::MAX_WIDTH
                && avx2::safe_groups8_u64_unchecked_dyn(w, dec.data.len(), dec.at, groups8)
                    == groups8
            {
                let (head, rest) = std::mem::take(&mut dst).split_at_mut(full32);
                dec.last = fused_unpack_prefix_i64_wide_avx2(
                    w,
                    &dec.data[dec.at..],
                    dec.min,
                    dec.last,
                    head,
                );
                dec.index += full32;
                dec.left -= full32;
                dst = rest;
                continue;
            }
        }
        let (head, rest) = std::mem::take(&mut dst).split_at_mut(k);
        dec.packed(head, &mut buf);
        dec.index += k;
        dec.left -= k;
        dst = rest;
    }
    Ok(())
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline]
#[target_feature(enable = "neon")]
fn load_u32x4_neon(src: &[u32; 4]) -> std::arch::aarch64::uint32x4_t {
    use std::arch::aarch64::{vcombine_u64, vcreate_u64, vreinterpretq_u32_u64};
    let lo = u64::from(src[0]) | (u64::from(src[1]) << 32);
    let hi = u64::from(src[2]) | (u64::from(src[3]) << 32);
    vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)))
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline]
#[target_feature(enable = "neon")]
fn load_u32x2_neon(src: &[u32; 2]) -> std::arch::aarch64::uint32x2_t {
    std::arch::aarch64::vcreate_u32(u64::from(src[0]) | (u64::from(src[1]) << 32))
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline]
#[target_feature(enable = "neon")]
fn load_u64x2_neon(src: &[u64; 2]) -> std::arch::aarch64::uint64x2_t {
    use std::arch::aarch64::{vcombine_u64, vcreate_u64};
    vcombine_u64(vcreate_u64(src[0]), vcreate_u64(src[1]))
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline]
#[target_feature(enable = "neon")]
#[expect(unsafe_code)]
fn store_i32x4_neon(dst: &mut [MaybeUninit<i32>; 4], v: std::arch::aarch64::uint32x4_t) {
    // SAFETY: [local] `dst` is 4 contiguous `MaybeUninit<i32>` slots (16 writable bytes).
    unsafe { std::arch::aarch64::vst1q_u32(dst.as_mut_ptr().cast(), v) };
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline]
#[target_feature(enable = "neon")]
#[expect(unsafe_code)]
fn store_i64x2_neon(dst: &mut [MaybeUninit<i64>; 2], v: std::arch::aarch64::uint64x2_t) {
    // SAFETY: [local] `dst` is 2 contiguous `MaybeUninit<i64>` slots (16 writable bytes).
    unsafe { std::arch::aarch64::vst1q_u64(dst.as_mut_ptr().cast(), v) };
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[target_feature(enable = "neon")]
#[expect(unsafe_code)]
fn fill_i32_neon(
    dec: &mut DeltaBitPackDecoder<'_, i32>,
    mut dst: &mut [MaybeUninit<i32>],
) -> Result<()> {
    use std::arch::aarch64::{vaddq_u32, vdupq_laneq_u32, vdupq_n_u32, vextq_u32, vgetq_lane_u32};
    if dec.first
        && let Some((d, rest)) = std::mem::take(&mut dst).split_first_mut()
    {
        d.write(dec.last as i32);
        dec.first = false;
        dec.left -= 1;
        dst = rest;
    }

    let mut buf = [const { MaybeUninit::<u32>::uninit() }; CHUNK];
    while !dst.is_empty() {
        if dec.index == dec.miniblock_len {
            dec.next_miniblock()?;
        }
        let k = dst.len().min(dec.miniblock_len - dec.index);
        let (mut head, rest) = std::mem::take(&mut dst).split_at_mut(k);
        if dec.width == 0 {
            dec.run(head);
        } else {
            let bytes = dec.data.get(dec.at..).unwrap_or_default();
            let width = dec.width;
            let (min, mut last, mut index) = (dec.min, dec.last, dec.index);
            let zero = vdupq_n_u32(0);
            let min_v = vdupq_n_u32(min);
            while !head.is_empty() {
                let skip = index % 32;
                let groups = (skip + head.len()).div_ceil(32).min(CHUNK / 32);
                let src = bytes
                    .get(index / 32 * 4 * width as usize..)
                    .unwrap_or_default();
                let mut wide_buf;
                let deltas: &[u32] = if width <= 32 {
                    let chunks = &mut buf.as_chunks_mut::<32>().0[..groups];
                    unpack_narrow_u32_uninit(width, src, chunks);
                    // SAFETY: [local] `unpack_narrow_u32_uninit` initialized `32 * groups` slots of `buf`.
                    unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u32>(), 32 * groups) }
                } else {
                    wide_buf = [0u32; CHUNK];
                    let slot = &mut wide_buf[..32 * groups];
                    <i32 as sealed::Sealed>::unpack(width, src, slot);
                    slot
                };
                let take = (32 * groups - skip).min(head.len());
                let (part, tail) = std::mem::take(&mut head).split_at_mut(take);
                let slice = &deltas[skip..skip + take];
                let (src_vecs, src_rem) = slice.as_chunks::<4>();
                let (dst_vecs, dst_rem) = part.as_chunks_mut::<4>();
                let mut carry = vdupq_n_u32(last);
                for (s, d_slot) in src_vecs.iter().zip(dst_vecs) {
                    let d = vaddq_u32(load_u32x4_neon(s), min_v);
                    let s1 = vaddq_u32(d, vextq_u32::<3>(zero, d));
                    let s2 = vaddq_u32(s1, vextq_u32::<2>(zero, s1));
                    store_i32x4_neon(d_slot, vaddq_u32(s2, carry));
                    carry = vaddq_u32(carry, vdupq_laneq_u32::<3>(s2));
                }
                last = vgetq_lane_u32::<0>(carry);
                for (d, &r) in dst_rem.iter_mut().zip(src_rem) {
                    last = last.wrapping_add(min.wrapping_add(r));
                    d.write(last as i32);
                }
                index += take;
                head = tail;
            }
            dec.last = last;
        }
        dec.index += k;
        dec.left -= k;
        dst = rest;
    }
    Ok(())
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[target_feature(enable = "neon")]
#[expect(unsafe_code)]
fn fill_i64_neon(
    dec: &mut DeltaBitPackDecoder<'_, i64>,
    mut dst: &mut [MaybeUninit<i64>],
) -> Result<()> {
    use std::arch::aarch64::{
        vaddq_u64, vdupq_laneq_u64, vdupq_n_u64, vextq_u64, vgetq_lane_u64, vmovl_u32,
    };
    if dec.first
        && let Some((d, rest)) = std::mem::take(&mut dst).split_first_mut()
    {
        d.write(dec.last as i64);
        dec.first = false;
        dec.left -= 1;
        dst = rest;
    }

    let mut buf32 = [const { MaybeUninit::<u32>::uninit() }; CHUNK];
    let mut buf64 = [const { MaybeUninit::<u64>::uninit() }; CHUNK];
    while !dst.is_empty() {
        if dec.index == dec.miniblock_len {
            dec.next_miniblock()?;
        }
        let k = dst.len().min(dec.miniblock_len - dec.index);
        let (mut head, rest) = std::mem::take(&mut dst).split_at_mut(k);
        if dec.width == 0 {
            dec.run(head);
        } else if dec.width <= 32 {
            let bytes = dec.data.get(dec.at..).unwrap_or_default();
            let width = dec.width;
            let (min, mut last, mut index) = (dec.min, dec.last, dec.index);
            let zero = vdupq_n_u64(0);
            let min_v = vdupq_n_u64(min);
            while !head.is_empty() {
                let skip = index % 32;
                let groups = (skip + head.len()).div_ceil(32).min(CHUNK / 32);
                let src = bytes
                    .get(index / 32 * 4 * width as usize..)
                    .unwrap_or_default();
                unpack_narrow_u32_uninit(width, src, &mut buf32.as_chunks_mut::<32>().0[..groups]);
                // SAFETY: [local] `unpack_narrow_u32_uninit` initialized `32 * groups` elements of `buf32`.
                let deltas = unsafe {
                    std::slice::from_raw_parts(buf32.as_ptr().cast::<u32>(), 32 * groups)
                };
                let take = (32 * groups - skip).min(head.len());
                let (part, tail) = std::mem::take(&mut head).split_at_mut(take);
                let slice = &deltas[skip..skip + take];
                let (src_vecs, src_rem) = slice.as_chunks::<2>();
                let (dst_vecs, dst_rem) = part.as_chunks_mut::<2>();
                let mut carry = vdupq_n_u64(last);
                for (s, d_slot) in src_vecs.iter().zip(dst_vecs) {
                    let raw = vmovl_u32(load_u32x2_neon(s));
                    let d = vaddq_u64(raw, min_v);
                    let s1 = vaddq_u64(d, vextq_u64::<1>(zero, d));
                    store_i64x2_neon(d_slot, vaddq_u64(s1, carry));
                    carry = vaddq_u64(carry, vdupq_laneq_u64::<1>(s1));
                }
                last = vgetq_lane_u64::<0>(carry);
                for (d, &r) in dst_rem.iter_mut().zip(src_rem) {
                    last = last.wrapping_add(min.wrapping_add(u64::from(r)));
                    d.write(last as i64);
                }
                index += take;
                head = tail;
            }
            dec.last = last;
        } else {
            let bytes = dec.data.get(dec.at..).unwrap_or_default();
            let width = dec.width;
            let (min, mut last, mut index) = (dec.min, dec.last, dec.index);
            let zero = vdupq_n_u64(0);
            let min_v = vdupq_n_u64(min);
            while !head.is_empty() {
                let skip = index % 32;
                let groups = (skip + head.len()).div_ceil(32).min(CHUNK / 32);
                let src = bytes
                    .get(index / 32 * 4 * width as usize..)
                    .unwrap_or_default();
                unpack_wide_u64_uninit(width, src, &mut buf64.as_chunks_mut::<32>().0[..groups]);
                // SAFETY: [local] `unpack_wide_u64_uninit` initialized `32 * groups` elements of `buf64`.
                let deltas = unsafe {
                    std::slice::from_raw_parts(buf64.as_ptr().cast::<u64>(), 32 * groups)
                };
                let take = (32 * groups - skip).min(head.len());
                let (part, tail) = std::mem::take(&mut head).split_at_mut(take);
                let slice = &deltas[skip..skip + take];
                let (src_vecs, src_rem) = slice.as_chunks::<2>();
                let (dst_vecs, dst_rem) = part.as_chunks_mut::<2>();
                let mut carry = vdupq_n_u64(last);
                for (s, d_slot) in src_vecs.iter().zip(dst_vecs) {
                    let d = vaddq_u64(load_u64x2_neon(s), min_v);
                    let s1 = vaddq_u64(d, vextq_u64::<1>(zero, d));
                    store_i64x2_neon(d_slot, vaddq_u64(s1, carry));
                    carry = vaddq_u64(carry, vdupq_laneq_u64::<1>(s1));
                }
                last = vgetq_lane_u64::<0>(carry);
                for (d, &r) in dst_rem.iter_mut().zip(src_rem) {
                    last = last.wrapping_add(min.wrapping_add(r));
                    d.write(last as i64);
                }
                index += take;
                head = tail;
            }
            dec.last = last;
        }
        dec.index += k;
        dec.left -= k;
        dst = rest;
    }
    Ok(())
}

#[cold]
fn eof(what: &str) -> ParquetError {
    ParquetError::eof_fmt(format_args!(
        "DELTA_BINARY_PACKED stream ends before {what}"
    ))
}

#[cold]
fn invalid(what: String) -> ParquetError {
    ParquetError::general_fmt(format_args!("invalid DELTA_BINARY_PACKED stream: {what}"))
}

/// Reads the ULEB128 varint at `pos` of `data`: its value and the position
/// after it, with fast inline exits for 1- and 2-byte varints.
#[inline(always)]
fn uleb(data: &[u8], pos: usize) -> Result<(u64, usize)> {
    let bytes = data.get(pos..).unwrap_or_default();
    let Some(&b0) = bytes.first() else {
        return Err(eof("the end of a varint"));
    };
    if b0 < 0x80 {
        return Ok((u64::from(b0), pos + 1));
    }
    if let Some(&b1) = bytes.get(1)
        && b1 < 0x80
    {
        return Ok((u64::from(b0 & 0x7f) | (u64::from(b1) << 7), pos + 2));
    }
    uleb_long(bytes, pos, u64::from(b0 & 0x7f))
}

#[inline]
fn uleb_long(bytes: &[u8], pos: usize, mut v: u64) -> Result<(u64, usize)> {
    let limit = bytes.len().min(10);
    let mut i = 1;
    while i < limit {
        let b = bytes[i];
        // The 10th byte holds bit 63 only
        if i == 9 && b > 1 {
            return Err(invalid("varint above u64::MAX".to_string()));
        }
        v |= u64::from(b & 0x7f) << (7 * i);
        if b < 0x80 {
            return Ok((v, pos + i + 1));
        }
        i += 1;
    }
    match bytes.len() >= 10 {
        true => Err(invalid("varint longer than 10 bytes".to_string())),
        false => Err(eof("the end of a varint")),
    }
}

/// The two's complement bits of the zigzag-encoded `v`.
#[inline(always)]
fn unzigzag(v: u64) -> u64 {
    (v >> 1) ^ (v & 1).wrapping_neg()
}

/// The number of miniblocks per block and of values per miniblock of a
/// header, or an error if the decoder cannot read that layout.
fn layout(block_size: u64, miniblocks: u64) -> Result<(usize, usize)> {
    let len = block_size
        .checked_div(miniblocks)
        .filter(|&len| block_size.is_multiple_of(miniblocks) && len > 0 && len.is_multiple_of(32));
    // A bit position in a miniblock of the widest values fits `usize`
    let fits = |len: u64| {
        Some((
            usize::try_from(miniblocks).ok()?,
            usize::try_from(len).ok()?,
        ))
        .filter(|&(_, len)| len <= usize::MAX / 8)
    };
    len.and_then(fits).ok_or_else(|| {
        invalid(format!(
            "{miniblocks} miniblocks per block of {block_size} values"
        ))
    })
}

/// The bytes of `n` values of `width` bits.
#[inline]
fn packed_len(n: usize, width: u8) -> Option<usize> {
    usize::try_from((n as u128 * u128::from(width)).div_ceil(8)).ok()
}

/// The end of the blocks of `deltas` deltas from `pos` of `data`, after
/// checking that every byte they need is present: with `padded`, the
/// padding of the last miniblock too (see the [module documentation](self)).
///
/// Each block takes at least `1 + miniblocks` bytes, so the walk ends within
/// the bytes of `data`.
fn scan(
    data: &[u8],
    mut pos: usize,
    (miniblocks, miniblock_len): (usize, usize),
    mut deltas: usize,
    padded: bool,
) -> Result<usize> {
    while deltas > 0 {
        let (_, p) = uleb(data, pos)?;
        let widths = data
            .get(p..)
            .and_then(|d| d.get(..miniblocks))
            .ok_or_else(|| eof("the bit widths of a block"))?;
        pos = p + miniblocks;

        for &width in widths {
            if width > MAX_WIDTH {
                return Err(invalid(format!("bit width {width}")));
            }
            let full = miniblock_len / 8 * width as usize;
            let rest = data.len() - pos;
            if deltas > miniblock_len {
                if full > rest {
                    return Err(eof("the end of a miniblock"));
                }
                pos += full;
                deltas -= miniblock_len;
                continue;
            }

            // The last miniblock: padded, or else, without `padded`, its
            // values only
            let values = packed_len(deltas, width).unwrap_or(usize::MAX);
            pos += if full <= rest {
                full
            } else if padded {
                return Err(eof("the padding of the last miniblock"));
            } else if values <= rest {
                values
            } else {
                return Err(eof("the last value"));
            };
            deltas = 0;
            break;
        }
    }
    Ok(pos)
}

/// Decoder of a page of `DELTA_BINARY_PACKED` values of `T`, a batch at a
/// time: see the [module documentation](self) for what it accepts.
#[derive(Debug, Clone)]
pub struct DeltaBitPackDecoder<'a, T: DeltaValue> {
    data: &'a [u8],
    end: usize,
    miniblocks: usize,
    miniblock_len: usize,
    /// Values left, the first value included until it is taken.
    left: usize,
    /// Whether the first value, `last`, is still to be taken.
    first: bool,
    /// The last value taken, or the first value.
    last: T::Lane,
    /// The min delta of the current block.
    min: T::Lane,
    /// Where the bit widths of the current block start, and the index of the
    /// current miniblock in it.
    widths: usize,
    miniblock: usize,
    width: u8,
    /// Where the bytes of the current miniblock start, and the index of its
    /// next value (`miniblock_len` when it has no more).
    at: usize,
    index: usize,
}

impl<'a, T: DeltaValue> DeltaBitPackDecoder<'a, T> {
    /// A decoder of the stream at the front of `data`, the last thing in its
    /// section (the values of a `DELTA_BINARY_PACKED` page), after checking
    /// its header and that the bytes of all its blocks are present. Its last
    /// miniblock may lack its padding: see the [module documentation](self).
    pub fn try_new(data: &'a [u8]) -> Result<Self> {
        Self::open(data, false)
    }

    /// [`Self::try_new`] for a stream that other bytes of its section follow
    /// (the lengths of `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY`):
    /// its last miniblock is always padded, and an error if `data` ends
    /// before the padding does.
    pub fn try_new_followed(data: &'a [u8]) -> Result<Self> {
        Self::open(data, true)
    }

    fn open(data: &'a [u8], padded: bool) -> Result<Self> {
        if data.is_empty() {
            return Ok(Self::at_header_end(data, 0, 0, 0, (1, 32), 0));
        }

        let (block_size, p) = uleb(data, 0)?;
        let (miniblocks, p) = uleb(data, p)?;
        let (total, p) = uleb(data, p)?;
        let (first, p) = uleb(data, p)?;
        let total = usize::try_from(total)
            .map_err(|_| invalid(format!("{total} values do not fit usize")))?;
        let layout = layout(block_size, miniblocks)?;
        let end = scan(data, p, layout, total.saturating_sub(1), padded)?;
        Ok(Self::at_header_end(data, p, end, total, layout, first))
    }

    /// The decoder before the first value, whose header ends at `pos`.
    fn at_header_end(
        data: &'a [u8],
        pos: usize,
        end: usize,
        total: usize,
        (miniblocks, miniblock_len): (usize, usize),
        first: u64,
    ) -> Self {
        // As if a miniblock of bit width 0 that ends a block ended at `pos`,
        // so that the next miniblock is the first of the first block there
        Self {
            data,
            end,
            miniblocks,
            miniblock_len,
            left: total,
            first: total > 0,
            last: T::lane(unzigzag(first)),
            min: T::Lane::default(),
            widths: pos,
            miniblock: miniblocks - 1,
            width: 0,
            at: pos,
            index: miniblock_len,
        }
    }

    /// The number of values left.
    pub fn len(&self) -> usize {
        self.left
    }

    /// Whether no value is left.
    pub fn is_empty(&self) -> bool {
        self.left == 0
    }

    /// The number of bytes of the input that the stream takes: what follows
    /// it in a page starts there.
    pub fn end(&self) -> usize {
        self.end
    }

    fn check_count(&self, n: usize) -> Result<()> {
        if n > self.left {
            return Err(ParquetError::eof_fmt(format_args!(
                "{n} DELTA_BINARY_PACKED values requested of the {} left",
                self.left
            )));
        }
        Ok(())
    }

    /// Appends the next `n` values to `out`.
    #[inline]
    #[expect(unsafe_code)]
    pub fn decode(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        self.check_count(n)?;
        reserve(out, n)?;
        T::fill_native(self, &mut out.spare_capacity_mut()[..n])?;
        // SAFETY: [local] `fill_native` returned `Ok`, so it initialized the `n` values
        // after the length, which the reserve made room for.
        unsafe { out.set_len(out.len() + n) };
        Ok(())
    }

    /// Appends `f(v)` for each of the next `n` values `v` to `out`, for the
    /// casts of the values to the Arrow types, as `|v: i32| v as i64` (see
    /// [`crate::plain::decode`]).
    ///
    /// `f` is called once per value in order, but for a run of equal values,
    /// for which it may be called once: a closure that folds a check over
    /// the values it sees (a range, for a narrowing) sees every distinct one.
    #[inline]
    #[expect(unsafe_code)]
    pub fn decode_map<U: Copy>(
        &mut self,
        n: usize,
        out: &mut Vec<U>,
        mut f: impl FnMut(T) -> U,
    ) -> Result<()> {
        self.check_count(n)?;
        reserve(out, n)?;
        self.fill(&mut out.spare_capacity_mut()[..n], &mut f)?;
        // SAFETY: [local] `fill` returned `Ok`, so it initialized the `n` values
        // after the length, which the reserve made room for.
        unsafe { out.set_len(out.len() + n) };
        Ok(())
    }

    /// Decodes the next `out.len()` values directly into `out` without heap
    /// allocation.
    #[inline]
    #[expect(unsafe_code)]
    pub fn decode_into_slice(&mut self, out: &mut [T]) -> Result<()> {
        self.check_count(out.len())?;
        // SAFETY: [local] `fill_native` writes initialized values to `dst` and never
        // writes uninitialized bytes back into `out`.
        let dst = unsafe { as_uninit(out) };
        T::fill_native(self, dst)
    }

    /// Decodes `f(v)` for each of the next `out.len()` values `v` directly
    /// into `out` without heap allocation.
    #[inline]
    #[expect(unsafe_code)]
    pub fn decode_map_into_slice<U: Copy>(
        &mut self,
        out: &mut [U],
        mut f: impl FnMut(T) -> U,
    ) -> Result<()> {
        self.check_count(out.len())?;
        // SAFETY: [local] `fill` writes initialized values to `dst` and never writes
        // uninitialized bytes back into `out`.
        let dst = unsafe { as_uninit(out) };
        self.fill(dst, &mut f)
    }

    /// Writes `f(v)` for each of the next `dst.len()` values `v` to `dst`, a
    /// buffer of the caller that is not a `Vec`, every element of it when it
    /// returns `Ok`; on an error `dst` is partly written.
    #[inline]
    #[expect(unsafe_code)]
    pub(crate) fn decode_uninit<'b, U: Copy>(
        &mut self,
        dst: &'b mut [MaybeUninit<U>],
        mut f: impl FnMut(T) -> U,
    ) -> Result<&'b mut [U]> {
        self.check_count(dst.len())?;
        self.fill(dst, &mut f)?;
        // SAFETY: [invariant] `self.fill` succeeded and initialized every element of `dst`.
        Ok(unsafe { &mut *(std::ptr::from_mut::<[MaybeUninit<U>]>(dst) as *mut [U]) })
    }

    /// Skips the next `n` values.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.check_count(n)?;
        let mut n = n;
        if self.first && n > 0 {
            self.first = false;
            self.left -= 1;
            n -= 1;
        }

        let mut buf = [T::Lane::default(); CHUNK];
        while n > 0 {
            if self.index == self.miniblock_len {
                self.next_miniblock()?;
            }
            let k = n.min(self.miniblock_len - self.index);
            let mut step = T::mul(self.min, k);
            if self.width > 0 {
                step = T::add(step, self.residual_sum(k, &mut buf));
            }
            self.last = T::add(self.last, step);
            self.index += k;
            self.left -= k;
            n -= k;
        }
        Ok(())
    }

    /// Parses the next block's zigzag min delta and bit-width table offset.
    #[inline]
    fn advance_block(&mut self, pos: usize) -> Result<()> {
        let (min, p) = uleb(self.data, pos)?;
        self.min = T::lane(unzigzag(min));
        self.widths = p;
        self.miniblock = 0;
        self.at = p
            .checked_add(self.miniblocks)
            .ok_or_else(|| eof("a block"))?;
        Ok(())
    }

    /// Moves to the next miniblock, reading the header of the next block
    /// after the last miniblock of a block.
    #[inline(always)]
    fn next_miniblock(&mut self) -> Result<()> {
        let len = (self.miniblock_len / 8) * self.width as usize;
        let pos = self.at.checked_add(len).ok_or_else(|| eof("a miniblock"))?;
        if self.miniblock + 1 < self.miniblocks {
            self.miniblock += 1;
            self.at = pos;
        } else {
            self.advance_block(pos)?;
        }

        let width = self
            .widths
            .checked_add(self.miniblock)
            .and_then(|i| self.data.get(i))
            .copied()
            .ok_or_else(|| eof("a bit width"))?;
        if width > MAX_WIDTH {
            return Err(invalid(format!("bit width {width}")));
        }
        self.width = width;
        self.index = 0;
        Ok(())
    }

    /// Writes `f(v)` for each of the next `dst.len()` values to `dst` by
    /// decoding native SIMD-accelerated chunks and mapping in L1.
    #[expect(unsafe_code)]
    fn fill<U: Copy>(
        &mut self,
        dst: &mut [MaybeUninit<U>],
        f: &mut impl FnMut(T) -> U,
    ) -> Result<()> {
        let mut tmp = [const { MaybeUninit::<T>::uninit() }; CHUNK];
        for part in dst.chunks_mut(CHUNK) {
            let slot = &mut tmp[..part.len()];
            T::fill_native(self, slot)?;
            // SAFETY: [local] `fill_native` initialized every element of `slot`.
            let vals = unsafe { std::slice::from_raw_parts(slot.as_ptr().cast::<T>(), part.len()) };
            for (d, &v) in part.iter_mut().zip(vals) {
                d.write(f(v));
            }
        }
        Ok(())
    }

    /// Writes the next `dst.len()` native values to `dst` using the scalar loop.
    #[inline(never)]
    fn fill_scalar(&mut self, mut dst: &mut [MaybeUninit<T>]) -> Result<()> {
        if self.first
            && let Some((d, rest)) = std::mem::take(&mut dst).split_first_mut()
        {
            d.write(T::value(self.last));
            self.first = false;
            self.left -= 1;
            dst = rest;
        }

        // The unpacked deltas, once per call rather than once per miniblock
        let mut buf = [T::Lane::default(); CHUNK];
        while !dst.is_empty() {
            if self.index == self.miniblock_len {
                self.next_miniblock()?;
            }
            let k = dst.len().min(self.miniblock_len - self.index);
            let (head, rest) = std::mem::take(&mut dst).split_at_mut(k);
            match self.width {
                0 => self.run(head),
                _ => self.packed(head, &mut buf),
            }
            self.index += k;
            self.left -= k;
            dst = rest;
        }
        Ok(())
    }

    /// The values of a miniblock of bit width 0: every delta is the min
    /// delta, so value `j` is `last + (j + 1) * min`, without a dependency
    /// from one value to the next.
    fn run(&mut self, dst: &mut [MaybeUninit<T>]) {
        let (min, last) = (self.min, self.last);
        if min == T::Lane::default() {
            dst.fill(MaybeUninit::new(T::value(last)));
            return;
        }
        for (j, d) in dst.iter_mut().enumerate() {
            d.write(T::value(T::add(last, T::mul(min, j + 1))));
        }
        self.last = T::add(last, T::mul(min, dst.len()));
    }

    /// The values from `index` of a packed miniblock, at most to its end:
    /// unpacked a chunk at a time, then summed up in a separate loop.
    fn packed(&mut self, mut dst: &mut [MaybeUninit<T>], buf: &mut [T::Lane; CHUNK]) {
        let bytes = self.data.get(self.at..).unwrap_or_default();
        let width = self.width;
        let (min, mut last, mut index) = (self.min, self.last, self.index);

        while !dst.is_empty() {
            let skip = index % 32;
            let groups = (skip + dst.len()).div_ceil(32).min(CHUNK / 32);
            // Within the bytes of the miniblock, whose length fits `usize`
            let src = bytes.get(index / 32 * 4 * width as usize..);
            let deltas = &mut buf[..32 * groups];
            T::unpack(width, src.unwrap_or_default(), deltas);

            let k = (32 * groups - skip).min(dst.len());
            let (head, rest) = std::mem::take(&mut dst).split_at_mut(k);
            let deltas = deltas.get(skip..skip + k).unwrap_or_default();
            // Four values at a time: their sums from `last` are independent
            // of it but for one addition each, so that `last` advances by
            // one addition per four values (the additions wrap, so the
            // order does not change the sums)
            let (heads, head_rest) = head.as_chunks_mut::<4>();
            let (quads, quad_rest) = deltas.as_chunks::<4>();
            for (d, r) in heads.iter_mut().zip(quads) {
                let a0 = T::add(min, r[0]);
                let a1 = T::add(a0, T::add(min, r[1]));
                let a2 = T::add(a1, T::add(min, r[2]));
                let a3 = T::add(a2, T::add(min, r[3]));
                d[0].write(T::value(T::add(last, a0)));
                d[1].write(T::value(T::add(last, a1)));
                d[2].write(T::value(T::add(last, a2)));
                d[3].write(T::value(T::add(last, a3)));
                last = T::add(last, a3);
            }
            for (d, &r) in head_rest.iter_mut().zip(quad_rest) {
                last = T::add(last, T::add(min, r));
                d.write(T::value(last));
            }
            index += k;
            dst = rest;
        }
        self.last = last;
    }

    /// The sum of the next `k` packed deltas of the current miniblock, minus
    /// the min delta, which are within it.
    fn residual_sum(&self, k: usize, buf: &mut [T::Lane; CHUNK]) -> T::Lane {
        let bytes = self.data.get(self.at..).unwrap_or_default();
        let (mut index, mut left) = (self.index, k);
        let mut sum = T::Lane::default();

        while left > 0 {
            let skip = index % 32;
            let groups = (skip + left).div_ceil(32).min(CHUNK / 32);
            let src = bytes.get(index / 32 * 4 * self.width as usize..);
            let deltas = &mut buf[..32 * groups];
            T::unpack(self.width, src.unwrap_or_default(), deltas);

            let take = (32 * groups - skip).min(left);
            sum = deltas[skip..skip + take]
                .iter()
                .fold(sum, |s, &r| T::add(s, r));
            index += take;
            left -= take;
        }
        sum
    }
}

/// Non-borrowed cursor fields of [`DeltaBitPackDecoder`] exchanged with
/// [`super::state::DeltaBitPackState`].
pub(super) struct DeltaCursor<L> {
    pub(super) end: usize,
    pub(super) miniblocks: usize,
    pub(super) miniblock_len: usize,
    pub(super) left: usize,
    pub(super) first: bool,
    pub(super) last: L,
    pub(super) min: L,
    pub(super) widths: usize,
    pub(super) miniblock: usize,
    pub(super) width: u8,
    pub(super) at: usize,
    pub(super) index: usize,
}

impl<'a, T: DeltaValue> DeltaBitPackDecoder<'a, T> {
    #[inline(always)]
    pub(super) fn into_cursor(self) -> DeltaCursor<T::Lane> {
        DeltaCursor {
            end: self.end,
            miniblocks: self.miniblocks,
            miniblock_len: self.miniblock_len,
            left: self.left,
            first: self.first,
            last: self.last,
            min: self.min,
            widths: self.widths,
            miniblock: self.miniblock,
            width: self.width,
            at: self.at,
            index: self.index,
        }
    }

    #[inline(always)]
    pub(super) fn from_cursor(data: &'a [u8], c: DeltaCursor<T::Lane>) -> Self {
        assert!(
            data.len() >= c.end,
            "DELTA_BINARY_PACKED backing slice ({}) shorter than stream end ({})",
            data.len(),
            c.end
        );
        Self {
            data,
            end: c.end,
            miniblocks: c.miniblocks,
            miniblock_len: c.miniblock_len,
            left: c.left,
            first: c.first,
            last: c.last,
            min: c.min,
            widths: c.widths,
            miniblock: c.miniblock,
            width: c.width,
            at: c.at,
            index: c.index,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::delta::{DeltaBitPackEncoder, DeltaLayout};
    use crate::test_sizes::{StdRng, lengths, or_miri, random_bytes};
    use rand::prelude::*;

    pub(crate) fn encode<T: DeltaInt>(values: &[T], layout: DeltaLayout) -> Vec<u8> {
        let mut enc = DeltaBitPackEncoder::new(layout);
        let mut page = Vec::new();
        enc.begin(values.len());
        enc.put(&mut page, values);
        enc.finish(&mut page).unwrap();
        page
    }

    pub(crate) fn layouts<T: DeltaInt>() -> Vec<DeltaLayout> {
        let mut v = vec![DeltaLayout::default_for::<T>()];
        for (b, m) in [
            (128, 1),
            (128, 2),
            (128, 4),
            (256, 8),
            (256, 2),
            (512, 4),
            (1024, 32),
        ] {
            v.push(DeltaLayout::try_new(b, m).unwrap());
        }
        v
    }

    /// A value of `T` from 64 random bits, its low bits.
    trait FromBits: DeltaValue + PartialEq {
        fn from_bits(v: u64) -> Self;
        fn wrapping_add_bits(self, v: u64) -> Self;
    }

    impl FromBits for i32 {
        fn from_bits(v: u64) -> Self {
            v as i32
        }
        fn wrapping_add_bits(self, v: u64) -> Self {
            self.wrapping_add(v as i32)
        }
    }

    impl FromBits for i64 {
        fn from_bits(v: u64) -> Self {
            v as i64
        }
        fn wrapping_add_bits(self, v: u64) -> Self {
            self.wrapping_add(v as i64)
        }
    }

    /// Values whose deltas are of every kind: constant, of a few bits, of
    /// every bit, runs of equal values, wrapping at the extremes.
    fn random_values<T: FromBits>(rng: &mut StdRng, n: usize) -> Vec<T> {
        let mut values = Vec::with_capacity(n);
        let mut v = T::from_bits(rng.random());
        let mut kind = 0;
        let mut step = 0u64;
        for i in 0..n {
            if i % 97 == 0 || rng.random_ratio(1, 200) {
                kind = rng.random_range(0..6);
                step = rng.random_range(0..1000);
            }
            v = match kind {
                0 => v,
                1 => v.wrapping_add_bits(step),
                2 => v.wrapping_add_bits(rng.random_range(0..16)),
                3 => T::from_bits(rng.random()),
                4 => v.wrapping_add_bits(rng.random::<u64>() >> rng.random_range(0..64)),
                _ => [
                    T::from_bits(0),
                    T::from_bits(u64::MAX >> 1),
                    T::from_bits(1 << 63),
                ][rng.random_range(0..3)],
            };
            values.push(v);
        }
        values
    }

    fn decode_all<T: DeltaValue>(page: &[u8]) -> Result<Vec<T>> {
        let mut d = DeltaBitPackDecoder::<T>::try_new(page)?;
        let mut out = Vec::new();
        d.decode(d.len(), &mut out)?;
        Ok(out)
    }

    /// Decodes in random pieces, with skips, and checks every value.
    fn check_pieces<T: FromBits>(page: &[u8], values: &[T], rng: &mut StdRng) {
        let mut d = DeltaBitPackDecoder::<T>::try_new(page).unwrap();
        assert_eq!(d.len(), values.len());
        assert_eq!(d.end(), page.len());
        let mut out = vec![T::from_bits(7)];
        let mut at = 0;
        while at < values.len() {
            let k = match rng.random_range(0..4) {
                0 => 1,
                1 => rng.random_range(1..40),
                _ => rng.random_range(1..400),
            }
            .min(values.len() - at);
            if rng.random_ratio(1, 4) {
                d.skip(k).unwrap();
                out.extend_from_slice(&values[at..at + k]);
            } else {
                d.decode(k, &mut out).unwrap();
            }
            at += k;
            assert_eq!(d.len(), values.len() - at);
        }
        assert_eq!(out[0], T::from_bits(7));
        assert_eq!(out[1..], *values);
        assert!(d.decode(1, &mut out).is_err());
        assert_eq!(out.len(), values.len() + 1);
    }

    fn check_round_trips<T: FromBits>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        for layout in layouts::<T>() {
            for _ in 0..or_miri(40, 1) {
                let n = match rng.random_range(0..4) {
                    0 => rng.random_range(0..4),
                    1 => layout.block_size() + rng.random_range(0..3),
                    _ => rng.random_range(0..or_miri(1500, 300)),
                };
                let values = random_values::<T>(&mut rng, n);
                let page = encode(&values, layout);
                check_pieces(&page, &values, &mut rng);

                // Bytes after the stream are not part of it
                let mut longer = page.clone();
                longer.extend([0xff; 9]);
                let d = DeltaBitPackDecoder::<T>::try_new(&longer).unwrap();
                assert_eq!(d.end(), page.len());
                assert_eq!(decode_all::<T>(&longer).unwrap(), values);
            }
        }
    }

    #[test]
    fn round_trips() {
        check_round_trips::<i32>(1);
        check_round_trips::<i64>(2);
    }

    /// Every piece size over one page, which puts the ends of the pieces at
    /// every position of a group and a miniblock.
    #[test]
    fn every_piece_size() {
        let mut rng = StdRng::seed_from_u64(3);
        let values = random_values::<i64>(&mut rng, or_miri(700, 300));
        let layout = DeltaLayout::try_new(256, 4).unwrap();
        let page = encode(&values, layout);
        for piece in lengths(1..=150) {
            let mut d = DeltaBitPackDecoder::<i64>::try_new(&page).unwrap();
            let mut out = Vec::new();
            let (mut at, mut turn) = (0, 0);
            while at < values.len() {
                let k = piece.min(values.len() - at);
                // Every third piece is skipped
                if turn % 3 == 2 {
                    d.skip(k).unwrap();
                    out.extend_from_slice(&values[at..at + k]);
                } else {
                    d.decode(k, &mut out).unwrap();
                }
                at += k;
                turn += 1;
            }
            assert!(d.is_empty());
            assert!(out == values, "piece {piece}");
        }
    }

    /// Deltas of every bit width, from the min delta up.
    #[test]
    fn every_bit_width() {
        fn check<T: FromBits>(rng: &mut StdRng) {
            for width in 0..=T::BITS as u32 {
                let n = rng.random_range(or_miri(100..400, 66..80));
                let min: u64 = rng.random();
                let mut v = T::from_bits(rng.random());
                let mut values = vec![v];
                for i in 1..n {
                    let r = match width {
                        0 => 0,
                        64 => rng.random(),
                        w if i == 5 => (1u64 << w) - 1,
                        w => rng.random::<u64>() & ((1 << w) - 1),
                    };
                    v = v.wrapping_add_bits(min).wrapping_add_bits(r);
                    values.push(v);
                }
                let all = layouts::<T>();
                // Under Miri one layout per width, each in turn
                let k = width as usize % all.len();
                for layout in or_miri(all.clone(), all[k..=k].to_vec()) {
                    let page = encode(&values, layout);
                    check_pieces(&page, &values, rng);
                }
            }
        }
        let mut rng = StdRng::seed_from_u64(4);
        check::<i32>(&mut rng);
        check::<i64>(&mut rng);
    }

    #[test]
    fn maps() {
        let values = [0i32, -1, 127, 128, i32::MIN, i32::MAX, 65_535];
        let page = encode(&values, DeltaLayout::default_for::<i32>());
        let mut d = DeltaBitPackDecoder::<i32>::try_new(&page).unwrap();
        let mut out = vec![1i64];
        d.decode_map(3, &mut out, |v| i64::from(v) * 86_400_000)
            .unwrap();
        let mut bits: Vec<u32> = Vec::new();
        d.decode_map(4, &mut bits, |v| v as u32).unwrap();
        assert_eq!(out, [1, 0, -86_400_000, 127 * 86_400_000]);
        assert_eq!(bits, [128, 1 << 31, i32::MAX as u32, 65_535]);
    }

    /// A stream with the given header and blocks of `(min delta, bit widths,
    /// residuals)`, the residuals of the miniblocks back to back, packed bit
    /// by bit; the last miniblock that holds values is padded if `pad`.
    pub(crate) fn raw(
        block_size: u64,
        miniblocks: u64,
        total: u64,
        first: i64,
        blocks: &[(i64, Vec<u8>, Vec<u64>)],
        pad: bool,
    ) -> Vec<u8> {
        use par1_format::thrift::encode_varint;
        let mut out = Vec::new();
        encode_varint(&mut out, block_size);
        encode_varint(&mut out, miniblocks);
        encode_varint(&mut out, total);
        encode_varint(&mut out, crate::zigzag(first));
        let len = block_size.checked_div(miniblocks).unwrap_or(1).max(1) as usize;
        for (min, widths, residuals) in blocks {
            encode_varint(&mut out, crate::zigzag(*min));
            out.extend_from_slice(widths);
            for (m, chunk) in residuals.chunks(len).enumerate() {
                let w = widths[m] as usize;
                let values = if pad { len } else { chunk.len() };
                let mut bits = vec![0u8; (values * w).div_ceil(8)];
                for (i, &r) in chunk.iter().enumerate() {
                    for b in 0..w {
                        if b < 64 && (r >> b) & 1 != 0 {
                            bits[(i * w + b) / 8] |= 1 << ((i * w + b) % 8);
                        }
                    }
                }
                out.extend_from_slice(&bits);
            }
        }
        out
    }

    /// The values of `raw` blocks, in the arithmetic of `T`.
    fn reference<T: FromBits>(first: i64, blocks: &[(i64, Vec<u8>, Vec<u64>)]) -> Vec<T> {
        let mut v = T::from_bits(first as u64);
        let mut values = vec![v];
        for (min, _, residuals) in blocks {
            for &r in residuals {
                v = v.wrapping_add_bits(*min as u64).wrapping_add_bits(r);
                values.push(v);
            }
        }
        values
    }

    /// The case of arrow-rs `test_delta_bit_packed_padding`: bit widths of
    /// miniblocks past the last value that are not zero, and whose bytes are
    /// absent.
    #[test]
    fn garbage_widths_after_the_last_value() {
        let run = |a: usize, b: usize, c: usize, d: usize| {
            [vec![0; a], vec![1; b], vec![3; c], vec![0; d]].concat()
        };
        let blocks = vec![
            (0, vec![0, 1, 0, 0], run(64, 64, 0, 128)),
            (0, vec![0, 1, 2, 0xff], run(64, 64, 34, 0)),
        ];
        let mut page = raw(256, 4, 419, 7, &blocks, true);
        let want = reference::<i32>(7, &blocks);
        let mut rng = StdRng::seed_from_u64(5);
        check_pieces(&page, &want, &mut rng);
        let last_width = page.len() - 24 - 1;
        page[last_width] = 200;
        check_pieces(&page, &want, &mut rng);
    }

    /// A last miniblock whose padding is absent decodes the same, and its
    /// end is that of its last value.
    #[test]
    fn unpadded_last_miniblock() {
        let mut rng = StdRng::seed_from_u64(6);
        for _ in 0..or_miri(200, 5) {
            let width = rng.random_range(1..=64u8);
            let n = rng.random_range(1..300);
            let residuals: Vec<u64> = (0..n)
                .map(|_| rng.random::<u64>() >> (64 - u32::from(width)))
                .collect();
            let blocks: Vec<(i64, Vec<u8>, Vec<u64>)> = residuals
                .chunks(128)
                .map(|c| (rng.random::<i64>() >> 3, vec![width; 4], c.to_vec()))
                .collect();
            let want = reference::<i64>(-3, &blocks);
            let padded = raw(128, 4, n as u64 + 1, -3, &blocks, true);
            let short = raw(128, 4, n as u64 + 1, -3, &blocks, false);
            check_pieces(&padded, &want, &mut rng);
            let d = DeltaBitPackDecoder::<i64>::try_new(&short).unwrap();
            assert_eq!(d.end(), short.len());
            check_pieces(&short, &want, &mut rng);
            let want32 = reference::<i32>(-3, &blocks);
            assert_eq!(decode_all::<i32>(&short).unwrap(), want32);

            // Followed by more bytes, the stream is padded, always
            let followed = DeltaBitPackDecoder::<i64>::try_new_followed(&padded).unwrap();
            assert_eq!(followed.end(), padded.len());
            let unpadded = short.len() < padded.len();
            assert_eq!(
                DeltaBitPackDecoder::<i64>::try_new_followed(&short).is_err(),
                unpadded
            );
            // Bytes after an unpadded stream are read as its padding
            let mut more = short.clone();
            more.extend((0..padded.len() - short.len()).map(|_| rng.random::<u8>()));
            let d = DeltaBitPackDecoder::<i64>::try_new_followed(&more).unwrap();
            assert_eq!(d.end(), padded.len());
        }
    }

    /// `INT32` deltas of more than 32 bits, as a writer that computes the
    /// deltas in 64 bits stores them: the low 32 bits count.
    #[test]
    fn wide_int32_deltas() {
        let values = [i32::MIN, i32::MAX, i32::MIN, 0, i32::MAX, -1];
        let deltas: Vec<i64> = values
            .windows(2)
            .map(|w| i64::from(w[1]) - i64::from(w[0]))
            .collect();
        let min = *deltas.iter().min().unwrap();
        let residuals: Vec<u64> = deltas.iter().map(|&d| (d - min) as u64).collect();
        let width = (64 - residuals.iter().max().unwrap().leading_zeros()) as u8;
        assert_eq!(width, 33);
        let blocks = vec![(min, vec![width, 0, 0, 0], residuals)];
        let page = raw(128, 4, 6, values[0].into(), &blocks, true);
        assert_eq!(decode_all::<i32>(&page).unwrap(), values);

        // A first value and min delta out of the range of `i32` wrap
        let blocks = vec![(1 << 40, vec![64, 0], vec![u64::MAX - 1; 3])];
        let page = raw(64, 2, 4, (1 << 35) + 5, &blocks, true);
        assert_eq!(decode_all::<i32>(&page).unwrap(), [5, 3, 1, -1]);
    }

    /// Layouts other than the default, including blocks that are not a
    /// multiple of 128 values and an enormous block of bit width 0.
    #[test]
    fn unusual_layouts() {
        let mut rng = StdRng::seed_from_u64(7);
        for (block, miniblocks) in [(32u64, 1u64), (96, 3), (64, 2), (4096, 1), (8192, 256)] {
            let n = rng.random_range(1..(3 * block as usize).min(or_miri(usize::MAX, 300)));
            let residuals: Vec<u64> = (0..n).map(|_| rng.random_range(0..1000)).collect();
            let blocks: Vec<(i64, Vec<u8>, Vec<u64>)> = residuals
                .chunks(block as usize)
                .map(|c| (-500, vec![10; miniblocks as usize], c.to_vec()))
                .collect();
            let page = raw(block, miniblocks, n as u64 + 1, 9, &blocks, true);
            let want = reference::<i32>(9, &blocks);
            check_pieces(&page, &want, &mut rng);
        }

        // 2^60 values of an arithmetic progression in a dozen bytes
        let huge = 1u64 << 60;
        let page = raw(1 << 60, 1, huge, 5, &[(3, vec![0], vec![])], true);
        let mut d = DeltaBitPackDecoder::<i64>::try_new(&page).unwrap();
        assert_eq!(d.len() as u64, huge);
        assert_eq!(d.end(), page.len());
        let mut out = Vec::new();
        d.decode(1000, &mut out).unwrap();
        d.skip(1 << 59).unwrap();
        d.decode(2, &mut out).unwrap();
        assert!((0..1000).all(|i| out[i] == 5 + 3 * i as i64));
        assert_eq!(out[1000], 5 + 3 * (1000 + (1 << 59)));
        // A count the memory cannot hold fails instead of aborting
        if crate::buffers::HUGE_RESERVATIONS_FAIL {
            assert!(d.decode(1 << 58, &mut out).is_err());
        }
        assert!(d.decode(usize::MAX, &mut out).is_err());
        assert_eq!(out.len(), 1002);
    }

    #[test]
    fn small_pages() {
        // No values, and one value, have no block
        for page in [
            vec![],
            raw(128, 4, 0, 0, &[], true),
            raw(2048, 8, 0, 0, &[], true),
            raw(128, 4, 1, -77, &[], true),
            raw(2048, 8, 1, -77, &[], true),
        ] {
            let d = DeltaBitPackDecoder::<i32>::try_new(&page).unwrap();
            assert_eq!(d.end(), page.len());
            let all = decode_all::<i32>(&page).unwrap();
            assert!(all.is_empty() || all == [-77]);
            let d = DeltaBitPackDecoder::<i32>::try_new_followed(&page).unwrap();
            assert_eq!(d.end(), page.len());
        }
        // But their layout is checked, as no writer writes one it could not
        // use for more values (DuckDB `internal_6129.parquet` has zero
        // miniblocks per block)
        for (b, m, total) in [(0, 0, 0), (0, 0, 1), (128, 0, 1), (0, 4, 0), (100, 4, 1)] {
            let page = raw(b, m, total, 3, &[], true);
            assert!(DeltaBitPackDecoder::<i32>::try_new(&page).is_err());
        }
        let one = raw(128, 4, 1, 5, &[], true);
        let mut d = DeltaBitPackDecoder::<i64>::try_new(&one).unwrap();
        d.skip(1).unwrap();
        assert!(d.is_empty());
        assert!(d.skip(1).is_err());
    }

    #[test]
    fn hostile_headers() {
        use par1_format::thrift::encode_varint;
        let header = |b: u64, m: u64, total: u64| {
            let mut v = Vec::new();
            for x in [b, m, total, 0] {
                encode_varint(&mut v, x);
            }
            // One block of bit width 0, for a layout that is accepted
            v.extend([0; 300]);
            v
        };
        for (b, m) in [
            (128, 0),
            (0, 4),
            (0, 0),
            (100, 4),
            (128, 3),
            (128, 8),
            (48, 1),
            (u64::MAX, 1),
            (1 << 63, 1),
            (u64::MAX, u64::MAX),
        ] {
            for total in [0, 1, 10] {
                assert!(
                    DeltaBitPackDecoder::<i32>::try_new(&header(b, m, total)).is_err(),
                    "{b} {m} {total}"
                );
            }
        }
        // Enormous miniblock counts need their bit widths
        assert!(DeltaBitPackDecoder::<i32>::try_new(&header(1 << 40, 1 << 35, 10)).is_err());
        // Varints too long or too large
        let mut long = vec![0x80u8; 10];
        long.push(0);
        assert!(DeltaBitPackDecoder::<i32>::try_new(&long).is_err());
        let mut big = vec![0xffu8; 9];
        big.push(0x02);
        assert!(DeltaBitPackDecoder::<i32>::try_new(&big).is_err());
        let mut max = vec![0xffu8; 9];
        max.push(0x01);
        assert_eq!(uleb(&max, 0).unwrap(), (u64::MAX, 10));
        // A bit width above 64 in a miniblock that holds values
        let page = raw(128, 4, 40, 0, &[(0, vec![65, 0, 0, 0], vec![0; 39])], true);
        assert!(DeltaBitPackDecoder::<i64>::try_new(&page).is_err());
        let page = raw(128, 4, 40, 0, &[(0, vec![1, 0, 65, 66], vec![0; 39])], true);
        assert!(DeltaBitPackDecoder::<i64>::try_new(&page).is_ok());
        // More values claimed than the blocks hold
        let page = raw(128, 4, 300, 0, &[(0, vec![1; 4], vec![0; 128])], true);
        assert!(DeltaBitPackDecoder::<i32>::try_new(&page).is_err());
    }

    /// Every prefix of a page either fails to open, or lacks only padding
    /// and decodes every value.
    #[test]
    fn truncation_at_every_prefix() {
        let mut rng = StdRng::seed_from_u64(8);
        for layout in layouts::<i64>() {
            let values = random_values::<i64>(&mut rng, or_miri(300, 150));
            let page = encode(&values, layout);
            for cut in lengths(0..page.len()) {
                match DeltaBitPackDecoder::<i64>::try_new(&page[..cut]) {
                    // The empty page has no values
                    Ok(d) if cut == 0 => assert!(d.is_empty()),
                    Ok(d) => {
                        assert!(d.end() <= cut);
                        assert_eq!(decode_all::<i64>(&page[..cut]).unwrap(), values);
                    }
                    Err(_) => {}
                }
            }
        }
    }

    #[test]
    fn bit_flips_do_not_panic() {
        let mut rng = StdRng::seed_from_u64(9);
        for _ in 0..or_miri(1500, 15) {
            let n = rng.random_range(1..400);
            let values = random_values::<i32>(&mut rng, n);
            let layouts = layouts::<i32>();
            let mut page = encode(&values, layouts[rng.random_range(0..layouts.len())]);
            for _ in 0..rng.random_range(1..4) {
                let bit = rng.random_range(0..page.len() * 8);
                page[bit / 8] ^= 1 << (bit % 8);
            }
            if let Ok(mut d) = DeltaBitPackDecoder::<i32>::try_new(&page) {
                assert!(d.end() <= page.len());
                let k = d.len().min(3000);
                let mut out = Vec::new();
                // Once open, a stream decodes without error
                d.decode(k / 2, &mut out).unwrap();
                d.skip(k / 4).unwrap();
                d.decode(k - k / 2 - k / 4, &mut out).unwrap();
            }
            // Cut anywhere, and asked for one value more than it has at
            // times: an error leaves the output as it was
            let mut wide = page.clone();
            wide.truncate(rng.random_range(0..=page.len()));
            if let Ok(mut d) = DeltaBitPackDecoder::<i64>::try_new(&wide) {
                let k = d.len().min(3000) + usize::from(rng.random_bool(0.2));
                let mut out = vec![7i64];
                match d.decode(k, &mut out) {
                    Ok(()) => assert_eq!(out.len(), k + 1),
                    Err(_) => assert_eq!(out, [7]),
                }
            }
        }
    }

    #[test]
    fn random_bytes_do_not_panic() {
        let mut rng = StdRng::seed_from_u64(10);
        for _ in 0..or_miri(3000, 60) {
            let len = rng.random_range(0..80);
            let mut page = random_bytes(&mut rng, len);
            // A plausible layout, so that some streams open
            if len > 4 && rng.random_bool(0.7) {
                page[..3].copy_from_slice(&[128, 1, 4]);
                page[3] = rng.random_range(0..120);
            }
            if let Ok(mut d) = DeltaBitPackDecoder::<i64>::try_new(&page) {
                let k = d.len().min(2000);
                d.skip(k / 3).unwrap();
                d.decode(k - k / 3, &mut Vec::new()).unwrap();
            }
        }
    }

    /// The decoding contract: a count past the values fails and changes
    /// nothing.
    #[test]
    fn errors_leave_outputs_unchanged() {
        let values: Vec<i32> = (0..300).map(|i| i * i).collect();
        let page = encode(&values, DeltaLayout::default_for::<i32>());
        let mut d = DeltaBitPackDecoder::<i32>::try_new(&page).unwrap();
        let mut out = vec![5];
        d.decode(10, &mut out).unwrap();
        for n in [291, 1000, usize::MAX / 4, usize::MAX] {
            assert!(d.decode(n, &mut out).is_err());
            assert!(d.decode_map(n, &mut Vec::new(), i64::from).is_err());
            assert!(d.skip(n).is_err());
            assert_eq!(out.len(), 11);
        }
        d.decode(290, &mut out).unwrap();
        assert_eq!(out[1..], values);
    }

    #[test]
    fn decode_into_slice_matches_full_decode() {
        // Exercise `decode_into_slice` / `decode_map_into_slice` across
        // arbitrary miniblock boundaries and chunk sizes.
        let vals: Vec<i32> = (0i32..530)
            .map(|i| (i * 37_001).wrapping_sub(1_000_000))
            .collect();
        let page = encode(&vals, DeltaLayout::default_for::<i32>());
        let mut dec = DeltaBitPackDecoder::<i32>::try_new(&page).unwrap();
        let mut out = Vec::new();
        let mut buf = [0i32; 128];
        while !dec.is_empty() {
            let take = dec.len().min(buf.len());
            dec.decode_into_slice(&mut buf[..take]).unwrap();
            out.extend_from_slice(&buf[..take]);
        }
        assert_eq!(out, vals);
    }

    #[test]
    fn native_decode_matches_map_across_widths_and_splits() {
        let mut rng = StdRng::seed_from_u64(0xde17_a064);
        let count = or_miri(600usize, 180usize);
        let i32_shifts = or_miri(
            &[0u32, 1, 4, 9, 16, 24, 25, 26, 31, 32][..],
            &[0u32, 9, 25, 26, 32][..],
        );
        let i32_chunks = or_miri(
            &[1usize, 17, 31, 32, 33, 127, 128, 257, 600][..],
            &[1usize, 17, 32, 129, 180][..],
        );

        // `i32`: cover widths 0..=32 including wrapping extremes and odd splits.
        for &shift in i32_shifts {
            let mask = if shift == 32 {
                u32::MAX
            } else if shift == 0 {
                0
            } else {
                (1u32 << shift) - 1
            };
            let mut acc = rng.random::<u32>();
            let vals: Vec<i32> = (0..count)
                .map(|i| {
                    let step = if i % 160 < 40 {
                        0
                    } else {
                        rng.random::<u32>() & mask
                    };
                    acc = acc.wrapping_add(step).wrapping_sub(mask / 2);
                    acc as i32
                })
                .collect();
            let page = encode(&vals, DeltaLayout::default_for::<i32>());
            for &chunk in i32_chunks {
                let mut d_nat = DeltaBitPackDecoder::<i32>::try_new(&page).unwrap();
                let mut d_map = DeltaBitPackDecoder::<i32>::try_new(&page).unwrap();
                let mut got = Vec::new();
                let mut exp = Vec::new();
                while !d_nat.is_empty() {
                    let take = d_nat.len().min(chunk);
                    d_nat.decode(take, &mut got).unwrap();
                    d_map.decode_map(take, &mut exp, |v| v).unwrap();
                }
                assert_eq!(got, vals, "i32 shift={shift} chunk={chunk}");
                assert_eq!(got, exp, "i32 map shift={shift} chunk={chunk}");
            }
        }

        // `i64`: cover narrow (<=25), wide AVX2 (26..=57), and scalar (58..=64)
        // delta widths with wrapping arithmetic across miniblock boundaries.
        let i64_shifts = or_miri(
            &[
                0u32, 1, 7, 15, 24, 25, 26, 27, 31, 32, 33, 38, 45, 56, 57, 58, 63, 64,
            ][..],
            &[0u32, 7, 25, 26, 33, 57, 58, 64][..],
        );
        let i64_chunks = or_miri(
            &[1usize, 19, 31, 32, 33, 127, 128, 257, 600][..],
            &[1usize, 19, 32, 129, 180][..],
        );
        for &shift in i64_shifts {
            let mask = if shift == 64 {
                u64::MAX
            } else if shift == 0 {
                0
            } else {
                (1u64 << shift) - 1
            };
            let mut acc = rng.random::<u64>();
            let vals: Vec<i64> = (0..count)
                .map(|i| {
                    let step = if i % 160 < 40 {
                        0
                    } else {
                        rng.random::<u64>() & mask
                    };
                    acc = acc.wrapping_add(step).wrapping_sub(mask / 2);
                    acc as i64
                })
                .collect();
            let page = encode(&vals, DeltaLayout::default_for::<i64>());
            for &chunk in i64_chunks {
                let mut d_nat = DeltaBitPackDecoder::<i64>::try_new(&page).unwrap();
                let mut d_map = DeltaBitPackDecoder::<i64>::try_new(&page).unwrap();
                let mut got = Vec::new();
                let mut exp = Vec::new();
                while !d_nat.is_empty() {
                    let take = d_nat.len().min(chunk);
                    d_nat.decode(take, &mut got).unwrap();
                    d_map.decode_map(take, &mut exp, |v| v).unwrap();
                }
                assert_eq!(got, vals, "i64 shift={shift} chunk={chunk}");
                assert_eq!(got, exp, "i64 map shift={shift} chunk={chunk}");
            }
        }
    }
}
