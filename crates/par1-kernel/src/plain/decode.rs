//! PLAIN decoding of fixed-width values and booleans into the buffers of Arrow
//! arrays, under the [decoding contract](crate#decoding-contract).
//!
//! Every decoder reads `n` values from the front of an unaligned byte slice,
//! appends them to a `Vec` through its spare capacity (no zero-fill first),
//! and returns the number of bytes it consumed. A count of values is checked
//! against the bytes present before anything is reserved for it.
//!
//! The Arrow types and the kernel that decodes each, from the physical type
//! of the column (conversions follow the arrow-rs reader):
//!
//! | Physical type | Arrow type | Kernel |
//! | --- | --- | --- |
//! | INT32 | Int32, Date32, Time32, Decimal32 | [`decode::<i32>`](decode) |
//! | INT32 | UInt32 (reinterpreted) | [`decode::<u32>`](decode) |
//! | INT32 | Int8, Int16, UInt8, UInt16 (truncated, `v as _`) | [`decode_map`] |
//! | INT32 | Int64, Timestamp, Decimal64, Decimal128 (widened) | [`decode_map`] |
//! | INT32 | Date64 (`v as i64 * 86_400_000`, which cannot overflow) | [`decode_map`] |
//! | INT32 | Decimal256 (`i256::from_i128(v as i128)`) | [`decode_map`] |
//! | INT64 | Int64, Date64, Time64, Timestamp, Duration, Decimal64 | [`decode::<i64>`](decode) |
//! | INT64 | UInt64 (reinterpreted) | [`decode::<u64>`](decode) |
//! | INT64 | Decimal128, Decimal256 (widened) | [`decode_map`] |
//! | FLOAT, DOUBLE | Float32, Float64 | [`decode`] |
//! | INT96 | Timestamp | [`decode_int96`] |
//! | BOOLEAN | Boolean | [`decode_bool`] |
//! | FIXED_LEN_BYTE_ARRAY | FixedSizeBinary | [`decode_fixed_binary`] |
//! | FIXED_LEN_BYTE_ARRAY(2) | Float16, as its `u16` bits | [`decode::<u16>`](decode) |
//! | FIXED_LEN_BYTE_ARRAY | Decimal32 to Decimal256 | [`decode_decimal`] |
//! | FIXED_LEN_BYTE_ARRAY(12) | Interval | [`decode_fixed_map`] |
//! | BYTE_ARRAY | Decimal32 to Decimal256 | [`super::decode_bytes::decode_decimals`] |
//!
//! [`decode_map_spaced`] decodes straight into the slots of a nullable
//! array, with `T::default()` at the null slots.

#[cfg(test)]
use arrow_buffer::i256;
use par1_format::errors::{ParquetError, Result};
use par1_ir::BitSlice;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBuilder;

use super::PlainValue;
use crate::buffers::reserve;
#[cfg(target_endian = "little")]
use crate::compact::CompactPrimitive;
use crate::compact::{compact, count_set_bits};
#[cfg(target_endian = "little")]
use crate::dispatch::{CpuToken, KernelRunner};
use crate::spread::{exact_mask, scatter, scatter_dense};

/// The number of bytes of `n` values of `width` bytes, or an error if
/// `input` is shorter.
#[inline]
fn bytes_of(input: &[u8], n: usize, width: usize) -> Result<usize> {
    n.checked_mul(width)
        .filter(|&b| b <= input.len())
        .ok_or_else(|| {
            ParquetError::eof_fmt(format_args!(
                "{n} PLAIN values of {width} bytes in {} bytes",
                input.len()
            ))
        })
}

/// Reads value `i` of the PLAIN values at `src`.
///
/// # Safety
///
/// `src` is readable for `i + 1` values of `P`.
#[inline(always)]
unsafe fn read<P: PlainValue>(src: *const u8, i: usize) -> P {
    // SAFETY: as the caller guarantees; any bytes are a `P::PlainBytes`
    P::from_plain_bytes(unsafe {
        src.add(i * size_of::<P::PlainBytes>())
            .cast::<P::PlainBytes>()
            .read_unaligned()
    })
}

/// Appends the `n` PLAIN values of `T` at the front of `input` to `out`, and
/// returns the number of bytes consumed.
///
/// On a little-endian target this is one `memcpy`.
pub fn decode<T: PlainValue>(input: &[u8], n: usize, out: &mut Vec<T>) -> Result<usize> {
    #[cfg(target_endian = "little")]
    {
        const { assert!(size_of::<T>() == size_of::<T::PlainBytes>()) };
        let bytes = bytes_of(input, n, size_of::<T>())?;
        reserve(out, n)?;
        // SAFETY: `input` has the `bytes` of `n` values, which the reserve
        // makes room for; the bytes of a little-endian `T` are its value, and
        // any bytes are a value of the sealed `T`
        unsafe {
            std::ptr::copy_nonoverlapping(
                input.as_ptr(),
                out.spare_capacity_mut().as_mut_ptr().cast::<u8>(),
                bytes,
            );
            out.set_len(out.len() + n);
        }
        Ok(bytes)
    }

    #[cfg(not(target_endian = "little"))]
    decode_map(input, n, out, |v: T| v)
}

/// Appends the PLAIN values selected by `mask` in row order. The mask has
/// one bit for each input value, including values not selected. Returns the
/// bytes consumed by all these values. `input` need not be aligned.
#[inline]
pub fn decode_compacted<T: PlainValue>(
    input: &[u8],
    mask: &BitChunks<'_>,
    out: &mut Vec<T>,
) -> Result<usize> {
    const COPY: bool = cfg!(target_endian = "little");
    let n = mask.chunk_len() * 64 + mask.remainder_len();
    let bytes = bytes_of(input, n, size_of::<T::PlainBytes>())?;
    let selected = count_set_bits(mask);
    if selected == 0 {
        return Ok(bytes);
    }
    if selected == n {
        return decode(input, n, out);
    }
    let values = T::plain_chunks(&input[..bytes]);
    reserve(out, selected)?;
    let spare = out.spare_capacity_mut();
    let dst = spare.as_mut_ptr().cast::<T>();
    // SAFETY: `values` and `mask` have the same length, `dst` does not alias
    // `values`, and `spare` is writable for at least `selected` values. On
    // little-endian targets the sealed `T` has the same bytes as its PLAIN
    // representation.
    let written = unsafe {
        compact::<T::PlainBytes, T, COPY>(mask, spare.len(), values, dst, T::from_plain_bytes)
    };
    debug_assert_eq!(written, selected);
    // SAFETY: `compact` initialized the `written` values after the length.
    unsafe { out.set_len(out.len() + written) };
    Ok(bytes)
}

/// Appends `f(v)` for each of the `n` PLAIN values `v` of `P` at the front of
/// `input` to `out`, and returns the number of bytes consumed.
///
/// For the casts of INT32 and INT64 to the narrower or wider Arrow types,
/// such as `|v: i32| v as i8` or `|v: i64| v as i128`.
#[inline]
pub fn decode_map<P: PlainValue, T>(
    input: &[u8],
    n: usize,
    out: &mut Vec<T>,
    f: impl Fn(P) -> T,
) -> Result<usize> {
    let bytes = bytes_of(input, n, size_of::<P::PlainBytes>())?;
    reserve(out, n)?;
    let src = input.as_ptr();
    for (i, d) in out.spare_capacity_mut()[..n].iter_mut().enumerate() {
        // SAFETY: `i < n`, whose values `input` has
        d.write(f(unsafe { read::<P>(src, i) }));
    }
    // SAFETY: the loop initialized `n` values after the length
    unsafe { out.set_len(out.len() + n) };
    Ok(bytes)
}

// ---------------------------------------------------------------------------
// SIMD INT32 -> i16 / u16 / i8 / u8 narrowing decoders
// ---------------------------------------------------------------------------

#[cfg(target_endian = "little")]
#[inline]
unsafe fn narrow_i32_to_u16_scalar(src: *const u8, dst: *mut u16, n: usize) {
    for i in 0..n {
        // SAFETY: caller guarantees `src` has `4 * n` readable bytes and `dst`
        // has `n` writable `u16` slots.
        unsafe {
            let lo = src.add(i * 4).cast::<[u8; 2]>().read_unaligned();
            dst.add(i).write(u16::from_le_bytes(lo));
        }
    }
}

#[cfg(target_endian = "little")]
#[inline]
unsafe fn narrow_i32_to_u8_scalar(src: *const u8, dst: *mut u8, n: usize) {
    for i in 0..n {
        // SAFETY: caller guarantees `src` has `4 * n` readable bytes and `dst`
        // has `n` writable `u8` slots.
        unsafe {
            dst.add(i).write(*src.add(i * 4));
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little", not(miri)))]
#[inline]
unsafe fn narrow_i32_to_u16_sse2(src: *const u8, dst: *mut u16, n: usize) {
    use std::arch::x86_64::{
        _mm_loadu_si128, _mm_packs_epi32, _mm_slli_epi32, _mm_srai_epi32, _mm_storeu_si128,
    };
    let mut i = 0usize;
    // SAFETY: SSE2 is baseline on x86_64; each iteration reads 32 bytes (8 × i32)
    // and writes 16 bytes (8 × u16).
    unsafe {
        while i + 8 <= n {
            let a = _mm_loadu_si128(src.add(i * 4).cast());
            let b = _mm_loadu_si128(src.add(i * 4 + 16).cast());
            let a_sext = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(a));
            let b_sext = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(b));
            _mm_storeu_si128(dst.add(i).cast(), _mm_packs_epi32(a_sext, b_sext));
            i += 8;
        }
        if i < n {
            narrow_i32_to_u16_scalar(src.add(i * 4), dst.add(i), n - i);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn narrow_i32_to_u16_avx2(src: *const u8, dst: *mut u16, n: usize) {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm256_or_si256, _mm256_permute4x64_epi64, _mm256_setr_epi8,
        _mm256_shuffle_epi8, _mm256_storeu_si256,
    };
    // SAFETY: AVX2 is active; each iteration reads 64 bytes (16 × i32) and
    // writes 32 bytes (16 × u16).
    unsafe {
        let shuf_lo = _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, //
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let shuf_hi = _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 4, 5, 8, 9, 12, 13, //
            -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 4, 5, 8, 9, 12, 13,
        );
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = _mm256_loadu_si256(src.add(i * 4).cast());
            let v1 = _mm256_loadu_si256(src.add(i * 4 + 32).cast());
            let p = _mm256_or_si256(
                _mm256_shuffle_epi8(v0, shuf_lo),
                _mm256_shuffle_epi8(v1, shuf_hi),
            );
            let ordered = _mm256_permute4x64_epi64::<0xD8>(p);
            _mm256_storeu_si256(dst.add(i).cast(), ordered);
            i += 16;
        }
        if i < n {
            narrow_i32_to_u16_sse2(src.add(i * 4), dst.add(i), n - i);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
#[inline]
unsafe fn narrow_i32_to_u16_neon(src: *const u8, dst: *mut u16, n: usize) {
    use std::arch::aarch64::{
        vld1q_u8, vmovn_high_u32, vmovn_u32, vreinterpretq_u32_u8, vst1q_u16,
    };
    let mut i = 0usize;
    // SAFETY: baseline NEON on aarch64; `vld1q_u8` permits unaligned `src` and
    // `dst` is `u16`-aligned with room for `n` elements.
    unsafe {
        while i + 8 <= n {
            let v0 = vreinterpretq_u32_u8(vld1q_u8(src.add(i * 4)));
            let v1 = vreinterpretq_u32_u8(vld1q_u8(src.add(i * 4 + 16)));
            let out_v = vmovn_high_u32(vmovn_u32(v0), v1);
            vst1q_u16(dst.add(i), out_v);
            i += 8;
        }
        if i < n {
            narrow_i32_to_u16_scalar(src.add(i * 4), dst.add(i), n - i);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little", not(miri)))]
#[inline]
unsafe fn narrow_i32_to_u8_sse2(src: *const u8, dst: *mut u8, n: usize) {
    use std::arch::x86_64::{
        _mm_and_si128, _mm_loadu_si128, _mm_packs_epi32, _mm_packus_epi16, _mm_set1_epi32,
        _mm_storeu_si128,
    };
    let mut i = 0usize;
    // SAFETY: SSE2 is baseline on x86_64; each iteration reads 64 bytes (16 × i32)
    // and writes 16 bytes (16 × u8).
    unsafe {
        let mask_ff = _mm_set1_epi32(0xFF);
        while i + 16 <= n {
            let v0 = _mm_and_si128(_mm_loadu_si128(src.add(i * 4).cast()), mask_ff);
            let v1 = _mm_and_si128(_mm_loadu_si128(src.add(i * 4 + 16).cast()), mask_ff);
            let v2 = _mm_and_si128(_mm_loadu_si128(src.add(i * 4 + 32).cast()), mask_ff);
            let v3 = _mm_and_si128(_mm_loadu_si128(src.add(i * 4 + 48).cast()), mask_ff);
            let p01 = _mm_packs_epi32(v0, v1);
            let p23 = _mm_packs_epi32(v2, v3);
            _mm_storeu_si128(dst.add(i).cast(), _mm_packus_epi16(p01, p23));
            i += 16;
        }
        if i < n {
            narrow_i32_to_u8_scalar(src.add(i * 4), dst.add(i), n - i);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn narrow_i32_to_u8_avx2(src: *const u8, dst: *mut u8, n: usize) {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_loadu_si256, _mm256_packs_epi32, _mm256_packus_epi16,
        _mm256_permutevar8x32_epi32, _mm256_set1_epi32, _mm256_setr_epi32, _mm256_storeu_si256,
    };
    // SAFETY: AVX2 is active; each iteration reads 128 bytes (32 × i32) and
    // writes 32 bytes (32 × u8).
    unsafe {
        let mask_ff = _mm256_set1_epi32(0xFF);
        let fix_order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let mut i = 0usize;
        while i + 32 <= n {
            let v0 = _mm256_and_si256(_mm256_loadu_si256(src.add(i * 4).cast()), mask_ff);
            let v1 = _mm256_and_si256(_mm256_loadu_si256(src.add(i * 4 + 32).cast()), mask_ff);
            let v2 = _mm256_and_si256(_mm256_loadu_si256(src.add(i * 4 + 64).cast()), mask_ff);
            let v3 = _mm256_and_si256(_mm256_loadu_si256(src.add(i * 4 + 96).cast()), mask_ff);
            let p01 = _mm256_packs_epi32(v0, v1);
            let p23 = _mm256_packs_epi32(v2, v3);
            let packed = _mm256_packus_epi16(p01, p23);
            let ordered = _mm256_permutevar8x32_epi32(packed, fix_order);
            _mm256_storeu_si256(dst.add(i).cast(), ordered);
            i += 32;
        }
        if i < n {
            narrow_i32_to_u8_sse2(src.add(i * 4), dst.add(i), n - i);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
#[inline]
unsafe fn narrow_i32_to_u8_neon(src: *const u8, dst: *mut u8, n: usize) {
    use std::arch::aarch64::{
        vld1q_u8, vmovn_high_u16, vmovn_high_u32, vmovn_u16, vmovn_u32, vreinterpretq_u32_u8,
        vst1q_u8,
    };
    let mut i = 0usize;
    // SAFETY: baseline NEON on aarch64; `vld1q_u8`/`vst1q_u8` permit any
    // alignment and caller guarantees `4 * n` input bytes and `n` output bytes.
    unsafe {
        while i + 16 <= n {
            let v0 = vreinterpretq_u32_u8(vld1q_u8(src.add(i * 4)));
            let v1 = vreinterpretq_u32_u8(vld1q_u8(src.add(i * 4 + 16)));
            let v2 = vreinterpretq_u32_u8(vld1q_u8(src.add(i * 4 + 32)));
            let v3 = vreinterpretq_u32_u8(vld1q_u8(src.add(i * 4 + 48)));
            let p01 = vmovn_high_u32(vmovn_u32(v0), v1);
            let p23 = vmovn_high_u32(vmovn_u32(v2), v3);
            let out_v = vmovn_high_u16(vmovn_u16(p01), p23);
            vst1q_u8(dst.add(i), out_v);
            i += 16;
        }
        if i < n {
            narrow_i32_to_u8_scalar(src.add(i * 4), dst.add(i), n - i);
        }
    }
}

#[cfg(target_endian = "little")]
#[inline]
unsafe fn narrow_i32_to_u16_dispatch(src: *const u8, dst: *mut u16, n: usize) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if n >= 16 && crate::dispatch::has_avx2() {
            // SAFETY: AVX2 checked above; caller guarantees buffer sizes.
            unsafe { narrow_i32_to_u16_avx2(src, dst, n) };
        } else {
            // SAFETY: SSE2 is baseline on x86_64; caller guarantees buffer sizes.
            unsafe { narrow_i32_to_u16_sse2(src, dst, n) };
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: NEON is baseline on aarch64; caller guarantees buffer sizes.
        unsafe { narrow_i32_to_u16_neon(src, dst, n) };
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    {
        // SAFETY: caller guarantees buffer sizes.
        unsafe { narrow_i32_to_u16_scalar(src, dst, n) };
    }
}

#[cfg(target_endian = "little")]
#[inline]
unsafe fn narrow_i32_to_u8_dispatch(src: *const u8, dst: *mut u8, n: usize) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if n >= 32 && crate::dispatch::has_avx2() {
            // SAFETY: AVX2 checked above; caller guarantees buffer sizes.
            unsafe { narrow_i32_to_u8_avx2(src, dst, n) };
        } else {
            // SAFETY: SSE2 is baseline on x86_64; caller guarantees buffer sizes.
            unsafe { narrow_i32_to_u8_sse2(src, dst, n) };
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: NEON is baseline on aarch64; caller guarantees buffer sizes.
        unsafe { narrow_i32_to_u8_neon(src, dst, n) };
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    {
        // SAFETY: caller guarantees buffer sizes.
        unsafe { narrow_i32_to_u8_scalar(src, dst, n) };
    }
}

macro_rules! impl_narrow_i32 {
    (
        t: $t:ty,
        unsigned_t: $ut:ty,
        bits: $bits:literal,
        bytes_fn: $bytes_fn:ident,
        decode_fn: $decode_fn:ident,
        compacted_fn: $compacted_fn:ident,
        dispatch: $dispatch:ident,
        read_one: |$src:ident| $read_one:expr
    ) => {
        #[doc = concat!(
            "Narrows `out.len()` little-endian PLAIN `INT32` values from `input` into `out` by truncating each value to its low ",
            $bits,
            " bits (`v as ",
            stringify!($t),
            "`).\n\n# Panics\n\nPanics if `input.len() < out.len() * 4`."
        )]
        #[inline]
        pub fn $bytes_fn(input: &[u8], out: &mut [$t]) {
            assert!(input.len() >= out.len() * 4);
            #[cfg(target_endian = "little")]
            // SAFETY: `input` has `4 * out.len()` readable bytes, `out` is
            // writable, and `$t` and `$ut` have identical layout.
            unsafe {
                $dispatch(input.as_ptr(), out.as_mut_ptr().cast::<$ut>(), out.len());
            }
            #[cfg(not(target_endian = "little"))]
            for (d, c) in out.iter_mut().zip(input.chunks_exact(4)) {
                *d = i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as $t;
            }
        }

        #[doc = concat!(
            "Appends `n` PLAIN `INT32` values truncated to `",
            stringify!($t),
            "` (`v as ",
            stringify!($t),
            "`) using SIMD narrowing."
        )]
        pub fn $decode_fn(input: &[u8], n: usize, out: &mut Vec<$t>) -> Result<usize> {
            let bytes = bytes_of(input, n, 4)?;
            reserve(out, n)?;
            #[cfg(target_endian = "little")]
            // SAFETY: `input` has `4 * n` bytes; `out` has spare capacity for `n` values.
            unsafe {
                $dispatch(
                    input.as_ptr(),
                    out.spare_capacity_mut().as_mut_ptr().cast::<$ut>(),
                    n,
                );
                out.set_len(out.len() + n);
            }
            #[cfg(not(target_endian = "little"))]
            {
                return decode_map(input, n, out, |v: i32| v as $t);
            }
            Ok(bytes)
        }

        #[doc = concat!(
            "Appends mask-selected PLAIN `INT32` values truncated to `",
            stringify!($t),
            "`."
        )]
        #[inline]
        pub fn $compacted_fn(
            input: &[u8],
            mask: &BitChunks<'_>,
            out: &mut Vec<$t>,
        ) -> Result<usize> {
            #[cfg(target_endian = "little")]
            {
                unsafe fn narrow(src: *const u8, dst: *mut $t, n: usize) {
                    // SAFETY: `$t` and `$ut` have identical layout; caller
                    // guarantees buffer sizes.
                    unsafe { $dispatch(src, dst.cast::<$ut>(), n) };
                }
                unsafe fn read_one($src: *const u8) -> $t {
                    // SAFETY: caller guarantees at least 4 readable bytes at `$src`.
                    unsafe { $read_one }
                }
                decode_compacted_i32_narrow(input, mask, out, $decode_fn, narrow, read_one)
            }
            #[cfg(not(target_endian = "little"))]
            decode_compacted_i32_narrow_be(input, mask, out, |v| v as $t)
        }
    };
}

#[cfg(target_endian = "little")]
fn decode_compacted_i32_narrow<T: CompactPrimitive + Default>(
    input: &[u8],
    mask: &BitChunks<'_>,
    out: &mut Vec<T>,
    decode_all: fn(&[u8], usize, &mut Vec<T>) -> Result<usize>,
    narrow_block: unsafe fn(*const u8, *mut T, usize),
    read_one: unsafe fn(*const u8) -> T,
) -> Result<usize> {
    let n = mask.chunk_len() * 64 + mask.remainder_len();
    let bytes = bytes_of(input, n, 4)?;
    let selected = count_set_bits(mask);
    if selected == 0 {
        return Ok(bytes);
    }
    if selected == n {
        return decode_all(input, n, out);
    }
    reserve(out, selected + 8)?;
    let spare = out.spare_capacity_mut();
    let spare_cap = spare.len();
    let base_dst = spare.as_mut_ptr().cast::<T>();
    let src = input.as_ptr();

    struct Runner<'a, T> {
        mask: BitChunks<'a>,
        src: *const u8,
        dst: *mut T,
        spare_cap: usize,
        narrow_block: unsafe fn(*const u8, *mut T, usize),
        read_one: unsafe fn(*const u8) -> T,
    }
    impl<T: CompactPrimitive + Default> KernelRunner for Runner<'_, T> {
        type Output = usize;

        #[inline(always)]
        fn run<C: CpuToken>(self, token: C) -> usize {
            let mut dst = self.dst;
            let mut written = 0usize;
            let mut tmp = [T::default(); 64];

            for (chunk_idx, mut w) in self.mask.iter().enumerate() {
                if w == 0 {
                    continue;
                }
                // SAFETY: `chunk_idx < mask.chunk_len()`, so `chunk_idx * 64 + 64 <= n`.
                let block_src = unsafe { self.src.add(chunk_idx * 64 * 4) };
                if w == u64::MAX {
                    // SAFETY: `block_src` has 256 bytes and `dst` has room for 64 elements.
                    unsafe { (self.narrow_block)(block_src, dst, 64) };
                    // SAFETY: `written + 64 <= selected <= spare_cap`.
                    dst = unsafe { dst.add(64) };
                    written += 64;
                } else if w.count_ones() <= 12 {
                    while w != 0 {
                        let b = w.trailing_zeros() as usize;
                        w &= w - 1;
                        // SAFETY: `b < 64` and `written < selected`.
                        unsafe {
                            dst.write((self.read_one)(block_src.add(b * 4)));
                            dst = dst.add(1);
                        }
                        written += 1;
                    }
                } else {
                    // SAFETY: `block_src` has 256 bytes; `tmp` holds 64 elements.
                    unsafe { (self.narrow_block)(block_src, tmp.as_mut_ptr(), 64) };
                    // SAFETY: `dst` has `spare_cap - written >= w.count_ones()` capacity.
                    let wrote = unsafe {
                        T::compact_chunk_with(&tmp, w, dst, self.spare_cap - written, token)
                    };
                    // SAFETY: `written + wrote <= selected <= spare_cap`.
                    dst = unsafe { dst.add(wrote) };
                    written += wrote;
                }
            }
            written
        }
    }

    let mut written = crate::dispatch_tiers!(
        Runner {
            mask: *mask,
            src,
            dst: base_dst,
            spare_cap,
            narrow_block,
            read_one,
        };
        when cfg!(not(miri)) => Avx2Popcnt,
        Baseline
    );
    // SAFETY: `written <= selected <= spare_cap`.
    let mut dst = unsafe { base_dst.add(written) };

    let rem_len = mask.remainder_len();
    if rem_len > 0 {
        let mut w = mask.remainder_bits();
        // SAFETY: `mask.chunk_len() * 64 + rem_len == n`.
        let tail_src = unsafe { src.add(mask.chunk_len() * 64 * 4) };
        while w != 0 {
            let b = w.trailing_zeros() as usize;
            w &= w - 1;
            // SAFETY: `b < rem_len` and `written < selected`.
            unsafe {
                dst.write(read_one(tail_src.add(b * 4)));
                dst = dst.add(1);
            }
            written += 1;
        }
    }

    debug_assert_eq!(written, selected);
    // SAFETY: `written` elements were initialized after `out.len()`.
    unsafe { out.set_len(out.len() + written) };
    Ok(bytes)
}

#[cfg(not(target_endian = "little"))]
fn decode_compacted_i32_narrow_be<T>(
    input: &[u8],
    mask: &BitChunks<'_>,
    out: &mut Vec<T>,
    f: impl Fn(i32) -> T,
) -> Result<usize> {
    let n = mask.chunk_len() * 64 + mask.remainder_len();
    let bytes = bytes_of(input, n, 4)?;
    let selected = count_set_bits(mask);
    if selected == 0 {
        return Ok(bytes);
    }
    reserve(out, selected)?;
    let src = input.as_ptr();
    for (chunk_idx, mut w) in mask.iter().enumerate() {
        let base = chunk_idx * 64;
        while w != 0 {
            let b = w.trailing_zeros() as usize;
            w &= w - 1;
            // SAFETY: `base + b < n`.
            out.push(f(unsafe { read::<i32>(src, base + b) }));
        }
    }
    let base = mask.chunk_len() * 64;
    let mut w = mask.remainder_bits();
    while w != 0 {
        let b = w.trailing_zeros() as usize;
        w &= w - 1;
        // SAFETY: `base + b < n`.
        out.push(f(unsafe { read::<i32>(src, base + b) }));
    }
    Ok(bytes)
}

impl_narrow_i32!(
    t: i16,
    unsigned_t: u16,
    bits: "16",
    bytes_fn: narrow_i32_bytes_to_i16,
    decode_fn: decode_i32_to_i16,
    compacted_fn: decode_compacted_i32_to_i16,
    dispatch: narrow_i32_to_u16_dispatch,
    read_one: |src| i16::from_le_bytes(src.cast::<[u8; 2]>().read_unaligned())
);
impl_narrow_i32!(
    t: u16,
    unsigned_t: u16,
    bits: "16",
    bytes_fn: narrow_i32_bytes_to_u16,
    decode_fn: decode_i32_to_u16,
    compacted_fn: decode_compacted_i32_to_u16,
    dispatch: narrow_i32_to_u16_dispatch,
    read_one: |src| u16::from_le_bytes(src.cast::<[u8; 2]>().read_unaligned())
);
impl_narrow_i32!(
    t: i8,
    unsigned_t: u8,
    bits: "8",
    bytes_fn: narrow_i32_bytes_to_i8,
    decode_fn: decode_i32_to_i8,
    compacted_fn: decode_compacted_i32_to_i8,
    dispatch: narrow_i32_to_u8_dispatch,
    read_one: |src| *src as i8
);
impl_narrow_i32!(
    t: u8,
    unsigned_t: u8,
    bits: "8",
    bytes_fn: narrow_i32_bytes_to_u8,
    decode_fn: decode_i32_to_u8,
    compacted_fn: decode_compacted_i32_to_u8,
    dispatch: narrow_i32_to_u8_dispatch,
    read_one: |src| *src
);

/// Appends one value per slot of `validity` to `out`: `f(v)` of the next
/// PLAIN value `v` of `P` from the front of `input` at a valid slot, and
/// `T::default()` at a null slot. Returns the number of bytes consumed, those
/// of `validity.valid_count()` values.
#[inline]
pub fn decode_map_spaced<P: PlainValue, T: Copy + Default>(
    input: &[u8],
    validity: &BitSlice<'_>,
    out: &mut Vec<T>,
    f: impl Fn(P) -> T,
) -> Result<usize> {
    let validity = &exact_mask(validity);
    let bytes = bytes_of(input, validity.valid_count(), size_of::<P::PlainBytes>())?;
    let len = validity.len();
    reserve(out, len)?;
    let src = input.as_ptr();
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<T>();
    // SAFETY: the reserve makes `dst` writable for `len` values, and `input`
    // has `valid` values
    unsafe { scatter(validity, dst, |k| f(read::<P>(src, k))) };
    // SAFETY: `scatter` initialized `len` values after the length
    unsafe { out.set_len(out.len() + len) };
    Ok(bytes)
}

#[cfg(target_endian = "little")]
#[inline(never)]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "scatter_dense reads src with unaligned pointer loads"
)]
unsafe fn decode_spaced_u16(input: &[u8], validity: &BitSlice<'_>, dst: *mut u16) -> Result<usize> {
    let validity = &exact_mask(validity);
    let bytes = bytes_of(input, validity.valid_count(), 2)?;
    // SAFETY: caller reserved `validity.len()` aligned `u16` slots at `dst`,
    // and `input` holds `validity.valid_count()` 2-byte LE values.
    unsafe { scatter_dense(validity, dst, input.as_ptr().cast::<u16>()) };
    Ok(bytes)
}

#[cfg(target_endian = "little")]
#[inline(never)]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "scatter_dense reads src with unaligned pointer loads"
)]
unsafe fn decode_spaced_u32(input: &[u8], validity: &BitSlice<'_>, dst: *mut u32) -> Result<usize> {
    let validity = &exact_mask(validity);
    let bytes = bytes_of(input, validity.valid_count(), 4)?;
    // SAFETY: caller reserved `validity.len()` aligned `u32` slots at `dst`,
    // and `input` holds `validity.valid_count()` 4-byte LE values.
    unsafe { scatter_dense(validity, dst, input.as_ptr().cast::<u32>()) };
    Ok(bytes)
}

#[cfg(target_endian = "little")]
#[inline(never)]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "scatter_dense reads src with unaligned pointer loads"
)]
unsafe fn decode_spaced_u64(input: &[u8], validity: &BitSlice<'_>, dst: *mut u64) -> Result<usize> {
    let validity = &exact_mask(validity);
    let bytes = bytes_of(input, validity.valid_count(), 8)?;
    // SAFETY: caller reserved `validity.len()` aligned `u64` slots at `dst`,
    // and `input` holds `validity.valid_count()` 8-byte LE values.
    unsafe { scatter_dense(validity, dst, input.as_ptr().cast::<u64>()) };
    Ok(bytes)
}

/// [`decode_map_spaced`] without a conversion.
#[inline]
pub fn decode_spaced<T: PlainValue + Default>(
    input: &[u8],
    validity: &BitSlice<'_>,
    out: &mut Vec<T>,
) -> Result<usize> {
    #[cfg(target_endian = "little")]
    {
        const {
            assert!(size_of::<T>() == size_of::<T::PlainBytes>());
            assert!(align_of::<T>() == size_of::<T>());
        }
        let len = validity.len();
        reserve(out, len)?;
        let dst = out.spare_capacity_mut().as_mut_ptr();
        // SAFETY: `PlainValue` is sealed to `{u16, i32, u32, f32, i64, u64, f64}`,
        // all padding-free with zero `Default` and `align == size`, and `reserve`
        // allocated `len` writable slots at `dst`.
        let bytes = unsafe {
            match size_of::<T>() {
                2 => decode_spaced_u16(input, validity, dst.cast::<u16>())?,
                4 => decode_spaced_u32(input, validity, dst.cast::<u32>())?,
                8 => decode_spaced_u64(input, validity, dst.cast::<u64>())?,
                _ => unreachable!("unsupported PlainValue width"),
            }
        };
        // SAFETY: `decode_spaced_*` initialized `len` values after `out.len()`.
        unsafe { out.set_len(out.len() + len) };
        Ok(bytes)
    }

    #[cfg(not(target_endian = "little"))]
    decode_map_spaced(input, validity, out, |v: T| v)
}

/// Appends the `n` PLAIN `FIXED_LEN_BYTE_ARRAY` values of `width` bytes at the
/// front of `input` to `out`, the values buffer of a `FixedSizeBinary`
/// array, and returns the number of bytes consumed.
pub fn decode_fixed_binary(
    input: &[u8],
    n: usize,
    width: usize,
    out: &mut Vec<u8>,
) -> Result<usize> {
    let bytes = bytes_of(input, n, width)?;
    reserve(out, bytes)?;
    out.extend_from_slice(&input[..bytes]);
    Ok(bytes)
}

/// Appends `f(v)` for each of the `n` PLAIN `FIXED_LEN_BYTE_ARRAY` values `v`
/// of `W` (at least 1) bytes at the front of `input` to `out`, and returns the
/// number of bytes consumed.
///
/// For intervals, `|v: [u8; 12]| i32::from_le_bytes(v[..4].try_into().unwrap())`
/// is `YearMonth`, and the days of bytes `4..8` and milliseconds of bytes
/// `8..12` are `DayTime`.
#[inline]
pub fn decode_fixed_map<const W: usize, T>(
    input: &[u8],
    n: usize,
    out: &mut Vec<T>,
    mut f: impl FnMut([u8; W]) -> T,
) -> Result<usize> {
    const { assert!(W > 0) };
    let bytes = bytes_of(input, n, W)?;
    let (values, _) = input[..bytes].as_chunks::<W>();
    reserve(out, n)?;
    for (d, &v) in out.spare_capacity_mut()[..n].iter_mut().zip(values) {
        d.write(f(v));
    }
    // SAFETY: `values` has `n` values, so the loop initialized `n` values
    // after the length
    unsafe { out.set_len(out.len() + n) };
    Ok(bytes)
}

mod private {
    use par1_format::errors::Result;

    pub trait Decimal: Sized {
        /// The value of the big-endian two's complement bytes `b`,
        /// sign-extended: 0 if `b` is empty, and the value of its last
        /// `size_of::<Self>()` bytes if it is longer.
        fn from_be_tail(b: &[u8]) -> Self;

        /// [`super::decode_decimal`].
        fn decode_be(input: &[u8], n: usize, width: usize, out: &mut Vec<Self>) -> Result<usize>;
    }
}

/// A decoded decimal: `i32`, `i64`, `i128`, native 256-bit limbs, or 32
/// sign-extended big-endian bytes.
pub trait DecimalNative: private::Decimal + Copy + Default + 'static {}

/// The most bytes a decimal value may take, here and in the readers: twice
/// the 32 of a `Decimal256`. No writer writes a longer one; refusing it
/// bounds what a value costs to convert, a few bytes of a
/// `DELTA_BYTE_ARRAY` page standing for a value of any length.
pub const MAX_DECIMAL_LEN: usize = 64;

/// The value of the big-endian two's complement bytes `b` as `T`, or `None`
/// if they are longer than [`MAX_DECIMAL_LEN`], or than `T` with extra
/// leading bytes that are not pure sign extension. An empty `b` is zero.
#[inline]
pub(crate) fn decimal_from_be<T: DecimalNative>(b: &[u8]) -> Option<T> {
    if b.len() > MAX_DECIMAL_LEN {
        return None;
    }
    if let Some(extra) = b.len().checked_sub(size_of::<T>()).filter(|&e| e > 0) {
        let (high, low) = b.split_at(extra);
        let sign = if low.first().is_some_and(|&x| x & 0x80 != 0) {
            0xff
        } else {
            0
        };
        if high.iter().any(|&h| h != sign) {
            return None;
        }
    }
    Some(T::from_be_tail(b))
}

/// The error of a decimal of `len` bytes that [`decimal_from_be`] refused.
#[cold]
pub(crate) fn decimal_error<T>(len: usize) -> ParquetError {
    match len > MAX_DECIMAL_LEN {
        true => ParquetError::general_fmt(format_args!(
            "decimal of {len} bytes, longer than the {MAX_DECIMAL_LEN} a decimal may take"
        )),
        false => ParquetError::general_fmt(format_args!(
            "decimal of {len} bytes overflows {} bytes",
            size_of::<T>()
        )),
    }
}

/// [`decode_decimal`] of decimals wider than `T`.
fn decode_wide<T: DecimalNative>(
    input: &[u8],
    n: usize,
    width: usize,
    out: &mut Vec<T>,
) -> Result<usize> {
    if width == 0 {
        return Err(ParquetError::general("decimal of 0 bytes"));
    }

    let bytes = bytes_of(input, n, width)?;
    reserve(out, n)?;
    let dst = &mut out.spare_capacity_mut()[..n];
    for (d, b) in dst.iter_mut().zip(input[..bytes].chunks_exact(width)) {
        d.write(decimal_from_be(b).ok_or_else(|| decimal_error::<T>(width))?);
    }
    // SAFETY: `input[..bytes]` has `n` chunks of `width > 0` bytes, so the loop
    // initialized `n` values after the length
    unsafe { out.set_len(out.len() + n) };
    Ok(bytes)
}

macro_rules! decimal_native {
    ($t:ty) => {
        impl DecimalNative for $t {}

        impl private::Decimal for $t {
            #[inline]
            fn from_be_tail(b: &[u8]) -> Self {
                const SIZE: usize = size_of::<$t>();
                let b = &b[b.len().saturating_sub(SIZE)..];
                let sign = if b.first().is_some_and(|&x| x & 0x80 != 0) {
                    0xff
                } else {
                    0
                };
                let mut buf = [sign; SIZE];
                buf[SIZE - b.len()..].copy_from_slice(b);
                <$t>::from_be_bytes(buf)
            }

            fn decode_be(
                input: &[u8],
                n: usize,
                width: usize,
                out: &mut Vec<Self>,
            ) -> Result<usize> {
                const SIZE: usize = size_of::<$t>();
                if width == 0 || width > SIZE {
                    return decode_wide(input, n, width, out);
                }
                let bytes = bytes_of(input, n, width)?;
                reserve(out, n)?;
                let dst = &mut out.spare_capacity_mut()[..n];
                if width == SIZE {
                    for (d, raw) in dst.iter_mut().zip(input[..bytes].as_chunks::<SIZE>().0) {
                        d.write(<$t>::from_be_bytes(*raw));
                    }
                } else {
                    let shift = (8 * (SIZE - width)) as u32;
                    let src = input.as_ptr();
                    let safe = input
                        .len()
                        .checked_sub(SIZE)
                        .map_or(0, |avail| (avail / width + 1).min(n));
                    for (i, d) in dst[..safe].iter_mut().enumerate() {
                        // SAFETY: `i < safe` guarantees `i * width + SIZE <= input.len()`.
                        let raw =
                            unsafe { src.add(i * width).cast::<[u8; SIZE]>().read_unaligned() };
                        d.write(<$t>::from_be_bytes(raw) >> shift);
                    }
                    for (i, d) in dst.iter_mut().enumerate().skip(safe) {
                        let mut buf = [0u8; SIZE];
                        let at = i * width;
                        buf[..width].copy_from_slice(&input[at..at + width]);
                        d.write(<$t>::from_be_bytes(buf) >> shift);
                    }
                }
                // SAFETY: all `n` slots after `out.len()` were written above.
                unsafe { out.set_len(out.len() + n) };
                Ok(bytes)
            }
        }
    };
}

decimal_native!(i32);
decimal_native!(i64);
decimal_native!(i128);
impl DecimalNative for [u8; 32] {}

impl private::Decimal for [u8; 32] {
    fn from_be_tail(b: &[u8]) -> Self {
        let b = &b[b.len().saturating_sub(32)..];
        let sign = if b.first().is_some_and(|&x| x & 0x80 != 0) {
            0xff
        } else {
            0
        };
        let mut bytes = [sign; 32];
        bytes[32 - b.len()..].copy_from_slice(b);
        bytes
    }

    fn decode_be(input: &[u8], n: usize, width: usize, out: &mut Vec<Self>) -> Result<usize> {
        decode_wide(input, n, width, out)
    }
}

impl DecimalNative for par1_ir::column::Int256 {}

impl private::Decimal for par1_ir::column::Int256 {
    #[inline]
    fn from_be_tail(b: &[u8]) -> Self {
        let bytes = <[u8; 32] as private::Decimal>::from_be_tail(b);
        let (high, low) = bytes.split_at(16);
        Self {
            low: u128::from_be_bytes(low.try_into().expect("16 bytes")),
            high: i128::from_be_bytes(high.try_into().expect("16 bytes")),
        }
    }

    fn decode_be(input: &[u8], n: usize, width: usize, out: &mut Vec<Self>) -> Result<usize> {
        decode_wide(input, n, width, out)
    }
}

/// Appends the `n` PLAIN `FIXED_LEN_BYTE_ARRAY` decimals of `width` bytes at
/// the front of `input`, big-endian two's complement, to `out` as `T`, and
/// returns the number of bytes consumed.
///
/// A decimal wider than `T` is accepted when its extra leading bytes only
/// repeat the sign, as for `decimal(10, 2)` in 17 bytes, and is an error
/// otherwise; a `width` of 0 is an error.
pub fn decode_decimal<T: DecimalNative>(
    input: &[u8],
    n: usize,
    width: usize,
    out: &mut Vec<T>,
) -> Result<usize> {
    T::decode_be(input, n, width, out)
}

/// The unit of the timestamps decoded from INT96.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Int96Unit {
    /// Seconds since the Unix epoch.
    Second,
    /// Milliseconds since the Unix epoch.
    Millisecond,
    /// Microseconds since the Unix epoch.
    Microsecond,
    /// Nanoseconds since the Unix epoch.
    Nanosecond,
}

/// The Julian day of 1970-01-01.
const JULIAN_DAY_OF_EPOCH: i64 = 2_440_588;

impl Int96Unit {
    /// Units per day, and nanoseconds per unit.
    const fn scale(self) -> (i64, i64) {
        match self {
            Self::Second => (86_400, 1_000_000_000),
            Self::Millisecond => (86_400_000, 1_000_000),
            Self::Microsecond => (86_400_000_000, 1_000),
            Self::Nanosecond => (86_400_000_000_000, 1),
        }
    }
}

/// The day and the nanoseconds of an INT96 timestamp, as arrow-rs reads them:
/// the nanoseconds are the first 8 bytes as an `i64`, the Julian day the last
/// 4 as an `i32`.
#[inline(always)]
fn int96_parts(b: [u8; 12]) -> (i64, i64) {
    let (nanos, day) = b.split_at(8);
    let nanos = i64::from_le_bytes(nanos.try_into().unwrap());
    let day = i32::from_le_bytes(day.try_into().unwrap());
    (day as i64 - JULIAN_DAY_OF_EPOCH, nanos)
}

/// Appends the `n` PLAIN INT96 timestamps at the front of `input` to `out` as
/// `i64`s in `unit` since the epoch, and returns the number of bytes
/// consumed.
///
/// The value is `(day - 2_440_588) * units_per_day + nanos / nanos_per_unit`
/// with wrapping multiplication and addition and a division truncated toward
/// zero, exactly as the arrow-rs reader computes it (`Int96::to_nanos` and
/// its siblings): a timestamp outside the range of `i64` in `unit` (for
/// nanoseconds, before 1677-09-21 or after 2262-04-11) wraps silently to a
/// wrong value, and nanoseconds of day outside `0..86_400 * 10^9`, negative
/// ones included, are added as they are.
pub fn decode_int96(input: &[u8], n: usize, unit: Int96Unit, out: &mut Vec<i64>) -> Result<usize> {
    macro_rules! by_unit {
        ($($u:ident)*) => {
            match unit {
                $(Int96Unit::$u => {
                    const S: (i64, i64) = Int96Unit::$u.scale();
                    decode_fixed_map::<12, i64>(input, n, out, |b| {
                        let (day, nanos) = int96_parts(b);
                        day.wrapping_mul(S.0).wrapping_add(nanos / S.1)
                    })
                })*
            }
        };
    }
    by_unit!(Second Millisecond Microsecond Nanosecond)
}

/// Appends the `n` PLAIN booleans from bit `bit_offset` of `input`, bit-packed
/// LSB first, to `out`, and returns the bit position after them,
/// `bit_offset + n`.
pub fn decode_bool(
    input: &[u8],
    bit_offset: usize,
    n: usize,
    out: &mut BitBuilder,
) -> Result<usize> {
    let end = bit_offset
        .checked_add(n)
        .filter(|&end| end.div_ceil(8) <= input.len())
        .ok_or_else(|| {
            ParquetError::eof_fmt(format_args!(
                "{n} PLAIN booleans from bit {bit_offset} of {} bytes",
                input.len()
            ))
        })?;
    out.try_reserve(n)?;
    out.append_packed_range(bit_offset..end, input);
    Ok(end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plain::encode;
    use crate::spread::tests::random_validity;
    use crate::test_sizes::{StdRng, or_miri, random_bytes};
    use rand::prelude::*;

    fn encoded<T: PlainValue>(values: &[T]) -> Vec<u8> {
        let mut page = Vec::new();
        encode(values, None, &mut page);
        page
    }

    fn check_round_trip<T>(seed: u64, value: impl Fn(&mut StdRng) -> T)
    where
        T: PlainValue + PartialEq + std::fmt::Debug,
    {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..or_miri(200, 8) {
            let n = rng.random_range(0..300);
            let values: Vec<T> = (0..n).map(|_| value(&mut rng)).collect();
            let mut page = vec![0xa5; rng.random_range(0..3)];
            let skip_front = page.len();
            page.extend(encoded(&values));
            let tail = rng.random_range(0..9);
            page.extend(std::iter::repeat_n(0x5a, tail));
            let input = &page[skip_front..];

            let mut out = vec![value(&mut rng)];
            let first = out[0];
            let split = rng.random_range(0..=n);
            let a = decode(input, split, &mut out).unwrap();
            let b = decode(&input[a..], n - split, &mut out).unwrap();
            assert_eq!(a + b, n * T::WIDTH);
            assert_eq!(out[0], first);
            assert_eq!(&out[1..], values);

            let mut mapped = Vec::new();
            decode_map(input, n, &mut mapped, |v: T| v).unwrap();
            assert_eq!(mapped, values);

            if n > 0 {
                let short = &input[..n * T::WIDTH - 1];
                let mut out = Vec::new();
                assert!(decode(short, n, &mut out).is_err());
                assert!(decode_map(short, n, &mut out, |v: T| v).is_err());
                assert!(out.is_empty());
            }
        }
    }

    #[test]
    fn round_trips() {
        check_round_trip(1, |r| r.random::<i32>());
        check_round_trip(2, |r| r.random::<u32>());
        check_round_trip(3, |r| r.random::<i64>());
        check_round_trip(4, |r| r.random::<u64>());
        check_round_trip(5, |r| (r.random::<f32>() - 0.5) * 1e30);
        check_round_trip(6, |r| (r.random::<f64>() - 0.5) * 1e300);
    }

    fn check_compacted<T>(values: impl Fn(usize) -> T)
    where
        T: PlainValue + arrow_buffer::ArrowNativeType,
        T::PlainBytes: std::fmt::Debug + Eq,
    {
        let offsets = or_miri(&[0, 1, 7, 63, 73][..], &[0, 7, 63][..]);
        let lens = or_miri(
            &[0, 1, 63, 64, 65, 5 * 64 + 31][..],
            &[0, 1, 64, 65, 2 * 64 + 17][..],
        );
        let counts = or_miri(&[0, 16, 17, 63, 64][..], &[0, 17, 64][..]);
        for &offset in offsets {
            for &len in lens {
                for (shift, &count) in counts.iter().enumerate() {
                    let mut select: Vec<_> = (0..len)
                        .map(|i| (i * 17 + shift) % 64 < [count, 64, 0, 17, 63][i / 64 % 5])
                        .collect();
                    select.splice(..0, std::iter::repeat_n(true, offset));
                    select.extend([true; 7]);
                    let mask = arrow_buffer::BooleanBuffer::from(select);
                    let chunks = BitChunks::new(mask.values(), offset, len);
                    let first = values(3);
                    let values: Vec<T> = (0..len).map(&values).collect();
                    let mut page = vec![0xA5];
                    page.extend(encoded(&values));
                    let want: Vec<_> = std::iter::once(first.plain_bytes())
                        .chain(
                            (0..len)
                                .filter(|&i| mask.value(offset + i))
                                .map(|i| values[i].plain_bytes()),
                        )
                        .collect();
                    for spare in [0, 64] {
                        let mut out = Vec::with_capacity(want.len() + spare);
                        out.push(first);
                        let capacity = out.capacity();
                        assert_eq!(
                            decode_compacted(&page[1..], &chunks, &mut out).unwrap(),
                            len * T::WIDTH
                        );
                        assert_eq!(out.capacity(), capacity);
                        assert_eq!(
                            out.into_iter().map(T::plain_bytes).collect::<Vec<_>>(),
                            want
                        );
                    }
                    if len != 0 {
                        assert!(
                            decode_compacted::<T>(&page[1..page.len() - 1], &chunks, &mut vec![])
                                .is_err()
                        );
                    }
                }
            }
        }
    }

    fn check_compacted_types() {
        check_compacted(|i| (i as i32).wrapping_mul(21341));
        check_compacted(|i| (i as u64).wrapping_mul(0x1234_5678_9ABC_DEF0));
        check_compacted(|i| {
            f32::from_bits([0, 1 << 31, 0x7F80_0001, 0xFFC0_0042, i as u32][i % 5])
        });
        check_compacted(|i| {
            f64::from_bits(
                [
                    0,
                    1 << 63,
                    0x7FF0_0000_0000_0001,
                    0xFFF8_0000_0000_0042,
                    i as u64,
                ][i % 5],
            )
        });
    }

    #[test]
    fn compacted_matches_scalar() {
        check_compacted_types();
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn compacted_portable_matches_scalar() {
        crate::compact::PORTABLE.set(true);
        check_compacted_types();
        crate::compact::PORTABLE.set(false);
    }

    #[test]
    fn floats_keep_bits() {
        let values = [f32::NAN, -0.0, f32::INFINITY, f32::from_bits(1)];
        let page = encoded(&values);
        let mut out = Vec::new();
        decode::<f32>(&page, 4, &mut out).unwrap();
        assert!(
            out.iter()
                .zip(&values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let mut bits = Vec::new();
        decode::<u32>(&page, 4, &mut bits).unwrap();
        assert_eq!(bits[1], 0x8000_0000);
    }

    #[test]
    fn casts() {
        let values = [
            0i32,
            -1,
            127,
            128,
            -129,
            255,
            256,
            65_535,
            i32::MIN,
            i32::MAX,
        ];
        let page = encoded(&values);
        macro_rules! check {
            ($t:ty, $f:expr) => {{
                let mut out: Vec<$t> = Vec::new();
                decode_map(&page, values.len(), &mut out, $f).unwrap();
                let want: Vec<$t> = values.iter().map(|&v| $f(v)).collect();
                assert_eq!(out, want);
            }};
        }
        check!(i8, |v: i32| v as i8);
        check!(u8, |v: i32| v as u8);
        check!(i16, |v: i32| v as i16);
        check!(u16, |v: i32| v as u16);
        check!(i64, |v: i32| v as i64 * 86_400_000);
        check!(i128, |v: i32| v as i128);
        check!(i256, |v: i32| i256::from_i128(v as i128));

        let mut out = Vec::new();
        decode::<u32>(&page, values.len(), &mut out).unwrap();
        assert_eq!(out[1], u32::MAX);
        let mut out = Vec::new();
        decode_map(&page, 3, &mut out, |v: i32| v as i8).unwrap();
        assert_eq!(out, [0, -1, 127]);
        assert_eq!(i32::MIN as i64 * 86_400_000, -185_542_587_187_200_000);

        let wide = [i64::MIN, -1, 0, i64::MAX];
        let page = encoded(&wide);
        let mut out = Vec::new();
        decode_map(&page, 4, &mut out, |v: i64| i256::from_i128(v as i128)).unwrap();
        assert_eq!(out[0], i256::from_i128(i64::MIN as i128));
        let mut out = Vec::new();
        decode::<u64>(&page, 4, &mut out).unwrap();
        assert_eq!(out[1], u64::MAX);
    }

    #[test]
    fn float16_bits() {
        let bits: Vec<u16> = vec![0x3c00, 0x7e00, 0x8000, 1];
        let page: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let mut out = Vec::new();
        assert_eq!(decode::<u16>(&page, 4, &mut out).unwrap(), 8);
        assert_eq!(out, bits);
    }

    #[test]
    fn spaced_matches_spread() {
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..or_miri(300, 12) {
            let n = rng.random_range(0..400);
            let (bits, shift, valid) = random_validity(&mut rng, n);
            let validity = BitSlice::try_new(&bits, shift, n).unwrap();
            let dense: Vec<i32> = (0..validity.valid_count()).map(|_| rng.random()).collect();
            let page = encoded(&dense);
            let mut out = vec![3i64];
            let used = decode_map_spaced(&page, &validity, &mut out, |v: i32| v as i64).unwrap();
            assert_eq!(used, page.len());
            let mut it = dense.iter();
            let want: Vec<i64> = valid
                .iter()
                .map(|&v| if v { *it.next().unwrap() as i64 } else { 0 })
                .collect();
            assert_eq!(&out[1..], want);

            let mut same = Vec::new();
            decode_spaced::<i32>(&page, &validity, &mut same).unwrap();
            assert!(same.iter().zip(&want).all(|(&a, &b)| a as i64 == b));

            if !dense.is_empty() {
                assert!(decode_spaced::<i32>(&page[1..], &validity, &mut same).is_err());
            }
        }
    }

    #[test]
    fn fixed_binary() {
        let mut rng = StdRng::seed_from_u64(8);
        for width in [0usize, 1, 3, 16, 33] {
            let n = rng.random_range(0..50);
            let page = random_bytes(&mut rng, n * width + 5);
            let mut out = vec![1u8];
            assert_eq!(
                decode_fixed_binary(&page, n, width, &mut out).unwrap(),
                n * width
            );
            assert_eq!(&out[1..], &page[..n * width]);
            if width > 0 {
                assert!(decode_fixed_binary(&page, n + 6, width, &mut out).is_err());
            }
        }
        // A huge count of empty values reads nothing and reserves nothing
        let mut out = Vec::new();
        assert_eq!(
            decode_fixed_binary(&[], usize::MAX, 0, &mut out).unwrap(),
            0
        );
        assert!(decode_fixed_binary(&[0; 8], usize::MAX / 2, 3, &mut out).is_err());
        assert!(decode::<i64>(&[0; 8], usize::MAX / 4, &mut Vec::new()).is_err());
    }

    #[test]
    fn intervals() {
        let mut page = Vec::new();
        for (m, d, ms) in [(1i32, 2i32, 3i32), (-1, i32::MAX, i32::MIN)] {
            page.extend(m.to_le_bytes());
            page.extend(d.to_le_bytes());
            page.extend(ms.to_le_bytes());
        }
        let mut months = Vec::new();
        decode_fixed_map(&page, 2, &mut months, |v: [u8; 12]| {
            i32::from_le_bytes(v[..4].try_into().unwrap())
        })
        .unwrap();
        assert_eq!(months, [1, -1]);
    }

    /// The big-endian two's complement bytes of `v` in `w` bytes, as the
    /// writer stores a decimal.
    fn be(v: i256, w: usize) -> Vec<u8> {
        v.to_be_bytes()[32 - w..].to_vec()
    }

    fn random_decimal(rng: &mut StdRng, w: usize) -> i256 {
        let bytes: [u8; 32] = rng.random();
        let v = i256::from_be_bytes(bytes);
        // Sign-extend from `w` bytes
        (v << (8 * (32 - w)) as u8) >> (8 * (32 - w)) as u8
    }

    #[test]
    fn decimals_of_every_width() {
        let mut rng = StdRng::seed_from_u64(9);
        for w in 1..=32 {
            let n = rng.random_range(0..or_miri(40, 12));
            let mut values: Vec<i256> = (0..n).map(|_| random_decimal(&mut rng, w)).collect();
            if n >= 2 {
                let top = i256::ONE << (8 * w - 1) as u8;
                values[0] = i256::ZERO.wrapping_sub(top);
                values[1] = top.wrapping_sub(i256::ONE);
            }
            let page: Vec<u8> = values.iter().flat_map(|&v| be(v, w)).collect();

            let mut wide = Vec::new();
            assert_eq!(
                decode_decimal::<[u8; 32]>(&page, n, w, &mut wide).unwrap(),
                n * w
            );
            assert!(
                wide.iter()
                    .copied()
                    .map(i256::from_be_bytes)
                    .eq(values.iter().copied())
            );

            // Values wider than the target fit if they only extend the sign
            let narrow = |out: &mut dyn FnMut() -> Result<Vec<i256>>, size: usize| {
                let shift = (8 * (32 - size)) as u8;
                let fits = values.iter().all(|&v| (v << shift) >> shift == v);
                match out() {
                    Ok(got) => {
                        assert!(fits);
                        assert_eq!(got, values);
                    }
                    Err(_) => assert!(!fits),
                }
            };
            narrow(
                &mut || {
                    let mut out = Vec::new();
                    decode_decimal::<i128>(&page, n, w, &mut out)?;
                    Ok(out.into_iter().map(i256::from_i128).collect())
                },
                16,
            );
            narrow(
                &mut || {
                    let mut out = Vec::new();
                    decode_decimal::<i64>(&page, n, w, &mut out)?;
                    Ok(out.into_iter().map(|v| i256::from_i128(v.into())).collect())
                },
                8,
            );
            narrow(
                &mut || {
                    let mut out = Vec::new();
                    decode_decimal::<i32>(&page, n, w, &mut out)?;
                    Ok(out.into_iter().map(|v| i256::from_i128(v.into())).collect())
                },
                4,
            );
            if n > 0 {
                assert!(decode_decimal::<[u8; 32]>(&page[1..], n, w, &mut wide).is_err());
            }
        }
        let mut out = Vec::new();
        assert!(decode_decimal::<i128>(&[0; 4], 1, 0, &mut out).is_err());
        let mut wide = Vec::new();
        decode_decimal::<[u8; 32]>(&[0xff; 40], 1, 33, &mut wide).unwrap();
        assert_eq!(wide, [[0xff; 32]]);
        assert!(decode_decimal::<[u8; 32]>(&[1; 40], 1, 33, &mut wide).is_err());
        assert_eq!(wide.len(), 1);
    }

    /// `decimal(10, 2)` in a `FIXED_LEN_BYTE_ARRAY(17)`, as some writers store
    /// it, into `i64` and `i32`.
    #[test]
    fn wide_fixed_decimals() {
        let values: [i64; 6] = [0, -1, 12_345_678_901, -99_999_999_999, i64::MIN, 1 << 40];
        let page: Vec<u8> = values
            .iter()
            .flat_map(|&v| be(i256::from_i128(v.into()), 17))
            .collect();
        let mut out = vec![7i64];
        assert_eq!(decode_decimal(&page, 6, 17, &mut out).unwrap(), 6 * 17);
        assert_eq!(out[1..], values);

        let small: [i32; 4] = [0, -1, i32::MAX, i32::MIN];
        let page: Vec<u8> = small
            .iter()
            .flat_map(|&v| be(i256::from_i128(v.into()), 17))
            .collect();
        let mut out = vec![7i32];
        decode_decimal(&page, 4, 17, &mut out).unwrap();
        assert_eq!(out[1..], small);

        // One value that does not fit leaves the output as it was
        let mut page = page;
        page.extend(be(i256::from_i128(i128::from(i32::MAX) + 1), 17));
        let mut out = vec![7i32];
        assert!(decode_decimal(&page, 5, 17, &mut out).is_err());
        assert_eq!(out, [7]);
    }

    /// The decoding contract: on every error the outputs are as they were, and no count
    /// panics.
    #[test]
    fn short_spaced_input_fails_for_unverified_and_verified_masks() {
        let input = 25i32.to_le_bytes();
        let unverified = BitSlice::try_new(&[0b11], 0, 2).unwrap();
        for mask in [unverified, unverified.verify()] {
            let mut out = vec![7i32];
            assert!(decode_spaced(&input, &mask, &mut out).is_err());
            assert!(decode_map_spaced(&input, &mask, &mut out, |v: i32| v).is_err());
            assert_eq!(out, [7]);
        }
    }

    #[test]
    fn errors_leave_outputs_unchanged() {
        let page = [0u8; 50];
        let validity_bits = [0xffu8; 16];
        let validity = BitSlice::try_new(&validity_bits, 0, 100).unwrap();
        for n in [26, 51, usize::MAX / 16, usize::MAX / 4, usize::MAX] {
            let mut a = vec![1i64];
            assert!(decode::<i64>(&page, n, &mut a).is_err());
            assert!(decode_map(&page, n, &mut a, |v: i64| v).is_err());
            assert!(decode_int96(&page, n, Int96Unit::Second, &mut a).is_err());
            assert_eq!(a, [1]);
            let mut b = vec![1u8];
            assert!(decode_fixed_binary(&page, n, 2, &mut b).is_err());
            assert_eq!(b, [1]);
            let mut c = vec![1i128];
            assert!(decode_decimal(&page, n, 3, &mut c).is_err());
            assert!(decode_decimal(&page, n, 17, &mut c).is_err());
            assert!(decode_fixed_map(&page, n, &mut c, |v: [u8; 5]| v[0].into()).is_err());
            assert_eq!(c, [1]);
            let mut bits = BitBuilder::new(0);
            bits.append(true);
            assert!(decode_bool(&page, 3, n.max(400), &mut bits).is_err());
            assert_eq!(bits.len(), 1);
        }
        let mut a = vec![1i64];
        assert!(decode_spaced::<i64>(&page, &validity, &mut a).is_err());
        assert!(decode_map_spaced(&page, &validity, &mut a, |v: i32| v.into()).is_err());
        assert_eq!(a, [1]);
        // Empty values take no bytes, however many
        let mut b = Vec::new();
        assert_eq!(decode_fixed_binary(&[], usize::MAX, 0, &mut b).unwrap(), 0);
    }

    /// The value arrow-rs computes for an INT96 timestamp.
    fn arrow_int96(b: [u8; 12], unit: Int96Unit) -> i64 {
        let data: Vec<u32> = b
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let day = data[2] as i32 as i64 - JULIAN_DAY_OF_EPOCH;
        let nanos = ((data[1] as i64) << 32) + data[0] as i64;
        match unit {
            Int96Unit::Second => day.wrapping_mul(86_400).wrapping_add(nanos / 1_000_000_000),
            Int96Unit::Millisecond => day.wrapping_mul(86_400_000).wrapping_add(nanos / 1_000_000),
            Int96Unit::Microsecond => day.wrapping_mul(86_400_000_000).wrapping_add(nanos / 1_000),
            Int96Unit::Nanosecond => day.wrapping_mul(86_400_000_000_000).wrapping_add(nanos),
        }
    }

    fn int96(day: i32, nanos: i64) -> [u8; 12] {
        let mut b = [0u8; 12];
        b[..8].copy_from_slice(&nanos.to_le_bytes());
        b[8..].copy_from_slice(&day.to_le_bytes());
        b
    }

    #[test]
    fn int96_matches_arrow() {
        let mut rng = StdRng::seed_from_u64(10);
        let units = [
            Int96Unit::Second,
            Int96Unit::Millisecond,
            Int96Unit::Microsecond,
            Int96Unit::Nanosecond,
        ];
        let mut values: Vec<[u8; 12]> = vec![
            int96(2_440_588, 0),
            int96(2_440_588, 86_399_999_999_999),
            int96(2_440_587, 1),
            int96(0, 0),
            int96(i32::MAX, i64::MAX),
            int96(i32::MIN, i64::MIN),
            int96(2_440_588, -1),
            // 2262-04-12, past the nanosecond range
            int96(2_440_588 + 106_752, 0),
        ];
        values.extend((0..200).map(|_| {
            if rng.random() {
                int96(
                    2_440_588 + rng.random_range(-200_000..200_000),
                    rng.random_range(0..86_400_000_000_000),
                )
            } else {
                rng.random()
            }
        }));
        let page = values.concat();
        for unit in units {
            let mut out = vec![5];
            assert_eq!(
                decode_int96(&page, values.len(), unit, &mut out).unwrap(),
                page.len()
            );
            let want: Vec<i64> = values.iter().map(|&b| arrow_int96(b, unit)).collect();
            assert_eq!(&out[1..], want);

            assert!(decode_int96(&page[..11], 1, unit, &mut out).is_err());
        }
        let mut out = Vec::new();
        decode_int96(
            &int96(2_440_589, 1_500),
            1,
            Int96Unit::Microsecond,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [86_400_000_001]);
    }

    #[test]
    fn booleans() {
        let mut rng = StdRng::seed_from_u64(11);
        for _ in 0..or_miri(500, 20) {
            let n = rng.random_range(0..300);
            let bools: Vec<bool> = (0..n).map(|_| rng.random()).collect();
            let lead = rng.random_range(0..20);
            let mut page = BitBuilder::new(lead + n);
            page.append_n(lead, true);
            page.append_slice(&bools);
            let page = page.as_slice().to_vec();

            let have = rng.random_range(0..20);
            let mut out = BitBuilder::new(0);
            out.append_n(have, true);
            let split = rng.random_range(0..=n);
            let mid = decode_bool(&page, lead, split, &mut out).unwrap();
            assert_eq!(mid, lead + split);
            assert_eq!(
                decode_bool(&page, mid, n - split, &mut out).unwrap(),
                lead + n
            );
            let got = out;
            assert_eq!(got.len(), have + n);
            assert!((0..have).all(|i| got.get_bit(i)));
            assert!((0..n).all(|i| got.get_bit(have + i) == bools[i]));

            let mut out = BitBuilder::new(0);
            let too_many = page.len() * 8 - lead + 1;
            assert!(decode_bool(&page, lead, too_many, &mut out).is_err());
            assert!(out.is_empty());
        }
        let mut out = BitBuilder::new(0);
        assert!(decode_bool(&[0], usize::MAX, 2, &mut out).is_err());
        assert!(decode_bool(&[0], 0, usize::MAX, &mut out).is_err());
    }

    #[test]
    fn truncation_at_every_prefix() {
        let values: Vec<i64> = (0..9).map(|i| i * 0x0101_0101_0101).collect();
        let page = encoded(&values);
        for cut in 0..page.len() {
            let n = cut / 8;
            let mut out = Vec::new();
            assert_eq!(decode::<i64>(&page[..cut], n, &mut out).unwrap(), n * 8);
            assert!(decode::<i64>(&page[..cut], n + 1, &mut out).is_err());
            assert!(decode_int96(&page[..cut], cut / 12 + 1, Int96Unit::Second, &mut out).is_err());
            assert!(decode_decimal::<i128>(&page[..cut], cut / 5 + 1, 5, &mut Vec::new()).is_err());
        }
    }

    #[test]
    fn simd_narrow_i32_dense_and_compacted_differential() {
        let mut rng = StdRng::seed_from_u64(0x1320_1608);
        let mut values: Vec<i32> = vec![
            i32::MIN,
            i32::MIN + 1,
            -65_537,
            -65_536,
            -32_769,
            -32_768,
            -257,
            -256,
            -129,
            -128,
            -1,
            0,
            1,
            127,
            128,
            255,
            256,
            32_767,
            32_768,
            65_535,
            65_536,
            i32::MAX - 1,
            i32::MAX,
        ];
        values.extend((0..260).map(|_| rng.random::<i32>()));

        // Test unaligned byte offsets 0..4 and boundary lengths 0..=260.
        for align_pad in 0..4 {
            let mut raw = vec![0xAAu8; align_pad];
            for &v in &values {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let input = &raw[align_pad..];

            for &n in &[
                0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 259,
            ] {
                let slice = &values[..n];

                let mut out_i16 = Vec::new();
                assert_eq!(decode_i32_to_i16(input, n, &mut out_i16).unwrap(), n * 4);
                let exp_i16: Vec<i16> = slice.iter().map(|&v| v as i16).collect();
                assert_eq!(out_i16, exp_i16, "i16 pad={align_pad} n={n}");

                let mut out_u16 = Vec::new();
                assert_eq!(decode_i32_to_u16(input, n, &mut out_u16).unwrap(), n * 4);
                let exp_u16: Vec<u16> = slice.iter().map(|&v| v as u16).collect();
                assert_eq!(out_u16, exp_u16, "u16 pad={align_pad} n={n}");

                let mut out_i8 = Vec::new();
                assert_eq!(decode_i32_to_i8(input, n, &mut out_i8).unwrap(), n * 4);
                let exp_i8: Vec<i8> = slice.iter().map(|&v| v as i8).collect();
                assert_eq!(out_i8, exp_i8, "i8 pad={align_pad} n={n}");

                let mut out_u8 = Vec::new();
                assert_eq!(decode_i32_to_u8(input, n, &mut out_u8).unwrap(), n * 4);
                let exp_u8: Vec<u8> = slice.iter().map(|&v| v as u8).collect();
                assert_eq!(out_u8, exp_u8, "u8 pad={align_pad} n={n}");

                // Compacted narrowing across empty, full, sparse, dense, and
                // unaligned bit offsets.
                let mut mask_bits = BitBuilder::new(n + 7);
                mask_bits.append_n(align_pad, true);
                let mut keep = Vec::with_capacity(n);
                for i in 0..n {
                    let b = match align_pad {
                        0 => false,
                        1 => true,
                        2 => i % 11 == 0,                 // sparse (<= 12 per word)
                        _ => (i % 3 != 0) ^ (i % 7 == 0), // dense mixed
                    };
                    keep.push(b);
                    mask_bits.append(b);
                }
                let chunks = BitChunks::new(mask_bits.as_slice(), align_pad, n);

                let mut c_i16 = Vec::new();
                assert_eq!(
                    decode_compacted_i32_to_i16(input, &chunks, &mut c_i16).unwrap(),
                    n * 4
                );
                let exp_c_i16: Vec<i16> = slice
                    .iter()
                    .zip(&keep)
                    .filter(|&(_, &k)| k)
                    .map(|(&v, _)| v as i16)
                    .collect();
                assert_eq!(c_i16, exp_c_i16);

                let mut c_u16 = Vec::new();
                assert_eq!(
                    decode_compacted_i32_to_u16(input, &chunks, &mut c_u16).unwrap(),
                    n * 4
                );
                let exp_c_u16: Vec<u16> = slice
                    .iter()
                    .zip(&keep)
                    .filter(|&(_, &k)| k)
                    .map(|(&v, _)| v as u16)
                    .collect();
                assert_eq!(c_u16, exp_c_u16);

                let mut c_i8 = Vec::new();
                assert_eq!(
                    decode_compacted_i32_to_i8(input, &chunks, &mut c_i8).unwrap(),
                    n * 4
                );
                let exp_c_i8: Vec<i8> = slice
                    .iter()
                    .zip(&keep)
                    .filter(|&(_, &k)| k)
                    .map(|(&v, _)| v as i8)
                    .collect();
                assert_eq!(c_i8, exp_c_i8);

                let mut c_u8 = Vec::new();
                assert_eq!(
                    decode_compacted_i32_to_u8(input, &chunks, &mut c_u8).unwrap(),
                    n * 4
                );
                let exp_c_u8: Vec<u8> = slice
                    .iter()
                    .zip(&keep)
                    .filter(|&(_, &k)| k)
                    .map(|(&v, _)| v as u8)
                    .collect();
                assert_eq!(c_u8, exp_c_u8);
            }
        }
    }
}
