//! Shared short-offset (`1..16`) overlapping pattern expansion helpers for
//! LZ77 decompressors (`SNAPPY` and `LZ4_RAW`).
//!
//! Uses a 64-byte-aligned 16-entry shuffle table with `vpshufb` inside
//! runtime-dispatched AVX2 paths and `vqtbl1q_u8` on `aarch64` NEON, falling
//! back to a division-free table-driven shift expansion on baseline `x86-64`
//! SSE2 and Miri.

use std::mem::MaybeUninit;
#[cfg(any(feature = "snap", not(target_arch = "aarch64"), miri, test))]
use std::ptr;

/// 64-byte-aligned per-offset shuffle indices expanding the 16 initialized
/// history bytes before `d` (`d[-16..0]`) into 64 repeating pattern bytes for
/// every short overlapping copy offset `1..16`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
#[repr(C, align(64))]
struct PatternTable([[u8; 64]; 16]);

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
const fn build_pattern_table() -> PatternTable {
    let mut table = [[0u8; 64]; 16];
    let mut offset = 1;
    while offset < 16 {
        let start = 16 - offset;
        let mut i = 0;
        while i < 64 {
            table[offset][i] = (start + (i % offset)) as u8;
            i += 1;
        }
        offset += 1;
    }
    PatternTable(table)
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
static PATTERN_TABLE: PatternTable = build_pattern_table();

/// Bit-shift counts (`8 * (16 % offset)` and `8 * (offset - (16 % offset))`)
/// for division-free 16-byte rotation in portable pattern expansion.
#[cfg(any(not(target_arch = "aarch64"), miri, test))]
const PATTERN_ROT_RIGHT_BITS: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut o = 1;
    while o < 16 {
        t[o] = (8 * (16 % o)) as u8;
        o += 1;
    }
    t
};

#[cfg(any(not(target_arch = "aarch64"), miri, test))]
const PATTERN_ROT_LEFT_BITS: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut o = 1;
    while o < 16 {
        t[o] = (8 * (o - (16 % o))) as u8;
        o += 1;
    }
    t
};

/// Largest multiple of `offset` at most 32, for every `offset` in `1..16`.
///
/// Every entry for `offset in 1..16` lies in `22..=32` (`>= 16`), so after
/// seeding 32 bytes with [`pattern32`], an extended LZ4 match can step by
/// non-overlapping 16-byte copies from `written - period`.
#[cfg(feature = "lz4")]
pub(super) const PATTERN_PERIOD_32: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut o = 1;
    while o < 16 {
        t[o] = ((32 / o) * o) as u8;
        o += 1;
    }
    t
};

/// Expands the last `offset` bytes (`1..16`) of the 16-byte little-endian
/// `history` window into 16 repeating bytes without runtime checked shifts.
#[cfg(any(not(target_arch = "aarch64"), miri, test))]
#[inline(always)]
fn expand_period16(history: u128, offset: usize) -> u128 {
    let mut pattern = history >> (8 * (16 - offset));
    pattern |= pattern << (8 * offset);
    if offset < 8 {
        pattern |= pattern << (16 * offset);
        if offset < 4 {
            pattern |= pattern << (32 * offset);
            if offset < 2 {
                pattern |= pattern << 64;
            }
        }
    }
    pattern
}

/// Writes 64 bytes at `d` that repeat the `offset` bytes before it (portable,
/// division-free fallback for baseline SSE2 x86_64 and non-SIMD targets).
///
/// # Safety
///
/// `offset` is in `1..64`; the `max(offset, 16)` bytes before `d` are
/// initialized, and `d` has 64 bytes valid for writing.
#[cfg(all(feature = "snap", any(not(target_arch = "aarch64"), miri, test)))]
#[inline(never)]
pub(super) unsafe fn pattern64_portable(d: *mut MaybeUninit<u8>, offset: usize) {
    if offset >= 16 {
        for k in 0..4 {
            // SAFETY: each move reads 16 bytes ending at or before the 16 it writes.
            unsafe { ptr::copy(d.cast_const().add(16 * k).sub(offset), d.add(16 * k), 16) };
        }
        return;
    }

    // SAFETY: the 16 bytes before `d` are initialized.
    let history =
        u128::from_le(unsafe { ptr::read_unaligned(d.cast_const().sub(16).cast::<u128>()) });
    let mut pattern = expand_period16(history, offset);
    let r_bits = u32::from(PATTERN_ROT_RIGHT_BITS[offset]);
    let l_bits = u32::from(PATTERN_ROT_LEFT_BITS[offset]);
    for k in 0..4 {
        // SAFETY: the 64 bytes from `d` are valid for writing.
        unsafe { ptr::write_unaligned(d.add(16 * k).cast::<u128>(), pattern.to_le()) };
        pattern = (pattern >> r_bits) | (pattern << l_bits);
    }
}

/// AVX2 table-shuffle implementation of `pattern64`.
///
/// # Safety
///
/// The CPU must support AVX2, `offset` is in `1..64`, the `max(offset, 16)`
/// bytes before `d` are initialized, and `d` has 64 bytes valid for writing.
#[cfg(all(feature = "snap", target_arch = "x86_64", not(miri)))]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn pattern64_avx2(d: *mut MaybeUninit<u8>, offset: usize) {
    if offset >= 16 {
        for k in 0..4 {
            // SAFETY: each move reads 16 bytes ending at or before the 16 it writes.
            unsafe { ptr::copy(d.cast_const().add(16 * k).sub(offset), d.add(16 * k), 16) };
        }
        return;
    }

    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_broadcastsi128_si256, _mm256_load_si256,
        _mm256_shuffle_epi8, _mm256_storeu_si256,
    };

    // SAFETY: `offset < 16`, the 16 bytes before `d` are initialized,
    // `PATTERN_TABLE.0[offset]` is 64-byte aligned and 64 bytes long, and `d`
    // has 64 bytes valid for writing.
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "PATTERN_TABLE is 64-byte aligned; _mm_loadu_si128 and _mm256_storeu_si256 permit unaligned addresses"
    )]
    unsafe {
        let h128 = _mm_loadu_si128(d.cast_const().sub(16).cast::<__m128i>());
        let h256 = _mm256_broadcastsi128_si256(h128);
        let mask_ptr = PATTERN_TABLE.0[offset].as_ptr().cast::<__m256i>();
        let m01 = _mm256_load_si256(mask_ptr);
        let m23 = _mm256_load_si256(mask_ptr.add(1));
        let out01 = _mm256_shuffle_epi8(h256, m01);
        let out23 = _mm256_shuffle_epi8(h256, m23);
        _mm256_storeu_si256(d.cast::<__m256i>(), out01);
        _mm256_storeu_si256(d.add(32).cast::<__m256i>(), out23);
    }
}

/// NEON table-lookup implementation of `pattern64`.
///
/// # Safety
///
/// `offset` is in `1..64`, the `max(offset, 16)` bytes before `d` are
/// initialized, and `d` has 64 bytes valid for writing.
#[cfg(all(feature = "snap", target_arch = "aarch64", not(miri)))]
#[inline(never)]
pub(super) unsafe fn pattern64_neon(d: *mut MaybeUninit<u8>, offset: usize) {
    if offset >= 16 {
        for k in 0..4 {
            // SAFETY: each move reads 16 bytes ending at or before the 16 it writes.
            unsafe { ptr::copy(d.cast_const().add(16 * k).sub(offset), d.add(16 * k), 16) };
        }
        return;
    }

    use std::arch::aarch64::{vld1q_u8, vqtbl1q_u8, vst1q_u8};

    // SAFETY: `offset < 16`, the 16 bytes before `d` are initialized,
    // `PATTERN_TABLE.0[offset]` holds 64 indices in `0..16`, and `d` has 64
    // bytes valid for writing. NEON is baseline on aarch64.
    unsafe {
        let h = vld1q_u8(d.cast_const().sub(16).cast::<u8>());
        let mask_ptr = PATTERN_TABLE.0[offset].as_ptr();
        let m0 = vld1q_u8(mask_ptr);
        let m1 = vld1q_u8(mask_ptr.add(16));
        let m2 = vld1q_u8(mask_ptr.add(32));
        let m3 = vld1q_u8(mask_ptr.add(48));
        vst1q_u8(d.cast::<u8>(), vqtbl1q_u8(h, m0));
        vst1q_u8(d.add(16).cast::<u8>(), vqtbl1q_u8(h, m1));
        vst1q_u8(d.add(32).cast::<u8>(), vqtbl1q_u8(h, m2));
        vst1q_u8(d.add(48).cast::<u8>(), vqtbl1q_u8(h, m3));
    }
}

/// Dispatches 64-byte pattern expansion for `offset` in `1..64`.
///
/// # Safety
///
/// Same preconditions as [`pattern64_portable`], plus AVX2 CPU support when
/// `AVX2` is true on `x86_64`.
#[cfg(feature = "snap")]
#[inline(always)]
pub(super) unsafe fn pattern64<const AVX2: bool>(d: *mut MaybeUninit<u8>, offset: usize) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if AVX2 {
        // SAFETY: `AVX2` is only true inside AVX2-targeted callers; caller
        // guarantees `pattern64` preconditions.
        unsafe { pattern64_avx2(d, offset) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        let _ = AVX2;
        // SAFETY: NEON is baseline on aarch64; caller guarantees preconditions.
        unsafe { pattern64_neon(d, offset) };
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        let _ = AVX2;
        // SAFETY: caller guarantees preconditions.
        unsafe { pattern64_portable(d, offset) };
    }
}

/// Writes 32 bytes at `d` that repeat the `offset` bytes (`1..16`) before it
/// (portable, division-free fallback for baseline SSE2 x86_64 and Miri).
///
/// # Safety
///
/// `offset` is in `1..16`; the 16 bytes before `d` are initialized, and `d`
/// has 32 bytes valid for writing.
#[cfg(all(feature = "lz4", any(not(target_arch = "aarch64"), miri, test)))]
#[inline(never)]
pub(super) unsafe fn pattern32_portable(d: *mut MaybeUninit<u8>, offset: usize) {
    debug_assert!((1..16).contains(&offset));
    // SAFETY: the 16 bytes before `d` are initialized.
    let history =
        u128::from_le(unsafe { ptr::read_unaligned(d.cast_const().sub(16).cast::<u128>()) });
    let pattern0 = expand_period16(history, offset);
    let r_bits = u32::from(PATTERN_ROT_RIGHT_BITS[offset]);
    let l_bits = u32::from(PATTERN_ROT_LEFT_BITS[offset]);
    let pattern1 = (pattern0 >> r_bits) | (pattern0 << l_bits);
    // SAFETY: the 32 bytes from `d` are valid for writing.
    unsafe {
        ptr::write_unaligned(d.cast::<u128>(), pattern0.to_le());
        ptr::write_unaligned(d.add(16).cast::<u128>(), pattern1.to_le());
    }
}

/// AVX2 table-shuffle implementation of 32-byte short-offset (`1..16`) pattern
/// expansion.
///
/// # Safety
///
/// The CPU must support AVX2, `offset` is in `1..16`, the 16 bytes before `d`
/// are initialized, and `d` has 32 bytes valid for writing.
#[cfg(all(feature = "lz4", target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn pattern32_avx2(d: *mut MaybeUninit<u8>, offset: usize) {
    debug_assert!((1..16).contains(&offset));
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_broadcastsi128_si256, _mm256_load_si256,
        _mm256_shuffle_epi8, _mm256_storeu_si256,
    };

    // SAFETY: `offset < 16`, the 16 bytes before `d` are initialized,
    // `PATTERN_TABLE.0[offset]` is 64-byte aligned, and `d` has 32 bytes valid
    // for writing.
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "PATTERN_TABLE is 64-byte aligned; _mm_loadu_si128 and _mm256_storeu_si256 permit unaligned addresses"
    )]
    unsafe {
        let h128 = _mm_loadu_si128(d.cast_const().sub(16).cast::<__m128i>());
        let h256 = _mm256_broadcastsi128_si256(h128);
        let m01 = _mm256_load_si256(PATTERN_TABLE.0[offset].as_ptr().cast::<__m256i>());
        let out01 = _mm256_shuffle_epi8(h256, m01);
        _mm256_storeu_si256(d.cast::<__m256i>(), out01);
    }
}

/// NEON table-lookup implementation of 32-byte short-offset (`1..16`) pattern
/// expansion.
///
/// # Safety
///
/// `offset` is in `1..16`, the 16 bytes before `d` are initialized, and `d`
/// has 32 bytes valid for writing.
#[cfg(all(feature = "lz4", target_arch = "aarch64", not(miri)))]
#[inline(always)]
pub(super) unsafe fn pattern32_neon(d: *mut MaybeUninit<u8>, offset: usize) {
    debug_assert!((1..16).contains(&offset));
    use std::arch::aarch64::{vld1q_u8, vqtbl1q_u8, vst1q_u8};

    // SAFETY: `offset < 16`, the 16 bytes before `d` are initialized,
    // `PATTERN_TABLE.0[offset]` holds indices in `0..16`, and `d` has 32 bytes
    // valid for writing. NEON is baseline on aarch64.
    unsafe {
        let h = vld1q_u8(d.cast_const().sub(16).cast::<u8>());
        let mask_ptr = PATTERN_TABLE.0[offset].as_ptr();
        let m0 = vld1q_u8(mask_ptr);
        let m1 = vld1q_u8(mask_ptr.add(16));
        vst1q_u8(d.cast::<u8>(), vqtbl1q_u8(h, m0));
        vst1q_u8(d.add(16).cast::<u8>(), vqtbl1q_u8(h, m1));
    }
}

/// Dispatches 32-byte pattern expansion for `offset` in `1..16`.
///
/// # Safety
///
/// `offset` is in `1..16`, the 16 bytes before `d` are initialized, `d` has 32
/// bytes valid for writing, and AVX2 is supported when `AVX2` is true on
/// `x86_64`.
#[cfg(feature = "lz4")]
#[inline(always)]
pub(super) unsafe fn pattern32<const AVX2: bool>(d: *mut MaybeUninit<u8>, offset: usize) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if AVX2 {
        // SAFETY: `AVX2` is only true inside AVX2-targeted callers; caller
        // guarantees `pattern32` preconditions.
        unsafe { pattern32_avx2(d, offset) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        let _ = AVX2;
        // SAFETY: NEON is baseline on aarch64; caller guarantees preconditions.
        unsafe { pattern32_neon(d, offset) };
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        let _ = AVX2;
        // SAFETY: caller guarantees preconditions.
        unsafe { pattern32_portable(d, offset) };
    }
}
