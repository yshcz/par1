//! Shared 64-lane SIMD compare-to-`u64` bitmask tile helpers reused across
//! [`crate::compare`], [`crate::levels::mask`], and [`crate::bitops`].

/// Returns a 64-bit mask with bit `i` set where `data[i] == v`.
#[inline(always)]
pub(crate) fn eq_u8_64(data: &[u8; 64], v: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        x86::sse2_eq_u8_64(data, v)
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    ))]
    {
        neon::eq_u8_64(data, v)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little",
            not(miri)
        )
    )))]
    {
        fold_u8_64(data, |b| b == v)
    }
}

/// Returns a 64-bit mask with bit `i` set where `data[i] >= v`.
#[inline(always)]
pub(crate) fn ge_u8_64(data: &[u8; 64], v: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        x86::sse2_ge_u8_64(data, v)
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    ))]
    {
        neon::ge_u8_64(data, v)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little",
            not(miri)
        )
    )))]
    {
        fold_u8_64(data, |b| b >= v)
    }
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    )
)))]
#[inline(always)]
fn fold_u8_64(data: &[u8; 64], f: impl Fn(u8) -> bool) -> u64 {
    data.iter()
        .enumerate()
        .fold(0u64, |w, (i, &b)| w | (u64::from(f(b)) << i))
}

#[cfg(target_arch = "x86_64")]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "pointers are only passed to unaligned _mm_loadu_si128 / _mm256_loadu_si256"
)]
pub(crate) mod x86 {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_max_epu8, _mm_movemask_epi8,
        _mm_set1_epi8, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_max_epu8,
        _mm256_movemask_epi8, _mm256_set1_epi8,
    };

    /// Baseline SSE2 64-bit integer lane equality comparison.
    #[cfg(not(miri))]
    #[inline(always)]
    pub(crate) unsafe fn sse2_cmpeq_epi64(a: __m128i, b: __m128i) -> __m128i {
        use std::arch::x86_64::{_mm_and_si128, _mm_cmpeq_epi32, _mm_shuffle_epi32};
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe {
            let eq32 = _mm_cmpeq_epi32(a, b);
            _mm_and_si128(eq32, _mm_shuffle_epi32::<0xB1>(eq32))
        }
    }

    /// Baseline SSE2 signed 64-bit `a > b`; result is valid in 32-bit lanes 1
    /// and 3 (matching `_mm_movemask_pd`).
    #[cfg(not(miri))]
    #[inline(always)]
    pub(crate) unsafe fn sse2_cmpgt_epi64(a: __m128i, b: __m128i) -> __m128i {
        use std::arch::x86_64::{
            _mm_and_si128, _mm_cmpeq_epi32, _mm_cmpgt_epi32, _mm_or_si128, _mm_set1_epi32,
            _mm_shuffle_epi32, _mm_xor_si128,
        };
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe {
            let sign32 = _mm_set1_epi32(i32::MIN);
            let gt_hi = _mm_cmpgt_epi32(a, b);
            let eq_hi = _mm_cmpeq_epi32(a, b);
            let gt_lo = _mm_cmpgt_epi32(_mm_xor_si128(a, sign32), _mm_xor_si128(b, sign32));
            let gt_lo_in_hi = _mm_shuffle_epi32::<0xA0>(gt_lo);
            _mm_or_si128(gt_hi, _mm_and_si128(eq_hi, gt_lo_in_hi))
        }
    }

    /// Evaluates `f` across four unaligned 16-byte SSE2 loads from `data` and
    /// packs each byte lane's sign bit into a `u64`.
    #[inline(always)]
    pub(crate) fn sse2_movemask_u8_64(data: &[u8; 64], f: impl Fn(__m128i) -> __m128i) -> u64 {
        let ptr = data.as_ptr().cast::<__m128i>();
        // SAFETY: SSE2 is baseline on x86_64 and `data` has 64 readable bytes.
        unsafe {
            let m0 = u64::from(_mm_movemask_epi8(f(_mm_loadu_si128(ptr))) as u32);
            let m1 = u64::from(_mm_movemask_epi8(f(_mm_loadu_si128(ptr.add(1)))) as u32);
            let m2 = u64::from(_mm_movemask_epi8(f(_mm_loadu_si128(ptr.add(2)))) as u32);
            let m3 = u64::from(_mm_movemask_epi8(f(_mm_loadu_si128(ptr.add(3)))) as u32);
            m0 | (m1 << 16) | (m2 << 32) | (m3 << 48)
        }
    }

    #[inline(always)]
    pub(super) fn sse2_eq_u8_64(data: &[u8; 64], v: u8) -> u64 {
        // SAFETY: SSE2 is baseline on x86_64.
        let needle = unsafe { _mm_set1_epi8(v as i8) };
        // SAFETY: SSE2 is baseline on x86_64.
        sse2_movemask_u8_64(data, |x| unsafe { _mm_cmpeq_epi8(x, needle) })
    }

    #[inline(always)]
    pub(super) fn sse2_ge_u8_64(data: &[u8; 64], v: u8) -> u64 {
        // SAFETY: SSE2 is baseline on x86_64.
        let needle = unsafe { _mm_set1_epi8(v as i8) };
        // `max(x, v) == x` iff `x >= v`, unsigned.
        // SAFETY: SSE2 is baseline on x86_64.
        sse2_movemask_u8_64(data, |x| unsafe {
            _mm_cmpeq_epi8(_mm_max_epu8(x, needle), x)
        })
    }

    /// Returns a 64-bit mask where `data[i] == v` using 32-byte AVX2 loads.
    ///
    /// # Safety
    ///
    /// The caller must ensure `avx2` is enabled on the current CPU.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn avx2_eq_u8_64(data: &[u8; 64], v: u8) -> u64 {
        let ptr = data.as_ptr().cast::<__m256i>();
        let needle = _mm256_set1_epi8(v as i8);
        // SAFETY: `data` holds 64 readable bytes.
        let (a, b) = unsafe { (_mm256_loadu_si256(ptr), _mm256_loadu_si256(ptr.add(1))) };
        let lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, needle)) as u32;
        let hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(b, needle)) as u32;
        u64::from(lo) | (u64::from(hi) << 32)
    }

    /// Returns a 64-bit mask where `data[i] >= v` using 32-byte AVX2 loads.
    ///
    /// # Safety
    ///
    /// The caller must ensure `avx2` is enabled on the current CPU.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn avx2_ge_u8_64(data: &[u8; 64], v: u8) -> u64 {
        let ptr = data.as_ptr().cast::<__m256i>();
        let needle = _mm256_set1_epi8(v as i8);
        // SAFETY: `data` holds 64 readable bytes.
        let (a, b) = unsafe { (_mm256_loadu_si256(ptr), _mm256_loadu_si256(ptr.add(1))) };
        let lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(a, needle), a)) as u32;
        let hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(b, needle), b)) as u32;
        u64::from(lo) | (u64::from(hi) << 32)
    }

    /// Evaluates a vector lane predicate expression `$op` across a 64-element
    /// slice `$blk` and packs the 64 lane masks into a little-endian `u64`.
    #[cfg(not(miri))]
    macro_rules! x86_int_block {
        (sse2_8, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<std::arch::x86_64::__m128i>();
            let $x = std::arch::x86_64::_mm_loadu_si128(ptr);
            let m0 = std::arch::x86_64::_mm_movemask_epi8($op) as u32 as u64;
            let $x = std::arch::x86_64::_mm_loadu_si128(ptr.add(1));
            let m1 = std::arch::x86_64::_mm_movemask_epi8($op) as u32 as u64;
            let $x = std::arch::x86_64::_mm_loadu_si128(ptr.add(2));
            let m2 = std::arch::x86_64::_mm_movemask_epi8($op) as u32 as u64;
            let $x = std::arch::x86_64::_mm_loadu_si128(ptr.add(3));
            let m3 = std::arch::x86_64::_mm_movemask_epi8($op) as u32 as u64;
            m0 | (m1 << 16) | (m2 << 32) | (m3 << 48)
        }};
        (avx2_8, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<std::arch::x86_64::__m256i>();
            let $x = std::arch::x86_64::_mm256_loadu_si256(ptr);
            let m0 = std::arch::x86_64::_mm256_movemask_epi8($op) as u32 as u64;
            let $x = std::arch::x86_64::_mm256_loadu_si256(ptr.add(1));
            let m1 = std::arch::x86_64::_mm256_movemask_epi8($op) as u32 as u64;
            m0 | (m1 << 32)
        }};
        (sse2_16, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<std::arch::x86_64::__m128i>();
            let mut word = 0u64;
            for j in 0..4 {
                let $x = std::arch::x86_64::_mm_loadu_si128(ptr.add(2 * j));
                let a = $op;
                let $x = std::arch::x86_64::_mm_loadu_si128(ptr.add(2 * j + 1));
                let b = $op;
                let packed = std::arch::x86_64::_mm_packs_epi16(a, b);
                word |= (std::arch::x86_64::_mm_movemask_epi8(packed) as u32 as u64) << (j * 16);
            }
            word
        }};
        (avx2_16, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<std::arch::x86_64::__m256i>();
            let $x = std::arch::x86_64::_mm256_loadu_si256(ptr);
            let a0 = $op;
            let $x = std::arch::x86_64::_mm256_loadu_si256(ptr.add(1));
            let a1 = $op;
            let p0 = std::arch::x86_64::_mm256_permute4x64_epi64::<0xD8>(
                std::arch::x86_64::_mm256_packs_epi16(a0, a1),
            );
            let m0 = std::arch::x86_64::_mm256_movemask_epi8(p0) as u32 as u64;
            let $x = std::arch::x86_64::_mm256_loadu_si256(ptr.add(2));
            let b0 = $op;
            let $x = std::arch::x86_64::_mm256_loadu_si256(ptr.add(3));
            let b1 = $op;
            let p1 = std::arch::x86_64::_mm256_permute4x64_epi64::<0xD8>(
                std::arch::x86_64::_mm256_packs_epi16(b0, b1),
            );
            let m1 = std::arch::x86_64::_mm256_movemask_epi8(p1) as u32 as u64;
            m0 | (m1 << 32)
        }};
        (sse2_32, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<std::arch::x86_64::__m128i>();
            let mut word = 0u64;
            for j in 0..16 {
                let $x = std::arch::x86_64::_mm_loadu_si128(ptr.add(j));
                let bits =
                    std::arch::x86_64::_mm_movemask_ps(std::arch::x86_64::_mm_castsi128_ps($op))
                        as u32 as u64;
                word |= bits << (j * 4);
            }
            word
        }};
        (avx2_32, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<std::arch::x86_64::__m256i>();
            let mut word = 0u64;
            for j in 0..8 {
                let $x = std::arch::x86_64::_mm256_loadu_si256(ptr.add(j));
                let bits = std::arch::x86_64::_mm256_movemask_ps(
                    std::arch::x86_64::_mm256_castsi256_ps($op),
                ) as u32 as u64;
                word |= bits << (j * 8);
            }
            word
        }};
        (sse2_64, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<std::arch::x86_64::__m128i>();
            let mut word = 0u64;
            for j in 0..32 {
                let $x = std::arch::x86_64::_mm_loadu_si128(ptr.add(j));
                let bits =
                    std::arch::x86_64::_mm_movemask_pd(std::arch::x86_64::_mm_castsi128_pd($op))
                        as u32 as u64;
                word |= bits << (j * 2);
            }
            word
        }};
        (avx2_64, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<std::arch::x86_64::__m256i>();
            let mut word = 0u64;
            for j in 0..16 {
                let $x = std::arch::x86_64::_mm256_loadu_si256(ptr.add(j));
                let bits = std::arch::x86_64::_mm256_movemask_pd(
                    std::arch::x86_64::_mm256_castsi256_pd($op),
                ) as u32 as u64;
                word |= bits << (j * 4);
            }
            word
        }};
    }

    #[cfg(not(miri))]
    pub(crate) use x86_int_block;
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
pub(crate) mod neon {
    use std::arch::aarch64::{
        uint8x16_t, vandq_u8, vceqq_u8, vcgeq_u8, vdupq_n_u8, vgetq_lane_u64, vld1q_u8, vpaddq_u8,
        vreinterpretq_u64_u8,
    };

    static BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    /// Packs four NEON byte-mask vectors (`0x00`/`0xFF` per lane, 64 lanes
    /// total) into a little-endian `u64` bitmask.
    #[inline(always)]
    pub(crate) unsafe fn pack4_u8_to_u64(
        m0: uint8x16_t,
        m1: uint8x16_t,
        m2: uint8x16_t,
        m3: uint8x16_t,
    ) -> u64 {
        // SAFETY: `BIT_WEIGHTS` has 16 readable bytes; NEON is enabled by cfg.
        unsafe {
            let bits = vld1q_u8(BIT_WEIGHTS.as_ptr());
            let p0 = vandq_u8(m0, bits);
            let p1 = vandq_u8(m1, bits);
            let p2 = vandq_u8(m2, bits);
            let p3 = vandq_u8(m3, bits);
            let s01 = vpaddq_u8(p0, p1);
            let s23 = vpaddq_u8(p2, p3);
            let s0123 = vpaddq_u8(s01, s23);
            let packed = vpaddq_u8(s0123, s0123);
            vgetq_lane_u64::<0>(vreinterpretq_u64_u8(packed))
        }
    }

    #[cfg(target_endian = "little")]
    #[inline(always)]
    fn movemask_u8_64(data: &[u8; 64], f: impl Fn(uint8x16_t) -> uint8x16_t) -> u64 {
        let p = data.as_ptr();
        // SAFETY: `data` has 64 readable bytes; little-endian NEON is enabled.
        unsafe {
            pack4_u8_to_u64(
                f(vld1q_u8(p)),
                f(vld1q_u8(p.add(16))),
                f(vld1q_u8(p.add(32))),
                f(vld1q_u8(p.add(48))),
            )
        }
    }

    #[cfg(target_endian = "little")]
    #[inline(always)]
    pub(super) fn eq_u8_64(data: &[u8; 64], v: u8) -> u64 {
        // SAFETY: NEON is enabled by cfg.
        let needle = unsafe { vdupq_n_u8(v) };
        // SAFETY: NEON is enabled by cfg.
        movemask_u8_64(data, |x| unsafe { vceqq_u8(x, needle) })
    }

    #[cfg(target_endian = "little")]
    #[inline(always)]
    pub(super) fn ge_u8_64(data: &[u8; 64], v: u8) -> u64 {
        // SAFETY: NEON is enabled by cfg.
        let needle = unsafe { vdupq_n_u8(v) };
        // SAFETY: NEON is enabled by cfg.
        movemask_u8_64(data, |x| unsafe { vcgeq_u8(x, needle) })
    }
}
