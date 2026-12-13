//! Masks of up to 64 levels: bit `i` set when level `i` compares with a value
//! as asked, the first level the lowest bit.
//!
//! On x86_64 a comparison of 16 levels at a time with SSE2 (`pcmpeqb`,
//! `pmaxub`) and `pmovmskb`, which the portable fold does not compile to;
//! elsewhere the fold, which does.

/// The bits of the 64 `levels` equal to `v`.
#[inline(always)]
pub fn eq(levels: &[u8; 64], v: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        sse2::eq(levels, v)
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    ))]
    {
        neon::eq(levels, v)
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
        fold(levels, |l| l == v)
    }
}

/// The bits of the 64 `levels` at or above `v`.
#[inline(always)]
pub fn ge(levels: &[u8; 64], v: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        sse2::ge(levels, v)
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    ))]
    {
        neon::ge(levels, v)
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
        fold(levels, |l| l >= v)
    }
}

/// The bits of the 64 `levels` at or below `v`.
#[inline(always)]
pub fn le(levels: &[u8; 64], v: u8) -> u64 {
    match v.checked_add(1) {
        Some(above) => !ge(levels, above),
        None => u64::MAX,
    }
}

/// The 64 levels of a chunk of fewer, `rest`, padded with zeros, and the
/// bits of its levels: masks of the padded chunk, cut to these bits, are
/// those of `rest`.
#[inline(always)]
pub fn pad(rest: &[u8]) -> ([u8; 64], u64) {
    let mut chunk = [0u8; 64];
    let n = rest.len().min(64);
    chunk[..n].copy_from_slice(&rest[..n]);
    let bits = match n {
        64 => u64::MAX,
        n => (1u64 << n) - 1,
    };
    (chunk, bits)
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
fn fold(levels: &[u8; 64], f: impl Fn(u8) -> bool) -> u64 {
    levels
        .iter()
        .enumerate()
        .fold(0u64, |w, (i, &l)| w | (u64::from(f(l)) << i))
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
    not(miri)
))]
mod neon {
    use std::arch::aarch64::{
        uint8x16_t, vandq_u8, vceqq_u8, vcgeq_u8, vdupq_n_u8, vgetq_lane_u64, vld1q_u8, vpaddq_u8,
        vreinterpretq_u64_u8,
    };

    const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    #[inline(always)]
    fn movemask(levels: &[u8; 64], f: impl Fn(uint8x16_t) -> uint8x16_t) -> u64 {
        // SAFETY: baseline NEON on little-endian aarch64; `levels` holds 64
        // bytes and `WEIGHTS` holds 16 bytes.
        unsafe {
            let p = levels.as_ptr();
            let w = vld1q_u8(WEIGHTS.as_ptr());
            let b0 = vandq_u8(f(vld1q_u8(p)), w);
            let b1 = vandq_u8(f(vld1q_u8(p.add(16))), w);
            let b2 = vandq_u8(f(vld1q_u8(p.add(32))), w);
            let b3 = vandq_u8(f(vld1q_u8(p.add(48))), w);
            let p01 = vpaddq_u8(b0, b1);
            let p23 = vpaddq_u8(b2, b3);
            let q = vpaddq_u8(p01, p23);
            let o = vpaddq_u8(q, q);
            vgetq_lane_u64::<0>(vreinterpretq_u64_u8(o))
        }
    }

    #[inline(always)]
    pub(super) fn eq(levels: &[u8; 64], v: u8) -> u64 {
        // SAFETY: baseline NEON on aarch64.
        let v = unsafe { vdupq_n_u8(v) };
        // SAFETY: as above.
        movemask(levels, |x| unsafe { vceqq_u8(x, v) })
    }

    #[inline(always)]
    pub(super) fn ge(levels: &[u8; 64], v: u8) -> u64 {
        // SAFETY: baseline NEON on aarch64.
        let v = unsafe { vdupq_n_u8(v) };
        // SAFETY: as above.
        movemask(levels, |x| unsafe { vcgeq_u8(x, v) })
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use std::arch::x86_64::{
        __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_max_epu8, _mm_movemask_epi8, _mm_set1_epi8,
    };

    /// The bytes of `f` of each 16 levels, as bits.
    #[inline(always)]
    fn movemask(levels: &[u8; 64], f: impl Fn(__m128i) -> __m128i) -> u64 {
        let mut m = 0u64;
        for (i, c) in levels.as_chunks::<16>().0.iter().enumerate() {
            // SAFETY: SSE2 is part of the x86_64 baseline; the 16 bytes read
            // are those of `c`
            let bits = unsafe { _mm_movemask_epi8(f(_mm_loadu_si128(c.as_ptr().cast()))) };
            m |= u64::from(bits as u16) << (16 * i);
        }
        m
    }

    #[inline(always)]
    pub(super) fn eq(levels: &[u8; 64], v: u8) -> u64 {
        // SAFETY: SSE2 is part of the x86_64 baseline
        let v = unsafe { _mm_set1_epi8(v as i8) };
        // SAFETY: as above
        movemask(levels, |x| unsafe { _mm_cmpeq_epi8(x, v) })
    }

    #[inline(always)]
    pub(super) fn ge(levels: &[u8; 64], v: u8) -> u64 {
        // SAFETY: SSE2 is part of the x86_64 baseline
        let v = unsafe { _mm_set1_epi8(v as i8) };
        // `max(x, v) == x` exactly when `x >= v`, unsigned
        // SAFETY: as above
        movemask(levels, |x| unsafe { _mm_cmpeq_epi8(_mm_max_epu8(x, v), x) })
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use std::arch::x86_64::{
        _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_max_epu8, _mm256_movemask_epi8,
        _mm256_set1_epi8,
    };

    /// The bits of the 64 `levels` equal to `v`, using 32-byte AVX2 comparisons.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) fn eq(levels: &[u8; 64], v: u8) -> u64 {
        let ptr = levels.as_ptr();
        let needle = _mm256_set1_epi8(v as i8);
        // SAFETY: `levels` is 64 bytes, so offsets 0 and 32 are valid for
        // unaligned 32-byte loads.
        let a = unsafe { _mm256_loadu_si256(ptr.cast()) };
        // SAFETY: as above.
        let b = unsafe { _mm256_loadu_si256(ptr.add(32).cast()) };
        let lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, needle)) as u32;
        let hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(b, needle)) as u32;
        u64::from(lo) | (u64::from(hi) << 32)
    }

    /// The bits of the 64 `levels` at or above `v`, using 32-byte AVX2 comparisons.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) fn ge(levels: &[u8; 64], v: u8) -> u64 {
        let ptr = levels.as_ptr();
        let needle = _mm256_set1_epi8(v as i8);
        // SAFETY: `levels` is 64 bytes, so offsets 0 and 32 are valid for
        // unaligned 32-byte loads.
        let a = unsafe { _mm256_loadu_si256(ptr.cast()) };
        // SAFETY: as above.
        let b = unsafe { _mm256_loadu_si256(ptr.add(32).cast()) };
        // `max(x, v) == x` exactly when `x >= v`, unsigned.
        let lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(a, needle), a)) as u32;
        let hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(b, needle), b)) as u32;
        u64::from(lo) | (u64::from(hi) << 32)
    }

    /// The bits of the 64 `levels` at or below `v`, using 32-byte AVX2 comparisons.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) fn le(levels: &[u8; 64], v: u8) -> u64 {
        match v.checked_add(1) {
            Some(above) => !ge(levels, above),
            None => u64::MAX,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::{StdRng, or_miri};
    use rand::prelude::*;

    fn reference(levels: &[u8], f: impl Fn(u8) -> bool) -> u64 {
        levels
            .iter()
            .enumerate()
            .fold(0, |w, (i, &l)| w | (u64::from(f(l)) << i))
    }

    #[test]
    fn masks_match_the_comparisons() {
        let mut rng = StdRng::seed_from_u64(5);
        for _ in 0..or_miri(2000, 50) {
            let top = [1u8, 3, 7, 255][rng.random_range(0..4)];
            let len = rng.random_range(0..=64);
            let levels: Vec<u8> = (0..len).map(|_| rng.random_range(0..=top)).collect();
            let v = match rng.random_range(0..4) {
                0 => 0,
                1 => 255,
                _ => rng.random_range(0..=top),
            };
            let (chunk, bits) = pad(&levels);
            assert_eq!(eq(&chunk, v) & bits, reference(&levels, |l| l == v));
            assert_eq!(ge(&chunk, v) & bits, reference(&levels, |l| l >= v));
            assert_eq!(le(&chunk, v) & bits, reference(&levels, |l| l <= v));
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 support verified above.
                assert_eq!(
                    unsafe { avx2::eq(&chunk, v) } & bits,
                    reference(&levels, |l| l == v)
                );
                // SAFETY: AVX2 support verified above.
                assert_eq!(
                    unsafe { avx2::ge(&chunk, v) } & bits,
                    reference(&levels, |l| l >= v)
                );
                // SAFETY: AVX2 support verified above.
                assert_eq!(
                    unsafe { avx2::le(&chunk, v) } & bits,
                    reference(&levels, |l| l <= v)
                );
            }
        }
    }
}
