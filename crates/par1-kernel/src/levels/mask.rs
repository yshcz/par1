//! SIMD comparison masks over 64-byte tiles of decoded definition or
//! repetition levels, used by [`super::nested`] assembly and row-boundary
//! scans.
//!
//! [`eq`], [`ge`], and [`le`] compare all 64 level bytes against a threshold
//! `v` and return a 64-bit little-endian bitmask where bit `i` is set iff
//! `levels[i]` satisfies the predicate. For final tiles shorter than 64
//! levels, [`pad`] copies the tail into a zero-padded `[u8; 64]` buffer paired
//! with a validity mask covering the populated lanes.

/// The bits of the 64 `levels` equal to `v`.
#[inline(always)]
pub fn eq(levels: &[u8; 64], v: u8) -> u64 {
    crate::simd::eq_u8_64(levels, v)
}

/// The bits of the 64 `levels` at or above `v`.
#[inline(always)]
pub fn ge(levels: &[u8; 64], v: u8) -> u64 {
    crate::simd::ge_u8_64(levels, v)
}

/// The bits of the 64 `levels` at or below `v`.
#[inline(always)]
pub fn le(levels: &[u8; 64], v: u8) -> u64 {
    match v.checked_add(1) {
        Some(above) => !ge(levels, above),
        None => u64::MAX,
    }
}

/// The bits of the 64 `levels` equal to `v`, dispatching to AVX2 when certified
/// by `tok`.
#[inline(always)]
pub(crate) fn eq_with<C: crate::dispatch::CpuToken>(_tok: C, levels: &[u8; 64], v: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if C::HAS_AVX2 {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] `C` is a sealed witness certifying `avx2` when `HAS_AVX2` is true.
        return unsafe { avx2::eq(levels, v) };
    }
    eq(levels, v)
}

/// The bits of the 64 `levels` at or above `v`, dispatching to AVX2 when
/// certified by `tok`.
#[inline(always)]
pub(crate) fn ge_with<C: crate::dispatch::CpuToken>(_tok: C, levels: &[u8; 64], v: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if C::HAS_AVX2 {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] `C` is a sealed witness certifying `avx2` when `HAS_AVX2` is true.
        return unsafe { avx2::ge(levels, v) };
    }
    ge(levels, v)
}

/// The bits of the 64 `levels` at or below `v`, dispatching to AVX2 when
/// certified by `tok`.
#[inline(always)]
pub(crate) fn le_with<C: crate::dispatch::CpuToken>(_tok: C, levels: &[u8; 64], v: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if C::HAS_AVX2 {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] `C` is a sealed witness certifying `avx2` when `HAS_AVX2` is true.
        return unsafe { avx2::le(levels, v) };
    }
    le(levels, v)
}

/// Pads `rest` (at most 64 levels) with trailing zeros and returns the padded
/// tile paired with a mask covering the populated positions.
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

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    /// The bits of the 64 `levels` equal to `v`, using 32-byte AVX2 comparisons.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) fn eq(levels: &[u8; 64], v: u8) -> u64 {
        crate::simd::x86::avx2_eq_u8_64(levels, v)
    }

    /// The bits of the 64 `levels` at or above `v`, using 32-byte AVX2
    /// comparisons.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) fn ge(levels: &[u8; 64], v: u8) -> u64 {
        crate::simd::x86::avx2_ge_u8_64(levels, v)
    }

    /// The bits of the 64 `levels` at or below `v`, using 32-byte AVX2
    /// comparisons.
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
    use rand::prelude::*;

    use super::*;
    use crate::test_sizes::{StdRng, or_miri};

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
            #[expect(unsafe_code, reason = "test invokes AVX2 mask helpers directly")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: [cpu-feature] AVX2 support verified above.
                assert_eq!(
                    unsafe { avx2::eq(&chunk, v) } & bits,
                    reference(&levels, |l| l == v)
                );
                // SAFETY: [cpu-feature] AVX2 support verified above.
                assert_eq!(
                    unsafe { avx2::ge(&chunk, v) } & bits,
                    reference(&levels, |l| l >= v)
                );
                // SAFETY: [cpu-feature] AVX2 support verified above.
                assert_eq!(
                    unsafe { avx2::le(&chunk, v) } & bits,
                    reference(&levels, |l| l <= v)
                );
            }
        }
    }
}
