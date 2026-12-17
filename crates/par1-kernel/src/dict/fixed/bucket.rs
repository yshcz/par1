//! Cache-line-aligned fixed-width hash buckets with SIMD lane lookup.

pub(super) const MIN_BITS: u32 = 4;

/// Keys plus one fit in a `u32` with at most `2^29` buckets of at most 8 slots, half used.
pub(super) const MAX_BITS: u32 = if usize::BITS >= 64 {
    29
} else {
    usize::BITS - 7
};

/// Validated power-of-two bucket slice indexed by the top `bits` of a 64-bit hash.
#[derive(Clone, Copy)]
pub(super) struct TableView<'a, B> {
    buckets: &'a [B],
    shift: u32,
}

impl<'a, B> TableView<'a, B> {
    /// Creates a view after verifying `buckets.len() == 1 << bits` for a valid shift.
    #[inline(always)]
    pub(super) fn new(buckets: &'a [B], bits: u32) -> Self {
        assert!((MIN_BITS..=MAX_BITS).contains(&bits) && buckets.len() == 1usize << bits);
        Self {
            buckets,
            shift: 64 - bits,
        }
    }

    /// Bucket addressed by the top bits of `hash`.
    #[inline(always)]
    pub(super) fn get(self, hash: u64) -> &'a B {
        let idx = (hash >> self.shift) as usize;
        // SAFETY: [invariant] `Self::new` verified `buckets.len() == 1 << (64 - shift)`
        // with `shift <= 64 - MIN_BITS`, so `hash >> shift < buckets.len()`.
        #[expect(unsafe_code)]
        unsafe {
            self.buckets.get_unchecked(idx)
        }
    }
}

/// One cache line of hash table slots, filled in lane order.
///
/// A slot holds a value and its key plus one; empty slots hold zeros. At most one
/// lane holds a given value and an empty lane's key is 0, so the largest key of the
/// lanes equal to a value is the value's key plus one if it is there, or else 0.
#[derive(Debug, Clone, Copy)]
#[repr(C, align(64))]
pub struct Bucket<V, const L: usize> {
    values: [V; L],
    keys: [u32; L],
}

/// The operations of a [`Bucket`] of values `K`.
pub trait Lanes<K>: Copy + Default + Send + std::fmt::Debug {
    /// Slots per bucket.
    const LANES: usize;

    /// The key of `v` plus one if it is in this bucket, or 0.
    fn find(&self, v: K) -> u32;

    /// Number of used slots.
    fn used(&self) -> usize;

    /// The value and key plus one of lane `l`.
    fn get(&self, l: usize) -> (K, u32);

    /// Sets lane `l` to `v` with key plus one `key`.
    fn set(&mut self, l: usize, v: K, key: u32);

    /// Empties the lane holding `v`, returning whether there was one.
    fn remove(&mut self, v: K) -> bool;
}

macro_rules! lanes {
    ($v:ty, $l:literal) => {
        impl Default for Bucket<$v, $l> {
            fn default() -> Self {
                Self {
                    values: [0; $l],
                    keys: [0; $l],
                }
            }
        }

        impl Bucket<$v, $l> {
            #[cfg(any(
                test,
                not(any(
                    all(target_arch = "aarch64", target_endian = "little"),
                    target_arch = "x86_64"
                ))
            ))]
            #[inline(always)]
            fn find_portable(&self, v: $v) -> u32 {
                (0..$l).fold(0, |a, l| {
                    a | (self.keys[l] & u32::from(self.values[l] == v).wrapping_neg())
                })
            }
        }

        impl Lanes<$v> for Bucket<$v, $l> {
            const LANES: usize = $l;

            #[inline(always)]
            fn find(&self, v: $v) -> u32 {
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                {
                    self.find_neon(v)
                }
                #[cfg(target_arch = "x86_64")]
                {
                    self.find_sse2(v)
                }
                #[cfg(not(any(
                    all(target_arch = "aarch64", target_endian = "little"),
                    target_arch = "x86_64"
                )))]
                {
                    self.find_portable(v)
                }
            }

            #[inline(always)]
            fn used(&self) -> usize {
                self.keys.iter().map(|&k| usize::from(k != 0)).sum()
            }

            #[inline(always)]
            fn get(&self, l: usize) -> ($v, u32) {
                (self.values[l], self.keys[l])
            }

            #[inline(always)]
            fn set(&mut self, l: usize, v: $v, key: u32) {
                self.values[l] = v;
                self.keys[l] = key;
            }

            fn remove(&mut self, v: $v) -> bool {
                for l in 0..$l {
                    if self.keys[l] != 0 && self.values[l] == v {
                        (self.values[l], self.keys[l]) = (0, 0);
                        return true;
                    }
                }
                false
            }
        }
    };
}

lanes!(u32, 8);
lanes!(u64, 4);

// Three 16-byte values and their keys fill one cache line.
impl Default for Bucket<u128, 3> {
    fn default() -> Self {
        Self {
            values: [0; 3],
            keys: [0; 3],
        }
    }
}

impl Bucket<u128, 3> {
    #[cfg(any(
        test,
        not(any(
            all(target_arch = "aarch64", target_endian = "little"),
            target_arch = "x86_64"
        ))
    ))]
    #[inline(always)]
    fn find_portable(&self, v: u128) -> u32 {
        (0..3).fold(0, |a, l| {
            a | (self.keys[l] & u32::from(self.values[l] == v).wrapping_neg())
        })
    }
}

impl Lanes<u128> for Bucket<u128, 3> {
    const LANES: usize = 3;

    #[inline(always)]
    fn find(&self, v: u128) -> u32 {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            self.find_neon(v)
        }
        #[cfg(target_arch = "x86_64")]
        {
            self.find_sse2(v)
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_endian = "little"),
            target_arch = "x86_64"
        )))]
        {
            self.find_portable(v)
        }
    }

    #[inline(always)]
    fn used(&self) -> usize {
        self.keys.iter().map(|&k| usize::from(k != 0)).sum()
    }

    #[inline(always)]
    fn get(&self, l: usize) -> (u128, u32) {
        (self.values[l], self.keys[l])
    }

    #[inline(always)]
    fn set(&mut self, l: usize, v: u128, key: u32) {
        self.values[l] = v;
        self.keys[l] = key;
    }

    fn remove(&mut self, v: u128) -> bool {
        for l in 0..3 {
            if self.keys[l] != 0 && self.values[l] == v {
                (self.values[l], self.keys[l]) = (0, 0);
                return true;
            }
        }

        false
    }
}

// Compiles the lane comparisons to fewer instructions than the portable code:
// 8-16% faster lookups in tables that fit in cache
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
fn load_u32x4(s: &[u32; 4]) -> std::arch::aarch64::uint32x4_t {
    use std::arch::aarch64::*;

    let lo = u64::from(s[0]) | (u64::from(s[1]) << 32);
    let hi = u64::from(s[2]) | (u64::from(s[3]) << 32);
    vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)))
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
fn load_u64x2(s: &[u64; 2]) -> std::arch::aarch64::uint64x2_t {
    use std::arch::aarch64::*;

    vcombine_u64(vcreate_u64(s[0]), vcreate_u64(s[1]))
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
fn load_u128_neon(v: u128) -> std::arch::aarch64::uint32x4_t {
    use std::arch::aarch64::*;

    vreinterpretq_u32_u64(vcombine_u64(
        vcreate_u64(v as u64),
        vcreate_u64((v >> 64) as u64),
    ))
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
fn find_u32x8_neon(values: &[u32; 8], keys: &[u32; 8], v: u32) -> u32 {
    use std::arch::aarch64::*;

    let v0 = load_u32x4(values[..4].try_into().unwrap());
    let v1 = load_u32x4(values[4..].try_into().unwrap());
    let k0 = load_u32x4(keys[..4].try_into().unwrap());
    let k1 = load_u32x4(keys[4..].try_into().unwrap());
    let d = vdupq_n_u32(v);
    let m0 = vandq_u32(vceqq_u32(v0, d), k0);
    let m1 = vandq_u32(vceqq_u32(v1, d), k1);
    vmaxvq_u32(vorrq_u32(m0, m1))
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
impl Bucket<u32, 8> {
    #[inline(always)]
    #[expect(unsafe_code)]
    fn find_neon(&self, v: u32) -> u32 {
        // SAFETY: [cpu-feature] NEON is part of the aarch64 baseline.
        unsafe { find_u32x8_neon(&self.values, &self.keys, v) }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
fn find_u64x4_neon(values: &[u64; 4], keys: &[u32; 4], v: u64) -> u32 {
    use std::arch::aarch64::*;

    let v0 = load_u64x2(values[..2].try_into().unwrap());
    let v1 = load_u64x2(values[2..].try_into().unwrap());
    let k = load_u32x4(keys);
    let d = vdupq_n_u64(v);
    // The low halves of the four 64-bit lane masks
    let m = vuzp1q_u32(
        vreinterpretq_u32_u64(vceqq_u64(v0, d)),
        vreinterpretq_u32_u64(vceqq_u64(v1, d)),
    );
    vmaxvq_u32(vandq_u32(m, k))
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
impl Bucket<u64, 4> {
    #[inline(always)]
    #[expect(unsafe_code)]
    fn find_neon(&self, v: u64) -> u32 {
        // SAFETY: [cpu-feature] NEON is part of the aarch64 baseline.
        unsafe { find_u64x4_neon(&self.values, &self.keys, v) }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
fn find_u32x8_sse2(bucket: &Bucket<u32, 8>, v: u32) -> u32 {
    use std::arch::x86_64::*;

    const {
        assert!(align_of::<Bucket<u32, 8>>() >= 16);
        assert!(std::mem::offset_of!(Bucket<u32, 8>, values) == 0);
        assert!(std::mem::offset_of!(Bucket<u32, 8>, keys) == 32);
    }
    // SAFETY: [invariant] `Bucket<u32, 8>` is `repr(C, align(64))` with `values` at
    // offset 0 and `keys` at offset 32, so all four 16-byte halves are 16-byte aligned.
    #[expect(unsafe_code)]
    let (v0, v1, k0, k1) = unsafe {
        (
            _mm_load_si128(bucket.values.as_ptr().cast()),
            _mm_load_si128(bucket.values[4..].as_ptr().cast()),
            _mm_load_si128(bucket.keys.as_ptr().cast()),
            _mm_load_si128(bucket.keys[4..].as_ptr().cast()),
        )
    };
    let d = _mm_set1_epi32(v.cast_signed());
    let m0 = _mm_and_si128(_mm_cmpeq_epi32(v0, d), k0);
    let m1 = _mm_and_si128(_mm_cmpeq_epi32(v1, d), k1);
    or_lanes(_mm_or_si128(m0, m1))
}

#[cfg(target_arch = "x86_64")]
impl Bucket<u32, 8> {
    #[inline(always)]
    #[expect(unsafe_code)]
    fn find_sse2(&self, v: u32) -> u32 {
        // SAFETY: [cpu-feature] SSE2 is part of the x86_64 baseline.
        unsafe { find_u32x8_sse2(self, v) }
    }
}

// SSE2 has no 64-bit compare: two 32-bit halves are equal when both are
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
fn find_u64x4_sse2(bucket: &Bucket<u64, 4>, v: u64) -> u32 {
    use std::arch::x86_64::*;

    const {
        assert!(align_of::<Bucket<u64, 4>>() >= 16);
        assert!(std::mem::offset_of!(Bucket<u64, 4>, values) == 0);
        assert!(std::mem::offset_of!(Bucket<u64, 4>, keys) == 32);
    }
    // SAFETY: [invariant] `Bucket<u64, 4>` is `repr(C, align(64))` with `values` at
    // offset 0 (32 bytes) and `keys` at offset 32 (16 bytes), all 16-byte aligned.
    #[expect(unsafe_code)]
    let (v0, v1, k) = unsafe {
        (
            _mm_load_si128(bucket.values.as_ptr().cast()),
            _mm_load_si128(bucket.values[2..].as_ptr().cast()),
            _mm_load_si128(bucket.keys.as_ptr().cast()),
        )
    };
    let d = _mm_set1_epi64x(v.cast_signed());
    let e0 = _mm_castsi128_ps(_mm_cmpeq_epi32(v0, d));
    let e1 = _mm_castsi128_ps(_mm_cmpeq_epi32(v1, d));
    // The low and the high halves of the four 64-bit lane masks
    let lo = _mm_shuffle_ps::<0b10_00_10_00>(e0, e1);
    let hi = _mm_shuffle_ps::<0b11_01_11_01>(e0, e1);
    let m = _mm_castps_si128(_mm_and_ps(lo, hi));
    or_lanes(_mm_and_si128(m, k))
}

#[cfg(target_arch = "x86_64")]
impl Bucket<u64, 4> {
    #[inline(always)]
    #[expect(unsafe_code)]
    fn find_sse2(&self, v: u64) -> u32 {
        // SAFETY: [cpu-feature] SSE2 is part of the x86_64 baseline.
        unsafe { find_u64x4_sse2(self, v) }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
fn find_u128x3_sse2(bucket: &Bucket<u128, 3>, v: u128) -> u32 {
    use std::arch::x86_64::*;

    const {
        assert!(align_of::<Bucket<u128, 3>>() >= 16);
        assert!(std::mem::offset_of!(Bucket<u128, 3>, values) == 0);
    }
    let keys = bucket.keys.map(u32::cast_signed);
    // SAFETY: [invariant] `Bucket<u128, 3>` is `repr(C, align(64))` with all three
    // 16-byte values aligned to 16 bytes from offset 0.
    #[expect(unsafe_code)]
    let (v0, v1, v2) = unsafe {
        (
            _mm_load_si128(bucket.values.as_ptr().cast()),
            _mm_load_si128(bucket.values[1..].as_ptr().cast()),
            _mm_load_si128(bucket.values[2..].as_ptr().cast()),
        )
    };
    let d = _mm_set_epi64x((v >> 64) as i64, v as i64);
    let e0 = _mm_cmpeq_epi32(v0, d);
    let e1 = _mm_cmpeq_epi32(v1, d);
    let e2 = _mm_cmpeq_epi32(v2, d);
    // Byte `4 * l + w` is all ones if word `w` of value `l` is equal, and the
    // four bytes of lane 3 are zero
    let packed = _mm_packs_epi16(
        _mm_packs_epi32(e0, e1),
        _mm_packs_epi32(e2, _mm_setzero_si128()),
    );
    let m = _mm_cmpeq_epi32(packed, _mm_set1_epi32(-1));
    or_lanes(_mm_and_si128(
        m,
        _mm_set_epi32(0, keys[2], keys[1], keys[0]),
    ))
}

#[cfg(target_arch = "x86_64")]
impl Bucket<u128, 3> {
    #[inline(always)]
    #[expect(unsafe_code)]
    fn find_sse2(&self, v: u128) -> u32 {
        // SAFETY: [cpu-feature] SSE2 is part of the x86_64 baseline.
        unsafe { find_u128x3_sse2(self, v) }
    }
}

/// The OR of the four 32-bit lanes of `x`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
fn or_lanes(x: std::arch::x86_64::__m128i) -> u32 {
    use std::arch::x86_64::*;

    let x = _mm_or_si128(x, _mm_shuffle_epi32::<0b01_00_11_10>(x));
    let x = _mm_or_si128(x, _mm_shuffle_epi32::<0b10_11_00_01>(x));
    _mm_cvtsi128_si32(x).cast_unsigned()
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
fn find_u128x3_neon(values: &[u128; 3], keys: &[u32; 3], v: u128) -> u32 {
    use std::arch::aarch64::*;

    let d = load_u128_neon(v);
    let v0 = load_u128_neon(values[0]);
    let v1 = load_u128_neon(values[1]);
    let v2 = load_u128_neon(values[2]);
    let e0 = vceqq_u32(v0, d);
    let e1 = vceqq_u32(v1, d);
    let e2 = vceqq_u32(v2, d);
    // Lane `l < 3` is all ones if all four words of value `l` are equal,
    // and lane 3 repeats lane 2
    #[cfg(not(miri))]
    let m = vpminq_u32(vpminq_u32(e0, e1), vpminq_u32(e2, e2));
    // Miri does not implement `vpminq_u32`
    #[cfg(miri)]
    let m = {
        let pmin = |x, y| min_masks_pairwise(x, y);
        pmin(pmin(e0, e1), pmin(e2, e2))
    };
    let k = load_u32x4(&[keys[0], keys[1], keys[2], keys[2]]);
    vmaxvq_u32(vandq_u32(m, k))
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
impl Bucket<u128, 3> {
    #[inline(always)]
    #[expect(unsafe_code)]
    fn find_neon(&self, v: u128) -> u32 {
        // SAFETY: [cpu-feature] NEON is part of the aarch64 baseline.
        unsafe { find_u128x3_neon(&self.values, &self.keys, v) }
    }
}

/// `vpminq_u32(a, b)` where every lane of `a` and `b` is 0 or all ones: the
/// stand-in for it under Miri, which does not implement it. The unzips pair the
/// lanes as `vpminq_u32` does, and the minimum of two such lanes is their AND.
#[cfg(all(target_arch = "aarch64", any(miri, test)))]
#[target_feature(enable = "neon")]
#[inline]
fn min_masks_pairwise(
    a: std::arch::aarch64::uint32x4_t,
    b: std::arch::aarch64::uint32x4_t,
) -> std::arch::aarch64::uint32x4_t {
    use std::arch::aarch64::{vandq_u32, vuzp1q_u32, vuzp2q_u32};

    vandq_u32(vuzp1q_u32(a, b), vuzp2q_u32(a, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::{StdRng, or_miri};
    use rand::prelude::*;

    /// The stand-in Miri runs for `vpminq_u32` agrees with it on every pair of
    /// vectors of 0 and all-ones lanes.
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[test]
    #[expect(unsafe_code)]
    fn min_masks_pairwise_matches_vpminq_u32() {
        use std::arch::aarch64::{uint32x4_t, vld1q_u32, vpminq_u32, vst1q_u32};

        let mask = |bits: u32| -> uint32x4_t {
            let lanes: [u32; 4] =
                std::array::from_fn(|l| if bits & (1 << l) != 0 { u32::MAX } else { 0 });
            // SAFETY: [local] `lanes` is four initialized `u32` values.
            unsafe { vld1q_u32(lanes.as_ptr()) }
        };
        let lanes = |x: uint32x4_t| {
            let mut lanes = [0u32; 4];
            // SAFETY: [local] `lanes` holds four writable `u32` slots.
            unsafe { vst1q_u32(lanes.as_mut_ptr(), x) };
            lanes
        };

        for bits in 0..1 << 8 {
            let (a, b) = (mask(bits & 0xf), mask(bits >> 4));
            // SAFETY: [cpu-feature] NEON is part of the aarch64 baseline.
            let (actual, native) = unsafe { (min_masks_pairwise(a, b), vpminq_u32(a, b)) };
            assert_eq!(lanes(actual), lanes(native), "{bits:08b}");
        }
    }

    #[test]
    fn find_matches_portable() {
        let mut rng = StdRng::seed_from_u64(3);
        for i in 0..or_miri(10_000, 27) {
            let mut b4 = Bucket::<u64, 4>::default();
            let mut b8 = Bucket::<u32, 8>::default();
            let pool: Vec<u64> = (0..6).map(|_| rng.random_range(0..4)).collect();

            // Under Miri every fill in turn
            for l in 0..or_miri(rng.random_range(0..=8), i % 9) {
                let v = pool[l % pool.len()] + l as u64 * 4;
                let key = rng.random_range(1..=u32::MAX);

                // 64-bit values that also differ only in their high half
                if l < 4 {
                    b4.set(l, v | (rng.random_range(0..2) << 32), key);
                }

                b8.set(l, v as u32, key);
            }

            for v in 0..40 {
                for high in [0, 1 << 32, 1 << 63] {
                    assert_eq!(b4.find(v | high), b4.find_portable(v | high));
                }
                assert_eq!(b8.find(v as u32), b8.find_portable(v as u32));
            }
        }
    }

    #[test]
    fn find_u128_matches_portable() {
        let mut rng = StdRng::seed_from_u64(4);
        // Values that differ in one 32-bit word, or in a single bit of one
        let word = |rng: &mut StdRng| [0, 1, u32::MAX, 1 << 31][rng.random_range(0..4)];
        let value =
            |rng: &mut StdRng| (0..4).fold(0u128, |v, w| v | (u128::from(word(rng)) << (32 * w)));

        for i in 0..or_miri(20_000, 40) {
            let mut b = Bucket::<u128, 3>::default();
            let pool: Vec<u128> = (0..4).map(|_| value(&mut rng)).collect();

            // A value is in at most one lane
            if (1..3).any(|i| pool[..i].contains(&pool[i])) {
                continue;
            }

            let used = or_miri(rng.random_range(0..=3), i % 4);
            for (l, &v) in pool.iter().enumerate().take(used) {
                let key = [1, u32::MAX, rng.random_range(1..=u32::MAX)][rng.random_range(0..3)];
                b.set(l, v, key);
            }

            for v in pool.iter().copied().chain([0, u128::MAX, value(&mut rng)]) {
                assert_eq!(b.find(v), b.find_portable(v), "{v:x} {b:x?}");
            }
        }
    }
}
