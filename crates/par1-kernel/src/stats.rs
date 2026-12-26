//! Statistics kernels for tracking column and page min/max bounds.
//!
//! - [`fold_min_max`] computes `(min, max)` over a fixed-width slice through a
//!   key projection, dispatching once per call to AVX2 on `x86_64` where
//!   baseline SSE2 lacks 64-bit integer comparisons and 32-bit min/max.
//! - [`Extremes`], [`MinMax`], and [`prefix_key`] track running byte-string
//!   minima and maxima by comparing 8-byte big-endian prefix keys first and
//!   skipping the shared prefix between the current minimum and maximum before
//!   falling back to full byte comparisons on ties.

use crate::dispatch::{CpuToken, KernelRunner};

/// Returns the `(min, max)` of `key(v)` over `values` folded from `(highest,
/// lowest)`, dispatching once per call to AVX2 on `x86_64` where baseline lacks
/// 64-bit compares and 32-bit min/max.
#[inline(always)]
pub fn fold_min_max<T: Copy, K: Copy + Ord>(
    values: &[T],
    key: impl Fn(T) -> K,
    lowest: K,
    highest: K,
) -> (K, K) {
    struct Runner<'a, T, F, K> {
        values: &'a [T],
        key: F,
        lowest: K,
        highest: K,
    }
    impl<T: Copy, F: Fn(T) -> K, K: Copy + Ord> KernelRunner for Runner<'_, T, F, K> {
        type Output = (K, K);

        #[inline(always)]
        fn run<C: CpuToken>(self, _token: C) -> (K, K) {
            self.values
                .iter()
                .fold((self.highest, self.lowest), |(min, max), v| {
                    let k = (self.key)(*v);
                    (min.min(k), max.max(k))
                })
        }
    }
    crate::dispatch_tiers!(
        Runner {
            values,
            key,
            lowest,
            highest,
        };
        Avx2Popcnt,
        Baseline
    )
}

/// The ranges of the smallest and the largest of some values in their data buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinMax {
    /// `(start, end)` byte range of the smallest value.
    pub min: (usize, usize),
    /// `(start, end)` byte range of the largest value.
    pub max: (usize, usize),
}

/// The first 8 bytes of `value` as a big-endian integer, zero-padded, so that
/// comparing keys orders values like comparing their bytes, up to ties.
#[inline(always)]
pub fn prefix_key(value: &[u8]) -> u64 {
    match value.first_chunk::<8>() {
        Some(w) => u64::from_be_bytes(*w),
        None => padded_key(value),
    }
}

/// [`prefix_key`] of a value of fewer than 8 bytes.
#[inline(always)]
fn padded_key(value: &[u8]) -> u64 {
    // A loop rather than a copy, which would call `memcpy`
    value
        .iter()
        .take(8)
        .enumerate()
        .fold(0, |k, (i, &b)| k | (u64::from(b) << (56 - 8 * i)))
}

/// [`prefix_key`] of a value of `len` bytes whose first 8 bytes, as far as they exist,
/// are the low bytes of the little-endian `head`.
#[inline(always)]
pub(crate) fn prefix_of_head(head: u64, len: usize) -> u64 {
    let key = head.swap_bytes();

    if len >= 8 {
        key
    } else {
        // `len < 8`, so the shift is below 64
        key & !(u64::MAX >> (8 * len))
    }
}

/// Running min and max of byte strings.
///
/// A value is compared by its [`prefix_key`] with those of `min` and `max`, which
/// decides unless it ties with one of them. Ties are compared from `depth`, a multiple
/// of 8 up to which `min` and `max` agree, so that a common prefix is not compared
/// twice: a value that starts with that prefix is compared by its [`prefix_key`] from
/// `depth` with the keys there of `min` and `max`, and in full only on ties; a value
/// that does not is a new min or max. As the common prefix of the min and max only
/// shortens, `depth` stays within 8 bytes of it.
#[derive(Debug, Clone, Copy)]
pub struct Extremes<'a> {
    /// Smallest byte string seen so far.
    min: &'a [u8],
    /// Largest byte string seen so far.
    max: &'a [u8],
    /// [`prefix_key`]s of `min` and `max`.
    min_head: u64,
    max_head: u64,
    depth: usize,
    /// [`prefix_key`]s of `min` and `max` from `depth`.
    min_key: u64,
    max_key: u64,
}

impl<'a> Extremes<'a> {
    /// Smallest byte string seen so far.
    #[inline(always)]
    #[must_use]
    pub const fn min(&self) -> &'a [u8] {
        self.min
    }

    /// Largest byte string seen so far.
    #[inline(always)]
    #[must_use]
    pub const fn max(&self) -> &'a [u8] {
        self.max
    }

    /// Initializes min and max tracking with the first observed `value`.
    pub fn new(value: &'a [u8]) -> Self {
        let mut e = Self {
            min: value,
            max: value,
            min_head: 0,
            max_head: 0,
            depth: 0,
            min_key: 0,
            max_key: 0,
        };

        e.rebase();
        e
    }

    /// Adds `value`.
    #[inline(always)]
    pub fn push(&mut self, value: &'a [u8]) {
        self.push_with_head(value, prefix_key(value));
    }

    /// Adds `value`, whose [`prefix_key`] is `head`.
    #[inline(always)]
    pub fn push_with_head(&mut self, value: &'a [u8], head: u64) {
        if !self.inside(head) {
            self.push_edge(value, head, value);
        }
    }

    /// The [`prefix_key`]s of `min` and `max`.
    #[inline(always)]
    pub fn heads(&self) -> (u64, u64) {
        (self.min_head, self.max_head)
    }

    /// Cached common-prefix boundary `(depth, min, min_head, min_key, max_key)`.
    #[inline(always)]
    pub(crate) fn depth_state(&self) -> (usize, &'a [u8], u64, u64, u64) {
        (
            self.depth,
            self.min,
            self.min_head,
            self.min_key,
            self.max_key,
        )
    }

    /// Replaces `max` with `value` (caller guarantees `value >= self.max`) and refreshes
    /// the cached prefix depth and keys.
    #[inline(always)]
    pub(crate) fn advance_max(&mut self, value: &'a [u8]) {
        debug_assert!(value >= self.max);
        self.max = value;
        self.rebase();
    }

    /// Whether a value with [`prefix_key`] `head` lies strictly between `min` and `max`
    /// by that key alone, so that it changes neither.
    #[inline(always)]
    fn inside(&self, head: u64) -> bool {
        head > self.min_head && head < self.max_head
    }

    /// Adds `value`, whose [`prefix_key`] is `head`. `backing` starts at
    /// `value` and may include trailing slack bytes for fast 8-byte key loads.
    #[inline(always)]
    pub(crate) fn push_edge(&mut self, value: &'a [u8], head: u64, backing: &[u8]) {
        self.push_edge_tier(value, head, backing, crate::dispatch::Baseline);
    }

    /// Like [`Self::push_edge`], using CPU features certified by `token`.
    #[inline(always)]
    pub(crate) fn push_edge_tier<C: CpuToken>(
        &mut self,
        value: &'a [u8],
        head: u64,
        backing: &[u8],
        token: C,
    ) {
        if head > self.max_head {
            // The first 8 bytes of the new max and the min differ
            (self.max, self.max_head) = (value, head);
            (self.depth, self.min_key, self.max_key) = (0, self.min_head, head);
        } else if head < self.min_head {
            (self.min, self.min_head) = (value, head);
            (self.depth, self.min_key, self.max_key) = (0, head, self.max_head);
        } else if head == self.max_head || head == self.min_head {
            self.push_tied_tier(value, head, backing, token);
        }
    }

    /// [`Self::push_edge_tier`] of a value whose [`prefix_key`] equals that of `min` or `max`.
    #[inline(always)]
    fn push_tied_tier<C: CpuToken>(
        &mut self,
        value: &'a [u8],
        head: u64,
        backing: &[u8],
        token: C,
    ) {
        let d = self.depth;

        // When `d >= 8`, both `min` and `max` share the first 8 bytes (`min_head == max_head`),
        // so reaching `push_tied_tier` with `value.len() >= d` already confirms `value[..8] == min[..8]`.
        if value.len() < d
            || (d > 8 && !same_prefix_tier(&value[8..], &self.min[8..], d - 8, token))
        {
            return self.push_outside(value);
        }

        // With a `depth` of at least 8, the heads stay those of the common prefix
        let k = if d == 0 {
            head
        } else if let Some(w) = backing.get(d..).and_then(|s| s.first_chunk::<8>()) {
            prefix_of_head(u64::from_le_bytes(*w), value.len() - d)
        } else {
            prefix_key(&value[d..])
        };

        // Keys that tie on 8 bytes of both values tie on those bytes
        let from = |other: &[u8]| {
            if value.len().min(other.len()) >= d + 8 {
                d + 8
            } else {
                d
            }
        };

        // A new max is not a new min
        if k >= self.max_key
            && (k > self.max_key
                || greater_from_tier::<C, false>(value, self.max, from(self.max), token))
        {
            (self.max, self.max_key) = (value, k);
            if d == 0 {
                self.max_head = k;
            }
        } else if k <= self.min_key
            && (k < self.min_key
                || greater_from_tier::<C, false>(self.min, value, from(self.min), token))
        {
            (self.min, self.min_key) = (value, k);
            if d == 0 {
                self.min_head = k;
            }
        }
    }

    /// Adds `value`, which does not start with the first `depth` bytes of `min`, so is
    /// smaller than `min` or larger than `max`.
    #[cold]
    #[inline(never)]
    fn push_outside(&mut self, value: &'a [u8]) {
        if value < self.min {
            self.min = value;
        } else {
            self.max = value;
        }

        self.rebase();
    }

    /// Sets the keys and `depth` for `min` and `max`.
    fn rebase(&mut self) {
        let common = self
            .min
            .iter()
            .zip(self.max)
            .take_while(|(a, b)| a == b)
            .count();

        self.depth = common & !7;
        self.min_head = prefix_key(self.min);
        self.max_head = prefix_key(self.max);
        self.min_key = prefix_key(&self.min[self.depth..]);
        self.max_key = prefix_key(&self.max[self.depth..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn eq_32_avx2(a: &[u8; 32], b: &[u8; 32]) -> bool {
    use crate::simd::x86::load_m256i;
    let x = std::arch::x86_64::_mm256_xor_si256(load_m256i(a), load_m256i(b));
    std::arch::x86_64::_mm256_testz_si256(x, x) != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn eq_32x2_avx2(a0: &[u8; 32], b0: &[u8; 32], a1: &[u8; 32], b1: &[u8; 32]) -> bool {
    use crate::simd::x86::load_m256i;
    let x0 = std::arch::x86_64::_mm256_xor_si256(load_m256i(a0), load_m256i(b0));
    let x1 = std::arch::x86_64::_mm256_xor_si256(load_m256i(a1), load_m256i(b1));
    let combined = std::arch::x86_64::_mm256_or_si256(x0, x1);
    std::arch::x86_64::_mm256_testz_si256(combined, combined) != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn eq_16_avx2(a: &[u8; 16], b: &[u8; 16]) -> bool {
    use crate::simd::x86::load_m128i;
    let x = std::arch::x86_64::_mm_xor_si128(load_m128i(a), load_m128i(b));
    std::arch::x86_64::_mm_testz_si128(x, x) != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn eq_16x2_avx2(a0: &[u8; 16], b0: &[u8; 16], a1: &[u8; 16], b1: &[u8; 16]) -> bool {
    use crate::simd::x86::load_m128i;
    let x0 = std::arch::x86_64::_mm_xor_si128(load_m128i(a0), load_m128i(b0));
    let x1 = std::arch::x86_64::_mm_xor_si128(load_m128i(a1), load_m128i(b1));
    let combined = std::arch::x86_64::_mm_or_si128(x0, x1);
    std::arch::x86_64::_mm_testz_si128(combined, combined) != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn eq_mask_32_avx2(a: &[u8; 32], b: &[u8; 32]) -> u32 {
    use crate::simd::x86::load_m256i;
    std::arch::x86_64::_mm256_movemask_epi8(std::arch::x86_64::_mm256_cmpeq_epi8(
        load_m256i(a),
        load_m256i(b),
    )) as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn eq_mask_16_avx2(a: &[u8; 16], b: &[u8; 16]) -> u32 {
    use crate::simd::x86::load_m128i;
    std::arch::x86_64::_mm_movemask_epi8(std::arch::x86_64::_mm_cmpeq_epi8(
        load_m128i(a),
        load_m128i(b),
    )) as u32
}

#[inline(always)]
fn eq_bytes_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    u128::from_ne_bytes(*a) == u128::from_ne_bytes(*b)
}

#[inline(always)]
fn same_prefix_16(a: &[u8], b: &[u8]) -> bool {
    let (ac, _) = a.as_chunks::<16>();
    let (bc, _) = b.as_chunks::<16>();
    let n = ac.len().min(bc.len());
    let mut i = 0;
    while i < n {
        if !eq_bytes_16(&ac[i], &bc[i]) {
            return false;
        }
        i += 1;
    }
    eq_bytes_16(a.last_chunk::<16>().unwrap(), b.last_chunk::<16>().unwrap())
}

/// Whether the first `len` bytes of `a` and `b`, both at least that long, are equal;
/// `len` is a multiple of 8.
#[inline(always)]
pub(crate) fn same_prefix_tier<C: CpuToken>(a: &[u8], b: &[u8], len: usize, _token: C) -> bool {
    debug_assert!(len.is_multiple_of(8));
    if len == 0 {
        return true;
    }
    assert!(len.is_multiple_of(8) && a.len() >= len && b.len() >= len);
    let (a, b) = (&a[..len], &b[..len]);
    #[cfg(target_arch = "x86_64")]
    if C::HAS_AVX2 {
        if len >= 32 {
            let (a0, b0) = (
                a.first_chunk::<32>().unwrap(),
                b.first_chunk::<32>().unwrap(),
            );
            if len == 32 {
                // SAFETY: [cpu-feature] `C::HAS_AVX2` certifies AVX2 support.
                #[expect(unsafe_code, reason = "AVX2 witness target_feature dispatch")]
                return unsafe { eq_32_avx2(a0, b0) };
            }
            let (at, bt) = (a.last_chunk::<32>().unwrap(), b.last_chunk::<32>().unwrap());
            if len <= 64 {
                // SAFETY: [cpu-feature] `C::HAS_AVX2` certifies AVX2 support.
                #[expect(unsafe_code, reason = "AVX2 witness target_feature dispatch")]
                return unsafe { eq_32x2_avx2(a0, b0, at, bt) };
            }
            let (ac, rem) = a.as_chunks::<32>();
            let (bc, _) = b.as_chunks::<32>();
            for (x, y) in ac.iter().zip(bc) {
                // SAFETY: [cpu-feature] `C::HAS_AVX2` certifies AVX2 support.
                #[expect(unsafe_code, reason = "AVX2 witness target_feature dispatch")]
                if !unsafe { eq_32_avx2(x, y) } {
                    return false;
                }
            }
            // SAFETY: [cpu-feature] `C::HAS_AVX2` certifies AVX2 support.
            #[expect(unsafe_code, reason = "AVX2 witness target_feature dispatch")]
            return rem.is_empty() || unsafe { eq_32_avx2(at, bt) };
        }
        if len == 16 {
            // SAFETY: [cpu-feature] `C::HAS_AVX2` certifies AVX2 support.
            #[expect(unsafe_code, reason = "AVX2 witness target_feature dispatch")]
            return unsafe {
                eq_16_avx2(
                    a.first_chunk::<16>().unwrap(),
                    b.first_chunk::<16>().unwrap(),
                )
            };
        }
        if len == 24 {
            // SAFETY: [cpu-feature] `C::HAS_AVX2` certifies AVX2 support.
            #[expect(unsafe_code, reason = "AVX2 witness target_feature dispatch")]
            return unsafe {
                eq_16x2_avx2(
                    a.first_chunk::<16>().unwrap(),
                    b.first_chunk::<16>().unwrap(),
                    a.last_chunk::<16>().unwrap(),
                    b.last_chunk::<16>().unwrap(),
                )
            };
        }
        return u64::from_ne_bytes(*a.first_chunk::<8>().unwrap())
            == u64::from_ne_bytes(*b.first_chunk::<8>().unwrap());
    }
    if len >= 16 {
        return same_prefix_16(a, b);
    }
    u64::from_ne_bytes(*a.first_chunk::<8>().unwrap())
        == u64::from_ne_bytes(*b.first_chunk::<8>().unwrap())
}

#[inline(always)]
fn chunk_gt_be16(a: &[u8; 16], b: &[u8; 16]) -> Option<bool> {
    let (x, y) = (u128::from_be_bytes(*a), u128::from_be_bytes(*b));
    (x != y).then_some(x > y)
}

#[inline(always)]
fn greater_short<const OR_EQUAL: bool>(ta: &[u8], tb: &[u8], la: usize, lb: usize) -> bool {
    debug_assert_eq!(ta.len(), tb.len());
    debug_assert!(ta.len() < 16);
    if let (Some(ax), Some(bx)) = (ta.first_chunk::<8>(), tb.first_chunk::<8>()) {
        let (x, y) = (u64::from_be_bytes(*ax), u64::from_be_bytes(*bx));
        if x != y {
            return x > y;
        }
        if let (Some(at), Some(bt)) = (ta.last_chunk::<8>(), tb.last_chunk::<8>()) {
            let (x, y) = (u64::from_be_bytes(*at), u64::from_be_bytes(*bt));
            if x != y {
                return x > y;
            }
        }
        return if OR_EQUAL { la >= lb } else { la > lb };
    }
    let (x, y) = (padded_key(ta), padded_key(tb));
    x > y || (x == y && if OR_EQUAL { la >= lb } else { la > lb })
}

/// Unsigned byte comparison `a > b` (or `a >= b` when `OR_EQUAL` is set) for slices
/// whose first `from` bytes are equal.
#[inline(always)]
pub(crate) fn greater_from_tier<C: CpuToken, const OR_EQUAL: bool>(
    a: &[u8],
    b: &[u8],
    from: usize,
    _token: C,
) -> bool {
    let (ta, tb) = (&a[from..], &b[from..]);
    let (la, lb) = (ta.len(), tb.len());
    let common = la.min(lb);
    let (ca, cb) = (&ta[..common], &tb[..common]);
    #[cfg(target_arch = "x86_64")]
    if C::HAS_AVX2 {
        if common >= 32 {
            let (ac, rem) = ca.as_chunks::<32>();
            let (bc, _) = cb.as_chunks::<32>();
            for (x, y) in ac.iter().zip(bc) {
                // SAFETY: [cpu-feature] `C::HAS_AVX2` certifies AVX2 support.
                #[expect(unsafe_code, reason = "AVX2 witness target_feature dispatch")]
                let mask = unsafe { eq_mask_32_avx2(x, y) };
                if mask != u32::MAX {
                    let diff = (!mask).trailing_zeros() as usize & 31;
                    return x[diff] > y[diff];
                }
            }
            if !rem.is_empty() {
                let (at, bt) = (
                    ca.last_chunk::<32>().unwrap(),
                    cb.last_chunk::<32>().unwrap(),
                );
                // SAFETY: [cpu-feature] `C::HAS_AVX2` certifies AVX2 support.
                #[expect(unsafe_code, reason = "AVX2 witness target_feature dispatch")]
                let mask = unsafe { eq_mask_32_avx2(at, bt) };
                if mask != u32::MAX {
                    let diff = (!mask).trailing_zeros() as usize & 31;
                    return at[diff] > bt[diff];
                }
            }
            return if OR_EQUAL { la >= lb } else { la > lb };
        }
        if common >= 16 {
            let (a0, b0) = (
                ca.first_chunk::<16>().unwrap(),
                cb.first_chunk::<16>().unwrap(),
            );
            // SAFETY: [cpu-feature] `C::HAS_AVX2` certifies AVX2 support.
            #[expect(unsafe_code, reason = "AVX2 witness target_feature dispatch")]
            let mask = unsafe { eq_mask_16_avx2(a0, b0) };
            if mask != 0xffff {
                let diff = (!mask).trailing_zeros() as usize & 15;
                return a0[diff] > b0[diff];
            }
            if common > 16 {
                let (at, bt) = (
                    ca.last_chunk::<16>().unwrap(),
                    cb.last_chunk::<16>().unwrap(),
                );
                // SAFETY: [cpu-feature] `C::HAS_AVX2` certifies AVX2 support.
                #[expect(unsafe_code, reason = "AVX2 witness target_feature dispatch")]
                let mask = unsafe { eq_mask_16_avx2(at, bt) };
                if mask != 0xffff {
                    let diff = (!mask).trailing_zeros() as usize & 15;
                    return at[diff] > bt[diff];
                }
            }
            return if OR_EQUAL { la >= lb } else { la > lb };
        }
        return greater_short::<OR_EQUAL>(ca, cb, la, lb);
    }
    if common >= 16 {
        let (ac, _) = ca.as_chunks::<16>();
        let (bc, _) = cb.as_chunks::<16>();
        for (x, y) in ac.iter().zip(bc) {
            if let Some(gt) = chunk_gt_be16(x, y) {
                return gt;
            }
        }
        if let (Some(x), Some(y)) = (ca.last_chunk::<16>(), cb.last_chunk::<16>())
            && let Some(gt) = chunk_gt_be16(x, y)
        {
            return gt;
        }
        return if OR_EQUAL { la >= lb } else { la > lb };
    }
    greater_short::<OR_EQUAL>(ca, cb, la, lb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_keys_order_like_bytes() {
        let values: Vec<&[u8]> = vec![
            b"",
            b"\0",
            b"\0\0",
            b"a",
            b"a\0",
            b"ab",
            b"abcdefgh",
            b"abcdefgh\0",
            b"abcdefgi",
            b"\xff",
            b"\xff\xff\xff\xff\xff\xff\xff\xff\xff",
        ];

        for a in &values {
            for b in &values {
                let (ka, kb) = (prefix_key(a), prefix_key(b));
                if ka != kb {
                    assert_eq!(ka < kb, a < b, "{a:?} {b:?}");
                }
            }

            let mut head = [0u8; 8];
            let n = a.len().min(8);
            head[..n].copy_from_slice(&a[..n]);

            // Bytes past the value must not matter
            head[n..].fill(0xAB);

            assert_eq!(
                prefix_of_head(u64::from_le_bytes(head), a.len()),
                prefix_key(a)
            );
        }
    }

    #[test]
    fn fold_min_max_matches_iterator() {
        let signed: Vec<i64> = (0..131i64)
            .map(|i| i.wrapping_mul(-37_123_457).wrapping_add(19))
            .collect();
        for len in [0usize, 1, 7, 16, 64, 131] {
            let slice = &signed[..len];
            let got = fold_min_max(slice, |v| v, i64::MIN, i64::MAX);
            let want = slice
                .iter()
                .fold((i64::MAX, i64::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
            assert_eq!(got, want, "len={len}");
        }
        let wide: Vec<[u8; 4]> = (0..97u32)
            .map(|i| (i ^ 0xA5A5_5A5A).to_le_bytes())
            .collect();
        let got = fold_min_max(&wide, u32::from_le_bytes, u32::MIN, u32::MAX);
        let want = wide
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .fold((u32::MAX, u32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
        assert_eq!(got, want);
    }

    #[test]
    fn prefix_eq_and_greater_match_slice_order() {
        struct Check;
        impl KernelRunner for Check {
            type Output = ();

            #[inline(always)]
            fn run<C: CpuToken>(self, token: C) {
                use crate::test_sizes::{lengths, or_miri};

                let eq_lens: &[usize] = or_miri(
                    &[0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 96, 128],
                    &[0, 8, 16, 24, 32, 48, 64, 96],
                );
                for &len in eq_lens {
                    let mut a = vec![0x5Au8; len + 3];
                    let mut b = a.clone();
                    // Start at unaligned offset 1.
                    assert!(same_prefix_tier(&a[1..], &b[1..], len, token));
                    for pos in lengths(0..len) {
                        b[1 + pos] ^= 0x81;
                        assert!(!same_prefix_tier(&a[1..], &b[1..], len, token));
                        b[1 + pos] = a[1 + pos];
                    }
                    a[1 + len] = 0xFF;
                    assert!(same_prefix_tier(&a[1..], &b[1..], len, token));
                }

                let edge: &[&[u8]] = &[
                    b"",
                    b"\0",
                    b"abc",
                    b"abc\0",
                    b"abcd",
                    b"\x7f",
                    b"\x80",
                    b"\xff",
                    "héllo".as_bytes(),
                    "héllo!".as_bytes(),
                ];
                for a in edge {
                    for b in edge {
                        assert_eq!(greater_from_tier::<C, false>(a, b, 0, token), a > b);
                        assert_eq!(greater_from_tier::<C, true>(a, b, 0, token), a >= b);
                    }
                }

                let gt_lens: &[usize] = or_miri(
                    &[
                        0, 1, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 63, 64, 65, 67, 96, 97,
                    ],
                    &[0, 1, 8, 15, 16, 17, 32, 33, 64, 65, 97],
                );
                for &len in gt_lens {
                    let base: Vec<u8> = (0..len + 1).map(|i| ((i * 29) & 0xff) as u8).collect();
                    let a = &base[1..];
                    assert!(!greater_from_tier::<C, false>(a, a, 0, token));
                    assert!(greater_from_tier::<C, true>(a, a, 0, token));
                    let mut longer = a.to_vec();
                    longer.push(0);
                    assert!(greater_from_tier::<C, false>(&longer, a, 0, token));
                    assert!(!greater_from_tier::<C, false>(a, &longer, 0, token));
                    assert!(greater_from_tier::<C, true>(&longer, a, 0, token));
                    assert!(!greater_from_tier::<C, true>(a, &longer, 0, token));
                    for pos in lengths(0..len) {
                        let mut hi = base.clone();
                        let orig = hi[1 + pos];
                        hi[1 + pos] = orig.wrapping_add(1);
                        let b = &hi[1..];
                        let from = pos & !7;
                        assert_eq!(greater_from_tier::<C, false>(a, b, from, token), a > b);
                        assert_eq!(greater_from_tier::<C, true>(a, b, from, token), a >= b);
                        assert_eq!(greater_from_tier::<C, false>(b, a, from, token), b > a);
                        assert_eq!(greater_from_tier::<C, true>(b, a, from, token), b >= a);
                    }
                }
            }
        }
        crate::dispatch::Baseline.invoke(Check);
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = crate::dispatch::Avx2Popcnt::detect() {
            tok.invoke(Check);
        }
    }
}
