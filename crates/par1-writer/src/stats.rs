//! Physical value statistics and sort-order comparisons ([`StatsValue`],
//! [`MinMax`], [`IndexOrder`]) used across column encoders to compute page and
//! chunk min/max bounds and column-index boundary order.
//!
//! Integers compare signed or unsigned according to the column's sort order;
//! floats compare by IEEE 754 total order (`-0.0 < +0.0`) while skipping NaN
//! (falling back to extreme NaNs only when every value is NaN).

use std::fmt::Debug;

use par1_format::statistics::StatValue;
use par1_format::types::BoundaryOrder;
use par1_kernel::plain::PlainValue;

/// A physical value that statistics are collected for. Its [`StatValue`]
/// holds its PLAIN bytes.
pub(crate) trait StatsValue: PlainValue + PartialEq + Debug + Into<StatValue> {
    /// Returns the min, max and NaN count of the PLAIN-encoded `bytes`, or
    /// `None` if `bytes` is empty.
    fn min_max(bytes: &[u8], unsigned: bool) -> Option<(Self, Self, u64)>;

    /// [`Self::min_max`] of `values`.
    fn min_max_values(values: &[Self], unsigned: bool) -> Option<(Self, Self, u64)>;

    /// Returns `a > b` in the column's sort order.
    fn greater(a: Self, b: Self, unsigned: bool) -> bool;

    fn is_nan(self) -> bool;

    /// The value of PLAIN bytes, which must be [`PlainValue::WIDTH`] long.
    fn from_le(bytes: &[u8]) -> Self;

    fn to_le_vec(self) -> Vec<u8> {
        let mut out = vec![0; Self::WIDTH];
        self.write_le(&mut out);
        out
    }
}

/// A single accumulator pair: LLVM vectorizes this min / max reduction
/// itself, with unaligned vector loads. Manual lanes over `[u8; W]` chunks
/// made it gather lanes one by one instead.
#[inline(always)]
fn min_max_by_key<T: Copy, K: Copy + Ord>(
    values: &[T],
    key: impl Fn(T) -> K,
    lowest: K,
    highest: K,
) -> Option<(K, K)> {
    if values.is_empty() {
        return None;
    }

    Some(fold_min_max(values, key, lowest, highest))
}

/// The min and max of `key(v)` over `values`, and of `highest` and `lowest`.
#[inline(always)]
fn fold_min_max<T: Copy, K: Copy + Ord>(
    values: &[T],
    key: impl Fn(T) -> K,
    lowest: K,
    highest: K,
) -> (K, K) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU supports AVX2
        return unsafe { fold_min_max_avx2(values, key, lowest, highest) };
    }

    fold_min_max_portable(values, key, lowest, highest)
}

#[inline(always)]
fn fold_min_max_portable<T: Copy, K: Copy + Ord>(
    values: &[T],
    key: impl Fn(T) -> K,
    lowest: K,
    highest: K,
) -> (K, K) {
    values.iter().fold((highest, lowest), |(min, max), v| {
        let k = key(*v);
        (min.min(k), max.max(k))
    })
}

/// [`fold_min_max_portable`] with AVX2, whose 64-bit compares and 32-bit min and
/// max the x86-64 baseline lacks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn fold_min_max_avx2<T: Copy, K: Copy + Ord>(
    values: &[T],
    key: impl Fn(T) -> K,
    lowest: K,
    highest: K,
) -> (K, K) {
    fold_min_max_portable(values, key, lowest, highest)
}

#[cfg(target_endian = "little")]
#[inline(always)]
fn as_le_bytes<T>(values: &[T]) -> &[u8] {
    // SAFETY: called only on padding-free primitive scalars (`i32`, `i64`,
    // `f32`, `f64`) on little-endian targets, where native bytes match PLAIN.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) }
}

/// Min and max of PLAIN-encoded `INT32` values.
#[inline(never)]
pub(crate) fn min_max_i32(bytes: &[u8], unsigned: bool) -> Option<(i32, i32)> {
    let (values, rest) = bytes.as_chunks::<4>();
    debug_assert!(rest.is_empty());

    if unsigned {
        min_max_by_key(values, u32::from_le_bytes, u32::MIN, u32::MAX)
            .map(|(min, max)| (min as i32, max as i32))
    } else {
        min_max_by_key(values, i32::from_le_bytes, i32::MIN, i32::MAX)
    }
}

/// Min and max of PLAIN-encoded `INT64` values.
#[inline(never)]
pub(crate) fn min_max_i64(bytes: &[u8], unsigned: bool) -> Option<(i64, i64)> {
    let (values, rest) = bytes.as_chunks::<8>();
    debug_assert!(rest.is_empty());

    if unsigned {
        min_max_by_key(values, u64::from_le_bytes, u64::MIN, u64::MAX)
            .map(|(min, max)| (min as i64, max as i64))
    } else {
        min_max_by_key(values, i64::from_le_bytes, i64::MIN, i64::MAX)
    }
}

macro_rules! int_min_max_values {
    ($name:ident, $bytes_fn:ident, $int:ty, $uint:ty) => {
        fn $name(values: &[$int], unsigned: bool) -> Option<($int, $int)> {
            #[cfg(target_endian = "little")]
            {
                $bytes_fn(as_le_bytes(values), unsigned)
            }
            #[cfg(not(target_endian = "little"))]
            if unsigned {
                min_max_by_key(values, |v| v as $uint, <$uint>::MIN, <$uint>::MAX)
                    .map(|(min, max)| (min as $int, max as $int))
            } else {
                min_max_by_key(values, |v| v, <$int>::MIN, <$int>::MAX)
            }
        }
    };
}

int_min_max_values!(min_max_i32_values, min_max_i32, i32, u32);
int_min_max_values!(min_max_i64_values, min_max_i64, i64, u64);

macro_rules! float_min_max {
    ($name:ident, $values_name:ident, $float:ty, $int:ty, $uint:ty, $w:expr) => {
        /// Min, max and NaN count of PLAIN-encoded floats, see the module docs.
        #[inline(never)]
        pub(crate) fn $name(bytes: &[u8]) -> Option<($float, $float, u64)> {
            let (values, _) = bytes.as_chunks::<$w>();
            float_min_max!(@body values, |v: [u8; $w]| <$uint>::from_le_bytes(v), $float, $int, $uint)
        }

        /// Min, max and NaN count of `values`, see the module docs.
        fn $values_name(values: &[$float]) -> Option<($float, $float, u64)> {
            #[cfg(target_endian = "little")]
            {
                $name(as_le_bytes(values))
            }
            #[cfg(not(target_endian = "little"))]
            {
                float_min_max!(@body values, <$float>::to_bits, $float, $int, $uint)
            }
        }
    };
    (@body $values:ident, $bits:expr, $float:ty, $int:ty, $uint:ty) => {{
        const SIGN_SHIFT: u32 = <$int>::BITS - 1;
        const ABS_MASK: $uint = <$uint>::MAX >> 1;
        const INF_BITS: $uint = <$float>::INFINITY.to_bits();
        const NEG_INF_BITS: $uint = <$float>::NEG_INFINITY.to_bits();

        // Maps float bits to an integer ordered like `total_cmp`. The
        // mapping is its own inverse.
        #[inline(always)]
        fn key(bits: $int) -> $int {
            bits ^ ((((bits >> SIGN_SHIFT) as $uint) >> 1) as $int)
        }

        if $values.is_empty() {
            return None;
        }
        let bits = $bits;
        let is_nan = |v: $uint| v & ABS_MASK > INF_BITS;
        let fold = |(min, max): ($int, $int), k: $int| (min.min(k), max.max(k));
        let identity = (<$int>::MAX, <$int>::MIN);
        let (mut min, mut max) =
            fold_min_max($values, |v| key(bits(v) as $int), <$int>::MIN, <$int>::MAX);
        // A NaN's key is below that of -inf (negative NaN) or above that of
        // +inf, and every other key is between them, so the fold over all
        // values is final without NaN. With only NaN, every value counts too.
        let mut nans = 0;
        if min < key(NEG_INF_BITS as $int) || max > key(INF_BITS as $int) {
            nans = $values.iter().filter(|v| is_nan(bits(**v))).count();

            if nans < $values.len() {
                (min, max) = $values
                    .iter()
                    .map(|v| bits(*v))
                    .filter(|v| !is_nan(*v))
                    .map(|v| key(v as $int))
                    .fold(identity, fold);
            }
        }
        Some((
            <$float>::from_bits(key(min) as $uint),
            <$float>::from_bits(key(max) as $uint),
            nans as u64,
        ))
    }};
}

float_min_max!(min_max_f32, min_max_f32_values, f32, i32, u32, 4);
float_min_max!(min_max_f64, min_max_f64_values, f64, i64, u64, 8);

impl StatsValue for i32 {
    fn from_le(bytes: &[u8]) -> Self {
        Self::from_le_bytes(*bytes.first_chunk().expect("a whole value"))
    }

    fn min_max(bytes: &[u8], unsigned: bool) -> Option<(Self, Self, u64)> {
        min_max_i32(bytes, unsigned).map(|(min, max)| (min, max, 0))
    }

    fn min_max_values(values: &[Self], unsigned: bool) -> Option<(Self, Self, u64)> {
        min_max_i32_values(values, unsigned).map(|(min, max)| (min, max, 0))
    }

    fn greater(a: Self, b: Self, unsigned: bool) -> bool {
        if unsigned { a as u32 > b as u32 } else { a > b }
    }

    fn is_nan(self) -> bool {
        false
    }
}

impl StatsValue for i64 {
    fn from_le(bytes: &[u8]) -> Self {
        Self::from_le_bytes(*bytes.first_chunk().expect("a whole value"))
    }

    fn min_max(bytes: &[u8], unsigned: bool) -> Option<(Self, Self, u64)> {
        min_max_i64(bytes, unsigned).map(|(min, max)| (min, max, 0))
    }

    fn min_max_values(values: &[Self], unsigned: bool) -> Option<(Self, Self, u64)> {
        min_max_i64_values(values, unsigned).map(|(min, max)| (min, max, 0))
    }

    fn greater(a: Self, b: Self, unsigned: bool) -> bool {
        if unsigned { a as u64 > b as u64 } else { a > b }
    }

    fn is_nan(self) -> bool {
        false
    }
}

impl StatsValue for f32 {
    fn from_le(bytes: &[u8]) -> Self {
        Self::from_le_bytes(*bytes.first_chunk().expect("a whole value"))
    }

    fn min_max(bytes: &[u8], _unsigned: bool) -> Option<(Self, Self, u64)> {
        min_max_f32(bytes)
    }

    fn min_max_values(values: &[Self], _unsigned: bool) -> Option<(Self, Self, u64)> {
        min_max_f32_values(values)
    }

    fn greater(a: Self, b: Self, _unsigned: bool) -> bool {
        a.total_cmp(&b).is_gt()
    }

    fn is_nan(self) -> bool {
        self.is_nan()
    }
}

impl StatsValue for f64 {
    fn from_le(bytes: &[u8]) -> Self {
        Self::from_le_bytes(*bytes.first_chunk().expect("a whole value"))
    }

    fn min_max(bytes: &[u8], _unsigned: bool) -> Option<(Self, Self, u64)> {
        min_max_f64(bytes)
    }

    fn min_max_values(values: &[Self], _unsigned: bool) -> Option<(Self, Self, u64)> {
        min_max_f64_values(values)
    }

    fn greater(a: Self, b: Self, _unsigned: bool) -> bool {
        a.total_cmp(&b).is_gt()
    }

    fn is_nan(self) -> bool {
        self.is_nan()
    }
}

/// Running min and max: a non-NaN value always replaces a NaN, and a NaN
/// never replaces a non-NaN value.
#[derive(Debug)]
pub(crate) struct MinMax<T> {
    pub(crate) min: Option<T>,
    pub(crate) max: Option<T>,
}

impl<T> Default for MinMax<T> {
    fn default() -> Self {
        Self {
            min: None,
            max: None,
        }
    }
}

impl<T: StatsValue> MinMax<T> {
    pub(crate) fn update(&mut self, min: T, max: T, unsigned: bool) {
        merge(&mut self.min, min, |cur, v| T::greater(cur, v, unsigned));
        merge(&mut self.max, max, |cur, v| T::greater(v, cur, unsigned));
    }
}

#[inline]
fn merge<T: StatsValue>(cur: &mut Option<T>, val: T, replace: impl Fn(T, T) -> bool) {
    match cur {
        None => *cur = Some(val),
        Some(c) => match (c.is_nan(), val.is_nan()) {
            (false, true) => {}
            (true, false) => *c = val,
            _ => {
                if replace(*c, val) {
                    *c = val
                }
            }
        },
    }
}

/// `a > b` for two values as the column index stores them.
pub(crate) type IndexOrder = fn(&[u8], &[u8]) -> bool;

/// `a > b` for byte strings compared as unsigned bytes.
pub(crate) fn bytes_greater(a: &[u8], b: &[u8]) -> bool {
    a > b
}

fn le_greater<P: StatsValue, const UNSIGNED: bool>(a: &[u8], b: &[u8]) -> bool {
    P::greater(P::from_le(a), P::from_le(b), UNSIGNED)
}

/// The [`IndexOrder`] of PLAIN values of `P`.
pub(crate) fn le_order<P: StatsValue>(unsigned: bool) -> IndexOrder {
    if unsigned {
        le_greater::<P, true>
    } else {
        le_greater::<P, false>
    }
}

/// Tracks the column index boundary order over the non-null pages, from
/// their min and max as the column index stores them: truncation can reorder
/// values, so the order of the untruncated values may not hold for the
/// stored ones.
#[derive(Debug)]
pub(crate) struct BoundaryOrderTracker {
    last_min: Vec<u8>,
    last_max: Vec<u8>,
    any: bool,
    ascending: bool,
    descending: bool,
}

impl Default for BoundaryOrderTracker {
    fn default() -> Self {
        Self {
            last_min: Vec::new(),
            last_max: Vec::new(),
            any: false,
            ascending: true,
            descending: true,
        }
    }
}

impl BoundaryOrderTracker {
    pub(crate) fn observe(&mut self, min: &[u8], max: &[u8], greater: IndexOrder) {
        if self.any {
            let (last_min, last_max) = (self.last_min.as_slice(), self.last_max.as_slice());

            if greater(last_min, min) || greater(last_max, max) {
                self.ascending = false;
            }

            if greater(min, last_min) || greater(max, last_max) {
                self.descending = false;
            }
        }

        self.any = true;
        self.last_min.clear();
        self.last_min.extend_from_slice(min);
        self.last_max.clear();
        self.last_max.extend_from_slice(max);
    }

    pub(crate) fn order(&self) -> BoundaryOrder {
        match (self.ascending, self.descending) {
            (true, _) => BoundaryOrder::ASCENDING,
            (false, true) => BoundaryOrder::DESCENDING,
            (false, false) => BoundaryOrder::UNORDERED,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    fn encode<T: PlainValue>(values: &[T]) -> Vec<u8> {
        let mut out = vec![];
        par1_kernel::plain::encode_mapped(values, None, &mut out, T::plain_bytes);
        out
    }

    /// Reference: sequential scan with `parquet`'s update rules.
    fn reference<T: StatsValue>(values: &[T], unsigned: bool) -> Option<(T, T, u64)> {
        let mut acc = MinMax::default();
        let mut nans = 0;
        for v in values {
            nans += v.is_nan() as u64;
            acc.update(*v, *v, unsigned);
        }

        Some((acc.min?, acc.max?, nans))
    }

    fn lengths() -> impl Iterator<Item = usize> {
        (0..=40).chain([63, 64, 65, 127, 128, 129, 1000, 4097])
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_fold_matches_portable() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        fn check<T: Copy, K: Copy + Ord + Debug>(
            values: &[T],
            key: impl Fn(T) -> K + Copy,
            lo: K,
            hi: K,
        ) {
            // SAFETY: the CPU supports AVX2
            let avx2 = unsafe { fold_min_max_avx2(values, key, lo, hi) };
            assert_eq!(avx2, fold_min_max_portable(values, key, lo, hi));
        }

        let mut rng = StdRng::seed_from_u64(9);
        for n in lengths() {
            let v64: Vec<i64> = (0..n).map(|_| rng.random()).collect();
            check(&v64, |v| v, i64::MIN, i64::MAX);
            check(&v64, i64::cast_unsigned, u64::MIN, u64::MAX);
            let v32: Vec<i32> = (0..n).map(|_| rng.random()).collect();
            check(&v32, |v| v, i32::MIN, i32::MAX);
            check(&v32, i32::cast_unsigned, u32::MIN, u32::MAX);
        }
    }

    #[test]
    fn ints_match_reference() {
        let mut rng = StdRng::seed_from_u64(1);
        let edges32 = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
        let edges64 = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];

        for unsigned in [false, true] {
            for len in lengths() {
                for gen_ in 0..3 {
                    let v32: Vec<i32> = (0..len)
                        .map(|_| match gen_ {
                            0 => rng.random(),
                            1 => edges32[rng.random_range(0..edges32.len())],
                            _ => rng.random_range(-3..3),
                        })
                        .collect();

                    assert_eq!(
                        i32::min_max(&encode(&v32), unsigned),
                        reference(&v32, unsigned)
                    );
                    assert_eq!(
                        i32::min_max_values(&v32, unsigned),
                        reference(&v32, unsigned)
                    );
                    let v64: Vec<i64> = (0..len)
                        .map(|_| match gen_ {
                            0 => rng.random(),
                            1 => edges64[rng.random_range(0..edges64.len())],
                            _ => rng.random_range(-3..3),
                        })
                        .collect();

                    assert_eq!(
                        i64::min_max(&encode(&v64), unsigned),
                        reference(&v64, unsigned)
                    );

                    assert_eq!(
                        i64::min_max_values(&v64, unsigned),
                        reference(&v64, unsigned)
                    );
                }
            }
        }
    }

    macro_rules! float_test {
        ($name:ident, $float:ty, $uint:ty) => {
            #[test]
            fn $name() {
                let mut rng = StdRng::seed_from_u64(2);
                let sign = !(<$uint>::MAX >> 1);
                let inf = <$float>::INFINITY.to_bits();
                let max_subnormal = <$float>::MIN_POSITIVE.to_bits() - 1;
                let non_nan = [
                    <$float>::NEG_INFINITY,
                    <$float>::MIN,
                    -1.0,
                    -<$float>::MIN_POSITIVE,
                    <$float>::from_bits(sign | max_subnormal),
                    <$float>::from_bits(sign | 1),
                    -0.0,
                    0.0,
                    <$float>::from_bits(1),
                    <$float>::from_bits(max_subnormal),
                    <$float>::MIN_POSITIVE,
                    1.0,
                    <$float>::MAX,
                    <$float>::INFINITY,
                ];
                let nan = <$float>::NAN;
                let nans = [
                    nan,
                    -nan,
                    // Signaling NaNs of either sign, and the extreme payloads
                    <$float>::from_bits(inf | 1),
                    <$float>::from_bits(sign | inf | 1),
                    <$float>::from_bits(nan.to_bits() | 1),
                    <$float>::from_bits(<$uint>::MAX >> 1),
                    <$float>::from_bits(<$uint>::MAX),
                ];
                let edges: Vec<$float> = non_nan.iter().chain(&nans).copied().collect();
                let bits = |r: Option<($float, $float, u64)>| {
                    r.map(|(a, b, n)| (a.to_bits(), b.to_bits(), n))
                };
                for len in lengths() {
                    for gen_ in 0..9 {
                        let mut values: Vec<$float> = (0..len)
                            .map(|_| match gen_ {
                                0 => rng.random::<$float>() * 2.0 - 1.0,
                                1 => <$float>::from_bits(rng.random()),
                                2 => edges[rng.random_range(0..edges.len())],
                                3 => nans[rng.random_range(0..nans.len())],
                                _ => non_nan[rng.random_range(0..non_nan.len())],
                            })
                            .collect();

                        // One NaN first, last or in the middle of NaN-free values
                        if len > 0 && gen_ >= 5 {
                            let at = [0, len - 1, len / 2, rng.random_range(0..len)][gen_ - 5];
                            values[at] = nans[rng.random_range(0..nans.len())];
                        }

                        let reference = if values.iter().all(|v| v.is_nan()) {
                            // all NaN: extremes by total order
                            let min = values
                                .iter()
                                .copied()
                                .reduce(|a, b| if a.total_cmp(&b).is_gt() { b } else { a });
                            let max = values
                                .iter()
                                .copied()
                                .reduce(|a, b| if b.total_cmp(&a).is_gt() { b } else { a });
                            min.zip(max).map(|(a, b)| (a, b, values.len() as u64))
                        } else {
                            reference(&values, false)
                        };
                        assert_eq!(
                            bits(<$float>::min_max(&encode(&values), false)),
                            bits(reference),
                            "{values:?}"
                        );
                        assert_eq!(
                            bits(<$float>::min_max_values(&values, false)),
                            bits(reference),
                            "{values:?}"
                        );
                    }
                }
            }
        };
    }

    float_test!(f32_matches_reference, f32, u32);
    float_test!(f64_matches_reference, f64, u64);

    #[test]
    fn signed_zero_and_boundary_order() {
        let v = [0.0f64, -0.0, 0.0];
        let (min, max, nans) = f64::min_max(&encode(&v), false).unwrap();
        assert_eq!(
            (min.to_bits(), max.to_bits(), nans),
            ((-0.0f64).to_bits(), 0.0f64.to_bits(), 0)
        );

        let le = |v: i32| v.to_le_bytes();
        let mut t = BoundaryOrderTracker::default();
        let (signed, unsigned) = (le_order::<i32>(false), le_order::<i32>(true));
        t.observe(&le(1), &le(5), signed);
        t.observe(&le(2), &le(5), signed);
        assert_eq!(t.order(), BoundaryOrder::ASCENDING);
        t.observe(&le(-1), &le(5), unsigned);
        assert_eq!(t.order(), BoundaryOrder::ASCENDING);
        t.observe(&le(0), &le(0), unsigned);
        assert_eq!(t.order(), BoundaryOrder::UNORDERED);

        let mut b = BoundaryOrderTracker::default();
        b.observe(b"z", b"z", bytes_greater);
        b.observe(b"a", b"z", bytes_greater);
        assert_eq!(b.order(), BoundaryOrder::DESCENDING);
        b.observe(b"a", b"a", bytes_greater);
        b.observe(b"b", b"a", bytes_greater);
        assert_eq!(b.order(), BoundaryOrder::UNORDERED);
    }
}
