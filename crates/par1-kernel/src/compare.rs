//! Explicit SIMD compare-to-bitmask and small-`IN` (`<= 8`) register-broadcast
//! kernels for fixed-width primitive columns (`i8..i64`, `u8..u64`, `f32`, `f64`).
//!
//! Every primitive type provides:
//! - a portable scalar reference,
//! - baseline SSE2 on `x86_64` (no SSSE3/SSE4/AVX2 instructions in baseline),
//! - runtime-dispatched AVX2 on `x86_64` (checked once per slice), and
//! - baseline NEON on `aarch64`.
//!
//! Floating-point predicates preserve IEEE 754 `NaN` and `-0.0 == +0.0`
//! semantics bit-for-bit against Rust's `PartialOrd`.

#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
use crate::bitpack::low_bits;

/// Maximum `IN` / `NotIn` set length handled via branchless SIMD register
/// broadcast before falling back to binary search / linear scan.
pub const SMALL_IN_MAX: usize = 8;

/// Primitive value predicate matched directly into packed little-endian `u64`
/// bitmask words (`1` = match, `0` = non-match).
#[derive(Debug, Clone, Copy)]
pub enum PrimPred<'a, T> {
    /// Equality (`v == rhs`).
    Eq(T),
    /// Inequality (`v != rhs`).
    NotEq(T),
    /// Strict less-than (`v < rhs`).
    Lt(T),
    /// Less-than-or-equal (`v <= rhs`).
    LtEq(T),
    /// Strict greater-than (`v > rhs`).
    Gt(T),
    /// Greater-than-or-equal (`v >= rhs`).
    GtEq(T),
    /// Bounded range with configurable endpoint inclusivity.
    Between {
        /// Lower bound value.
        lo: T,
        /// Whether `lo` is inclusive (`>=` vs `>`).
        lo_inc: bool,
        /// Upper bound value.
        hi: T,
        /// Whether `hi` is inclusive (`<=` vs `<`).
        hi_inc: bool,
    },
    /// Membership in `set` (sorted ascending for integer types).
    In(&'a [T]),
    /// Non-membership in `set` (sorted ascending for integer types).
    NotIn(&'a [T]),
    /// Matches any non-NaN value (used for open float ranges).
    NotNan,
}

/// Primitive types supporting register-resident SIMD matching into packed `u64`
/// bitmask words.
pub trait MatchPrimitive: par1_ir::Pod {
    /// Matches `pred` against `values`, writing `values.len().div_ceil(64)`
    /// little-endian bitmask words into `out[..values.len().div_ceil(64)]`
    /// with trailing bits at positions `>= values.len()` zeroed.
    ///
    /// # Panics
    ///
    /// Panics if `out.len() < values.len().div_ceil(64)`.
    fn match_words_into(values: &[Self], pred: PrimPred<'_, Self>, out: &mut [u64]);

    /// Matches `pred` against a chunk of at most 64 elements, returning a
    /// packed `u64` bitmask with bits at positions `>= chunk.len()` zeroed.
    #[inline]
    fn match_word(chunk: &[Self], pred: PrimPred<'_, Self>) -> u64 {
        debug_assert!(chunk.len() <= 64);
        if chunk.is_empty() {
            return 0;
        }
        let mut word = [0u64; 1];
        Self::match_words_into(chunk, pred, &mut word);
        word[0]
    }
}

/// Portable scalar reference matcher for integer types.
#[inline(always)]
pub fn match_int_scalar<T: Ord + Copy>(v: T, pred: PrimPred<'_, T>) -> bool {
    match pred {
        PrimPred::Eq(rhs) => v == rhs,
        PrimPred::NotEq(rhs) => v != rhs,
        PrimPred::Lt(rhs) => v < rhs,
        PrimPred::LtEq(rhs) => v <= rhs,
        PrimPred::Gt(rhs) => v > rhs,
        PrimPred::GtEq(rhs) => v >= rhs,
        PrimPred::Between {
            lo,
            lo_inc,
            hi,
            hi_inc,
        } => (if lo_inc { v >= lo } else { v > lo }) && (if hi_inc { v <= hi } else { v < hi }),
        PrimPred::In(set) => {
            if set.len() <= SMALL_IN_MAX {
                set.contains(&v)
            } else {
                set.binary_search(&v).is_ok()
            }
        }
        PrimPred::NotIn(set) => {
            if set.len() <= SMALL_IN_MAX {
                !set.contains(&v)
            } else {
                set.binary_search(&v).is_err()
            }
        }
        PrimPred::NotNan => true,
    }
}

/// Portable scalar reference matcher for IEEE 754 float types (`f32`/`f64`).
#[inline(always)]
pub fn match_float_scalar<T: PartialOrd + Copy>(v: T, pred: PrimPred<'_, T>) -> bool {
    match pred {
        PrimPred::Eq(rhs) => v == rhs,
        PrimPred::NotEq(rhs) => v != rhs,
        PrimPred::Lt(rhs) => v < rhs,
        PrimPred::LtEq(rhs) => v <= rhs,
        PrimPred::Gt(rhs) => v > rhs,
        PrimPred::GtEq(rhs) => v >= rhs,
        PrimPred::Between {
            lo,
            lo_inc,
            hi,
            hi_inc,
        } => (if lo_inc { v >= lo } else { v > lo }) && (if hi_inc { v <= hi } else { v < hi }),
        PrimPred::In(set) => set.contains(&v),
        PrimPred::NotIn(set) => !set.contains(&v),
        PrimPred::NotNan => v.partial_cmp(&v).is_some(),
    }
}

/// Portable word-packing fallback over any matcher closure.
#[inline]
fn match_words_scalar<T: Copy>(values: &[T], out: &mut [u64], mut matches: impl FnMut(T) -> bool) {
    let n_words = values.len().div_ceil(64);
    assert!(out.len() >= n_words);
    for (dst, chunk) in out[..n_words].iter_mut().zip(values.chunks(64)) {
        let mut word = 0u64;
        for (i, &v) in chunk.iter().enumerate() {
            word |= u64::from(matches(v)) << i;
        }
        *dst = word;
    }
}

/// Normalized unsigned-domain integer predicate shared across signed and
/// unsigned types of the same bit width.
///
/// Every ordered bound (`Lt`, `LtEq`, `Gt`, `GtEq`, `Between`) folds to an
/// inclusive modular window `x.wrapping_sub(lo) <= span` with
/// `0 < span < U::MAX`; empty, single-value, and full-domain bounds fold to
/// `AlwaysFalse`, `Eq`, and `AlwaysTrue`.
#[cfg(any(
    test,
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
#[cfg_attr(miri, allow(dead_code))]
#[derive(Debug, Clone, Copy)]
enum NormIntU<'a, U> {
    AlwaysFalse,
    AlwaysTrue,
    Eq { val: U, inv: bool },
    Range { lo: U, span: U },
    SmallIn { set: &'a [U], inv: bool },
    LargeIn { inv: bool },
}

#[cfg(any(
    test,
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
macro_rules! impl_norm_int {
    ($fn_name:ident, $t:ty, $u:ty, $to_u:expr) => {
        #[inline]
        fn $fn_name(pred: PrimPred<'_, $t>) -> NormIntU<'_, $u> {
            #[inline(always)]
            fn to_u(v: $t) -> $u {
                ($to_u)(v)
            }
            #[inline(always)]
            fn range(lo: $t, hi: $t) -> NormIntU<'static, $u> {
                if lo > hi {
                    return NormIntU::AlwaysFalse;
                }
                if lo == hi {
                    return NormIntU::Eq {
                        val: to_u(lo),
                        inv: false,
                    };
                }
                let lo_u = to_u(lo);
                let span = to_u(hi).wrapping_sub(lo_u);
                if span == <$u>::MAX {
                    NormIntU::AlwaysTrue
                } else {
                    NormIntU::Range { lo: lo_u, span }
                }
            }
            match pred {
                PrimPred::Eq(v) => NormIntU::Eq {
                    val: to_u(v),
                    inv: false,
                },
                PrimPred::NotEq(v) => NormIntU::Eq {
                    val: to_u(v),
                    inv: true,
                },
                PrimPred::Lt(v) => match v.checked_sub(1) {
                    Some(hi) => range(<$t>::MIN, hi),
                    None => NormIntU::AlwaysFalse,
                },
                PrimPred::LtEq(v) => range(<$t>::MIN, v),
                PrimPred::Gt(v) => match v.checked_add(1) {
                    Some(lo) => range(lo, <$t>::MAX),
                    None => NormIntU::AlwaysFalse,
                },
                PrimPred::GtEq(v) => range(v, <$t>::MAX),
                PrimPred::Between {
                    lo,
                    lo_inc,
                    hi,
                    hi_inc,
                } => {
                    let lo = if lo_inc {
                        lo
                    } else if let Some(next) = lo.checked_add(1) {
                        next
                    } else {
                        return NormIntU::AlwaysFalse;
                    };
                    let hi = if hi_inc {
                        hi
                    } else if let Some(prev) = hi.checked_sub(1) {
                        prev
                    } else {
                        return NormIntU::AlwaysFalse;
                    };
                    range(lo, hi)
                }
                PrimPred::In(set) | PrimPred::NotIn(set) => {
                    let inv = matches!(pred, PrimPred::NotIn(_));
                    if set.is_empty() {
                        if inv {
                            NormIntU::AlwaysTrue
                        } else {
                            NormIntU::AlwaysFalse
                        }
                    } else if set.len() == 1 {
                        NormIntU::Eq {
                            val: to_u(set[0]),
                            inv,
                        }
                    } else if set.len() <= SMALL_IN_MAX {
                        let u_set = cast_slice_bits::<$t, $u>(set);
                        NormIntU::SmallIn { set: u_set, inv }
                    } else {
                        NormIntU::LargeIn { inv }
                    }
                }
                PrimPred::NotNan => NormIntU::AlwaysTrue,
            }
        }
    };
}

#[cfg(any(
    test,
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
impl_norm_int!(norm_i8, i8, u8, i8::cast_unsigned);
#[cfg(any(
    test,
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
impl_norm_int!(norm_u8, u8, u8, std::convert::identity);
#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
impl_norm_int!(norm_i16, i16, u16, i16::cast_unsigned);
#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
impl_norm_int!(norm_u16, u16, u16, std::convert::identity);
#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
impl_norm_int!(norm_i32, i32, u32, i32::cast_unsigned);
#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
impl_norm_int!(norm_u32, u32, u32, std::convert::identity);
#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
impl_norm_int!(norm_i64, i64, u64, i64::cast_unsigned);
#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
impl_norm_int!(norm_u64, u64, u64, std::convert::identity);

/// Normalized IEEE 754 floating-point predicate. Exclusive bounds tighten via
/// `next_up`/`next_down`, half-bounded ranges and `NotNan` become
/// `BetweenInc` against `±INFINITY`, and `NotEq` inverts `Eq` (preserving
/// `NaN != x == true` and `-0.0 == +0.0`).
#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
#[derive(Debug, Clone, Copy)]
enum NormFloat<'a, F> {
    AlwaysFalse,
    AlwaysTrue,
    Eq { val: F, inv: bool },
    BetweenInc { lo: F, hi: F },
    SmallIn { set: &'a [F], inv: bool },
    LargeIn { set: &'a [F], inv: bool },
}

#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
macro_rules! impl_norm_float {
    ($fn_name:ident, $f:ty) => {
        #[inline]
        fn $fn_name(pred: PrimPred<'_, $f>) -> NormFloat<'_, $f> {
            #[inline(always)]
            fn range(lo: $f, hi: $f) -> NormFloat<'static, $f> {
                if lo > hi {
                    NormFloat::AlwaysFalse
                } else if lo == hi {
                    NormFloat::Eq {
                        val: lo,
                        inv: false,
                    }
                } else {
                    NormFloat::BetweenInc { lo, hi }
                }
            }
            match pred {
                PrimPred::Eq(v) => {
                    if v.is_nan() {
                        NormFloat::AlwaysFalse
                    } else {
                        NormFloat::Eq { val: v, inv: false }
                    }
                }
                PrimPred::NotEq(v) => {
                    if v.is_nan() {
                        NormFloat::AlwaysTrue
                    } else {
                        NormFloat::Eq { val: v, inv: true }
                    }
                }
                PrimPred::Lt(v) => {
                    if v.is_nan() || v == <$f>::NEG_INFINITY {
                        NormFloat::AlwaysFalse
                    } else {
                        range(<$f>::NEG_INFINITY, v.next_down())
                    }
                }
                PrimPred::LtEq(v) => {
                    if v.is_nan() {
                        NormFloat::AlwaysFalse
                    } else {
                        range(<$f>::NEG_INFINITY, v)
                    }
                }
                PrimPred::Gt(v) => {
                    if v.is_nan() || v == <$f>::INFINITY {
                        NormFloat::AlwaysFalse
                    } else {
                        range(v.next_up(), <$f>::INFINITY)
                    }
                }
                PrimPred::GtEq(v) => {
                    if v.is_nan() {
                        NormFloat::AlwaysFalse
                    } else {
                        range(v, <$f>::INFINITY)
                    }
                }
                PrimPred::Between {
                    lo,
                    lo_inc,
                    hi,
                    hi_inc,
                } => {
                    if lo.is_nan() || hi.is_nan() {
                        return NormFloat::AlwaysFalse;
                    }
                    let lo = if lo_inc {
                        lo
                    } else if lo == <$f>::INFINITY {
                        return NormFloat::AlwaysFalse;
                    } else {
                        lo.next_up()
                    };
                    let hi = if hi_inc {
                        hi
                    } else if hi == <$f>::NEG_INFINITY {
                        return NormFloat::AlwaysFalse;
                    } else {
                        hi.next_down()
                    };
                    range(lo, hi)
                }
                PrimPred::In(set) | PrimPred::NotIn(set) => {
                    let inv = matches!(pred, PrimPred::NotIn(_));
                    if set.is_empty() {
                        if inv {
                            NormFloat::AlwaysTrue
                        } else {
                            NormFloat::AlwaysFalse
                        }
                    } else if set.len() == 1 {
                        if set[0].is_nan() {
                            if inv {
                                NormFloat::AlwaysTrue
                            } else {
                                NormFloat::AlwaysFalse
                            }
                        } else {
                            NormFloat::Eq { val: set[0], inv }
                        }
                    } else if set.len() <= SMALL_IN_MAX {
                        NormFloat::SmallIn { set, inv }
                    } else {
                        NormFloat::LargeIn { set, inv }
                    }
                }
                PrimPred::NotNan => NormFloat::BetweenInc {
                    lo: <$f>::NEG_INFINITY,
                    hi: <$f>::INFINITY,
                },
            }
        }
    };
}

#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
impl_norm_float!(norm_f32, f32);
#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
impl_norm_float!(norm_f64, f64);

#[cfg(any(
    test,
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
#[inline]
fn cast_slice_bits<A: par1_ir::Pod, B: par1_ir::Pod>(values: &[A]) -> &[B] {
    A::cast_pod_slice(values)
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
macro_rules! impl_tail_int {
    ($fn_name:ident, $u:ty) => {
        #[inline(never)]
        fn $fn_name(tail: &[$u], norm: NormIntU<'_, $u>) -> u64 {
            let mut w = 0u64;
            match norm {
                NormIntU::Eq { val, inv } => {
                    for (i, &v) in tail.iter().enumerate() {
                        w |= u64::from((v == val) ^ inv) << i;
                    }
                }
                NormIntU::Range { lo, span } => {
                    for (i, &v) in tail.iter().enumerate() {
                        w |= u64::from(v.wrapping_sub(lo) <= span) << i;
                    }
                }
                NormIntU::SmallIn { set, inv } => {
                    for (i, &v) in tail.iter().enumerate() {
                        w |= u64::from(set.contains(&v) ^ inv) << i;
                    }
                }
                _ => unreachable!(),
            }
            w
        }
    };
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
impl_tail_int!(tail_u8, u8);
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
impl_tail_int!(tail_u16, u16);
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
impl_tail_int!(tail_u32, u32);
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
impl_tail_int!(tail_u64, u64);

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
#[inline(never)]
fn tail_float<F: Copy + PartialOrd>(tail: &[F], norm: NormFloat<'_, F>) -> u64 {
    let mut w = 0u64;
    match norm {
        NormFloat::Eq { val, inv } => {
            for (i, &v) in tail.iter().enumerate() {
                w |= u64::from((v == val) ^ inv) << i;
            }
        }
        NormFloat::BetweenInc { lo, hi } => {
            for (i, &v) in tail.iter().enumerate() {
                w |= u64::from(v >= lo && v <= hi) << i;
            }
        }
        NormFloat::SmallIn { set, inv } => {
            for (i, &v) in tail.iter().enumerate() {
                w |= u64::from(set.contains(&v) ^ inv) << i;
            }
        }
        _ => unreachable!(),
    }
    w
}

#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
#[inline(never)]
fn fill_const_words(len: usize, val: bool, out: &mut [u64]) {
    let n_words = len.div_ceil(64);
    assert!(out.len() >= n_words);
    if !val {
        out[..n_words].fill(0);
        return;
    }
    if n_words == 0 {
        return;
    }
    out[..n_words - 1].fill(u64::MAX);
    let rem = len % 64;
    out[n_words - 1] = if rem == 0 {
        u64::MAX
    } else {
        low_bits(rem as u32)
    };
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86 {
    use std::arch::x86_64::{
        __m128, __m128d, __m256, __m256d, _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_LE_OQ, _mm_and_pd,
        _mm_and_ps, _mm_cmpeq_epi8, _mm_cmpeq_epi16, _mm_cmpeq_epi32, _mm_cmpeq_pd, _mm_cmpeq_ps,
        _mm_cmpge_pd, _mm_cmpge_ps, _mm_cmpgt_epi8, _mm_cmpgt_epi16, _mm_cmpgt_epi32, _mm_cmple_pd,
        _mm_cmple_ps, _mm_movemask_pd, _mm_movemask_ps, _mm_or_pd, _mm_or_ps, _mm_or_si128,
        _mm_set1_epi8, _mm_set1_epi16, _mm_set1_epi32, _mm_set1_epi64x, _mm_set1_pd, _mm_set1_ps,
        _mm_setr_pd, _mm_setr_ps, _mm_sub_epi8, _mm_sub_epi16, _mm_sub_epi32, _mm_sub_epi64,
        _mm256_and_pd, _mm256_and_ps, _mm256_cmp_pd, _mm256_cmp_ps, _mm256_cmpeq_epi8,
        _mm256_cmpeq_epi16, _mm256_cmpeq_epi32, _mm256_cmpeq_epi64, _mm256_cmpgt_epi8,
        _mm256_cmpgt_epi16, _mm256_cmpgt_epi32, _mm256_cmpgt_epi64, _mm256_movemask_pd,
        _mm256_movemask_ps, _mm256_or_pd, _mm256_or_ps, _mm256_or_si256, _mm256_set1_epi8,
        _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_set1_ps,
        _mm256_setr_pd, _mm256_setr_ps, _mm256_sub_epi8, _mm256_sub_epi16, _mm256_sub_epi32,
        _mm256_sub_epi64,
    };

    use super::{
        NormFloat, NormIntU, PrimPred, SMALL_IN_MAX, cast_slice_bits, fill_const_words,
        match_words_scalar, norm_f32, norm_f64, tail_float, tail_u8, tail_u16, tail_u32, tail_u64,
    };
    use crate::simd::x86::{sse2_cmpeq_epi64, sse2_cmpgt_epi64, x86_int_block};

    #[inline(always)]
    fn inv_mask(inv: bool) -> u64 {
        u64::from(inv).wrapping_neg()
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn load_sse2_f32(b: &[f32; 4]) -> __m128 {
        _mm_setr_ps(b[0], b[1], b[2], b[3])
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_avx2_f32(b: &[f32; 8]) -> __m256 {
        _mm256_setr_ps(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7])
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn load_sse2_f64(b: &[f64; 2]) -> __m128d {
        _mm_setr_pd(b[0], b[1])
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_avx2_f64(b: &[f64; 4]) -> __m256d {
        _mm256_setr_pd(b[0], b[1], b[2], b[3])
    }

    macro_rules! define_x86_int_core {
        (
            feature: $feature:literal,
            fn_name: $fn_name:ident,
            block: $block:ident,
            signed_t: $st:ty,
            unsigned_t: $ut:ty,
            tail_fn: $tail_fn:ident,
            set1: $set1:ident,
            sub: $sub:ident,
            or: $or:ident,
            cmpeq: $cmpeq:ident,
            cmpgt: $cmpgt:ident
        ) => {
            #[target_feature(enable = $feature)]
            #[inline(never)]
            fn $fn_name(values: &[$ut], norm: NormIntU<'_, $ut>, out: &mut [u64]) {
                let n_words = values.len().div_ceil(64);
                assert!(out.len() >= n_words);
                let (blocks, tail) = values.as_chunks::<64>();
                match norm {
                    NormIntU::Eq { val, inv } => {
                        let c = $set1(val as $st);
                        let mask = inv_mask(inv);
                        for (dst, blk) in out[..blocks.len()].iter_mut().zip(blocks) {
                            *dst = x86_int_block!($block, blk, x, $cmpeq(x, c)) ^ mask;
                        }
                    }
                    NormIntU::Range { lo, span } => {
                        // `(x - lo) <=_u span` iff `((x - (lo ^ MIN)) as S) <=_s ((span ^ MIN) as S)`.
                        let shift = $set1((lo as $st) ^ <$st>::MIN);
                        let limit = $set1((span as $st) ^ <$st>::MIN);
                        for (dst, blk) in out[..blocks.len()].iter_mut().zip(blocks) {
                            *dst = !x86_int_block!($block, blk, x, $cmpgt($sub(x, shift), limit));
                        }
                    }
                    NormIntU::SmallIn { set, inv } => {
                        let k = set.len();
                        let mask = inv_mask(inv);
                        let mut cs = [$set1(set[0] as $st); SMALL_IN_MAX];
                        for i in 1..k {
                            cs[i] = $set1(set[i] as $st);
                        }
                        for (dst, blk) in out[..blocks.len()].iter_mut().zip(blocks) {
                            let w = x86_int_block!($block, blk, x, {
                                let mut eq = $cmpeq(x, cs[0]);
                                for c in &cs[1..k] {
                                    eq = $or(eq, $cmpeq(x, *c));
                                }
                                eq
                            });
                            *dst = w ^ mask;
                        }
                    }
                    _ => unreachable!(),
                }
                if !tail.is_empty() {
                    out[blocks.len()] = $tail_fn(tail, norm);
                }
            }
        };
    }

    macro_rules! define_x86_int_width {
        (
            signed: $st:ty, unsigned: $ut:ty, tail_fn: $tail_fn:ident,
            sse2_fn: $sse2_fn:ident, avx2_fn: $avx2_fn:ident, dispatch_fn: $dispatch_fn:ident,
            match_s: $match_s:ident, norm_s: $norm_s:ident,
            match_u: $match_u:ident, norm_u: $norm_u:ident,
            sse2_block: $sse2_blk:ident, avx2_block: $avx2_blk:ident,
            sse2_set1: $sse2_set1:ident, avx2_set1: $avx2_set1:ident,
            sse2_sub: $sse2_sub:ident, avx2_sub: $avx2_sub:ident,
            sse2_eq: $sse2_eq:ident, sse2_gt: $sse2_gt:ident,
            avx2_eq: $avx2_eq:ident, avx2_gt: $avx2_gt:ident
        ) => {
            define_x86_int_core!(
                feature: "sse2",
                fn_name: $sse2_fn,
                block: $sse2_blk,
                signed_t: $st,
                unsigned_t: $ut,
                tail_fn: $tail_fn,
                set1: $sse2_set1,
                sub: $sse2_sub,
                or: _mm_or_si128,
                cmpeq: $sse2_eq,
                cmpgt: $sse2_gt
            );
            define_x86_int_core!(
                feature: "avx2",
                fn_name: $avx2_fn,
                block: $avx2_blk,
                signed_t: $st,
                unsigned_t: $ut,
                tail_fn: $tail_fn,
                set1: $avx2_set1,
                sub: $avx2_sub,
                or: _mm256_or_si256,
                cmpeq: $avx2_eq,
                cmpgt: $avx2_gt
            );
            pub(super) fn $match_s(values: &[$st], pred: PrimPred<'_, $st>, out: &mut [u64]) {
                let norm = super::$norm_s(pred);
                if let NormIntU::LargeIn { inv } = norm {
                    let (PrimPred::In(set) | PrimPred::NotIn(set)) = pred else {
                        unreachable!()
                    };
                    match_words_scalar(values, out, |v| set.binary_search(&v).is_ok() ^ inv);
                    return;
                }
                $dispatch_fn(cast_slice_bits::<$st, $ut>(values), norm, out);
            }
            pub(super) fn $match_u(values: &[$ut], pred: PrimPred<'_, $ut>, out: &mut [u64]) {
                let norm = super::$norm_u(pred);
                if let NormIntU::LargeIn { inv } = norm {
                    let (PrimPred::In(set) | PrimPred::NotIn(set)) = pred else {
                        unreachable!()
                    };
                    match_words_scalar(values, out, |v| set.binary_search(&v).is_ok() ^ inv);
                    return;
                }
                $dispatch_fn(values, norm, out);
            }
        };
    }

    define_x86_int_width!(
        signed: i8, unsigned: u8, tail_fn: tail_u8,
        sse2_fn: sse2_u8_impl, avx2_fn: avx2_u8, dispatch_fn: dispatch_u8,
        match_s: match_i8, norm_s: norm_i8,
        match_u: match_u8, norm_u: norm_u8,
        sse2_block: sse2_8, avx2_block: avx2_8,
        sse2_set1: _mm_set1_epi8, avx2_set1: _mm256_set1_epi8,
        sse2_sub: _mm_sub_epi8, avx2_sub: _mm256_sub_epi8,
        sse2_eq: _mm_cmpeq_epi8, sse2_gt: _mm_cmpgt_epi8,
        avx2_eq: _mm256_cmpeq_epi8, avx2_gt: _mm256_cmpgt_epi8
    );
    define_x86_int_width!(
        signed: i16, unsigned: u16, tail_fn: tail_u16,
        sse2_fn: sse2_u16_impl, avx2_fn: avx2_u16, dispatch_fn: dispatch_u16,
        match_s: match_i16, norm_s: norm_i16,
        match_u: match_u16, norm_u: norm_u16,
        sse2_block: sse2_16, avx2_block: avx2_16,
        sse2_set1: _mm_set1_epi16, avx2_set1: _mm256_set1_epi16,
        sse2_sub: _mm_sub_epi16, avx2_sub: _mm256_sub_epi16,
        sse2_eq: _mm_cmpeq_epi16, sse2_gt: _mm_cmpgt_epi16,
        avx2_eq: _mm256_cmpeq_epi16, avx2_gt: _mm256_cmpgt_epi16
    );
    define_x86_int_width!(
        signed: i32, unsigned: u32, tail_fn: tail_u32,
        sse2_fn: sse2_u32_impl, avx2_fn: avx2_u32, dispatch_fn: dispatch_u32,
        match_s: match_i32, norm_s: norm_i32,
        match_u: match_u32, norm_u: norm_u32,
        sse2_block: sse2_32, avx2_block: avx2_32,
        sse2_set1: _mm_set1_epi32, avx2_set1: _mm256_set1_epi32,
        sse2_sub: _mm_sub_epi32, avx2_sub: _mm256_sub_epi32,
        sse2_eq: _mm_cmpeq_epi32, sse2_gt: _mm_cmpgt_epi32,
        avx2_eq: _mm256_cmpeq_epi32, avx2_gt: _mm256_cmpgt_epi32
    );
    define_x86_int_width!(
        signed: i64, unsigned: u64, tail_fn: tail_u64,
        sse2_fn: sse2_u64_impl, avx2_fn: avx2_u64, dispatch_fn: dispatch_u64,
        match_s: match_i64, norm_s: norm_i64,
        match_u: match_u64, norm_u: norm_u64,
        sse2_block: sse2_64, avx2_block: avx2_64,
        sse2_set1: _mm_set1_epi64x, avx2_set1: _mm256_set1_epi64x,
        sse2_sub: _mm_sub_epi64, avx2_sub: _mm256_sub_epi64,
        sse2_eq: sse2_cmpeq_epi64, sse2_gt: sse2_cmpgt_epi64,
        avx2_eq: _mm256_cmpeq_epi64, avx2_gt: _mm256_cmpgt_epi64
    );

    enum X86Job<'a, 'b> {
        U8(&'a [u8], NormIntU<'a, u8>, &'b mut [u64]),
        U16(&'a [u16], NormIntU<'a, u16>, &'b mut [u64]),
        U32(&'a [u32], NormIntU<'a, u32>, &'b mut [u64]),
        U64(&'a [u64], NormIntU<'a, u64>, &'b mut [u64]),
        F32(&'a [f32], NormFloat<'a, f32>, &'b mut [u64]),
        F64(&'a [f64], NormFloat<'a, f64>, &'b mut [u64]),
    }

    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "AVX2 runtime and baseline SSE2 target_feature dispatch"
    )]
    fn run_x86(len: usize, job: X86Job<'_, '_>) {
        if len >= 64 && crate::dispatch::has_avx2_popcnt() {
            // SAFETY: [cpu-feature] `has_avx2_popcnt()` confirmed AVX2 support.
            unsafe {
                match job {
                    X86Job::U8(v, n, o) => avx2_u8(v, n, o),
                    X86Job::U16(v, n, o) => avx2_u16(v, n, o),
                    X86Job::U32(v, n, o) => avx2_u32(v, n, o),
                    X86Job::U64(v, n, o) => avx2_u64(v, n, o),
                    X86Job::F32(v, n, o) => avx2_f32(v, n, o),
                    X86Job::F64(v, n, o) => avx2_f64(v, n, o),
                }
            }
        } else {
            // SAFETY: [cpu-feature] SSE2 is baseline on x86_64.
            unsafe {
                match job {
                    X86Job::U8(v, n, o) => sse2_u8_impl(v, n, o),
                    X86Job::U16(v, n, o) => sse2_u16_impl(v, n, o),
                    X86Job::U32(v, n, o) => sse2_u32_impl(v, n, o),
                    X86Job::U64(v, n, o) => sse2_u64_impl(v, n, o),
                    X86Job::F32(v, n, o) => sse2_f32_impl(v, n, o),
                    X86Job::F64(v, n, o) => sse2_f64_impl(v, n, o),
                }
            }
        }
    }

    fn dispatch_u8(values: &[u8], norm: NormIntU<'_, u8>, out: &mut [u64]) {
        match norm {
            NormIntU::AlwaysFalse => fill_const_words(values.len(), false, out),
            NormIntU::AlwaysTrue => fill_const_words(values.len(), true, out),
            _ => run_x86(values.len(), X86Job::U8(values, norm, out)),
        }
    }

    fn dispatch_u16(values: &[u16], norm: NormIntU<'_, u16>, out: &mut [u64]) {
        match norm {
            NormIntU::AlwaysFalse => fill_const_words(values.len(), false, out),
            NormIntU::AlwaysTrue => fill_const_words(values.len(), true, out),
            _ => run_x86(values.len(), X86Job::U16(values, norm, out)),
        }
    }

    #[cfg(test)]
    pub(super) fn sse2_u32(values: &[u32], norm: NormIntU<'_, u32>, out: &mut [u64]) {
        run_x86(0, X86Job::U32(values, norm, out));
    }

    fn dispatch_u32(values: &[u32], norm: NormIntU<'_, u32>, out: &mut [u64]) {
        match norm {
            NormIntU::AlwaysFalse => fill_const_words(values.len(), false, out),
            NormIntU::AlwaysTrue => fill_const_words(values.len(), true, out),
            _ => run_x86(values.len(), X86Job::U32(values, norm, out)),
        }
    }

    #[cfg(test)]
    pub(super) fn sse2_u64(values: &[u64], norm: NormIntU<'_, u64>, out: &mut [u64]) {
        run_x86(0, X86Job::U64(values, norm, out));
    }

    fn dispatch_u64(values: &[u64], norm: NormIntU<'_, u64>, out: &mut [u64]) {
        match norm {
            NormIntU::AlwaysFalse => fill_const_words(values.len(), false, out),
            NormIntU::AlwaysTrue => fill_const_words(values.len(), true, out),
            _ => run_x86(values.len(), X86Job::U64(values, norm, out)),
        }
    }

    macro_rules! x86_fcmp {
        (sse2_f32, eq, $a:expr, $b:expr) => {
            _mm_cmpeq_ps($a, $b)
        };
        (sse2_f32, le, $a:expr, $b:expr) => {
            _mm_cmple_ps($a, $b)
        };
        (sse2_f32, ge, $a:expr, $b:expr) => {
            _mm_cmpge_ps($a, $b)
        };
        (avx2_f32, eq, $a:expr, $b:expr) => {
            _mm256_cmp_ps::<_CMP_EQ_OQ>($a, $b)
        };
        (avx2_f32, le, $a:expr, $b:expr) => {
            _mm256_cmp_ps::<_CMP_LE_OQ>($a, $b)
        };
        (avx2_f32, ge, $a:expr, $b:expr) => {
            _mm256_cmp_ps::<_CMP_GE_OQ>($a, $b)
        };
        (sse2_f64, eq, $a:expr, $b:expr) => {
            _mm_cmpeq_pd($a, $b)
        };
        (sse2_f64, le, $a:expr, $b:expr) => {
            _mm_cmple_pd($a, $b)
        };
        (sse2_f64, ge, $a:expr, $b:expr) => {
            _mm_cmpge_pd($a, $b)
        };
        (avx2_f64, eq, $a:expr, $b:expr) => {
            _mm256_cmp_pd::<_CMP_EQ_OQ>($a, $b)
        };
        (avx2_f64, le, $a:expr, $b:expr) => {
            _mm256_cmp_pd::<_CMP_LE_OQ>($a, $b)
        };
        (avx2_f64, ge, $a:expr, $b:expr) => {
            _mm256_cmp_pd::<_CMP_GE_OQ>($a, $b)
        };
    }

    macro_rules! define_x86_float_core {
        (
            feature: $feature:literal,
            fn_name: $fn_name:ident,
            kind: $kind:ident,
            t: $t:ty,
            lanes: $lanes:literal,
            load: $load:ident,
            set1: $set1:ident,
            movemask: $movemask:ident,
            and: $and:ident,
            or: $or:ident
        ) => {
            #[target_feature(enable = $feature)]
            #[inline(never)]
            fn $fn_name(values: &[$t], norm: NormFloat<'_, $t>, out: &mut [u64]) {
                let n_words = values.len().div_ceil(64);
                assert!(out.len() >= n_words);
                let (blocks, tail) = values.as_chunks::<64>();
                macro_rules! match_blk {
                    ($blk:expr, $x:ident => $op:expr) => {{
                        let (chunks, _) = $blk.as_chunks::<$lanes>();
                        let mut word = 0u64;
                        for (j, chunk) in chunks.iter().enumerate() {
                            let $x = $load(chunk);
                            word |= ($movemask($op) as u32 as u64) << (j * $lanes);
                        }
                        word
                    }};
                }
                match norm {
                    NormFloat::Eq { val, inv } => {
                        let c = $set1(val);
                        let mask = inv_mask(inv);
                        for (dst, blk) in out[..blocks.len()].iter_mut().zip(blocks) {
                            *dst = match_blk!(blk, x => x86_fcmp!($kind, eq, x, c)) ^ mask;
                        }
                    }
                    NormFloat::BetweenInc { lo, hi } => {
                        let vlo = $set1(lo);
                        let vhi = $set1(hi);
                        for (dst, blk) in out[..blocks.len()].iter_mut().zip(blocks) {
                            *dst = match_blk!(
                                blk,
                                x => $and(
                                    x86_fcmp!($kind, ge, x, vlo),
                                    x86_fcmp!($kind, le, x, vhi)
                                )
                            );
                        }
                    }
                    NormFloat::SmallIn { set, inv } => {
                        let k = set.len();
                        let mask = inv_mask(inv);
                        let mut cs = [$set1(set[0]); SMALL_IN_MAX];
                        for i in 1..k {
                            cs[i] = $set1(set[i]);
                        }
                        for (dst, blk) in out[..blocks.len()].iter_mut().zip(blocks) {
                            let w = match_blk!(blk, x => {
                                let mut eq = x86_fcmp!($kind, eq, x, cs[0]);
                                for c in &cs[1..k] {
                                    eq = $or(eq, x86_fcmp!($kind, eq, x, *c));
                                }
                                eq
                            });
                            *dst = w ^ mask;
                        }
                    }
                    _ => unreachable!(),
                }
                if !tail.is_empty() {
                    out[blocks.len()] = tail_float(tail, norm);
                }
            }
        };
    }

    define_x86_float_core!(
        feature: "sse2",
        fn_name: sse2_f32_impl,
        kind: sse2_f32,
        t: f32,
        lanes: 4,
        load: load_sse2_f32,
        set1: _mm_set1_ps,
        movemask: _mm_movemask_ps,
        and: _mm_and_ps,
        or: _mm_or_ps
    );
    define_x86_float_core!(
        feature: "avx2",
        fn_name: avx2_f32,
        kind: avx2_f32,
        t: f32,
        lanes: 8,
        load: load_avx2_f32,
        set1: _mm256_set1_ps,
        movemask: _mm256_movemask_ps,
        and: _mm256_and_ps,
        or: _mm256_or_ps
    );
    define_x86_float_core!(
        feature: "sse2",
        fn_name: sse2_f64_impl,
        kind: sse2_f64,
        t: f64,
        lanes: 2,
        load: load_sse2_f64,
        set1: _mm_set1_pd,
        movemask: _mm_movemask_pd,
        and: _mm_and_pd,
        or: _mm_or_pd
    );
    define_x86_float_core!(
        feature: "avx2",
        fn_name: avx2_f64,
        kind: avx2_f64,
        t: f64,
        lanes: 4,
        load: load_avx2_f64,
        set1: _mm256_set1_pd,
        movemask: _mm256_movemask_pd,
        and: _mm256_and_pd,
        or: _mm256_or_pd
    );

    pub(super) fn match_f32(values: &[f32], pred: PrimPred<'_, f32>, out: &mut [u64]) {
        let norm = norm_f32(pred);
        match norm {
            NormFloat::AlwaysFalse => fill_const_words(values.len(), false, out),
            NormFloat::AlwaysTrue => fill_const_words(values.len(), true, out),
            NormFloat::LargeIn { set, inv } => {
                match_words_scalar(values, out, |v| set.contains(&v) ^ inv);
            }
            _ => run_x86(values.len(), X86Job::F32(values, norm, out)),
        }
    }

    #[cfg(test)]
    pub(super) fn sse2_f64(values: &[f64], norm: NormFloat<'_, f64>, out: &mut [u64]) {
        run_x86(0, X86Job::F64(values, norm, out));
    }

    pub(super) fn match_f64(values: &[f64], pred: PrimPred<'_, f64>, out: &mut [u64]) {
        let norm = norm_f64(pred);
        match norm {
            NormFloat::AlwaysFalse => fill_const_words(values.len(), false, out),
            NormFloat::AlwaysTrue => fill_const_words(values.len(), true, out),
            NormFloat::LargeIn { set, inv } => {
                match_words_scalar(values, out, |v| set.contains(&v) ^ inv);
            }
            _ => run_x86(values.len(), X86Job::F64(values, norm, out)),
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon {
    use std::arch::aarch64::{
        float32x4_t, float64x2_t, uint8x16_t, uint16x8_t, uint32x4_t, uint64x2_t, vandq_u32,
        vandq_u64, vceqq_f32, vceqq_f64, vceqq_u8, vceqq_u16, vceqq_u32, vceqq_u64, vcgeq_f32,
        vcgeq_f64, vcleq_f32, vcleq_f64, vcleq_u8, vcleq_u16, vcleq_u32, vcleq_u64, vcombine_u64,
        vcreate_u64, vdupq_n_f32, vdupq_n_f64, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, vdupq_n_u64,
        vorrq_u8, vorrq_u16, vorrq_u32, vorrq_u64, vreinterpretq_f32_u64, vreinterpretq_f64_u64,
        vreinterpretq_u8_u16, vreinterpretq_u16_u32, vreinterpretq_u16_u64, vreinterpretq_u32_u64,
        vsubq_u8, vsubq_u16, vsubq_u32, vsubq_u64, vuzp1q_u8, vuzp1q_u16, vuzp1q_u32,
    };

    use super::{
        NormFloat, NormIntU, PrimPred, SMALL_IN_MAX, cast_slice_bits, fill_const_words,
        match_words_scalar, norm_f32, norm_f64, tail_float, tail_u8, tail_u16, tail_u32, tail_u64,
    };
    use crate::simd::neon::{load_u8x16, load_u64x2, pack4_u8_to_u64};

    #[inline(always)]
    fn inv_mask(inv: bool) -> u64 {
        u64::from(inv).wrapping_neg()
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_u16x8(b: &[u16; 8]) -> uint16x8_t {
        let (bytes, _) = par1_ir::Pod::as_pod_bytes(b).as_chunks::<16>();
        vreinterpretq_u16_u64(load_u64x2(&bytes[0]))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_u32x4(b: &[u32; 4]) -> uint32x4_t {
        let (bytes, _) = par1_ir::Pod::as_pod_bytes(b).as_chunks::<16>();
        vreinterpretq_u32_u64(load_u64x2(&bytes[0]))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_u64x2_vals(b: &[u64; 2]) -> uint64x2_t {
        vcombine_u64(vcreate_u64(b[0]), vcreate_u64(b[1]))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_f32x4(b: &[f32; 4]) -> float32x4_t {
        let (bytes, _) = par1_ir::Pod::as_pod_bytes(b).as_chunks::<16>();
        vreinterpretq_f32_u64(load_u64x2(&bytes[0]))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_f64x2(b: &[f64; 2]) -> float64x2_t {
        let (bytes, _) = par1_ir::Pod::as_pod_bytes(b).as_chunks::<16>();
        vreinterpretq_f64_u64(load_u64x2(&bytes[0]))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn narrow2_u16(a: uint16x8_t, b: uint16x8_t) -> uint8x16_t {
        vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn narrow4_u32(a: uint32x4_t, b: uint32x4_t, c: uint32x4_t, d: uint32x4_t) -> uint8x16_t {
        let ab = vuzp1q_u16(vreinterpretq_u16_u32(a), vreinterpretq_u16_u32(b));
        let cd = vuzp1q_u16(vreinterpretq_u16_u32(c), vreinterpretq_u16_u32(d));
        vuzp1q_u8(vreinterpretq_u8_u16(ab), vreinterpretq_u8_u16(cd))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn narrow8_u64(v: [uint64x2_t; 8]) -> uint8x16_t {
        let a = vuzp1q_u32(vreinterpretq_u32_u64(v[0]), vreinterpretq_u32_u64(v[1]));
        let b = vuzp1q_u32(vreinterpretq_u32_u64(v[2]), vreinterpretq_u32_u64(v[3]));
        let c = vuzp1q_u32(vreinterpretq_u32_u64(v[4]), vreinterpretq_u32_u64(v[5]));
        let d = vuzp1q_u32(vreinterpretq_u32_u64(v[6]), vreinterpretq_u32_u64(v[7]));
        narrow4_u32(a, b, c, d)
    }

    macro_rules! neon_block {
        (w8, $ld:ident, $blk:expr, $x:ident, $op:expr) => {{
            let (c, _) = $blk.as_chunks::<16>();
            let $x = $ld(&c[0]);
            let m0 = $op;
            let $x = $ld(&c[1]);
            let m1 = $op;
            let $x = $ld(&c[2]);
            let m2 = $op;
            let $x = $ld(&c[3]);
            let m3 = $op;
            pack4_u8_to_u64(m0, m1, m2, m3)
        }};
        (w16, $ld:ident, $blk:expr, $x:ident, $op:expr) => {{
            let (c, _) = $blk.as_chunks::<8>();
            let mut q = [vdupq_n_u8(0); 4];
            for (g, dst) in q.iter_mut().enumerate() {
                let $x = $ld(&c[2 * g]);
                let a = $op;
                let $x = $ld(&c[2 * g + 1]);
                let b = $op;
                *dst = narrow2_u16(a, b);
            }
            pack4_u8_to_u64(q[0], q[1], q[2], q[3])
        }};
        (w32, $ld:ident, $blk:expr, $x:ident, $op:expr) => {{
            let (c, _) = $blk.as_chunks::<4>();
            let mut q = [vdupq_n_u8(0); 4];
            for (g, dst) in q.iter_mut().enumerate() {
                let base = g * 4;
                let $x = $ld(&c[base]);
                let a = $op;
                let $x = $ld(&c[base + 1]);
                let b = $op;
                let $x = $ld(&c[base + 2]);
                let cc = $op;
                let $x = $ld(&c[base + 3]);
                let d = $op;
                *dst = narrow4_u32(a, b, cc, d);
            }
            pack4_u8_to_u64(q[0], q[1], q[2], q[3])
        }};
        (w64, $ld:ident, $blk:expr, $x:ident, $op:expr) => {{
            let (c, _) = $blk.as_chunks::<2>();
            let mut q = [vdupq_n_u8(0); 4];
            for (g, dst) in q.iter_mut().enumerate() {
                let base = g * 8;
                let $x = $ld(&c[base]);
                let v0 = $op;
                let $x = $ld(&c[base + 1]);
                let v1 = $op;
                let $x = $ld(&c[base + 2]);
                let v2 = $op;
                let $x = $ld(&c[base + 3]);
                let v3 = $op;
                let $x = $ld(&c[base + 4]);
                let v4 = $op;
                let $x = $ld(&c[base + 5]);
                let v5 = $op;
                let $x = $ld(&c[base + 6]);
                let v6 = $op;
                let $x = $ld(&c[base + 7]);
                let v7 = $op;
                *dst = narrow8_u64([v0, v1, v2, v3, v4, v5, v6, v7]);
            }
            pack4_u8_to_u64(q[0], q[1], q[2], q[3])
        }};
    }

    macro_rules! impl_neon_int_width {
        (
            $width:ident, $core:ident, $run_core:ident, $tail:ident,
            $st:ty, $match_s:ident, $norm_s:ident,
            $ut:ty, $match_u:ident, $norm_u:ident,
            $ld:ident, $dup:ident, $sub:ident, $eq:ident, $le:ident, $or:ident
        ) => {
            #[target_feature(enable = "neon")]
            #[inline(never)]
            fn $core(values: &[$ut], norm: NormIntU<'_, $ut>, out: &mut [u64]) {
                match norm {
                    NormIntU::AlwaysFalse => {
                        fill_const_words(values.len(), false, out);
                        return;
                    }
                    NormIntU::AlwaysTrue => {
                        fill_const_words(values.len(), true, out);
                        return;
                    }
                    _ => {}
                }
                let n_words = values.len().div_ceil(64);
                assert!(out.len() >= n_words);
                let (blocks, tail) = values.as_chunks::<64>();
                match norm {
                    NormIntU::Eq { val, inv } => {
                        let c = $dup(val);
                        let mask = inv_mask(inv);
                        for (dst, blk) in out[..blocks.len()].iter_mut().zip(blocks) {
                            *dst = neon_block!($width, $ld, blk, x, $eq(x, c)) ^ mask;
                        }
                    }
                    NormIntU::Range { lo, span } => {
                        let vlo = $dup(lo);
                        let vspan = $dup(span);
                        for (dst, blk) in out[..blocks.len()].iter_mut().zip(blocks) {
                            *dst = neon_block!($width, $ld, blk, x, $le($sub(x, vlo), vspan));
                        }
                    }
                    NormIntU::SmallIn { set, inv } => {
                        let k = set.len();
                        let mask = inv_mask(inv);
                        let mut cs = [$dup(set[0]); SMALL_IN_MAX];
                        for i in 1..k {
                            cs[i] = $dup(set[i]);
                        }
                        for (dst, blk) in out[..blocks.len()].iter_mut().zip(blocks) {
                            *dst = neon_block!($width, $ld, blk, x, {
                                let mut eq = $eq(x, cs[0]);
                                for c in &cs[1..k] {
                                    eq = $or(eq, $eq(x, *c));
                                }
                                eq
                            }) ^ mask;
                        }
                    }
                    _ => unreachable!(),
                }
                if !tail.is_empty() {
                    out[blocks.len()] = $tail(tail, norm);
                }
            }
            pub(super) fn $match_s(values: &[$st], pred: PrimPred<'_, $st>, out: &mut [u64]) {
                let norm = super::$norm_s(pred);
                if let NormIntU::LargeIn { inv } = norm {
                    let (PrimPred::In(set) | PrimPred::NotIn(set)) = pred else {
                        unreachable!()
                    };
                    match_words_scalar(values, out, |v| set.binary_search(&v).is_ok() ^ inv);
                    return;
                }
                $run_core(cast_slice_bits::<$st, $ut>(values), norm, out);
            }
            pub(super) fn $match_u(values: &[$ut], pred: PrimPred<'_, $ut>, out: &mut [u64]) {
                let norm = super::$norm_u(pred);
                if let NormIntU::LargeIn { inv } = norm {
                    let (PrimPred::In(set) | PrimPred::NotIn(set)) = pred else {
                        unreachable!()
                    };
                    match_words_scalar(values, out, |v| set.binary_search(&v).is_ok() ^ inv);
                    return;
                }
                $run_core(values, norm, out);
            }
        };
    }

    impl_neon_int_width!(
        w8, core_u8, run_u8, tail_u8, i8, match_i8, norm_i8, u8, match_u8, norm_u8, load_u8x16,
        vdupq_n_u8, vsubq_u8, vceqq_u8, vcleq_u8, vorrq_u8
    );
    impl_neon_int_width!(
        w16,
        core_u16,
        run_u16,
        tail_u16,
        i16,
        match_i16,
        norm_i16,
        u16,
        match_u16,
        norm_u16,
        load_u16x8,
        vdupq_n_u16,
        vsubq_u16,
        vceqq_u16,
        vcleq_u16,
        vorrq_u16
    );
    impl_neon_int_width!(
        w32,
        core_u32,
        run_u32,
        tail_u32,
        i32,
        match_i32,
        norm_i32,
        u32,
        match_u32,
        norm_u32,
        load_u32x4,
        vdupq_n_u32,
        vsubq_u32,
        vceqq_u32,
        vcleq_u32,
        vorrq_u32
    );
    impl_neon_int_width!(
        w64,
        core_u64,
        run_u64,
        tail_u64,
        i64,
        match_i64,
        norm_i64,
        u64,
        match_u64,
        norm_u64,
        load_u64x2_vals,
        vdupq_n_u64,
        vsubq_u64,
        vceqq_u64,
        vcleq_u64,
        vorrq_u64
    );

    enum NeonJob<'a, 'b> {
        U8(&'a [u8], NormIntU<'a, u8>, &'b mut [u64]),
        U16(&'a [u16], NormIntU<'a, u16>, &'b mut [u64]),
        U32(&'a [u32], NormIntU<'a, u32>, &'b mut [u64]),
        U64(&'a [u64], NormIntU<'a, u64>, &'b mut [u64]),
        F32(&'a [f32], PrimPred<'a, f32>, &'b mut [u64]),
        F64(&'a [f64], PrimPred<'a, f64>, &'b mut [u64]),
    }

    #[inline(always)]
    #[expect(unsafe_code, reason = "baseline NEON target_feature dispatch")]
    fn run_neon(job: NeonJob<'_, '_>) {
        // SAFETY: [cpu-feature] baseline NEON is enabled by cfg.
        unsafe {
            match job {
                NeonJob::U8(v, n, o) => core_u8(v, n, o),
                NeonJob::U16(v, n, o) => core_u16(v, n, o),
                NeonJob::U32(v, n, o) => core_u32(v, n, o),
                NeonJob::U64(v, n, o) => core_u64(v, n, o),
                NeonJob::F32(v, p, o) => core_f32(v, p, o),
                NeonJob::F64(v, p, o) => core_f64(v, p, o),
            }
        }
    }

    fn run_u8(values: &[u8], norm: NormIntU<'_, u8>, out: &mut [u64]) {
        run_neon(NeonJob::U8(values, norm, out));
    }

    fn run_u16(values: &[u16], norm: NormIntU<'_, u16>, out: &mut [u64]) {
        run_neon(NeonJob::U16(values, norm, out));
    }

    fn run_u32(values: &[u32], norm: NormIntU<'_, u32>, out: &mut [u64]) {
        run_neon(NeonJob::U32(values, norm, out));
    }

    fn run_u64(values: &[u64], norm: NormIntU<'_, u64>, out: &mut [u64]) {
        run_neon(NeonJob::U64(values, norm, out));
    }

    macro_rules! impl_neon_float {
        ($width:ident, $core:ident, $norm_fn:ident, $t:ty, $ld:ident, $dup:ident, $eq:ident, $le:ident, $ge:ident, $and:ident, $or:ident) => {
            #[target_feature(enable = "neon")]
            #[inline(never)]
            fn $core(values: &[$t], pred: PrimPred<'_, $t>, out: &mut [u64]) {
                let norm = $norm_fn(pred);
                match norm {
                    NormFloat::AlwaysFalse => {
                        fill_const_words(values.len(), false, out);
                        return;
                    }
                    NormFloat::AlwaysTrue => {
                        fill_const_words(values.len(), true, out);
                        return;
                    }
                    NormFloat::LargeIn { set, inv } => {
                        match_words_scalar(values, out, |v| set.contains(&v) ^ inv);
                        return;
                    }
                    _ => {}
                }
                let n_words = values.len().div_ceil(64);
                assert!(out.len() >= n_words);
                let (blocks, tail) = values.as_chunks::<64>();
                match norm {
                    NormFloat::Eq { val, inv } => {
                        let c = $dup(val);
                        let mask = inv_mask(inv);
                        for (dst, blk) in out[..blocks.len()].iter_mut().zip(blocks) {
                            *dst = neon_block!($width, $ld, blk, x, $eq(x, c)) ^ mask;
                        }
                    }
                    NormFloat::BetweenInc { lo, hi } => {
                        let (vlo, vhi) = ($dup(lo), $dup(hi));
                        for (dst, blk) in out[..blocks.len()].iter_mut().zip(blocks) {
                            *dst = neon_block!($width, $ld, blk, x, $and($ge(x, vlo), $le(x, vhi)));
                        }
                    }
                    NormFloat::SmallIn { set, inv } => {
                        let k = set.len();
                        let mask = inv_mask(inv);
                        let mut cs = [$dup(set[0]); SMALL_IN_MAX];
                        for i in 1..k {
                            cs[i] = $dup(set[i]);
                        }
                        for (dst, blk) in out[..blocks.len()].iter_mut().zip(blocks) {
                            *dst = neon_block!($width, $ld, blk, x, {
                                let mut eq = $eq(x, cs[0]);
                                for c in &cs[1..k] {
                                    eq = $or(eq, $eq(x, *c));
                                }
                                eq
                            }) ^ mask;
                        }
                    }
                    _ => unreachable!(),
                }
                if !tail.is_empty() {
                    out[blocks.len()] = tail_float(tail, norm);
                }
            }
        };
    }

    impl_neon_float!(
        w32,
        core_f32,
        norm_f32,
        f32,
        load_f32x4,
        vdupq_n_f32,
        vceqq_f32,
        vcleq_f32,
        vcgeq_f32,
        vandq_u32,
        vorrq_u32
    );
    impl_neon_float!(
        w64,
        core_f64,
        norm_f64,
        f64,
        load_f64x2,
        vdupq_n_f64,
        vceqq_f64,
        vcleq_f64,
        vcgeq_f64,
        vandq_u64,
        vorrq_u64
    );

    pub(super) fn match_f32(values: &[f32], pred: PrimPred<'_, f32>, out: &mut [u64]) {
        run_neon(NeonJob::F32(values, pred, out));
    }

    pub(super) fn match_f64(values: &[f64], pred: PrimPred<'_, f64>, out: &mut [u64]) {
        run_neon(NeonJob::F64(values, pred, out));
    }
}

macro_rules! impl_match_primitive {
    ($t:ty, $fn_name:ident, $scalar:ident) => {
        impl MatchPrimitive for $t {
            #[inline]
            fn match_words_into(values: &[Self], pred: PrimPred<'_, Self>, out: &mut [u64]) {
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                {
                    x86::$fn_name(values, pred, out);
                }
                #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
                {
                    neon::$fn_name(values, pred, out);
                }
                #[cfg(not(any(
                    all(target_arch = "x86_64", not(miri)),
                    all(target_arch = "aarch64", target_feature = "neon", not(miri))
                )))]
                {
                    match_words_scalar(values, out, |v| $scalar(v, pred));
                }
            }
        }
    };
}

impl_match_primitive!(i8, match_i8, match_int_scalar);
impl_match_primitive!(u8, match_u8, match_int_scalar);
impl_match_primitive!(i16, match_i16, match_int_scalar);
impl_match_primitive!(u16, match_u16, match_int_scalar);
impl_match_primitive!(i32, match_i32, match_int_scalar);
impl_match_primitive!(u32, match_u32, match_int_scalar);
impl_match_primitive!(i64, match_i64, match_int_scalar);
impl_match_primitive!(u64, match_u64, match_int_scalar);
impl_match_primitive!(f32, match_f32, match_float_scalar);
impl_match_primitive!(f64, match_f64, match_float_scalar);

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::test_sizes::{StdRng, or_miri};

    fn check_int<T: MatchPrimitive + Ord + std::fmt::Debug>(
        all_values: &[T],
        edges: &[T],
        label: &str,
    ) {
        let mut preds: Vec<(String, PrimPred<'_, T>)> = Vec::new();
        let miri_edges = [edges[0], edges[edges.len() - 1]];
        let active_edges = or_miri(edges, &miri_edges[..]);
        for &e in active_edges {
            preds.push((format!("Eq({e:?})"), PrimPred::Eq(e)));
            preds.push((format!("NotEq({e:?})"), PrimPred::NotEq(e)));
            preds.push((format!("Lt({e:?})"), PrimPred::Lt(e)));
            preds.push((format!("LtEq({e:?})"), PrimPred::LtEq(e)));
            preds.push((format!("Gt({e:?})"), PrimPred::Gt(e)));
            preds.push((format!("GtEq({e:?})"), PrimPred::GtEq(e)));
        }
        let pairs = [
            (edges[0], edges[edges.len() - 1]),
            (edges[edges.len() - 1], edges[0]),
            (edges[1], edges[edges.len() - 2]),
            (edges[2], edges[2]),
        ];
        let active_pairs = or_miri(&pairs[..], &pairs[..1]);
        for &(lo, hi) in active_pairs {
            for lo_inc in [false, true] {
                for hi_inc in [false, true] {
                    preds.push((
                        format!("Between({lo:?},{lo_inc},{hi:?},{hi_inc})"),
                        PrimPred::Between {
                            lo,
                            lo_inc,
                            hi,
                            hi_inc,
                        },
                    ));
                }
            }
        }
        let mut sets: Vec<Vec<T>> = Vec::new();
        let set_sizes = or_miri(
            &[0usize, 1, 2, 3, 4, 7, 8, 9, 13][..],
            &[0usize, 1, 8, 9][..],
        );
        for &sz in set_sizes {
            let mut s: Vec<T> = all_values.iter().step_by(7).take(sz).copied().collect();
            s.sort();
            s.dedup();
            sets.push(s);
        }
        for s in &sets {
            preds.push((format!("In({})", s.len()), PrimPred::In(s.as_slice())));
            preds.push((format!("NotIn({})", s.len()), PrimPred::NotIn(s.as_slice())));
        }

        let lens = or_miri(
            &[
                0usize, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 259,
            ][..],
            &[0usize, 1, 65][..],
        );
        for &len in lens {
            let slice = &all_values[..len];
            let n_words = len.div_ceil(64);
            let mut got = vec![0u64; n_words];
            let mut exp = vec![0u64; n_words];
            for (name, pred) in &preds {
                got.fill(0xDEAD_BEEF);
                T::match_words_into(slice, *pred, &mut got);
                match_words_scalar(slice, &mut exp, |v| match_int_scalar(v, *pred));
                assert_eq!(got, exp, "{label} {name} len={len}");
            }
        }
    }

    #[test]
    fn simd_compare_and_small_in_int_differential() {
        let mut rng = crate::test_sizes::StdRng::seed_from_u64(0xB1_51BD_F117);
        let n = crate::test_sizes::or_miri(300usize, 70usize);

        let mut v_i8: Vec<i8> = vec![i8::MIN, i8::MIN + 1, -1, 0, 1, i8::MAX - 1, i8::MAX];
        v_i8.extend((0..n).map(|_| rng.random::<i8>()));
        check_int(
            &v_i8,
            or_miri(
                &[i8::MIN, -1, 0, 1, i8::MAX][..],
                &[i8::MIN, 0, i8::MAX][..],
            ),
            "i8",
        );

        let mut v_u8: Vec<u8> = vec![0, 1, 127, 128, 254, 255];
        v_u8.extend((0..n).map(|_| rng.random::<u8>()));
        check_int(
            &v_u8,
            or_miri(&[0, 1, 127, 128, 255][..], &[0, 128, 255][..]),
            "u8",
        );

        let mut v_i16: Vec<i16> = vec![i16::MIN, i16::MIN + 1, -1, 0, 1, i16::MAX - 1, i16::MAX];
        v_i16.extend((0..n).map(|_| rng.random::<i16>()));
        check_int(
            &v_i16,
            or_miri(
                &[i16::MIN, -1, 0, 1, i16::MAX][..],
                &[i16::MIN, 0, i16::MAX][..],
            ),
            "i16",
        );

        let mut v_u16: Vec<u16> = vec![0, 1, 0x7FFF, 0x8000, u16::MAX - 1, u16::MAX];
        v_u16.extend((0..n).map(|_| rng.random::<u16>()));
        check_int(
            &v_u16,
            or_miri(
                &[0, 1, 0x7FFF, 0x8000, u16::MAX][..],
                &[0, 0x8000, u16::MAX][..],
            ),
            "u16",
        );

        let mut v_i32: Vec<i32> = vec![i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
        v_i32.extend((0..n).map(|_| rng.random::<i32>()));
        check_int(
            &v_i32,
            or_miri(
                &[i32::MIN, -1, 0, 1, i32::MAX][..],
                &[i32::MIN, 0, i32::MAX][..],
            ),
            "i32",
        );

        let mut v_u32: Vec<u32> = vec![0, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX - 1, u32::MAX];
        v_u32.extend((0..n).map(|_| rng.random::<u32>()));
        check_int(
            &v_u32,
            or_miri(
                &[0, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX][..],
                &[0, 0x8000_0000, u32::MAX][..],
            ),
            "u32",
        );

        let mut v_i64: Vec<i64> = vec![
            i64::MIN,
            i64::MIN + 1,
            -1,
            0,
            1,
            (1i64 << 32) - 1,
            1i64 << 32,
            -(1i64 << 32),
            i64::MAX - 1,
            i64::MAX,
        ];
        v_i64.extend((0..n).map(|_| rng.random::<i64>()));
        check_int(
            &v_i64,
            or_miri(
                &[i64::MIN, -(1i64 << 32), -1, 0, 1, 1i64 << 32, i64::MAX][..],
                &[i64::MIN, 0, i64::MAX][..],
            ),
            "i64",
        );

        let mut v_u64: Vec<u64> = vec![
            0,
            1,
            u32::MAX as u64,
            1u64 << 32,
            (1u64 << 63) - 1,
            1u64 << 63,
            u64::MAX - 1,
            u64::MAX,
        ];
        v_u64.extend((0..n).map(|_| rng.random::<u64>()));
        check_int(
            &v_u64,
            or_miri(
                &[0, 1, u32::MAX as u64, 1u64 << 63, u64::MAX][..],
                &[0, 1u64 << 63, u64::MAX][..],
            ),
            "u64",
        );
    }

    #[test]
    fn simd_compare_and_small_in_float_nan_and_signed_zero_differential() {
        let mut rng = StdRng::seed_from_u64(0xB1_F10A_7000);
        let n = or_miri(300usize, 70usize);
        let lens: &[usize] = or_miri(&[0, 1, 7, 16, 63, 64, 65, 129, 259], &[0, 1, 64, 65]);
        let f32_vals: Vec<f32> = (0..n)
            .map(|i| match i % 11 {
                0 => -0.0f32,
                1 => 0.0f32,
                2 => f32::NAN,
                3 => f32::from_bits(0x7FC0_1234),
                4 => f32::from_bits(0xFFC0_5678), // negative NaN
                5 => f32::NEG_INFINITY,
                6 => f32::INFINITY,
                7 => f32::MIN_POSITIVE,
                8 => -f32::MIN_POSITIVE,
                9 => 1.5,
                _ => rng.random_range(-100.0f32..100.0f32),
            })
            .collect();
        let f32_edges: &[f32] = or_miri(
            &[
                f32::NEG_INFINITY,
                -1.5,
                -0.0,
                0.0,
                1.5,
                f32::INFINITY,
                f32::NAN,
            ],
            &[f32::NEG_INFINITY, -0.0, 1.5, f32::NAN],
        );
        let f32_sets: [Vec<f32>; 5] = [
            vec![],
            vec![0.0],
            vec![f32::NAN],
            vec![-0.0, 1.5, f32::INFINITY, f32::NAN],
            vec![-10.0, -0.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        ];
        let active_f32_sets = or_miri(&f32_sets[..], &f32_sets[2..]);
        for &len in lens {
            let slice = &f32_vals[..len];
            let nw = len.div_ceil(64);
            let mut got = vec![0u64; nw];
            let mut exp = vec![0u64; nw];
            for &e in f32_edges {
                for pred in [
                    PrimPred::Eq(e),
                    PrimPred::NotEq(e),
                    PrimPred::Lt(e),
                    PrimPred::LtEq(e),
                    PrimPred::Gt(e),
                    PrimPred::GtEq(e),
                    PrimPred::NotNan,
                ] {
                    f32::match_words_into(slice, pred, &mut got);
                    match_words_scalar(slice, &mut exp, |v| match_float_scalar(v, pred));
                    assert_eq!(got, exp, "f32 {pred:?} len={len}");
                }
            }
            for lo_inc in [false, true] {
                for hi_inc in [false, true] {
                    let pred = PrimPred::Between {
                        lo: -0.0,
                        lo_inc,
                        hi: 1.5,
                        hi_inc,
                    };
                    f32::match_words_into(slice, pred, &mut got);
                    match_words_scalar(slice, &mut exp, |v| match_float_scalar(v, pred));
                    assert_eq!(got, exp, "f32 {pred:?} len={len}");
                }
            }
            for s in active_f32_sets {
                for pred in [PrimPred::In(s.as_slice()), PrimPred::NotIn(s.as_slice())] {
                    f32::match_words_into(slice, pred, &mut got);
                    match_words_scalar(slice, &mut exp, |v| match_float_scalar(v, pred));
                    assert_eq!(got, exp, "f32 {pred:?} len={len}");
                }
            }
        }

        let f64_vals: Vec<f64> = (0..n)
            .map(|i| match i % 11 {
                0 => -0.0f64,
                1 => 0.0f64,
                2 => f64::NAN,
                3 => f64::from_bits(0x7FF8_0000_0000_1234),
                4 => f64::from_bits(0xFFF8_0000_0000_5678),
                5 => f64::NEG_INFINITY,
                6 => f64::INFINITY,
                7 => f64::MIN_POSITIVE,
                8 => -f64::MIN_POSITIVE,
                9 => 1.5,
                _ => rng.random_range(-100.0f64..100.0f64),
            })
            .collect();
        let f64_edges: &[f64] = or_miri(
            &[
                f64::NEG_INFINITY,
                -1.5,
                -0.0,
                0.0,
                1.5,
                f64::INFINITY,
                f64::NAN,
            ],
            &[f64::NEG_INFINITY, -0.0, 1.5, f64::NAN],
        );
        let f64_sets: [Vec<f64>; 5] = [
            vec![],
            vec![0.0],
            vec![f64::NAN],
            vec![-0.0, 1.5, f64::INFINITY, f64::NAN],
            vec![-10.0, -0.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        ];
        let active_f64_sets = or_miri(&f64_sets[..], &f64_sets[2..]);
        for &len in lens {
            let slice = &f64_vals[..len];
            let nw = len.div_ceil(64);
            let mut got = vec![0u64; nw];
            let mut exp = vec![0u64; nw];
            for &e in f64_edges {
                for pred in [
                    PrimPred::Eq(e),
                    PrimPred::NotEq(e),
                    PrimPred::Lt(e),
                    PrimPred::LtEq(e),
                    PrimPred::Gt(e),
                    PrimPred::GtEq(e),
                    PrimPred::NotNan,
                ] {
                    f64::match_words_into(slice, pred, &mut got);
                    match_words_scalar(slice, &mut exp, |v| match_float_scalar(v, pred));
                    assert_eq!(got, exp, "f64 {pred:?} len={len}");
                }
            }
            for lo_inc in [false, true] {
                for hi_inc in [false, true] {
                    let pred = PrimPred::Between {
                        lo: -0.0,
                        lo_inc,
                        hi: 1.5,
                        hi_inc,
                    };
                    f64::match_words_into(slice, pred, &mut got);
                    match_words_scalar(slice, &mut exp, |v| match_float_scalar(v, pred));
                    assert_eq!(got, exp, "f64 {pred:?} len={len}");
                }
            }
            for s in active_f64_sets {
                for pred in [PrimPred::In(s.as_slice()), PrimPred::NotIn(s.as_slice())] {
                    f64::match_words_into(slice, pred, &mut got);
                    match_words_scalar(slice, &mut exp, |v| match_float_scalar(v, pred));
                    assert_eq!(got, exp, "f64 {pred:?} len={len}");
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[test]
    fn x86_sse2_direct_differential() {
        let mut rng = StdRng::seed_from_u64(0x55E2_D1FF);
        let v_i32: Vec<i32> = (0..195).map(|_| rng.random()).collect();
        let v_u64: Vec<u64> = (0..195).map(|_| rng.random()).collect();
        let v_f64: Vec<f64> = (0..195)
            .map(|i| match i % 7 {
                0 => -0.0,
                1 => 0.0,
                2 => f64::NAN,
                _ => rng.random_range(-50.0..50.0),
            })
            .collect();
        let mut got = vec![0u64; 4];
        let mut exp = vec![0u64; 4];
        let set_i32 = [v_i32[0], v_i32[17], v_i32[64], v_i32[128]];
        for pred in [
            PrimPred::Eq(v_i32[10]),
            PrimPred::Lt(0),
            PrimPred::Between {
                lo: -1000,
                lo_inc: true,
                hi: 1000,
                hi_inc: false,
            },
            PrimPred::In(&set_i32),
            PrimPred::NotIn(&set_i32),
        ] {
            x86::sse2_u32(cast_slice_bits(&v_i32), norm_i32(pred), &mut got);
            match_words_scalar(&v_i32, &mut exp, |v| match_int_scalar(v, pred));
            assert_eq!(got, exp);
        }
        let set_u64 = [v_u64[1], v_u64[33], v_u64[99]];
        for pred in [
            PrimPred::Gt(1u64 << 63),
            PrimPred::LtEq(u64::MAX / 2),
            PrimPred::In(&set_u64),
        ] {
            x86::sse2_u64(&v_u64, norm_u64(pred), &mut got);
            match_words_scalar(&v_u64, &mut exp, |v| match_int_scalar(v, pred));
            assert_eq!(got, exp);
        }
        for pred in [
            PrimPred::Eq(-0.0),
            PrimPred::NotEq(0.0),
            PrimPred::Between {
                lo: -10.0,
                lo_inc: false,
                hi: 10.0,
                hi_inc: true,
            },
            PrimPred::NotNan,
        ] {
            x86::sse2_f64(&v_f64, norm_f64(pred), &mut got);
            match_words_scalar(&v_f64, &mut exp, |v| match_float_scalar(v, pred));
            assert_eq!(got, exp);
        }
    }

    #[test]
    fn shifted_signed_range_formula_matches_exhaustive_i8_and_u8() {
        let i8_bounds: Vec<i8> = if cfg!(miri) {
            vec![
                i8::MIN,
                i8::MIN + 1,
                -64,
                -1,
                0,
                1,
                64,
                i8::MAX - 1,
                i8::MAX,
            ]
        } else {
            (i8::MIN..=i8::MAX).collect()
        };
        for (i, &lo) in i8_bounds.iter().enumerate() {
            for &hi in &i8_bounds[i..] {
                let pred = PrimPred::Between {
                    lo,
                    lo_inc: true,
                    hi,
                    hi_inc: true,
                };
                let norm = norm_i8(pred);
                for x in i8::MIN..=i8::MAX {
                    let want = x >= lo && x <= hi;
                    let got = match norm {
                        NormIntU::AlwaysTrue => true,
                        NormIntU::AlwaysFalse => false,
                        NormIntU::Eq { val, inv } => ((x as u8) == val) ^ inv,
                        NormIntU::Range { lo, span } => {
                            let shift = (lo as i8) ^ i8::MIN;
                            let limit = (span as i8) ^ i8::MIN;
                            let gt = x.wrapping_sub(shift) > limit;
                            !gt
                        }
                        _ => unreachable!(),
                    };
                    assert_eq!(got, want, "i8 lo={lo} hi={hi} x={x}");
                }
            }
        }
        let u8_bounds: Vec<u8> = if cfg!(miri) {
            vec![0, 1, 64, 127, 128, 129, 192, u8::MAX - 1, u8::MAX]
        } else {
            (u8::MIN..=u8::MAX).collect()
        };
        for (i, &lo) in u8_bounds.iter().enumerate() {
            for &hi in &u8_bounds[i..] {
                let pred = PrimPred::Between {
                    lo,
                    lo_inc: true,
                    hi,
                    hi_inc: true,
                };
                let norm = norm_u8(pred);
                for x in u8::MIN..=u8::MAX {
                    let want = x >= lo && x <= hi;
                    let got = match norm {
                        NormIntU::AlwaysTrue => true,
                        NormIntU::AlwaysFalse => false,
                        NormIntU::Eq { val, inv } => (x == val) ^ inv,
                        NormIntU::Range { lo, span } => {
                            let shift = (lo as i8) ^ i8::MIN;
                            let limit = (span as i8) ^ i8::MIN;
                            let gt = (x as i8).wrapping_sub(shift) > limit;
                            !gt
                        }
                        _ => unreachable!(),
                    };
                    assert_eq!(got, want, "u8 lo={lo} hi={hi} x={x}");
                }
            }
        }
    }
}
