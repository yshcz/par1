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
pub trait MatchPrimitive: Copy + Sized {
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
#[derive(Debug, Clone, Copy)]
enum NormIntU<'a, U> {
    AlwaysFalse,
    AlwaysTrue,
    Eq { val: U, inv: bool },
    Range { lo: U, span: U },
    SmallIn { set: &'a [U], inv: bool },
    LargeIn { inv: bool },
}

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
                        const {
                            assert!(size_of::<$t>() == size_of::<$u>());
                            assert!(align_of::<$t>() == align_of::<$u>());
                        }
                        // SAFETY: `$t` and `$u` are primitive integers with
                        // identical size, alignment, and valid bit patterns.
                        let u_set = unsafe {
                            std::slice::from_raw_parts(set.as_ptr().cast::<$u>(), set.len())
                        };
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

impl_norm_int!(norm_i8, i8, u8, i8::cast_unsigned);
impl_norm_int!(norm_u8, u8, u8, std::convert::identity);
impl_norm_int!(norm_i16, i16, u16, i16::cast_unsigned);
impl_norm_int!(norm_u16, u16, u16, std::convert::identity);
impl_norm_int!(norm_i32, i32, u32, i32::cast_unsigned);
impl_norm_int!(norm_u32, u32, u32, std::convert::identity);
impl_norm_int!(norm_i64, i64, u64, i64::cast_unsigned);
impl_norm_int!(norm_u64, u64, u64, std::convert::identity);

/// Normalized IEEE 754 floating-point predicate. Exclusive bounds tighten via
/// `next_up`/`next_down`, half-bounded ranges and `NotNan` become
/// `BetweenInc` against `±INFINITY`, and `NotEq` inverts `Eq` (preserving
/// `NaN != x == true` and `-0.0 == +0.0`).
#[cfg(any(
    test,
    all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))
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
    test,
    all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))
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
    test,
    all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))
))]
impl_norm_float!(norm_f32, f32);
#[cfg(any(
    test,
    all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))
))]
impl_norm_float!(norm_f64, f64);

#[inline]
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
fn cast_slice_bits<A: Copy, B: Copy>(values: &[A]) -> &[B] {
    const {
        assert!(size_of::<A>() == size_of::<B>());
        assert!(align_of::<A>() == align_of::<B>());
    }
    // SAFETY: caller only passes primitive integers of matching size and alignment.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<B>(), values.len()) }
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

/// Evaluates `blocks` (each 64 elements) using `block64`, writing into `out`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(always)]
fn drive_full_blocks64<T: Copy>(
    blocks: &[[T; 64]],
    out: &mut [u64],
    mut block64: impl FnMut(&[T; 64]) -> u64,
) {
    for (dst, block) in out[..blocks.len()].iter_mut().zip(blocks) {
        *dst = block64(block);
    }
}

// ---------------------------------------------------------------------------
// x86_64: baseline SSE2 + runtime-dispatched AVX2
// ---------------------------------------------------------------------------
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "pointers are only passed to unaligned _mm_loadu_si128 / _mm256_loadu_si256"
)]
mod x86 {
    use std::arch::x86_64::{
        __m128i, __m256i, _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_LE_OQ, _mm_and_pd, _mm_and_ps,
        _mm_and_si128, _mm_castsi128_pd, _mm_castsi128_ps, _mm_cmpeq_epi8, _mm_cmpeq_epi16,
        _mm_cmpeq_epi32, _mm_cmpeq_pd, _mm_cmpeq_ps, _mm_cmpge_pd, _mm_cmpge_ps, _mm_cmpgt_epi8,
        _mm_cmpgt_epi16, _mm_cmpgt_epi32, _mm_cmple_pd, _mm_cmple_ps, _mm_loadu_pd, _mm_loadu_ps,
        _mm_loadu_si128, _mm_movemask_epi8, _mm_movemask_pd, _mm_movemask_ps, _mm_or_pd, _mm_or_ps,
        _mm_or_si128, _mm_packs_epi16, _mm_set1_epi8, _mm_set1_epi16, _mm_set1_epi32,
        _mm_set1_epi64x, _mm_set1_pd, _mm_set1_ps, _mm_shuffle_epi32, _mm_sub_epi8, _mm_sub_epi16,
        _mm_sub_epi32, _mm_sub_epi64, _mm_xor_si128, _mm256_and_pd, _mm256_and_ps,
        _mm256_castsi256_pd, _mm256_castsi256_ps, _mm256_cmp_pd, _mm256_cmp_ps, _mm256_cmpeq_epi8,
        _mm256_cmpeq_epi16, _mm256_cmpeq_epi32, _mm256_cmpeq_epi64, _mm256_cmpgt_epi8,
        _mm256_cmpgt_epi16, _mm256_cmpgt_epi32, _mm256_cmpgt_epi64, _mm256_loadu_pd,
        _mm256_loadu_ps, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_movemask_pd,
        _mm256_movemask_ps, _mm256_or_pd, _mm256_or_ps, _mm256_or_si256, _mm256_packs_epi16,
        _mm256_permute4x64_epi64, _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_set1_ps, _mm256_sub_epi8, _mm256_sub_epi16,
        _mm256_sub_epi32, _mm256_sub_epi64,
    };

    use super::{
        NormFloat, NormIntU, PrimPred, SMALL_IN_MAX, cast_slice_bits, fill_const_words,
        match_words_scalar, norm_f32, norm_f64, tail_float, tail_u8, tail_u16, tail_u32, tail_u64,
    };

    #[inline(always)]
    fn inv_mask(inv: bool) -> u64 {
        u64::from(inv).wrapping_neg()
    }

    // --- SSE2 helpers (baseline x86-64, always available) ---

    #[inline(always)]
    unsafe fn sse2_cmpeq_epi64(a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe {
            let eq32 = _mm_cmpeq_epi32(a, b);
            _mm_and_si128(eq32, _mm_shuffle_epi32::<0xB1>(eq32))
        }
    }

    /// Signed 64-bit `a > b` using baseline SSE2 only; result is valid in 32-bit
    /// lanes 1 and 3 (matching `_mm_movemask_pd`).
    #[inline(always)]
    unsafe fn sse2_cmpgt_epi64(a: __m128i, b: __m128i) -> __m128i {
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

    macro_rules! x86_int_block {
        (sse2_8, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<__m128i>();
            let $x = _mm_loadu_si128(ptr);
            let m0 = _mm_movemask_epi8($op) as u32 as u64;
            let $x = _mm_loadu_si128(ptr.add(1));
            let m1 = _mm_movemask_epi8($op) as u32 as u64;
            let $x = _mm_loadu_si128(ptr.add(2));
            let m2 = _mm_movemask_epi8($op) as u32 as u64;
            let $x = _mm_loadu_si128(ptr.add(3));
            let m3 = _mm_movemask_epi8($op) as u32 as u64;
            m0 | (m1 << 16) | (m2 << 32) | (m3 << 48)
        }};
        (avx2_8, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<__m256i>();
            let $x = _mm256_loadu_si256(ptr);
            let m0 = _mm256_movemask_epi8($op) as u32 as u64;
            let $x = _mm256_loadu_si256(ptr.add(1));
            let m1 = _mm256_movemask_epi8($op) as u32 as u64;
            m0 | (m1 << 32)
        }};
        (sse2_16, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<__m128i>();
            let mut word = 0u64;
            for j in 0..4 {
                let $x = _mm_loadu_si128(ptr.add(2 * j));
                let a = $op;
                let $x = _mm_loadu_si128(ptr.add(2 * j + 1));
                let b = $op;
                let packed = _mm_packs_epi16(a, b);
                word |= (_mm_movemask_epi8(packed) as u32 as u64) << (j * 16);
            }
            word
        }};
        (avx2_16, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<__m256i>();
            let $x = _mm256_loadu_si256(ptr);
            let a0 = $op;
            let $x = _mm256_loadu_si256(ptr.add(1));
            let a1 = $op;
            let p0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(a0, a1));
            let m0 = _mm256_movemask_epi8(p0) as u32 as u64;
            let $x = _mm256_loadu_si256(ptr.add(2));
            let b0 = $op;
            let $x = _mm256_loadu_si256(ptr.add(3));
            let b1 = $op;
            let p1 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(b0, b1));
            let m1 = _mm256_movemask_epi8(p1) as u32 as u64;
            m0 | (m1 << 32)
        }};
        (sse2_32, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<__m128i>();
            let mut word = 0u64;
            for j in 0..16 {
                let $x = _mm_loadu_si128(ptr.add(j));
                let bits = _mm_movemask_ps(_mm_castsi128_ps($op)) as u32 as u64;
                word |= bits << (j * 4);
            }
            word
        }};
        (avx2_32, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<__m256i>();
            let mut word = 0u64;
            for j in 0..8 {
                let $x = _mm256_loadu_si256(ptr.add(j));
                let bits = _mm256_movemask_ps(_mm256_castsi256_ps($op)) as u32 as u64;
                word |= bits << (j * 8);
            }
            word
        }};
        (sse2_64, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<__m128i>();
            let mut word = 0u64;
            for j in 0..32 {
                let $x = _mm_loadu_si128(ptr.add(j));
                let bits = _mm_movemask_pd(_mm_castsi128_pd($op)) as u32 as u64;
                word |= bits << (j * 2);
            }
            word
        }};
        (avx2_64, $blk:expr, $x:ident, $op:expr) => {{
            let ptr = $blk.as_ptr().cast::<__m256i>();
            let mut word = 0u64;
            for j in 0..16 {
                let $x = _mm256_loadu_si256(ptr.add(j));
                let bits = _mm256_movemask_pd(_mm256_castsi256_pd($op)) as u32 as u64;
                word |= bits << (j * 4);
            }
            word
        }};
    }

    macro_rules! define_x86_int_core {
        (
            $(#[$meta:meta])*
            vis: $vis:vis,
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
            $(#[$meta])*
            $vis unsafe fn $fn_name(values: &[$ut], norm: NormIntU<'_, $ut>, out: &mut [u64]) {
                let n_words = values.len().div_ceil(64);
                assert!(out.len() >= n_words);
                let (blocks, tail) = values.as_chunks::<64>();
                // SAFETY: target feature verified by caller/attribute; every
                // `blk` from `as_chunks::<64>()` holds 64 elements of `$ut`.
                unsafe {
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
                                *dst = !x86_int_block!(
                                    $block,
                                    blk,
                                    x,
                                    $cmpgt($sub(x, shift), limit)
                                );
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
                #[inline(never)]
                vis: pub(super),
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
                #[target_feature(enable = "avx2")]
                #[inline(never)]
                vis: ,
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
            fn $dispatch_fn(values: &[$ut], norm: NormIntU<'_, $ut>, out: &mut [u64]) {
                match norm {
                    NormIntU::AlwaysFalse => fill_const_words(values.len(), false, out),
                    NormIntU::AlwaysTrue => fill_const_words(values.len(), true, out),
                    _ => {
                        if values.len() >= 64 && std::is_x86_feature_detected!("avx2") {
                            // SAFETY: AVX2 was verified above.
                            unsafe { $avx2_fn(values, norm, out) };
                        } else {
                            // SAFETY: SSE2 is baseline on x86_64.
                            unsafe { $sse2_fn(values, norm, out) };
                        }
                    }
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
        sse2_fn: sse2_u8, avx2_fn: avx2_u8, dispatch_fn: dispatch_u8,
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
        sse2_fn: sse2_u16, avx2_fn: avx2_u16, dispatch_fn: dispatch_u16,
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
        sse2_fn: sse2_u32, avx2_fn: avx2_u32, dispatch_fn: dispatch_u32,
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
        sse2_fn: sse2_u64, avx2_fn: avx2_u64, dispatch_fn: dispatch_u64,
        match_s: match_i64, norm_s: norm_i64,
        match_u: match_u64, norm_u: norm_u64,
        sse2_block: sse2_64, avx2_block: avx2_64,
        sse2_set1: _mm_set1_epi64x, avx2_set1: _mm256_set1_epi64x,
        sse2_sub: _mm_sub_epi64, avx2_sub: _mm256_sub_epi64,
        sse2_eq: sse2_cmpeq_epi64, sse2_gt: sse2_cmpgt_epi64,
        avx2_eq: _mm256_cmpeq_epi64, avx2_gt: _mm256_cmpgt_epi64
    );

    // --- f32 / f64 ---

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
            $(#[$meta:meta])*
            vis: $vis:vis,
            fn_name: $fn_name:ident,
            kind: $kind:ident,
            t: $t:ty,
            iters: $iters:literal,
            lanes: $lanes:literal,
            load: $load:ident,
            set1: $set1:ident,
            movemask: $movemask:ident,
            and: $and:ident,
            or: $or:ident
        ) => {
            $(#[$meta])*
            $vis unsafe fn $fn_name(values: &[$t], norm: NormFloat<'_, $t>, out: &mut [u64]) {
                let n_words = values.len().div_ceil(64);
                assert!(out.len() >= n_words);
                let (blocks, tail) = values.as_chunks::<64>();
                // SAFETY: target feature verified by caller/attribute; every
                // `blk` from `as_chunks::<64>()` holds 64 float lanes.
                unsafe {
                    macro_rules! match_blk {
                        ($blk:expr, $x:ident => $op:expr) => {{
                            let ptr = $blk.as_ptr();
                            let mut word = 0u64;
                            for j in 0..$iters {
                                let $x = $load(ptr.add(j * $lanes));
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
                }
                if !tail.is_empty() {
                    out[blocks.len()] = tail_float(tail, norm);
                }
            }
        };
    }

    macro_rules! define_x86_float {
        (
            match_fn: $match_fn:ident, norm: $norm_fn:ident, t: $t:ty,
            sse2_fn: $sse2_fn:ident, sse2_kind: $sse2_kind:ident,
            sse2_iters: $sse2_iters:literal, sse2_lanes: $sse2_lanes:literal,
            sse2_load: $sse2_load:ident, sse2_set1: $sse2_set1:ident,
            sse2_movemask: $sse2_mm:ident, sse2_and: $sse2_and:ident, sse2_or: $sse2_or:ident,
            avx2_fn: $avx2_fn:ident, avx2_kind: $avx2_kind:ident,
            avx2_iters: $avx2_iters:literal, avx2_lanes: $avx2_lanes:literal,
            avx2_load: $avx2_load:ident, avx2_set1: $avx2_set1:ident,
            avx2_movemask: $avx2_mm:ident, avx2_and: $avx2_and:ident, avx2_or: $avx2_or:ident
        ) => {
            pub(super) fn $match_fn(values: &[$t], pred: PrimPred<'_, $t>, out: &mut [u64]) {
                let norm = $norm_fn(pred);
                match norm {
                    NormFloat::AlwaysFalse => fill_const_words(values.len(), false, out),
                    NormFloat::AlwaysTrue => fill_const_words(values.len(), true, out),
                    NormFloat::LargeIn { set, inv } => {
                        match_words_scalar(values, out, |v| set.contains(&v) ^ inv);
                    }
                    _ => {
                        if values.len() >= 64 && std::is_x86_feature_detected!("avx2") {
                            // SAFETY: AVX2 was verified above.
                            unsafe { $avx2_fn(values, norm, out) };
                        } else {
                            // SAFETY: SSE2 is baseline on x86_64.
                            unsafe { $sse2_fn(values, norm, out) };
                        }
                    }
                }
            }
            define_x86_float_core!(
                #[inline(never)]
                vis: pub(super),
                fn_name: $sse2_fn,
                kind: $sse2_kind,
                t: $t,
                iters: $sse2_iters,
                lanes: $sse2_lanes,
                load: $sse2_load,
                set1: $sse2_set1,
                movemask: $sse2_mm,
                and: $sse2_and,
                or: $sse2_or
            );
            define_x86_float_core!(
                #[target_feature(enable = "avx2")]
                #[inline(never)]
                vis: ,
                fn_name: $avx2_fn,
                kind: $avx2_kind,
                t: $t,
                iters: $avx2_iters,
                lanes: $avx2_lanes,
                load: $avx2_load,
                set1: $avx2_set1,
                movemask: $avx2_mm,
                and: $avx2_and,
                or: $avx2_or
            );
        };
    }

    define_x86_float!(
        match_fn: match_f32, norm: norm_f32, t: f32,
        sse2_fn: sse2_f32, sse2_kind: sse2_f32,
        sse2_iters: 16, sse2_lanes: 4,
        sse2_load: _mm_loadu_ps, sse2_set1: _mm_set1_ps,
        sse2_movemask: _mm_movemask_ps, sse2_and: _mm_and_ps, sse2_or: _mm_or_ps,
        avx2_fn: avx2_f32, avx2_kind: avx2_f32,
        avx2_iters: 8, avx2_lanes: 8,
        avx2_load: _mm256_loadu_ps, avx2_set1: _mm256_set1_ps,
        avx2_movemask: _mm256_movemask_ps, avx2_and: _mm256_and_ps, avx2_or: _mm256_or_ps
    );
    define_x86_float!(
        match_fn: match_f64, norm: norm_f64, t: f64,
        sse2_fn: sse2_f64, sse2_kind: sse2_f64,
        sse2_iters: 32, sse2_lanes: 2,
        sse2_load: _mm_loadu_pd, sse2_set1: _mm_set1_pd,
        sse2_movemask: _mm_movemask_pd, sse2_and: _mm_and_pd, sse2_or: _mm_or_pd,
        avx2_fn: avx2_f64, avx2_kind: avx2_f64,
        avx2_iters: 16, avx2_lanes: 4,
        avx2_load: _mm256_loadu_pd, avx2_set1: _mm256_set1_pd,
        avx2_movemask: _mm256_movemask_pd, avx2_and: _mm256_and_pd, avx2_or: _mm256_or_pd
    );
}

// ---------------------------------------------------------------------------
// aarch64: baseline NEON compare-to-bitmask + small-IN broadcast
// ---------------------------------------------------------------------------
#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon {
    use std::arch::aarch64::{
        uint8x16_t, uint16x8_t, uint32x4_t, uint64x2_t, vandq_u8, vandq_u32, vandq_u64, vceqq_f32,
        vceqq_f64, vceqq_u8, vceqq_u16, vceqq_u32, vceqq_u64, vcgeq_f32, vcgeq_f64, vcleq_f32,
        vcleq_f64, vcleq_u8, vcleq_u16, vcleq_u32, vcleq_u64, vdupq_n_f32, vdupq_n_f64, vdupq_n_u8,
        vdupq_n_u16, vdupq_n_u32, vdupq_n_u64, vgetq_lane_u64, vld1q_f32, vld1q_f64, vld1q_u8,
        vld1q_u16, vld1q_u32, vld1q_u64, vorrq_u8, vorrq_u16, vorrq_u32, vorrq_u64, vpaddq_u8,
        vreinterpretq_u8_u16, vreinterpretq_u16_u32, vreinterpretq_u32_u64, vreinterpretq_u64_u8,
        vsubq_u8, vsubq_u16, vsubq_u32, vsubq_u64, vuzp1q_u8, vuzp1q_u16, vuzp1q_u32,
    };

    use super::{
        NormFloat, NormIntU, PrimPred, SMALL_IN_MAX, cast_slice_bits, drive_full_blocks64,
        fill_const_words, match_words_scalar, norm_f32, norm_f64, tail_float, tail_u8, tail_u16,
        tail_u32, tail_u64,
    };

    #[inline(always)]
    fn inv_mask(inv: bool) -> u64 {
        u64::from(inv).wrapping_neg()
    }

    static BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    /// Packs 4 NEON byte-mask vectors (`0x00`/`0xFF` per lane, 64 lanes total)
    /// into a single little-endian `u64` bitmask in 9 instructions.
    #[inline(always)]
    unsafe fn pack4_u8_to_u64(
        m0: uint8x16_t,
        m1: uint8x16_t,
        m2: uint8x16_t,
        m3: uint8x16_t,
    ) -> u64 {
        // SAFETY: `BIT_WEIGHTS` has 16 bytes; all NEON ops are baseline aarch64.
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

    #[inline(always)]
    unsafe fn narrow2_u16(a: uint16x8_t, b: uint16x8_t) -> uint8x16_t {
        // SAFETY: baseline NEON on aarch64.
        unsafe { vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)) }
    }

    #[inline(always)]
    unsafe fn narrow4_u32(
        a: uint32x4_t,
        b: uint32x4_t,
        c: uint32x4_t,
        d: uint32x4_t,
    ) -> uint8x16_t {
        // SAFETY: baseline NEON on aarch64.
        unsafe {
            let ab = vuzp1q_u16(vreinterpretq_u16_u32(a), vreinterpretq_u16_u32(b));
            let cd = vuzp1q_u16(vreinterpretq_u16_u32(c), vreinterpretq_u16_u32(d));
            vuzp1q_u8(vreinterpretq_u8_u16(ab), vreinterpretq_u8_u16(cd))
        }
    }

    #[inline(always)]
    unsafe fn narrow8_u64(v: [uint64x2_t; 8]) -> uint8x16_t {
        // SAFETY: baseline NEON on aarch64.
        unsafe {
            let a = vuzp1q_u32(vreinterpretq_u32_u64(v[0]), vreinterpretq_u32_u64(v[1]));
            let b = vuzp1q_u32(vreinterpretq_u32_u64(v[2]), vreinterpretq_u32_u64(v[3]));
            let c = vuzp1q_u32(vreinterpretq_u32_u64(v[4]), vreinterpretq_u32_u64(v[5]));
            let d = vuzp1q_u32(vreinterpretq_u32_u64(v[6]), vreinterpretq_u32_u64(v[7]));
            narrow4_u32(a, b, c, d)
        }
    }

    macro_rules! neon_block {
        (w8, $ld:ident, $blk:expr, $op:expr) => {{
            let p = $blk.as_ptr();
            let m0 = ($op)($ld(p));
            let m1 = ($op)($ld(p.add(16)));
            let m2 = ($op)($ld(p.add(32)));
            let m3 = ($op)($ld(p.add(48)));
            pack4_u8_to_u64(m0, m1, m2, m3)
        }};
        (w16, $ld:ident, $blk:expr, $op:expr) => {{
            let p = $blk.as_ptr();
            let m0 = narrow2_u16(($op)($ld(p)), ($op)($ld(p.add(8))));
            let m1 = narrow2_u16(($op)($ld(p.add(16))), ($op)($ld(p.add(24))));
            let m2 = narrow2_u16(($op)($ld(p.add(32))), ($op)($ld(p.add(40))));
            let m3 = narrow2_u16(($op)($ld(p.add(48))), ($op)($ld(p.add(56))));
            pack4_u8_to_u64(m0, m1, m2, m3)
        }};
        (w32, $ld:ident, $blk:expr, $op:expr) => {{
            let p = $blk.as_ptr();
            let m0 = narrow4_u32(
                ($op)($ld(p)),
                ($op)($ld(p.add(4))),
                ($op)($ld(p.add(8))),
                ($op)($ld(p.add(12))),
            );
            let m1 = narrow4_u32(
                ($op)($ld(p.add(16))),
                ($op)($ld(p.add(20))),
                ($op)($ld(p.add(24))),
                ($op)($ld(p.add(28))),
            );
            let m2 = narrow4_u32(
                ($op)($ld(p.add(32))),
                ($op)($ld(p.add(36))),
                ($op)($ld(p.add(40))),
                ($op)($ld(p.add(44))),
            );
            let m3 = narrow4_u32(
                ($op)($ld(p.add(48))),
                ($op)($ld(p.add(52))),
                ($op)($ld(p.add(56))),
                ($op)($ld(p.add(60))),
            );
            pack4_u8_to_u64(m0, m1, m2, m3)
        }};
        (w64, $ld:ident, $blk:expr, $op:expr) => {{
            let p = $blk.as_ptr();
            let mut q = [vdupq_n_u8(0); 4];
            for (g, dst) in q.iter_mut().enumerate() {
                let base = p.add(g * 16);
                *dst = narrow8_u64([
                    ($op)($ld(base)),
                    ($op)($ld(base.add(2))),
                    ($op)($ld(base.add(4))),
                    ($op)($ld(base.add(6))),
                    ($op)($ld(base.add(8))),
                    ($op)($ld(base.add(10))),
                    ($op)($ld(base.add(12))),
                    ($op)($ld(base.add(14))),
                ]);
            }
            pack4_u8_to_u64(q[0], q[1], q[2], q[3])
        }};
    }

    macro_rules! impl_neon_int_width {
        (
            $width:ident, $core:ident, $tail:ident,
            $st:ty, $match_s:ident, $norm_s:ident,
            $ut:ty, $match_u:ident, $norm_u:ident,
            $ld:ident, $dup:ident, $sub:ident, $eq:ident, $le:ident, $or:ident
        ) => {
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
                // SAFETY: baseline NEON is always available on aarch64; every
                // `blk` from `as_chunks::<64>()` holds 64 elements.
                unsafe {
                    match norm {
                        NormIntU::Eq { val, inv } => {
                            let c = $dup(val);
                            let mask = inv_mask(inv);
                            drive_full_blocks64(blocks, out, |blk| {
                                neon_block!($width, $ld, blk, |x| $eq(x, c)) ^ mask
                            });
                        }
                        NormIntU::Range { lo, span } => {
                            let vlo = $dup(lo);
                            let vspan = $dup(span);
                            drive_full_blocks64(blocks, out, |blk| {
                                neon_block!($width, $ld, blk, |x| $le($sub(x, vlo), vspan))
                            });
                        }
                        NormIntU::SmallIn { set, inv } => {
                            let k = set.len();
                            let mask = inv_mask(inv);
                            let mut cs = [$dup(set[0]); SMALL_IN_MAX];
                            for i in 1..k {
                                cs[i] = $dup(set[i]);
                            }
                            drive_full_blocks64(blocks, out, |blk| {
                                neon_block!($width, $ld, blk, |x| {
                                    let mut eq = $eq(x, cs[0]);
                                    for c in &cs[1..k] {
                                        eq = $or(eq, $eq(x, *c));
                                    }
                                    eq
                                }) ^ mask
                            });
                        }
                        _ => unreachable!(),
                    }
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
                $core(cast_slice_bits::<$st, $ut>(values), norm, out);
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
                $core(values, norm, out);
            }
        };
    }

    impl_neon_int_width!(
        w8, core_u8, tail_u8, i8, match_i8, norm_i8, u8, match_u8, norm_u8, vld1q_u8, vdupq_n_u8,
        vsubq_u8, vceqq_u8, vcleq_u8, vorrq_u8
    );
    impl_neon_int_width!(
        w16,
        core_u16,
        tail_u16,
        i16,
        match_i16,
        norm_i16,
        u16,
        match_u16,
        norm_u16,
        vld1q_u16,
        vdupq_n_u16,
        vsubq_u16,
        vceqq_u16,
        vcleq_u16,
        vorrq_u16
    );
    impl_neon_int_width!(
        w32,
        core_u32,
        tail_u32,
        i32,
        match_i32,
        norm_i32,
        u32,
        match_u32,
        norm_u32,
        vld1q_u32,
        vdupq_n_u32,
        vsubq_u32,
        vceqq_u32,
        vcleq_u32,
        vorrq_u32
    );
    impl_neon_int_width!(
        w64,
        core_u64,
        tail_u64,
        i64,
        match_i64,
        norm_i64,
        u64,
        match_u64,
        norm_u64,
        vld1q_u64,
        vdupq_n_u64,
        vsubq_u64,
        vceqq_u64,
        vcleq_u64,
        vorrq_u64
    );

    macro_rules! impl_neon_float {
        ($width:ident, $fn_name:ident, $norm_fn:ident, $t:ty, $ld:ident, $dup:ident, $eq:ident, $le:ident, $ge:ident, $and:ident, $or:ident) => {
            #[inline(never)]
            pub(super) fn $fn_name(values: &[$t], pred: PrimPred<'_, $t>, out: &mut [u64]) {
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
                // SAFETY: baseline NEON is always available on aarch64.
                unsafe {
                    match norm {
                        NormFloat::Eq { val, inv } => {
                            let c = $dup(val);
                            let mask = inv_mask(inv);
                            drive_full_blocks64(blocks, out, |blk| {
                                neon_block!($width, $ld, blk, |x| $eq(x, c)) ^ mask
                            });
                        }
                        NormFloat::BetweenInc { lo, hi } => {
                            let (vlo, vhi) = ($dup(lo), $dup(hi));
                            drive_full_blocks64(blocks, out, |blk| {
                                neon_block!($width, $ld, blk, |x| $and($ge(x, vlo), $le(x, vhi)))
                            });
                        }
                        NormFloat::SmallIn { set, inv } => {
                            let k = set.len();
                            let mask = inv_mask(inv);
                            let mut cs = [$dup(set[0]); SMALL_IN_MAX];
                            for i in 1..k {
                                cs[i] = $dup(set[i]);
                            }
                            drive_full_blocks64(blocks, out, |blk| {
                                neon_block!($width, $ld, blk, |x| {
                                    let mut eq = $eq(x, cs[0]);
                                    for c in &cs[1..k] {
                                        eq = $or(eq, $eq(x, *c));
                                    }
                                    eq
                                }) ^ mask
                            });
                        }
                        _ => unreachable!(),
                    }
                }
                if !tail.is_empty() {
                    out[blocks.len()] = tail_float(tail, norm);
                }
            }
        };
    }

    impl_neon_float!(
        w32,
        match_f32,
        norm_f32,
        f32,
        vld1q_f32,
        vdupq_n_f32,
        vceqq_f32,
        vcleq_f32,
        vcgeq_f32,
        vandq_u32,
        vorrq_u32
    );
    impl_neon_float!(
        w64,
        match_f64,
        norm_f64,
        f64,
        vld1q_f64,
        vdupq_n_f64,
        vceqq_f64,
        vcleq_f64,
        vcgeq_f64,
        vandq_u64,
        vorrq_u64
    );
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
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                {
                    neon::$fn_name(values, pred, out);
                }
                #[cfg(not(any(
                    all(target_arch = "x86_64", not(miri)),
                    all(target_arch = "aarch64", not(miri))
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

// ---------------------------------------------------------------------------
// SIMD compress-store compaction (values + packed u64 bitmask -> dense Vec<T>)
// ---------------------------------------------------------------------------

/// 256-entry lane-compaction table (2 KiB): for each 8-bit mask `m`, the low
/// `m.count_ones()` bytes hold the indices `0..8` of set bits in ascending
/// order. Reused for both 8×32-bit AVX2 `vpermd` and 8×8-bit `vpshufb`/`vtbl`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
static COMPACT_LUT_8: [[u8; 8]; 256] = {
    let mut table = [[0u8; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut dst = 0usize;
        let mut lane = 0usize;
        while lane < 8 {
            if (m >> lane) & 1 != 0 {
                table[m][dst] = lane as u8;
                dst += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    table
};

/// 256-entry byte-shuffle table (4 KiB) for compacting 8 × 16-bit lanes.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
static COMPACT_LUT_8X16: [[u8; 16]; 256] = {
    let mut table = [[0u8; 16]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut dst = 0usize;
        let mut lane = 0usize;
        while lane < 8 {
            if (m >> lane) & 1 != 0 {
                table[m][2 * dst] = (2 * lane) as u8;
                table[m][2 * dst + 1] = (2 * lane + 1) as u8;
                dst += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    table
};

/// 16-entry `vpermd` table (512 B) for compacting 4 × 64-bit lanes on AVX2.
#[cfg(all(target_arch = "x86_64", not(miri)))]
static COMPACT_LUT_4X64: [[u32; 8]; 16] = {
    let mut table = [[0u32; 8]; 16];
    let mut m = 0usize;
    while m < 16 {
        let mut dst = 0usize;
        let mut lane = 0usize;
        while lane < 4 {
            if (m >> lane) & 1 != 0 {
                table[m][2 * dst] = (2 * lane) as u32;
                table[m][2 * dst + 1] = (2 * lane + 1) as u32;
                dst += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    table
};

/// 16-entry byte-shuffle table (256 B) for compacting 4 × 32-bit lanes on NEON.
#[cfg(all(target_arch = "aarch64", not(miri)))]
static COMPACT_LUT_4X32: [[u8; 16]; 16] = {
    let mut table = [[0u8; 16]; 16];
    let mut m = 0usize;
    while m < 16 {
        let mut dst = 0usize;
        let mut lane = 0usize;
        while lane < 4 {
            if (m >> lane) & 1 != 0 {
                let s = (4 * lane) as u8;
                table[m][4 * dst] = s;
                table[m][4 * dst + 1] = s + 1;
                table[m][4 * dst + 2] = s + 2;
                table[m][4 * dst + 3] = s + 3;
                dst += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    table
};

/// Portable scalar compaction of at most 64 elements selected by `mask_word`.
///
/// # Safety
///
/// - `mask_word` must have zero bits at positions `>= values.len()`.
/// - `dst` must be writable for at least `mask_word.count_ones() as usize`
///   elements and must not overlap `values`.
#[inline(always)]
unsafe fn compact_chunk_scalar<T: Copy>(values: &[T], mut mask_word: u64, dst: *mut T) -> usize {
    debug_assert!(values.len() <= 64);
    if mask_word == 0 {
        return 0;
    }
    if values.len() == 64 && mask_word == u64::MAX {
        // SAFETY: caller guarantees `dst` has room for 64 elements and does
        // not overlap `values`.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), dst, 64) };
        return 64;
    }
    let src = values.as_ptr();
    let mut written = 0usize;
    while mask_word != 0 {
        let bit = mask_word.trailing_zeros() as usize;
        mask_word &= mask_word - 1;
        // SAFETY: caller guarantees `bit < values.len()` and `written < popcount`.
        unsafe { dst.add(written).write(src.add(bit).read()) };
        written += 1;
    }
    written
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
macro_rules! define_compact_chunk64 {
    (
        $(#[$meta:meta])*
        fn_name: $fn_name:ident,
        unit: $u:ty,
        groups: $groups:literal,
        lanes: $lanes:literal,
        mask: $mask:literal,
        step: |$src:ident, $dst_u8:ident, $g:ident, $bits:ident, $written:ident| $step:block
    ) => {
        $(#[$meta])*
        unsafe fn $fn_name(
            values: &[$u; 64],
            mask_word: u64,
            dst: *mut $u,
            spare_cap: usize,
        ) -> usize {
            // SAFETY: target feature guaranteed by caller/attribute; `values`
            // holds 64 elements and wide SIMD stores are guarded by
            // `written + $lanes <= spare_cap`.
            unsafe {
                let $src = values.as_ptr().cast::<u8>();
                let $dst_u8 = dst.cast::<u8>();
                let mut $written = 0usize;
                let pop = mask_word.count_ones() as usize;
                // When slack permits overwriting `$lanes` elements past the end
                // of `pop` (guaranteed by `compact_by_mask`'s `+ 8` reserve),
                // run branchlessly to avoid ~50/50 mispredictions on empty
                // groups at moderate selectivities.
                if pop + $lanes <= spare_cap {
                    for $g in 0..$groups {
                        let $bits = ((mask_word >> ($g * $lanes)) & $mask) as usize;
                        $step
                        $written += $bits.count_ones() as usize;
                    }
                    debug_assert_eq!($written, pop);
                    return $written;
                }
                for $g in 0..$groups {
                    let $bits = ((mask_word >> ($g * $lanes)) & $mask) as usize;
                    if $bits == 0 {
                        continue;
                    }
                    if $written + $lanes <= spare_cap {
                        $step
                        $written += $bits.count_ones() as usize;
                    } else {
                        let mut m = $bits as u64;
                        while m != 0 {
                            let b = m.trailing_zeros() as usize;
                            m &= m - 1;
                            dst.add($written).write(values[$g * $lanes + b]);
                            $written += 1;
                        }
                    }
                }
                $written
            }
        }
    };
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "avx2")]
    fn_name: compact_chunk64_avx2_8,
    unit: u8,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::x86_64::{_mm_loadl_epi64, _mm_shuffle_epi8, _mm_storel_epi64};
        let v = _mm_loadl_epi64(src.add(g * 8).cast());
        let idx = _mm_loadl_epi64(COMPACT_LUT_8[bits].as_ptr().cast());
        let packed = _mm_shuffle_epi8(v, idx);
        _mm_storel_epi64(dst_u8.add(written).cast(), packed);
    }
);

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "avx2")]
    fn_name: compact_chunk64_avx2_16,
    unit: u16,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::x86_64::{_mm_loadu_si128, _mm_shuffle_epi8, _mm_storeu_si128};
        let v = _mm_loadu_si128(src.add(g * 16).cast());
        let idx = _mm_loadu_si128(COMPACT_LUT_8X16[bits].as_ptr().cast());
        let packed = _mm_shuffle_epi8(v, idx);
        _mm_storeu_si128(dst_u8.add(written * 2).cast(), packed);
    }
);

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "avx2")]
    fn_name: compact_chunk64_avx2_32,
    unit: u32,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::x86_64::{
            _mm_loadl_epi64, _mm256_cvtepu8_epi32, _mm256_loadu_si256,
            _mm256_permutevar8x32_epi32, _mm256_storeu_si256,
        };
        let v = _mm256_loadu_si256(src.add(g * 32).cast());
        let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(COMPACT_LUT_8[bits].as_ptr().cast()));
        let packed = _mm256_permutevar8x32_epi32(v, idx);
        _mm256_storeu_si256(dst_u8.add(written * 4).cast(), packed);
    }
);

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "avx2")]
    fn_name: compact_chunk64_avx2_64,
    unit: u64,
    groups: 16,
    lanes: 4,
    mask: 0x0F,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::x86_64::{_mm256_loadu_si256, _mm256_permutevar8x32_epi32, _mm256_storeu_si256};
        let v = _mm256_loadu_si256(src.add(g * 32).cast());
        let idx = _mm256_loadu_si256(COMPACT_LUT_4X64[bits].as_ptr().cast());
        let packed = _mm256_permutevar8x32_epi32(v, idx);
        _mm256_storeu_si256(dst_u8.add(written * 8).cast(), packed);
    }
);

#[cfg(all(target_arch = "aarch64", not(miri)))]
define_compact_chunk64!(
    fn_name: compact_chunk64_neon_8,
    unit: u8,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::aarch64::{vcombine_u8, vdup_n_u8, vld1_u8, vqtbl1_u8, vst1_u8};
        let v = vcombine_u8(vld1_u8(src.add(g * 8)), vdup_n_u8(0));
        let idx = vld1_u8(COMPACT_LUT_8[bits].as_ptr());
        let packed = vqtbl1_u8(v, idx);
        vst1_u8(dst_u8.add(written), packed);
    }
);

#[cfg(all(target_arch = "aarch64", not(miri)))]
define_compact_chunk64!(
    fn_name: compact_chunk64_neon_16,
    unit: u16,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::aarch64::{vld1q_u8, vqtbl1q_u8, vst1q_u8};
        let v = vld1q_u8(src.add(g * 16));
        let idx = vld1q_u8(COMPACT_LUT_8X16[bits].as_ptr());
        let packed = vqtbl1q_u8(v, idx);
        vst1q_u8(dst_u8.add(written * 2), packed);
    }
);

#[cfg(all(target_arch = "aarch64", not(miri)))]
define_compact_chunk64!(
    fn_name: compact_chunk64_neon_32,
    unit: u32,
    groups: 16,
    lanes: 4,
    mask: 0x0F,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::aarch64::{vld1q_u8, vqtbl1q_u8, vst1q_u8};
        let v = vld1q_u8(src.add(g * 16));
        let idx = vld1q_u8(COMPACT_LUT_4X32[bits].as_ptr());
        let packed = vqtbl1q_u8(v, idx);
        vst1q_u8(dst_u8.add(written * 4), packed);
    }
);

#[inline(never)]
fn compact_count_and_last(len: usize, mask_words: &[u64]) -> (usize, u64) {
    let n_words = len.div_ceil(64);
    assert!(mask_words.len() >= n_words);
    if len == 0 {
        return (0, 0);
    }
    let mut total = 0usize;
    let full_words = len / 64;
    for &w in &mask_words[..full_words] {
        total += w.count_ones() as usize;
    }
    let rem = len % 64;
    let last_word = if rem > 0 {
        let w = mask_words[full_words] & low_bits(rem as u32);
        total += w.count_ones() as usize;
        w
    } else {
        0
    };
    (total, last_word)
}

macro_rules! define_compact_unit {
    ($chunk_fn:ident, $blocks_fn:ident, $u:ty, $avx2:ident $(, $neon:ident)?) => {
        #[inline(never)]
        unsafe fn $chunk_fn(
            values: &[$u],
            mask_word: u64,
            dst: *mut $u,
            spare_cap: usize,
        ) -> usize {
            if mask_word == 0 {
                return 0;
            }
            if values.len() == 64 && mask_word == u64::MAX {
                // SAFETY: caller guarantees `spare_cap >= 64` and non-overlap.
                unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), dst, 64) };
                return 64;
            }
            if let Ok(block) = <&[$u; 64]>::try_from(values)
                && mask_word.count_ones() > 8
            {
                let _ = block;
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked above; caller upholds `dst`/`spare_cap`.
                    return unsafe { $avx2(block, mask_word, dst, spare_cap) };
                }
                $(
                    #[cfg(all(target_arch = "aarch64", not(miri)))]
                    {
                        // SAFETY: baseline NEON on aarch64; caller upholds `dst`/`spare_cap`.
                        return unsafe { $neon(block, mask_word, dst, spare_cap) };
                    }
                )?
            }
            let _ = spare_cap;
            // SAFETY: caller guarantees `dst` room and mask bounds.
            unsafe { compact_chunk_scalar(values, mask_word, dst) }
        }

        #[inline(never)]
        unsafe fn $blocks_fn(
            values: &[$u],
            mask_words: &[u64],
            last_word: u64,
            mut dst: *mut $u,
            spare_cap: usize,
        ) -> usize {
            let mut written = 0usize;
            let (blocks, tail) = values.as_chunks::<64>();
            for (block, &w) in blocks.iter().zip(&mask_words[..blocks.len()]) {
                if w == 0 {
                    continue;
                }
                // SAFETY: `dst` has `spare_cap - written >= remaining_selected`,
                // `block` has 64 elements, and `dst` does not overlap `values`.
                let n = unsafe { $chunk_fn(block, w, dst, spare_cap - written) };
                // SAFETY: `written + n <= spare_cap`.
                dst = unsafe { dst.add(n) };
                written += n;
            }
            if !tail.is_empty() && last_word != 0 {
                // SAFETY: `last_word` is masked to `tail.len()` bits; `dst` has
                // room for `last_word.count_ones()` elements.
                written += unsafe { compact_chunk_scalar(tail, last_word, dst) };
            }
            written
        }
    };
}

define_compact_unit!(
    compact_chunk_u8,
    compact_blocks_u8,
    u8,
    compact_chunk64_avx2_8,
    compact_chunk64_neon_8
);
define_compact_unit!(
    compact_chunk_u16,
    compact_blocks_u16,
    u16,
    compact_chunk64_avx2_16,
    compact_chunk64_neon_16
);
define_compact_unit!(
    compact_chunk_u32,
    compact_blocks_u32,
    u32,
    compact_chunk64_avx2_32,
    compact_chunk64_neon_32
);
define_compact_unit!(
    compact_chunk_u64,
    compact_blocks_u64,
    u64,
    compact_chunk64_avx2_64
);

/// Primitive types supporting register-resident SIMD compress-store compaction.
pub trait CompactPrimitive: Copy + Sized {
    /// Compacts up to 64 elements selected by `mask_word` directly into `dst`,
    /// returning `mask_word.count_ones() as usize`.
    ///
    /// # Safety
    ///
    /// - `values.len() <= 64` and `mask_word` has zero bits at positions
    ///   `>= values.len()`.
    /// - `dst` is writable for `spare_cap >= mask_word.count_ones() as usize`
    ///   elements and does not overlap `values`.
    unsafe fn compact_chunk_into(
        values: &[Self],
        mask_word: u64,
        dst: *mut Self,
        spare_cap: usize,
    ) -> usize;

    /// Appends every element of `values` whose bit in `mask_words` is set into
    /// `out`.
    ///
    /// # Panics
    ///
    /// Panics if `mask_words.len() < values.len().div_ceil(64)`.
    fn compact_by_mask(values: &[Self], mask_words: &[u64], out: &mut Vec<Self>);
}

macro_rules! impl_compact_primitive {
    ($t:ty, $u:ty, $chunk_fn:ident, $blocks_fn:ident) => {
        impl CompactPrimitive for $t {
            #[inline]
            unsafe fn compact_chunk_into(
                values: &[Self],
                mask_word: u64,
                dst: *mut Self,
                spare_cap: usize,
            ) -> usize {
                const {
                    assert!(size_of::<$t>() == size_of::<$u>());
                    assert!(align_of::<$t>() == align_of::<$u>());
                }
                // SAFETY: `$t` and `$u` are padding-free primitives with
                // matching size and alignment; caller upholds slice/dst bounds.
                unsafe {
                    let src =
                        std::slice::from_raw_parts(values.as_ptr().cast::<$u>(), values.len());
                    $chunk_fn(src, mask_word, dst.cast::<$u>(), spare_cap)
                }
            }

            #[inline]
            fn compact_by_mask(values: &[Self], mask_words: &[u64], out: &mut Vec<Self>) {
                const {
                    assert!(size_of::<$t>() == size_of::<$u>());
                    assert!(align_of::<$t>() == align_of::<$u>());
                }
                let (total, last_word) = compact_count_and_last(values.len(), mask_words);
                if total == 0 {
                    return;
                }
                // Reserve 8 extra slack slots so wide SIMD stores run on every
                // group including the last without writing out of bounds.
                out.reserve(total + 8);
                let spare = out.spare_capacity_mut();
                let spare_cap = spare.len();
                // SAFETY: `$t` and `$u` share size and alignment, `spare` is
                // disjoint from `values` with `spare_cap >= total + 8`, and
                // `$blocks_fn` initializes exactly `total` elements.
                unsafe {
                    let src =
                        std::slice::from_raw_parts(values.as_ptr().cast::<$u>(), values.len());
                    let written = $blocks_fn(
                        src,
                        mask_words,
                        last_word,
                        spare.as_mut_ptr().cast::<$u>(),
                        spare_cap,
                    );
                    debug_assert_eq!(written, total);
                    out.set_len(out.len() + written);
                }
            }
        }
    };
}

impl_compact_primitive!(i8, u8, compact_chunk_u8, compact_blocks_u8);
impl_compact_primitive!(u8, u8, compact_chunk_u8, compact_blocks_u8);
impl_compact_primitive!(i16, u16, compact_chunk_u16, compact_blocks_u16);
impl_compact_primitive!(u16, u16, compact_chunk_u16, compact_blocks_u16);
impl_compact_primitive!(i32, u32, compact_chunk_u32, compact_blocks_u32);
impl_compact_primitive!(u32, u32, compact_chunk_u32, compact_blocks_u32);
impl_compact_primitive!(f32, u32, compact_chunk_u32, compact_blocks_u32);
impl_compact_primitive!(i64, u64, compact_chunk_u64, compact_blocks_u64);
impl_compact_primitive!(u64, u64, compact_chunk_u64, compact_blocks_u64);
impl_compact_primitive!(f64, u64, compact_chunk_u64, compact_blocks_u64);

/// Compacts `values` selected by `mask_words` into `out` using SIMD
/// compress-store when available.
#[inline]
pub fn compact_by_mask<T: CompactPrimitive>(values: &[T], mask_words: &[u64], out: &mut Vec<T>) {
    T::compact_by_mask(values, mask_words, out);
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::*;

    fn check_int<T: MatchPrimitive + Ord + std::fmt::Debug>(
        all_values: &[T],
        edges: &[T],
        label: &str,
    ) {
        use crate::test_sizes::or_miri;

        let mut preds: Vec<(String, PrimPred<'_, T>)> = Vec::new();
        let miri_edges = [edges[0], edges[edges.len() / 2], edges[edges.len() - 1]];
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
        let active_pairs = or_miri(&pairs[..], &pairs[..2]);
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
            &[0usize, 1, 4, 8, 9][..],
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
            &[0usize, 1, 15, 64, 65][..],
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
        check_int(&v_i8, &[i8::MIN, -1, 0, 1, i8::MAX], "i8");

        let mut v_u8: Vec<u8> = vec![0, 1, 127, 128, 254, 255];
        v_u8.extend((0..n).map(|_| rng.random::<u8>()));
        check_int(&v_u8, &[0, 1, 127, 128, 255], "u8");

        let mut v_i16: Vec<i16> = vec![i16::MIN, i16::MIN + 1, -1, 0, 1, i16::MAX - 1, i16::MAX];
        v_i16.extend((0..n).map(|_| rng.random::<i16>()));
        check_int(&v_i16, &[i16::MIN, -1, 0, 1, i16::MAX], "i16");

        let mut v_u16: Vec<u16> = vec![0, 1, 0x7FFF, 0x8000, u16::MAX - 1, u16::MAX];
        v_u16.extend((0..n).map(|_| rng.random::<u16>()));
        check_int(&v_u16, &[0, 1, 0x7FFF, 0x8000, u16::MAX], "u16");

        let mut v_i32: Vec<i32> = vec![i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
        v_i32.extend((0..n).map(|_| rng.random::<i32>()));
        check_int(&v_i32, &[i32::MIN, -1, 0, 1, i32::MAX], "i32");

        let mut v_u32: Vec<u32> = vec![0, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX - 1, u32::MAX];
        v_u32.extend((0..n).map(|_| rng.random::<u32>()));
        check_int(&v_u32, &[0, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX], "u32");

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
            &[i64::MIN, -(1i64 << 32), -1, 0, 1, 1i64 << 32, i64::MAX],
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
            &[0, 1, u32::MAX as u64, 1u64 << 63, u64::MAX],
            "u64",
        );
    }

    #[test]
    fn simd_compare_and_small_in_float_nan_and_signed_zero_differential() {
        let mut rng = StdRng::seed_from_u64(0xB1_F10A_7000);
        let f32_vals: Vec<f32> = (0..300usize)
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
        let f32_edges = [
            f32::NEG_INFINITY,
            -1.5,
            -0.0,
            0.0,
            1.5,
            f32::INFINITY,
            f32::NAN,
        ];
        let f32_sets: [Vec<f32>; 5] = [
            vec![],
            vec![0.0],
            vec![f32::NAN],
            vec![-0.0, 1.5, f32::INFINITY, f32::NAN],
            vec![-10.0, -0.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        ];
        for &len in &[0usize, 1, 7, 16, 63, 64, 65, 129, 259] {
            let slice = &f32_vals[..len];
            let nw = len.div_ceil(64);
            let mut got = vec![0u64; nw];
            let mut exp = vec![0u64; nw];
            for &e in &f32_edges {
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
            for s in &f32_sets {
                for pred in [PrimPred::In(s.as_slice()), PrimPred::NotIn(s.as_slice())] {
                    f32::match_words_into(slice, pred, &mut got);
                    match_words_scalar(slice, &mut exp, |v| match_float_scalar(v, pred));
                    assert_eq!(got, exp, "f32 {pred:?} len={len}");
                }
            }
        }

        let f64_vals: Vec<f64> = (0..300usize)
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
        let f64_edges = [
            f64::NEG_INFINITY,
            -1.5,
            -0.0,
            0.0,
            1.5,
            f64::INFINITY,
            f64::NAN,
        ];
        let f64_sets: [Vec<f64>; 5] = [
            vec![],
            vec![0.0],
            vec![f64::NAN],
            vec![-0.0, 1.5, f64::INFINITY, f64::NAN],
            vec![-10.0, -0.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        ];
        for &len in &[0usize, 1, 7, 16, 63, 64, 65, 129, 259] {
            let slice = &f64_vals[..len];
            let nw = len.div_ceil(64);
            let mut got = vec![0u64; nw];
            let mut exp = vec![0u64; nw];
            for &e in &f64_edges {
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
            for s in &f64_sets {
                for pred in [PrimPred::In(s.as_slice()), PrimPred::NotIn(s.as_slice())] {
                    f64::match_words_into(slice, pred, &mut got);
                    match_words_scalar(slice, &mut exp, |v| match_float_scalar(v, pred));
                    assert_eq!(got, exp, "f64 {pred:?} len={len}");
                }
            }
        }
    }

    #[test]
    fn simd_compact_by_mask_differential() {
        fn check_compact<T: CompactPrimitive + PartialEq + std::fmt::Debug>(
            values: &[T],
            to_bits: impl Fn(T) -> u64,
            label: &str,
        ) {
            let mut rng = StdRng::seed_from_u64(0xC099_AC70);
            for &len in &[0usize, 1, 7, 8, 15, 16, 63, 64, 65, 128, 129, 257] {
                let slice = &values[..len];
                let nw = len.div_ceil(64);
                let masks: [Vec<u64>; 5] = [
                    vec![0u64; nw],
                    vec![u64::MAX; nw],
                    vec![0x5555_5555_5555_5555; nw],
                    vec![0x8000_0001_0001_0003; nw],
                    (0..nw).map(|_| rng.random::<u64>()).collect(),
                ];
                for mask in &masks {
                    let mut got = Vec::new();
                    compact_by_mask(slice, mask, &mut got);
                    let mut exp = Vec::new();
                    for (i, &v) in slice.iter().enumerate() {
                        if (mask[i / 64] >> (i % 64)) & 1 != 0 {
                            exp.push(v);
                        }
                    }
                    assert_eq!(got.len(), exp.len(), "{label} len={len}");
                    for (g, e) in got.iter().zip(exp.iter()) {
                        assert_eq!(to_bits(*g), to_bits(*e), "{label} bit-exact len={len}");
                    }
                }
                // Also verify exact-capacity (zero-slack) `compact_chunk_into`
                // on 64-element blocks so boundary stores never overrun.
                if len >= 64 {
                    let blk = &slice[..64];
                    for &w in &[0u64, 1, u64::MAX, 0xAAAA_5555_F0F0_0F0F, rng.random()] {
                        let pop = w.count_ones() as usize;
                        let mut exact: Vec<T> = Vec::with_capacity(pop);
                        // SAFETY: `exact` has capacity `pop == w.count_ones()`.
                        let wrote = unsafe {
                            T::compact_chunk_into(
                                blk,
                                w,
                                exact.spare_capacity_mut().as_mut_ptr().cast(),
                                pop,
                            )
                        };
                        assert_eq!(wrote, pop);
                        // SAFETY: `wrote` elements initialized.
                        unsafe { exact.set_len(wrote) };
                        let exp: Vec<u64> = blk
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| (w >> i) & 1 != 0)
                            .map(|(_, &v)| to_bits(v))
                            .collect();
                        let got_bits: Vec<u64> = exact.iter().map(|&v| to_bits(v)).collect();
                        assert_eq!(got_bits, exp, "{label} zero-slack w={w:#x}");
                    }
                }
            }
        }

        let mut rng = StdRng::seed_from_u64(0xC099_1234);
        let v_i8: Vec<i8> = (0..260).map(|_| rng.random()).collect();
        let v_u8: Vec<u8> = (0..260).map(|_| rng.random()).collect();
        let v_i16: Vec<i16> = (0..260).map(|_| rng.random()).collect();
        let v_u16: Vec<u16> = (0..260).map(|_| rng.random()).collect();
        let v_i32: Vec<i32> = (0..260).map(|_| rng.random()).collect();
        let v_u32: Vec<u32> = (0..260).map(|_| rng.random()).collect();
        let v_i64: Vec<i64> = (0..260).map(|_| rng.random()).collect();
        let v_u64: Vec<u64> = (0..260).map(|_| rng.random()).collect();
        let v_f32: Vec<f32> = (0..260)
            .map(|i| {
                if i % 9 == 0 {
                    f32::from_bits(0x7FC0_0000 | (i as u32))
                } else if i % 9 == 1 {
                    -0.0
                } else {
                    rng.random_range(-100.0..100.0)
                }
            })
            .collect();
        let v_f64: Vec<f64> = (0..260)
            .map(|i| {
                if i % 9 == 0 {
                    f64::from_bits(0x7FF8_0000_0000_0000 | (i as u64))
                } else if i % 9 == 1 {
                    -0.0
                } else {
                    rng.random_range(-100.0..100.0)
                }
            })
            .collect();

        check_compact(&v_i8, |v| v as u8 as u64, "i8");
        check_compact(&v_u8, |v| v as u64, "u8");
        check_compact(&v_i16, |v| v as u16 as u64, "i16");
        check_compact(&v_u16, |v| v as u64, "u16");
        check_compact(&v_i32, |v| v as u32 as u64, "i32");
        check_compact(&v_u32, |v| v as u64, "u32");
        check_compact(&v_i64, |v| v as u64, "i64");
        check_compact(&v_u64, |v| v, "u64");
        check_compact(&v_f32, |v| v.to_bits() as u64, "f32");
        check_compact(&v_f64, |v| v.to_bits(), "f64");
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
            // SAFETY: SSE2 is baseline on x86_64.
            unsafe { x86::sse2_u32(cast_slice_bits(&v_i32), norm_i32(pred), &mut got) };
            match_words_scalar(&v_i32, &mut exp, |v| match_int_scalar(v, pred));
            assert_eq!(got, exp);
        }
        let set_u64 = [v_u64[1], v_u64[33], v_u64[99]];
        for pred in [
            PrimPred::Gt(1u64 << 63),
            PrimPred::LtEq(u64::MAX / 2),
            PrimPred::In(&set_u64),
        ] {
            // SAFETY: SSE2 is baseline on x86_64.
            unsafe { x86::sse2_u64(&v_u64, norm_u64(pred), &mut got) };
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
            // SAFETY: SSE2 is baseline on x86_64.
            unsafe { x86::sse2_f64(&v_f64, norm_f64(pred), &mut got) };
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
