//! IEEE 754 `Float16` / `Float32` / `Float64` domain binding and total-order
//! key helpers across [`FloatOrder::Ieee`],
//! [`FloatOrder::TotalOrder`], and [`FloatOrder::NanGreatest`].
//!
//! All three modes treat `-0.0 == +0.0`. Native-width `NaN` literals
//! (`ScalarValue::Bytes` of length 2 for `Float16`, `ScalarValue::Float32` for
//! `Float32`, `ScalarValue::Float64` for `Float64`) are preserved without
//! widening through `f64` so [`FloatOrder::TotalOrder`] retains exact
//! sign and quiet/payload bits.

use std::cmp::Ordering;

use par1_format::errors::{ParquetError, Result};

use super::super::{ScalarValue, ValuePredicate};
use super::bound::{bind_bound, string_pred_invalid};
use super::{CompiledPredKind, F16, FloatPred, TypedPred};
use crate::settings::FloatComparison;

/// The order used by binding, pruning, and evaluation. Resolve the public
/// mode once so all execution paths must handle every supported order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FloatOrder {
    Ieee,
    TotalOrder,
    NanGreatest,
}

impl FloatOrder {
    /// Select the same order-preserving key for literals and column values.
    /// IEEE predicates handle unordered NaNs separately.
    #[inline]
    pub(crate) fn key_fn<T: FloatValue>(self) -> fn(T) -> T::Key {
        match self {
            Self::NanGreatest => T::to_nan_greatest_key,
            Self::Ieee | Self::TotalOrder => T::to_total_order_key,
        }
    }
}

impl TryFrom<FloatComparison> for FloatOrder {
    type Error = ParquetError;

    fn try_from(mode: FloatComparison) -> Result<Self> {
        match mode {
            FloatComparison::Ieee => Ok(Self::Ieee),
            FloatComparison::TotalOrder => Ok(Self::TotalOrder),
            FloatComparison::NanGreatest => Ok(Self::NanGreatest),
            _ => Err(ParquetError::invalid_input_fmt(format_args!(
                "Unsupported floating-point comparison mode {mode:?}"
            ))),
        }
    }
}

#[cfg(test)]
impl FloatOrder {
    pub(crate) fn semantics(self) -> crate::PredicateSemantics {
        crate::PredicateSemantics::new().with_float_comparison(match self {
            Self::Ieee => FloatComparison::Ieee,
            Self::TotalOrder => FloatComparison::TotalOrder,
            Self::NanGreatest => FloatComparison::NanGreatest,
        })
    }
}

// ---------------------------------------------------------------------------
// Order-preserving integer keys for TotalOrder and NanGreatest

/// Order-preserving signed key for IEEE 754 `F16` under
/// [`FloatOrder::TotalOrder`] (`-0.0` normalized to `+0.0`).
#[inline]
pub(crate) const fn f16_total_order_key(v: F16) -> i16 {
    let b = v.to_bits();
    let b = if b == 0x8000 { 0 } else { b };
    let s = b as i16;
    s ^ (((s >> 15) as u16) >> 1) as i16
}

/// Order-preserving signed key for `F16` under
/// [`FloatOrder::NanGreatest`] (`-0.0 == +0.0`; all `NaN`s equal `i16::MAX`).
#[inline]
pub(crate) const fn f16_nan_greatest_key(v: F16) -> i16 {
    if v.is_nan() {
        i16::MAX
    } else {
        f16_total_order_key(v)
    }
}

/// Order-preserving signed key for `f32` under
/// [`FloatOrder::TotalOrder`] (`-0.0` normalized to `+0.0`).
#[inline]
pub(crate) const fn f32_total_order_key(v: f32) -> i32 {
    let b = v.to_bits();
    let b = if b == 0x8000_0000 { 0 } else { b };
    let s = b as i32;
    s ^ (((s >> 31) as u32) >> 1) as i32
}

/// Order-preserving signed key for `f32` under
/// [`FloatOrder::NanGreatest`] (`-0.0 == +0.0`; all `NaN`s equal `i32::MAX`).
#[inline]
pub(crate) const fn f32_nan_greatest_key(v: f32) -> i32 {
    if v.is_nan() {
        i32::MAX
    } else {
        f32_total_order_key(v)
    }
}

/// Order-preserving signed key for `f64` under
/// [`FloatOrder::TotalOrder`] (`-0.0` normalized to `+0.0`).
#[inline]
pub(crate) const fn f64_total_order_key(v: f64) -> i64 {
    let b = v.to_bits();
    let b = if b == 0x8000_0000_0000_0000 { 0 } else { b };
    let s = b as i64;
    s ^ (((s >> 63) as u64) >> 1) as i64
}

/// Order-preserving signed key for `f64` under
/// [`FloatOrder::NanGreatest`] (`-0.0 == +0.0`; all `NaN`s equal `i64::MAX`).
#[inline]
pub(crate) const fn f64_nan_greatest_key(v: f64) -> i64 {
    if v.is_nan() {
        i64::MAX
    } else {
        f64_total_order_key(v)
    }
}

/// Shared floating-point operations across `F16`, `f32`, and `f64` used by
/// compilation, conjunction intersection, pruning, and evaluation.
pub(crate) trait FloatValue: Copy {
    /// Signed integer order key type (`i16`, `i32`, or `i64`).
    type Key: Copy + Eq + Ord;

    /// Positive infinity (`+inf`).
    const INFINITY: Self;
    /// Negative infinity (`-inf`).
    const NEG_INFINITY: Self;
    /// Canonical positive quiet `NaN` used under [`FloatOrder::NanGreatest`].
    const CANONICAL_NAN: Self;
    /// Minimum value under [`FloatOrder::TotalOrder`] (`-NaN`, all bits set).
    const MIN_TOTAL: Self;
    /// Maximum value under [`FloatOrder::TotalOrder`] (`+NaN`, all non-sign bits set).
    const MAX_TOTAL: Self;

    fn is_nan(self) -> bool;
    fn is_sign_negative(self) -> bool;
    fn canonical_zero(self) -> Self;
    fn to_f64_lossless(self) -> f64;
    fn to_total_order_key(self) -> Self::Key;
    fn to_nan_greatest_key(self) -> Self::Key;

    /// Returns the minimum and maximum [`Self::to_total_order_key`] values for
    /// all negative `NaN`s (`-NaN < -inf`).
    fn neg_nan_key_bounds() -> (Self::Key, Self::Key);
    /// Returns the minimum and maximum [`Self::to_total_order_key`] values for
    /// all positive `NaN`s (`+NaN > +inf`).
    fn pos_nan_key_bounds() -> (Self::Key, Self::Key);

    #[inline]
    fn key_for_mode(self, mode: FloatOrder) -> Self::Key {
        mode.key_fn()(self)
    }

    #[inline]
    fn cmp_mode(self, other: Self, mode: FloatOrder) -> Ordering {
        self.key_for_mode(mode).cmp(&other.key_for_mode(mode))
    }
}

impl FloatValue for F16 {
    type Key = i16;

    const INFINITY: Self = Self::INFINITY;
    const NEG_INFINITY: Self = Self::NEG_INFINITY;
    const CANONICAL_NAN: Self = Self::from_bits(0x7e00);
    const MIN_TOTAL: Self = Self::from_bits(0xffff);
    const MAX_TOTAL: Self = Self::from_bits(0x7fff);

    #[inline]
    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }

    #[inline]
    fn is_sign_negative(self) -> bool {
        Self::is_sign_negative(self)
    }

    #[inline]
    fn canonical_zero(self) -> Self {
        if self == Self::ZERO { Self::ZERO } else { self }
    }

    #[inline]
    fn to_f64_lossless(self) -> f64 {
        self.to_f64()
    }

    #[inline]
    fn to_total_order_key(self) -> i16 {
        f16_total_order_key(self)
    }

    #[inline]
    fn to_nan_greatest_key(self) -> i16 {
        f16_nan_greatest_key(self)
    }

    #[inline]
    fn neg_nan_key_bounds() -> (i16, i16) {
        (
            Self::MIN_TOTAL.to_total_order_key(),
            Self::NEG_INFINITY.to_total_order_key() - 1,
        )
    }

    #[inline]
    fn pos_nan_key_bounds() -> (i16, i16) {
        (
            Self::INFINITY.to_total_order_key() + 1,
            Self::MAX_TOTAL.to_total_order_key(),
        )
    }
}

impl FloatValue for f32 {
    type Key = i32;

    const INFINITY: Self = Self::INFINITY;
    const NEG_INFINITY: Self = Self::NEG_INFINITY;
    const CANONICAL_NAN: Self = Self::from_bits(0x7fc0_0000);
    const MIN_TOTAL: Self = Self::from_bits(0xffff_ffff);
    const MAX_TOTAL: Self = Self::from_bits(0x7fff_ffff);

    #[inline]
    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }

    #[inline]
    fn is_sign_negative(self) -> bool {
        Self::is_sign_negative(self)
    }

    #[inline]
    fn canonical_zero(self) -> Self {
        if self == 0.0 { 0.0 } else { self }
    }

    #[inline]
    fn to_f64_lossless(self) -> f64 {
        f64::from(self)
    }

    #[inline]
    fn to_total_order_key(self) -> i32 {
        f32_total_order_key(self)
    }

    #[inline]
    fn to_nan_greatest_key(self) -> i32 {
        f32_nan_greatest_key(self)
    }

    #[inline]
    fn neg_nan_key_bounds() -> (i32, i32) {
        (
            Self::MIN_TOTAL.to_total_order_key(),
            Self::NEG_INFINITY.to_total_order_key() - 1,
        )
    }

    #[inline]
    fn pos_nan_key_bounds() -> (i32, i32) {
        (
            Self::INFINITY.to_total_order_key() + 1,
            Self::MAX_TOTAL.to_total_order_key(),
        )
    }
}

impl FloatValue for f64 {
    type Key = i64;

    const INFINITY: Self = Self::INFINITY;
    const NEG_INFINITY: Self = Self::NEG_INFINITY;
    const CANONICAL_NAN: Self = Self::from_bits(0x7ff8_0000_0000_0000);
    const MIN_TOTAL: Self = Self::from_bits(0xffff_ffff_ffff_ffff);
    const MAX_TOTAL: Self = Self::from_bits(0x7fff_ffff_ffff_ffff);

    #[inline]
    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }

    #[inline]
    fn is_sign_negative(self) -> bool {
        Self::is_sign_negative(self)
    }

    #[inline]
    fn canonical_zero(self) -> Self {
        if self == 0.0 { 0.0 } else { self }
    }

    #[inline]
    fn to_f64_lossless(self) -> f64 {
        self
    }

    #[inline]
    fn to_total_order_key(self) -> i64 {
        f64_total_order_key(self)
    }

    #[inline]
    fn to_nan_greatest_key(self) -> i64 {
        f64_nan_greatest_key(self)
    }

    #[inline]
    fn neg_nan_key_bounds() -> (i64, i64) {
        (
            Self::MIN_TOTAL.to_total_order_key(),
            Self::NEG_INFINITY.to_total_order_key() - 1,
        )
    }

    #[inline]
    fn pos_nan_key_bounds() -> (i64, i64) {
        (
            Self::INFINITY.to_total_order_key() + 1,
            Self::MAX_TOTAL.to_total_order_key(),
        )
    }
}

// ---------------------------------------------------------------------------
// Exact binary16 / binary32 rounding helpers

/// Smallest `f16` strictly greater than non-NaN `v` (where `-0.0` and `+0.0`
/// are equivalent and step to the smallest positive subnormal `0x0001`).
fn next_f16_up(v: F16) -> Option<F16> {
    let b = v.to_bits();
    if b == 0x7c00 {
        None
    } else if b == 0x0000 || b == 0x8000 {
        Some(F16::from_bits(0x0001))
    } else if (b & 0x8000) == 0 {
        Some(F16::from_bits(b + 1))
    } else {
        let next = b - 1;
        Some(if next == 0x8000 {
            F16::ZERO
        } else {
            F16::from_bits(next)
        })
    }
}

/// Largest `f16` strictly less than non-NaN `v` (where `-0.0` and `+0.0`
/// are equivalent and step to the largest negative subnormal `0x8001`).
fn next_f16_down(v: F16) -> Option<F16> {
    let b = v.to_bits();
    if b == 0xfc00 {
        None
    } else if b == 0x0000 || b == 0x8000 {
        Some(F16::from_bits(0x8001))
    } else if (b & 0x8000) == 0 {
        Some(F16::from_bits(b - 1))
    } else {
        Some(F16::from_bits(b + 1))
    }
}

/// Exact `f16` equal to non-NaN `x` (canonicalizing `-0.0` to `+0.0`).
pub(crate) fn exact_f16(x: f64) -> Option<F16> {
    debug_assert!(!x.is_nan());
    let c = F16::from_f64(x);
    (c.to_f64() == x).then(|| c.canonical_zero())
}

/// Smallest `f16` satisfying `v >= x` (when `inclusive`) or `v > x` (when
/// `!inclusive`) for non-NaN `x`; `None` if no finite/infinite `f16` satisfies the bound.
fn ceil_f16_bound(x: f64, inclusive: bool) -> Option<F16> {
    debug_assert!(!x.is_nan());
    let c = F16::from_f64(x);
    let cf = c.to_f64();
    if cf == x {
        if inclusive {
            Some(c.canonical_zero())
        } else {
            next_f16_up(c)
        }
    } else if cf > x {
        Some(c.canonical_zero())
    } else {
        next_f16_up(c)
    }
}

/// Largest `f16` satisfying `v <= x` (when `inclusive`) or `v < x` (when
/// `!inclusive`) for non-NaN `x`; `None` if no finite/infinite `f16` satisfies the bound.
fn floor_f16_bound(x: f64, inclusive: bool) -> Option<F16> {
    debug_assert!(!x.is_nan());
    let c = F16::from_f64(x);
    let cf = c.to_f64();
    if cf == x {
        if inclusive {
            Some(c.canonical_zero())
        } else {
            next_f16_down(c)
        }
    } else if cf < x {
        Some(c.canonical_zero())
    } else {
        next_f16_down(c)
    }
}

fn exact_f32(x: f64) -> Option<f32> {
    debug_assert!(!x.is_nan());
    let c = x as f32;
    (f64::from(c) == x).then(|| c.canonical_zero())
}

/// Smallest `f32` bound `(bound, inclusive)` equivalent to `v >= x` / `v > x`
/// over finite and infinite `f32` values.
fn lower_f32_bound(x: f64, inclusive: bool) -> Option<(f32, bool)> {
    debug_assert!(!x.is_nan());
    let c = x as f32;
    let cf = f64::from(c);
    if cf == x {
        if !inclusive && c == f32::INFINITY {
            return None;
        }
        Some((c.canonical_zero(), inclusive))
    } else if cf > x {
        Some((c.canonical_zero(), true))
    } else {
        let base = c.canonical_zero();
        if base == f32::INFINITY {
            None
        } else {
            Some((base.next_up().canonical_zero(), true))
        }
    }
}

/// Largest `f32` bound `(bound, inclusive)` equivalent to `v <= x` / `v < x`
/// over finite and infinite `f32` values.
fn upper_f32_bound(x: f64, inclusive: bool) -> Option<(f32, bool)> {
    debug_assert!(!x.is_nan());
    let c = x as f32;
    let cf = f64::from(c);
    if cf == x {
        if !inclusive && c == f32::NEG_INFINITY {
            return None;
        }
        Some((c.canonical_zero(), inclusive))
    } else if cf < x {
        Some((c.canonical_zero(), true))
    } else {
        let base = c.canonical_zero();
        if base == f32::NEG_INFINITY {
            None
        } else {
            Some((base.next_down().canonical_zero(), true))
        }
    }
}

// ---------------------------------------------------------------------------
// Native-width scalar extraction and mode-aware binding

/// Extracted floating-point scalar keeping native-width values (including
/// exact `NaN` bit patterns) untouched.
enum FloatScalar<F> {
    /// Scalar already at target width `F` (exact bits preserved).
    Native(F),
    /// Cross-width non-`NaN` scalar widened losslessly to `f64`.
    FiniteF64(f64),
    /// Cross-width `NaN` converted to target width `F` (sign bit preserved).
    CrossWidthNan(F),
}

fn invalid_float_scalar(s: &ScalarValue) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "Cannot compare floating-point column against scalar {s:?}"
    ))
}

trait FloatBindSpec: FloatValue {
    fn extract_scalar(s: &ScalarValue) -> Result<FloatScalar<Self>>;
    fn exact_from_f64(x: f64) -> Option<Self>;
    /// Tightens a native non-NaN lower bound `(v, inc)` when `v != +Inf` or `inc`.
    fn normalize_native_lower(v: Self, inc: bool) -> (Self, bool) {
        (v, inc)
    }
    /// Tightens a native non-NaN upper bound `(v, inc)` when `v != -Inf` or `inc`.
    fn normalize_native_upper(v: Self, inc: bool) -> (Self, bool) {
        (v, inc)
    }
    /// Lower bound over finite/infinite values for non-NaN `x`; returns `None`
    /// iff `x == +Inf && !inc`.
    fn lower_from_f64(x: f64, inc: bool) -> Option<(Self, bool)>;
    /// Upper bound over finite/infinite values for non-NaN `x`; returns `None`
    /// iff `x == -Inf && !inc`.
    fn upper_from_f64(x: f64, inc: bool) -> Option<(Self, bool)>;
    fn wrap(pred: FloatPred<Self>, mode: FloatOrder) -> TypedPred;
}

impl FloatBindSpec for F16 {
    fn extract_scalar(s: &ScalarValue) -> Result<FloatScalar<Self>> {
        match s {
            ScalarValue::Bytes(b) if b.len() == 2 => {
                Ok(FloatScalar::Native(Self::from_le_bytes([b[0], b[1]])))
            }
            ScalarValue::Float32(v) => {
                if v.is_nan() {
                    Ok(FloatScalar::CrossWidthNan(Self::from_f32(*v)))
                } else {
                    Ok(FloatScalar::FiniteF64(f64::from(*v)))
                }
            }
            ScalarValue::Float64(v) => {
                if v.is_nan() {
                    Ok(FloatScalar::CrossWidthNan(Self::from_f64(*v)))
                } else {
                    Ok(FloatScalar::FiniteF64(*v))
                }
            }
            other => Err(invalid_float_scalar(other)),
        }
    }

    fn exact_from_f64(x: f64) -> Option<Self> {
        exact_f16(x)
    }

    fn normalize_native_lower(v: Self, inc: bool) -> (Self, bool) {
        if inc {
            (v, true)
        } else {
            (
                next_f16_up(v).expect("caller handled +inf exclusive lower bound"),
                true,
            )
        }
    }

    fn normalize_native_upper(v: Self, inc: bool) -> (Self, bool) {
        if inc {
            (v, true)
        } else {
            (
                next_f16_down(v).expect("caller handled -inf exclusive upper bound"),
                true,
            )
        }
    }

    fn lower_from_f64(x: f64, inc: bool) -> Option<(Self, bool)> {
        ceil_f16_bound(x, inc).map(|v| (v, true))
    }

    fn upper_from_f64(x: f64, inc: bool) -> Option<(Self, bool)> {
        floor_f16_bound(x, inc).map(|v| (v, true))
    }

    fn wrap(pred: FloatPred<Self>, mode: FloatOrder) -> TypedPred {
        TypedPred::Float16(pred, mode)
    }
}

impl FloatBindSpec for f32 {
    fn extract_scalar(s: &ScalarValue) -> Result<FloatScalar<Self>> {
        match s {
            ScalarValue::Float32(v) => Ok(FloatScalar::Native(*v)),
            ScalarValue::Float64(v) => {
                if v.is_nan() {
                    Ok(FloatScalar::CrossWidthNan(*v as Self))
                } else {
                    Ok(FloatScalar::FiniteF64(*v))
                }
            }
            ScalarValue::Bytes(b) if b.len() == 2 => {
                let h = F16::from_le_bytes([b[0], b[1]]);
                if h.is_nan() {
                    Ok(FloatScalar::CrossWidthNan(h.to_f64() as Self))
                } else {
                    Ok(FloatScalar::FiniteF64(h.to_f64()))
                }
            }
            other => Err(invalid_float_scalar(other)),
        }
    }

    fn exact_from_f64(x: f64) -> Option<Self> {
        exact_f32(x)
    }

    fn lower_from_f64(x: f64, inc: bool) -> Option<(Self, bool)> {
        lower_f32_bound(x, inc)
    }

    fn upper_from_f64(x: f64, inc: bool) -> Option<(Self, bool)> {
        upper_f32_bound(x, inc)
    }

    fn wrap(pred: FloatPred<Self>, mode: FloatOrder) -> TypedPred {
        TypedPred::Float32(pred, mode)
    }
}

impl FloatBindSpec for f64 {
    fn extract_scalar(s: &ScalarValue) -> Result<FloatScalar<Self>> {
        match s {
            ScalarValue::Float64(v) => Ok(FloatScalar::Native(*v)),
            ScalarValue::Float32(v) => {
                if v.is_nan() {
                    Ok(FloatScalar::CrossWidthNan(Self::from(*v)))
                } else {
                    Ok(FloatScalar::FiniteF64(Self::from(*v)))
                }
            }
            ScalarValue::Bytes(b) if b.len() == 2 => {
                let h = F16::from_le_bytes([b[0], b[1]]);
                if h.is_nan() {
                    Ok(FloatScalar::CrossWidthNan(h.to_f64()))
                } else {
                    Ok(FloatScalar::FiniteF64(h.to_f64()))
                }
            }
            other => Err(invalid_float_scalar(other)),
        }
    }

    fn exact_from_f64(x: f64) -> Option<Self> {
        Some(x.canonical_zero())
    }

    fn lower_from_f64(x: f64, inc: bool) -> Option<(Self, bool)> {
        (inc || x != Self::INFINITY).then(|| (x.canonical_zero(), inc))
    }

    fn upper_from_f64(x: f64, inc: bool) -> Option<(Self, bool)> {
        (inc || x != Self::NEG_INFINITY).then(|| (x.canonical_zero(), inc))
    }

    fn wrap(pred: FloatPred<Self>, mode: FloatOrder) -> TypedPred {
        TypedPred::Float64(pred, mode)
    }
}

enum BoundResult<F> {
    Impossible,
    Unbounded,
    Bound(F, bool),
}

fn bind_exact_scalar<F: FloatBindSpec>(s: &ScalarValue, mode: FloatOrder) -> Result<Option<F>> {
    match F::extract_scalar(s)? {
        FloatScalar::Native(v) if v.is_nan() => Ok(match mode {
            FloatOrder::Ieee => None,
            FloatOrder::TotalOrder => Some(v),
            FloatOrder::NanGreatest => Some(F::CANONICAL_NAN),
        }),
        FloatScalar::Native(v) => Ok(Some(v.canonical_zero())),
        FloatScalar::CrossWidthNan(v) => Ok(match mode {
            FloatOrder::Ieee => None,
            FloatOrder::TotalOrder => Some(v),
            FloatOrder::NanGreatest => Some(F::CANONICAL_NAN),
        }),
        FloatScalar::FiniteF64(x) => Ok(F::exact_from_f64(x)),
    }
}

fn bind_lower_bound<F: FloatBindSpec>(
    scalar: FloatScalar<F>,
    inc: bool,
    mode: FloatOrder,
) -> BoundResult<F> {
    let bind_nan = |v: F| match mode {
        FloatOrder::Ieee => BoundResult::Impossible,
        FloatOrder::NanGreatest => {
            if inc {
                BoundResult::Bound(F::CANONICAL_NAN, true)
            } else {
                BoundResult::Impossible
            }
        }
        FloatOrder::TotalOrder => {
            let k = v.to_total_order_key();
            if !inc && k == F::MAX_TOTAL.to_total_order_key() {
                BoundResult::Impossible
            } else if inc && k == F::MIN_TOTAL.to_total_order_key() {
                BoundResult::Unbounded
            } else {
                BoundResult::Bound(v, inc)
            }
        }
    };
    let normalize_non_nan = |v: F, v_inc: bool| {
        if v_inc && v.to_total_order_key() == F::NEG_INFINITY.to_total_order_key() {
            match mode {
                FloatOrder::Ieee | FloatOrder::NanGreatest => BoundResult::Unbounded,
                FloatOrder::TotalOrder => BoundResult::Bound(F::NEG_INFINITY, true),
            }
        } else {
            BoundResult::Bound(v, v_inc)
        }
    };
    let gt_pos_inf = || match mode {
        FloatOrder::Ieee => BoundResult::Impossible,
        FloatOrder::TotalOrder => BoundResult::Bound(F::INFINITY, false),
        FloatOrder::NanGreatest => BoundResult::Bound(F::CANONICAL_NAN, true),
    };

    match scalar {
        FloatScalar::Native(v) if v.is_nan() => bind_nan(v),
        FloatScalar::CrossWidthNan(v) => bind_nan(v),
        FloatScalar::Native(v) => {
            let v = v.canonical_zero();
            if !inc && v.to_total_order_key() == F::INFINITY.to_total_order_key() {
                return gt_pos_inf();
            }
            let (b, b_inc) = F::normalize_native_lower(v, inc);
            normalize_non_nan(b, b_inc)
        }
        FloatScalar::FiniteF64(x) => match F::lower_from_f64(x, inc) {
            None => gt_pos_inf(),
            Some((b, b_inc)) => normalize_non_nan(b, b_inc),
        },
    }
}

fn bind_upper_bound<F: FloatBindSpec>(
    scalar: FloatScalar<F>,
    inc: bool,
    mode: FloatOrder,
) -> BoundResult<F> {
    let bind_nan = |v: F| match mode {
        FloatOrder::Ieee => BoundResult::Impossible,
        FloatOrder::NanGreatest => {
            if inc {
                BoundResult::Unbounded
            } else {
                BoundResult::Bound(F::INFINITY, true)
            }
        }
        FloatOrder::TotalOrder => {
            let k = v.to_total_order_key();
            if !inc && k == F::MIN_TOTAL.to_total_order_key() {
                BoundResult::Impossible
            } else if inc && k == F::MAX_TOTAL.to_total_order_key() {
                BoundResult::Unbounded
            } else {
                BoundResult::Bound(v, inc)
            }
        }
    };
    let normalize_non_nan = |v: F, v_inc: bool| {
        if v_inc && v.to_total_order_key() == F::INFINITY.to_total_order_key() {
            match mode {
                FloatOrder::Ieee => BoundResult::Unbounded,
                FloatOrder::TotalOrder | FloatOrder::NanGreatest => {
                    BoundResult::Bound(F::INFINITY, true)
                }
            }
        } else {
            BoundResult::Bound(v, v_inc)
        }
    };
    let lt_neg_inf = || match mode {
        FloatOrder::Ieee | FloatOrder::NanGreatest => BoundResult::Impossible,
        FloatOrder::TotalOrder => BoundResult::Bound(F::NEG_INFINITY, false),
    };

    match scalar {
        FloatScalar::Native(v) if v.is_nan() => bind_nan(v),
        FloatScalar::CrossWidthNan(v) => bind_nan(v),
        FloatScalar::Native(v) => {
            let v = v.canonical_zero();
            if !inc && v.to_total_order_key() == F::NEG_INFINITY.to_total_order_key() {
                return lt_neg_inf();
            }
            let (b, b_inc) = F::normalize_native_upper(v, inc);
            normalize_non_nan(b, b_inc)
        }
        FloatScalar::FiniteF64(x) => match F::upper_from_f64(x, inc) {
            None => lt_neg_inf(),
            Some((b, b_inc)) => normalize_non_nan(b, b_inc),
        },
    }
}

/// Result of simplifying a normalized floating-point range under a
/// [`FloatOrder`].
pub(super) enum FloatRangeFold<F> {
    /// No non-null value satisfies the range.
    Empty,
    /// Every non-null value satisfies the range.
    Full,
    /// Non-trivial floating-point predicate.
    Pred(FloatPred<F>),
}

/// Simplifies a normalized floating-point range `(lower, upper)` under `mode`.
pub(super) fn finalize_float_range<F: FloatValue>(
    lower: Option<(F, bool)>,
    upper: Option<(F, bool)>,
    mode: FloatOrder,
) -> FloatRangeFold<F> {
    if let (Some((l, l_inc)), Some((h, h_inc))) = (lower, upper) {
        match l.cmp_mode(h, mode) {
            Ordering::Greater => return FloatRangeFold::Empty,
            Ordering::Equal if !l_inc || !h_inc => return FloatRangeFold::Empty,
            Ordering::Equal => return FloatRangeFold::Pred(FloatPred::Eq(l)),
            Ordering::Less => {}
        }
    }
    match mode {
        FloatOrder::Ieee => {
            // Even `[-inf, +inf]` MUST remain a `Range` under `Ieee`, because
            // `NaN` fails every `Range` in IEEE 754 partial order.
            FloatRangeFold::Pred(FloatPred::Range { lower, upper })
        }
        FloatOrder::NanGreatest => match (lower, upper) {
            (None, None) => FloatRangeFold::Full,
            (Some((l, true)), None) if l.is_nan() => {
                FloatRangeFold::Pred(FloatPred::Eq(F::CANONICAL_NAN))
            }
            (None, Some((h, true)))
                if !h.is_nan() && h.to_total_order_key() == F::INFINITY.to_total_order_key() =>
            {
                FloatRangeFold::Pred(FloatPred::NotEq(F::CANONICAL_NAN))
            }
            _ => FloatRangeFold::Pred(FloatPred::Range { lower, upper }),
        },
        FloatOrder::TotalOrder => match (lower, upper) {
            (None, None) => FloatRangeFold::Full,
            (Some((l, true)), None)
                if l.to_total_order_key() == F::MAX_TOTAL.to_total_order_key() =>
            {
                FloatRangeFold::Pred(FloatPred::Eq(F::MAX_TOTAL))
            }
            (None, Some((h, true)))
                if h.to_total_order_key() == F::MIN_TOTAL.to_total_order_key() =>
            {
                FloatRangeFold::Pred(FloatPred::Eq(F::MIN_TOTAL))
            }
            _ => FloatRangeFold::Pred(FloatPred::Range { lower, upper }),
        },
    }
}

#[inline(never)]
fn bind_float_typed<F: FloatBindSpec>(
    predicate: &ValuePredicate,
    null_allowed: bool,
    mode: FloatOrder,
) -> Result<CompiledPredKind> {
    let wrap_pred = |pred: FloatPred<F>| CompiledPredKind::Value {
        pred: F::wrap(pred, mode),
        null_allowed,
    };

    match predicate {
        ValuePredicate::Eq(s) => Ok(match bind_exact_scalar::<F>(s, mode)? {
            Some(v) => wrap_pred(FloatPred::Eq(v)),
            None => CompiledPredKind::fold_empty(null_allowed),
        }),
        ValuePredicate::NotEq(s) => Ok(match bind_exact_scalar::<F>(s, mode)? {
            Some(v) => wrap_pred(FloatPred::NotEq(v)),
            None => CompiledPredKind::fold_non_null_tautology(null_allowed),
        }),
        ValuePredicate::Range { lower, upper } => {
            let lower_bound = bind_bound(lower.as_ref(), F::extract_scalar)?;
            let upper_bound = bind_bound(upper.as_ref(), F::extract_scalar)?;
            let lo = match lower_bound {
                None => None,
                Some((s, inc)) => match bind_lower_bound(s, inc, mode) {
                    BoundResult::Impossible => {
                        return Ok(CompiledPredKind::fold_empty(null_allowed));
                    }
                    BoundResult::Unbounded => None,
                    BoundResult::Bound(v, b_inc) => Some((v, b_inc)),
                },
            };
            let hi = match upper_bound {
                None => None,
                Some((s, inc)) => match bind_upper_bound(s, inc, mode) {
                    BoundResult::Impossible => {
                        return Ok(CompiledPredKind::fold_empty(null_allowed));
                    }
                    BoundResult::Unbounded => None,
                    BoundResult::Bound(v, b_inc) => Some((v, b_inc)),
                },
            };
            Ok(match finalize_float_range(lo, hi, mode) {
                FloatRangeFold::Empty => CompiledPredKind::fold_empty(null_allowed),
                FloatRangeFold::Full => CompiledPredKind::fold_non_null_tautology(null_allowed),
                FloatRangeFold::Pred(p) => wrap_pred(p),
            })
        }
        ValuePredicate::In(vs) | ValuePredicate::NotIn(vs) => {
            let negated = matches!(predicate, ValuePredicate::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                if let Some(v) = bind_exact_scalar::<F>(s, mode)? {
                    vals.push(v);
                }
            }
            par1_ir::sort::sort_by(&mut vals, |a, b| a.cmp_mode(*b, mode).is_lt());
            vals.dedup_by_key(|v| v.key_for_mode(mode));
            Ok(FloatPred::of_set(vals, negated).map_or_else(
                || CompiledPredKind::fold_no_points(negated, null_allowed),
                wrap_pred,
            ))
        }
        ValuePredicate::StartsWith(_)
        | ValuePredicate::EndsWith(_)
        | ValuePredicate::Contains(_)
        | ValuePredicate::NotContains(_)
        | ValuePredicate::Like { .. } => Err(string_pred_invalid()),
        ValuePredicate::IsNull | ValuePredicate::IsNotNull => unreachable!(),
        _ => crate::nyi(format_args!("ValuePredicate variant {predicate:?}")),
    }
}

pub(super) fn bind_float16(
    predicate: &ValuePredicate,
    null_allowed: bool,
    mode: FloatOrder,
) -> Result<CompiledPredKind> {
    bind_float_typed::<F16>(predicate, null_allowed, mode)
}

pub(super) fn bind_float32(
    predicate: &ValuePredicate,
    null_allowed: bool,
    mode: FloatOrder,
) -> Result<CompiledPredKind> {
    bind_float_typed::<f32>(predicate, null_allowed, mode)
}

pub(super) fn bind_float64(
    predicate: &ValuePredicate,
    null_allowed: bool,
    mode: FloatOrder,
) -> Result<CompiledPredKind> {
    bind_float_typed::<f64>(predicate, null_allowed, mode)
}

#[cfg(test)]
#[test]
fn binary16_bounds_match_search_over_representable_values() {
    let values: Vec<_> = (0x8001..=0xfc00)
        .rev()
        .chain(0..=0x7c00)
        .map(|bits| (half::f16::from_bits(bits).to_f64(), bits))
        .collect();
    let check = |x| {
        let ge = values.partition_point(|v| v.0 < x);
        let gt = values.partition_point(|v| v.0 <= x);
        let get = |i| values.get(i).map(|&(_, bits)| bits);
        let prior = |i: usize| i.checked_sub(1).and_then(get);
        assert_eq!(
            exact_f16(x).map(F16::to_bits),
            if ge == gt { None } else { get(ge) }
        );
        assert_eq!(ceil_f16_bound(x, true).map(F16::to_bits), get(ge));
        assert_eq!(ceil_f16_bound(x, false).map(F16::to_bits), get(gt));
        assert_eq!(floor_f16_bound(x, true).map(F16::to_bits), prior(gt));
        assert_eq!(floor_f16_bound(x, false).map(F16::to_bits), prior(ge));
    };
    for &(x, _) in &values {
        check(x);
        check(x.next_up());
        check(x.next_down());
    }
    check(-0.0);
}
