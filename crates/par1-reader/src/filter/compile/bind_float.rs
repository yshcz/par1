//! IEEE 754 `Float16` / `Float32` / `Float64` domain binding with SQL float
//! comparison semantics (`-0.0 == +0.0`, `NaN` ordering/equality, exact
//! `f16`/`f32` bound rounding).

use par1_format::errors::{ParquetError, Result};

use super::super::{ColumnPred, ScalarValue};
use super::bound::{bind_bound, string_pred_invalid};
use super::{CompiledPredKind, F16, FloatPred, TypedPred};

// ---------------------------------------------------------------------------
// Float16 / Float32 / Float64 binding (SQL float semantics, exact f16/f32 rounding)

fn scalar_as_f64(s: &ScalarValue) -> Result<f64> {
    match s {
        ScalarValue::Float32(v) => Ok(f64::from(*v)),
        ScalarValue::Float64(v) => Ok(*v),
        ScalarValue::Bytes(b) if b.len() == 2 => Ok(F16::from_le_bytes([b[0], b[1]]).to_f64()),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "Cannot compare floating-point column against scalar {other:?}"
        ))),
    }
}

#[inline]
pub(super) fn canonical_zero_f16(v: F16) -> F16 {
    if v == F16::ZERO { F16::ZERO } else { v }
}

#[inline]
pub(super) fn canonical_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn canonical_zero_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Smallest `f16` strictly greater than non-NaN `v` (where `-0.0` and `+0.0`
/// are equivalent and step to the smallest positive subnormal `0x0001`).
fn next_f16_up(v: F16) -> Option<F16> {
    if v == F16::INFINITY {
        return None;
    }
    if v == F16::ZERO {
        return Some(F16::from_bits(0x0001));
    }
    let bits = v.to_bits();
    if bits & 0x8000 == 0 {
        Some(F16::from_bits(bits + 1))
    } else {
        let next = bits - 1;
        if next == 0x8000 {
            Some(F16::ZERO)
        } else {
            Some(F16::from_bits(next))
        }
    }
}

/// Largest `f16` strictly less than non-NaN `v` (where `-0.0` and `+0.0` are
/// equivalent and step to the largest negative subnormal `0x8001`).
fn next_f16_down(v: F16) -> Option<F16> {
    if v == F16::NEG_INFINITY {
        return None;
    }
    if v == F16::ZERO {
        return Some(F16::from_bits(0x8001));
    }
    let bits = v.to_bits();
    if bits & 0x8000 == 0 {
        Some(F16::from_bits(bits - 1))
    } else {
        Some(F16::from_bits(bits + 1))
    }
}

/// Exact `f16` representation of non-NaN `x`, or `None` if `x` is not exactly
/// representable in IEEE 754 binary16.
pub(crate) fn exact_f16(x: f64) -> Option<F16> {
    debug_assert!(!x.is_nan());
    let c = F16::from_f64(x);
    (c.to_f64() == x).then(|| canonical_zero_f16(c))
}

/// Smallest `f16` satisfying `v >= x` (when `inclusive`) or `v > x` (when
/// `!inclusive`) for non-NaN `x`; `None` if no `f16` satisfies the bound.
fn ceil_f16_bound(x: f64, inclusive: bool) -> Option<F16> {
    debug_assert!(!x.is_nan());
    let c = F16::from_f64(x);
    let cf = c.to_f64();
    if cf == x {
        if inclusive {
            Some(canonical_zero_f16(c))
        } else {
            next_f16_up(c)
        }
    } else if cf > x {
        Some(canonical_zero_f16(c))
    } else {
        next_f16_up(c)
    }
}

/// Largest `f16` satisfying `v <= x` (when `inclusive`) or `v < x` (when
/// `!inclusive`) for non-NaN `x`; `None` if no `f16` satisfies the bound.
fn floor_f16_bound(x: f64, inclusive: bool) -> Option<F16> {
    debug_assert!(!x.is_nan());
    let c = F16::from_f64(x);
    let cf = c.to_f64();
    if cf == x {
        if inclusive {
            Some(canonical_zero_f16(c))
        } else {
            next_f16_down(c)
        }
    } else if cf < x {
        Some(canonical_zero_f16(c))
    } else {
        next_f16_down(c)
    }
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

enum BoundFloat {
    Folded(CompiledPredKind),
    Pred(FloatPred<f64>),
}

#[inline(never)]
fn bind_float_f64(
    predicate: &ColumnPred,
    null_allowed: bool,
    exact: fn(f64) -> Option<f64>,
    lower_fn: fn(f64, bool) -> Option<(f64, bool)>,
    upper_fn: fn(f64, bool) -> Option<(f64, bool)>,
) -> Result<BoundFloat> {
    match predicate {
        ColumnPred::Eq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                return Ok(BoundFloat::Folded(CompiledPredKind::fold_empty(
                    null_allowed,
                )));
            }
            Ok(match exact(x) {
                Some(v) => BoundFloat::Pred(FloatPred::Eq(v)),
                None => BoundFloat::Folded(CompiledPredKind::fold_empty(null_allowed)),
            })
        }
        ColumnPred::NotEq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                return Ok(BoundFloat::Folded(
                    CompiledPredKind::fold_non_null_tautology(null_allowed),
                ));
            }
            Ok(match exact(x) {
                Some(v) => BoundFloat::Pred(FloatPred::NotEq(v)),
                None => BoundFloat::Folded(CompiledPredKind::fold_non_null_tautology(null_allowed)),
            })
        }
        ColumnPred::Range { lower, upper } => {
            let lower_bound = bind_bound(lower.as_ref(), scalar_as_f64)?;
            let upper_bound = bind_bound(upper.as_ref(), scalar_as_f64)?;
            let lo = match lower_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() {
                        return Ok(BoundFloat::Folded(CompiledPredKind::fold_empty(
                            null_allowed,
                        )));
                    }
                    let Some(bound) = lower_fn(x, inc) else {
                        return Ok(BoundFloat::Folded(CompiledPredKind::fold_empty(
                            null_allowed,
                        )));
                    };
                    Some(bound)
                }
            };
            let hi = match upper_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() {
                        return Ok(BoundFloat::Folded(CompiledPredKind::fold_empty(
                            null_allowed,
                        )));
                    }
                    let Some(bound) = upper_fn(x, inc) else {
                        return Ok(BoundFloat::Folded(CompiledPredKind::fold_empty(
                            null_allowed,
                        )));
                    };
                    Some(bound)
                }
            };
            if let (Some((l, l_inc)), Some((h, h_inc))) = (lo, hi) {
                if l > h || (l == h && (!l_inc || !h_inc)) {
                    return Ok(BoundFloat::Folded(CompiledPredKind::fold_empty(
                        null_allowed,
                    )));
                }
                if l == h {
                    return Ok(BoundFloat::Pred(FloatPred::Eq(l)));
                }
            }
            // Note: even `[-inf, +inf]` MUST remain a `Range`, because `NaN`
            // fails `Range` in SQL semantics.
            Ok(BoundFloat::Pred(FloatPred::Range {
                lower: lo.filter(|&(v, inc)| !(v == f64::NEG_INFINITY && inc)),
                upper: hi.filter(|&(v, inc)| !(v == f64::INFINITY && inc)),
            }))
        }
        ColumnPred::In(vs) | ColumnPred::NotIn(vs) => {
            let negated = matches!(predicate, ColumnPred::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let x = scalar_as_f64(s)?;
                if !x.is_nan()
                    && let Some(v) = exact(x)
                {
                    vals.push(v);
                }
            }
            par1_ir::sort::sort_by(&mut vals, |a, b| a.total_cmp(b).is_lt());
            vals.dedup();
            Ok(FloatPred::of_set(vals, negated).map_or_else(
                || BoundFloat::Folded(CompiledPredKind::fold_no_points(negated, null_allowed)),
                BoundFloat::Pred,
            ))
        }
        ColumnPred::StartsWith(_)
        | ColumnPred::EndsWith(_)
        | ColumnPred::Contains(_)
        | ColumnPred::NotContains(_)
        | ColumnPred::Like { .. } => Err(string_pred_invalid()),
        ColumnPred::IsNull | ColumnPred::IsNotNull => unreachable!(),
        _ => crate::nyi(format_args!("ColumnPred variant {predicate:?}")),
    }
}

pub(super) fn bind_float16(predicate: &ColumnPred, null_allowed: bool) -> Result<CompiledPredKind> {
    match bind_float_f64(
        predicate,
        null_allowed,
        |x| exact_f16(x).map(F16::to_f64),
        |x, inc| ceil_f16_bound(x, inc).map(|v| (v.to_f64(), true)),
        |x, inc| floor_f16_bound(x, inc).map(|v| (v.to_f64(), true)),
    )? {
        BoundFloat::Folded(kind) => Ok(kind),
        BoundFloat::Pred(p) => Ok(CompiledPredKind::Value {
            pred: TypedPred::Float16(p.map(|v| canonical_zero_f16(F16::from_f64(v)))),
            null_allowed,
        }),
    }
}

fn exact_f32(x: f64) -> Option<f32> {
    debug_assert!(!x.is_nan());
    let c = x as f32;
    (f64::from(c) == x).then(|| canonical_zero_f32(c))
}

/// Smallest `f32` bound `(bound, inclusive)` equivalent to `v >= x` / `v > x`.
fn lower_f32_bound(x: f64, inclusive: bool) -> Option<(f32, bool)> {
    debug_assert!(!x.is_nan());
    let c = x as f32;
    let cf = f64::from(c);
    if cf == x {
        if !inclusive && c == f32::INFINITY {
            return None;
        }
        Some((canonical_zero_f32(c), inclusive))
    } else if cf > x {
        Some((canonical_zero_f32(c), true))
    } else {
        // `c` rounded down below `x`: smallest `f32` above `x` is `next_up(c)`
        // (treating `-0.0` and `+0.0` as identical `0.0`).
        let base = canonical_zero_f32(c);
        if base == f32::INFINITY {
            None
        } else {
            Some((canonical_zero_f32(base.next_up()), true))
        }
    }
}

/// Largest `f32` bound `(bound, inclusive)` equivalent to `v <= x` / `v < x`.
fn upper_f32_bound(x: f64, inclusive: bool) -> Option<(f32, bool)> {
    debug_assert!(!x.is_nan());
    let c = x as f32;
    let cf = f64::from(c);
    if cf == x {
        if !inclusive && c == f32::NEG_INFINITY {
            return None;
        }
        Some((canonical_zero_f32(c), inclusive))
    } else if cf < x {
        Some((canonical_zero_f32(c), true))
    } else {
        let base = canonical_zero_f32(c);
        if base == f32::NEG_INFINITY {
            None
        } else {
            Some((canonical_zero_f32(base.next_down()), true))
        }
    }
}

pub(super) fn bind_float32(predicate: &ColumnPred, null_allowed: bool) -> Result<CompiledPredKind> {
    match bind_float_f64(
        predicate,
        null_allowed,
        |x| exact_f32(x).map(f64::from),
        |x, inc| lower_f32_bound(x, inc).map(|(v, i)| (f64::from(v), i)),
        |x, inc| upper_f32_bound(x, inc).map(|(v, i)| (f64::from(v), i)),
    )? {
        BoundFloat::Folded(kind) => Ok(kind),
        BoundFloat::Pred(p) => Ok(CompiledPredKind::Value {
            pred: TypedPred::Float32(p.map(|v| canonical_zero_f32(v as f32))),
            null_allowed,
        }),
    }
}

pub(super) fn bind_float64(predicate: &ColumnPred, null_allowed: bool) -> Result<CompiledPredKind> {
    match bind_float_f64(
        predicate,
        null_allowed,
        |x| Some(canonical_zero_f64(x)),
        |x, inc| (inc || x != f64::INFINITY).then(|| (canonical_zero_f64(x), inc)),
        |x, inc| (inc || x != f64::NEG_INFINITY).then(|| (canonical_zero_f64(x), inc)),
    )? {
        BoundFloat::Folded(kind) => Ok(kind),
        BoundFloat::Pred(p) => Ok(CompiledPredKind::Value {
            pred: TypedPred::Float64(p),
            null_allowed,
        }),
    }
}
