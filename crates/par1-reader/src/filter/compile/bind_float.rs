//! IEEE 754 `Float16` / `Float32` / `Float64` domain binding with SQL float
//! comparison semantics (`-0.0 == +0.0`, `NaN` ordering/equality, exact
//! `f16`/`f32` bound rounding).

use par1_format::errors::{ParquetError, Result};

use super::super::{ColumnPredicate, ScalarValue};
use super::bind::{bind_bound, null_fold_empty, null_fold_no_points, null_fold_non_null_tautology};
use super::{F16, FloatPred, TypedPredicate};

// ---------------------------------------------------------------------------
// Float16 / Float32 / Float64 binding (SQL float semantics, exact f16/f32 rounding)

fn scalar_as_f64(s: &ScalarValue) -> Result<f64> {
    match s {
        ScalarValue::Float32(v) => Ok(f64::from(*v)),
        ScalarValue::Float64(v) => Ok(*v),
        ScalarValue::Bytes(b) if b.len() == 2 => Ok(F16::from_le_bytes([b[0], b[1]]).to_f64()),
        other => Err(ParquetError::InvalidInput(format!(
            "Cannot compare floating-point column against scalar {other:?}"
        ))),
    }
}

#[inline]
fn canonical_zero_f16(v: F16) -> F16 {
    if v == F16::ZERO { F16::ZERO } else { v }
}

#[inline]
fn canonical_zero_f32(v: f32) -> f32 {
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
fn exact_f16(x: f64) -> Option<F16> {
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

pub(super) fn bind_float16(
    predicate: &ColumnPredicate,
    null_allowed: bool,
) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                return Ok(null_fold_empty(null_allowed));
            }
            match exact_f16(x) {
                Some(v) => Ok(TypedPredicate::Float16(FloatPred::Eq(v))),
                None => Ok(null_fold_empty(null_allowed)),
            }
        }
        ColumnPredicate::NotEq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                return Ok(null_fold_non_null_tautology(null_allowed));
            }
            match exact_f16(x) {
                Some(v) => Ok(TypedPredicate::Float16(FloatPred::NotEq(v))),
                None => Ok(null_fold_non_null_tautology(null_allowed)),
            }
        }
        ColumnPredicate::Range { lower, upper } => {
            let lower_bound = bind_bound(lower.as_ref(), scalar_as_f64)?;
            let upper_bound = bind_bound(upper.as_ref(), scalar_as_f64)?;
            let lo = match lower_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    let Some(bound) = ceil_f16_bound(x, inc) else {
                        return Ok(null_fold_empty(null_allowed));
                    };
                    Some(bound)
                }
            };
            let hi = match upper_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    let Some(bound) = floor_f16_bound(x, inc) else {
                        return Ok(null_fold_empty(null_allowed));
                    };
                    Some(bound)
                }
            };
            if let (Some(l), Some(h)) = (lo, hi) {
                if l > h {
                    return Ok(null_fold_empty(null_allowed));
                }
                if l == h {
                    return Ok(TypedPredicate::Float16(FloatPred::Eq(l)));
                }
            }
            // Note: even `[-inf, +inf]` MUST remain a `Range`, because `NaN`
            // fails `Range` in SQL semantics.
            Ok(TypedPredicate::Float16(FloatPred::Range {
                lower: lo.filter(|&v| v > F16::NEG_INFINITY).map(|v| (v, true)),
                upper: hi.filter(|&v| v < F16::INFINITY).map(|v| (v, true)),
            }))
        }
        ColumnPredicate::In(vs) | ColumnPredicate::NotIn(vs) => {
            let negated = matches!(predicate, ColumnPredicate::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let x = scalar_as_f64(s)?;
                if !x.is_nan()
                    && let Some(v) = exact_f16(x)
                {
                    vals.push(v);
                }
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            vals.dedup();
            Ok(FloatPred::of_set(vals, negated).map_or_else(
                || null_fold_no_points(negated, null_allowed),
                TypedPredicate::Float16,
            ))
        }
        ColumnPredicate::StartsWith(_)
        | ColumnPredicate::EndsWith(_)
        | ColumnPredicate::Contains(_)
        | ColumnPredicate::NotContains(_)
        | ColumnPredicate::Like { .. } => Err(ParquetError::InvalidInput(
            "StartsWith/EndsWith/Contains/NotContains/Like is only valid on string or binary columns"
                .to_string(),
        )),
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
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

pub(super) fn bind_float32(
    predicate: &ColumnPredicate,
    null_allowed: bool,
) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                return Ok(null_fold_empty(null_allowed));
            }
            match exact_f32(x) {
                Some(v) => Ok(TypedPredicate::Float32(FloatPred::Eq(v))),
                None => Ok(null_fold_empty(null_allowed)),
            }
        }
        ColumnPredicate::NotEq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                return Ok(null_fold_non_null_tautology(null_allowed));
            }
            match exact_f32(x) {
                Some(v) => Ok(TypedPredicate::Float32(FloatPred::NotEq(v))),
                None => Ok(null_fold_non_null_tautology(null_allowed)),
            }
        }
        ColumnPredicate::Range { lower, upper } => {
            let lower_bound = bind_bound(lower.as_ref(), scalar_as_f64)?;
            let upper_bound = bind_bound(upper.as_ref(), scalar_as_f64)?;
            let lo = match lower_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    let Some(bound) = lower_f32_bound(x, inc) else {
                        return Ok(null_fold_empty(null_allowed));
                    };
                    Some(bound)
                }
            };
            let hi = match upper_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    let Some(bound) = upper_f32_bound(x, inc) else {
                        return Ok(null_fold_empty(null_allowed));
                    };
                    Some(bound)
                }
            };
            if let (Some((l, l_inc)), Some((h, h_inc))) = (lo, hi) {
                if l > h || (l == h && (!l_inc || !h_inc)) {
                    return Ok(null_fold_empty(null_allowed));
                }
                if l == h {
                    return Ok(TypedPredicate::Float32(FloatPred::Eq(l)));
                }
            }
            Ok(TypedPredicate::Float32(FloatPred::Range {
                lower: lo.filter(|&(v, inc)| !(v == f32::NEG_INFINITY && inc)),
                upper: hi.filter(|&(v, inc)| !(v == f32::INFINITY && inc)),
            }))
        }
        ColumnPredicate::In(vs) | ColumnPredicate::NotIn(vs) => {
            let negated = matches!(predicate, ColumnPredicate::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let x = scalar_as_f64(s)?;
                if !x.is_nan()
                    && let Some(v) = exact_f32(x)
                {
                    vals.push(v);
                }
            }
            vals.sort_by(f32::total_cmp);
            vals.dedup();
            Ok(FloatPred::of_set(vals, negated).map_or_else(
                || null_fold_no_points(negated, null_allowed),
                TypedPredicate::Float32,
            ))
        }
        ColumnPredicate::StartsWith(_)
        | ColumnPredicate::EndsWith(_)
        | ColumnPredicate::Contains(_)
        | ColumnPredicate::NotContains(_)
        | ColumnPredicate::Like { .. } => Err(ParquetError::InvalidInput(
            "StartsWith/EndsWith/Contains/NotContains/Like is only valid on string or binary columns"
                .to_string(),
        )),
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}

pub(super) fn bind_float64(
    predicate: &ColumnPredicate,
    null_allowed: bool,
) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                Ok(null_fold_empty(null_allowed))
            } else {
                Ok(TypedPredicate::Float64(FloatPred::Eq(canonical_zero_f64(
                    x,
                ))))
            }
        }
        ColumnPredicate::NotEq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else {
                Ok(TypedPredicate::Float64(FloatPred::NotEq(
                    canonical_zero_f64(x),
                )))
            }
        }
        ColumnPredicate::Range { lower, upper } => {
            let lower_bound = bind_bound(lower.as_ref(), scalar_as_f64)?;
            let upper_bound = bind_bound(upper.as_ref(), scalar_as_f64)?;
            let lo = match lower_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() || (!inc && x == f64::INFINITY) {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    Some((canonical_zero_f64(x), inc))
                }
            };
            let hi = match upper_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() || (!inc && x == f64::NEG_INFINITY) {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    Some((canonical_zero_f64(x), inc))
                }
            };
            if let (Some((l, l_inc)), Some((h, h_inc))) = (lo, hi) {
                if l > h || (l == h && (!l_inc || !h_inc)) {
                    return Ok(null_fold_empty(null_allowed));
                }
                if l == h {
                    return Ok(TypedPredicate::Float64(FloatPred::Eq(l)));
                }
            }
            Ok(TypedPredicate::Float64(FloatPred::Range {
                lower: lo.filter(|&(v, inc)| !(v == f64::NEG_INFINITY && inc)),
                upper: hi.filter(|&(v, inc)| !(v == f64::INFINITY && inc)),
            }))
        }
        ColumnPredicate::In(vs) | ColumnPredicate::NotIn(vs) => {
            let negated = matches!(predicate, ColumnPredicate::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let x = scalar_as_f64(s)?;
                if !x.is_nan() {
                    vals.push(canonical_zero_f64(x));
                }
            }
            vals.sort_by(f64::total_cmp);
            vals.dedup();
            Ok(FloatPred::of_set(vals, negated).map_or_else(
                || null_fold_no_points(negated, null_allowed),
                TypedPredicate::Float64,
            ))
        }
        ColumnPredicate::StartsWith(_)
        | ColumnPredicate::EndsWith(_)
        | ColumnPredicate::Contains(_)
        | ColumnPredicate::NotContains(_)
        | ColumnPredicate::Like { .. } => Err(ParquetError::InvalidInput(
            "StartsWith/EndsWith/Contains/NotContains/Like is only valid on string or binary columns"
                .to_string(),
        )),
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}
