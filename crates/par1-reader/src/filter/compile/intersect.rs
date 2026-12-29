//! Combines predicates that must hold on the same column.
//!
//! For example, `x >= 10` and `x < 5` rule out every non-null value.
//! The compiler can use such contradictions to skip work before it
//! has any column statistics.

use std::cmp::Ordering;

use par1_ir::column::Int256;

use super::bind_float::{FloatOrder, FloatRangeFold, FloatValue, finalize_float_range};
use super::{
    BytesPred, CmpPred, CompiledPred, CompiledPredKind, CompiledVirtualPred, FloatPred, OrdPred,
    PruneCaps, TypedPred, VirtualPredKind, fixed_byte_width, for_each_int_pred,
};
use crate::settings::VirtualColumnKind;

impl CompiledPred {
    /// Conjunction (`self AND other`) of two predicates on the **same leaf**,
    /// preserving NULL acceptability accurately (e.g. `IsNull AND Eq(7, true)`
    /// folds to `IsNull`, not `AlwaysFalse`) and floating-point `NaN` semantics
    /// (an unbounded float `Range` never folds to `IsNotNull` or `AlwaysTrue`).
    ///
    /// Returns `Some(combined)` when the two predicates simplify into one
    /// equivalent predicate, or `None` when they should remain separate
    /// conjunctive predicates.
    #[inline(never)]
    pub(crate) fn intersect(&self, other: &Self) -> Option<Self> {
        if self.target.leaf != other.target.leaf {
            return None;
        }
        let null_ok = self.passes_null() && other.passes_null();
        let (a, b) = match (&self.kind, &other.kind) {
            (CompiledPredKind::AlwaysFalse, _) | (_, CompiledPredKind::AlwaysFalse) => {
                return Some(Self::terminal(
                    self.target.clone(),
                    CompiledPredKind::AlwaysFalse,
                ));
            }
            (CompiledPredKind::AlwaysTrue, _) => return Some(other.clone()),
            (_, CompiledPredKind::AlwaysTrue) => return Some(self.clone()),
            (CompiledPredKind::IsNull, _) | (_, CompiledPredKind::IsNull) => {
                return Some(Self::terminal(
                    self.target.clone(),
                    CompiledPredKind::fold_empty(null_ok),
                ));
            }
            (CompiledPredKind::IsNotNull, CompiledPredKind::IsNotNull) => {
                return Some(self.clone());
            }
            (CompiledPredKind::IsNotNull, CompiledPredKind::Value { pred, .. }) => {
                return Some(Self {
                    target: other.target.clone(),
                    kind: CompiledPredKind::Value {
                        pred: pred.clone(),
                        null_allowed: false,
                    },
                    caps: other.caps,
                });
            }
            (CompiledPredKind::Value { pred, .. }, CompiledPredKind::IsNotNull) => {
                return Some(Self {
                    target: self.target.clone(),
                    kind: CompiledPredKind::Value {
                        pred: pred.clone(),
                        null_allowed: false,
                    },
                    caps: self.caps,
                });
            }
            (CompiledPredKind::Value { pred: a, .. }, CompiledPredKind::Value { pred: b, .. }) => {
                (a, b)
            }
        };

        let caps = self.caps.intersect(other.caps);
        let wrap_merge = |merged: Option<CmpMerge<TypedPred>>| -> Option<Self> {
            let pred = match merged? {
                CmpMerge::Empty => {
                    return Some(Self::terminal(
                        self.target.clone(),
                        CompiledPredKind::fold_empty(null_ok),
                    ));
                }
                CmpMerge::Full => {
                    return Some(Self::terminal(
                        self.target.clone(),
                        CompiledPredKind::fold_non_null_tautology(null_ok),
                    ));
                }
                CmpMerge::Pred(p) => p,
            };
            let bloom = (self.caps.bloom || other.caps.bloom)
                && pred.point_count().is_some()
                && !pred.has_nan_point();
            Some(Self {
                target: self.target.clone(),
                kind: CompiledPredKind::Value {
                    pred,
                    null_allowed: null_ok,
                },
                caps: PruneCaps { bloom, ..caps },
            })
        };

        macro_rules! intersect_i256_arms {
            ($(($variant:ident, $ty:ty)),* $(,)?) => {
                match (a, b) {
                    (TypedPred::Bool(a), TypedPred::Bool(b)) => wrap_merge(intersect_ord_via_i256(
                        a,
                        b,
                        Int256::from_i128(0),
                        Int256::from_i128(1),
                        |v| Int256::from_i128(i128::from(v)),
                        |v| v.low != 0,
                        TypedPred::Bool,
                    )),
                    $(
                        (TypedPred::$variant(a), TypedPred::$variant(b)) => {
                            wrap_merge(intersect_ord_via_i256(
                                a,
                                b,
                                Int256::from_i128(i128::from(<$ty>::MIN)),
                                Int256::from_i128(i128::from(<$ty>::MAX)),
                                |v| Int256::from_i128(i128::from(v)),
                                |v| v.low as $ty,
                                TypedPred::$variant,
                            ))
                        }
                    )*
                    (TypedPred::Date64FromDays(a), TypedPred::Date64FromDays(b)) => {
                        wrap_merge(intersect_ord_via_i256(
                            a,
                            b,
                            Int256::from_i128(i128::from(i32::MIN)),
                            Int256::from_i128(i128::from(i32::MAX)),
                            |v| Int256::from_i128(i128::from(v)),
                            |v| v.low as i32,
                            TypedPred::Date64FromDays,
                        ))
                    }
                    (TypedPred::Decimal128(a), TypedPred::Decimal128(b)) => {
                        wrap_merge(intersect_ord_via_i256(
                            a,
                            b,
                            Int256::from_i128(i128::MIN),
                            Int256::from_i128(i128::MAX),
                            Int256::from_i128,
                            |v| v.low.cast_signed(),
                            TypedPred::Decimal128,
                        ))
                    }
                    (TypedPred::Decimal256(a), TypedPred::Decimal256(b)) => wrap_merge(
                        intersect_ord_i256(a, b, Int256::MIN, Int256::MAX)
                            .map(|m| map_merge(m, TypedPred::Decimal256)),
                    ),
                    (TypedPred::Float16(a, ma), TypedPred::Float16(b, mb)) if ma == mb => {
                        let mode = *ma;
                        wrap_merge(
                            intersect_float(a, b, mode)
                                .map(|m| map_merge(m, |p| TypedPred::Float16(p, mode))),
                        )
                    }
                    (TypedPred::Float32(a, ma), TypedPred::Float32(b, mb)) if ma == mb => {
                        let mode = *ma;
                        wrap_merge(
                            intersect_float(a, b, mode)
                                .map(|m| map_merge(m, |p| TypedPred::Float32(p, mode))),
                        )
                    }
                    (TypedPred::Float64(a, ma), TypedPred::Float64(b, mb)) if ma == mb => {
                        let mode = *ma;
                        wrap_merge(
                            intersect_float(a, b, mode)
                                .map(|m| map_merge(m, |p| TypedPred::Float64(p, mode))),
                        )
                    }
                    (
                        TypedPred::Bytes(BytesPred::Cmp(a)),
                        TypedPred::Bytes(BytesPred::Cmp(b)),
                    ) => {
                        let width = fixed_byte_width(self.target.value_type());
                        wrap_merge(
                            intersect_cmp_pred(
                                a,
                                b,
                                |x, y| x.as_ref().cmp(y.as_ref()),
                                true,
                                |x| width.is_none_or(|w| x.len() == w),
                            )
                            .map(|m| map_merge(m, |p| TypedPred::Bytes(BytesPred::Cmp(p)))),
                        )
                    }
                    _ => None,
                }
            };
        }

        for_each_int_pred!(intersect_i256_arms)
    }
}

impl CompiledVirtualPred {
    /// Conjunction (`self AND other`) when `self.target == other.target`.
    pub(crate) fn intersect(&self, other: &Self) -> Option<Self> {
        if self.target != other.target {
            return None;
        }
        let (a, b) = match (&self.kind, &other.kind) {
            (VirtualPredKind::AlwaysFalse, _) | (_, VirtualPredKind::AlwaysFalse) => {
                return Some(Self {
                    target: self.target,
                    kind: VirtualPredKind::AlwaysFalse,
                });
            }
            (VirtualPredKind::AlwaysTrue, _) => return Some(other.clone()),
            (_, VirtualPredKind::AlwaysTrue) => return Some(self.clone()),
            (VirtualPredKind::Ord(a), VirtualPredKind::Ord(b)) => (a, b),
        };
        let wa = a.map(|v| Int256::from_i128(i128::from(v)));
        let wb = b.map(|v| Int256::from_i128(i128::from(v)));
        let merged = intersect_ord_i256(
            &wa,
            &wb,
            Int256::from_i128(i128::from(i64::MIN)),
            Int256::from_i128(i128::from(i64::MAX)),
        )?;
        let kind = match merged {
            CmpMerge::Empty => VirtualPredKind::AlwaysFalse,
            CmpMerge::Full => VirtualPredKind::AlwaysTrue,
            CmpMerge::Pred(p) => VirtualPredKind::Ord(p.map(|v| v.low as i64)),
        };
        Some(Self {
            target: self.target,
            kind,
        })
    }
}

/// Shifts a discrete `i64` row-number predicate by `-offset` into exact
/// 0-based file-row coordinates inside `Int256`.
///
/// Because every `v` and `offset` is an `i64`, `i128::from(v) - i128::from(offset)`
/// is strictly order-preserving and bounded within `[-2^64 + 1, 2^64 - 1]`.
fn shift_row_number_ord(ord: &OrdPred<i64>, offset: i64) -> OrdPred<Int256> {
    let shift = |v: &i64| Int256::from_i128(i128::from(*v) - i128::from(offset));
    ord.map_with(shift, shift)
}

/// Returns whether the conjunction of static virtual predicates in `preds` is
/// unsatisfiable across `RowNumber` predicates (including distinct offsets) by
/// normalizing each `RowNumber` predicate into 0-based file-row coordinates
/// and intersecting to a fixpoint.
pub(super) fn has_cross_offset_row_number_contradiction(preds: &[CompiledVirtualPred]) -> bool {
    let mut shifted: Vec<OrdPred<Int256>> = Vec::new();
    let dom_min = Int256::from_i128(i128::MIN);
    let dom_max = Int256::from_i128(i128::MAX);

    for pred in preds {
        let VirtualColumnKind::RowNumber { offset } = pred.target else {
            continue;
        };
        let ord = match &pred.kind {
            VirtualPredKind::AlwaysFalse => return true,
            VirtualPredKind::AlwaysTrue => continue,
            VirtualPredKind::Ord(ord) => ord,
        };
        let norm = shift_row_number_ord(ord, offset);
        let mut merged_into_existing = false;
        for existing in &mut shifted {
            if let Some(res) = intersect_ord_i256(existing, &norm, dom_min, dom_max) {
                match res {
                    CmpMerge::Empty => return true,
                    CmpMerge::Full => {
                        merged_into_existing = true;
                        break;
                    }
                    CmpMerge::Pred(p) => {
                        *existing = p;
                        merged_into_existing = true;
                        break;
                    }
                }
            }
        }
        if !merged_into_existing {
            shifted.push(norm);
        }
    }

    if shifted.len() < 2 {
        return false;
    }

    'fixpoint: loop {
        for i in 0..shifted.len() {
            for j in (i + 1)..shifted.len() {
                if let Some(res) = intersect_ord_i256(&shifted[i], &shifted[j], dom_min, dom_max) {
                    match res {
                        CmpMerge::Empty => return true,
                        CmpMerge::Full => {
                            shifted.swap_remove(j);
                            continue 'fixpoint;
                        }
                        CmpMerge::Pred(p) => {
                            shifted[i] = p;
                            shifted.swap_remove(j);
                            continue 'fixpoint;
                        }
                    }
                }
            }
        }
        return false;
    }
}

enum CmpMerge<T> {
    Empty,
    Full,
    Pred(T),
}

fn map_merge<A, B>(m: CmpMerge<A>, f: impl FnOnce(A) -> B) -> CmpMerge<B> {
    match m {
        CmpMerge::Empty => CmpMerge::Empty,
        CmpMerge::Full => CmpMerge::Full,
        CmpMerge::Pred(p) => CmpMerge::Pred(f(p)),
    }
}

#[inline(never)]
fn intersect_ord_via_i256<T: Copy>(
    a: &OrdPred<T>,
    b: &OrdPred<T>,
    dom_min: Int256,
    dom_max: Int256,
    to: fn(T) -> Int256,
    from: fn(Int256) -> T,
    wrap: fn(OrdPred<T>) -> TypedPred,
) -> Option<CmpMerge<TypedPred>> {
    let wa = a.map(to);
    let wb = b.map(to);
    intersect_ord_i256(&wa, &wb, dom_min, dom_max).map(|m| map_merge(m, |p| wrap(p.map(from))))
}

#[inline(never)]
fn intersect_ord_i256(
    a: &OrdPred<Int256>,
    b: &OrdPred<Int256>,
    dom_min: Int256,
    dom_max: Int256,
) -> Option<CmpMerge<OrdPred<Int256>>> {
    let lift = |p: &OrdPred<Int256>| match p {
        CmpPred::Range { lower, upper } => CmpPred::Range {
            lower: lower.filter(|&v| v > dom_min).map(|v| (v, true)),
            upper: upper.filter(|&v| v < dom_max).map(|v| (v, true)),
        },
        other => other.map_with(|&v| v, |&v| (v, true)),
    };
    let wa = lift(a);
    let wb = lift(b);
    intersect_cmp_pred(&wa, &wb, Int256::cmp, true, |_| true)
        .map(|m| map_merge(m, |p| p.map_with(|&v| v, |&(v, _)| v)))
}

#[inline(never)]
fn intersect_float<F: FloatValue>(
    a: &FloatPred<F>,
    b: &FloatPred<F>,
    mode: FloatOrder,
) -> Option<CmpMerge<FloatPred<F>>> {
    // Under `NanGreatest`, `NotEq(NaN)` is equivalent to `x <= +inf`, so
    // lifting it to a range lets conjunctions like `x != NaN AND x >= 0.0`
    // merge cleanly into `Range [0.0, +inf]`.
    let lift_nan_greatest = |p: &FloatPred<F>| -> Option<FloatPred<F>> {
        if mode == FloatOrder::NanGreatest
            && let FloatPred::NotEq(v) = p
            && v.is_nan()
        {
            return Some(FloatPred::Range {
                lower: None,
                upper: Some((F::INFINITY, true)),
            });
        }
        None
    };
    let a_lifted = lift_nan_greatest(a);
    let b_lifted = lift_nan_greatest(b);
    let a_ref = a_lifted.as_ref().unwrap_or(a);
    let b_ref = b_lifted.as_ref().unwrap_or(b);

    let fold_unbounded_to_full = mode != FloatOrder::Ieee;
    let merged = intersect_cmp_pred(
        a_ref,
        b_ref,
        |x, y| x.cmp_mode(*y, mode),
        fold_unbounded_to_full,
        |_| true,
    )?;
    Some(match merged {
        CmpMerge::Pred(FloatPred::Range { lower, upper }) => {
            match finalize_float_range(lower, upper, mode) {
                FloatRangeFold::Empty => CmpMerge::Empty,
                FloatRangeFold::Full => CmpMerge::Full,
                FloatRangeFold::Pred(p) => CmpMerge::Pred(p),
            }
        }
        other => other,
    })
}

fn tighter_bound<T: Clone>(
    a: Option<&(T, bool)>,
    b: Option<&(T, bool)>,
    prefer_order: Ordering,
    cmp: &impl Fn(&T, &T) -> Ordering,
) -> Option<(T, bool)> {
    match (a, b) {
        (Some((xa, ia)), Some((xb, ib))) => {
            let ord = cmp(xa, xb);
            if ord == Ordering::Equal {
                Some((xa.clone(), *ia && *ib))
            } else if ord == prefer_order {
                Some((xa.clone(), *ia))
            } else {
                Some((xb.clone(), *ib))
            }
        }
        (Some(x), None) | (None, Some(x)) => Some(x.clone()),
        (None, None) => None,
    }
}

fn intersect_cmp_pred<T: Clone>(
    a: &CmpPred<T, (T, bool)>,
    b: &CmpPred<T, (T, bool)>,
    cmp: impl Fn(&T, &T) -> Ordering,
    fold_unbounded_to_full: bool,
    eq_allowed: impl Fn(&T) -> bool,
) -> Option<CmpMerge<CmpPred<T, (T, bool)>>> {
    match (a, b) {
        (CmpPred::Eq(x), CmpPred::Eq(y)) => Some(if cmp(x, y).is_eq() {
            CmpMerge::Pred(CmpPred::Eq(x.clone()))
        } else {
            CmpMerge::Empty
        }),
        (CmpPred::Eq(x), CmpPred::NotEq(y)) | (CmpPred::NotEq(y), CmpPred::Eq(x)) => {
            Some(if cmp(x, y).is_eq() {
                CmpMerge::Empty
            } else {
                CmpMerge::Pred(CmpPred::Eq(x.clone()))
            })
        }
        (CmpPred::Eq(x), CmpPred::Range { lower, upper })
        | (CmpPred::Range { lower, upper }, CmpPred::Eq(x)) => Some(
            if CmpPred::matches_range_by(lower.as_ref(), upper.as_ref(), x, &cmp) {
                CmpMerge::Pred(CmpPred::Eq(x.clone()))
            } else {
                CmpMerge::Empty
            },
        ),
        (CmpPred::Eq(x), CmpPred::In(set)) | (CmpPred::In(set), CmpPred::Eq(x)) => {
            Some(if set.binary_search_by(|y| cmp(y, x)).is_ok() {
                CmpMerge::Pred(CmpPred::Eq(x.clone()))
            } else {
                CmpMerge::Empty
            })
        }
        (CmpPred::Eq(x), CmpPred::NotIn(set)) | (CmpPred::NotIn(set), CmpPred::Eq(x)) => {
            Some(if set.binary_search_by(|y| cmp(y, x)).is_ok() {
                CmpMerge::Empty
            } else {
                CmpMerge::Pred(CmpPred::Eq(x.clone()))
            })
        }
        (
            CmpPred::Range {
                lower: la,
                upper: ua,
            },
            CmpPred::Range {
                lower: lb,
                upper: ub,
            },
        ) => {
            let lower = tighter_bound(la.as_ref(), lb.as_ref(), Ordering::Greater, &cmp);
            let upper = tighter_bound(ua.as_ref(), ub.as_ref(), Ordering::Less, &cmp);
            if let (Some((l, l_inc)), Some((h, h_inc))) = (&lower, &upper) {
                match cmp(l, h) {
                    Ordering::Greater => return Some(CmpMerge::Empty),
                    Ordering::Equal if !l_inc || !h_inc => return Some(CmpMerge::Empty),
                    Ordering::Equal => {
                        return Some(if eq_allowed(l) {
                            CmpMerge::Pred(CmpPred::Eq(l.clone()))
                        } else {
                            CmpMerge::Empty
                        });
                    }
                    Ordering::Less => {}
                }
            }
            if lower.is_none() && upper.is_none() && fold_unbounded_to_full {
                Some(CmpMerge::Full)
            } else {
                Some(CmpMerge::Pred(CmpPred::Range { lower, upper }))
            }
        }
        (CmpPred::In(sa), CmpPred::In(sb)) => {
            let vals: Vec<T> = sa
                .iter()
                .filter(|x| sb.binary_search_by(|y| cmp(y, x)).is_ok())
                .cloned()
                .collect();
            Some(CmpPred::of_set(vals, false).map_or(CmpMerge::Empty, CmpMerge::Pred))
        }
        (CmpPred::In(set), CmpPred::Range { lower, upper })
        | (CmpPred::Range { lower, upper }, CmpPred::In(set)) => {
            let vals: Vec<T> = set
                .iter()
                .filter(|&x| CmpPred::matches_range_by(lower.as_ref(), upper.as_ref(), x, &cmp))
                .cloned()
                .collect();
            Some(CmpPred::of_set(vals, false).map_or(CmpMerge::Empty, CmpMerge::Pred))
        }
        _ => None,
    }
}
