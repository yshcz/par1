//! Combines predicates that must hold on the same column.
//!
//! For example, `x >= 10` and `x < 5` rule out every non-null value.
//! The compiler can use such contradictions to skip work before it
//! has any column statistics.

use std::cmp::Ordering;

use par1_ir::column::Int256;

use crate::filter::bind::float::{FloatRangeFold, finalize_float_range};
use crate::filter::predicate::{
    BytesPredicate, Comparison, FloatOrder, FloatPredicate, FloatValue, OrdPredicate,
    PhysicalPredicate, PhysicalPredicateKind, PruningCapabilities, TypedPredicate,
    VirtualPredicate, VirtualPredicateKind, fixed_byte_width, for_each_int_pred,
};
use crate::settings::VirtualColumnKind;

impl PhysicalPredicate {
    /// Conjunction (`self AND other`) of two predicates on the **same leaf**,
    /// preserving NULL acceptability accurately (e.g. `IsNull AND Eq(7, true)`
    /// folds to `IsNull`, not `AlwaysFalse`) and floating-point `NaN` semantics
    /// (an unbounded float `Range` never folds to `IsNotNull` or `AlwaysTrue`).
    ///
    /// Returns `Some(combined)` when the two predicates simplify into one
    /// equivalent predicate, or `None` when they should remain separate
    /// conjunctive predicates.
    #[inline(never)]
    pub(crate) fn intersect_exact(&self, other: &Self) -> Option<Self> {
        if self.target.leaf != other.target.leaf {
            return None;
        }
        let null_ok = self.passes_null() && other.passes_null();
        let (a, b) = match (&self.kind, &other.kind) {
            (PhysicalPredicateKind::AlwaysFalse, _) | (_, PhysicalPredicateKind::AlwaysFalse) => {
                return Some(Self::terminal(
                    self.target.clone(),
                    PhysicalPredicateKind::AlwaysFalse,
                ));
            }
            (PhysicalPredicateKind::AlwaysTrue, _) => return Some(other.clone()),
            (_, PhysicalPredicateKind::AlwaysTrue) => return Some(self.clone()),
            (PhysicalPredicateKind::IsNull, _) | (_, PhysicalPredicateKind::IsNull) => {
                return Some(Self::terminal(
                    self.target.clone(),
                    PhysicalPredicateKind::fold_empty(null_ok),
                ));
            }
            (PhysicalPredicateKind::IsNotNull, PhysicalPredicateKind::IsNotNull) => {
                return Some(self.clone());
            }
            (PhysicalPredicateKind::IsNotNull, PhysicalPredicateKind::Value { pred, .. }) => {
                return Some(Self {
                    target: other.target.clone(),
                    kind: PhysicalPredicateKind::Value {
                        pred: pred.clone(),
                        null_allowed: false,
                    },
                    caps: other.caps,
                });
            }
            (PhysicalPredicateKind::Value { pred, .. }, PhysicalPredicateKind::IsNotNull) => {
                return Some(Self {
                    target: self.target.clone(),
                    kind: PhysicalPredicateKind::Value {
                        pred: pred.clone(),
                        null_allowed: false,
                    },
                    caps: self.caps,
                });
            }
            (
                PhysicalPredicateKind::Value { pred: a, .. },
                PhysicalPredicateKind::Value { pred: b, .. },
            ) => (a, b),
        };

        let caps = self.caps.intersect(other.caps);
        let wrap_merge = |merged: Option<CmpMerge<TypedPredicate>>| -> Option<Self> {
            let pred = match merged? {
                CmpMerge::Empty => {
                    return Some(Self::terminal(
                        self.target.clone(),
                        PhysicalPredicateKind::fold_empty(null_ok),
                    ));
                }
                CmpMerge::Full => {
                    return Some(Self::terminal(
                        self.target.clone(),
                        PhysicalPredicateKind::fold_non_null_tautology(null_ok),
                    ));
                }
                CmpMerge::Pred(p) => p,
            };
            let bloom = (self.caps.bloom || other.caps.bloom)
                && pred.point_count().is_some()
                && !pred.has_nan_point();
            Some(Self {
                target: self.target.clone(),
                kind: PhysicalPredicateKind::Value {
                    pred,
                    null_allowed: null_ok,
                },
                caps: PruningCapabilities { bloom, ..caps },
            })
        };

        macro_rules! intersect_i256_arms {
            ($(($variant:ident, $ty:ty)),* $(,)?) => {
                match (a, b) {
                    (TypedPredicate::Bool(a), TypedPredicate::Bool(b)) => wrap_merge(intersect_ord_via_i256(
                        a,
                        b,
                        Int256::from_i128(0),
                        Int256::from_i128(1),
                        |v| Int256::from_i128(i128::from(v)),
                        |v| v.low != 0,
                        TypedPredicate::Bool,
                    )),
                    $(
                        (TypedPredicate::$variant(a), TypedPredicate::$variant(b)) => {
                            wrap_merge(intersect_ord_via_i256(
                                a,
                                b,
                                Int256::from_i128(i128::from(<$ty>::MIN)),
                                Int256::from_i128(i128::from(<$ty>::MAX)),
                                |v| Int256::from_i128(i128::from(v)),
                                |v| v.low as $ty,
                                TypedPredicate::$variant,
                            ))
                        }
                    )*
                    (TypedPredicate::Date64FromDays(a), TypedPredicate::Date64FromDays(b)) => {
                        wrap_merge(intersect_ord_via_i256(
                            a,
                            b,
                            Int256::from_i128(i128::from(i32::MIN)),
                            Int256::from_i128(i128::from(i32::MAX)),
                            |v| Int256::from_i128(i128::from(v)),
                            |v| v.low as i32,
                            TypedPredicate::Date64FromDays,
                        ))
                    }
                    (TypedPredicate::Decimal128(a), TypedPredicate::Decimal128(b)) => {
                        wrap_merge(intersect_ord_via_i256(
                            a,
                            b,
                            Int256::from_i128(i128::MIN),
                            Int256::from_i128(i128::MAX),
                            Int256::from_i128,
                            |v| v.low.cast_signed(),
                            TypedPredicate::Decimal128,
                        ))
                    }
                    (TypedPredicate::Decimal256(a), TypedPredicate::Decimal256(b)) => wrap_merge(
                        intersect_ord_i256(a, b, Int256::MIN, Int256::MAX)
                            .map(|m| map_merge(m, TypedPredicate::Decimal256)),
                    ),
                    (TypedPredicate::Float16(a, ma), TypedPredicate::Float16(b, mb)) if ma == mb => {
                        let mode = *ma;
                        wrap_merge(
                            intersect_float(a, b, mode)
                                .map(|m| map_merge(m, |p| TypedPredicate::Float16(p, mode))),
                        )
                    }
                    (TypedPredicate::Float32(a, ma), TypedPredicate::Float32(b, mb)) if ma == mb => {
                        let mode = *ma;
                        wrap_merge(
                            intersect_float(a, b, mode)
                                .map(|m| map_merge(m, |p| TypedPredicate::Float32(p, mode))),
                        )
                    }
                    (TypedPredicate::Float64(a, ma), TypedPredicate::Float64(b, mb)) if ma == mb => {
                        let mode = *ma;
                        wrap_merge(
                            intersect_float(a, b, mode)
                                .map(|m| map_merge(m, |p| TypedPredicate::Float64(p, mode))),
                        )
                    }
                    (
                        TypedPredicate::Bytes(BytesPredicate::Cmp(a)),
                        TypedPredicate::Bytes(BytesPredicate::Cmp(b)),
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
                            .map(|m| map_merge(m, |p| TypedPredicate::Bytes(BytesPredicate::Cmp(p)))),
                        )
                    }
                    _ => None,
                }
            };
        }

        for_each_int_pred!(intersect_i256_arms)
    }
}

impl VirtualPredicate {
    /// Conjunction (`self AND other`) when `self.target == other.target`.
    pub(crate) fn intersect_exact(&self, other: &Self) -> Option<Self> {
        if self.target != other.target {
            return None;
        }
        let (a, b) = match (&self.kind, &other.kind) {
            (VirtualPredicateKind::AlwaysFalse, _) | (_, VirtualPredicateKind::AlwaysFalse) => {
                return Some(Self {
                    target: self.target,
                    kind: VirtualPredicateKind::AlwaysFalse,
                });
            }
            (VirtualPredicateKind::AlwaysTrue, _) => return Some(other.clone()),
            (_, VirtualPredicateKind::AlwaysTrue) => return Some(self.clone()),
            (VirtualPredicateKind::Ord(a), VirtualPredicateKind::Ord(b)) => (a, b),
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
            CmpMerge::Empty => VirtualPredicateKind::AlwaysFalse,
            CmpMerge::Full => VirtualPredicateKind::AlwaysTrue,
            CmpMerge::Pred(p) => VirtualPredicateKind::Ord(p.map(|v| v.low as i64)),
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
fn shift_row_number_ord(ord: &OrdPredicate<i64>, offset: i64) -> OrdPredicate<Int256> {
    let shift = |v: &i64| Int256::from_i128(i128::from(*v) - i128::from(offset));
    ord.map_with(shift, shift)
}

/// Returns whether the conjunction of static virtual predicates in `preds` is
/// unsatisfiable across `RowNumber` predicates (including distinct offsets) by
/// normalizing each `RowNumber` predicate into 0-based file-row coordinates
/// and intersecting to a fixpoint.
pub(crate) fn has_cross_offset_row_number_contradiction(preds: &[VirtualPredicate]) -> bool {
    let mut shifted: Vec<OrdPredicate<Int256>> = Vec::new();
    let dom_min = Int256::from_i128(i128::MIN);
    let dom_max = Int256::from_i128(i128::MAX);

    for pred in preds {
        let VirtualColumnKind::RowNumber { offset } = pred.target else {
            continue;
        };
        let ord = match &pred.kind {
            VirtualPredicateKind::AlwaysFalse => return true,
            VirtualPredicateKind::AlwaysTrue => continue,
            VirtualPredicateKind::Ord(ord) => ord,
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
    a: &OrdPredicate<T>,
    b: &OrdPredicate<T>,
    dom_min: Int256,
    dom_max: Int256,
    to: fn(T) -> Int256,
    from: fn(Int256) -> T,
    wrap: fn(OrdPredicate<T>) -> TypedPredicate,
) -> Option<CmpMerge<TypedPredicate>> {
    let wa = a.map(to);
    let wb = b.map(to);
    intersect_ord_i256(&wa, &wb, dom_min, dom_max).map(|m| map_merge(m, |p| wrap(p.map(from))))
}

#[inline(never)]
fn intersect_ord_i256(
    a: &OrdPredicate<Int256>,
    b: &OrdPredicate<Int256>,
    dom_min: Int256,
    dom_max: Int256,
) -> Option<CmpMerge<OrdPredicate<Int256>>> {
    let lift = |p: &OrdPredicate<Int256>| match p {
        Comparison::Range { lower, upper } => Comparison::Range {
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
    a: &FloatPredicate<F>,
    b: &FloatPredicate<F>,
    mode: FloatOrder,
) -> Option<CmpMerge<FloatPredicate<F>>> {
    // Under `NanGreatest`, `NotEq(NaN)` is equivalent to `x <= +inf`, so
    // lifting it to a range lets conjunctions like `x != NaN AND x >= 0.0`
    // merge cleanly into `Range [0.0, +inf]`.
    let lift_nan_greatest = |p: &FloatPredicate<F>| -> Option<FloatPredicate<F>> {
        if mode == FloatOrder::NanGreatest
            && let FloatPredicate::NotEq(v) = p
            && v.is_nan()
        {
            return Some(FloatPredicate::Range {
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
        CmpMerge::Pred(FloatPredicate::Range { lower, upper }) => {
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
    a: &Comparison<T, (T, bool)>,
    b: &Comparison<T, (T, bool)>,
    cmp: impl Fn(&T, &T) -> Ordering,
    fold_unbounded_to_full: bool,
    eq_allowed: impl Fn(&T) -> bool,
) -> Option<CmpMerge<Comparison<T, (T, bool)>>> {
    match (a, b) {
        (Comparison::Eq(x), Comparison::Eq(y)) => Some(if cmp(x, y).is_eq() {
            CmpMerge::Pred(Comparison::Eq(x.clone()))
        } else {
            CmpMerge::Empty
        }),
        (Comparison::Eq(x), Comparison::NotEq(y)) | (Comparison::NotEq(y), Comparison::Eq(x)) => {
            Some(if cmp(x, y).is_eq() {
                CmpMerge::Empty
            } else {
                CmpMerge::Pred(Comparison::Eq(x.clone()))
            })
        }
        (Comparison::Eq(x), Comparison::Range { lower, upper })
        | (Comparison::Range { lower, upper }, Comparison::Eq(x)) => Some(
            if Comparison::matches_range_by(lower.as_ref(), upper.as_ref(), x, &cmp) {
                CmpMerge::Pred(Comparison::Eq(x.clone()))
            } else {
                CmpMerge::Empty
            },
        ),
        (Comparison::Eq(x), Comparison::In(set)) | (Comparison::In(set), Comparison::Eq(x)) => {
            Some(if set.binary_search_by(|y| cmp(y, x)).is_ok() {
                CmpMerge::Pred(Comparison::Eq(x.clone()))
            } else {
                CmpMerge::Empty
            })
        }
        (Comparison::Eq(x), Comparison::NotIn(set))
        | (Comparison::NotIn(set), Comparison::Eq(x)) => {
            Some(if set.binary_search_by(|y| cmp(y, x)).is_ok() {
                CmpMerge::Empty
            } else {
                CmpMerge::Pred(Comparison::Eq(x.clone()))
            })
        }
        (
            Comparison::Range {
                lower: la,
                upper: ua,
            },
            Comparison::Range {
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
                            CmpMerge::Pred(Comparison::Eq(l.clone()))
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
                Some(CmpMerge::Pred(Comparison::Range { lower, upper }))
            }
        }
        (Comparison::In(sa), Comparison::In(sb)) => {
            let vals: Vec<T> = sa
                .iter()
                .filter(|x| sb.binary_search_by(|y| cmp(y, x)).is_ok())
                .cloned()
                .collect();
            Some(Comparison::of_set(vals, false).map_or(CmpMerge::Empty, CmpMerge::Pred))
        }
        (Comparison::In(set), Comparison::Range { lower, upper })
        | (Comparison::Range { lower, upper }, Comparison::In(set)) => {
            let vals: Vec<T> = set
                .iter()
                .filter(|&x| Comparison::matches_range_by(lower.as_ref(), upper.as_ref(), x, &cmp))
                .cloned()
                .collect();
            Some(Comparison::of_set(vals, false).map_or(CmpMerge::Empty, CmpMerge::Pred))
        }
        _ => None,
    }
}
