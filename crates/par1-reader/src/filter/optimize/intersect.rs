//! Combines predicates that must hold on the same column.
//!
//! For example, `x >= 10` and `x < 5` rule out every non-null value.
//! The compiler can use such contradictions to skip work before it
//! has any column statistics.

use std::cmp::Ordering;

use bytes::Bytes;
use par1_ir::column::Int256;

use crate::filter::bind::float::{FloatRangeFold, finalize_float_range};
use crate::filter::predicate::{
    BytesPredicate, Comparison, FloatOrder, FloatPredicate, FloatValue, OrdPredicate,
    PhysicalPredicate, PhysicalPredicateKind, PruningCapabilities, TypedPredicate,
    VirtualPredicate, VirtualPredicateKind, fixed_byte_width, for_each_int_pred,
};
use crate::settings::VirtualColumnKind;

use super::union::{
    MAX_MERGED_IN_VALUES, MAX_UNMERGEABLE_DEDUP, intersect_sorted_in_place, is_full_discrete_set,
    subtract_sorted_in_place,
};

impl PhysicalPredicate {
    /// Exact conjunction (`self AND other`) of two predicates on the **same
    /// leaf**, preserving both non-null acceptance and NULL passability
    /// (`passes_null() == self.passes_null() && other.passes_null()`), as well
    /// as floating-point `NaN` semantics (an unbounded float `Range` never
    /// folds to `IsNotNull` or `AlwaysTrue`).
    ///
    /// Note that `exact` means identical WHERE pass sets (and identical
    /// non-null truth sets); under three-valued logic, callers inside `NOT`
    /// must track whether NULL evaluates to `FALSE` vs `UNKNOWN` separately.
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
                    (
                        TypedPredicate::Bytes(BytesPredicate::AsciiCaseInsensitive(a)),
                        TypedPredicate::Bytes(BytesPredicate::AsciiCaseInsensitive(b)),
                    ) => wrap_merge(
                        intersect_cmp_pred(a, b, |x, y| x.as_ref().cmp(y.as_ref()), true, |_| true)
                            .map(|m| {
                                map_merge(m, |p| {
                                    TypedPredicate::Bytes(BytesPredicate::AsciiCaseInsensitive(p))
                                })
                            }),
                    ),
                    _ => None,
                }
            };
        }

        for_each_int_pred!(intersect_i256_arms)
    }
}

impl VirtualPredicate {
    /// Exact conjunction (`self AND other`) when `self.target == other.target`.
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

/// One physical predicate and its three-valued NULL flag inside a same-leaf
/// `AND` batch.
pub(crate) struct AndPredItem {
    pub(crate) pred: PhysicalPredicate,
    pub(crate) is_two_valued: bool,
}

/// Outcome of batch-merging same-leaf physical predicates under `AND`.
pub(crate) enum AndBatchMerge {
    /// Every row (including NULL) evaluates to `TRUE`.
    AlwaysTrue,
    /// Every row (including NULL) evaluates to `FALSE` (exact in 3VL).
    AlwaysFalse,
    /// Reduced equivalent list of physical predicates for this bucket.
    Items(Vec<AndPredItem>),
}

/// Batch-merges a non-empty list of physical predicates targeting the **same
/// leaf and comparison semantics** under logical `AND` in `O(n log n)` time.
///
/// Preserves exact SQL three-valued semantics across all rows:
/// - on NULL rows, the conjunction is `FALSE` iff any input is two-valued and
///   rejects NULL, `TRUE` iff every input passes NULL, and `UNKNOWN` otherwise;
/// - on non-NULL rows, the intersection of accepted values is identical to the
///   input.
#[inline(never)]
pub(crate) fn merge_and_physical_batch(items: Vec<AndPredItem>) -> AndBatchMerge {
    debug_assert!(!items.is_empty());
    if items.len() == 1 {
        let item = &items[0];
        return match item.pred.kind {
            PhysicalPredicateKind::AlwaysTrue => AndBatchMerge::AlwaysTrue,
            PhysicalPredicateKind::AlwaysFalse if item.is_two_valued => AndBatchMerge::AlwaysFalse,
            _ => AndBatchMerge::Items(items),
        };
    }

    let target = items[0].pred.target.clone();
    let mut null_truth = Some(true);
    let mut non_null_empty = false;
    let mut values: Vec<(TypedPredicate, PruningCapabilities)> = Vec::with_capacity(items.len());

    for item in items {
        let item_null = if item.pred.passes_null() {
            Some(true)
        } else if item.is_two_valued {
            Some(false)
        } else {
            None
        };
        null_truth = match (null_truth, item_null) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        };
        match item.pred.kind {
            PhysicalPredicateKind::AlwaysTrue | PhysicalPredicateKind::IsNotNull => {}
            PhysicalPredicateKind::AlwaysFalse | PhysicalPredicateKind::IsNull => {
                non_null_empty = true
            }
            PhysicalPredicateKind::Value { pred, .. } => values.push((pred, item.pred.caps)),
        }
    }

    let finish_empty = || -> AndBatchMerge {
        match null_truth {
            Some(false) => AndBatchMerge::AlwaysFalse,
            Some(true) => AndBatchMerge::Items(vec![AndPredItem {
                pred: PhysicalPredicate::terminal(target.clone(), PhysicalPredicateKind::IsNull),
                is_two_valued: true,
            }]),
            None => AndBatchMerge::Items(vec![AndPredItem {
                pred: PhysicalPredicate::terminal(
                    target.clone(),
                    PhysicalPredicateKind::AlwaysFalse,
                ),
                is_two_valued: false,
            }]),
        }
    };

    let finish_full = || -> AndBatchMerge {
        match null_truth {
            Some(true) => AndBatchMerge::AlwaysTrue,
            Some(false) => AndBatchMerge::Items(vec![AndPredItem {
                pred: PhysicalPredicate::terminal(target.clone(), PhysicalPredicateKind::IsNotNull),
                is_two_valued: true,
            }]),
            None => AndBatchMerge::Items(vec![AndPredItem {
                pred: PhysicalPredicate::terminal(target.clone(), PhysicalPredicateKind::IsNotNull),
                is_two_valued: false,
            }]),
        }
    };

    if non_null_empty {
        return finish_empty();
    }
    if values.is_empty() {
        return finish_full();
    }

    let width = fixed_byte_width(target.value_type());
    let merged = match merge_typed_and_batch(values, width) {
        BatchAndResult::Empty => return finish_empty(),
        BatchAndResult::Full => return finish_full(),
        BatchAndResult::Preds(preds) => preds,
    };

    let null_allowed = null_truth == Some(true);
    let is_two_valued = null_truth.is_some();
    let mut out = Vec::with_capacity(merged.len());
    for (pred, caps, any_bloom) in merged {
        let bloom = any_bloom && pred.point_count().is_some() && !pred.has_nan_point();
        out.push(AndPredItem {
            pred: PhysicalPredicate {
                target: target.clone(),
                kind: PhysicalPredicateKind::Value { pred, null_allowed },
                caps: PruningCapabilities { bloom, ..caps },
            },
            is_two_valued,
        });
    }
    AndBatchMerge::Items(out)
}

/// Batch-merges a non-empty list of virtual predicates targeting the **same
/// [`VirtualColumnKind`]** under `AND` in `O(n log n)` time.
#[inline(never)]
pub(crate) fn merge_and_virtual_batch(preds: Vec<VirtualPredicate>) -> Vec<VirtualPredicate> {
    debug_assert!(!preds.is_empty());
    if preds.len() == 1 {
        return match preds[0].kind {
            VirtualPredicateKind::AlwaysTrue => Vec::new(),
            _ => preds,
        };
    }
    let target = preds[0].target;
    let mut ords: Vec<(OrdPredicate<Int256>, PruningCapabilities)> =
        Vec::with_capacity(preds.len());
    for p in preds {
        match p.kind {
            VirtualPredicateKind::AlwaysFalse => {
                return vec![VirtualPredicate {
                    target,
                    kind: VirtualPredicateKind::AlwaysFalse,
                }];
            }
            VirtualPredicateKind::AlwaysTrue => {}
            VirtualPredicateKind::Ord(ord) => {
                ords.push((
                    ord.map(|v| Int256::from_i128(i128::from(v))),
                    PruningCapabilities::NONE,
                ));
            }
        }
    }
    if ords.is_empty() {
        return Vec::new();
    }
    match merge_and_ord_batch_i256(
        ords,
        Int256::from_i128(i128::from(i64::MIN)),
        Int256::from_i128(i128::from(i64::MAX)),
        MAX_MERGED_IN_VALUES,
    ) {
        BatchAndResult::Empty => vec![VirtualPredicate {
            target,
            kind: VirtualPredicateKind::AlwaysFalse,
        }],
        BatchAndResult::Full => Vec::new(),
        BatchAndResult::Preds(merged) => merged
            .into_iter()
            .map(|(p, _, _)| VirtualPredicate {
                target,
                kind: VirtualPredicateKind::Ord(p.map(|v| v.low as i64)),
            })
            .collect(),
    }
}

enum BatchAndResult<T> {
    Empty,
    Full,
    Preds(Vec<(T, PruningCapabilities, bool)>),
}

fn fold_and_caps(dst: &mut Option<(PruningCapabilities, bool)>, caps: PruningCapabilities) {
    *dst = Some(match *dst {
        Some((prev, any_bloom)) => (prev.intersect(caps), any_bloom || caps.bloom),
        None => (caps, caps.bloom),
    });
}

fn merge_typed_and_batch(
    values: Vec<(TypedPredicate, PruningCapabilities)>,
    fixed_width: Option<usize>,
) -> BatchAndResult<TypedPredicate> {
    macro_rules! dispatch_ord {
        ($items:expr, $variant:ident, $dom_min:expr, $dom_max:expr, $to:expr, $from:expr) => {{
            let mut lifted = Vec::with_capacity($items.len());
            let mut rest = Vec::new();
            for (pred, caps) in $items {
                if let TypedPredicate::$variant(p) = pred {
                    lifted.push((p.map($to), caps));
                } else {
                    rest.push((pred, caps, caps.bloom));
                }
            }
            match merge_and_ord_batch_i256(lifted, $dom_min, $dom_max, MAX_MERGED_IN_VALUES) {
                BatchAndResult::Empty => BatchAndResult::Empty,
                BatchAndResult::Full => {
                    if rest.is_empty() {
                        BatchAndResult::Full
                    } else {
                        BatchAndResult::Preds(rest)
                    }
                }
                BatchAndResult::Preds(merged) => {
                    let mut out: Vec<(TypedPredicate, PruningCapabilities, bool)> = merged
                        .into_iter()
                        .map(|(p, c, b)| (TypedPredicate::$variant(p.map($from)), c, b))
                        .collect();
                    out.extend(rest);
                    BatchAndResult::Preds(out)
                }
            }
        }};
    }

    macro_rules! dispatch_float {
        ($items:expr, $variant:ident, $mode:expr) => {{
            let mode = $mode;
            let mut lifted = Vec::with_capacity($items.len());
            let mut rest = Vec::new();
            for (pred, caps) in $items {
                match pred {
                    TypedPredicate::$variant(p, m) if m == mode => lifted.push((p, caps)),
                    other => rest.push((other, caps, caps.bloom)),
                }
            }
            match merge_and_float_batch(lifted, mode, MAX_MERGED_IN_VALUES) {
                BatchAndResult::Empty => BatchAndResult::Empty,
                BatchAndResult::Full => {
                    if rest.is_empty() {
                        BatchAndResult::Full
                    } else {
                        BatchAndResult::Preds(rest)
                    }
                }
                BatchAndResult::Preds(merged) => {
                    let mut out: Vec<(TypedPredicate, PruningCapabilities, bool)> = merged
                        .into_iter()
                        .map(|(p, c, b)| (TypedPredicate::$variant(p, mode), c, b))
                        .collect();
                    out.extend(rest);
                    BatchAndResult::Preds(out)
                }
            }
        }};
    }

    macro_rules! int_arms {
        ($(($variant:ident, $ty:ty)),* $(,)?) => {
            match &values[0].0 {
                TypedPredicate::Bool(_) => dispatch_ord!(
                    values,
                    Bool,
                    Int256::from_i128(0),
                    Int256::from_i128(1),
                    |v| Int256::from_i128(i128::from(v)),
                    |v| v.low != 0
                ),
                $(
                    TypedPredicate::$variant(_) => dispatch_ord!(
                        values,
                        $variant,
                        Int256::from_i128(i128::from(<$ty>::MIN)),
                        Int256::from_i128(i128::from(<$ty>::MAX)),
                        |v| Int256::from_i128(i128::from(v)),
                        |v| v.low as $ty
                    ),
                )*
                TypedPredicate::Date64FromDays(_) => dispatch_ord!(
                    values,
                    Date64FromDays,
                    Int256::from_i128(i128::from(i32::MIN)),
                    Int256::from_i128(i128::from(i32::MAX)),
                    |v| Int256::from_i128(i128::from(v)),
                    |v| v.low as i32
                ),
                TypedPredicate::Decimal128(_) => dispatch_ord!(
                    values,
                    Decimal128,
                    Int256::from_i128(i128::MIN),
                    Int256::from_i128(i128::MAX),
                    Int256::from_i128,
                    |v| v.low.cast_signed()
                ),
                TypedPredicate::Decimal256(_) => {
                    let mut lifted = Vec::with_capacity(values.len());
                    let mut rest = Vec::new();
                    for (pred, caps) in values {
                        if let TypedPredicate::Decimal256(p) = pred {
                            lifted.push((p, caps));
                        } else {
                            rest.push((pred, caps, caps.bloom));
                        }
                    }
                    match merge_and_ord_batch_i256(
                        lifted,
                        Int256::MIN,
                        Int256::MAX,
                        MAX_MERGED_IN_VALUES,
                    ) {
                        BatchAndResult::Empty => BatchAndResult::Empty,
                        BatchAndResult::Full => {
                            if rest.is_empty() {
                                BatchAndResult::Full
                            } else {
                                BatchAndResult::Preds(rest)
                            }
                        }
                        BatchAndResult::Preds(merged) => {
                            let mut out: Vec<(TypedPredicate, PruningCapabilities, bool)> = merged
                                .into_iter()
                                .map(|(p, c, b)| (TypedPredicate::Decimal256(p), c, b))
                                .collect();
                            out.extend(rest);
                            BatchAndResult::Preds(out)
                        }
                    }
                }
                TypedPredicate::Float16(_, mode) => dispatch_float!(values, Float16, *mode),
                TypedPredicate::Float32(_, mode) => dispatch_float!(values, Float32, *mode),
                TypedPredicate::Float64(_, mode) => dispatch_float!(values, Float64, *mode),
                TypedPredicate::Bytes(_) => merge_bytes_and_batch(values, fixed_width),
            }
        };
    }

    for_each_int_pred!(int_arms)
}

fn push_negated_chunks<T, B>(
    excl: Vec<T>,
    caps: PruningCapabilities,
    max_not_in: usize,
    out: &mut Vec<(Comparison<T, B>, PruningCapabilities, bool)>,
) {
    if excl.is_empty() {
        return;
    }
    if excl.len() <= max_not_in {
        if let Some(p) = Comparison::of_set(excl, true) {
            out.push((p, caps, false));
        }
        return;
    }
    let mut iter = excl.into_iter();
    loop {
        let chunk: Vec<T> = iter.by_ref().take(max_not_in).collect();
        if chunk.is_empty() {
            break;
        }
        if let Some(p) = Comparison::of_set(chunk, true) {
            out.push((p, caps, false));
        }
    }
}

#[inline(never)]
fn merge_and_ord_batch_i256(
    items: Vec<(OrdPredicate<Int256>, PruningCapabilities)>,
    dom_min: Int256,
    dom_max: Int256,
    max_not_in: usize,
) -> BatchAndResult<OrdPredicate<Int256>> {
    let mut lo = dom_min;
    let mut hi = dom_max;
    let mut range_caps: Option<(PruningCapabilities, bool)> = None;
    let mut positive: Option<(Vec<Int256>, PruningCapabilities, bool)> = None;
    let mut excl: Vec<Int256> = Vec::new();
    let mut excl_caps: Option<(PruningCapabilities, bool)> = None;

    for (pred, caps) in items {
        match pred {
            OrdPredicate::Eq(v) => match &mut positive {
                None => positive = Some((vec![v], caps, caps.bloom)),
                Some((pts, p_caps, p_bloom)) => {
                    *p_caps = p_caps.intersect(caps);
                    *p_bloom |= caps.bloom;
                    if pts.binary_search(&v).is_ok() {
                        pts.clear();
                        pts.push(v);
                    } else {
                        return BatchAndResult::Empty;
                    }
                }
            },
            OrdPredicate::In(set) => match &mut positive {
                None => {
                    if set.is_empty() {
                        return BatchAndResult::Empty;
                    }
                    positive = Some((set, caps, caps.bloom));
                }
                Some((pts, p_caps, p_bloom)) => {
                    *p_caps = p_caps.intersect(caps);
                    *p_bloom |= caps.bloom;
                    intersect_sorted_in_place(pts, &set, &Int256::cmp);
                    if pts.is_empty() {
                        return BatchAndResult::Empty;
                    }
                }
            },
            OrdPredicate::Range { lower, upper } => {
                fold_and_caps(&mut range_caps, caps);
                if let Some(l) = lower
                    && l > lo
                {
                    lo = l;
                }
                if let Some(u) = upper
                    && u < hi
                {
                    hi = u;
                }
                if lo > hi {
                    return BatchAndResult::Empty;
                }
            }
            OrdPredicate::NotEq(v) => {
                fold_and_caps(&mut excl_caps, caps);
                excl.push(v);
            }
            OrdPredicate::NotIn(set) => {
                fold_and_caps(&mut excl_caps, caps);
                excl.extend(set);
            }
        }
    }

    if !excl.is_empty() {
        excl.sort_unstable();
        excl.dedup();
    }

    if let Some((mut pts, mut p_caps, mut p_bloom)) = positive {
        if let Some((r_caps, r_bloom)) = range_caps {
            p_caps = p_caps.intersect(r_caps);
            p_bloom |= r_bloom;
            pts.retain(|&v| v >= lo && v <= hi);
            if pts.is_empty() {
                return BatchAndResult::Empty;
            }
        }
        if let Some((e_caps, _)) = excl_caps {
            p_caps = p_caps.intersect(e_caps);
            subtract_sorted_in_place(&mut pts, &excl, &Int256::cmp);
            if pts.is_empty() {
                return BatchAndResult::Empty;
            }
        }
        let pred = OrdPredicate::of_set(pts, false).expect("non-empty positive set");
        return BatchAndResult::Preds(vec![(pred, p_caps, p_bloom)]);
    }

    if let Some((mut r_caps, r_bloom)) = range_caps {
        if let Some((e_caps, _)) = excl_caps {
            // Drop excluded points already outside `[lo, hi]` and tighten
            // endpoints when adjacent excluded points touch `lo` or `hi`.
            let mut start = excl.partition_point(|&v| v < lo);
            let mut end = excl.partition_point(|&v| v <= hi);
            while start < end && excl[start] == lo {
                r_caps = r_caps.intersect(e_caps);
                start += 1;
                let Some(next) = lo.checked_next() else {
                    return BatchAndResult::Empty;
                };
                lo = next;
                if lo > hi {
                    return BatchAndResult::Empty;
                }
            }
            while start < end && excl[end - 1] == hi {
                r_caps = r_caps.intersect(e_caps);
                end -= 1;
                let Some(prev) = hi.checked_prev() else {
                    return BatchAndResult::Empty;
                };
                hi = prev;
                if lo > hi {
                    return BatchAndResult::Empty;
                }
            }
            excl = excl[start..end].to_vec();
            if is_full_discrete_set(&excl, lo, hi) {
                return BatchAndResult::Empty;
            }
        }

        let mut out = Vec::with_capacity(2);
        if lo == hi {
            // Single point surviving `[lo, hi]` after excluding endpoint hits.
            out.push((OrdPredicate::Eq(lo), r_caps, r_bloom));
            return BatchAndResult::Preds(out);
        }
        let lower = (lo > dom_min).then_some(lo);
        let upper = (hi < dom_max).then_some(hi);
        if lower.is_some() || upper.is_some() {
            out.push((OrdPredicate::Range { lower, upper }, r_caps, false));
        }
        if let Some((e_caps, _)) = excl_caps {
            push_negated_chunks(excl, e_caps, max_not_in, &mut out);
        }
        return if out.is_empty() {
            BatchAndResult::Full
        } else {
            BatchAndResult::Preds(out)
        };
    }

    if let Some((e_caps, _)) = excl_caps {
        if is_full_discrete_set(&excl, dom_min, dom_max) {
            return BatchAndResult::Empty;
        }
        let mut out = Vec::new();
        push_negated_chunks(excl, e_caps, max_not_in, &mut out);
        return if out.is_empty() {
            BatchAndResult::Full
        } else {
            BatchAndResult::Preds(out)
        };
    }

    BatchAndResult::Full
}

type BoundCmpPred<T> = Comparison<T, (T, bool)>;

#[inline(never)]
fn merge_and_cmp_batch<T: Clone>(
    items: Vec<(BoundCmpPred<T>, PruningCapabilities)>,
    cmp: impl Fn(&T, &T) -> Ordering,
    fold_unbounded_to_full: bool,
    eq_allowed: impl Fn(&T) -> bool,
    max_not_in: usize,
) -> BatchAndResult<BoundCmpPred<T>> {
    let mut lower: Option<(T, bool)> = None;
    let mut upper: Option<(T, bool)> = None;
    let mut range_caps: Option<(PruningCapabilities, bool)> = None;
    let mut positive: Option<(Vec<T>, PruningCapabilities, bool)> = None;
    let mut excl: Vec<T> = Vec::new();
    let mut excl_caps: Option<(PruningCapabilities, bool)> = None;

    for (pred, caps) in items {
        match pred {
            Comparison::Eq(v) => match &mut positive {
                None => positive = Some((vec![v], caps, caps.bloom)),
                Some((pts, p_caps, p_bloom)) => {
                    *p_caps = p_caps.intersect(caps);
                    *p_bloom |= caps.bloom;
                    if pts.binary_search_by(|x| cmp(x, &v)).is_ok() {
                        pts.clear();
                        pts.push(v);
                    } else {
                        return BatchAndResult::Empty;
                    }
                }
            },
            Comparison::In(set) => match &mut positive {
                None => {
                    if set.is_empty() {
                        return BatchAndResult::Empty;
                    }
                    positive = Some((set, caps, caps.bloom));
                }
                Some((pts, p_caps, p_bloom)) => {
                    *p_caps = p_caps.intersect(caps);
                    *p_bloom |= caps.bloom;
                    intersect_sorted_in_place(pts, &set, &cmp);
                    if pts.is_empty() {
                        return BatchAndResult::Empty;
                    }
                }
            },
            Comparison::Range {
                lower: rl,
                upper: ru,
            } => {
                fold_and_caps(&mut range_caps, caps);
                lower = tighter_bound(lower.as_ref(), rl.as_ref(), Ordering::Greater, &cmp);
                upper = tighter_bound(upper.as_ref(), ru.as_ref(), Ordering::Less, &cmp);
                if let (Some((l, l_inc)), Some((u, u_inc))) = (&lower, &upper) {
                    match cmp(l, u) {
                        Ordering::Greater => return BatchAndResult::Empty,
                        Ordering::Equal if !l_inc || !u_inc => return BatchAndResult::Empty,
                        _ => {}
                    }
                }
            }
            Comparison::NotEq(v) => {
                fold_and_caps(&mut excl_caps, caps);
                excl.push(v);
            }
            Comparison::NotIn(set) => {
                fold_and_caps(&mut excl_caps, caps);
                excl.extend(set);
            }
        }
    }

    // Collapse a closed single-point range `[x, x]` into `positive`.
    if let (Some((l, true)), Some((u, true))) = (&lower, &upper)
        && cmp(l, u).is_eq()
    {
        if !eq_allowed(l) {
            return BatchAndResult::Empty;
        }
        let (r_caps, r_bloom) = range_caps.take().expect("bounds came from a range");
        let point = l.clone();
        lower = None;
        upper = None;
        match &mut positive {
            None => positive = Some((vec![point], r_caps, r_bloom)),
            Some((pts, p_caps, p_bloom)) => {
                *p_caps = p_caps.intersect(r_caps);
                *p_bloom |= r_bloom;
                if pts.binary_search_by(|x| cmp(x, &point)).is_ok() {
                    pts.clear();
                    pts.push(point);
                } else {
                    return BatchAndResult::Empty;
                }
            }
        }
    }

    if !excl.is_empty() {
        excl.sort_by(&cmp);
        excl.dedup_by(|a, b| cmp(a, b).is_eq());
    }

    if let Some((mut pts, mut p_caps, mut p_bloom)) = positive {
        if let Some((r_caps, r_bloom)) = range_caps {
            p_caps = p_caps.intersect(r_caps);
            p_bloom |= r_bloom;
            pts.retain(|v| Comparison::matches_range_by(lower.as_ref(), upper.as_ref(), v, &cmp));
            if pts.is_empty() {
                return BatchAndResult::Empty;
            }
        }
        if let Some((e_caps, _)) = excl_caps {
            p_caps = p_caps.intersect(e_caps);
            subtract_sorted_in_place(&mut pts, &excl, &cmp);
            if pts.is_empty() {
                return BatchAndResult::Empty;
            }
        }
        let pred = Comparison::of_set(pts, false).expect("non-empty positive set");
        return BatchAndResult::Preds(vec![(pred, p_caps, p_bloom)]);
    }

    let mut out = Vec::with_capacity(2);
    if let Some((r_caps, _)) = range_caps {
        if !excl.is_empty() {
            excl.retain(|v| Comparison::matches_range_by(lower.as_ref(), upper.as_ref(), v, &cmp));
        }
        if !(lower.is_none() && upper.is_none() && fold_unbounded_to_full) {
            out.push((Comparison::Range { lower, upper }, r_caps, false));
        }
    }
    if let Some((e_caps, _)) = excl_caps {
        push_negated_chunks(excl, e_caps, max_not_in, &mut out);
    }

    if out.is_empty() {
        BatchAndResult::Full
    } else {
        BatchAndResult::Preds(out)
    }
}

#[inline(never)]
fn merge_and_float_batch<F: FloatValue>(
    items: Vec<(FloatPredicate<F>, PruningCapabilities)>,
    mode: FloatOrder,
    max_not_in: usize,
) -> BatchAndResult<FloatPredicate<F>> {
    let mut normalized = Vec::with_capacity(items.len());
    for (pred, caps) in items {
        if mode == FloatOrder::NanGreatest {
            match pred {
                FloatPredicate::NotEq(v) if v.is_nan() => {
                    normalized.push((
                        FloatPredicate::Range {
                            lower: None,
                            upper: Some((F::INFINITY, true)),
                        },
                        caps,
                    ));
                    continue;
                }
                FloatPredicate::NotIn(mut set) if set.iter().any(|v| v.is_nan()) => {
                    set.retain(|v| !v.is_nan());
                    normalized.push((
                        FloatPredicate::Range {
                            lower: None,
                            upper: Some((F::INFINITY, true)),
                        },
                        caps,
                    ));
                    if let Some(rest) = FloatPredicate::of_set(set, true) {
                        normalized.push((rest, caps));
                    }
                    continue;
                }
                _ => {}
            }
        }
        normalized.push((pred, caps));
    }

    let fold_unbounded_to_full = mode != FloatOrder::Ieee;
    match merge_and_cmp_batch(
        normalized,
        |x, y| x.cmp_mode(*y, mode),
        fold_unbounded_to_full,
        |_| true,
        max_not_in,
    ) {
        BatchAndResult::Empty => BatchAndResult::Empty,
        BatchAndResult::Full => BatchAndResult::Full,
        BatchAndResult::Preds(preds) => {
            let mut out = Vec::with_capacity(preds.len());
            for (pred, caps, bloom) in preds {
                match pred {
                    FloatPredicate::Range { lower, upper } => {
                        match finalize_float_range(lower, upper, mode) {
                            FloatRangeFold::Empty => return BatchAndResult::Empty,
                            FloatRangeFold::Full => {}
                            FloatRangeFold::Pred(p) => out.push((p, caps, bloom)),
                        }
                    }
                    other => out.push((other, caps, bloom)),
                }
            }
            if out.is_empty() {
                BatchAndResult::Full
            } else {
                BatchAndResult::Preds(out)
            }
        }
    }
}

fn canonicalize_bytes_and_pred(
    pred: BoundCmpPred<Bytes>,
    fixed_width: Option<usize>,
) -> CmpMerge<BoundCmpPred<Bytes>> {
    match pred {
        Comparison::Range {
            lower: Some((b, true)),
            upper,
        } if b.is_empty() => {
            if upper.is_none() {
                CmpMerge::Full
            } else {
                canonicalize_bytes_and_pred(Comparison::Range { lower: None, upper }, fixed_width)
            }
        }
        Comparison::Range {
            lower: None,
            upper: Some((b, false)),
        } if b.is_empty() => CmpMerge::Empty,
        Comparison::Range {
            lower: None,
            upper: Some((b, true)),
        } if b.is_empty() => {
            if fixed_width.is_none_or(|w| w == 0) {
                CmpMerge::Pred(Comparison::Eq(Bytes::new()))
            } else {
                CmpMerge::Empty
            }
        }
        other => CmpMerge::Pred(other),
    }
}

fn merge_bytes_cmp_and_batch(
    items: Vec<(BoundCmpPred<Bytes>, PruningCapabilities)>,
    fixed_width: Option<usize>,
) -> BatchAndResult<BoundCmpPred<Bytes>> {
    match merge_and_cmp_batch(
        items,
        |x, y| x.as_ref().cmp(y.as_ref()),
        true,
        |x| fixed_width.is_none_or(|w| x.len() == w),
        MAX_MERGED_IN_VALUES,
    ) {
        BatchAndResult::Empty => BatchAndResult::Empty,
        BatchAndResult::Full => BatchAndResult::Full,
        BatchAndResult::Preds(preds) => {
            let mut out = Vec::with_capacity(preds.len());
            for (pred, caps, bloom) in preds {
                match canonicalize_bytes_and_pred(pred, fixed_width) {
                    CmpMerge::Empty => return BatchAndResult::Empty,
                    CmpMerge::Full => {}
                    CmpMerge::Pred(p) => out.push((p, caps, bloom)),
                }
            }
            if out.is_empty() {
                BatchAndResult::Full
            } else {
                BatchAndResult::Preds(out)
            }
        }
    }
}

fn merge_bytes_and_batch(
    values: Vec<(TypedPredicate, PruningCapabilities)>,
    fixed_width: Option<usize>,
) -> BatchAndResult<TypedPredicate> {
    let mut cmp_items = Vec::new();
    let mut ci_items = Vec::new();
    let mut starts_with: Option<(Bytes, PruningCapabilities)> = None;
    let mut others: Vec<(BytesPredicate, PruningCapabilities)> = Vec::new();

    for (pred, caps) in values {
        let TypedPredicate::Bytes(bp) = pred else {
            continue;
        };
        match bp {
            BytesPredicate::Cmp(c) => cmp_items.push((c, caps)),
            BytesPredicate::AsciiCaseInsensitive(c) => ci_items.push((c, caps)),
            BytesPredicate::StartsWith(p) => {
                if p.is_empty() {
                    continue;
                }
                match &mut starts_with {
                    None => starts_with = Some((p, caps)),
                    Some((cur, cur_caps)) => {
                        if p.starts_with(cur) {
                            *cur = p;
                            *cur_caps = cur_caps.intersect(caps);
                        } else if cur.starts_with(&p) {
                            *cur_caps = cur_caps.intersect(caps);
                        } else {
                            return BatchAndResult::Empty;
                        }
                    }
                }
            }
            other => {
                if others.len() < MAX_UNMERGEABLE_DEDUP {
                    if let Some(pos) = others.iter().position(|(prev, _)| prev == &other) {
                        others[pos].1 = others[pos].1.intersect(caps);
                    } else {
                        others.push((other, caps));
                    }
                } else {
                    others.push((other, caps));
                }
            }
        }
    }

    let mut out: Vec<(TypedPredicate, PruningCapabilities, bool)> = Vec::new();
    if !cmp_items.is_empty() {
        match merge_bytes_cmp_and_batch(cmp_items, fixed_width) {
            BatchAndResult::Empty => return BatchAndResult::Empty,
            BatchAndResult::Full => {}
            BatchAndResult::Preds(preds) => {
                out.extend(
                    preds
                        .into_iter()
                        .map(|(p, c, b)| (TypedPredicate::Bytes(BytesPredicate::Cmp(p)), c, b)),
                );
            }
        }
    }
    if !ci_items.is_empty() {
        match merge_bytes_cmp_and_batch(ci_items, None) {
            BatchAndResult::Empty => return BatchAndResult::Empty,
            BatchAndResult::Full => {}
            BatchAndResult::Preds(preds) => {
                out.extend(preds.into_iter().map(|(p, c, b)| {
                    (
                        TypedPredicate::Bytes(BytesPredicate::AsciiCaseInsensitive(p)),
                        c,
                        b,
                    )
                }));
            }
        }
    }
    if let Some((prefix, caps)) = starts_with {
        out.push((
            TypedPredicate::Bytes(BytesPredicate::StartsWith(prefix)),
            caps,
            false,
        ));
    }
    out.extend(
        others
            .into_iter()
            .map(|(p, c)| (TypedPredicate::Bytes(p), c, c.bloom)),
    );
    if out.is_empty() {
        BatchAndResult::Full
    } else {
        BatchAndResult::Preds(out)
    }
}
