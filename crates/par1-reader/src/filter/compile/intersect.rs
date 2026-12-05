//! Same-column conjunction (`self AND other`) and discrete [`OrdPred`]
//! intersection.

use par1_ir::column::Int256;

use super::bind::{null_fold_empty, null_fold_non_null_tautology};
use super::{
    CompiledColumnPredicate, OrdPred, PruningCapabilities, ResolvedTarget, TypedPredicate,
};

impl CompiledColumnPredicate {
    /// Conjunction (`self AND other`) of two predicates on the **same leaf**,
    /// preserving NULL acceptability accurately (e.g. `IsNull AND Eq(7, true)`
    /// folds to `IsNull`, not `AlwaysFalse`).
    ///
    /// Returns `Some(combined)` when the two predicates simplify into one
    /// equivalent predicate, or `None` when they should remain separate
    /// conjunctive predicates.
    pub(crate) fn intersect(&self, other: &Self) -> Option<Self> {
        if self.target.leaf != other.target.leaf {
            return None;
        }
        let caps = self.capabilities.intersect(other.capabilities);
        let null_ok = self.passes_null() && other.passes_null();

        // Trivial absorbing/identity cases.
        if matches!(self.predicate, TypedPredicate::AlwaysFalse)
            || matches!(other.predicate, TypedPredicate::AlwaysFalse)
        {
            return Some(Self::folded(
                self.target.clone(),
                TypedPredicate::AlwaysFalse,
                false,
            ));
        }
        if matches!(self.predicate, TypedPredicate::AlwaysTrue) {
            return Some(other.clone());
        }
        if matches!(other.predicate, TypedPredicate::AlwaysTrue) {
            return Some(self.clone());
        }

        // `IsNull AND P`: non-NULL never passes; NULL passes iff `P.passes_null()`.
        if matches!(self.predicate, TypedPredicate::IsNull)
            || matches!(other.predicate, TypedPredicate::IsNull)
        {
            return Some(Self::folded(
                self.target.clone(),
                if null_ok {
                    TypedPredicate::IsNull
                } else {
                    TypedPredicate::AlwaysFalse
                },
                false,
            ));
        }

        // `IsNotNull AND P`: drops NULL acceptability from `P`.
        if matches!(self.predicate, TypedPredicate::IsNotNull) {
            return Some(Self {
                null_allowed: false,
                ..other.clone()
            });
        }
        if matches!(other.predicate, TypedPredicate::IsNotNull) {
            return Some(Self {
                null_allowed: false,
                ..self.clone()
            });
        }

        // Same-domain discrete `OrdPred` intersection (Eq/Range).
        macro_rules! intersect_ord {
            ($variant:ident, $min:expr, $max:expr) => {
                if let (TypedPredicate::$variant(a), TypedPredicate::$variant(b)) =
                    (&self.predicate, &other.predicate)
                    && let Some(merged) = intersect_ord_pred(a, b, $min, $max)
                {
                    let pred = match merged {
                        OrdMerge::Empty => {
                            return Some(Self::folded(
                                self.target.clone(),
                                null_fold_empty(null_ok),
                                false,
                            ));
                        }
                        OrdMerge::Full => {
                            return Some(Self::folded(
                                self.target.clone(),
                                null_fold_non_null_tautology(null_ok),
                                null_ok,
                            ));
                        }
                        OrdMerge::Pred(p) => TypedPredicate::$variant(p),
                    };
                    let can_bloom = (self.capabilities.can_prune_bloom
                        || other.capabilities.can_prune_bloom)
                        && matches!(
                            pred,
                            TypedPredicate::$variant(OrdPred::Eq(_) | OrdPred::In(_))
                        );
                    return Some(Self {
                        target: self.target.clone(),
                        predicate: pred,
                        null_allowed: null_ok,
                        capabilities: PruningCapabilities {
                            can_prune_bloom: can_bloom,
                            ..caps
                        },
                    });
                }
            };
        }

        intersect_ord!(Bool, false, true);
        intersect_ord!(Int8, i8::MIN, i8::MAX);
        intersect_ord!(Int16, i16::MIN, i16::MAX);
        intersect_ord!(Int32, i32::MIN, i32::MAX);
        intersect_ord!(Int64, i64::MIN, i64::MAX);
        intersect_ord!(Date64FromDays, i32::MIN, i32::MAX);
        intersect_ord!(UInt8, u8::MIN, u8::MAX);
        intersect_ord!(UInt16, u16::MIN, u16::MAX);
        intersect_ord!(UInt32, u32::MIN, u32::MAX);
        intersect_ord!(UInt64, u64::MIN, u64::MAX);
        intersect_ord!(Decimal32, i32::MIN, i32::MAX);
        intersect_ord!(Decimal64, i64::MIN, i64::MAX);
        intersect_ord!(Decimal128, i128::MIN, i128::MAX);
        intersect_ord!(Decimal256, Int256::MIN, Int256::MAX);

        None
    }

    fn folded(target: ResolvedTarget, predicate: TypedPredicate, null_allowed: bool) -> Self {
        Self {
            target,
            predicate,
            null_allowed,
            capabilities: PruningCapabilities::NONE,
        }
    }
}

// ---------------------------------------------------------------------------
// Same-column discrete OrdPred intersection

enum OrdMerge<T> {
    Empty,
    Full,
    Pred(OrdPred<T>),
}

fn intersect_ord_pred<T: Ord + Copy>(
    a: &OrdPred<T>,
    b: &OrdPred<T>,
    dom_min: T,
    dom_max: T,
) -> Option<OrdMerge<T>> {
    match (a, b) {
        (OrdPred::Eq(x), OrdPred::Eq(y)) => {
            if x == y {
                Some(OrdMerge::Pred(OrdPred::Eq(*x)))
            } else {
                Some(OrdMerge::Empty)
            }
        }
        (OrdPred::Eq(x), OrdPred::NotEq(y)) | (OrdPred::NotEq(y), OrdPred::Eq(x)) => {
            if x == y {
                Some(OrdMerge::Empty)
            } else {
                Some(OrdMerge::Pred(OrdPred::Eq(*x)))
            }
        }
        (OrdPred::Eq(x), OrdPred::Range { lower, upper })
        | (OrdPred::Range { lower, upper }, OrdPred::Eq(x)) => {
            let lo_ok = lower.is_none_or(|l| *x >= l);
            let hi_ok = upper.is_none_or(|h| *x <= h);
            if lo_ok && hi_ok {
                Some(OrdMerge::Pred(OrdPred::Eq(*x)))
            } else {
                Some(OrdMerge::Empty)
            }
        }
        (OrdPred::Eq(x), OrdPred::In(set)) | (OrdPred::In(set), OrdPred::Eq(x)) => {
            if set.binary_search(x).is_ok() {
                Some(OrdMerge::Pred(OrdPred::Eq(*x)))
            } else {
                Some(OrdMerge::Empty)
            }
        }
        (OrdPred::Eq(x), OrdPred::NotIn(set)) | (OrdPred::NotIn(set), OrdPred::Eq(x)) => {
            if set.binary_search(x).is_ok() {
                Some(OrdMerge::Empty)
            } else {
                Some(OrdMerge::Pred(OrdPred::Eq(*x)))
            }
        }
        (
            OrdPred::Range {
                lower: la,
                upper: ua,
            },
            OrdPred::Range {
                lower: lb,
                upper: ub,
            },
        ) => {
            let lo = match (la, lb) {
                (Some(x), Some(y)) => (*x).max(*y),
                (Some(x), None) | (None, Some(x)) => *x,
                (None, None) => dom_min,
            };
            let hi = match (ua, ub) {
                (Some(x), Some(y)) => (*x).min(*y),
                (Some(x), None) | (None, Some(x)) => *x,
                (None, None) => dom_max,
            };
            if lo > hi {
                Some(OrdMerge::Empty)
            } else if lo == dom_min && hi == dom_max {
                Some(OrdMerge::Full)
            } else if lo == hi {
                Some(OrdMerge::Pred(OrdPred::Eq(lo)))
            } else {
                Some(OrdMerge::Pred(OrdPred::Range {
                    lower: (lo > dom_min).then_some(lo),
                    upper: (hi < dom_max).then_some(hi),
                }))
            }
        }
        (OrdPred::In(sa), OrdPred::In(sb)) => {
            let vals: Vec<T> = sa
                .iter()
                .copied()
                .filter(|x| sb.binary_search(x).is_ok())
                .collect();
            match vals.as_slice() {
                [] => Some(OrdMerge::Empty),
                [single] => Some(OrdMerge::Pred(OrdPred::Eq(*single))),
                _ => Some(OrdMerge::Pred(OrdPred::In(vals))),
            }
        }
        (OrdPred::In(set), OrdPred::Range { lower, upper })
        | (OrdPred::Range { lower, upper }, OrdPred::In(set)) => {
            let vals: Vec<T> = set
                .iter()
                .copied()
                .filter(|x| lower.is_none_or(|l| *x >= l) && upper.is_none_or(|h| *x <= h))
                .collect();
            match vals.as_slice() {
                [] => Some(OrdMerge::Empty),
                [single] => Some(OrdMerge::Pred(OrdPred::Eq(*single))),
                _ => Some(OrdMerge::Pred(OrdPred::In(vals))),
            }
        }
        _ => None,
    }
}
