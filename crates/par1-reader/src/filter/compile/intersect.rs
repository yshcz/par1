//! Same-column conjunction (`self AND other`) and discrete [`OrdPred`]
//! intersection.

use par1_ir::column::Int256;

use super::bind::{null_fold_empty, null_fold_non_null_tautology};
use super::{CompiledPred, OrdPred, PruneCaps, ResolvedTarget, TypedPred};

impl CompiledPred {
    /// Conjunction (`self AND other`) of two predicates on the **same leaf**,
    /// preserving NULL acceptability accurately (e.g. `IsNull AND Eq(7, true)`
    /// folds to `IsNull`, not `AlwaysFalse`).
    ///
    /// Returns `Some(combined)` when the two predicates simplify into one
    /// equivalent predicate, or `None` when they should remain separate
    /// conjunctive predicates.
    #[inline(never)]
    pub(crate) fn intersect(&self, other: &Self) -> Option<Self> {
        if self.target.leaf != other.target.leaf {
            return None;
        }
        let caps = self.caps.intersect(other.caps);
        let null_ok = self.passes_null() && other.passes_null();

        // Trivial absorbing/identity cases.
        if matches!(self.pred, TypedPred::AlwaysFalse)
            || matches!(other.pred, TypedPred::AlwaysFalse)
        {
            return Some(Self::folded(
                self.target.clone(),
                TypedPred::AlwaysFalse,
                false,
            ));
        }
        if matches!(self.pred, TypedPred::AlwaysTrue) {
            return Some(other.clone());
        }
        if matches!(other.pred, TypedPred::AlwaysTrue) {
            return Some(self.clone());
        }

        // `IsNull AND P`: non-NULL never passes; NULL passes iff `P.passes_null()`.
        if matches!(self.pred, TypedPred::IsNull) || matches!(other.pred, TypedPred::IsNull) {
            return Some(Self::folded(
                self.target.clone(),
                if null_ok {
                    TypedPred::IsNull
                } else {
                    TypedPred::AlwaysFalse
                },
                false,
            ));
        }

        // `IsNotNull AND P`: drops NULL acceptability from `P`.
        if matches!(self.pred, TypedPred::IsNotNull) {
            return Some(Self {
                null_allowed: false,
                ..other.clone()
            });
        }
        if matches!(other.pred, TypedPred::IsNotNull) {
            return Some(Self {
                null_allowed: false,
                ..self.clone()
            });
        }

        // Same-domain discrete `OrdPred` intersection (Eq/Range/In).
        // Widen all `bool`..=`i128` domains into `i128` so `intersect_ord_pred`
        // only instantiates for `i128` and `Int256`.
        let wrap_merge = |merged: Option<OrdMerge<TypedPred>>| -> Option<Self> {
            let pred = match merged? {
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
                OrdMerge::Pred(p) => p,
            };
            let bloom = (self.caps.bloom || other.caps.bloom) && is_point_or_in(&pred);
            Some(Self {
                target: self.target.clone(),
                pred,
                null_allowed: null_ok,
                caps: PruneCaps { bloom, ..caps },
            })
        };

        macro_rules! intersect_i256 {
            ($variant:ident, $min:expr, $max:expr, $to:expr, $from:expr) => {
                if let (TypedPred::$variant(a), TypedPred::$variant(b)) = (&self.pred, &other.pred)
                {
                    let merged = intersect_ord_via_i256(
                        a,
                        b,
                        $to($min),
                        $to($max),
                        $to,
                        $from,
                        TypedPred::$variant,
                    );
                    return wrap_merge(merged);
                }
            };
        }

        intersect_i256!(
            Bool,
            false,
            true,
            |v: bool| Int256::from_i128(i128::from(v)),
            |v: Int256| v.low != 0
        );
        intersect_i256!(
            Int8,
            i8::MIN,
            i8::MAX,
            |v: i8| Int256::from_i128(i128::from(v)),
            |v: Int256| v.low as i8
        );
        intersect_i256!(
            Int16,
            i16::MIN,
            i16::MAX,
            |v: i16| Int256::from_i128(i128::from(v)),
            |v: Int256| v.low as i16
        );
        intersect_i256!(
            Int32,
            i32::MIN,
            i32::MAX,
            |v: i32| Int256::from_i128(i128::from(v)),
            |v: Int256| v.low as i32
        );
        intersect_i256!(
            Int64,
            i64::MIN,
            i64::MAX,
            |v: i64| Int256::from_i128(i128::from(v)),
            |v: Int256| v.low as i64
        );
        intersect_i256!(
            Date64FromDays,
            i32::MIN,
            i32::MAX,
            |v: i32| Int256::from_i128(i128::from(v)),
            |v: Int256| v.low as i32
        );
        intersect_i256!(
            UInt8,
            u8::MIN,
            u8::MAX,
            |v: u8| Int256::from_i128(i128::from(v)),
            |v: Int256| v.low as u8
        );
        intersect_i256!(
            UInt16,
            u16::MIN,
            u16::MAX,
            |v: u16| Int256::from_i128(i128::from(v)),
            |v: Int256| v.low as u16
        );
        intersect_i256!(
            UInt32,
            u32::MIN,
            u32::MAX,
            |v: u32| Int256::from_i128(i128::from(v)),
            |v: Int256| v.low as u32
        );
        intersect_i256!(
            UInt64,
            u64::MIN,
            u64::MAX,
            |v: u64| Int256::from_i128(i128::from(v)),
            |v: Int256| v.low as u64
        );
        intersect_i256!(
            Decimal32,
            i32::MIN,
            i32::MAX,
            |v: i32| Int256::from_i128(i128::from(v)),
            |v: Int256| v.low as i32
        );
        intersect_i256!(
            Decimal64,
            i64::MIN,
            i64::MAX,
            |v: i64| Int256::from_i128(i128::from(v)),
            |v: Int256| v.low as i64
        );
        intersect_i256!(
            Decimal128,
            i128::MIN,
            i128::MAX,
            Int256::from_i128,
            |v: Int256| v.low.cast_signed()
        );
        if let (TypedPred::Decimal256(a), TypedPred::Decimal256(b)) = (&self.pred, &other.pred) {
            return wrap_merge(
                intersect_ord_pred(a, b, Int256::MIN, Int256::MAX)
                    .map(|m| map_merge(m, TypedPred::Decimal256)),
            );
        }

        None
    }

    fn folded(target: ResolvedTarget, pred: TypedPred, null_allowed: bool) -> Self {
        Self {
            target,
            pred,
            null_allowed,
            caps: PruneCaps::NONE,
        }
    }
}

fn is_point_or_in(pred: &TypedPred) -> bool {
    matches!(
        pred,
        TypedPred::Bool(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::Int8(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::Int16(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::Int32(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::Int64(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::Date64FromDays(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::UInt8(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::UInt16(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::UInt32(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::UInt64(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::Decimal32(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::Decimal64(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::Decimal128(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPred::Decimal256(OrdPred::Eq(_) | OrdPred::In(_))
    )
}

fn map_merge<A, B>(m: OrdMerge<A>, f: impl FnOnce(A) -> B) -> OrdMerge<B> {
    match m {
        OrdMerge::Empty => OrdMerge::Empty,
        OrdMerge::Full => OrdMerge::Full,
        OrdMerge::Pred(p) => OrdMerge::Pred(f(p)),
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
) -> Option<OrdMerge<TypedPred>> {
    let wa = a.map(to);
    let wb = b.map(to);
    intersect_ord_pred(&wa, &wb, dom_min, dom_max).map(|m| map_merge(m, |p| wrap(p.map(from))))
}

// ---------------------------------------------------------------------------
// Same-column discrete OrdPred intersection

enum OrdMerge<T> {
    Empty,
    Full,
    Pred(T),
}

#[inline(never)]
fn intersect_ord_pred(
    a: &OrdPred<Int256>,
    b: &OrdPred<Int256>,
    dom_min: Int256,
    dom_max: Int256,
) -> Option<OrdMerge<OrdPred<Int256>>> {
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
            let vals: Vec<Int256> = sa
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
            let vals: Vec<Int256> = set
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
