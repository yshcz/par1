//! Combines disjunctive (`OR`) predicates on the same column.
//!
//! Provides two operations:
//! - [`PhysicalPredicate::union_exact`] (and [`merge_or_virtual_batch`])
//!   merges same-column disjuncts only when the resulting single predicate has
//!   the exact same non-null truth set and NULL passability (for example,
//!   `x = 1 OR x = 2` -> `x IN (1, 2)` and `x = 1 OR x IS NULL` ->
//!   `x = 1 (null_allowed = true)`).
//! - [`PhysicalPredicate::union_bound`] computes a sound over-approximating single
//!   predicate (`a(x) || b(x) => bound(x)`) used to extract necessary
//!   conditions across branches of a compound `OR` for row-group, Bloom, and
//!   page-index pruning (for example, `(country = 'KR' AND amount >= 100) OR
//!   (country = 'JP' AND amount >= 200)` yields `country IN ('JP', 'KR')` and
//!   `amount >= 100`).

use std::cmp::Ordering;

use bytes::Bytes;
use par1_format::geospatial::BoundingBox;
use par1_ir::column::Int256;
use par1_ir::geospatial::GeospatialKind;

use crate::filter::bind::float::{FloatRangeFold, finalize_float_range};
use crate::filter::predicate::{
    BytesPredicate, Comparison, FloatOrder, FloatPredicate, FloatValue, MAX_BLOOM_IN_VALUES,
    OrdPredicate, PhysicalPredicate, PhysicalPredicateKind, PruningCapabilities, TypedPredicate,
    VirtualPredicate, VirtualPredicateKind, for_each_int_pred,
};

/// Maximum `IN (...)` list length produced by exact same-column OR merging.
pub(crate) const MAX_MERGED_IN_VALUES: usize = 4_096;

/// Maximum `IN (...)` list length retained by necessary-condition `union_bound`
/// before widening to a bounding range hull.
const MAX_BOUND_IN_VALUES: usize = MAX_BLOOM_IN_VALUES;

impl PhysicalPredicate {
    /// Exact disjunction (`self OR other`) of two predicates on the **same
    /// leaf** and compatible comparison rules.
    ///
    /// Returns `Some(merged)` only when `merged` accepts the exact same set of
    /// non-null values and has `passes_null() == self.passes_null() ||
    /// other.passes_null()`. Callers evaluating under three-valued logic must
    /// track whether the merged condition is two-valued (`merged.passes_null()
    /// || (self_two_valued && other_two_valued)`).
    #[inline(never)]
    pub(crate) fn union_exact(&self, other: &Self) -> Option<Self> {
        if self.target.leaf != other.target.leaf {
            return None;
        }
        let null_ok = self.passes_null() || other.passes_null();
        let (a, b) = match (&self.kind, &other.kind) {
            (PhysicalPredicateKind::AlwaysTrue, _) | (_, PhysicalPredicateKind::AlwaysTrue) => {
                return Some(Self::terminal(
                    self.target.clone(),
                    PhysicalPredicateKind::AlwaysTrue,
                ));
            }
            (PhysicalPredicateKind::AlwaysFalse, _) => return Some(other.clone()),
            (_, PhysicalPredicateKind::AlwaysFalse) => return Some(self.clone()),
            (PhysicalPredicateKind::IsNull, PhysicalPredicateKind::IsNull) => {
                return Some(self.clone());
            }
            (PhysicalPredicateKind::IsNull, PhysicalPredicateKind::IsNotNull)
            | (PhysicalPredicateKind::IsNotNull, PhysicalPredicateKind::IsNull) => {
                return Some(Self::terminal(
                    self.target.clone(),
                    PhysicalPredicateKind::AlwaysTrue,
                ));
            }
            (PhysicalPredicateKind::IsNull, PhysicalPredicateKind::Value { pred, .. }) => {
                return Some(Self {
                    target: other.target.clone(),
                    kind: PhysicalPredicateKind::Value {
                        pred: pred.clone(),
                        null_allowed: true,
                    },
                    caps: other.caps,
                });
            }
            (PhysicalPredicateKind::Value { pred, .. }, PhysicalPredicateKind::IsNull) => {
                return Some(Self {
                    target: self.target.clone(),
                    kind: PhysicalPredicateKind::Value {
                        pred: pred.clone(),
                        null_allowed: true,
                    },
                    caps: self.caps,
                });
            }
            (
                PhysicalPredicateKind::IsNotNull,
                PhysicalPredicateKind::IsNotNull | PhysicalPredicateKind::Value { .. },
            )
            | (PhysicalPredicateKind::Value { .. }, PhysicalPredicateKind::IsNotNull) => {
                return Some(Self::terminal(
                    self.target.clone(),
                    PhysicalPredicateKind::fold_non_null_tautology(null_ok),
                ));
            }
            (
                PhysicalPredicateKind::Value { pred: a, .. },
                PhysicalPredicateKind::Value { pred: b, .. },
            ) => (a, b),
        };

        let caps = self.caps.intersect(other.caps);
        let wrap_merge = |merged: Option<UnionMerge<TypedPredicate>>| -> Option<Self> {
            let pred = match merged? {
                UnionMerge::Full => {
                    return Some(Self::terminal(
                        self.target.clone(),
                        PhysicalPredicateKind::fold_non_null_tautology(null_ok),
                    ));
                }
                UnionMerge::Pred(p) => p,
            };
            let is_range = matches_range_pred(&pred);
            let bloom = caps.bloom && pred.point_count().is_some() && !pred.has_nan_point();
            let stats_eq = caps.stats_eq && !is_range;
            Some(Self {
                target: self.target.clone(),
                kind: PhysicalPredicateKind::Value {
                    pred,
                    null_allowed: null_ok,
                },
                caps: PruningCapabilities {
                    stats_eq,
                    bloom,
                    ..caps
                },
            })
        };

        macro_rules! union_exact_arms {
            ($(($variant:ident, $ty:ty)),* $(,)?) => {
                match (a, b) {
                    (TypedPredicate::Bool(a), TypedPredicate::Bool(b)) => wrap_merge(union_ord_exact_via_i256(
                        a,
                        b,
                        Int256::from_i128(0),
                        Int256::from_i128(1),
                        |v| Int256::from_i128(i128::from(v)),
                        |v| v.low != 0,
                        TypedPredicate::Bool,
                        MAX_MERGED_IN_VALUES,
                    )),
                    $(
                        (TypedPredicate::$variant(a), TypedPredicate::$variant(b)) => {
                            wrap_merge(union_ord_exact_via_i256(
                                a,
                                b,
                                Int256::from_i128(i128::from(<$ty>::MIN)),
                                Int256::from_i128(i128::from(<$ty>::MAX)),
                                |v| Int256::from_i128(i128::from(v)),
                                |v| v.low as $ty,
                                TypedPredicate::$variant,
                                MAX_MERGED_IN_VALUES,
                            ))
                        }
                    )*
                    (TypedPredicate::Date64FromDays(a), TypedPredicate::Date64FromDays(b)) => {
                        wrap_merge(union_ord_exact_via_i256(
                            a,
                            b,
                            Int256::from_i128(i128::from(i32::MIN)),
                            Int256::from_i128(i128::from(i32::MAX)),
                            |v| Int256::from_i128(i128::from(v)),
                            |v| v.low as i32,
                            TypedPredicate::Date64FromDays,
                            MAX_MERGED_IN_VALUES,
                        ))
                    }
                    (TypedPredicate::Decimal128(a), TypedPredicate::Decimal128(b)) => {
                        wrap_merge(union_ord_exact_via_i256(
                            a,
                            b,
                            Int256::from_i128(i128::MIN),
                            Int256::from_i128(i128::MAX),
                            Int256::from_i128,
                            |v| v.low.cast_signed(),
                            TypedPredicate::Decimal128,
                            MAX_MERGED_IN_VALUES,
                        ))
                    }
                    (TypedPredicate::Decimal256(a), TypedPredicate::Decimal256(b)) => wrap_merge(
                        union_ord_exact_i256(
                            a,
                            b,
                            Int256::MIN,
                            Int256::MAX,
                            MAX_MERGED_IN_VALUES,
                        )
                        .map(|m| map_union(m, TypedPredicate::Decimal256)),
                    ),
                    (TypedPredicate::Float16(a, ma), TypedPredicate::Float16(b, mb)) if ma == mb => {
                        let mode = *ma;
                        wrap_merge(
                            union_float_exact(a, b, mode, MAX_MERGED_IN_VALUES)
                                .map(|m| map_union(m, |p| TypedPredicate::Float16(p, mode))),
                        )
                    }
                    (TypedPredicate::Float32(a, ma), TypedPredicate::Float32(b, mb)) if ma == mb => {
                        let mode = *ma;
                        wrap_merge(
                            union_float_exact(a, b, mode, MAX_MERGED_IN_VALUES)
                                .map(|m| map_union(m, |p| TypedPredicate::Float32(p, mode))),
                        )
                    }
                    (TypedPredicate::Float64(a, ma), TypedPredicate::Float64(b, mb)) if ma == mb => {
                        let mode = *ma;
                        wrap_merge(
                            union_float_exact(a, b, mode, MAX_MERGED_IN_VALUES)
                                .map(|m| map_union(m, |p| TypedPredicate::Float64(p, mode))),
                        )
                    }
                    (
                        TypedPredicate::Bytes(BytesPredicate::Cmp(a)),
                        TypedPredicate::Bytes(BytesPredicate::Cmp(b)),
                    ) => wrap_merge(
                        union_cmp_exact(
                            a,
                            b,
                            |x, y| x.as_ref().cmp(y.as_ref()),
                            true,
                            MAX_MERGED_IN_VALUES,
                        )
                        .map(|m| {
                            map_union(canonicalize_bytes_union(m), |p| {
                                TypedPredicate::Bytes(BytesPredicate::Cmp(p))
                            })
                        }),
                    ),
                    (
                        TypedPredicate::Bytes(BytesPredicate::AsciiCaseInsensitive(a)),
                        TypedPredicate::Bytes(BytesPredicate::AsciiCaseInsensitive(b)),
                    ) => wrap_merge(
                        union_cmp_exact(
                            a,
                            b,
                            |x, y| x.as_ref().cmp(y.as_ref()),
                            true,
                            MAX_MERGED_IN_VALUES,
                        )
                        .map(|m| {
                            map_union(canonicalize_bytes_union(m), |p| {
                                TypedPredicate::Bytes(BytesPredicate::AsciiCaseInsensitive(p))
                            })
                        }),
                    ),
                    (
                        TypedPredicate::Bytes(BytesPredicate::StartsWith(pa)),
                        TypedPredicate::Bytes(BytesPredicate::StartsWith(pb)),
                    ) => {
                        if pa.is_empty() || pb.is_empty() {
                            wrap_merge(Some(UnionMerge::Full))
                        } else if pa.starts_with(pb) {
                            wrap_merge(Some(UnionMerge::Pred(TypedPredicate::Bytes(
                                BytesPredicate::StartsWith(pb.clone()),
                            ))))
                        } else if pb.starts_with(pa) {
                            wrap_merge(Some(UnionMerge::Pred(TypedPredicate::Bytes(
                                BytesPredicate::StartsWith(pa.clone()),
                            ))))
                        } else {
                            None
                        }
                    }
                    (TypedPredicate::Bytes(ba), TypedPredicate::Bytes(bb)) if ba == bb => {
                        wrap_merge(Some(UnionMerge::Pred(TypedPredicate::Bytes(ba.clone()))))
                    }
                    _ => None,
                }
            };
        }

        for_each_int_pred!(union_exact_arms)
    }

    /// Sound over-approximating disjunction (`self(x) || other(x) => bound(x)`)
    /// on the **same leaf** for extracting pruning-only necessary conditions
    /// across `OR` branches.
    ///
    /// Returns `None` when no useful pruning bound exists (for example,
    /// `AlwaysTrue`, incompatible comparison rules, or unbounded hull with
    /// `null_allowed = true`).
    #[inline(never)]
    pub(crate) fn union_bound(&self, other: &Self) -> Option<Self> {
        if self.target.leaf != other.target.leaf {
            return None;
        }
        // Prefer an exact merge whenever it fits the compact pruning budget.
        if let Some(exact) = self.union_exact(other) {
            return match &exact.kind {
                PhysicalPredicateKind::AlwaysTrue => None,
                PhysicalPredicateKind::Value { pred, .. }
                    if pred.point_count().is_some_and(|n| n > MAX_BOUND_IN_VALUES) =>
                {
                    // Widen oversized IN list to its bounding range hull, falling
                    // back to `IsNotNull` if the hull covers the full non-null domain.
                    widen_points_to_hull(&exact).or_else(|| {
                        (!exact.passes_null()).then(|| {
                            Self::terminal(self.target.clone(), PhysicalPredicateKind::IsNotNull)
                        })
                    })
                }
                _ => Some(exact),
            };
        }

        let null_ok = self.passes_null() || other.passes_null();
        let (
            PhysicalPredicateKind::Value { pred: a, .. },
            PhysicalPredicateKind::Value { pred: b, .. },
        ) = (&self.kind, &other.kind)
        else {
            return None;
        };

        let caps = self.caps.intersect(other.caps);
        let fallback_not_null = || -> Option<Self> {
            (!null_ok)
                .then(|| Self::terminal(self.target.clone(), PhysicalPredicateKind::IsNotNull))
        };

        let finish_hull = |pred: Option<TypedPredicate>, geo_bbox: bool| -> Option<Self> {
            let Some(pred) = pred else {
                return fallback_not_null();
            };
            let is_range = matches_range_pred(&pred);
            let bloom = caps.bloom && pred.point_count().is_some() && !pred.has_nan_point();
            let stats_eq = caps.stats_eq && !is_range && !geo_bbox;
            Some(Self {
                target: self.target.clone(),
                kind: PhysicalPredicateKind::Value {
                    pred,
                    null_allowed: null_ok,
                },
                caps: PruningCapabilities {
                    stats_eq,
                    bloom,
                    geo_bbox,
                    ..caps
                },
            })
        };

        macro_rules! union_bound_arms {
            ($(($variant:ident, $ty:ty)),* $(,)?) => {
                match (a, b) {
                    (TypedPredicate::Bool(a), TypedPredicate::Bool(b)) => finish_hull(
                        hull_ord_via_i256(
                            a,
                            b,
                            Int256::from_i128(0),
                            Int256::from_i128(1),
                            |v| Int256::from_i128(i128::from(v)),
                            |v| v.low != 0,
                            TypedPredicate::Bool,
                        ),
                        false,
                    ),
                    $(
                        (TypedPredicate::$variant(a), TypedPredicate::$variant(b)) => finish_hull(
                            hull_ord_via_i256(
                                a,
                                b,
                                Int256::from_i128(i128::from(<$ty>::MIN)),
                                Int256::from_i128(i128::from(<$ty>::MAX)),
                                |v| Int256::from_i128(i128::from(v)),
                                |v| v.low as $ty,
                                TypedPredicate::$variant,
                            ),
                            false,
                        ),
                    )*
                    (TypedPredicate::Date64FromDays(a), TypedPredicate::Date64FromDays(b)) => finish_hull(
                        hull_ord_via_i256(
                            a,
                            b,
                            Int256::from_i128(i128::from(i32::MIN)),
                            Int256::from_i128(i128::from(i32::MAX)),
                            |v| Int256::from_i128(i128::from(v)),
                            |v| v.low as i32,
                            TypedPredicate::Date64FromDays,
                        ),
                        false,
                    ),
                    (TypedPredicate::Decimal128(a), TypedPredicate::Decimal128(b)) => finish_hull(
                        hull_ord_via_i256(
                            a,
                            b,
                            Int256::from_i128(i128::MIN),
                            Int256::from_i128(i128::MAX),
                            Int256::from_i128,
                            |v| v.low.cast_signed(),
                            TypedPredicate::Decimal128,
                        ),
                        false,
                    ),
                    (TypedPredicate::Decimal256(a), TypedPredicate::Decimal256(b)) => finish_hull(
                        hull_ord_i256(a, b, Int256::MIN, Int256::MAX).map(TypedPredicate::Decimal256),
                        false,
                    ),
                    (TypedPredicate::Float16(a, ma), TypedPredicate::Float16(b, mb)) if ma == mb => {
                        let mode = *ma;
                        finish_hull(
                            hull_float(a, b, mode).map(|p| TypedPredicate::Float16(p, mode)),
                            false,
                        )
                    }
                    (TypedPredicate::Float32(a, ma), TypedPredicate::Float32(b, mb)) if ma == mb => {
                        let mode = *ma;
                        finish_hull(
                            hull_float(a, b, mode).map(|p| TypedPredicate::Float32(p, mode)),
                            false,
                        )
                    }
                    (TypedPredicate::Float64(a, ma), TypedPredicate::Float64(b, mb)) if ma == mb => {
                        let mode = *ma;
                        finish_hull(
                            hull_float(a, b, mode).map(|p| TypedPredicate::Float64(p, mode)),
                            false,
                        )
                    }
                    (
                        TypedPredicate::Bytes(BytesPredicate::Cmp(a)),
                        TypedPredicate::Bytes(BytesPredicate::Cmp(b)),
                    ) => finish_hull(
                        hull_cmp_pred(a, b, |x, y| x.as_ref().cmp(y.as_ref()), true)
                            .and_then(canonicalize_bytes_hull)
                            .map(|p| TypedPredicate::Bytes(BytesPredicate::Cmp(p))),
                        false,
                    ),
                    (
                        TypedPredicate::Bytes(BytesPredicate::StartsWith(pa)),
                        TypedPredicate::Bytes(BytesPredicate::StartsWith(pb)),
                    ) => {
                        let common_len = pa
                            .iter()
                            .zip(pb.iter())
                            .take_while(|(x, y)| x == y)
                            .count();
                        if common_len > 0 {
                            finish_hull(
                                Some(TypedPredicate::Bytes(BytesPredicate::StartsWith(
                                    Bytes::copy_from_slice(&pa[..common_len]),
                                ))),
                                false,
                            )
                        } else {
                            fallback_not_null()
                        }
                    }
                    (
                        TypedPredicate::Bytes(BytesPredicate::BboxIntersects {
                            bbox: ba,
                            kind: GeospatialKind::Geometry,
                        }),
                        TypedPredicate::Bytes(BytesPredicate::BboxIntersects {
                            bbox: bb,
                            kind: GeospatialKind::Geometry,
                        }),
                    ) => {
                        if let Some(bbox) = union_planar_bbox(ba, bb) {
                            finish_hull(
                                Some(TypedPredicate::Bytes(BytesPredicate::BboxIntersects {
                                    bbox,
                                    kind: GeospatialKind::Geometry,
                                })),
                                caps.geo_bbox,
                            )
                        } else {
                            fallback_not_null()
                        }
                    }
                    _ => fallback_not_null(),
                }
            };
        }

        for_each_int_pred!(union_bound_arms)
    }
}

fn matches_range_pred(pred: &TypedPredicate) -> bool {
    macro_rules! check_int {
        ($(($variant:ident, $_ty:ty)),* $(,)?) => {
            match pred {
                $(TypedPredicate::$variant(Comparison::Range { .. }) => true,)*
                TypedPredicate::Bool(Comparison::Range { .. })
                | TypedPredicate::Date64FromDays(Comparison::Range { .. })
                | TypedPredicate::Decimal128(Comparison::Range { .. })
                | TypedPredicate::Decimal256(Comparison::Range { .. })
                | TypedPredicate::Float16(Comparison::Range { .. }, _)
                | TypedPredicate::Float32(Comparison::Range { .. }, _)
                | TypedPredicate::Float64(Comparison::Range { .. }, _)
                | TypedPredicate::Bytes(
                    BytesPredicate::Cmp(Comparison::Range { .. })
                    | BytesPredicate::AsciiCaseInsensitive(Comparison::Range { .. }),
                ) => true,
                _ => false,
            }
        };
    }
    for_each_int_pred!(check_int)
}

fn widen_points_to_hull(compiled: &PhysicalPredicate) -> Option<PhysicalPredicate> {
    let PhysicalPredicateKind::Value { pred, null_allowed } = &compiled.kind else {
        return None;
    };
    fn widen_ord<T: Copy>(p: &OrdPredicate<T>) -> Option<OrdPredicate<T>> {
        let pts = p.points()?;
        let (&lo, &hi) = (pts.first()?, pts.last()?);
        Some(OrdPredicate::Range {
            lower: Some(lo),
            upper: Some(hi),
        })
    }
    fn widen_float<F: FloatValue>(
        p: &FloatPredicate<F>,
        mode: FloatOrder,
    ) -> Option<FloatPredicate<F>> {
        let pts = p.points()?;
        let (&lo, &hi) = (pts.first()?, pts.last()?);
        canonical_float_range(Some((lo, true)), Some((hi, true)), mode)
    }
    macro_rules! widen_int {
        ($(($variant:ident, $_ty:ty)),* $(,)?) => {
            match pred {
                $(TypedPredicate::$variant(p) => widen_ord(p).map(TypedPredicate::$variant),)*
                TypedPredicate::Bool(p) => widen_ord(p).map(TypedPredicate::Bool),
                TypedPredicate::Date64FromDays(p) => widen_ord(p).map(TypedPredicate::Date64FromDays),
                TypedPredicate::Decimal128(p) => widen_ord(p).map(TypedPredicate::Decimal128),
                TypedPredicate::Decimal256(p) => widen_ord(p).map(TypedPredicate::Decimal256),
                TypedPredicate::Float16(p, m) => widen_float(p, *m).map(|r| TypedPredicate::Float16(r, *m)),
                TypedPredicate::Float32(p, m) => widen_float(p, *m).map(|r| TypedPredicate::Float32(r, *m)),
                TypedPredicate::Float64(p, m) => widen_float(p, *m).map(|r| TypedPredicate::Float64(r, *m)),
                TypedPredicate::Bytes(BytesPredicate::Cmp(p)) => p.points().and_then(|pts| {
                    let (lo, hi) = (pts.first()?.clone(), pts.last()?.clone());
                    Some(TypedPredicate::Bytes(BytesPredicate::Cmp(Comparison::Range {
                        lower: Some((lo, true)),
                        upper: Some((hi, true)),
                    })))
                }),
                _ => None,
            }
        };
    }
    let widened = for_each_int_pred!(widen_int)?;
    let is_range = matches_range_pred(&widened);
    Some(PhysicalPredicate {
        target: compiled.target.clone(),
        kind: PhysicalPredicateKind::Value {
            pred: widened,
            null_allowed: *null_allowed,
        },
        caps: PruningCapabilities {
            stats_eq: compiled.caps.stats_eq && !is_range,
            bloom: false,
            ..compiled.caps
        },
    })
}

fn union_planar_bbox(a: &BoundingBox, b: &BoundingBox) -> Option<BoundingBox> {
    let finite_box = |bb: &BoundingBox| {
        bb.xmin().is_finite()
            && bb.xmax().is_finite()
            && bb.ymin().is_finite()
            && bb.ymax().is_finite()
            && bb.xmin() <= bb.xmax()
            && bb.ymin() <= bb.ymax()
    };
    if !finite_box(a) || !finite_box(b) {
        return None;
    }
    let mut out = BoundingBox::new(
        a.xmin().min(b.xmin()),
        a.xmax().max(b.xmax()),
        a.ymin().min(b.ymin()),
        a.ymax().max(b.ymax()),
    );
    if let (Some((az0, az1)), Some((bz0, bz1))) = (a.z_range(), b.z_range())
        && az0.is_finite()
        && az1.is_finite()
        && bz0.is_finite()
        && bz1.is_finite()
        && az0 <= az1
        && bz0 <= bz1
    {
        out = out.with_z_range(az0.min(bz0), az1.max(bz1));
    }
    if let (Some((am0, am1)), Some((bm0, bm1))) = (a.m_range(), b.m_range())
        && am0.is_finite()
        && am1.is_finite()
        && bm0.is_finite()
        && bm1.is_finite()
        && am0 <= am1
        && bm0 <= bm1
    {
        out = out.with_m_range(am0.min(bm0), am1.max(bm1));
    }
    Some(out)
}

enum UnionMerge<T> {
    Full,
    Pred(T),
}

fn map_union<A, B>(m: UnionMerge<A>, f: impl FnOnce(A) -> B) -> UnionMerge<B> {
    match m {
        UnionMerge::Full => UnionMerge::Full,
        UnionMerge::Pred(p) => UnionMerge::Pred(f(p)),
    }
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal typed dispatch matching intersect_ord_via_i256"
)]
fn union_ord_exact_via_i256<T: Copy>(
    a: &OrdPredicate<T>,
    b: &OrdPredicate<T>,
    dom_min: Int256,
    dom_max: Int256,
    to: fn(T) -> Int256,
    from: fn(Int256) -> T,
    wrap: fn(OrdPredicate<T>) -> TypedPredicate,
    max_in: usize,
) -> Option<UnionMerge<TypedPredicate>> {
    let wa = a.map(to);
    let wb = b.map(to);
    union_ord_exact_i256(&wa, &wb, dom_min, dom_max, max_in)
        .map(|m| map_union(m, |p| wrap(p.map(from))))
}

#[inline(never)]
fn union_ord_exact_i256(
    a: &OrdPredicate<Int256>,
    b: &OrdPredicate<Int256>,
    dom_min: Int256,
    dom_max: Int256,
    max_in: usize,
) -> Option<UnionMerge<OrdPredicate<Int256>>> {
    // Handle discrete range adjacency (`x <= 10 OR x >= 11`, `x == 10 OR x >= 11`)
    // before delegating general set/negation cases to `union_cmp_exact`.
    let normalize_range = |lo: Int256, hi: Int256| -> UnionMerge<OrdPredicate<Int256>> {
        if lo <= dom_min && hi >= dom_max {
            UnionMerge::Full
        } else if lo == hi {
            UnionMerge::Pred(OrdPredicate::Eq(lo))
        } else {
            UnionMerge::Pred(OrdPredicate::Range {
                lower: (lo > dom_min).then_some(lo),
                upper: (hi < dom_max).then_some(hi),
            })
        }
    };

    let merge_discrete_ranges = |la: Option<Int256>,
                                 ua: Option<Int256>,
                                 lb: Option<Int256>,
                                 ub: Option<Int256>|
     -> Option<UnionMerge<OrdPredicate<Int256>>> {
        let a_lo = la.unwrap_or(dom_min);
        let a_hi = ua.unwrap_or(dom_max);
        let b_lo = lb.unwrap_or(dom_min);
        let b_hi = ub.unwrap_or(dom_max);
        let a_meets_b = a_hi >= b_lo || a_hi.checked_next() == Some(b_lo);
        let b_meets_a = b_hi >= a_lo || b_hi.checked_next() == Some(a_lo);
        if a_meets_b && b_meets_a {
            Some(normalize_range(a_lo.min(b_lo), a_hi.max(b_hi)))
        } else {
            None
        }
    };

    match (a, b) {
        (
            OrdPredicate::Range {
                lower: la,
                upper: ua,
            },
            OrdPredicate::Range {
                lower: lb,
                upper: ub,
            },
        ) => return merge_discrete_ranges(*la, *ua, *lb, *ub),
        (OrdPredicate::Eq(x), OrdPredicate::Range { lower, upper })
        | (OrdPredicate::Range { lower, upper }, OrdPredicate::Eq(x)) => {
            return merge_discrete_ranges(Some(*x), Some(*x), *lower, *upper);
        }
        (OrdPredicate::In(set), OrdPredicate::Range { lower, upper })
        | (OrdPredicate::Range { lower, upper }, OrdPredicate::In(set)) => {
            let mut lo = lower.unwrap_or(dom_min);
            let mut hi = upper.unwrap_or(dom_max);
            // `set` is strictly ascending: extend `lo` downward in one reverse
            // pass and `hi` upward in one forward pass; any gap prevents exact merge.
            let before_lo = set.partition_point(|&v| v < lo);
            for &v in set[..before_lo].iter().rev() {
                if v.checked_next() == Some(lo) {
                    lo = v;
                } else {
                    return None;
                }
            }
            let after_hi = set.partition_point(|&v| v <= hi);
            for &v in &set[after_hi..] {
                if hi.checked_next() == Some(v) {
                    hi = v;
                } else {
                    return None;
                }
            }
            return Some(normalize_range(lo, hi));
        }
        _ => {}
    }

    let lift = |p: &OrdPredicate<Int256>| match p {
        Comparison::Range { lower, upper } => Comparison::Range {
            lower: lower.filter(|&v| v > dom_min).map(|v| (v, true)),
            upper: upper.filter(|&v| v < dom_max).map(|v| (v, true)),
        },
        other => other.map_with(|&v| v, |&v| (v, true)),
    };
    let wa = lift(a);
    let wb = lift(b);
    union_cmp_exact(&wa, &wb, Int256::cmp, true, max_in).map(|m| match m {
        UnionMerge::Full => UnionMerge::Full,
        UnionMerge::Pred(Comparison::In(ref set))
            if is_full_discrete_set(set, dom_min, dom_max) =>
        {
            UnionMerge::Full
        }
        UnionMerge::Pred(p) => UnionMerge::Pred(p.map_with(|&v| v, |&(v, _)| v)),
    })
}

pub(super) fn is_full_discrete_set(set: &[Int256], dom_min: Int256, dom_max: Int256) -> bool {
    if set.len() < 2 || set[0] != dom_min || set[set.len() - 1] != dom_max {
        return false;
    }
    set.windows(2).all(|w| w[0].checked_next() == Some(w[1]))
}

fn canonicalize_bytes_union(
    m: UnionMerge<Comparison<Bytes, (Bytes, bool)>>,
) -> UnionMerge<Comparison<Bytes, (Bytes, bool)>> {
    match m {
        UnionMerge::Pred(Comparison::Range {
            lower: Some((b, true)),
            upper,
        }) if b.is_empty() => {
            if upper.is_none() {
                UnionMerge::Full
            } else {
                UnionMerge::Pred(Comparison::Range { lower: None, upper })
            }
        }
        other => other,
    }
}

fn canonicalize_bytes_hull(
    p: Comparison<Bytes, (Bytes, bool)>,
) -> Option<Comparison<Bytes, (Bytes, bool)>> {
    match p {
        Comparison::Range {
            lower: Some((b, true)),
            upper,
        } if b.is_empty() => upper.map(|u| Comparison::Range {
            lower: None,
            upper: Some(u),
        }),
        other => Some(other),
    }
}

#[inline(never)]
fn union_float_exact<F: FloatValue>(
    a: &FloatPredicate<F>,
    b: &FloatPredicate<F>,
    mode: FloatOrder,
    max_in: usize,
) -> Option<UnionMerge<FloatPredicate<F>>> {
    let fold_unbounded_to_full = mode != FloatOrder::Ieee;
    let merged = union_cmp_exact(
        a,
        b,
        |x, y| x.cmp_mode(*y, mode),
        fold_unbounded_to_full,
        max_in,
    )?;
    Some(match merged {
        UnionMerge::Pred(FloatPredicate::Range { lower, upper }) => {
            let (lower, upper) = strip_extreme_float_bounds(lower, upper, mode);
            match finalize_float_range(lower, upper, mode) {
                FloatRangeFold::Empty => unreachable!("union of non-empty ranges is non-empty"),
                FloatRangeFold::Full => UnionMerge::Full,
                FloatRangeFold::Pred(p) => UnionMerge::Pred(p),
            }
        }
        other => other,
    })
}

fn looser_bound<T: Clone>(
    a: Option<&(T, bool)>,
    b: Option<&(T, bool)>,
    prefer_order: Ordering,
    cmp: &impl Fn(&T, &T) -> Ordering,
) -> Option<(T, bool)> {
    match (a, b) {
        (Some((xa, ia)), Some((xb, ib))) => {
            let ord = cmp(xa, xb);
            if ord == Ordering::Equal {
                Some((xa.clone(), *ia || *ib))
            } else if ord == prefer_order {
                Some((xa.clone(), *ia))
            } else {
                Some((xb.clone(), *ib))
            }
        }
        (None, _) | (_, None) => None,
    }
}

fn ranges_touch_or_overlap<T>(
    la: Option<&(T, bool)>,
    ua: Option<&(T, bool)>,
    lb: Option<&(T, bool)>,
    ub: Option<&(T, bool)>,
    cmp: &impl Fn(&T, &T) -> Ordering,
) -> bool {
    let a_reaches_b = match (ua, lb) {
        (None, _) | (_, None) => true,
        (Some((u, u_inc)), Some((l, l_inc))) => match cmp(u, l) {
            Ordering::Greater => true,
            Ordering::Equal => *u_inc || *l_inc,
            Ordering::Less => false,
        },
    };
    let b_reaches_a = match (ub, la) {
        (None, _) | (_, None) => true,
        (Some((u, u_inc)), Some((l, l_inc))) => match cmp(u, l) {
            Ordering::Greater => true,
            Ordering::Equal => *u_inc || *l_inc,
            Ordering::Less => false,
        },
    };
    a_reaches_b && b_reaches_a
}

fn merge_sorted_sets<T: Clone>(
    sa: &[T],
    sb: &[T],
    cmp: &impl Fn(&T, &T) -> Ordering,
    max_in: usize,
) -> Option<Vec<T>> {
    let mut out = Vec::with_capacity((sa.len() + sb.len()).min(max_in));
    let (mut i, mut j) = (0, 0);
    while i < sa.len() && j < sb.len() {
        let next = match cmp(&sa[i], &sb[j]) {
            Ordering::Less => {
                let v = &sa[i];
                i += 1;
                v
            }
            Ordering::Greater => {
                let v = &sb[j];
                j += 1;
                v
            }
            Ordering::Equal => {
                let v = &sa[i];
                i += 1;
                j += 1;
                v
            }
        };
        if out.len() >= max_in {
            return None;
        }
        out.push(next.clone());
    }
    for v in &sa[i..] {
        if out.len() >= max_in {
            return None;
        }
        out.push(v.clone());
    }
    for v in &sb[j..] {
        if out.len() >= max_in {
            return None;
        }
        out.push(v.clone());
    }
    Some(out)
}

fn union_cmp_exact<T: Clone>(
    a: &Comparison<T, (T, bool)>,
    b: &Comparison<T, (T, bool)>,
    cmp: impl Fn(&T, &T) -> Ordering,
    fold_unbounded_to_full: bool,
    max_in: usize,
) -> Option<UnionMerge<Comparison<T, (T, bool)>>> {
    match (a, b) {
        (Comparison::Eq(x), Comparison::Eq(y)) => {
            let merged = merge_sorted_sets(
                std::slice::from_ref(x),
                std::slice::from_ref(y),
                &cmp,
                max_in,
            )?;
            Some(UnionMerge::Pred(
                Comparison::of_set(merged, false).expect("non-empty set"),
            ))
        }
        (Comparison::Eq(x), Comparison::In(set)) | (Comparison::In(set), Comparison::Eq(x)) => {
            let merged = merge_sorted_sets(std::slice::from_ref(x), set, &cmp, max_in)?;
            Some(UnionMerge::Pred(
                Comparison::of_set(merged, false).expect("non-empty set"),
            ))
        }
        (Comparison::In(sa), Comparison::In(sb)) => {
            let merged = merge_sorted_sets(sa, sb, &cmp, max_in)?;
            Some(UnionMerge::Pred(
                Comparison::of_set(merged, false).expect("non-empty set"),
            ))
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
            if !ranges_touch_or_overlap(la.as_ref(), ua.as_ref(), lb.as_ref(), ub.as_ref(), &cmp) {
                return None;
            }
            let lower = looser_bound(la.as_ref(), lb.as_ref(), Ordering::Less, &cmp);
            let upper = looser_bound(ua.as_ref(), ub.as_ref(), Ordering::Greater, &cmp);
            if lower.is_none() && upper.is_none() && fold_unbounded_to_full {
                Some(UnionMerge::Full)
            } else {
                Some(UnionMerge::Pred(Comparison::Range { lower, upper }))
            }
        }
        (Comparison::Eq(x), Comparison::Range { lower, upper })
        | (Comparison::Range { lower, upper }, Comparison::Eq(x)) => {
            if Comparison::matches_range_by(lower.as_ref(), upper.as_ref(), x, &cmp) {
                return Some(UnionMerge::Pred(Comparison::Range {
                    lower: lower.clone(),
                    upper: upper.clone(),
                }));
            }
            if let Some((l, false)) = lower
                && cmp(x, l).is_eq()
            {
                return Some(UnionMerge::Pred(Comparison::Range {
                    lower: Some((l.clone(), true)),
                    upper: upper.clone(),
                }));
            }
            if let Some((u, false)) = upper
                && cmp(x, u).is_eq()
            {
                return Some(UnionMerge::Pred(Comparison::Range {
                    lower: lower.clone(),
                    upper: Some((u.clone(), true)),
                }));
            }
            None
        }
        (Comparison::In(set), Comparison::Range { lower, upper })
        | (Comparison::Range { lower, upper }, Comparison::In(set)) => {
            let mut lo = lower.clone();
            let mut hi = upper.clone();
            for x in set {
                if Comparison::matches_range_by(lo.as_ref(), hi.as_ref(), x, &cmp) {
                    continue;
                }
                if let Some((l, false)) = &lo
                    && cmp(x, l).is_eq()
                {
                    lo = Some((l.clone(), true));
                    continue;
                }
                if let Some((u, false)) = &hi
                    && cmp(x, u).is_eq()
                {
                    hi = Some((u.clone(), true));
                    continue;
                }
                return None;
            }
            Some(UnionMerge::Pred(Comparison::Range {
                lower: lo,
                upper: hi,
            }))
        }
        (Comparison::NotEq(x), Comparison::NotEq(y)) => Some(if cmp(x, y).is_eq() {
            UnionMerge::Pred(Comparison::NotEq(x.clone()))
        } else {
            UnionMerge::Full
        }),
        (Comparison::NotEq(x), Comparison::Eq(y)) | (Comparison::Eq(y), Comparison::NotEq(x)) => {
            Some(if cmp(x, y).is_eq() {
                UnionMerge::Full
            } else {
                UnionMerge::Pred(Comparison::NotEq(x.clone()))
            })
        }
        (Comparison::NotEq(x), Comparison::In(set))
        | (Comparison::In(set), Comparison::NotEq(x)) => {
            Some(if set.binary_search_by(|y| cmp(y, x)).is_ok() {
                UnionMerge::Full
            } else {
                UnionMerge::Pred(Comparison::NotEq(x.clone()))
            })
        }
        (Comparison::NotEq(x), Comparison::Range { lower, upper })
        | (Comparison::Range { lower, upper }, Comparison::NotEq(x)) => Some(
            if Comparison::matches_range_by(lower.as_ref(), upper.as_ref(), x, &cmp) {
                UnionMerge::Full
            } else {
                UnionMerge::Pred(Comparison::NotEq(x.clone()))
            },
        ),
        (Comparison::NotIn(sa), Comparison::NotIn(sb)) => {
            let kept: Vec<T> = sa
                .iter()
                .filter(|x| sb.binary_search_by(|y| cmp(y, x)).is_ok())
                .cloned()
                .collect();
            Some(Comparison::of_set(kept, true).map_or(UnionMerge::Full, UnionMerge::Pred))
        }
        (Comparison::NotIn(set), Comparison::Eq(x))
        | (Comparison::Eq(x), Comparison::NotIn(set)) => {
            let kept: Vec<T> = set.iter().filter(|y| !cmp(y, x).is_eq()).cloned().collect();
            Some(Comparison::of_set(kept, true).map_or(UnionMerge::Full, UnionMerge::Pred))
        }
        (Comparison::NotIn(sa), Comparison::In(sb))
        | (Comparison::In(sb), Comparison::NotIn(sa)) => {
            let kept: Vec<T> = sa
                .iter()
                .filter(|x| sb.binary_search_by(|y| cmp(y, x)).is_err())
                .cloned()
                .collect();
            Some(Comparison::of_set(kept, true).map_or(UnionMerge::Full, UnionMerge::Pred))
        }
        (Comparison::NotIn(set), Comparison::Range { lower, upper })
        | (Comparison::Range { lower, upper }, Comparison::NotIn(set)) => {
            let kept: Vec<T> = set
                .iter()
                .filter(|&x| !Comparison::matches_range_by(lower.as_ref(), upper.as_ref(), x, &cmp))
                .cloned()
                .collect();
            Some(Comparison::of_set(kept, true).map_or(UnionMerge::Full, UnionMerge::Pred))
        }
        (Comparison::NotIn(set), Comparison::NotEq(x))
        | (Comparison::NotEq(x), Comparison::NotIn(set)) => {
            Some(if set.binary_search_by(|y| cmp(y, x)).is_ok() {
                UnionMerge::Pred(Comparison::NotEq(x.clone()))
            } else {
                UnionMerge::Full
            })
        }
    }
}

type BoundPair<T> = (Option<(T, bool)>, Option<(T, bool)>);

fn pred_bounds<T: Clone>(p: &Comparison<T, (T, bool)>) -> Option<BoundPair<T>> {
    match p {
        Comparison::Eq(v) => Some((Some((v.clone(), true)), Some((v.clone(), true)))),
        Comparison::In(set) => {
            let lo = set.first()?.clone();
            let hi = set.last()?.clone();
            Some((Some((lo, true)), Some((hi, true))))
        }
        Comparison::Range { lower, upper } => Some((lower.clone(), upper.clone())),
        Comparison::NotEq(_) | Comparison::NotIn(_) => None,
    }
}

fn hull_cmp_pred<T: Clone>(
    a: &Comparison<T, (T, bool)>,
    b: &Comparison<T, (T, bool)>,
    cmp: impl Fn(&T, &T) -> Ordering,
    drop_unbounded: bool,
) -> Option<Comparison<T, (T, bool)>> {
    let (la, ua) = pred_bounds(a)?;
    let (lb, ub) = pred_bounds(b)?;
    let lower = looser_bound(la.as_ref(), lb.as_ref(), Ordering::Less, &cmp);
    let upper = looser_bound(ua.as_ref(), ub.as_ref(), Ordering::Greater, &cmp);
    if lower.is_none() && upper.is_none() && drop_unbounded {
        return None;
    }
    Some(Comparison::Range { lower, upper })
}

#[inline(never)]
fn hull_ord_via_i256<T: Copy>(
    a: &OrdPredicate<T>,
    b: &OrdPredicate<T>,
    dom_min: Int256,
    dom_max: Int256,
    to: fn(T) -> Int256,
    from: fn(Int256) -> T,
    wrap: fn(OrdPredicate<T>) -> TypedPredicate,
) -> Option<TypedPredicate> {
    let wa = a.map(to);
    let wb = b.map(to);
    hull_ord_i256(&wa, &wb, dom_min, dom_max).map(|p| wrap(p.map(from)))
}

#[inline(never)]
fn hull_ord_i256(
    a: &OrdPredicate<Int256>,
    b: &OrdPredicate<Int256>,
    dom_min: Int256,
    dom_max: Int256,
) -> Option<OrdPredicate<Int256>> {
    let lift = |p: &OrdPredicate<Int256>| match p {
        Comparison::Range { lower, upper } => Comparison::Range {
            lower: lower.filter(|&v| v > dom_min).map(|v| (v, true)),
            upper: upper.filter(|&v| v < dom_max).map(|v| (v, true)),
        },
        other => other.map_with(|&v| v, |&v| (v, true)),
    };
    let wa = lift(a);
    let wb = lift(b);
    let hull = hull_cmp_pred(&wa, &wb, Int256::cmp, true)?.map_with(|&v| v, |&(v, _)| v);
    match hull {
        OrdPredicate::Range { lower, upper } => {
            let lower = lower.filter(|&v| v > dom_min);
            let upper = upper.filter(|&v| v < dom_max);
            if lower.is_none() && upper.is_none() {
                None
            } else {
                Some(OrdPredicate::Range { lower, upper })
            }
        }
        other => Some(other),
    }
}

fn strip_extreme_float_bounds<F: FloatValue>(
    lower: Option<(F, bool)>,
    upper: Option<(F, bool)>,
    mode: FloatOrder,
) -> BoundPair<F> {
    let lower = match lower {
        Some((lo, true))
            if matches!(mode, FloatOrder::Ieee | FloatOrder::NanGreatest)
                && !lo.is_nan()
                && lo.to_total_order_key() == F::NEG_INFINITY.to_total_order_key() =>
        {
            None
        }
        Some((lo, true))
            if mode == FloatOrder::TotalOrder
                && lo.to_total_order_key() == F::MIN_TOTAL.to_total_order_key() =>
        {
            None
        }
        other => other,
    };
    let upper = match upper {
        Some((hi, true))
            if mode == FloatOrder::Ieee
                && !hi.is_nan()
                && hi.to_total_order_key() == F::INFINITY.to_total_order_key() =>
        {
            None
        }
        Some((hi, true)) if mode == FloatOrder::NanGreatest && hi.is_nan() => None,
        Some((hi, true))
            if mode == FloatOrder::TotalOrder
                && hi.to_total_order_key() == F::MAX_TOTAL.to_total_order_key() =>
        {
            None
        }
        other => other,
    };
    (lower, upper)
}

fn canonical_float_range<F: FloatValue>(
    lower: Option<(F, bool)>,
    upper: Option<(F, bool)>,
    mode: FloatOrder,
) -> Option<FloatPredicate<F>> {
    let (lower, upper) = strip_extreme_float_bounds(lower, upper, mode);
    match finalize_float_range(lower, upper, mode) {
        FloatRangeFold::Empty | FloatRangeFold::Full => None,
        FloatRangeFold::Pred(p) => Some(p),
    }
}

#[inline(never)]
fn hull_float<F: FloatValue>(
    a: &FloatPredicate<F>,
    b: &FloatPredicate<F>,
    mode: FloatOrder,
) -> Option<FloatPredicate<F>> {
    let drop_unbounded = mode != FloatOrder::Ieee;
    let hull = hull_cmp_pred(a, b, |x, y| x.cmp_mode(*y, mode), drop_unbounded)?;
    match hull {
        FloatPredicate::Range { lower, upper } => canonical_float_range(lower, upper, mode),
        other => Some(other),
    }
}

/// One physical leaf disjunct entering batch same-leaf `OR` merging.
pub(crate) struct OrPredItem {
    pub(crate) pred: PhysicalPredicate,
    pub(crate) is_two_valued: bool,
}

/// Outcome of batch merging a same-`(leaf, semantics)` `OR` bucket.
pub(crate) enum OrBatchMerge {
    /// Disjunction simplified to `TRUE` for every row (including NULLs).
    AlwaysTrue,
    /// Reduced equivalent list of physical predicates for this bucket.
    Items(Vec<OrPredItem>),
}

/// Maximum number of distinct unmergeable predicates (`Like`, `Contains`,
/// `BboxIntersects`, etc.) checked pairwise for exact duplicate elimination
/// before skipping further dedup work.
pub(super) const MAX_UNMERGEABLE_DEDUP: usize = 64;

/// Batch-merges a non-empty list of physical predicates targeting the **same
/// leaf and comparison semantics** under logical `OR` in `O(n log n)` time.
///
/// Preserves exact SQL three-valued semantics across all rows:
/// - on NULL rows, the merged disjunction passes NULL iff any input passed NULL,
///   is `FALSE` iff no input passed NULL and every input was two-valued, and is
///   `UNKNOWN` otherwise;
/// - on non-NULL rows, the union of accepted values is identical to the input.
#[inline(never)]
pub(crate) fn merge_or_physical_batch(items: Vec<OrPredItem>) -> OrBatchMerge {
    debug_assert!(!items.is_empty());
    if items.len() == 1 {
        let item = &items[0];
        if matches!(item.pred.kind, PhysicalPredicateKind::AlwaysTrue) {
            return OrBatchMerge::AlwaysTrue;
        }
        return OrBatchMerge::Items(items);
    }

    let target = items[0].pred.target.clone();
    let mut any_passes_null = false;
    let mut all_two_valued = true;
    let mut has_is_not_null = false;
    let mut values: Vec<(TypedPredicate, PruningCapabilities)> = Vec::with_capacity(items.len());

    for item in items {
        if matches!(item.pred.kind, PhysicalPredicateKind::AlwaysTrue) {
            return OrBatchMerge::AlwaysTrue;
        }
        any_passes_null |= item.pred.passes_null();
        all_two_valued &= item.is_two_valued;
        match item.pred.kind {
            PhysicalPredicateKind::AlwaysTrue => unreachable!(),
            PhysicalPredicateKind::AlwaysFalse | PhysicalPredicateKind::IsNull => {}
            PhysicalPredicateKind::IsNotNull => has_is_not_null = true,
            PhysicalPredicateKind::Value { pred, .. } => values.push((pred, item.pred.caps)),
        }
    }

    let finish_full = || -> OrBatchMerge {
        if any_passes_null {
            OrBatchMerge::AlwaysTrue
        } else {
            OrBatchMerge::Items(vec![OrPredItem {
                pred: PhysicalPredicate::terminal(target.clone(), PhysicalPredicateKind::IsNotNull),
                is_two_valued: all_two_valued,
            }])
        }
    };

    if has_is_not_null {
        return finish_full();
    }
    if values.is_empty() {
        return if any_passes_null {
            OrBatchMerge::Items(vec![OrPredItem {
                pred: PhysicalPredicate::terminal(target, PhysicalPredicateKind::IsNull),
                is_two_valued: true,
            }])
        } else {
            OrBatchMerge::Items(vec![OrPredItem {
                pred: PhysicalPredicate::terminal(target, PhysicalPredicateKind::AlwaysFalse),
                is_two_valued: all_two_valued,
            }])
        };
    }

    let wrap_values = |merged: Vec<(TypedPredicate, PruningCapabilities)>| -> OrBatchMerge {
        let mut out = Vec::with_capacity(merged.len());
        for (i, (pred, caps)) in merged.into_iter().enumerate() {
            let null_allowed = any_passes_null && i == 0;
            let is_two_valued = if any_passes_null {
                null_allowed
            } else {
                all_two_valued
            };
            let is_range = matches_range_pred(&pred);
            let bloom = caps.bloom && pred.point_count().is_some() && !pred.has_nan_point();
            let stats_eq = caps.stats_eq && !is_range;
            out.push(OrPredItem {
                pred: PhysicalPredicate {
                    target: target.clone(),
                    kind: PhysicalPredicateKind::Value { pred, null_allowed },
                    caps: PruningCapabilities {
                        stats_eq,
                        bloom,
                        ..caps
                    },
                },
                is_two_valued,
            });
        }
        OrBatchMerge::Items(out)
    };

    let merged = match merge_typed_or_batch(values) {
        BatchCmpResult::Full => return finish_full(),
        BatchCmpResult::Preds(preds) => preds,
    };
    wrap_values(merged)
}

/// Batch-merges a non-empty list of virtual predicates targeting the **same
/// [`VirtualColumnKind`](crate::settings::VirtualColumnKind)** under `OR` in
/// `O(n log n)` time.
#[inline(never)]
pub(crate) fn merge_or_virtual_batch(preds: Vec<VirtualPredicate>) -> Vec<VirtualPredicate> {
    debug_assert!(!preds.is_empty());
    if preds.len() == 1 {
        return preds;
    }
    let target = preds[0].target;
    let mut ords: Vec<(OrdPredicate<Int256>, PruningCapabilities)> =
        Vec::with_capacity(preds.len());
    for p in preds {
        match p.kind {
            VirtualPredicateKind::AlwaysTrue => {
                return vec![VirtualPredicate {
                    target,
                    kind: VirtualPredicateKind::AlwaysTrue,
                }];
            }
            VirtualPredicateKind::AlwaysFalse => {}
            VirtualPredicateKind::Ord(ord) => {
                ords.push((
                    ord.map(|v| Int256::from_i128(i128::from(v))),
                    PruningCapabilities::NONE,
                ));
            }
        }
    }
    if ords.is_empty() {
        return vec![VirtualPredicate {
            target,
            kind: VirtualPredicateKind::AlwaysFalse,
        }];
    }
    match merge_ord_batch_i256(
        ords,
        Int256::from_i128(i128::from(i64::MIN)),
        Int256::from_i128(i128::from(i64::MAX)),
        MAX_MERGED_IN_VALUES,
    ) {
        BatchCmpResult::Full => vec![VirtualPredicate {
            target,
            kind: VirtualPredicateKind::AlwaysTrue,
        }],
        BatchCmpResult::Preds(merged) => merged
            .into_iter()
            .map(|(p, _)| VirtualPredicate {
                target,
                kind: VirtualPredicateKind::Ord(p.map(|v| v.low as i64)),
            })
            .collect(),
    }
}

enum BatchCmpResult<T> {
    Full,
    Preds(Vec<(T, PruningCapabilities)>),
}

fn intersect_opt_caps(dst: &mut Option<PruningCapabilities>, caps: PruningCapabilities) {
    *dst = Some(match *dst {
        Some(prev) => prev.intersect(caps),
        None => caps,
    });
}

fn merge_typed_or_batch(
    values: Vec<(TypedPredicate, PruningCapabilities)>,
) -> BatchCmpResult<TypedPredicate> {
    macro_rules! dispatch_ord {
        ($items:expr, $variant:ident, $dom_min:expr, $dom_max:expr, $to:expr, $from:expr) => {{
            let mut lifted = Vec::with_capacity($items.len());
            let mut rest = Vec::new();
            for (pred, caps) in $items {
                if let TypedPredicate::$variant(p) = pred {
                    lifted.push((p.map($to), caps));
                } else {
                    rest.push((pred, caps));
                }
            }
            match merge_ord_batch_i256(lifted, $dom_min, $dom_max, MAX_MERGED_IN_VALUES) {
                BatchCmpResult::Full => BatchCmpResult::Full,
                BatchCmpResult::Preds(merged) => {
                    let mut out: Vec<(TypedPredicate, PruningCapabilities)> = merged
                        .into_iter()
                        .map(|(p, c)| (TypedPredicate::$variant(p.map($from)), c))
                        .collect();
                    out.extend(rest);
                    BatchCmpResult::Preds(out)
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
                    other => rest.push((other, caps)),
                }
            }
            match merge_float_batch(lifted, mode, MAX_MERGED_IN_VALUES) {
                BatchCmpResult::Full => BatchCmpResult::Full,
                BatchCmpResult::Preds(merged) => {
                    let mut out: Vec<(TypedPredicate, PruningCapabilities)> = merged
                        .into_iter()
                        .map(|(p, c)| (TypedPredicate::$variant(p, mode), c))
                        .collect();
                    out.extend(rest);
                    BatchCmpResult::Preds(out)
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
                            rest.push((pred, caps));
                        }
                    }
                    match merge_ord_batch_i256(lifted, Int256::MIN, Int256::MAX, MAX_MERGED_IN_VALUES) {
                        BatchCmpResult::Full => BatchCmpResult::Full,
                        BatchCmpResult::Preds(merged) => {
                            let mut out: Vec<(TypedPredicate, PruningCapabilities)> = merged
                                .into_iter()
                                .map(|(p, c)| (TypedPredicate::Decimal256(p), c))
                                .collect();
                            out.extend(rest);
                            BatchCmpResult::Preds(out)
                        }
                    }
                }
                TypedPredicate::Float16(_, mode) => dispatch_float!(values, Float16, *mode),
                TypedPredicate::Float32(_, mode) => dispatch_float!(values, Float32, *mode),
                TypedPredicate::Float64(_, mode) => dispatch_float!(values, Float64, *mode),
                TypedPredicate::Bytes(_) => merge_bytes_or_batch(values),
            }
        };
    }

    for_each_int_pred!(int_arms)
}

fn merge_bytes_or_batch(
    values: Vec<(TypedPredicate, PruningCapabilities)>,
) -> BatchCmpResult<TypedPredicate> {
    let mut cmp_items = Vec::new();
    let mut ci_items = Vec::new();
    let mut starts_with: Vec<(Bytes, PruningCapabilities)> = Vec::new();
    let mut others: Vec<(BytesPredicate, PruningCapabilities)> = Vec::new();

    for (pred, caps) in values {
        let TypedPredicate::Bytes(bp) = pred else {
            continue;
        };
        match bp {
            BytesPredicate::Cmp(c) => cmp_items.push((c, caps)),
            BytesPredicate::AsciiCaseInsensitive(c) => ci_items.push((c, caps)),
            BytesPredicate::StartsWith(p) => starts_with.push((p, caps)),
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

    let mut out: Vec<(TypedPredicate, PruningCapabilities)> = Vec::new();
    if !cmp_items.is_empty() {
        match merge_bytes_cmp_batch(cmp_items, MAX_MERGED_IN_VALUES) {
            BatchCmpResult::Full => return BatchCmpResult::Full,
            BatchCmpResult::Preds(preds) => {
                out.extend(
                    preds
                        .into_iter()
                        .map(|(p, c)| (TypedPredicate::Bytes(BytesPredicate::Cmp(p)), c)),
                );
            }
        }
    }
    if !ci_items.is_empty() {
        match merge_bytes_cmp_batch(ci_items, MAX_MERGED_IN_VALUES) {
            BatchCmpResult::Full => return BatchCmpResult::Full,
            BatchCmpResult::Preds(preds) => {
                out.extend(preds.into_iter().map(|(p, c)| {
                    (
                        TypedPredicate::Bytes(BytesPredicate::AsciiCaseInsensitive(p)),
                        c,
                    )
                }));
            }
        }
    }
    if !starts_with.is_empty() {
        starts_with.sort_by(|a, b| a.0.as_ref().cmp(b.0.as_ref()));
        let mut kept: Vec<(Bytes, PruningCapabilities)> = Vec::new();
        for (prefix, caps) in starts_with {
            if prefix.is_empty() {
                return BatchCmpResult::Full;
            }
            if let Some((prev, prev_caps)) = kept.last_mut()
                && prefix.starts_with(prev)
            {
                *prev_caps = prev_caps.intersect(caps);
                continue;
            }
            kept.push((prefix, caps));
        }
        out.extend(
            kept.into_iter()
                .map(|(p, c)| (TypedPredicate::Bytes(BytesPredicate::StartsWith(p)), c)),
        );
    }
    out.extend(
        others
            .into_iter()
            .map(|(p, c)| (TypedPredicate::Bytes(p), c)),
    );
    BatchCmpResult::Preds(out)
}

fn push_point_chunks<T, B>(
    points: Vec<T>,
    caps: PruningCapabilities,
    max_in: usize,
    out: &mut Vec<(Comparison<T, B>, PruningCapabilities)>,
) {
    if points.is_empty() {
        return;
    }
    if points.len() <= max_in {
        if let Some(p) = Comparison::of_set(points, false) {
            out.push((p, caps));
        }
        return;
    }
    let mut iter = points.into_iter();
    loop {
        let chunk: Vec<T> = iter.by_ref().take(max_in).collect();
        if chunk.is_empty() {
            break;
        }
        if let Some(p) = Comparison::of_set(chunk, false) {
            out.push((p, caps));
        }
    }
}

pub(super) fn intersect_sorted_in_place<T>(
    acc: &mut Vec<T>,
    other: &[T],
    cmp: &impl Fn(&T, &T) -> Ordering,
) {
    let mut write = 0usize;
    let mut j = 0usize;
    for read in 0..acc.len() {
        while j < other.len() && cmp(&other[j], &acc[read]) == Ordering::Less {
            j += 1;
        }
        if j < other.len() && cmp(&other[j], &acc[read]) == Ordering::Equal {
            acc.swap(write, read);
            write += 1;
            j += 1;
        }
    }
    acc.truncate(write);
}

pub(super) fn subtract_sorted_in_place<T>(
    acc: &mut Vec<T>,
    sub: &[T],
    cmp: &impl Fn(&T, &T) -> Ordering,
) {
    let mut write = 0usize;
    let mut j = 0usize;
    for read in 0..acc.len() {
        while j < sub.len() && cmp(&sub[j], &acc[read]) == Ordering::Less {
            j += 1;
        }
        if j < sub.len() && cmp(&sub[j], &acc[read]) == Ordering::Equal {
            continue;
        }
        acc.swap(write, read);
        write += 1;
    }
    acc.truncate(write);
}

#[inline(never)]
fn merge_ord_batch_i256(
    items: Vec<(OrdPredicate<Int256>, PruningCapabilities)>,
    dom_min: Int256,
    dom_max: Int256,
    max_in: usize,
) -> BatchCmpResult<OrdPredicate<Int256>> {
    let mut points: Vec<Int256> = Vec::new();
    let mut pts_caps: Option<PruningCapabilities> = None;
    let mut ranges: Vec<(Int256, Int256, PruningCapabilities)> = Vec::new();
    let mut negated: Option<(Vec<Int256>, PruningCapabilities)> = None;

    for (pred, caps) in items {
        match pred {
            OrdPredicate::Eq(v) => {
                intersect_opt_caps(&mut pts_caps, caps);
                points.push(v);
            }
            OrdPredicate::In(set) => {
                intersect_opt_caps(&mut pts_caps, caps);
                points.extend(set);
            }
            OrdPredicate::Range { lower, upper } => {
                ranges.push((lower.unwrap_or(dom_min), upper.unwrap_or(dom_max), caps));
            }
            OrdPredicate::NotEq(v) => match &mut negated {
                None => negated = Some((vec![v], caps)),
                Some((excl, neg_caps)) => {
                    *neg_caps = neg_caps.intersect(caps);
                    intersect_sorted_in_place(excl, std::slice::from_ref(&v), &Int256::cmp);
                    if excl.is_empty() {
                        return BatchCmpResult::Full;
                    }
                }
            },
            OrdPredicate::NotIn(set) => match &mut negated {
                None => negated = Some((set, caps)),
                Some((excl, neg_caps)) => {
                    *neg_caps = neg_caps.intersect(caps);
                    intersect_sorted_in_place(excl, &set, &Int256::cmp);
                    if excl.is_empty() {
                        return BatchCmpResult::Full;
                    }
                }
            },
        }
    }

    if ranges.len() > 1 {
        ranges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut merged_ranges: Vec<(Int256, Int256, PruningCapabilities)> =
            Vec::with_capacity(ranges.len());
        for (lo, hi, caps) in ranges {
            if let Some((cur_lo, cur_hi, cur_caps)) = merged_ranges.last_mut()
                && (*cur_hi >= lo || cur_hi.checked_next() == Some(lo))
            {
                if hi > *cur_hi {
                    *cur_hi = hi;
                }
                *cur_caps = cur_caps.intersect(caps);
                if *cur_lo <= dom_min && *cur_hi >= dom_max {
                    return BatchCmpResult::Full;
                }
                continue;
            }
            if lo <= dom_min && hi >= dom_max {
                return BatchCmpResult::Full;
            }
            merged_ranges.push((lo, hi, caps));
        }
        ranges = merged_ranges;
    } else if let Some(&(lo, hi, _)) = ranges.first()
        && lo <= dom_min
        && hi >= dom_max
    {
        return BatchCmpResult::Full;
    }

    if !points.is_empty() {
        points.sort_unstable();
        points.dedup();
        if is_full_discrete_set(&points, dom_min, dom_max) {
            return BatchCmpResult::Full;
        }
    }

    if let Some((mut excl, mut neg_caps)) = negated {
        if let Some(pc) = pts_caps {
            neg_caps = neg_caps.intersect(pc);
        }
        for &(_, _, rc) in &ranges {
            neg_caps = neg_caps.intersect(rc);
        }
        if !points.is_empty() {
            subtract_sorted_in_place(&mut excl, &points, &Int256::cmp);
        }
        if !ranges.is_empty() && !excl.is_empty() {
            let mut r = 0usize;
            excl.retain(|&v| {
                while r < ranges.len() && ranges[r].1 < v {
                    r += 1;
                }
                !(r < ranges.len() && v >= ranges[r].0 && v <= ranges[r].1)
            });
        }
        return match OrdPredicate::of_set(excl, true) {
            None => BatchCmpResult::Full,
            Some(p) => BatchCmpResult::Preds(vec![(p, neg_caps)]),
        };
    }

    let mut out: Vec<(OrdPredicate<Int256>, PruningCapabilities)> = Vec::new();
    if !points.is_empty() && !ranges.is_empty() {
        let p_caps = pts_caps.expect("non-empty points have caps");
        // Single two-pointer sweep merging sorted points and sorted disjoint
        // ranges into contiguous runs; runs containing a range become a merged
        // Range, while pure point runs stay in `remaining_points`.
        let mut pi = 0usize;
        let mut ri = 0usize;
        let mut remaining_points: Vec<Int256> = Vec::new();
        let mut final_ranges: Vec<(Int256, Int256, PruningCapabilities)> = Vec::new();

        let mut run_active = false;
        let mut run_lo = dom_min;
        let mut run_hi = dom_min;
        let mut run_has_range = false;
        let mut run_caps = p_caps;
        let mut run_pts: Vec<Int256> = Vec::new();

        let flush_run = |run_lo: Int256,
                         run_hi: Int256,
                         run_has_range: bool,
                         run_caps: PruningCapabilities,
                         run_pts: &mut Vec<Int256>,
                         remaining_points: &mut Vec<Int256>,
                         final_ranges: &mut Vec<(Int256, Int256, PruningCapabilities)>|
         -> bool {
            if run_has_range {
                run_pts.clear();
                if run_lo <= dom_min && run_hi >= dom_max {
                    return true;
                }
                final_ranges.push((run_lo, run_hi, run_caps));
            } else {
                remaining_points.append(run_pts);
            }
            false
        };

        while pi < points.len() || ri < ranges.len() {
            let take_point = match (points.get(pi), ranges.get(ri)) {
                (Some(&p), Some(&(rlo, _, _))) => p < rlo,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => unreachable!(),
            };
            let (n_lo, n_hi, is_range, n_caps) = if take_point {
                let p = points[pi];
                pi += 1;
                (p, p, false, p_caps)
            } else {
                let (lo, hi, rc) = ranges[ri];
                ri += 1;
                (lo, hi, true, rc)
            };

            if run_active && (run_hi >= n_lo || run_hi.checked_next() == Some(n_lo)) {
                if n_hi > run_hi {
                    run_hi = n_hi;
                }
                if is_range {
                    if !run_has_range {
                        run_has_range = true;
                        run_caps = run_caps.intersect(n_caps);
                        run_pts.clear();
                    } else {
                        run_caps = run_caps.intersect(n_caps);
                    }
                } else if run_has_range {
                    run_caps = run_caps.intersect(p_caps);
                } else {
                    run_pts.push(n_lo);
                }
            } else {
                if run_active
                    && flush_run(
                        run_lo,
                        run_hi,
                        run_has_range,
                        run_caps,
                        &mut run_pts,
                        &mut remaining_points,
                        &mut final_ranges,
                    )
                {
                    return BatchCmpResult::Full;
                }
                run_active = true;
                run_lo = n_lo;
                run_hi = n_hi;
                run_has_range = is_range;
                run_caps = n_caps;
                run_pts.clear();
                if !is_range {
                    run_pts.push(n_lo);
                }
            }
        }
        if run_active
            && flush_run(
                run_lo,
                run_hi,
                run_has_range,
                run_caps,
                &mut run_pts,
                &mut remaining_points,
                &mut final_ranges,
            )
        {
            return BatchCmpResult::Full;
        }
        ranges = final_ranges;
        points = remaining_points;
    }

    for (lo, hi, caps) in ranges {
        if lo <= dom_min && hi >= dom_max {
            return BatchCmpResult::Full;
        }
        let pred = if lo == hi {
            OrdPredicate::Eq(lo)
        } else {
            OrdPredicate::Range {
                lower: (lo > dom_min).then_some(lo),
                upper: (hi < dom_max).then_some(hi),
            }
        };
        out.push((pred, caps));
    }
    if let Some(p_caps) = pts_caps {
        push_point_chunks(points, p_caps, max_in, &mut out);
    }
    BatchCmpResult::Preds(out)
}

fn cmp_lower_bound<T>(
    a: Option<&(T, bool)>,
    b: Option<&(T, bool)>,
    cmp: &impl Fn(&T, &T) -> Ordering,
) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some((xa, ia)), Some((xb, ib))) => cmp(xa, xb).then_with(|| ib.cmp(ia)),
    }
}

type BoundCmpPred<T> = Comparison<T, (T, bool)>;
type CmpRangeEntry<T> = (Option<(T, bool)>, Option<(T, bool)>, PruningCapabilities);

fn sweep_cmp_ranges<T: Clone>(
    ranges: &mut Vec<CmpRangeEntry<T>>,
    cmp: &impl Fn(&T, &T) -> Ordering,
) {
    if ranges.len() <= 1 {
        return;
    }
    let mut merged: Vec<CmpRangeEntry<T>> = Vec::with_capacity(ranges.len());
    for (lo, hi, caps) in ranges.drain(..) {
        if let Some((cur_lo, cur_hi, cur_caps)) = merged.last_mut()
            && ranges_touch_or_overlap(
                cur_lo.as_ref(),
                cur_hi.as_ref(),
                lo.as_ref(),
                hi.as_ref(),
                cmp,
            )
        {
            *cur_lo = looser_bound(cur_lo.as_ref(), lo.as_ref(), Ordering::Less, cmp);
            *cur_hi = looser_bound(cur_hi.as_ref(), hi.as_ref(), Ordering::Greater, cmp);
            *cur_caps = cur_caps.intersect(caps);
            continue;
        }
        merged.push((lo, hi, caps));
    }
    *ranges = merged;
}

#[inline(never)]
fn merge_cmp_batch<T: Clone>(
    items: Vec<(BoundCmpPred<T>, PruningCapabilities)>,
    cmp: impl Fn(&T, &T) -> Ordering,
    fold_unbounded_to_full: bool,
    max_in: usize,
) -> BatchCmpResult<BoundCmpPred<T>> {
    let mut points: Vec<T> = Vec::new();
    let mut pts_caps: Option<PruningCapabilities> = None;
    let mut ranges: Vec<CmpRangeEntry<T>> = Vec::new();
    let mut negated: Option<(Vec<T>, PruningCapabilities)> = None;

    for (pred, caps) in items {
        match pred {
            Comparison::Eq(v) => {
                intersect_opt_caps(&mut pts_caps, caps);
                points.push(v);
            }
            Comparison::In(set) => {
                intersect_opt_caps(&mut pts_caps, caps);
                points.extend(set);
            }
            Comparison::Range { lower, upper } => {
                ranges.push((lower, upper, caps));
            }
            Comparison::NotEq(v) => match &mut negated {
                None => negated = Some((vec![v], caps)),
                Some((excl, neg_caps)) => {
                    *neg_caps = neg_caps.intersect(caps);
                    intersect_sorted_in_place(excl, std::slice::from_ref(&v), &cmp);
                    if excl.is_empty() {
                        return BatchCmpResult::Full;
                    }
                }
            },
            Comparison::NotIn(set) => match &mut negated {
                None => negated = Some((set, caps)),
                Some((excl, neg_caps)) => {
                    *neg_caps = neg_caps.intersect(caps);
                    intersect_sorted_in_place(excl, &set, &cmp);
                    if excl.is_empty() {
                        return BatchCmpResult::Full;
                    }
                }
            },
        }
    }

    if ranges.len() > 1 {
        ranges.sort_by(|a, b| cmp_lower_bound(a.0.as_ref(), b.0.as_ref(), &cmp));
        sweep_cmp_ranges(&mut ranges, &cmp);
    }
    if fold_unbounded_to_full
        && ranges
            .iter()
            .any(|(lo, hi, _)| lo.is_none() && hi.is_none())
    {
        return BatchCmpResult::Full;
    }

    if !points.is_empty() {
        points.sort_by(&cmp);
        points.dedup_by(|a, b| cmp(a, b).is_eq());
    }

    if let Some((mut excl, mut neg_caps)) = negated {
        if let Some(pc) = pts_caps {
            neg_caps = neg_caps.intersect(pc);
        }
        for (_, _, rc) in &ranges {
            neg_caps = neg_caps.intersect(*rc);
        }
        if !points.is_empty() {
            subtract_sorted_in_place(&mut excl, &points, &cmp);
        }
        if !ranges.is_empty() && !excl.is_empty() {
            let mut r = 0usize;
            excl.retain(|v| {
                while r < ranges.len()
                    && let Some((u, u_inc)) = &ranges[r].1
                    && match cmp(u, v) {
                        Ordering::Less => true,
                        Ordering::Equal => !*u_inc,
                        Ordering::Greater => false,
                    }
                {
                    r += 1;
                }
                !(r < ranges.len()
                    && Comparison::matches_range_by(
                        ranges[r].0.as_ref(),
                        ranges[r].1.as_ref(),
                        v,
                        &cmp,
                    ))
            });
        }
        return match Comparison::of_set(excl, true) {
            None => BatchCmpResult::Full,
            Some(p) => BatchCmpResult::Preds(vec![(p, neg_caps)]),
        };
    }

    if !points.is_empty() && !ranges.is_empty() {
        let p_caps = pts_caps.expect("non-empty points have caps");
        let mut r = 0usize;
        let mut upgraded = false;
        let mut remaining = Vec::new();
        for x in points {
            while r < ranges.len()
                && let Some((u, _)) = &ranges[r].1
                && cmp(u, &x) == Ordering::Less
            {
                r += 1;
            }
            if r < ranges.len() {
                if Comparison::matches_range_by(
                    ranges[r].0.as_ref(),
                    ranges[r].1.as_ref(),
                    &x,
                    &cmp,
                ) {
                    ranges[r].2 = ranges[r].2.intersect(p_caps);
                    continue;
                }
                if let Some((u, false)) = &ranges[r].1
                    && cmp(&x, u).is_eq()
                {
                    ranges[r].1 = Some((u.clone(), true));
                    ranges[r].2 = ranges[r].2.intersect(p_caps);
                    upgraded = true;
                    continue;
                }
                if let Some((l, false)) = &ranges[r].0
                    && cmp(&x, l).is_eq()
                {
                    ranges[r].0 = Some((l.clone(), true));
                    ranges[r].2 = ranges[r].2.intersect(p_caps);
                    upgraded = true;
                    continue;
                }
            }
            remaining.push(x);
        }
        points = remaining;
        if upgraded {
            sweep_cmp_ranges(&mut ranges, &cmp);
            if fold_unbounded_to_full
                && ranges
                    .iter()
                    .any(|(lo, hi, _)| lo.is_none() && hi.is_none())
            {
                return BatchCmpResult::Full;
            }
        }
    }

    let mut out: Vec<(BoundCmpPred<T>, PruningCapabilities)> = Vec::with_capacity(ranges.len() + 1);
    for (lower, upper, caps) in ranges {
        out.push((Comparison::Range { lower, upper }, caps));
    }
    if let Some(p_caps) = pts_caps {
        push_point_chunks(points, p_caps, max_in, &mut out);
    }
    BatchCmpResult::Preds(out)
}

#[inline(never)]
fn merge_float_batch<F: FloatValue>(
    items: Vec<(FloatPredicate<F>, PruningCapabilities)>,
    mode: FloatOrder,
    max_in: usize,
) -> BatchCmpResult<FloatPredicate<F>> {
    let fold_unbounded_to_full = mode != FloatOrder::Ieee;
    match merge_cmp_batch(
        items,
        |x, y| x.cmp_mode(*y, mode),
        fold_unbounded_to_full,
        max_in,
    ) {
        BatchCmpResult::Full => BatchCmpResult::Full,
        BatchCmpResult::Preds(preds) => {
            let mut out = Vec::with_capacity(preds.len());
            for (pred, caps) in preds {
                match pred {
                    FloatPredicate::Range { lower, upper } => {
                        let (lower, upper) = strip_extreme_float_bounds(lower, upper, mode);
                        match finalize_float_range(lower, upper, mode) {
                            FloatRangeFold::Empty => {
                                unreachable!("union of non-empty ranges is non-empty")
                            }
                            FloatRangeFold::Full => return BatchCmpResult::Full,
                            FloatRangeFold::Pred(p) => out.push((p, caps)),
                        }
                    }
                    other => out.push((other, caps)),
                }
            }
            BatchCmpResult::Preds(out)
        }
    }
}

#[inline(never)]
fn merge_bytes_cmp_batch(
    items: Vec<(BoundCmpPred<Bytes>, PruningCapabilities)>,
    max_in: usize,
) -> BatchCmpResult<BoundCmpPred<Bytes>> {
    match merge_cmp_batch(items, |x, y| x.as_ref().cmp(y.as_ref()), true, max_in) {
        BatchCmpResult::Full => BatchCmpResult::Full,
        BatchCmpResult::Preds(preds) => {
            let mut out = Vec::with_capacity(preds.len());
            for (pred, caps) in preds {
                match canonicalize_bytes_union(UnionMerge::Pred(pred)) {
                    UnionMerge::Full => return BatchCmpResult::Full,
                    UnionMerge::Pred(p) => out.push((p, caps)),
                }
            }
            BatchCmpResult::Preds(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bytes::Bytes;
    use par1_format::geospatial::BoundingBox;
    use par1_format::schema::{SchemaDescriptor, SchemaType};
    use par1_format::types::{LogicalType, PhysicalType, Repetition};
    use par1_ir::pred::{
        Collation, FloatComparison, PredicateSemantics, ScalarValue, ValuePredicate,
    };
    use par1_ir::schema::read::{ReadSchemaOptions, parquet_to_schema};

    use super::*;
    use crate::filter::bind::target::compile_pred_with_semantics;
    use crate::filter::bind::target::resolve_target;
    use crate::filter::col;
    use crate::filter::predicate::CompileContext;
    use crate::filter::truth::TruthSet;
    use crate::pruning::stats::truth_set_stats_pred;
    use crate::pruning::trust::{ResolvedStats, StatValueRef};

    fn make_schema(
        fields: Vec<SchemaType>,
    ) -> (SchemaDescriptor, par1_ir::schema::read::SchemaMapping) {
        let root = SchemaType::group_builder("schema")
            .with_fields(fields)
            .build()
            .unwrap();
        let descr = SchemaDescriptor::new(root);
        let mapping = parquet_to_schema(&descr, None, &ReadSchemaOptions::default(), None).unwrap();
        (descr, mapping)
    }

    fn prim(name: &str, phys: PhysicalType, logical: Option<LogicalType>) -> SchemaType {
        let mut b = SchemaType::primitive_builder(name, phys).with_repetition(Repetition::OPTIONAL);
        if let Some(l) = logical {
            b = b.with_logical_type(l);
        }
        SchemaType::Primitive(Arc::new(b.build().unwrap()))
    }

    #[test]
    fn union_exact_merges_points_nulls_ranges_and_respects_semantics() {
        let (descr, mapping) = make_schema(vec![
            prim("x", PhysicalType::INT32, None),
            prim("s", PhysicalType::BYTE_ARRAY, Some(LogicalType::String)),
            prim("f", PhysicalType::DOUBLE, None),
        ]);
        let ctl = CompileContext {
            parquet_schema: &descr,
            mapping: &mapping,
            virtual_columns: &[],
            utf8_replace: false,
            semantics: PredicateSemantics::new(),
        };
        let tx = resolve_target(&ctl, &col("x")).unwrap();
        let ts = resolve_target(&ctl, &col("s")).unwrap();
        let tf = resolve_target(&ctl, &col("f")).unwrap();
        let sem = PredicateSemantics::new();

        // Eq OR Eq -> In, preserving Bloom caps.
        let eq1 = compile_pred_with_semantics(
            &tx,
            descr.column(0),
            false,
            sem,
            &ValuePredicate::Eq(ScalarValue::Int32(1)),
            false,
        )
        .unwrap();
        let eq2 = compile_pred_with_semantics(
            &tx,
            descr.column(0),
            false,
            sem,
            &ValuePredicate::Eq(ScalarValue::Int32(2)),
            false,
        )
        .unwrap();
        let u12 = eq1.union_exact(&eq2).unwrap();
        assert_eq!(
            u12.kind,
            PhysicalPredicateKind::Value {
                pred: TypedPredicate::Int32(OrdPredicate::In(vec![1, 2])),
                null_allowed: false,
            }
        );
        assert!(u12.caps.bloom);
        assert!(u12.caps.stats_eq);

        // IsNull OR Eq -> Eq with null_allowed = true, preserving caps.
        let is_null = compile_pred_with_semantics(
            &tx,
            descr.column(0),
            false,
            sem,
            &ValuePredicate::IsNull,
            false,
        )
        .unwrap();
        let u_null = is_null.union_exact(&eq1).unwrap();
        assert_eq!(
            u_null.kind,
            PhysicalPredicateKind::Value {
                pred: TypedPredicate::Int32(OrdPredicate::Eq(1)),
                null_allowed: true,
            }
        );
        assert!(u_null.caps.stats_eq);

        // Discrete adjacent ranges: x <= 10 OR x >= 11 -> IsNotNull (full non-null domain).
        let le10 = compile_pred_with_semantics(
            &tx,
            descr.column(0),
            false,
            sem,
            &ValuePredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Int32(10), true)),
            },
            false,
        )
        .unwrap();
        let ge11 = compile_pred_with_semantics(
            &tx,
            descr.column(0),
            false,
            sem,
            &ValuePredicate::Range {
                lower: Some((ScalarValue::Int32(11), true)),
                upper: None,
            },
            false,
        )
        .unwrap();
        assert_eq!(
            le10.union_exact(&ge11).unwrap().kind,
            PhysicalPredicateKind::IsNotNull
        );

        // Disjoint ranges do not merge exactly, but union_bound forms a hull.
        let r1 = compile_pred_with_semantics(
            &tx,
            descr.column(0),
            false,
            sem,
            &ValuePredicate::Range {
                lower: Some((ScalarValue::Int32(10), true)),
                upper: Some((ScalarValue::Int32(20), true)),
            },
            false,
        )
        .unwrap();
        let r2 = compile_pred_with_semantics(
            &tx,
            descr.column(0),
            false,
            sem,
            &ValuePredicate::Range {
                lower: Some((ScalarValue::Int32(30), true)),
                upper: Some((ScalarValue::Int32(40), true)),
            },
            false,
        )
        .unwrap();
        assert!(r1.union_exact(&r2).is_none());
        assert_eq!(
            r1.union_bound(&r2).unwrap().kind,
            PhysicalPredicateKind::Value {
                pred: TypedPredicate::Int32(OrdPredicate::Range {
                    lower: Some(10),
                    upper: Some(40),
                }),
                null_allowed: false,
            }
        );

        // Different string comparison modes must never merge.
        let s_bin = compile_pred_with_semantics(
            &ts,
            descr.column(1),
            false,
            sem.with_collation(Collation::Binary),
            &ValuePredicate::Eq(ScalarValue::from("kr")),
            false,
        )
        .unwrap();
        let s_ci = compile_pred_with_semantics(
            &ts,
            descr.column(1),
            false,
            sem.with_collation(Collation::AsciiCaseInsensitive),
            &ValuePredicate::Eq(ScalarValue::from("JP")),
            false,
        )
        .unwrap();
        assert!(s_bin.union_exact(&s_ci).is_none());

        // IEEE float: x < 1.0 OR x >= 1.0 remains unbounded Range (never Full) because NaN fails.
        let f_lt = compile_pred_with_semantics(
            &tf,
            descr.column(2),
            false,
            sem.with_float_comparison(FloatComparison::Ieee),
            &ValuePredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Float64(1.0), false)),
            },
            false,
        )
        .unwrap();
        let f_ge = compile_pred_with_semantics(
            &tf,
            descr.column(2),
            false,
            sem.with_float_comparison(FloatComparison::Ieee),
            &ValuePredicate::Range {
                lower: Some((ScalarValue::Float64(1.0), true)),
                upper: None,
            },
            false,
        )
        .unwrap();
        assert_eq!(
            f_lt.union_exact(&f_ge).unwrap().kind,
            PhysicalPredicateKind::Value {
                pred: TypedPredicate::Float64(
                    FloatPredicate::Range {
                        lower: None,
                        upper: None,
                    },
                    FloatOrder::Ieee,
                ),
                null_allowed: false,
            }
        );

        // NanGreatest float: x < 1.0 OR x >= 1.0 covers NaN too -> folds to IsNotNull.
        let f_lt_ng = compile_pred_with_semantics(
            &tf,
            descr.column(2),
            false,
            sem.with_float_comparison(FloatComparison::NanGreatest),
            &ValuePredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Float64(1.0), false)),
            },
            false,
        )
        .unwrap();
        let f_ge_ng = compile_pred_with_semantics(
            &tf,
            descr.column(2),
            false,
            sem.with_float_comparison(FloatComparison::NanGreatest),
            &ValuePredicate::Range {
                lower: Some((ScalarValue::Float64(1.0), true)),
                upper: None,
            },
            false,
        )
        .unwrap();
        assert_eq!(
            f_lt_ng.union_exact(&f_ge_ng).unwrap().kind,
            PhysicalPredicateKind::IsNotNull
        );

        // StartsWith longest common prefix in union_bound.
        let sw1 = compile_pred_with_semantics(
            &ts,
            descr.column(1),
            false,
            sem,
            &ValuePredicate::StartsWith(Bytes::from_static(b"order_kr")),
            false,
        )
        .unwrap();
        let sw2 = compile_pred_with_semantics(
            &ts,
            descr.column(1),
            false,
            sem,
            &ValuePredicate::StartsWith(Bytes::from_static(b"order_jp")),
            false,
        )
        .unwrap();
        assert_eq!(
            sw1.union_bound(&sw2).unwrap().kind,
            PhysicalPredicateKind::Value {
                pred: TypedPredicate::Bytes(BytesPredicate::StartsWith(Bytes::from_static(
                    b"order_"
                ))),
                null_allowed: false,
            }
        );

        // Planar bbox union helper.
        let b1 = BoundingBox::new(0.0, 5.0, 1.0, 2.0).with_z_range(0.0, 10.0);
        let b2 = BoundingBox::new(3.0, 8.0, -1.0, 4.0);
        assert_eq!(
            union_planar_bbox(&b1, &b2),
            Some(BoundingBox::new(0.0, 8.0, -1.0, 4.0))
        );
    }

    #[test]
    fn truth_set_stats_pred_distinguishes_false_from_unknown() {
        let (descr, mapping) = make_schema(vec![
            prim("flag", PhysicalType::BOOLEAN, None),
            prim("x", PhysicalType::INT32, None),
            prim("f", PhysicalType::DOUBLE, None),
        ]);
        let ctl = CompileContext {
            parquet_schema: &descr,
            mapping: &mapping,
            virtual_columns: &[],
            utf8_replace: false,
            semantics: PredicateSemantics::new(),
        };
        let tflag = resolve_target(&ctl, &col("flag")).unwrap();
        let tx = resolve_target(&ctl, &col("x")).unwrap();
        let tf = resolve_target(&ctl, &col("f")).unwrap();
        let sem = PredicateSemantics::new();

        let flag_true = compile_pred_with_semantics(
            &tflag,
            descr.column(0),
            false,
            sem,
            &ValuePredicate::Eq(ScalarValue::Bool(true)),
            false,
        )
        .unwrap();

        let all_null = ResolvedStats {
            min: None,
            max: None,
            null_count: Some(10),
            num_values: Some(10),
            all_null: true,
            nan_count: None,
            all_non_null_are_nan: false,
            geo_stats: None,
            converter_min: None,
            converter_max: None,
            min_synthesized: false,
            max_synthesized: false,
        };
        // All-NULL row group: `flag = true` is strictly {U}, so `NOT(flag = true)` is {U}.
        assert_eq!(
            truth_set_stats_pred(&flag_true, false, &all_null),
            TruthSet::UNKNOWN
        );
        assert_eq!(
            truth_set_stats_pred(&flag_true, false, &all_null).not(),
            TruthSet::UNKNOWN
        );

        // All non-null `true` with some nulls: `flag = true` is {T, U} -> NOT is {F, U} (prunable!).
        let true_and_null = ResolvedStats {
            min: Some(StatValueRef::Bool(true)),
            max: Some(StatValueRef::Bool(true)),
            null_count: Some(3),
            all_null: false,
            ..all_null
        };
        assert_eq!(
            truth_set_stats_pred(&flag_true, false, &true_and_null),
            TruthSet::TRUE_OR_UNKNOWN
        );
        assert_eq!(
            truth_set_stats_pred(&flag_true, false, &true_and_null).not(),
            TruthSet::FALSE_OR_UNKNOWN
        );

        // No nulls and all `false`: `flag = true` is {F} -> NOT is {T} (filter skippable!).
        let all_false_no_null = ResolvedStats {
            min: Some(StatValueRef::Bool(false)),
            max: Some(StatValueRef::Bool(false)),
            null_count: Some(0),
            all_null: false,
            ..all_null
        };
        assert_eq!(
            truth_set_stats_pred(&flag_true, false, &all_false_no_null),
            TruthSet::FALSE
        );
        assert_eq!(
            truth_set_stats_pred(&flag_true, false, &all_false_no_null).not(),
            TruthSet::TRUE
        );

        // Two-valued IsNull vs three-valued AlwaysFalse on nullable column.
        let is_null = compile_pred_with_semantics(
            &tx,
            descr.column(1),
            false,
            sem,
            &ValuePredicate::IsNull,
            false,
        )
        .unwrap();
        let mixed_null = ResolvedStats {
            min: Some(StatValueRef::Int32(1)),
            max: Some(StatValueRef::Int32(5)),
            null_count: Some(2),
            all_null: false,
            ..all_null
        };
        assert_eq!(
            truth_set_stats_pred(&is_null, true, &mixed_null),
            TruthSet::TRUE_OR_FALSE
        );

        // IEEE float `f >= 5.0` with min=10.0, max=20.0, no nulls, unknown NaNs -> {T, F} (not {T}!).
        let f_ge5 = compile_pred_with_semantics(
            &tf,
            descr.column(2),
            false,
            sem,
            &ValuePredicate::Range {
                lower: Some((ScalarValue::Float64(5.0), true)),
                upper: None,
            },
            false,
        )
        .unwrap();
        let f_stats_maybe_nan = ResolvedStats {
            min: Some(StatValueRef::Float64(10.0)),
            max: Some(StatValueRef::Float64(20.0)),
            null_count: Some(0),
            all_null: false,
            nan_count: None,
            ..all_null
        };
        assert_eq!(
            truth_set_stats_pred(&f_ge5, false, &f_stats_maybe_nan),
            TruthSet::TRUE_OR_FALSE
        );
        let f_stats_no_nan = ResolvedStats {
            nan_count: Some(0),
            ..f_stats_maybe_nan
        };
        assert_eq!(
            truth_set_stats_pred(&f_ge5, false, &f_stats_no_nan),
            TruthSet::TRUE
        );
    }

    #[test]
    fn union_canonicalization_and_linear_in_range_merge() {
        let (descr, mapping) = make_schema(vec![
            prim("flag", PhysicalType::BOOLEAN, None),
            prim(
                "tiny",
                PhysicalType::INT32,
                Some(LogicalType::Integer(par1_format::types::IntType {
                    bit_width: 8,
                    is_signed: true,
                })),
            ),
            prim("x", PhysicalType::INT32, None),
            prim("f", PhysicalType::DOUBLE, None),
            prim("s", PhysicalType::BYTE_ARRAY, Some(LogicalType::String)),
        ]);
        let ctl = CompileContext {
            parquet_schema: &descr,
            mapping: &mapping,
            virtual_columns: &[],
            utf8_replace: false,
            semantics: PredicateSemantics::new(),
        };
        let tflag = resolve_target(&ctl, &col("flag")).unwrap();
        let ttiny = resolve_target(&ctl, &col("tiny")).unwrap();
        let tx = resolve_target(&ctl, &col("x")).unwrap();
        let tf = resolve_target(&ctl, &col("f")).unwrap();
        let ts = resolve_target(&ctl, &col("s")).unwrap();
        let sem = PredicateSemantics::new();

        // Bool: `flag = false OR flag = true` folds to `IsNotNull` (and with `.or_null()` -> `AlwaysTrue`).
        let b_false = compile_pred_with_semantics(
            &tflag,
            descr.column(0),
            false,
            sem,
            &ValuePredicate::Eq(ScalarValue::Bool(false)),
            false,
        )
        .unwrap();
        let b_true = compile_pred_with_semantics(
            &tflag,
            descr.column(0),
            false,
            sem,
            &ValuePredicate::Eq(ScalarValue::Bool(true)),
            false,
        )
        .unwrap();
        assert_eq!(
            b_false.union_exact(&b_true).unwrap().kind,
            PhysicalPredicateKind::IsNotNull
        );
        let b_true_null = compile_pred_with_semantics(
            &tflag,
            descr.column(0),
            false,
            sem,
            &ValuePredicate::Eq(ScalarValue::Bool(true)),
            true,
        )
        .unwrap();
        assert_eq!(
            b_false.union_exact(&b_true_null).unwrap().kind,
            PhysicalPredicateKind::AlwaysTrue
        );

        // `hull_ord_i256`: `tiny = -128 OR tiny BETWEEN 100 AND 127` has hull `[-128, 127]`,
        // which covers the full i8 domain and strips to `IsNotNull`.
        let t_min = compile_pred_with_semantics(
            &ttiny,
            descr.column(1),
            false,
            sem,
            &ValuePredicate::Eq(ScalarValue::Int32(i32::from(i8::MIN))),
            false,
        )
        .unwrap();
        let t_hi = compile_pred_with_semantics(
            &ttiny,
            descr.column(1),
            false,
            sem,
            &ValuePredicate::Range {
                lower: Some((ScalarValue::Int32(100), true)),
                upper: Some((ScalarValue::Int32(i32::from(i8::MAX)), true)),
            },
            false,
        )
        .unwrap();
        assert_eq!(
            t_min.union_bound(&t_hi).unwrap().kind,
            PhysicalPredicateKind::IsNotNull
        );

        // Linear `In(0..4096) OR Range(>= 4096)` merges into `Range { lower: Some(0), upper: None }`.
        let set: Arc<[ScalarValue]> = (0_i32..4096).map(ScalarValue::Int32).collect();
        let in_4096 = compile_pred_with_semantics(
            &tx,
            descr.column(2),
            false,
            sem,
            &ValuePredicate::In(set),
            false,
        )
        .unwrap();
        let ge_4096 = compile_pred_with_semantics(
            &tx,
            descr.column(2),
            false,
            sem,
            &ValuePredicate::Range {
                lower: Some((ScalarValue::Int32(4096), true)),
                upper: None,
            },
            false,
        )
        .unwrap();
        assert_eq!(
            in_4096.union_exact(&ge_4096).unwrap().kind,
            PhysicalPredicateKind::Value {
                pred: TypedPredicate::Int32(OrdPredicate::Range {
                    lower: Some(0),
                    upper: None,
                }),
                null_allowed: false,
            }
        );

        // Float extreme bounds: `f = -inf OR f > -inf` drops redundant `-inf` lower bound.
        let eq_neg_inf = compile_pred_with_semantics(
            &tf,
            descr.column(3),
            false,
            sem,
            &ValuePredicate::Eq(ScalarValue::Float64(f64::NEG_INFINITY)),
            false,
        )
        .unwrap();
        let gt_neg_inf = compile_pred_with_semantics(
            &tf,
            descr.column(3),
            false,
            sem,
            &ValuePredicate::Range {
                lower: Some((ScalarValue::Float64(f64::NEG_INFINITY), false)),
                upper: None,
            },
            false,
        )
        .unwrap();
        assert_eq!(
            eq_neg_inf.union_exact(&gt_neg_inf).unwrap().kind,
            PhysicalPredicateKind::Value {
                pred: TypedPredicate::Float64(
                    FloatPredicate::Range {
                        lower: None,
                        upper: None,
                    },
                    FloatOrder::Ieee,
                ),
                null_allowed: false,
            }
        );
        let ng_sem = sem.with_float_comparison(FloatComparison::NanGreatest);
        let eq_neg_inf_ng = compile_pred_with_semantics(
            &tf,
            descr.column(3),
            false,
            ng_sem,
            &ValuePredicate::Eq(ScalarValue::Float64(f64::NEG_INFINITY)),
            false,
        )
        .unwrap();
        let gt_neg_inf_ng = compile_pred_with_semantics(
            &tf,
            descr.column(3),
            false,
            ng_sem,
            &ValuePredicate::Range {
                lower: Some((ScalarValue::Float64(f64::NEG_INFINITY), false)),
                upper: None,
            },
            false,
        )
        .unwrap();
        assert_eq!(
            eq_neg_inf_ng.union_exact(&gt_neg_inf_ng).unwrap().kind,
            PhysicalPredicateKind::IsNotNull
        );

        // `widen_points_to_hull`: NanGreatest >100 points spanning [-inf, +inf] widens to
        // `NotEq(CANONICAL_NAN)` and preserves `caps.stats_eq`.
        let mut pts: Vec<ScalarValue> = (0..101).map(|i| ScalarValue::Float64(i as f64)).collect();
        pts[0] = ScalarValue::Float64(f64::NEG_INFINITY);
        pts[100] = ScalarValue::Float64(f64::INFINITY);
        let p_lo = compile_pred_with_semantics(
            &tf,
            descr.column(3),
            false,
            ng_sem,
            &ValuePredicate::In(Arc::from(&pts[..51])),
            false,
        )
        .unwrap();
        let p_hi = compile_pred_with_semantics(
            &tf,
            descr.column(3),
            false,
            ng_sem,
            &ValuePredicate::In(Arc::from(&pts[51..])),
            false,
        )
        .unwrap();
        let bound = p_lo.union_bound(&p_hi).unwrap();
        assert!(
            matches!(
                bound.kind,
                PhysicalPredicateKind::Value {
                    pred: TypedPredicate::Float64(FloatPredicate::NotEq(v), FloatOrder::NanGreatest),
                    ..
                } if v.is_nan()
            ),
            "expected NotEq(NaN), got {:?}",
            bound.kind
        );
        assert!(bound.caps.stats_eq);

        // Bytes: `s = "" OR s > ""` drops lower bound `("", true)` -> `IsNotNull`.
        let eq_empty = compile_pred_with_semantics(
            &ts,
            descr.column(4),
            false,
            sem,
            &ValuePredicate::Eq(ScalarValue::from("")),
            false,
        )
        .unwrap();
        let gt_empty = compile_pred_with_semantics(
            &ts,
            descr.column(4),
            false,
            sem,
            &ValuePredicate::Range {
                lower: Some((ScalarValue::from(""), false)),
                upper: None,
            },
            false,
        )
        .unwrap();
        assert_eq!(
            eq_empty.union_exact(&gt_empty).unwrap().kind,
            PhysicalPredicateKind::IsNotNull
        );
    }
}
