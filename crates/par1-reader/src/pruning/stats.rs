//! Unified 3-value statistics pruning
//! (`NoMatch` / `AllMatch` / `MayMatch`) for row groups and pages.

use std::cmp::Ordering;

use super::geospatial::geospatial_stats_may_match_bbox;
use super::trust::{ResolvedStats, StatValueRef};
use crate::filter::predicate::{
    BytesPredicate, Comparison, FloatOrder, FloatPredicate, FloatValue, OrdPredicate,
    PhysicalPredicate, PhysicalPredicateKind, PruningCapabilities, TypedPredicate,
};
use crate::filter::truth::TruthSet;
use par1_ir::column::Int256;

/// 3-value metadata pruning decision for one predicate on a row group or page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::enum_variant_names,
    reason = "Match suffix keeps NoMatch, AllMatch, and MayMatch self-descriptive at call sites"
)]
pub(crate) enum PruneDecision {
    /// Zero values in the unit can satisfy the predicate.
    NoMatch,
    /// Zero values in the unit can fail the predicate.
    AllMatch,
    /// Values may pass or fail, or statistics are insufficient to prove either.
    MayMatch,
}

/// Checks one compiled predicate against validated row-group or page
/// statistics using 3-value semantics:
/// - 0 passable values -> [`PruneDecision::NoMatch`]
/// - 0 failable values -> [`PruneDecision::AllMatch`]
/// - otherwise -> [`PruneDecision::MayMatch`]
pub(crate) fn prune_stats_pred(
    compiled: &PhysicalPredicate,
    stats: &ResolvedStats<'_>,
) -> PruneDecision {
    match &compiled.kind {
        PhysicalPredicateKind::AlwaysTrue => return PruneDecision::AllMatch,
        PhysicalPredicateKind::AlwaysFalse => return PruneDecision::NoMatch,
        _ => {}
    }

    let has_nulls = stats.null_count != Some(0);
    let null_passes = compiled.passes_null();
    let null_can_pass = has_nulls && null_passes;
    let null_can_fail = has_nulls && !null_passes;

    let (non_null_can_pass, non_null_can_fail) = if stats.all_null {
        (false, false)
    } else {
        classify_non_null(compiled, stats)
    };

    let any_can_pass = null_can_pass || non_null_can_pass;
    let any_can_fail = null_can_fail || non_null_can_fail;

    if !any_can_pass {
        PruneDecision::NoMatch
    } else if !any_can_fail {
        PruneDecision::AllMatch
    } else {
        PruneDecision::MayMatch
    }
}

/// Computes the three-valued [`TruthSet`] upper bound (`{T, F, U}`) for one
/// leaf predicate against validated row-group or page statistics.
///
/// Unlike [`prune_stats_pred`], this distinguishes `FALSE` from `UNKNOWN` so
/// enclosing `NOT`, `AND`, and `OR` nodes propagate exact Kleene bounds.
/// `is_two_valued` must be `true` iff logically NULL rows evaluate to a
/// definite boolean (`IsNull`, `IsNotNull`, or `null_allowed == true`) rather
/// than `UNKNOWN`.
pub(crate) fn truth_set_stats_pred(
    compiled: &PhysicalPredicate,
    is_two_valued: bool,
    stats: &ResolvedStats<'_>,
) -> TruthSet {
    let has_nulls = stats.null_count != Some(0);
    let mut can_be_true = false;
    let mut can_be_false = false;
    let mut can_be_unknown = false;

    if has_nulls {
        if is_two_valued {
            if compiled.passes_null() {
                can_be_true = true;
            } else {
                can_be_false = true;
            }
        } else {
            can_be_unknown = true;
        }
    }

    if !stats.all_null {
        let (non_null_can_pass, non_null_can_fail) = classify_non_null(compiled, stats);
        can_be_true |= non_null_can_pass;
        can_be_false |= non_null_can_fail;
    }

    TruthSet::from_flags(can_be_true, can_be_false, can_be_unknown)
}

/// Returns `true` iff `stats` proves BOTH `min` and `max` are present and lie
/// within the narrow-integer target domain `[lo, hi]`, establishing that the
/// physical `INT32 -> T` narrowing cast is an exact order-preserving bijection
/// across every non-null value in this row group or page.
///
/// Signed narrow targets (`lo < 0`, i.e. `Int8`/`Int16`) require signed
/// `StatValueRef::Int32` bounds; unsigned narrow targets (`lo >= 0`, i.e.
/// `UInt8`/`UInt16`) require unsigned `StatValueRef::UInt32` bounds.
pub(super) fn stats_in_domain(stats: &ResolvedStats<'_>, (lo, hi): (i32, i32)) -> bool {
    match (stats.min, stats.max) {
        (Some(StatValueRef::Int32(mn)), Some(StatValueRef::Int32(mx))) if lo < 0 => {
            mn >= lo && mx <= hi
        }
        (Some(StatValueRef::UInt32(mn)), Some(StatValueRef::UInt32(mx))) if lo >= 0 => {
            mn >= lo as u32 && mx <= hi as u32
        }
        _ => false,
    }
}

/// Evaluates `(non_null_can_pass, non_null_can_fail)` assuming `!stats.all_null`.
fn classify_non_null(compiled: &PhysicalPredicate, stats: &ResolvedStats<'_>) -> (bool, bool) {
    let pred = match &compiled.kind {
        PhysicalPredicateKind::AlwaysTrue | PhysicalPredicateKind::IsNotNull => {
            return (true, false);
        }
        PhysicalPredicateKind::AlwaysFalse | PhysicalPredicateKind::IsNull => return (false, true),
        PhysicalPredicateKind::Value { pred, .. } => pred,
    };
    let caps = compiled.caps;
    if let Some(guard) = caps.domain_guard
        && !stats_in_domain(stats, guard)
    {
        return (true, true);
    }
    fn classify_cmp_pred<'a, T, B>(
        pred: &'a Comparison<T, B>,
        min: Option<BoundVal<'a>>,
        max: Option<BoundVal<'a>>,
        caps: PruningCapabilities,
        point: impl Fn(&'a T) -> BoundVal<'a>,
        bound: impl Fn(&'a B) -> (BoundVal<'a>, bool),
    ) -> (bool, bool) {
        match pred {
            Comparison::Eq(v) | Comparison::NotEq(v) => {
                classify_bounds_eq(point(v), min, max, caps.stats_eq)
            }
            Comparison::Range { lower, upper } => classify_bounds_range(
                lower.as_ref().map(&bound),
                upper.as_ref().map(&bound),
                min,
                max,
                caps.stats_order,
            ),
            Comparison::In(set) | Comparison::NotIn(set) => {
                classify_bounds_in(min, max, caps.stats_eq, set.len(), &|i| point(&set[i]))
            }
        }
    }
    fn ord_int<'a, T: Copy>(
        pred: &OrdPredicate<T>,
        stats: &ResolvedStats<'a>,
        caps: PruningCapabilities,
        get: impl Fn(StatValueRef<'a>) -> Option<Int256>,
        widen: impl Fn(T) -> Int256,
    ) -> (bool, bool) {
        let min = stats.min.and_then(&get).map(BoundVal::Int);
        let max = stats.max.and_then(&get).map(BoundVal::Int);
        let res = classify_cmp_pred(
            pred,
            min,
            max,
            caps,
            |v| BoundVal::Int(widen(*v)),
            |v| (BoundVal::Int(widen(*v)), true),
        );
        if pred.is_negated() { negated(res) } else { res }
    }
    fn classify_float<'a, F: FloatValue>(
        pred: &FloatPredicate<F>,
        mode: FloatOrder,
        stats: &ResolvedStats<'a>,
        caps: PruningCapabilities,
        get: impl Fn(StatValueRef<'a>) -> Option<F>,
    ) -> (bool, bool) {
        let min = stats
            .min
            .and_then(&get)
            .filter(|v| !v.is_nan())
            .map(|v| BoundVal::Float(v.to_f64_lossless()));
        let max = stats
            .max
            .and_then(&get)
            .filter(|v| !v.is_nan())
            .map(|v| BoundVal::Float(v.to_f64_lossless()));
        let all_nans = stats.all_non_null_are_nan;
        let has_nans = all_nans || stats.nan_count != Some(0);
        let combine = |reg: (bool, bool), nan: (bool, bool)| -> (bool, bool) {
            let (f_pass, f_fail) = if all_nans { (false, false) } else { reg };
            let (n_pass, n_fail) = if has_nans { nan } else { (false, false) };
            (f_pass || n_pass, f_fail || n_fail)
        };

        match pred {
            FloatPredicate::Eq(v) | FloatPredicate::NotEq(v) => {
                if !caps.stats_eq {
                    return (true, true);
                }
                let (reg, nan) = if v.is_nan() {
                    let nan = match mode {
                        FloatOrder::Ieee => (false, true),
                        FloatOrder::TotalOrder => (true, true),
                        FloatOrder::NanGreatest => (true, false),
                    };
                    ((false, true), nan)
                } else {
                    let reg =
                        classify_bounds_eq(BoundVal::Float(v.to_f64_lossless()), min, max, true);
                    (reg, (false, true))
                };
                let res = combine(reg, nan);
                if pred.is_negated() { negated(res) } else { res }
            }
            FloatPredicate::In(set) | FloatPredicate::NotIn(set) => {
                if !caps.stats_eq {
                    return (true, true);
                }
                // Non-NaN members form one contiguous sorted subslice in every mode:
                // - Ieee: whole slice
                // - TotalOrder: [-NaN...] [non-NaN...] [+NaN...]
                // - NanGreatest: [non-NaN...] [NaN?]
                let fin_start = set.iter().position(|v| !v.is_nan()).unwrap_or(set.len());
                let fin_end = set
                    .iter()
                    .rposition(|v| !v.is_nan())
                    .map_or(fin_start, |idx| idx + 1);
                let fin_set = &set[fin_start..fin_end];
                let set_has_nan = fin_set.len() < set.len();

                let reg = if fin_set.is_empty() {
                    (false, true)
                } else {
                    classify_bounds_in(min, max, true, fin_set.len(), &|i| {
                        BoundVal::Float(fin_set[i].to_f64_lossless())
                    })
                };
                let nan = if !set_has_nan {
                    (false, true)
                } else {
                    match mode {
                        FloatOrder::Ieee => (false, true),
                        FloatOrder::TotalOrder => (true, true),
                        FloatOrder::NanGreatest => (true, false),
                    }
                };
                let res = combine(reg, nan);
                if pred.is_negated() { negated(res) } else { res }
            }
            FloatPredicate::Range { lower, upper } => {
                if !caps.stats_order {
                    return (true, true);
                }
                let (reg, nan) = classify_float_range(*lower, *upper, mode, min, max);
                combine(reg, nan)
            }
        }
    }
    macro_rules! int_pred {
        ($pred:expr, |$v:ident| $get:expr) => {
            ord_int(
                $pred,
                stats,
                caps,
                |$v| ($get).map(|x| Int256::from_i128(i128::from(x))),
                |x| Int256::from_i128(i128::from(x)),
            )
        };
    }
    match pred {
        TypedPredicate::Bool(p) => int_pred!(p, |v| v.as_bool()),
        TypedPredicate::Int8(p) => int_pred!(p, |v| i8::try_from(v.as_i32()?).ok()),
        TypedPredicate::Int16(p) => int_pred!(p, |v| i16::try_from(v.as_i32()?).ok()),
        TypedPredicate::Int32(p) | TypedPredicate::Date64FromDays(p) => int_pred!(p, |v| {
            v.as_i32()
                .or_else(|| i32::try_from(v.as_decimal()?.to_i128()?).ok())
        }),
        TypedPredicate::Int64(p) => int_pred!(p, |v| {
            v.as_i64()
                .or_else(|| i64::try_from(v.as_decimal()?.to_i128()?).ok())
        }),
        TypedPredicate::UInt8(p) => int_pred!(p, |v| u8::try_from(v.as_u32()?).ok()),
        TypedPredicate::UInt16(p) => int_pred!(p, |v| u16::try_from(v.as_u32()?).ok()),
        TypedPredicate::UInt32(p) => int_pred!(p, |v| v.as_u32()),
        TypedPredicate::UInt64(p) => int_pred!(p, |v| v.as_u64()),
        TypedPredicate::Decimal128(p) => ord_int(
            p,
            stats,
            caps,
            |v| v.as_decimal()?.to_i128().map(Int256::from_i128),
            Int256::from_i128,
        ),
        TypedPredicate::Decimal256(p) => ord_int(
            p,
            stats,
            caps,
            StatValueRef::as_decimal,
            std::convert::identity,
        ),
        TypedPredicate::Float16(p, mode) => {
            classify_float(p, *mode, stats, caps, StatValueRef::as_f16)
        }
        TypedPredicate::Float32(p, mode) => {
            classify_float(p, *mode, stats, caps, StatValueRef::as_f32)
        }
        TypedPredicate::Float64(p, mode) => {
            classify_float(p, *mode, stats, caps, StatValueRef::as_f64)
        }
        TypedPredicate::Bytes(p) => {
            let min = stats
                .min
                .and_then(StatValueRef::as_bytes)
                .map(BoundVal::Bytes);
            let max = stats
                .max
                .and_then(StatValueRef::as_bytes)
                .map(BoundVal::Bytes);
            match p {
                BytesPredicate::Cmp(cmp) => {
                    let res = classify_cmp_pred(
                        cmp,
                        min,
                        max,
                        caps,
                        |v| BoundVal::Bytes(v.as_ref()),
                        |(b, inc)| (BoundVal::Bytes(b.as_ref()), *inc),
                    );
                    if cmp.is_negated() { negated(res) } else { res }
                }
                BytesPredicate::StartsWith(prefix) => {
                    let p = prefix.as_ref();
                    let upper = next_prefix(p);
                    classify_bounds_range(
                        Some((BoundVal::Bytes(p), true)),
                        upper.as_deref().map(|u| (BoundVal::Bytes(u), false)),
                        min,
                        max,
                        caps.stats_order,
                    )
                }
                BytesPredicate::AsciiCaseInsensitive(_)
                | BytesPredicate::EndsWith(_)
                | BytesPredicate::Contains(_)
                | BytesPredicate::NotContains(_)
                | BytesPredicate::Like(_) => (true, true),
                BytesPredicate::BboxIntersects { bbox, kind } => {
                    if !caps.geo_bbox {
                        return (true, true);
                    }
                    let Some(geo) = stats.geo_stats else {
                        return (true, true);
                    };
                    (geospatial_stats_may_match_bbox(geo, bbox, *kind), true)
                }
            }
        }
    }
}

/// `(can_pass, can_fail)` of the negation of a predicate with the given
/// `(can_pass, can_fail)`: `NotEq` of `Eq`, `NotIn` of `In`.
fn negated((can_pass, can_fail): (bool, bool)) -> (bool, bool) {
    (can_fail, can_pass)
}

/// Widened validated non-NaN bound shared across integer, float, and byte
/// statistics evaluation.
#[derive(Clone, Copy)]
enum BoundVal<'a> {
    Int(Int256),
    Float(f64),
    Bytes(&'a [u8]),
}

impl BoundVal<'_> {
    fn cmp(self, other: Self) -> Ordering {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a.cmp(&b),
            // Uses IEEE `partial_cmp` on non-NaN values so `-0.0 == +0.0`
            // holds even under `IEEE_754_TOTAL_ORDER`.
            (Self::Float(a), Self::Float(b)) => a
                .partial_cmp(&b)
                .expect("validated non-NaN float bound and predicate"),
            (Self::Bytes(a), Self::Bytes(b)) => a.cmp(b),
            _ => unreachable!("mismatched BoundVal variants"),
        }
    }
}

/// Classifies a closed key interval `[lo, hi]` against optional range bounds.
fn classify_key_interval<K: Ord + Copy>(
    lo: K,
    hi: K,
    lower: Option<(K, bool)>,
    upper: Option<(K, bool)>,
) -> (bool, bool) {
    debug_assert!(lo <= hi);
    let lo_excluded = match lower {
        Some((l, true)) => hi < l,
        Some((l, false)) => hi <= l,
        None => false,
    };
    let hi_excluded = match upper {
        Some((h, true)) => lo > h,
        Some((h, false)) => lo >= h,
        None => false,
    };
    if lo_excluded || hi_excluded {
        return (false, true);
    }
    let lo_matched = match lower {
        None => true,
        Some((l, true)) => lo >= l,
        Some((l, false)) => lo > l,
    };
    let hi_matched = match upper {
        None => true,
        Some((h, true)) => hi <= h,
        Some((h, false)) => hi < h,
    };
    if lo_matched && hi_matched {
        (true, false)
    } else {
        (true, true)
    }
}

/// Classifies `(regular_outcome, nan_outcome)` for a floating-point `Range`
/// under `mode`, assuming `caps.stats_order == true`.
fn classify_float_range<F: FloatValue>(
    lower: Option<(F, bool)>,
    upper: Option<(F, bool)>,
    mode: FloatOrder,
    min: Option<BoundVal<'_>>,
    max: Option<BoundVal<'_>>,
) -> ((bool, bool), (bool, bool)) {
    match mode {
        FloatOrder::Ieee => {
            let reg = classify_bounds_range(
                lower.map(|(v, inc)| (BoundVal::Float(v.to_f64_lossless()), inc)),
                upper.map(|(v, inc)| (BoundVal::Float(v.to_f64_lossless()), inc)),
                min,
                max,
                true,
            );
            (reg, (false, true))
        }
        FloatOrder::NanGreatest => {
            let nan_passes = FloatPredicate::matches_range_by(
                lower.as_ref(),
                upper.as_ref(),
                &F::CANONICAL_NAN,
                |a, b| a.cmp_mode(*b, FloatOrder::NanGreatest),
            );
            let nan = if nan_passes {
                (true, false)
            } else {
                (false, true)
            };
            let reg = if lower.is_some_and(|(v, _)| v.is_nan()) {
                (false, true)
            } else {
                let fin_lo = lower.map(|(v, inc)| (BoundVal::Float(v.to_f64_lossless()), inc));
                let fin_hi = upper
                    .filter(|(v, _)| !v.is_nan())
                    .map(|(v, inc)| (BoundVal::Float(v.to_f64_lossless()), inc));
                classify_bounds_range(fin_lo, fin_hi, min, max, true)
            };
            (reg, nan)
        }
        FloatOrder::TotalOrder => {
            let lo_k = lower.map(|(v, inc)| (v.to_total_order_key(), inc));
            let hi_k = upper.map(|(v, inc)| (v.to_total_order_key(), inc));
            let (neg_lo, neg_hi) = F::neg_nan_key_bounds();
            let (pos_lo, pos_hi) = F::pos_nan_key_bounds();
            let neg_nan = classify_key_interval(neg_lo, neg_hi, lo_k, hi_k);
            let pos_nan = classify_key_interval(pos_lo, pos_hi, lo_k, hi_k);
            let nan = (neg_nan.0 || pos_nan.0, neg_nan.1 || pos_nan.1);

            let impossible_lo = lower.is_some_and(|(v, inc)| {
                (v.is_nan() && !v.is_sign_negative())
                    || (!inc && v.to_total_order_key() == F::INFINITY.to_total_order_key())
            });
            let impossible_hi = upper.is_some_and(|(v, inc)| {
                (v.is_nan() && v.is_sign_negative())
                    || (!inc && v.to_total_order_key() == F::NEG_INFINITY.to_total_order_key())
            });
            let reg = if impossible_lo || impossible_hi {
                (false, true)
            } else {
                let fin_lo = lower
                    .filter(|(v, _)| !v.is_nan())
                    .map(|(v, inc)| (BoundVal::Float(v.to_f64_lossless()), inc));
                let fin_hi = upper
                    .filter(|(v, _)| !v.is_nan())
                    .map(|(v, inc)| (BoundVal::Float(v.to_f64_lossless()), inc));
                classify_bounds_range(fin_lo, fin_hi, min, max, true)
            };
            (reg, nan)
        }
    }
}

#[inline(never)]
fn classify_bounds_eq(
    v: BoundVal<'_>,
    min: Option<BoundVal<'_>>,
    max: Option<BoundVal<'_>>,
    can_eq: bool,
) -> (bool, bool) {
    if !can_eq {
        (true, true)
    } else if min.is_some_and(|mn| v.cmp(mn).is_lt()) || max.is_some_and(|mx| v.cmp(mx).is_gt()) {
        (false, true)
    } else if min.is_some_and(|mn| mn.cmp(v).is_eq()) && max.is_some_and(|mx| mx.cmp(v).is_eq()) {
        (true, false)
    } else {
        (true, true)
    }
}

#[inline(never)]
fn classify_bounds_range(
    lower: Option<(BoundVal<'_>, bool)>,
    upper: Option<(BoundVal<'_>, bool)>,
    min: Option<BoundVal<'_>>,
    max: Option<BoundVal<'_>>,
    can_order: bool,
) -> (bool, bool) {
    if !can_order {
        return (true, true);
    }
    let lo_excluded = match (lower, max) {
        (Some((lo, true)), Some(mx)) => mx.cmp(lo).is_lt(),
        (Some((lo, false)), Some(mx)) => mx.cmp(lo).is_le(),
        _ => false,
    };
    let hi_excluded = match (upper, min) {
        (Some((hi, true)), Some(mn)) => mn.cmp(hi).is_gt(),
        (Some((hi, false)), Some(mn)) => mn.cmp(hi).is_ge(),
        _ => false,
    };
    if lo_excluded || hi_excluded {
        return (false, true);
    }
    let lo_matched = match (lower, min) {
        (None, _) => true,
        (Some((lo, true)), Some(mn)) => mn.cmp(lo).is_ge(),
        (Some((lo, false)), Some(mn)) => mn.cmp(lo).is_gt(),
        (Some(_), None) => false,
    };
    let hi_matched = match (upper, max) {
        (None, _) => true,
        (Some((hi, true)), Some(mx)) => mx.cmp(hi).is_le(),
        (Some((hi, false)), Some(mx)) => mx.cmp(hi).is_lt(),
        (Some(_), None) => false,
    };
    if lo_matched && hi_matched {
        (true, false)
    } else {
        (true, true)
    }
}

#[inline(never)]
fn classify_bounds_in<'a>(
    min: Option<BoundVal<'_>>,
    max: Option<BoundVal<'_>>,
    can_eq: bool,
    len: usize,
    at: &(dyn Fn(usize) -> BoundVal<'a> + '_),
) -> (bool, bool) {
    if !can_eq {
        return (true, true);
    }
    let first = match min {
        None => 0,
        Some(mn) => {
            let (mut lo, mut hi) = (0usize, len);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if at(mid).cmp(mn).is_lt() {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        }
    };
    let any_in_bounds = first < len && max.is_none_or(|mx| at(first).cmp(mx).is_le());
    if !any_in_bounds {
        (false, true)
    } else if let (Some(mn), Some(mx)) = (min, max)
        && mn.cmp(mx).is_eq()
        && at(first).cmp(mn).is_eq()
    {
        (true, false)
    } else {
        (true, true)
    }
}

/// Returns the smallest byte slice strictly greater than every slice starting
/// with `prefix`, or `None` if every byte in `prefix` is `0xFF`.
pub(crate) fn next_prefix(prefix: &[u8]) -> Option<Vec<u8>> {
    let pos = prefix.iter().rposition(|&b| b < 0xFF)?;
    let mut next = prefix[..=pos].to_vec();
    next[pos] += 1;
    Some(next)
}
