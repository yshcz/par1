//! Unified 3-value statistics pruning
//! (`AllExcluded` / `AllMatched` / `Partial`) for row groups and pages.

use std::cmp::Ordering;

use super::StatisticsTrustPolicy;
use super::geospatial::geospatial_stats_may_match_bbox;
use super::trust::{ResolvedStats, StatValueRef, resolve_row_group_stats};
use crate::file::footer::RowGroupChunkCache;
use crate::filter::compile::{
    BytesPred, CmpPred, CompiledPred, CompiledPredKind, FilterPlan, FilterProg, FloatPred, OrdPred,
    PruneCaps, TypedPred,
};
use par1_format::errors::Result;
use par1_format::metadata::FooterView;
use par1_ir::column::Int256;

/// 3-value metadata pruning outcome for one predicate on a row group or page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PruningResult {
    /// Zero values in the unit can satisfy the predicate.
    AllExcluded,
    /// Zero values in the unit can fail the predicate.
    AllMatched,
    /// Values may pass or fail, or statistics are insufficient to prove either.
    Partial,
}

/// Overall statistics-pruning outcome for one row group across all active
/// filters of a read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowGroupStatsOutcome {
    /// At least one static filter proved no row in the row group can pass.
    Excluded,
    /// A dynamic filter snapshot proved no row in the row group can pass.
    DynamicExcluded,
    /// Every active filter is statically proven `AllMatched` with no opaque or
    /// dynamic filters; row-level filter execution can be skipped.
    AllMatched,
    /// Row group survives statistics pruning and needs further filtering.
    Partial,
}

/// Detailed row-group statistics pruning result, recording which individual
/// static filters were proven `AllMatched` so they can be skipped for this row
/// group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RowGroupStatsPrune {
    /// Overall row-group outcome.
    pub(crate) outcome: RowGroupStatsOutcome,
    /// Indexed by [`FilterProg::id`]: `true` iff that static filter was
    /// proven `AllMatched` on this row group.
    pub(crate) matched_filters: Vec<bool>,
}

/// Checks one compiled predicate against validated row-group or page
/// statistics using 3-value semantics:
/// - 0 passable values -> [`PruningResult::AllExcluded`]
/// - 0 failable values -> [`PruningResult::AllMatched`]
/// - otherwise -> [`PruningResult::Partial`]
pub(crate) fn prune_stats_pred(
    compiled: &CompiledPred,
    stats: &ResolvedStats<'_>,
) -> PruningResult {
    match &compiled.kind {
        CompiledPredKind::AlwaysTrue => return PruningResult::AllMatched,
        CompiledPredKind::AlwaysFalse => return PruningResult::AllExcluded,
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
        PruningResult::AllExcluded
    } else if !any_can_fail {
        PruningResult::AllMatched
    } else {
        PruningResult::Partial
    }
}

/// Prunes `row_group` against footer statistics for every filter in `plan`.
#[cfg(test)]
pub(crate) fn prune_row_group(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    plan: &FilterPlan,
    policy: StatisticsTrustPolicy,
) -> Result<RowGroupStatsPrune> {
    prune_row_group_with_matched(footer, row_group, rg_chunks, plan, policy, &[])
}

/// Prunes `row_group` against footer statistics for every filter in `plan`,
/// honoring `pre_matched` flags already proven by zero-I/O virtual pruning.
pub(crate) fn prune_row_group_with_matched(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    plan: &FilterPlan,
    policy: StatisticsTrustPolicy,
    pre_matched: &[bool],
) -> Result<RowGroupStatsPrune> {
    let filter_count = plan.filters().len();
    let mut matched_filters = vec![false; filter_count];

    if plan.is_statically_false() {
        return Ok(RowGroupStatsPrune {
            outcome: RowGroupStatsOutcome::Excluded,
            matched_filters,
        });
    }

    let file_meta = footer.properties();
    let schema = footer.schema();
    let num_cols = footer.row_group(row_group).num_columns();

    // Check merged same-leaf static predicates first so conjunctions like
    // `IsNull AND Eq(7, true)` or `x >= 10 AND x <= 20` can exclude the row group.
    for merged in plan.pruning_preds() {
        let leaf = merged.target.leaf;
        if leaf >= num_cols {
            continue;
        }
        let chunk = rg_chunks.get_or_decode(footer, row_group, leaf)?;
        let descr = schema.column(leaf);
        let resolved = resolve_row_group_stats(file_meta, leaf, descr, &chunk, policy);
        if prune_stats_pred(merged, &resolved) == PruningResult::AllExcluded {
            return Ok(RowGroupStatsPrune {
                outcome: RowGroupStatsOutcome::Excluded,
                matched_filters,
            });
        }
    }

    let mut all_matched = true;
    for filter in plan.filters() {
        match filter {
            FilterProg::Pred { id, pred } => {
                let leaf = pred.target.leaf;
                if leaf >= num_cols {
                    all_matched = false;
                    continue;
                }
                let chunk = rg_chunks.get_or_decode(footer, row_group, leaf)?;
                let descr = schema.column(leaf);
                let resolved = resolve_row_group_stats(file_meta, leaf, descr, &chunk, policy);
                match prune_stats_pred(pred, &resolved) {
                    PruningResult::AllExcluded => {
                        return Ok(RowGroupStatsPrune {
                            outcome: RowGroupStatsOutcome::Excluded,
                            matched_filters,
                        });
                    }
                    PruningResult::AllMatched => {
                        matched_filters[*id] = true;
                    }
                    PruningResult::Partial => {
                        all_matched = false;
                    }
                }
            }
            FilterProg::Dynamic { target, .. } => {
                // Dynamic filters may tighten later, so they never allow
                // proving RG-wide `AllMatched`; a snapshot that proves
                // `AllExcluded` is sound because dynamic bounds only tighten.
                all_matched = false;
                if let Some(compiled) = filter.dynamic_snapshot()
                    && target.leaf < num_cols
                {
                    let chunk = rg_chunks.get_or_decode(footer, row_group, target.leaf)?;
                    let descr = schema.column(target.leaf);
                    let resolved =
                        resolve_row_group_stats(file_meta, target.leaf, descr, &chunk, policy);
                    if prune_stats_pred(&compiled, &resolved) == PruningResult::AllExcluded {
                        return Ok(RowGroupStatsPrune {
                            outcome: RowGroupStatsOutcome::DynamicExcluded,
                            matched_filters,
                        });
                    }
                }
            }
            FilterProg::VirtualPred { id, .. } => {
                if pre_matched.get(*id).copied().unwrap_or(false) {
                    matched_filters[*id] = true;
                } else {
                    all_matched = false;
                }
            }
            FilterProg::VirtualDynamic { .. }
            | FilterProg::VirtualColumn { .. }
            | FilterProg::Column { .. }
            | FilterProg::Batch { .. } => {
                all_matched = false;
            }
        }
    }

    let outcome = if all_matched {
        RowGroupStatsOutcome::AllMatched
    } else {
        RowGroupStatsOutcome::Partial
    };

    Ok(RowGroupStatsPrune {
        outcome,
        matched_filters,
    })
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
fn classify_non_null(compiled: &CompiledPred, stats: &ResolvedStats<'_>) -> (bool, bool) {
    let pred = match &compiled.kind {
        CompiledPredKind::AlwaysTrue | CompiledPredKind::IsNotNull => return (true, false),
        CompiledPredKind::AlwaysFalse | CompiledPredKind::IsNull => return (false, true),
        CompiledPredKind::Value { pred, .. } => pred,
    };
    let caps = compiled.caps;
    if let Some(guard) = caps.domain_guard
        && !stats_in_domain(stats, guard)
    {
        return (true, true);
    }
    fn classify_cmp_pred<'a, T, B>(
        pred: &'a CmpPred<T, B>,
        min: Option<BoundVal<'a>>,
        max: Option<BoundVal<'a>>,
        caps: PruneCaps,
        point: impl Fn(&'a T) -> BoundVal<'a>,
        bound: impl Fn(&'a B) -> (BoundVal<'a>, bool),
    ) -> (bool, bool) {
        match pred {
            CmpPred::Eq(v) | CmpPred::NotEq(v) => {
                classify_bounds_eq(point(v), min, max, caps.stats_eq)
            }
            CmpPred::Range { lower, upper } => classify_bounds_range(
                lower.as_ref().map(&bound),
                upper.as_ref().map(&bound),
                min,
                max,
                caps.stats_order,
            ),
            CmpPred::In(set) | CmpPred::NotIn(set) => {
                classify_bounds_in(min, max, caps.stats_eq, set.len(), &|i| point(&set[i]))
            }
        }
    }
    fn ord_int<'a, T: Copy>(
        pred: &OrdPred<T>,
        stats: &ResolvedStats<'a>,
        caps: PruneCaps,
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
    fn float_f64<'a, T: Copy>(
        pred: &FloatPred<T>,
        stats: &ResolvedStats<'a>,
        caps: PruneCaps,
        get: impl Fn(StatValueRef<'a>) -> Option<f64>,
        widen: impl Fn(T) -> f64,
    ) -> (bool, bool) {
        let min = stats
            .min
            .and_then(&get)
            .filter(|v| !v.is_nan())
            .map(BoundVal::Float);
        let max = stats
            .max
            .and_then(&get)
            .filter(|v| !v.is_nan())
            .map(BoundVal::Float);
        let has_nans = stats.nan_count != Some(0);
        let all_nans = stats.all_non_null_are_nan;
        let base = if all_nans {
            (false, false)
        } else {
            classify_cmp_pred(
                pred,
                min,
                max,
                caps,
                |v| BoundVal::Float(widen(*v)),
                |&(v, inc)| (BoundVal::Float(widen(v)), inc),
            )
        };
        let res = with_nan(has_nans, all_nans, base);
        if pred.is_negated() { negated(res) } else { res }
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
        TypedPred::Bool(p) => int_pred!(p, |v| v.as_bool()),
        TypedPred::Int8(p) => int_pred!(p, |v| i8::try_from(v.as_i32()?).ok()),
        TypedPred::Int16(p) => int_pred!(p, |v| i16::try_from(v.as_i32()?).ok()),
        TypedPred::Int32(p) | TypedPred::Date64FromDays(p) => int_pred!(p, |v| {
            v.as_i32()
                .or_else(|| i32::try_from(v.as_decimal()?.to_i128()?).ok())
        }),
        TypedPred::Int64(p) => int_pred!(p, |v| {
            v.as_i64()
                .or_else(|| i64::try_from(v.as_decimal()?.to_i128()?).ok())
        }),
        TypedPred::UInt8(p) => int_pred!(p, |v| u8::try_from(v.as_u32()?).ok()),
        TypedPred::UInt16(p) => int_pred!(p, |v| u16::try_from(v.as_u32()?).ok()),
        TypedPred::UInt32(p) => int_pred!(p, |v| v.as_u32()),
        TypedPred::UInt64(p) => int_pred!(p, |v| v.as_u64()),
        TypedPred::Decimal128(p) => ord_int(
            p,
            stats,
            caps,
            |v| v.as_decimal()?.to_i128().map(Int256::from_i128),
            Int256::from_i128,
        ),
        TypedPred::Decimal256(p) => ord_int(
            p,
            stats,
            caps,
            StatValueRef::as_decimal,
            std::convert::identity,
        ),
        TypedPred::Float16(p, mode) => {
            if p.is_ieee_equivalent(*mode) {
                float_f64(
                    p,
                    stats,
                    caps,
                    |v| v.as_f16().map(par1_format::F16::to_f64),
                    par1_format::F16::to_f64,
                )
            } else {
                (true, true)
            }
        }
        TypedPred::Float32(p, mode) => {
            if p.is_ieee_equivalent(*mode) {
                float_f64(p, stats, caps, |v| v.as_f32().map(f64::from), f64::from)
            } else {
                (true, true)
            }
        }
        TypedPred::Float64(p, mode) => {
            if p.is_ieee_equivalent(*mode) {
                float_f64(p, stats, caps, StatValueRef::as_f64, std::convert::identity)
            } else {
                (true, true)
            }
        }
        TypedPred::Bytes(p) => {
            let min = stats
                .min
                .and_then(StatValueRef::as_bytes)
                .map(BoundVal::Bytes);
            let max = stats
                .max
                .and_then(StatValueRef::as_bytes)
                .map(BoundVal::Bytes);
            match p {
                BytesPred::Cmp(cmp) => {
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
                BytesPred::StartsWith(prefix) => {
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
                BytesPred::AsciiCaseInsensitive(_)
                | BytesPred::EndsWith(_)
                | BytesPred::Contains(_)
                | BytesPred::NotContains(_)
                | BytesPred::Like(_) => (true, true),
                BytesPred::BboxIntersects { bbox, kind } => {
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

/// Incorporates possible or universal `NaN` values into a positive float
/// comparison outcome `(reg_pass, reg_fail)` before any `NotEq`/`NotIn`
/// negation.
fn with_nan(has_nans: bool, all_nans: bool, res: (bool, bool)) -> (bool, bool) {
    let (reg_pass, reg_fail) = if all_nans { (false, false) } else { res };
    (reg_pass, has_nans || reg_fail)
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
