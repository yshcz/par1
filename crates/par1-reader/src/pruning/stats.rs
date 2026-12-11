//! Unified 3-value statistics pruning
//! (`AllExcluded` / `AllMatched` / `Partial`) for row groups and pages.

use bytes::Bytes;
use par1_format::metadata::{FileMetaData, RowGroupMetaData};

use super::StatisticsTrustPolicy;
use super::trust::{ResolvedStats, StatValueRef, resolve_row_group_stats};
use crate::filter::compile::{
    BytesPred, CompiledPred, FilterPlan, FilterProg, FloatPred, OrdPred, PruneCaps, TypedPred,
};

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

// ---------------------------------------------------------------------------
// Unified 3-value statistics pruning

/// Checks one compiled predicate against validated row-group or page
/// statistics using 3-value semantics:
/// - 0 passable values -> [`PruningResult::AllExcluded`]
/// - 0 failable values -> [`PruningResult::AllMatched`]
/// - otherwise -> [`PruningResult::Partial`]
pub(crate) fn prune_stats_pred(
    compiled: &CompiledPred,
    stats: &ResolvedStats<'_>,
) -> PruningResult {
    match &compiled.pred {
        TypedPred::AlwaysTrue => return PruningResult::AllMatched,
        TypedPred::AlwaysFalse => return PruningResult::AllExcluded,
        _ => {}
    }

    let has_nulls = stats.null_count != Some(0);
    let null_passes = compiled.passes_null();
    let null_can_pass = has_nulls && null_passes;
    let null_can_fail = has_nulls && !null_passes;

    let (non_null_can_pass, non_null_can_fail) = if stats.all_null {
        (false, false)
    } else {
        eval_non_null(compiled, stats)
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

/// Prunes `rg_meta` against footer statistics for every filter in `plan`.
pub(crate) fn prune_row_group(
    file_meta: &FileMetaData,
    rg_meta: &RowGroupMetaData,
    plan: &FilterPlan,
    policy: StatisticsTrustPolicy,
) -> RowGroupStatsPrune {
    let filter_count = plan.filters().len();
    let mut matched_filters = vec![false; filter_count];

    if plan.is_statically_false() {
        return RowGroupStatsPrune {
            outcome: RowGroupStatsOutcome::Excluded,
            matched_filters,
        };
    }

    let schema = &file_meta.schema_descr;

    // Check merged same-leaf static predicates first so conjunctions like
    // `IsNull AND Eq(7, true)` or `x >= 10 AND x <= 20` can exclude the row group.
    for merged in plan.pruning_preds() {
        let leaf = merged.target.leaf;
        let Some(chunk) = rg_meta.columns.get(leaf) else {
            continue;
        };
        let descr = schema.column(leaf);
        let resolved = resolve_row_group_stats(file_meta, leaf, descr, chunk, policy);
        if prune_stats_pred(merged, &resolved) == PruningResult::AllExcluded {
            return RowGroupStatsPrune {
                outcome: RowGroupStatsOutcome::Excluded,
                matched_filters,
            };
        }
    }

    let mut all_matched = true;
    for filter in plan.filters() {
        match filter {
            FilterProg::Pred { id, pred } => {
                let leaf = pred.target.leaf;
                let Some(chunk) = rg_meta.columns.get(leaf) else {
                    all_matched = false;
                    continue;
                };
                let descr = schema.column(leaf);
                let resolved = resolve_row_group_stats(file_meta, leaf, descr, chunk, policy);
                match prune_stats_pred(pred, &resolved) {
                    PruningResult::AllExcluded => {
                        return RowGroupStatsPrune {
                            outcome: RowGroupStatsOutcome::Excluded,
                            matched_filters,
                        };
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
                    && let Some(chunk) = rg_meta.columns.get(target.leaf)
                {
                    let descr = schema.column(target.leaf);
                    let resolved =
                        resolve_row_group_stats(file_meta, target.leaf, descr, chunk, policy);
                    if prune_stats_pred(&compiled, &resolved) == PruningResult::AllExcluded {
                        return RowGroupStatsPrune {
                            outcome: RowGroupStatsOutcome::DynamicExcluded,
                            matched_filters,
                        };
                    }
                }
            }
            FilterProg::Column { .. } | FilterProg::Batch { .. } => {
                all_matched = false;
            }
        }
    }

    let outcome = if all_matched {
        RowGroupStatsOutcome::AllMatched
    } else {
        RowGroupStatsOutcome::Partial
    };

    RowGroupStatsPrune {
        outcome,
        matched_filters,
    }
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
fn eval_non_null(compiled: &CompiledPred, stats: &ResolvedStats<'_>) -> (bool, bool) {
    let caps = compiled.caps;
    if let Some(guard) = caps.domain_guard
        && !stats_in_domain(stats, guard)
    {
        return (true, true);
    }
    // `get` reads a bound as the predicate's type: a bound of another variant,
    // or one that does not fit the type, counts as missing.
    fn ord<'a, T: Ord + Copy>(
        pred: &OrdPred<T>,
        stats: &ResolvedStats<'a>,
        caps: PruneCaps,
        get: impl Fn(StatValueRef<'a>) -> Option<T>,
    ) -> (bool, bool) {
        eval_ord_non_null(
            pred,
            stats.min.and_then(&get),
            stats.max.and_then(&get),
            caps.stats_order,
            caps.stats_eq,
        )
    }
    fn float<'a, T: Copy + PartialOrd>(
        pred: &FloatPred<T>,
        stats: &ResolvedStats<'a>,
        caps: PruneCaps,
        get: impl Fn(StatValueRef<'a>) -> Option<T>,
    ) -> (bool, bool) {
        eval_float_non_null(
            pred,
            stats.min.and_then(&get),
            stats.max.and_then(&get),
            stats.nan_count != Some(0),
            stats.all_non_null_are_nan,
            caps,
        )
    }
    match &compiled.pred {
        TypedPred::AlwaysTrue | TypedPred::IsNotNull => (true, false),
        TypedPred::AlwaysFalse | TypedPred::IsNull => (false, true),
        TypedPred::Bool(p) => ord(p, stats, caps, StatValueRef::as_bool),
        TypedPred::Int8(p) => ord(p, stats, caps, |v| i8::try_from(v.as_i32()?).ok()),
        TypedPred::Int16(p) => ord(p, stats, caps, |v| i16::try_from(v.as_i32()?).ok()),
        TypedPred::Int32(p) | TypedPred::Date64FromDays(p) => {
            ord(p, stats, caps, StatValueRef::as_i32)
        }
        TypedPred::Int64(p) => ord(p, stats, caps, StatValueRef::as_i64),
        TypedPred::UInt8(p) => ord(p, stats, caps, |v| u8::try_from(v.as_u32()?).ok()),
        TypedPred::UInt16(p) => ord(p, stats, caps, |v| u16::try_from(v.as_u32()?).ok()),
        TypedPred::UInt32(p) => ord(p, stats, caps, StatValueRef::as_u32),
        TypedPred::UInt64(p) => ord(p, stats, caps, StatValueRef::as_u64),
        TypedPred::Decimal32(p) => ord(p, stats, caps, |v| {
            i32::try_from(v.as_decimal()?.to_i128()?).ok()
        }),
        TypedPred::Decimal64(p) => ord(p, stats, caps, |v| {
            i64::try_from(v.as_decimal()?.to_i128()?).ok()
        }),
        TypedPred::Decimal128(p) => ord(p, stats, caps, |v| v.as_decimal()?.to_i128()),
        TypedPred::Decimal256(p) => ord(p, stats, caps, StatValueRef::as_decimal),
        TypedPred::Float16(p) => float(p, stats, caps, StatValueRef::as_f16),
        TypedPred::Float32(p) => float(p, stats, caps, StatValueRef::as_f32),
        TypedPred::Float64(p) => float(p, stats, caps, StatValueRef::as_f64),
        TypedPred::Bytes(p) => eval_bytes_non_null(
            p,
            stats.min.and_then(StatValueRef::as_bytes),
            stats.max.and_then(StatValueRef::as_bytes),
            caps.stats_order,
            caps.stats_eq,
        ),
    }
}

/// `(can_pass, can_fail)` of the negation of a predicate with the given
/// `(can_pass, can_fail)`: `NotEq` of `Eq`, `NotIn` of `In`.
fn negated((can_pass, can_fail): (bool, bool)) -> (bool, bool) {
    (can_fail, can_pass)
}

fn eval_ord_non_null<T: Ord + Copy>(
    pred: &OrdPred<T>,
    min: Option<T>,
    max: Option<T>,
    can_order: bool,
    can_eq: bool,
) -> (bool, bool) {
    let eq = |v: T| {
        if !can_eq {
            (true, true)
        } else if min.is_some_and(|mn| v < mn) || max.is_some_and(|mx| v > mx) {
            (false, true)
        } else if min == Some(v) && max == Some(v) {
            (true, false)
        } else {
            (true, true)
        }
    };
    let in_set = |set: &[T]| {
        if !can_eq {
            return (true, true);
        }
        // `set` is sorted: its first value not below `min` is the one that
        // can be within the bounds.
        let first = min.map_or(0, |mn| set.partition_point(|v| *v < mn));
        let any_in_bounds = set
            .get(first)
            .is_some_and(|v| max.is_none_or(|mx| *v <= mx));
        if !any_in_bounds {
            (false, true)
        } else if let (Some(mn), Some(mx)) = (min, max)
            && mn == mx
            && set.binary_search(&mn).is_ok()
        {
            (true, false)
        } else {
            (true, true)
        }
    };
    match pred {
        OrdPred::Eq(v) => eq(*v),
        OrdPred::NotEq(v) => negated(eq(*v)),
        OrdPred::Range { lower, upper } => {
            if !can_order {
                return (true, true);
            }
            let excluded = lower.is_some_and(|lo| max.is_some_and(|mx| mx < lo))
                || upper.is_some_and(|hi| min.is_some_and(|mn| mn > hi));
            if excluded {
                return (false, true);
            }
            let lo_matched = lower.is_none_or(|lo| min.is_some_and(|mn| mn >= lo));
            let hi_matched = upper.is_none_or(|hi| max.is_some_and(|mx| mx <= hi));
            if lo_matched && hi_matched {
                (true, false)
            } else {
                (true, true)
            }
        }
        OrdPred::In(set) => in_set(set),
        OrdPred::NotIn(set) => negated(in_set(set)),
    }
}

/// Evaluates float predicates using SQL float semantics (`-0.0 == +0.0`,
/// `NaN` fails `Eq`/`Range`/`In` and passes `NotEq`/`NotIn`).
fn eval_float_non_null<T: Copy + PartialOrd>(
    pred: &FloatPred<T>,
    min: Option<T>,
    max: Option<T>,
    has_nans: bool,
    all_nans: bool,
    caps: PruneCaps,
) -> (bool, bool) {
    let can_order = caps.stats_order;
    let can_eq = caps.stats_eq;
    // Separate `NaN` behavior from regular (finite/inf) behavior:
    // - Eq / Range / In: NaN ALWAYS fails (`nan_pass = false, nan_fail = has_nans`).
    // - NotEq / NotIn: NaN ALWAYS passes (`nan_pass = has_nans, nan_fail = false`).
    // `reg` is the answer for the values that are not NaN.
    let with_nans = |(reg_pass, reg_fail): (bool, bool)| (reg_pass, has_nans || reg_fail);
    let eq = |v: T| {
        with_nans(if all_nans {
            (false, false)
        } else if !can_eq {
            (true, true)
        } else if min.is_some_and(|mn| v < mn) || max.is_some_and(|mx| v > mx) {
            (false, true)
        } else if min.is_some_and(|mn| mn == v) && max.is_some_and(|mx| mx == v) {
            // Uses IEEE `==`, so `-0.0 == +0.0` holds even under IEEE_754_TOTAL_ORDER!
            (true, false)
        } else {
            (true, true)
        })
    };
    let in_set = |set: &[T]| {
        with_nans(if all_nans {
            (false, false)
        } else if !can_eq {
            (true, true)
        } else {
            let any_in_bounds = set
                .iter()
                .any(|v| !min.is_some_and(|mn| *v < mn) && !max.is_some_and(|mx| *v > mx));
            if !any_in_bounds {
                (false, true)
            } else if let (Some(mn), Some(mx)) = (min, max)
                && mn == mx
                && set.contains(&mn)
            {
                (true, false)
            } else {
                (true, true)
            }
        })
    };
    match pred {
        FloatPred::Eq(v) => eq(*v),
        FloatPred::NotEq(v) => negated(eq(*v)),
        FloatPred::Range { lower, upper } => {
            let (reg_pass, reg_fail) = if all_nans {
                (false, false)
            } else if !can_order {
                (true, true)
            } else {
                let lo_excluded = match (lower, max) {
                    (Some((lo, true)), Some(mx)) => mx < *lo,
                    (Some((lo, false)), Some(mx)) => mx <= *lo,
                    _ => false,
                };
                let hi_excluded = match (upper, min) {
                    (Some((hi, true)), Some(mn)) => mn > *hi,
                    (Some((hi, false)), Some(mn)) => mn >= *hi,
                    _ => false,
                };
                if lo_excluded || hi_excluded {
                    (false, true)
                } else {
                    let lo_matched = match (lower, min) {
                        (None, _) => true,
                        (Some((lo, true)), Some(mn)) => mn >= *lo,
                        (Some((lo, false)), Some(mn)) => mn > *lo,
                        (Some(_), None) => false,
                    };
                    let hi_matched = match (upper, max) {
                        (None, _) => true,
                        (Some((hi, true)), Some(mx)) => mx <= *hi,
                        (Some((hi, false)), Some(mx)) => mx < *hi,
                        (Some(_), None) => false,
                    };
                    if lo_matched && hi_matched {
                        (true, false)
                    } else {
                        (true, true)
                    }
                }
            };
            (reg_pass, has_nans || reg_fail)
        }
        FloatPred::In(set) => in_set(set),
        FloatPred::NotIn(set) => negated(in_set(set)),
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

fn eval_bytes_non_null(
    pred: &BytesPred,
    min: Option<&[u8]>,
    max: Option<&[u8]>,
    can_order: bool,
    can_eq: bool,
) -> (bool, bool) {
    let eq = |v: &[u8]| {
        if !can_eq {
            (true, true)
        } else if min.is_some_and(|mn| v < mn) || max.is_some_and(|mx| v > mx) {
            (false, true)
        } else if min == Some(v) && max == Some(v) {
            (true, false)
        } else {
            (true, true)
        }
    };
    let in_set = |set: &[Bytes]| {
        if !can_eq {
            return (true, true);
        }
        // `set` is sorted: its first value not below `min` is the one that
        // can be within the bounds.
        let first = min.map_or(0, |mn| set.partition_point(|v| v.as_ref() < mn));
        let any_in_bounds = set
            .get(first)
            .is_some_and(|v| max.is_none_or(|mx| v.as_ref() <= mx));
        if !any_in_bounds {
            (false, true)
        } else if let (Some(mn), Some(mx)) = (min, max)
            && mn == mx
            && set.binary_search_by(|b| b.as_ref().cmp(mn)).is_ok()
        {
            (true, false)
        } else {
            (true, true)
        }
    };
    match pred {
        BytesPred::Eq(v) => eq(v),
        BytesPred::NotEq(v) => negated(eq(v)),
        BytesPred::Range { lower, upper } => {
            if !can_order {
                return (true, true);
            }
            let lo_excluded = match (lower, max) {
                (Some((lo, true)), Some(mx)) => mx < lo.as_ref(),
                (Some((lo, false)), Some(mx)) => mx <= lo.as_ref(),
                _ => false,
            };
            let hi_excluded = match (upper, min) {
                (Some((hi, true)), Some(mn)) => mn > hi.as_ref(),
                (Some((hi, false)), Some(mn)) => mn >= hi.as_ref(),
                _ => false,
            };
            if lo_excluded || hi_excluded {
                return (false, true);
            }
            let lo_matched = match (lower, min) {
                (None, _) => true,
                (Some((lo, true)), Some(mn)) => mn >= lo.as_ref(),
                (Some((lo, false)), Some(mn)) => mn > lo.as_ref(),
                (Some(_), None) => false,
            };
            let hi_matched = match (upper, max) {
                (None, _) => true,
                (Some((hi, true)), Some(mx)) => mx <= hi.as_ref(),
                (Some((hi, false)), Some(mx)) => mx < hi.as_ref(),
                (Some(_), None) => false,
            };
            if lo_matched && hi_matched {
                (true, false)
            } else {
                (true, true)
            }
        }
        BytesPred::In(set) => in_set(set),
        BytesPred::NotIn(set) => negated(in_set(set)),
        BytesPred::StartsWith(prefix) => {
            if !can_order {
                return (true, true);
            }
            let p = prefix.as_ref();
            if max.is_some_and(|mx| mx < p) {
                return (false, true);
            }
            if let Some(upper) = next_prefix(p)
                && min.is_some_and(|mn| mn >= upper.as_slice())
            {
                return (false, true);
            }
            if let (Some(mn), Some(mx)) = (min, max)
                && mn.starts_with(p)
                && mx.starts_with(p)
            {
                return (true, false);
            }
            (true, true)
        }
        BytesPred::EndsWith(_)
        | BytesPred::Contains(_)
        | BytesPred::NotContains(_)
        | BytesPred::Like(_) => (true, true),
    }
}
