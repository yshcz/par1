//! Arrow statistics conversion helpers and unified 3-value statistics pruning
//! (`AllExcluded` / `AllMatched` / `Partial`) for row groups and pages.

use std::sync::Arc;

use arrow_array::*;
use arrow_buffer::i256;
use arrow_schema::{DataType, TimeUnit};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{FileMetaData, RowGroupMetaData};
use par1_format::types::Type as PhysicalType;

use super::StatisticsTrustPolicy;
use super::trust::{ResolvedStats, StatValueRef, resolve_row_group_stats};
use crate::filter::compile::{
    BytesPred, CompiledColumnPredicate, CompiledFilter, CompiledFilters, FloatPred, MS_PER_DAY_I64,
    OrdPred, PruningCapabilities, TypedPredicate, unwrap_dictionary_value,
};

/// Result of evaluating one predicate against row-group or page statistics.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "consumed by row-group and page-index pruning in follow-up commits"
    )
)]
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
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "consumed by FileDecoder row-group pruning in follow-up commits"
    )
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowGroupStatsOutcome {
    /// At least one filter proved no row in the row group can pass.
    Excluded,
    /// Every active filter is statically proven `AllMatched` with no opaque or
    /// dynamic filters; row-level filter evaluation can be skipped.
    AllMatched,
    /// Row group survives statistics pruning and needs further evaluation.
    Partial,
}

/// Detailed row-group statistics evaluation result, including which individual
/// static filters were proven `AllMatched` so they can be skipped per row group.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "consumed by FileDecoder row-group pruning in follow-up commits"
    )
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RowGroupStatsEval {
    /// Overall row-group outcome.
    pub(crate) outcome: RowGroupStatsOutcome,
    /// Indexed by `CompiledFilter::id()`: `true` iff that static filter was
    /// proven `AllMatched` on this row group.
    pub(crate) matched_filters: Vec<bool>,
}

// ---------------------------------------------------------------------------
// Unified 3-value statistics evaluation

/// Evaluates one compiled predicate against validated row-group or page
/// statistics using unified 3-value semantics:
/// - 0 passable values -> [`PruningResult::AllExcluded`]
/// - 0 failable values -> [`PruningResult::AllMatched`]
/// - otherwise -> [`PruningResult::Partial`]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "consumed by row-group and page-index pruning in follow-up commits"
    )
)]
pub(crate) fn eval_stats_predicate(
    compiled: &CompiledColumnPredicate,
    stats: &ResolvedStats<'_>,
) -> PruningResult {
    match &compiled.predicate {
        TypedPredicate::AlwaysTrue => return PruningResult::AllMatched,
        TypedPredicate::AlwaysFalse => return PruningResult::AllExcluded,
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

/// Evaluates all active filters in `compiled_filters` against `rg_meta`'s
/// footer statistics.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "consumed by FileDecoder row-group pruning in follow-up commits"
    )
)]
pub(crate) fn eval_row_group_stats(
    file_meta: &FileMetaData,
    rg_meta: &RowGroupMetaData,
    compiled_filters: &CompiledFilters,
    policy: StatisticsTrustPolicy,
) -> RowGroupStatsEval {
    let filter_count = compiled_filters.filters().len();
    let mut matched_filters = vec![false; filter_count];

    if compiled_filters.is_statically_false() {
        return RowGroupStatsEval {
            outcome: RowGroupStatsOutcome::Excluded,
            matched_filters,
        };
    }

    let schema = &file_meta.schema_descr;

    // Evaluate merged same-leaf static predicates first so conjunctions like
    // `IsNull AND Eq(7, true)` or `x >= 10 AND x <= 20` can exclude the row group.
    for merged in compiled_filters.pruning_column_predicates() {
        let leaf = merged.target.leaf;
        let Some(chunk) = rg_meta.columns.get(leaf) else {
            continue;
        };
        let descr = schema.column(leaf);
        let resolved = resolve_row_group_stats(file_meta, leaf, descr, chunk, policy);
        if eval_stats_predicate(&merged, &resolved) == PruningResult::AllExcluded {
            return RowGroupStatsEval {
                outcome: RowGroupStatsOutcome::Excluded,
                matched_filters,
            };
        }
    }

    let mut all_matched = true;
    for filter in compiled_filters.filters() {
        match filter {
            CompiledFilter::Column { id, compiled } => {
                let leaf = compiled.target.leaf;
                let Some(chunk) = rg_meta.columns.get(leaf) else {
                    all_matched = false;
                    continue;
                };
                let descr = schema.column(leaf);
                let resolved = resolve_row_group_stats(file_meta, leaf, descr, chunk, policy);
                match eval_stats_predicate(compiled, &resolved) {
                    PruningResult::AllExcluded => {
                        return RowGroupStatsEval {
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
            CompiledFilter::DynamicColumn { target, source, .. } => {
                // Dynamic filters may tighten later, so they never allow
                // proving RG-wide `AllMatched`; a snapshot that proves
                // `AllExcluded` is sound because dynamic bounds only tighten.
                all_matched = false;
                if let Some(pred) = source.current()
                    && let Ok(Some(compiled)) = filter.compile_dynamic_snapshot(Some(&pred))
                    && let Some(chunk) = rg_meta.columns.get(target.leaf)
                {
                    let descr = schema.column(target.leaf);
                    let resolved =
                        resolve_row_group_stats(file_meta, target.leaf, descr, chunk, policy);
                    if eval_stats_predicate(&compiled, &resolved) == PruningResult::AllExcluded {
                        return RowGroupStatsEval {
                            outcome: RowGroupStatsOutcome::Excluded,
                            matched_filters,
                        };
                    }
                }
            }
            CompiledFilter::ColumnEval { .. } | CompiledFilter::Batch { .. } => {
                all_matched = false;
            }
        }
    }

    let outcome = if all_matched && !compiled_filters.has_opaque_or_dynamic() {
        RowGroupStatsOutcome::AllMatched
    } else {
        RowGroupStatsOutcome::Partial
    };

    RowGroupStatsEval {
        outcome,
        matched_filters,
    }
}

/// Evaluates `(non_null_can_pass, non_null_can_fail)` assuming `!stats.all_null`.
fn eval_non_null(compiled: &CompiledColumnPredicate, stats: &ResolvedStats<'_>) -> (bool, bool) {
    let caps = compiled.capabilities;
    match &compiled.predicate {
        TypedPredicate::AlwaysTrue | TypedPredicate::IsNotNull => (true, false),
        TypedPredicate::AlwaysFalse | TypedPredicate::IsNull => (false, true),
        TypedPredicate::Bool(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Bool(b) => Some(b),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Bool(b) => Some(b),
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::Int8(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Int32(x) => i8::try_from(x).ok(),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Int32(x) => i8::try_from(x).ok(),
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::Int16(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Int32(x) => i16::try_from(x).ok(),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Int32(x) => i16::try_from(x).ok(),
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::Int32(p) | TypedPredicate::Date64FromDays(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Int32(x) => Some(x),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Int32(x) => Some(x),
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::Int64(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Int64(x) => Some(x),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Int64(x) => Some(x),
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::UInt8(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::UInt32(x) => u8::try_from(x).ok(),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::UInt32(x) => u8::try_from(x).ok(),
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::UInt16(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::UInt32(x) => u16::try_from(x).ok(),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::UInt32(x) => u16::try_from(x).ok(),
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::UInt32(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::UInt32(x) => Some(x),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::UInt32(x) => Some(x),
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::UInt64(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::UInt64(x) => Some(x),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::UInt64(x) => Some(x),
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::Decimal32(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Decimal(d) => {
                    let x = d.to_i128()?;
                    i32::try_from(x).ok()
                }
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Decimal(d) => {
                    let x = d.to_i128()?;
                    i32::try_from(x).ok()
                }
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::Decimal64(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Decimal(d) => {
                    let x = d.to_i128()?;
                    i64::try_from(x).ok()
                }
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Decimal(d) => {
                    let x = d.to_i128()?;
                    i64::try_from(x).ok()
                }
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::Decimal128(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Decimal(d) => d.to_i128(),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Decimal(d) => d.to_i128(),
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::Decimal256(p) => eval_ord_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Decimal(d) => Some(d),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Decimal(d) => Some(d),
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
        TypedPredicate::Float16(p) => eval_float_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Float16(x) => Some(x),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Float16(x) => Some(x),
                _ => None,
            }),
            stats.nan_count != Some(0),
            stats.all_non_null_are_nan,
            caps,
        ),
        TypedPredicate::Float32(p) => eval_float_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Float32(x) => Some(x),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Float32(x) => Some(x),
                _ => None,
            }),
            stats.nan_count != Some(0),
            stats.all_non_null_are_nan,
            caps,
        ),
        TypedPredicate::Float64(p) => eval_float_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Float64(x) => Some(x),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Float64(x) => Some(x),
                _ => None,
            }),
            stats.nan_count != Some(0),
            stats.all_non_null_are_nan,
            caps,
        ),
        TypedPredicate::Bytes(p) => eval_bytes_non_null(
            p,
            stats.min.and_then(|v| match v {
                StatValueRef::Bytes(b) => Some(b),
                _ => None,
            }),
            stats.max.and_then(|v| match v {
                StatValueRef::Bytes(b) => Some(b),
                _ => None,
            }),
            caps.can_prune_stats_order,
            caps.can_prune_stats_eq,
        ),
    }
}

fn eval_ord_non_null<T: Ord + Copy>(
    pred: &OrdPred<T>,
    min: Option<T>,
    max: Option<T>,
    can_order: bool,
    can_eq: bool,
) -> (bool, bool) {
    match pred {
        OrdPred::Eq(v) => {
            if !can_eq {
                return (true, true);
            }
            if min.is_some_and(|mn| *v < mn) || max.is_some_and(|mx| *v > mx) {
                (false, true)
            } else if min == Some(*v) && max == Some(*v) {
                (true, false)
            } else {
                (true, true)
            }
        }
        OrdPred::NotEq(v) => {
            if !can_eq {
                return (true, true);
            }
            if min == Some(*v) && max == Some(*v) {
                (false, true)
            } else if min.is_some_and(|mn| *v < mn) || max.is_some_and(|mx| *v > mx) {
                (true, false)
            } else {
                (true, true)
            }
        }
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
        OrdPred::In(set) => {
            if !can_eq {
                return (true, true);
            }
            let any_in_bounds = set
                .iter()
                .any(|v| min.is_none_or(|mn| *v >= mn) && max.is_none_or(|mx| *v <= mx));
            if !any_in_bounds {
                return (false, true);
            }
            if let (Some(mn), Some(mx)) = (min, max)
                && mn == mx
                && set.binary_search(&mn).is_ok()
            {
                return (true, false);
            }
            (true, true)
        }
        OrdPred::NotIn(set) => {
            if !can_eq {
                return (true, true);
            }
            if let (Some(mn), Some(mx)) = (min, max)
                && mn == mx
                && set.binary_search(&mn).is_ok()
            {
                return (false, true);
            }
            let any_in_bounds = set
                .iter()
                .any(|v| min.is_none_or(|mn| *v >= mn) && max.is_none_or(|mx| *v <= mx));
            if !any_in_bounds {
                (true, false)
            } else {
                (true, true)
            }
        }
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
    caps: PruningCapabilities,
) -> (bool, bool) {
    let can_order = caps.can_prune_stats_order;
    let can_eq = caps.can_prune_stats_eq;
    // Separate `NaN` behavior from regular (finite/inf) behavior:
    // - Eq / Range / In: NaN ALWAYS fails (`nan_pass = false, nan_fail = has_nans`).
    // - NotEq / NotIn: NaN ALWAYS passes (`nan_pass = has_nans, nan_fail = false`).
    match pred {
        FloatPred::Eq(v) => {
            let (reg_pass, reg_fail) = if all_nans {
                (false, false)
            } else if !can_eq {
                (true, true)
            } else if min.is_some_and(|mn| *v < mn) || max.is_some_and(|mx| *v > mx) {
                (false, true)
            } else if min.is_some_and(|mn| mn == *v) && max.is_some_and(|mx| mx == *v) {
                // Uses IEEE `==`, so `-0.0 == +0.0` holds even under IEEE_754_TOTAL_ORDER!
                (true, false)
            } else {
                (true, true)
            };
            (reg_pass, has_nans || reg_fail)
        }
        FloatPred::NotEq(v) => {
            let (reg_pass, reg_fail) = if all_nans {
                (false, false)
            } else if !can_eq {
                (true, true)
            } else if min.is_some_and(|mn| mn == *v) && max.is_some_and(|mx| mx == *v) {
                (false, true)
            } else if min.is_some_and(|mn| *v < mn) || max.is_some_and(|mx| *v > mx) {
                (true, false)
            } else {
                (true, true)
            };
            (has_nans || reg_pass, reg_fail)
        }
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
        FloatPred::In(set) => {
            let (reg_pass, reg_fail) = if all_nans {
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
            };
            (reg_pass, has_nans || reg_fail)
        }
        FloatPred::NotIn(set) => {
            let (reg_pass, reg_fail) = if all_nans {
                (false, false)
            } else if !can_eq {
                (true, true)
            } else if let (Some(mn), Some(mx)) = (min, max)
                && mn == mx
                && set.contains(&mn)
            {
                (false, true)
            } else {
                let any_in_bounds = set
                    .iter()
                    .any(|v| !min.is_some_and(|mn| *v < mn) && !max.is_some_and(|mx| *v > mx));
                if !any_in_bounds {
                    (true, false)
                } else {
                    (true, true)
                }
            };
            (has_nans || reg_pass, reg_fail)
        }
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
    match pred {
        BytesPred::Eq(v) => {
            if !can_eq {
                return (true, true);
            }
            let vb = v.as_ref();
            if min.is_some_and(|mn| vb < mn) || max.is_some_and(|mx| vb > mx) {
                (false, true)
            } else if min == Some(vb) && max == Some(vb) {
                (true, false)
            } else {
                (true, true)
            }
        }
        BytesPred::NotEq(v) => {
            if !can_eq {
                return (true, true);
            }
            let vb = v.as_ref();
            if min == Some(vb) && max == Some(vb) {
                (false, true)
            } else if min.is_some_and(|mn| vb < mn) || max.is_some_and(|mx| vb > mx) {
                (true, false)
            } else {
                (true, true)
            }
        }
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
        BytesPred::In(set) => {
            if !can_eq {
                return (true, true);
            }
            let any_in_bounds = set.iter().any(|v| {
                let vb = v.as_ref();
                min.is_none_or(|mn| vb >= mn) && max.is_none_or(|mx| vb <= mx)
            });
            if !any_in_bounds {
                return (false, true);
            }
            if let (Some(mn), Some(mx)) = (min, max)
                && mn == mx
                && set.binary_search_by(|b| b.as_ref().cmp(mn)).is_ok()
            {
                return (true, false);
            }
            (true, true)
        }
        BytesPred::NotIn(set) => {
            if !can_eq {
                return (true, true);
            }
            if let (Some(mn), Some(mx)) = (min, max)
                && mn == mx
                && set.binary_search_by(|b| b.as_ref().cmp(mn)).is_ok()
            {
                return (false, true);
            }
            let any_in_bounds = set.iter().any(|v| {
                let vb = v.as_ref();
                min.is_none_or(|mn| vb >= mn) && max.is_none_or(|mx| vb <= mx)
            });
            if !any_in_bounds {
                (true, false)
            } else {
                (true, true)
            }
        }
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
        BytesPred::EndsWith(_) => (true, true),
    }
}

// ---------------------------------------------------------------------------
// Arrow array builder for `StatisticsConverter`

/// Converts a slice of validated [`StatValueRef`]s into an Arrow array of
/// `arrow_type` (unwrapping `Dictionary(_, value_type)` to `value_type`).
pub(crate) fn convert_stat_values(
    values: &[Option<StatValueRef<'_>>],
    arrow_type: &DataType,
    physical_type: PhysicalType,
) -> Result<ArrayRef> {
    let target_dt = unwrap_dictionary_value(arrow_type);

    let array: ArrayRef = match target_dt {
        DataType::Boolean => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Bool(b)) => Some(*b),
                    _ => None,
                })
                .collect::<BooleanArray>(),
        ),
        DataType::Int8 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Int32(x)) => i8::try_from(*x).ok(),
                    _ => None,
                })
                .collect::<Int8Array>(),
        ),
        DataType::Int16 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Int32(x)) => i16::try_from(*x).ok(),
                    _ => None,
                })
                .collect::<Int16Array>(),
        ),
        DataType::Int32 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Int32(x)) => Some(*x),
                    _ => None,
                })
                .collect::<Int32Array>(),
        ),
        DataType::Int64 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Int64(x)) => Some(*x),
                    _ => None,
                })
                .collect::<Int64Array>(),
        ),
        DataType::UInt8 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::UInt32(x)) => u8::try_from(*x).ok(),
                    _ => None,
                })
                .collect::<UInt8Array>(),
        ),
        DataType::UInt16 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::UInt32(x)) => u16::try_from(*x).ok(),
                    _ => None,
                })
                .collect::<UInt16Array>(),
        ),
        DataType::UInt32 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::UInt32(x)) => Some(*x),
                    _ => None,
                })
                .collect::<UInt32Array>(),
        ),
        DataType::UInt64 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::UInt64(x)) => Some(*x),
                    _ => None,
                })
                .collect::<UInt64Array>(),
        ),
        DataType::Float16 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Float16(x)) => Some(*x),
                    _ => None,
                })
                .collect::<Float16Array>(),
        ),
        DataType::Float32 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Float32(x)) => Some(*x),
                    _ => None,
                })
                .collect::<Float32Array>(),
        ),
        DataType::Float64 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Float64(x)) => Some(*x),
                    _ => None,
                })
                .collect::<Float64Array>(),
        ),
        DataType::Date32 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Int32(x)) => Some(*x),
                    _ => None,
                })
                .collect::<Date32Array>(),
        ),
        DataType::Date64 => Arc::new(
            values
                .iter()
                .map(|v| match (physical_type, v) {
                    (PhysicalType::INT32, Some(StatValueRef::Int32(d))) => {
                        Some(i64::from(*d) * MS_PER_DAY_I64)
                    }
                    (_, Some(StatValueRef::Int64(ms))) => Some(*ms),
                    _ => None,
                })
                .collect::<Date64Array>(),
        ),
        DataType::Time32(TimeUnit::Second) => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Int32(x)) => Some(*x),
                    _ => None,
                })
                .collect::<Time32SecondArray>(),
        ),
        DataType::Time32(TimeUnit::Millisecond) => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Int32(x)) => Some(*x),
                    _ => None,
                })
                .collect::<Time32MillisecondArray>(),
        ),
        DataType::Time64(TimeUnit::Microsecond) => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Int64(x)) => Some(*x),
                    _ => None,
                })
                .collect::<Time64MicrosecondArray>(),
        ),
        DataType::Time64(TimeUnit::Nanosecond) => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Int64(x)) => Some(*x),
                    _ => None,
                })
                .collect::<Time64NanosecondArray>(),
        ),
        DataType::Timestamp(unit, tz) => {
            let ints = values.iter().map(|v| match v {
                Some(StatValueRef::Int64(x)) => Some(*x),
                Some(StatValueRef::Int32(x)) => Some(i64::from(*x)),
                _ => None,
            });
            match unit {
                TimeUnit::Second => Arc::new(
                    ints.collect::<TimestampSecondArray>()
                        .with_timezone_opt(tz.clone()),
                ),
                TimeUnit::Millisecond => Arc::new(
                    ints.collect::<TimestampMillisecondArray>()
                        .with_timezone_opt(tz.clone()),
                ),
                TimeUnit::Microsecond => Arc::new(
                    ints.collect::<TimestampMicrosecondArray>()
                        .with_timezone_opt(tz.clone()),
                ),
                TimeUnit::Nanosecond => Arc::new(
                    ints.collect::<TimestampNanosecondArray>()
                        .with_timezone_opt(tz.clone()),
                ),
            }
        }
        DataType::Duration(unit) => {
            let ints = values.iter().map(|v| match v {
                Some(StatValueRef::Int64(x)) => Some(*x),
                _ => None,
            });
            match unit {
                TimeUnit::Second => Arc::new(ints.collect::<DurationSecondArray>()),
                TimeUnit::Millisecond => Arc::new(ints.collect::<DurationMillisecondArray>()),
                TimeUnit::Microsecond => Arc::new(ints.collect::<DurationMicrosecondArray>()),
                TimeUnit::Nanosecond => Arc::new(ints.collect::<DurationNanosecondArray>()),
            }
        }
        DataType::Decimal32(p, s) => {
            let arr = values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Decimal(d)) => {
                        let x = d.to_i128()?;
                        i32::try_from(x).ok()
                    }
                    _ => None,
                })
                .collect::<Decimal32Array>()
                .with_precision_and_scale(*p, *s)
                .map_err(|e| ParquetError::General(e.to_string()))?;
            Arc::new(arr)
        }
        DataType::Decimal64(p, s) => {
            let arr = values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Decimal(d)) => {
                        let x = d.to_i128()?;
                        i64::try_from(x).ok()
                    }
                    _ => None,
                })
                .collect::<Decimal64Array>()
                .with_precision_and_scale(*p, *s)
                .map_err(|e| ParquetError::General(e.to_string()))?;
            Arc::new(arr)
        }
        DataType::Decimal128(p, s) => {
            let arr = values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Decimal(d)) => d.to_i128(),
                    _ => None,
                })
                .collect::<Decimal128Array>()
                .with_precision_and_scale(*p, *s)
                .map_err(|e| ParquetError::General(e.to_string()))?;
            Arc::new(arr)
        }
        DataType::Decimal256(p, s) => {
            let arr = values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Decimal(d)) => Some(*d),
                    _ => None,
                })
                .collect::<Decimal256Array>()
                .with_precision_and_scale(*p, *s)
                .map_err(|e| ParquetError::General(e.to_string()))?;
            Arc::new(arr)
        }
        DataType::Utf8 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Bytes(b)) => std::str::from_utf8(b).ok(),
                    _ => None,
                })
                .collect::<StringArray>(),
        ),
        DataType::LargeUtf8 => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Bytes(b)) => std::str::from_utf8(b).ok(),
                    _ => None,
                })
                .collect::<LargeStringArray>(),
        ),
        DataType::Utf8View => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Bytes(b)) => std::str::from_utf8(b).ok(),
                    _ => None,
                })
                .collect::<StringViewArray>(),
        ),
        DataType::Binary => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Bytes(b)) => Some(*b),
                    _ => None,
                })
                .collect::<BinaryArray>(),
        ),
        DataType::LargeBinary => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Bytes(b)) => Some(*b),
                    _ => None,
                })
                .collect::<LargeBinaryArray>(),
        ),
        DataType::BinaryView => Arc::new(
            values
                .iter()
                .map(|v| match v {
                    Some(StatValueRef::Bytes(b)) => Some(*b),
                    _ => None,
                })
                .collect::<BinaryViewArray>(),
        ),
        DataType::FixedSizeBinary(width) => {
            let expected = usize::try_from(*width).unwrap_or(0);
            let arr = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                values.iter().map(|v| match v {
                    Some(StatValueRef::Bytes(b)) if b.len() == expected => Some(*b),
                    _ => None,
                }),
                *width,
            )
            .map_err(|e| ParquetError::General(e.to_string()))?;
            Arc::new(arr)
        }
        _ => new_null_array(target_dt, values.len()),
    };

    Ok(array)
}

/// Suppress unused-import warning when compiling with `Decimal256` helper.
const _: fn(i256) -> i256 = |x| x;
