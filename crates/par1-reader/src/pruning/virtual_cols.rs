//! Evaluates predicates on original row positions using only the footer.
//!
//! A row group index is constant across the group. Row numbers increase
//! by one, so a predicate such as `row_number() < 100` can select a prefix
//! without building a column or reading any pages.
//!
//! Static predicates give a final selection. A dynamic filter can tighten
//! later, so the decoder must still check it as the scan advances.

use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::predicate::{OrdPredicate, VirtualPredicate, VirtualPredicateKind};
use crate::selection::RowSelection;
use crate::settings::VirtualColumnKind;

/// Outcome of zero-I/O virtual-column pruning on one row group.
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::large_enum_variant,
    reason = "transient stack return value never stored in collections"
)]
pub(crate) enum VirtualPruneOutcome {
    /// Static virtual predicate(s) proved zero rows in this row group pass.
    Excluded,
    /// Static virtual predicates survived, but a dynamic virtual filter
    /// snapshot proved zero rows in this row group pass.
    DynamicExcluded,
    /// Row group survives virtual pruning.
    Keep {
        /// Exact RG-local selection from static virtual predicates (`None`
        /// when every row in the RG passes).
        static_selection: Option<RowSelection>,
        /// Exact RG-local selection from dynamic virtual snapshots (`None`
        /// when no dynamic snapshot narrowed the RG).
        dynamic_selection: Option<RowSelection>,
    },
}

pub(crate) enum VirtualPredEval {
    AllMatched,
    AllExcluded,
    Exact(RowSelection),
}

/// Computes separate selections for static predicates and the current
/// dynamic filters. Only the static predicates are marked as matched,
/// so the decoder can check for tighter dynamic bounds in later windows.
pub(crate) fn prune_virtual_row_group(
    plan: &ScanFilterPlan,
    row_group: usize,
    file_row_offset: i64,
    rg_rows: usize,
    matched_filters: &mut [bool],
) -> VirtualPruneOutcome {
    if plan.is_statically_false() {
        return VirtualPruneOutcome::Excluded;
    }

    let mut static_selection: Option<RowSelection> = None;
    let intersect_into = |acc: &mut Option<RowSelection>, sel: RowSelection| -> bool {
        let next = match acc.take() {
            None => sel,
            Some(prev) => prev.intersect(&sel),
        };
        let empty = next.selects_none();
        *acc = Some(next);
        !empty
    };

    // Evaluate every merged static virtual predicate (including distinct
    // `RowNumber` offsets), short-circuiting immediately if the running
    // intersection becomes empty.
    for pred in plan.merged_virtual_static() {
        match eval_virtual_pred_on_rg(pred, row_group, file_row_offset, rg_rows) {
            VirtualPredEval::AllExcluded => return VirtualPruneOutcome::Excluded,
            VirtualPredEval::AllMatched => {}
            VirtualPredEval::Exact(sel) => {
                if !intersect_into(&mut static_selection, sel) {
                    return VirtualPruneOutcome::Excluded;
                }
            }
        }
    }

    // Every static `VirtualPredicate` has been folded exactly into
    // `static_selection`, so row-level filter execution can skip them.
    for prog in plan.filters() {
        if let CompiledFilter::VirtualPredicate { id, .. } = prog
            && let Some(slot) = matched_filters.get_mut(*id)
        {
            *slot = true;
        }
    }

    // Evaluate dynamic virtual snapshots without marking them matched, since
    // dynamic bounds may tighten further mid-row-group.
    let mut dynamic_selection: Option<RowSelection> = None;
    for prog in plan.filters() {
        let Some(compiled) = prog.virtual_dynamic_snapshot() else {
            continue;
        };
        match eval_virtual_pred_on_rg(&compiled, row_group, file_row_offset, rg_rows) {
            VirtualPredEval::AllExcluded => return VirtualPruneOutcome::DynamicExcluded,
            VirtualPredEval::AllMatched => {}
            VirtualPredEval::Exact(sel) => {
                if let Some(static_sel) = &static_selection
                    && !static_sel.intersects(&sel)
                {
                    return VirtualPruneOutcome::DynamicExcluded;
                }
                if !intersect_into(&mut dynamic_selection, sel) {
                    return VirtualPruneOutcome::DynamicExcluded;
                }
            }
        }
    }

    // Ensure the combined intersection of static and all dynamic snapshots is
    // non-empty even when two dynamic snapshots individually hit disjoint
    // subsets of `static_selection`.
    if let (Some(s), Some(d)) = (&static_selection, &dynamic_selection)
        && !s.intersects(d)
    {
        return VirtualPruneOutcome::DynamicExcluded;
    }

    VirtualPruneOutcome::Keep {
        static_selection,
        dynamic_selection,
    }
}

/// Evaluates one compiled virtual predicate against a single row group.
pub(crate) fn eval_virtual_pred_on_rg(
    pred: &VirtualPredicate,
    row_group: usize,
    file_row_offset: i64,
    rg_rows: usize,
) -> VirtualPredEval {
    if rg_rows == 0 {
        return VirtualPredEval::AllExcluded;
    }
    match &pred.kind {
        VirtualPredicateKind::AlwaysTrue => return VirtualPredEval::AllMatched,
        VirtualPredicateKind::AlwaysFalse => return VirtualPredEval::AllExcluded,
        VirtualPredicateKind::Ord(_) => {}
    }

    match pred.target {
        VirtualColumnKind::RowGroupIndex => {
            let Ok(rg_i64) = i64::try_from(row_group) else {
                return VirtualPredEval::AllExcluded;
            };
            if pred.kind.matches_i64(rg_i64) {
                VirtualPredEval::AllMatched
            } else {
                VirtualPredEval::AllExcluded
            }
        }
        VirtualColumnKind::RowNumber { offset } => {
            let VirtualPredicateKind::Ord(ord) = &pred.kind else {
                unreachable!("AlwaysTrue/AlwaysFalse returned above");
            };
            let rg_min = i128::from(offset) + i128::from(file_row_offset);
            let rg_max = rg_min + i128::from(rg_rows as u64) - 1;
            match ord {
                OrdPredicate::Eq(v) | OrdPredicate::NotEq(v) => {
                    let negated = ord.is_negated();
                    let (on_miss, on_only_row) = if negated {
                        (VirtualPredEval::AllMatched, VirtualPredEval::AllExcluded)
                    } else {
                        (VirtualPredEval::AllExcluded, VirtualPredEval::AllMatched)
                    };
                    let v = i128::from(*v);
                    if v < rg_min || v > rg_max {
                        on_miss
                    } else if rg_rows == 1 {
                        on_only_row
                    } else {
                        let local = (v - rg_min) as usize;
                        VirtualPredEval::Exact(if negated {
                            RowSelection::from_excluded_sorted_indices(
                                rg_rows,
                                std::iter::once(local),
                            )
                        } else {
                            RowSelection::from_range(rg_rows, local..local + 1)
                        })
                    }
                }
                OrdPredicate::Range { lower, upper } => {
                    let lo = lower.map_or(rg_min, |l| i128::from(l).max(rg_min));
                    let hi = upper.map_or(rg_max, |u| i128::from(u).min(rg_max));
                    if lo > hi {
                        VirtualPredEval::AllExcluded
                    } else if lo == rg_min && hi == rg_max {
                        VirtualPredEval::AllMatched
                    } else {
                        let local_lo = (lo - rg_min) as usize;
                        let local_hi = (hi - rg_min) as usize;
                        VirtualPredEval::Exact(RowSelection::from_range(
                            rg_rows,
                            local_lo..local_hi + 1,
                        ))
                    }
                }
                OrdPredicate::In(sorted) | OrdPredicate::NotIn(sorted) => {
                    let negated = ord.is_negated();
                    let (on_empty, on_full) = if negated {
                        (VirtualPredEval::AllMatched, VirtualPredEval::AllExcluded)
                    } else {
                        (VirtualPredEval::AllExcluded, VirtualPredEval::AllMatched)
                    };
                    if rg_min > i128::from(i64::MAX) || rg_max < i128::from(i64::MIN) {
                        return on_empty;
                    }
                    let lo_i64 = rg_min.max(i128::from(i64::MIN)) as i64;
                    let hi_i64 = rg_max.min(i128::from(i64::MAX)) as i64;
                    let lo_idx = sorted.partition_point(|&v| v < lo_i64);
                    let hi_idx = lo_idx + sorted[lo_idx..].partition_point(|&v| v <= hi_i64);
                    let hits = &sorted[lo_idx..hi_idx];
                    if hits.is_empty() {
                        on_empty
                    } else if hits.len() == rg_rows {
                        on_full
                    } else {
                        let local_hits = hits.iter().map(|&v| (i128::from(v) - rg_min) as usize);
                        VirtualPredEval::Exact(if negated {
                            RowSelection::from_excluded_sorted_indices(rg_rows, local_hits)
                        } else {
                            RowSelection::from_sorted_indices(rg_rows, local_hits)
                        })
                    }
                }
            }
        }
    }
}
