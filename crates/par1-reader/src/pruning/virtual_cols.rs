//! Zero-I/O row-group and row-selection pruning for structured virtual-column
//! filters (`RowNumber` and `RowGroupIndex`).

use crate::filter::compile::{
    CompiledVirtualPred, FilterPlan, FilterProg, OrdPred, VirtualPredKind,
};
use crate::selection::RowSelection;
use crate::settings::VirtualColumnKind;

/// Outcome of zero-I/O virtual-column pruning on one row group.
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::large_enum_variant,
    reason = "transient stack return value never stored in collections"
)]
pub(crate) enum VirtualRgOutcome {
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

enum VirtualPredEval {
    AllMatched,
    AllExcluded,
    Exact(RowSelection),
}

/// Evaluates all static [`FilterProg::VirtualPred`] and dynamic
/// [`FilterProg::VirtualDynamic`] filters in `plan` against
/// `(row_group, file_row_offset, rg_rows)` with zero I/O and zero column-chunk
/// decoding.
///
/// Marks every static `VirtualPred` as `matched_filters[id] = true` once its
/// exact selection is folded into `static_selection`. Never marks
/// `VirtualDynamic` in `matched_filters` because dynamic filters may tighten
/// further mid-row-group.
pub(crate) fn prune_virtual_row_group(
    plan: &FilterPlan,
    row_group: usize,
    file_row_offset: i64,
    rg_rows: usize,
    matched_filters: &mut [bool],
) -> VirtualRgOutcome {
    if plan.is_statically_false() {
        return VirtualRgOutcome::Excluded;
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
            VirtualPredEval::AllExcluded => return VirtualRgOutcome::Excluded,
            VirtualPredEval::AllMatched => {}
            VirtualPredEval::Exact(sel) => {
                if !intersect_into(&mut static_selection, sel) {
                    return VirtualRgOutcome::Excluded;
                }
            }
        }
    }

    // Every static `VirtualPred` has been folded exactly into
    // `static_selection`, so row-level filter execution can skip them.
    for prog in plan.filters() {
        if let FilterProg::VirtualPred { id, .. } = prog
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
            VirtualPredEval::AllExcluded => return VirtualRgOutcome::DynamicExcluded,
            VirtualPredEval::AllMatched => {}
            VirtualPredEval::Exact(sel) => {
                if let Some(static_sel) = &static_selection
                    && !static_sel.intersects(&sel)
                {
                    return VirtualRgOutcome::DynamicExcluded;
                }
                if !intersect_into(&mut dynamic_selection, sel) {
                    return VirtualRgOutcome::DynamicExcluded;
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
        return VirtualRgOutcome::DynamicExcluded;
    }

    VirtualRgOutcome::Keep {
        static_selection,
        dynamic_selection,
    }
}

/// Evaluates one compiled virtual predicate against a single row group.
fn eval_virtual_pred_on_rg(
    pred: &CompiledVirtualPred,
    row_group: usize,
    file_row_offset: i64,
    rg_rows: usize,
) -> VirtualPredEval {
    if rg_rows == 0 {
        return VirtualPredEval::AllExcluded;
    }
    match &pred.kind {
        VirtualPredKind::AlwaysTrue => return VirtualPredEval::AllMatched,
        VirtualPredKind::AlwaysFalse => return VirtualPredEval::AllExcluded,
        VirtualPredKind::Ord(_) => {}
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
            let VirtualPredKind::Ord(ord) = &pred.kind else {
                unreachable!("AlwaysTrue/AlwaysFalse returned above");
            };
            let rg_min = i128::from(offset) + i128::from(file_row_offset);
            let rg_max = rg_min + i128::from(rg_rows as u64) - 1;
            match ord {
                OrdPred::Eq(v) => {
                    let v = i128::from(*v);
                    if v < rg_min || v > rg_max {
                        VirtualPredEval::AllExcluded
                    } else if rg_rows == 1 {
                        VirtualPredEval::AllMatched
                    } else {
                        let local = (v - rg_min) as usize;
                        VirtualPredEval::Exact(RowSelection::from_range(rg_rows, local..local + 1))
                    }
                }
                OrdPred::NotEq(v) => {
                    let v = i128::from(*v);
                    if v < rg_min || v > rg_max {
                        VirtualPredEval::AllMatched
                    } else if rg_rows == 1 {
                        VirtualPredEval::AllExcluded
                    } else {
                        let local = (v - rg_min) as usize;
                        VirtualPredEval::Exact(RowSelection::from_excluded_sorted_indices(
                            rg_rows,
                            std::iter::once(local),
                        ))
                    }
                }
                OrdPred::Range { lower, upper } => {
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
                OrdPred::In(sorted) => {
                    if rg_min > i128::from(i64::MAX) || rg_max < i128::from(i64::MIN) {
                        return VirtualPredEval::AllExcluded;
                    }
                    let lo_i64 = rg_min.max(i128::from(i64::MIN)) as i64;
                    let hi_i64 = rg_max.min(i128::from(i64::MAX)) as i64;
                    let lo_idx = sorted.partition_point(|&v| v < lo_i64);
                    let hi_idx = sorted.partition_point(|&v| v <= hi_i64);
                    let hits = &sorted[lo_idx..hi_idx];
                    if hits.is_empty() {
                        VirtualPredEval::AllExcluded
                    } else if hits.len() == rg_rows {
                        VirtualPredEval::AllMatched
                    } else {
                        VirtualPredEval::Exact(RowSelection::from_sorted_indices(
                            rg_rows,
                            hits.iter().map(|&v| (i128::from(v) - rg_min) as usize),
                        ))
                    }
                }
                OrdPred::NotIn(sorted) => {
                    if rg_min > i128::from(i64::MAX) || rg_max < i128::from(i64::MIN) {
                        return VirtualPredEval::AllMatched;
                    }
                    let lo_i64 = rg_min.max(i128::from(i64::MIN)) as i64;
                    let hi_i64 = rg_max.min(i128::from(i64::MAX)) as i64;
                    let lo_idx = sorted.partition_point(|&v| v < lo_i64);
                    let hi_idx = sorted.partition_point(|&v| v <= hi_i64);
                    let hits = &sorted[lo_idx..hi_idx];
                    if hits.is_empty() {
                        VirtualPredEval::AllMatched
                    } else if hits.len() == rg_rows {
                        VirtualPredEval::AllExcluded
                    } else {
                        VirtualPredEval::Exact(RowSelection::from_excluded_sorted_indices(
                            rg_rows,
                            hits.iter().map(|&v| (i128::from(v) - rg_min) as usize),
                        ))
                    }
                }
            }
        }
    }
}
