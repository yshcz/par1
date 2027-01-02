//! Zero-I/O virtual filter classification and pre-I/O window execution under
//! on-demand (`FilterFirst`) reads.

use std::sync::Arc;
use std::time::Instant;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBuilder;
use par1_ir::schema::IrType;
use par1_ir::{BitBuf, IrBatch};

use super::super::binding::FilterBinding;
use super::super::state::DecodeState;
use super::super::virtual_columns::{
    checked_row_group_index, checked_window_row_base, materialize_virtual_column,
};
use super::super::window::RowWindow;
use super::plan::IntervalPlan;
use super::recorder::{FilterRecorder, SampleMode, refresh_dynamic_generation};
use crate::adaptive::FilterFeedback;
use crate::filter::FilterOrder;
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::eval::eval_virtual_window_expr;
use crate::filter::eval::materialized::{run_batch_filter, run_column_filter};
use crate::filter::plan::{PredicateTerm, ResidualPlan, WindowExprPlan};
use crate::filter::predicate::{OrdPredicate, VirtualPredicate, VirtualPredicateKind};
use crate::settings::VirtualColumnKind;

/// Returns whether `prog` evaluates solely over synthesized virtual columns
/// without reading any physical Parquet leaf.
#[inline]
pub(super) fn is_zero_io_virtual_prog(
    prog: &CompiledFilter,
    binding: &FilterBinding,
    residual_plan: Option<&ResidualPlan>,
    has_interval_plan: bool,
) -> bool {
    match prog {
        CompiledFilter::VirtualPredicate { .. }
        | CompiledFilter::VirtualDynamic { .. }
        | CompiledFilter::VirtualColumn { .. } => true,
        CompiledFilter::Expr { columns, .. } => {
            if has_interval_plan {
                return false;
            }
            if let Some(ov) = residual_plan {
                return ov.is_virtual_only();
            }
            columns.leaves().is_empty()
                && !columns.virtual_cols.is_empty()
                && matches!(
                    binding,
                    FilterBinding::Expr { col_indices, .. } if col_indices.is_empty()
                )
        }
        CompiledFilter::Batch { columns, .. } => {
            columns.leaves().is_empty()
                && !columns.virtual_cols.is_empty()
                && matches!(
                    binding,
                    FilterBinding::Batch { col_indices, .. } if col_indices.is_empty()
                )
        }
        CompiledFilter::Predicate { .. }
        | CompiledFilter::Dynamic { .. }
        | CompiledFilter::Column { .. } => false,
    }
}

/// Computes whether at least one active zero-I/O virtual filter can run before
/// physical filter I/O under on-demand (`FilterFirst`) reads.
pub(super) fn compute_has_active_zero_io_virtual(
    plan: &ScanFilterPlan,
    skip_filter: &[bool],
    bindings: &[FilterBinding],
    residual_plans: &[Option<ResidualPlan>],
    interval_plans: &[Option<IntervalPlan>],
    run_order: &[usize],
) -> bool {
    let is_zero_io = |prog: &CompiledFilter| {
        is_zero_io_virtual_prog(
            prog,
            &bindings[prog.id()],
            residual_plans.get(prog.id()).and_then(Option::as_ref),
            interval_plans
                .get(prog.id())
                .and_then(Option::as_ref)
                .is_some(),
        )
    };
    if plan.order() == FilterOrder::Adaptive {
        plan.filters()
            .iter()
            .any(|prog| !skip_filter[prog.id()] && is_zero_io(prog))
    } else {
        run_order
            .iter()
            .map(|&idx| &plan.filters()[idx])
            .find(|prog| !skip_filter[prog.id()])
            .is_some_and(is_zero_io)
    }
}

/// Evaluates a compiled virtual-column predicate on `win` without
/// materializing a column, using O(1) whole-window keep/drop fast paths
/// before building a packed mask for partial windows.
pub(super) fn run_virtual_pred_filter(
    stats: &mut FilterRecorder,
    state: &DecodeState,
    win: &mut RowWindow,
    filter_id: usize,
    file_row_offset: i64,
    pred: &VirtualPredicate,
) -> Result<()> {
    run_virtual_pred_filter_with_mode(
        stats,
        state,
        win,
        filter_id,
        file_row_offset,
        pred,
        SampleMode::Standalone,
    )
}

pub(super) fn run_virtual_pred_filter_with_mode(
    stats: &mut FilterRecorder,
    state: &DecodeState,
    win: &mut RowWindow,
    filter_id: usize,
    file_row_offset: i64,
    pred: &VirtualPredicate,
    mode: SampleMode,
) -> Result<()> {
    let rows_in = win.sel.selected_count() as u64;
    match &pred.kind {
        VirtualPredicateKind::AlwaysTrue => {
            stats.record_sample_with_mode(filter_id, rows_in, rows_in, rows_in, 0, mode);
            return Ok(());
        }
        VirtualPredicateKind::AlwaysFalse => {
            state.clear_window_selection(win);
            stats.record_sample_with_mode(filter_id, rows_in, 0, rows_in, 0, mode);
            return Ok(());
        }
        VirtualPredicateKind::Ord(_) => {}
    }

    let start = Instant::now();
    let VirtualPredicateKind::Ord(ord) = &pred.kind else {
        unreachable!("AlwaysTrue/AlwaysFalse returned above");
    };
    match pred.target {
        VirtualColumnKind::RowGroupIndex => {
            let rg_i64 = checked_row_group_index(state.row_group)?;
            if !ord.matches_i64(rg_i64) {
                state.clear_window_selection(win);
            }
        }
        VirtualColumnKind::RowNumber { offset } => {
            eval_row_number_ord_on_window(state, win, file_row_offset, offset, ord)?;
        }
    }
    stats.record_window_sample_with_mode(win, filter_id, rows_in, rows_in, start, mode);
    Ok(())
}

/// Evaluates an `OrdPredicate<i64>` targeting `VirtualColumnKind::RowNumber { offset }`
/// directly against `win.sel` using checked window coordinates.
fn eval_row_number_ord_on_window(
    state: &DecodeState,
    win: &mut RowWindow,
    file_row_offset: i64,
    offset: i64,
    ord: &OrdPredicate<i64>,
) -> Result<()> {
    let view = win.sel.as_view();
    let Some(bounds) = view.selected_bounds() else {
        return Ok(());
    };
    let Some(base) =
        checked_window_row_base(state.row_group, file_row_offset, offset, win.rg_start, view)?
    else {
        return Ok(());
    };
    let min_val = base + bounds.start as i64;
    let max_val = base + (bounds.end - 1) as i64;
    let len = win.sel.len();
    let drop_all = |win: &mut RowWindow| {
        state.clear_window_selection(win);
    };

    let keep_match = !ord.is_negated();
    match ord {
        OrdPredicate::Eq(target) | OrdPredicate::NotEq(target) => {
            if *target < min_val || *target > max_val {
                if keep_match {
                    drop_all(win);
                }
                return Ok(());
            }
            let hit = (i128::from(*target) - i128::from(base)) as usize;
            if !win.sel.any_selected_in(hit..hit + 1) {
                if keep_match {
                    drop_all(win);
                }
                return Ok(());
            }
            if win.sel.selected_count() == 1 {
                if !keep_match {
                    drop_all(win);
                }
                return Ok(());
            }
            let mask =
                build_row_number_hits_mask(len, base, std::slice::from_ref(target), keep_match);
            state.apply_window_mask(win, mask.mask())?;
        }
        OrdPredicate::Range { lower, upper } => {
            let lo_val = lower.map_or(min_val, |l| l.max(min_val));
            let hi_val = upper.map_or(max_val, |u| u.min(max_val));
            if lo_val > hi_val {
                drop_all(win);
                return Ok(());
            }
            if lo_val == min_val && hi_val == max_val {
                return Ok(());
            }
            let lo = (i128::from(lo_val) - i128::from(base)) as usize;
            let hi = (i128::from(hi_val) - i128::from(base)) as usize;
            if !win.sel.any_selected_in(lo..hi + 1) {
                drop_all(win);
                return Ok(());
            }
            let mut bb = BitBuilder::new(len);
            bb.append_n(lo, false);
            bb.append_n(hi + 1 - lo, true);
            bb.append_n(len - (hi + 1), false);
            state.apply_window_mask(win, bb.finish_bit_buf().mask())?;
        }
        OrdPredicate::In(sorted) | OrdPredicate::NotIn(sorted) => {
            let lo_pos = sorted.partition_point(|&v| v < min_val);
            let hi_pos = lo_pos + sorted[lo_pos..].partition_point(|&v| v <= max_val);
            let hits = &sorted[lo_pos..hi_pos];
            if hits.is_empty() {
                if keep_match {
                    drop_all(win);
                }
                return Ok(());
            }
            if hits.len() == bounds.end - bounds.start {
                if !keep_match {
                    drop_all(win);
                }
                return Ok(());
            }
            let mask = build_row_number_hits_mask(len, base, hits, keep_match);
            state.apply_window_mask(win, mask.mask())?;
        }
    }
    Ok(())
}

/// Builds a window-length bitmask marking each sorted, unique `v` in `hits`
/// (guaranteed to lie within `base..base + len`) with `match_hit` and all
/// other positions with `!match_hit`.
fn build_row_number_hits_mask(len: usize, base: i64, hits: &[i64], match_hit: bool) -> BitBuf {
    let mut bb = BitBuilder::new(len);
    let mut cursor = 0usize;
    let base_i128 = i128::from(base);
    for &v in hits {
        let idx = (i128::from(v) - base_i128) as usize;
        debug_assert!(idx >= cursor && idx < len);
        bb.append_n(idx - cursor, !match_hit);
        bb.append(match_hit);
        cursor = idx + 1;
    }
    bb.append_n(len - cursor, !match_hit);
    bb.finish_bit_buf()
}

/// Executes one active zero-I/O virtual filter `prog` on `win`, borrowing
/// `FilterRuntime` fields disjointly from `self.plan.scan_plan`.
#[expect(
    clippy::too_many_arguments,
    reason = "borrows FilterRuntime fields disjointly from chain.plan"
)]
pub(super) fn run_zero_io_virtual_prog(
    stats: &mut FilterRecorder,
    dynamic_generations: &mut [Option<u64>],
    prior_feedback: &mut [FilterFeedback],
    bindings: &[FilterBinding],
    residual_plans: &[Option<ResidualPlan>],
    window_plans: &[Option<Arc<WindowExprPlan>>],
    file_row_offset: i64,
    state: &DecodeState,
    win: &mut RowWindow,
    prog: &CompiledFilter,
    dynamic_gen_changed: &mut bool,
) -> Result<()> {
    match prog {
        CompiledFilter::VirtualPredicate { id, pred } => {
            run_virtual_pred_filter(stats, state, win, *id, file_row_offset, pred)?;
        }
        CompiledFilter::VirtualDynamic { id, source, .. } => {
            let id = *id;
            let snapshot = source.snapshot();
            *dynamic_gen_changed |= refresh_dynamic_generation(
                dynamic_generations,
                &mut stats.rg_adaptive,
                prior_feedback,
                id,
                snapshot.generation,
            );

            // Never cache an empty snapshot across the row group.
            let compiled = prog.compile_virtual_dynamic_snapshot(&snapshot)?;
            if let Some(compiled) = compiled {
                run_virtual_pred_filter(stats, state, win, id, file_row_offset, &compiled)?;
            } else {
                let rows_in = win.sel.selected_count() as u64;
                stats.record_sample(id, rows_in, rows_in, rows_in, 0);
            }
        }
        CompiledFilter::VirtualColumn { id, target, filter } => {
            let rows_in = win.sel.selected_count() as u64;
            let start = Instant::now();
            let col = materialize_virtual_column(
                *target,
                state.row_group,
                file_row_offset,
                win.rg_start,
                win.sel.as_view(),
            )?;
            let mask = run_column_filter(&col, &IrType::Int64, None, filter.as_ref())?;
            state.apply_selected_mask(win, mask.mask())?;
            stats.record_window_sample(win, *id, rows_in, rows_in, start);
        }
        CompiledFilter::Expr { id, .. } => {
            if let Some(ov) = residual_plans.get(*id).and_then(Option::as_ref) {
                match ov {
                    ResidualPlan::VirtualPredicate(pred) => {
                        return run_virtual_pred_filter(
                            stats,
                            state,
                            win,
                            *id,
                            file_row_offset,
                            pred,
                        );
                    }
                    ResidualPlan::Conjunction { terms, col_indices } => {
                        if !col_indices.is_empty() {
                            return Err(ParquetError::general(
                                "Zero-I/O virtual expression filter unexpectedly bound physical columns",
                            ));
                        }
                        for (idx, term) in terms.iter().enumerate() {
                            if win.sel.is_empty() {
                                break;
                            }
                            let PredicateTerm::Virtual(pred) = term else {
                                return Err(ParquetError::general(
                                    "Zero-I/O virtual conjunction contained a physical predicate",
                                ));
                            };
                            run_virtual_pred_filter_with_mode(
                                stats,
                                state,
                                win,
                                *id,
                                file_row_offset,
                                pred,
                                SampleMode::SubStep {
                                    is_first_sub: idx == 0,
                                },
                            )?;
                        }
                        return Ok(());
                    }
                    ResidualPlan::Predicate { .. } => {
                        return Err(ParquetError::general(
                            "Zero-I/O virtual expression filter unexpectedly bound physical columns",
                        ));
                    }
                    ResidualPlan::Compound(c) => {
                        if !c.col_indices.is_empty() {
                            return Err(ParquetError::general(
                                "Zero-I/O virtual expression filter unexpectedly bound physical columns",
                            ));
                        }
                        let rows_in = win.sel.selected_count() as u64;
                        let start = Instant::now();
                        let mask = eval_virtual_window_expr(
                            &c.plan,
                            state.row_group,
                            file_row_offset,
                            win.rg_start,
                            &win.sel,
                        )?;
                        state.apply_selected_mask(win, mask.mask())?;
                        stats.record_window_sample(win, *id, rows_in, rows_in, start);
                        return Ok(());
                    }
                }
            }
            let FilterBinding::Expr { col_indices, .. } = &bindings[*id] else {
                return Err(ParquetError::general("Expr filter binding mismatch"));
            };
            if !col_indices.is_empty() {
                return Err(ParquetError::general(
                    "Zero-I/O virtual expression filter unexpectedly bound physical columns",
                ));
            }
            let window_plan = window_plans
                .get(*id)
                .and_then(Option::as_deref)
                .ok_or_else(|| ParquetError::general("Missing virtual window expression plan"))?;
            let rows_in = win.sel.selected_count() as u64;
            let start = Instant::now();
            let mask = eval_virtual_window_expr(
                window_plan,
                state.row_group,
                file_row_offset,
                win.rg_start,
                &win.sel,
            )?;
            state.apply_selected_mask(win, mask.mask())?;
            stats.record_window_sample(win, *id, rows_in, rows_in, start);
        }
        CompiledFilter::Batch {
            id,
            columns,
            filter,
        } => {
            let FilterBinding::Batch {
                schema,
                col_indices,
            } = &bindings[*id]
            else {
                return Err(ParquetError::general("Batch filter binding mismatch"));
            };
            if !col_indices.is_empty() {
                return Err(ParquetError::general(
                    "Zero-I/O virtual batch filter unexpectedly bound physical columns",
                ));
            }
            let rows_in = win.sel.selected_count() as u64;
            let start = Instant::now();
            debug_assert_eq!(columns.virtual_cols.len(), schema.fields().len());
            let mut cols = Vec::with_capacity(columns.virtual_cols.len());
            let view = win.sel.as_view();
            for &kind in &columns.virtual_cols {
                cols.push(materialize_virtual_column(
                    kind,
                    state.row_group,
                    file_row_offset,
                    win.rg_start,
                    view,
                )?);
            }
            let batch = IrBatch::try_new(Arc::clone(schema), cols, win.sel.selected_count())?;
            let mask = run_batch_filter(&batch, filter.as_ref())?;
            state.apply_selected_mask(win, mask.mask())?;
            stats.record_window_sample(win, *id, rows_in, rows_in, start);
        }
        CompiledFilter::Predicate { .. }
        | CompiledFilter::Dynamic { .. }
        | CompiledFilter::Column { .. } => {
            unreachable!("non-virtual filter passed to run_zero_io_virtual_prog");
        }
    }
    Ok(())
}
