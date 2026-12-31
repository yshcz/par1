//! Applies filters to a window of rows and tracks which rows survive.
//!
//! Filters on virtual columns alone can run before the reader requests
//! stored values. A filter that needs both kinds of columns receives
//! them together for the same selected rows.
//!
//! With adaptive ordering, the decoder uses the cost and number of rows
//! removed by earlier checks to decide which filters to try first.

mod plan;
mod recorder;
mod selection;
mod single;

use std::sync::Arc;
use std::time::Instant;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::FooterView;
use par1_ir::bitmap::BitBuilder;
use par1_ir::buffer::BufPool;
use par1_ir::schema::{BinaryLayout, IrType};
use par1_ir::{BitBuf, IrBatch, Validity};

use super::binding::FilterBinding;
use super::state::DecodeState;
use super::virtual_columns::{
    checked_row_group_index, checked_window_row_base, materialize_virtual_column,
};
use super::window::{RowWindow, WindowColumn};
use crate::adaptive::{AdaptiveFeedback, FilterFeedback, FilterMetrics, rank_adaptive_filters};
use crate::file::footer::RowGroupChunkCache;
use crate::filter::FilterOrder;
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::eval::materialized::{run_batch_filter, run_column_filter, struct_leaf};
use crate::filter::predicate::{OrdPredicate, VirtualPredicate, VirtualPredicateKind};
use crate::page_filter::filter_dict_hook;
use crate::selection::WindowSelection;
use crate::settings::VirtualColumnKind;
use crate::transform::{compact_column, compact_shared_column, compact_validity};
pub(crate) use plan::RowGroupFilterPlan;
#[cfg(test)]
pub(crate) use plan::cold_filter_keys;
use plan::cold_filter_keys as compute_cold_filter_keys;
use recorder::{FilterRecorder, refresh_dynamic_generation};
use single::{ColumnFilterSpec, run_compiled_pred_filter, run_single_column_filter};

#[inline]
pub(super) fn is_view_ir_type(ty: &IrType) -> bool {
    matches!(ty, IrType::Utf8View) || ty.binary_layout() == Some(BinaryLayout::BinaryView)
}

/// Active filter chain together with its per-row-group counters, adaptive
/// feedback, and dynamic-filter generation snapshots.
#[derive(Debug)]
pub(crate) struct FilterRuntime {
    pub(crate) plan: RowGroupFilterPlan,
    pub(super) stats: FilterRecorder,
    /// File-global 0-based starting row index of this row group (`0` when no
    /// row-number filter is active).
    file_row_offset: i64,
    /// Last observed `DynamicPredicateSource::generation()` per filter index, captured
    /// alongside `prior_feedback` before chunk I/O so later generation bumps
    /// invalidate stale priors before the first window runs.
    dynamic_generations: Vec<Option<u64>>,
    /// Number of filtered windows processed in this row group (controls
    /// periodic reordering cadence under [`FilterOrder::Adaptive`]).
    windows_filtered: u64,
    /// Whether at least one active zero-I/O virtual filter can run before
    /// fetching physical filter leaves under on-demand (`FilterFirst`) reads.
    has_active_zero_io_virtual: bool,
    /// Whether a dynamic filter generation advanced during a pre-I/O virtual
    /// pass on a window that continues through physical filters, so adaptive
    /// reranking runs once the window completes.
    pending_rerank: bool,
}

/// Returns whether `prog` evaluates solely over synthesized virtual columns
/// without reading any physical Parquet leaf.
#[inline]
fn is_zero_io_virtual_prog(prog: &CompiledFilter, binding: &FilterBinding) -> bool {
    match prog {
        CompiledFilter::VirtualPredicate { .. }
        | CompiledFilter::VirtualDynamic { .. }
        | CompiledFilter::VirtualColumn { .. } => true,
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

impl FilterRuntime {
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor taking per-RG scan context and chunk cache"
    )]
    pub(crate) fn new(
        plan: Arc<ScanFilterPlan>,
        skip_filter: Vec<bool>,
        bindings: Arc<[FilterBinding]>,
        footer: FooterView<'_>,
        row_group: usize,
        file_row_offset: i64,
        rg_chunks: &mut RowGroupChunkCache,
        adaptive: &AdaptiveFeedback,
    ) -> Result<Self> {
        let n = plan.filters().len();
        let dynamic_generations: Vec<Option<u64>> = plan
            .filters()
            .iter()
            .map(CompiledFilter::dynamic_generation)
            .collect();
        let (cold_keys, prior_feedback, run_order) = if plan.order() == FilterOrder::Adaptive {
            let cold_keys = compute_cold_filter_keys(&plan, footer, row_group, rg_chunks)?;
            let run_order = adaptive.rank_filters(&cold_keys);
            let prior = if adaptive.filters().len() == n {
                adaptive.filters().to_vec()
            } else {
                vec![FilterFeedback::default(); n]
            };
            (cold_keys, prior, run_order)
        } else {
            (Vec::new(), Vec::new(), (0..n).collect())
        };
        let has_active_zero_io_virtual = if plan.order() == FilterOrder::Adaptive {
            plan.filters().iter().any(|prog| {
                !skip_filter[prog.id()] && is_zero_io_virtual_prog(prog, &bindings[prog.id()])
            })
        } else {
            run_order
                .iter()
                .map(|&idx| &plan.filters()[idx])
                .find(|prog| !skip_filter[prog.id()])
                .is_some_and(|prog| is_zero_io_virtual_prog(prog, &bindings[prog.id()]))
        };
        Ok(Self {
            plan: RowGroupFilterPlan {
                scan_plan: plan,
                skip_filter,
                bindings,
                cold_keys,
                prior_feedback,
                run_order,
            },
            stats: FilterRecorder {
                metrics: vec![FilterMetrics::default(); n],
                input_rows: vec![0; n],
                rg_adaptive: vec![FilterFeedback::default(); n],
            },
            file_row_offset,
            dynamic_generations,
            windows_filtered: 0,
            has_active_zero_io_virtual,
            pending_rerank: false,
        })
    }

    /// Whether the active execution order holds at least one filter.
    #[inline]
    pub(super) fn has_filters(&self) -> bool {
        !self.plan.run_order.is_empty()
    }

    /// Whether any active zero-I/O virtual filter is eligible to run before
    /// fetching physical filter leaves under on-demand (`FilterFirst`) reads.
    #[inline]
    pub(super) fn has_active_zero_io_virtual_filters(&self) -> bool {
        self.has_active_zero_io_virtual
    }
}

/// Runs eligible zero-I/O virtual filters on `win` before requesting physical
/// filter leaves under on-demand (`FilterFirst`) reads.
///
/// Under [`FilterOrder::Adaptive`], partitions active zero-I/O virtual filters
/// ahead of physical filters at clean window start so all active zero-I/O
/// virtual filters run before physical filter I/O. Under [`FilterOrder::Fixed`],
/// runs only the leading active zero-I/O virtual prefix up to the first active
/// physical filter so callback invocation order is preserved.
///
/// Advances `win.filter_progress` as each virtual filter completes, so a later
/// `NeedLeaves` suspend/resume or physical short-read split never re-runs
/// completed virtual filters. When this pass finishes filtering `win` (either
/// by eliminating all rows or because no active physical filter remains),
/// records payload-page survival and pre-LIMIT filter metrics once.
pub(super) fn run_virtual_prepass(
    state: &mut DecodeState,
    filters: Option<&mut FilterRuntime>,
    win: &mut RowWindow,
) -> Result<()> {
    let Some(filters) = filters else {
        return Ok(());
    };
    if !win.filters_done() && filters.has_active_zero_io_virtual_filters() {
        filters.run_zero_io_virtual_prepass(state, win)?;
    }
    if win.filters_done() {
        state.record_payload_pages_for_window(win);
        state.record_filtered_window_metrics(win);
    }
    Ok(())
}

/// Runs active filters on `win` if any remain, borrowing `filters` and `state`
/// disjointly, records pre/post-filter payload page survival and pre-LIMIT
/// filter metrics once filters finish, and updates [`FilterOrder::Adaptive`]
/// order at clean window boundaries.
pub(super) fn run_filters(
    state: &mut DecodeState,
    filters: Option<&mut FilterRuntime>,
    win: &mut RowWindow,
    pool: Option<&mut BufPool>,
) -> Result<()> {
    let Some(filters) = filters else {
        return Ok(());
    };
    if !win.filters_done() {
        filters.run_window(state, win, pool)?;
    }
    if win.filters_done() {
        state.record_payload_pages_for_window(win);
        state.record_filtered_window_metrics(win);
    }
    Ok(())
}

/// Evaluates a compiled virtual-column predicate on `win` without
/// materializing a column, using O(1) whole-window keep/drop fast paths
/// before building a packed mask for partial windows.
fn run_virtual_pred_filter(
    stats: &mut FilterRecorder,
    state: &DecodeState,
    win: &mut RowWindow,
    filter_id: usize,
    file_row_offset: i64,
    pred: &VirtualPredicate,
) -> Result<()> {
    let rows_in = win.sel.selected_count() as u64;
    match &pred.kind {
        VirtualPredicateKind::AlwaysTrue => {
            stats.record_sample(filter_id, rows_in, rows_in, rows_in, 0);
            return Ok(());
        }
        VirtualPredicateKind::AlwaysFalse => {
            win.sel = WindowSelection::None(win.sel.len());
            drop_selected_columns(win);
            stats.record_sample(filter_id, rows_in, 0, rows_in, 0);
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
                win.sel = WindowSelection::None(win.sel.len());
                drop_selected_columns(win);
            }
        }
        VirtualColumnKind::RowNumber { offset } => {
            eval_row_number_ord_on_window(state, win, file_row_offset, offset, ord)?;
        }
    }
    stats.record_window_sample(win, filter_id, rows_in, rows_in, start);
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
        win.sel = WindowSelection::None(len);
        drop_selected_columns(win);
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
fn run_zero_io_virtual_prog(
    stats: &mut FilterRecorder,
    dynamic_generations: &mut [Option<u64>],
    prior_feedback: &mut [FilterFeedback],
    bindings: &[FilterBinding],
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

impl FilterRuntime {
    /// Refreshes generations of all `Dynamic` and `VirtualDynamic` filters in
    /// `self.plan.scan_plan`, invalidating stale feedback for any that advanced.
    fn refresh_all_dynamic_generations(&mut self) -> bool {
        let mut changed = false;
        for prog in self.plan.scan_plan.filters() {
            if let Some(generation) = prog.dynamic_generation() {
                changed |= refresh_dynamic_generation(
                    &mut self.dynamic_generations,
                    &mut self.stats.rg_adaptive,
                    &mut self.plan.prior_feedback,
                    prog.id(),
                    generation,
                );
            }
        }
        changed
    }

    /// Stably partitions active zero-I/O virtual filters ahead of physical
    /// filters in `self.plan.run_order` so on-demand `FilterFirst` runs all
    /// active zero-I/O virtual filters before requesting physical filter
    /// leaves, while preserving adaptive ordering within each group.
    fn partition_zero_io_virtual_first(&mut self) {
        let filters = self.plan.scan_plan.filters();
        let bindings = &self.plan.bindings;
        let skip = &self.plan.skip_filter;
        let mut seen_physical = false;
        let mut needs_partition = false;
        for &idx in &self.plan.run_order {
            let prog = &filters[idx];
            if skip[prog.id()] {
                continue;
            }
            if is_zero_io_virtual_prog(prog, &bindings[prog.id()]) {
                if seen_physical {
                    needs_partition = true;
                    break;
                }
            } else {
                seen_physical = true;
            }
        }
        if !needs_partition {
            return;
        }
        let mut virt = Vec::with_capacity(self.plan.run_order.len());
        let mut phys = Vec::with_capacity(self.plan.run_order.len());
        for &idx in &self.plan.run_order {
            let prog = &filters[idx];
            if !skip[prog.id()] && is_zero_io_virtual_prog(prog, &bindings[prog.id()]) {
                virt.push(idx);
            } else {
                phys.push(idx);
            }
        }
        virt.extend(phys);
        self.plan.run_order = virt;
    }

    /// Records completion of one fully-filtered window and triggers periodic
    /// adaptive reranking when eligible.
    fn finish_filtered_window(&mut self, state: &DecodeState, dynamic_gen_changed: bool) {
        let should_rerank = dynamic_gen_changed || self.pending_rerank;
        self.pending_rerank = false;
        self.windows_filtered = self.windows_filtered.saturating_add(1);
        if should_rerank || self.windows_filtered <= 2 || self.windows_filtered.is_multiple_of(4) {
            self.rerank_filters(state);
        }
    }

    /// Re-ranks `self.plan.run_order` under [`FilterOrder::Adaptive`] from
    /// this row group's feedback, falling back to the prior feedback of filters
    /// without enough samples yet. Does nothing for fixed order, a single
    /// filter, or while a queued window is mid-way through filtering.
    fn rerank_filters(&mut self, state: &DecodeState) {
        let num_filters = self.plan.run_order.len();
        if self.plan.scan_plan.order() != FilterOrder::Adaptive
            || num_filters <= 1
            || !state.can_reorder_filters()
        {
            return;
        }
        let effective: Vec<FilterFeedback> = (0..num_filters)
            .map(|i| {
                if self.stats.rg_adaptive[i].has_min_samples() {
                    self.stats.rg_adaptive[i]
                } else {
                    self.plan.prior_feedback.get(i).copied().unwrap_or_default()
                }
            })
            .collect();
        self.plan.run_order = rank_adaptive_filters(&self.plan.cold_keys, &effective);
    }

    /// Runs the leading zero-I/O virtual prefix of `self.plan.run_order` on
    /// `win` before physical filter I/O under on-demand (`FilterFirst`) reads,
    /// stopping at the first active physical filter.
    fn run_zero_io_virtual_prepass(
        &mut self,
        state: &DecodeState,
        win: &mut RowWindow,
    ) -> Result<()> {
        let num_filters = self.plan.run_order.len();
        let mut dynamic_gen_changed = false;

        if win.next_filter_pos() == Some(0) {
            dynamic_gen_changed = self.refresh_all_dynamic_generations();
            if dynamic_gen_changed {
                self.rerank_filters(state);
            }
            if self.plan.scan_plan.order() == FilterOrder::Adaptive && state.can_reorder_filters() {
                self.partition_zero_io_virtual_first();
            }
        }

        while let Some(pos) = win.next_filter_pos() {
            if win.sel.is_empty() {
                win.mark_filters_done();
                break;
            }
            let filter_idx = self.plan.run_order[pos];
            let prog = &self.plan.scan_plan.filters()[filter_idx];
            if self.plan.skip_filter[prog.id()] {
                win.advance_filter(num_filters);
                continue;
            }
            if !is_zero_io_virtual_prog(prog, &self.plan.bindings[prog.id()]) {
                break;
            }
            run_zero_io_virtual_prog(
                &mut self.stats,
                &mut self.dynamic_generations,
                &mut self.plan.prior_feedback,
                &self.plan.bindings,
                self.file_row_offset,
                state,
                win,
                prog,
                &mut dynamic_gen_changed,
            )?;
            win.advance_filter(num_filters);
        }

        if win.filters_done() {
            self.finish_filtered_window(state, dynamic_gen_changed);
        } else if dynamic_gen_changed {
            self.pending_rerank = true;
        }
        Ok(())
    }

    /// Runs active filters on `win` starting at `win.next_filter_pos()`,
    /// preserving `FilterOrder::Fixed` registration order, snapshotting
    /// `DynamicPredicateSource` at window start, sharing decoded columns in
    /// `win.columns`, measuring execution time excluding column decode and
    /// initialization overhead, and periodically reordering under
    /// `FilterOrder::Adaptive`.
    fn run_window(
        &mut self,
        state: &mut DecodeState,
        win: &mut RowWindow,
        mut pool: Option<&mut BufPool>,
    ) -> Result<()> {
        let num_filters = self.plan.run_order.len();
        let mut dynamic_gen_changed = false;

        // Before running window filters from scratch, check if any
        // DynamicPredicateSource generation advanced since setup or the prior window
        // (e.g. during chunk I/O or after hand-off) so stale prior stats are
        // invalidated before selecting window 0's execution order.
        if win.next_filter_pos() == Some(0) {
            dynamic_gen_changed = self.refresh_all_dynamic_generations();
            if dynamic_gen_changed {
                self.rerank_filters(state);
            }
        }

        while let Some(pos) = win.next_filter_pos() {
            if win.sel.is_empty() {
                win.mark_filters_done();
                break;
            }
            let filter_idx = self.plan.run_order[pos];
            let prog = &self.plan.scan_plan.filters()[filter_idx];
            if self.plan.skip_filter[prog.id()] {
                win.advance_filter(num_filters);
                continue;
            }
            match prog {
                CompiledFilter::Predicate { id, pred: compiled } => {
                    let (col_idx, struct_path) = self.plan.single_binding(*id)?;
                    run_compiled_pred_filter(
                        &mut self.stats,
                        &self.plan,
                        state,
                        win,
                        *id,
                        0,
                        col_idx,
                        struct_path,
                        compiled,
                        pool.as_deref_mut(),
                    )?;
                }
                CompiledFilter::Dynamic { id, source, .. } => {
                    let id = *id;
                    // One snapshot per window run: its generation keys the
                    // cached dictionary masks, so it must come from the same
                    // read as the predicate it stands for.
                    let snapshot = source.snapshot();
                    dynamic_gen_changed |= refresh_dynamic_generation(
                        &mut self.dynamic_generations,
                        &mut self.stats.rg_adaptive,
                        &mut self.plan.prior_feedback,
                        id,
                        snapshot.generation,
                    );

                    // Never cache an empty snapshot across the row group.
                    let compiled = prog.compile_dynamic_snapshot(&snapshot)?;
                    if let Some(compiled) = compiled {
                        let (col_idx, struct_path) = self.plan.single_binding(id)?;
                        run_compiled_pred_filter(
                            &mut self.stats,
                            &self.plan,
                            state,
                            win,
                            id,
                            snapshot.generation,
                            col_idx,
                            struct_path,
                            &compiled,
                            pool.as_deref_mut(),
                        )?;
                    } else {
                        let rows_in = win.sel.selected_count() as u64;
                        self.stats.record_sample(id, rows_in, rows_in, rows_in, 0);
                    }
                }
                CompiledFilter::Column { id, filter, target } => {
                    let (col_idx, struct_path) = self.plan.single_binding(*id)?;
                    // Run once on the dictionary page rather than per window.
                    // A hook on Dictionary(K, V) expects the full dictionary
                    // layout, not just the values column.
                    let allow_dict = state.dictionary_pruning
                        && !matches!(state.columns[col_idx].ir_type, IrType::Dict { .. });
                    let spec = ColumnFilterSpec {
                        filter_id: *id,
                        dict_generation: 0,
                        col_idx,
                        struct_path,
                        try_offload: allow_dict,
                        allow_dict,
                        exclusive_skip_denom: 8,
                        select_denom: 2,
                    };
                    run_single_column_filter(
                        &mut self.stats,
                        &self.plan,
                        state,
                        win,
                        spec,
                        pool.as_deref_mut(),
                        |decoder, col_ty, sel, dict, _| {
                            let dict = dict.expect("dictionary offload enabled for column hook");
                            let step = filter_dict_hook(
                                decoder,
                                sel,
                                &dict,
                                filter.passes_null(),
                                &mut |dict_col| {
                                    run_column_filter(dict_col, col_ty, None, filter.as_ref())
                                },
                            )?;
                            Ok((step, false))
                        },
                        |arr| run_column_filter(arr, &target.data_type, None, filter.as_ref()),
                        |arr, sel| {
                            let leaf = struct_leaf(arr, struct_path)?;
                            let rows_in = sel.selected_count() as u64;
                            if sel.is_all() {
                                let mask = run_column_filter(
                                    leaf.column(),
                                    &target.data_type,
                                    leaf.ancestor_mask(),
                                    filter.as_ref(),
                                )?;
                                Ok((mask, false, rows_in))
                            } else {
                                let compact_leaf =
                                    compact_column(leaf.column().clone(), &target.data_type, sel)?;
                                let compact_ancestor = if let Some(mask) = leaf.ancestor_mask() {
                                    match Validity::from_mask(mask)? {
                                        Some(v) => compact_validity(v, sel)?,
                                        None => None,
                                    }
                                } else {
                                    None
                                };
                                let rel_mask = run_column_filter(
                                    &compact_leaf,
                                    &target.data_type,
                                    compact_ancestor.as_ref().map(Validity::mask),
                                    filter.as_ref(),
                                )?;
                                Ok((rel_mask, true, rows_in))
                            }
                        },
                    )?;
                }
                CompiledFilter::VirtualPredicate { .. }
                | CompiledFilter::VirtualDynamic { .. }
                | CompiledFilter::VirtualColumn { .. } => {
                    run_zero_io_virtual_prog(
                        &mut self.stats,
                        &mut self.dynamic_generations,
                        &mut self.plan.prior_feedback,
                        &self.plan.bindings,
                        self.file_row_offset,
                        state,
                        win,
                        prog,
                        &mut dynamic_gen_changed,
                    )?;
                }
                CompiledFilter::Batch {
                    id,
                    columns,
                    filter,
                } => {
                    let FilterBinding::Batch {
                        schema,
                        col_indices,
                    } = &self.plan.bindings[*id]
                    else {
                        return Err(ParquetError::general("Batch filter binding mismatch"));
                    };
                    if !col_indices.is_empty()
                        && !state.prepare_filter_columns(
                            &self.plan,
                            win,
                            col_indices,
                            true,
                            2,
                            pool.as_deref_mut(),
                        )?
                    {
                        win.mark_filters_done();
                        break;
                    }
                    let rows_in = win.sel.selected_count() as u64;
                    let start = Instant::now();
                    debug_assert_eq!(
                        col_indices.len() + columns.virtual_cols.len(),
                        schema.fields().len()
                    );
                    let mut cols = Vec::with_capacity(schema.fields().len());
                    for (&c, field) in col_indices.iter().zip(schema.fields()) {
                        let col = match &win.columns[c] {
                            WindowColumn::Dense(col) => {
                                compact_shared_column(col, field.data_type(), &win.sel)?
                            }
                            WindowColumn::Selected { col, rel_pos } => {
                                debug_assert!(rel_pos.is_none());
                                debug_assert_eq!(col.len(), win.sel.selected_count());
                                col.clone()
                            }
                            WindowColumn::Undecoded | WindowColumn::Consumed => {
                                unreachable!("Batch column decoded")
                            }
                        };
                        cols.push(col);
                    }
                    if !columns.virtual_cols.is_empty() {
                        let view = win.sel.as_view();
                        for &kind in &columns.virtual_cols {
                            cols.push(materialize_virtual_column(
                                kind,
                                state.row_group,
                                self.file_row_offset,
                                win.rg_start,
                                view,
                            )?);
                        }
                    }
                    let batch =
                        IrBatch::try_new(Arc::clone(schema), cols, win.sel.selected_count())?;
                    let mask = run_batch_filter(&batch, filter.as_ref())?;
                    state.apply_selected_mask(win, mask.mask())?;
                    self.stats
                        .record_window_sample(win, *id, rows_in, rows_in, start);
                }
            }
            win.advance_filter(num_filters);
        }

        self.finish_filtered_window(state, dynamic_gen_changed);

        Ok(())
    }
}

/// Drops any `WindowColumn::Selected` entries once `win.sel` becomes empty.
pub(super) fn drop_selected_columns(win: &mut RowWindow) {
    for col in &mut win.columns {
        if matches!(col, WindowColumn::Selected { .. }) {
            *col = WindowColumn::Consumed;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
    use std::sync::{Arc, Mutex};

    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata,
    };
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::buffer::IrBuf;
    use par1_ir::schema::read::{ReadSchemaOptions, parquet_to_schema};
    use par1_ir::schema::{IrField, IrSchema, IrType};
    use par1_ir::{IrColumn, IrData};

    use super::{FilterRuntime, run_filters, run_virtual_prepass};
    use crate::adaptive::{AdaptiveFeedback, ColdStartKey, FilterFeedback, rank_adaptive_filters};
    use crate::decode::binding::{BoundColumn, FilterBinding};
    use crate::decode::output::OutputPlan;
    use crate::decode::row_group::{RowGroupDecoder, RowGroupDecoderConfig};
    use crate::decode::state::DecodeState;
    use crate::decode::window::{FilterProgress, RowWindow, WindowColumn};
    use crate::file::ParquetFooter;
    use crate::file::footer::RowGroupChunkCache;
    use crate::filter::compile::ScanFilterPlan;
    use crate::filter::predicate::CompileContext;
    use crate::filter::{
        DynamicPredicateSource, FilterOrder, ScalarValue, ScanFilter, ValuePredicate, col,
        row_group_index, row_number,
    };
    use crate::selection::{RowSelection, WindowSelection};
    use crate::settings::VirtualColumn;
    use crate::value::ChunkOptions;

    fn feedback(rows_in: u64, rows_out: u64, run_nanos: u64) -> FilterFeedback {
        let mut fb = FilterFeedback::default();
        fb.add_window(rows_in, rows_out, rows_in, run_nanos);
        fb
    }

    struct MutableDyn {
        generation: AtomicU64,
        pred: Mutex<Option<ValuePredicate>>,
    }

    impl MutableDyn {
        fn new(pred: Option<ValuePredicate>) -> Arc<Self> {
            Arc::new(Self {
                generation: AtomicU64::new(0),
                pred: Mutex::new(pred),
            })
        }

        fn set(&self, pred: Option<ValuePredicate>) {
            let mut slot = self.pred.lock().unwrap();
            *slot = pred;
            self.generation.fetch_add(1, AtomicOrdering::Release);
        }
    }

    impl DynamicPredicateSource for MutableDyn {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            let pred = self.pred.lock().unwrap();
            crate::filter::PredicateSnapshot::new(
                self.generation.load(AtomicOrdering::Acquire),
                pred.clone(),
            )
        }

        fn generation(&self) -> u64 {
            self.generation.load(AtomicOrdering::Acquire)
        }
    }

    fn test_virtual_fixture(
        row_counts: &[i64],
    ) -> (ParquetFooter, crate::settings::ResolvedColumns) {
        let c0 = PrimitiveType::builder("id", PhysicalType::INT64)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap()
            .into();
        let root = GroupType::builder("root")
            .with_fields(vec![c0])
            .build()
            .unwrap();
        let schema = Arc::new(SchemaDescriptor::new(root));
        let mapping =
            parquet_to_schema(&schema, None, &ReadSchemaOptions::default(), None).unwrap();
        let rgs: Vec<RowGroupMetadata> = row_counts
            .iter()
            .map(|&n| {
                RowGroupMetadata::from_columns([ColumnChunkMetadata::default()]).with_num_rows(n)
            })
            .collect();
        let total_rows: i64 = row_counts.iter().copied().sum();
        let footer = ParquetFooter::from_decoded(
            Arc::new(DecodedFooter::new(
                FileProperties::new(2, total_rows, None, None, None),
                schema,
                rgs.into(),
            )),
            100,
        );
        let resolved = crate::settings::ResolvedColumns {
            leaves: mapping.leaves(),
            mapping,
        };
        (footer, resolved)
    }

    fn test_decode_state(row_group: usize, rg_rows: usize, with_selected_col: bool) -> DecodeState {
        let (schema, columns) = if with_selected_col {
            let schema = Arc::new(IrSchema::new(vec![IrField::new(
                "id",
                IrType::Int64,
                false,
            )]));
            let col_descr = Arc::new(par1_format::schema::ColumnDescriptor::new(
                Arc::new(
                    PrimitiveType::builder("id", PhysicalType::INT64)
                        .with_repetition(Repetition::REQUIRED)
                        .build()
                        .unwrap(),
                ),
                0,
                0,
                par1_format::schema::ColumnPath::new(vec!["id".to_string()]),
            ));
            let cols: Arc<[BoundColumn]> =
                Arc::from(vec![BoundColumn::flat(0, col_descr, IrType::Int64)]);
            (schema, cols)
        } else {
            (Arc::new(IrSchema::new(vec![])), Arc::from(Vec::new()))
        };
        let phys_count = columns.len();
        RowGroupDecoder::new(RowGroupDecoderConfig {
            row_group,
            selection: RowSelection::all(rg_rows),
            output_plan: OutputPlan::new(schema, phys_count, None),
            columns,
            batch_size: 1024,
            batch_bytes: usize::MAX,
            window_rows: 1024,
            options: ChunkOptions::default(),
            filters: None,
            leaf_page_indexes: Vec::new(),
            payload_page_indexes: Vec::new(),
            dictionary_pruning: true,
            dict_filter_budget: 0,
        })
        .state
    }

    fn build_virtual_runtime(
        footer: &ParquetFooter,
        resolved: &crate::settings::ResolvedColumns,
        vcols: &[VirtualColumn],
        filters: &[ScanFilter],
        order: FilterOrder,
        row_group: usize,
        file_row_offset: i64,
    ) -> FilterRuntime {
        let view = footer.view();
        let ctl = CompileContext {
            parquet_schema: view.schema(),
            mapping: &resolved.mapping,
            virtual_columns: vcols,
            utf8_replace: false,
            semantics: crate::settings::PredicateSemantics::new(),
        };
        let plan = Arc::new(ScanFilterPlan::compile(&ctl, filters, order).unwrap());
        let skip_filter = vec![false; plan.filters().len()];
        let bindings: Arc<[FilterBinding]> =
            Arc::from(vec![FilterBinding::Virtual; plan.filters().len()]);
        let mut chunks = RowGroupChunkCache::new();
        let adaptive = AdaptiveFeedback::default();
        FilterRuntime::new(
            plan,
            skip_filter,
            bindings,
            view,
            row_group,
            file_row_offset,
            &mut chunks,
            &adaptive,
        )
        .unwrap()
    }

    fn make_window(rg_start: usize, sel: WindowSelection, columns: Vec<WindowColumn>) -> RowWindow {
        RowWindow {
            rg_start,
            sel,
            pre_filter_sel: None,
            columns,
            filter_progress: FilterProgress::At(0),
            peeked: false,
            filter_accounted: false,
            shared_view_columns: Vec::new(),
        }
    }

    fn sparse_window_selection(len: usize, keep: &[usize]) -> WindowSelection {
        let mut bb = BitBuilder::new(len);
        for i in 0..len {
            bb.append(keep.contains(&i));
        }
        WindowSelection::from_mask(bb.finish_bit_buf().mask())
    }

    #[test]
    fn rank_adaptive_filters_keeps_tier0_virtual_ahead_of_physical() {
        // id 0: physical fixed-width filter (tier 4)
        // id 1: structured virtual filter (tier 0: VirtualPred / VirtualDynamic)
        // id 2: opaque virtual callback (tier 1: VirtualColumn / pure-virtual Batch)
        let keys = [
            ColdStartKey {
                tier: 4,
                compressed_bytes: 512,
                id: 0,
            },
            ColdStartKey {
                tier: 0,
                compressed_bytes: 0,
                id: 1,
            },
            ColdStartKey {
                tier: 1,
                compressed_bytes: 0,
                id: 2,
            },
        ];

        // Tier 0 with 0 drops (Bucket 2) still ranks ahead of a dropping
        // physical filter (Bucket 0), while opaque Tier 1 demotes behind it.
        let stats_bucket2 = [
            feedback(1000, 100, 2000),
            feedback(1000, 1000, 100),
            feedback(1000, 1000, 100),
        ];
        assert_eq!(rank_adaptive_filters(&keys, &stats_bucket2), vec![1, 0, 2]);

        // After VirtualDynamic tightening resets its feedback to unobserved
        // (Bucket 1), it still ranks ahead of a dropping physical filter.
        let stats_bucket1 = [
            feedback(1000, 100, 2000),
            FilterFeedback::default(),
            feedback(1000, 1000, 100),
        ];
        assert_eq!(rank_adaptive_filters(&keys, &stats_bucket1), vec![1, 0, 2]);
    }

    #[test]
    fn rank_adaptive_filters_orders_multiple_tier0_by_bucket() {
        let keys = [
            ColdStartKey {
                tier: 0,
                compressed_bytes: 0,
                id: 0,
            },
            ColdStartKey {
                tier: 0,
                compressed_bytes: 0,
                id: 1,
            },
            ColdStartKey {
                tier: 0,
                compressed_bytes: 0,
                id: 2,
            },
            ColdStartKey {
                tier: 4,
                compressed_bytes: 128,
                id: 3,
            },
        ];
        // id 0: Tier 0 non-dropping (Bucket 2)
        // id 1: Tier 0 unobserved (Bucket 1)
        // id 2: Tier 0 dropping (Bucket 0)
        // id 3: Tier 4 dropping (Bucket 0) -> still behind all Tier 0 filters
        let stats = [
            feedback(1000, 1000, 100),
            FilterFeedback::default(),
            feedback(1000, 200, 100),
            feedback(1000, 50, 100),
        ];
        assert_eq!(rank_adaptive_filters(&keys, &stats), vec![2, 1, 0, 3]);
    }

    #[test]
    fn filter_runtime_evaluates_static_virtual_pred_directly_on_windows() {
        let (footer, resolved) = test_virtual_fixture(&[20, 20]);
        let vcols = [
            VirtualColumn::row_number_with_offset("rn_pos", 1_000),
            VirtualColumn::row_number_with_offset("rn_neg", -50),
            VirtualColumn::row_group_index("rg"),
        ];

        // Window covers RG 1 (`file_row_offset = 20`), `rg_start = 4`, len = 10 ->
        // 0-based file rows 24..34 (`rn_pos`: 1024..1034, `rn_neg`: -26..-16).
        let run_case = |filters: &[ScanFilter],
                        sel: WindowSelection,
                        use_prepass: bool,
                        order: FilterOrder|
         -> Vec<usize> {
            let mut state = test_decode_state(1, 20, false);
            let mut rt = build_virtual_runtime(&footer, &resolved, &vcols, filters, order, 1, 20);
            assert!(rt.has_active_zero_io_virtual_filters());
            let mut win = make_window(4, sel, Vec::new());
            if use_prepass {
                run_virtual_prepass(&mut state, Some(&mut rt), &mut win).unwrap();
            } else {
                run_filters(&mut state, Some(&mut rt), &mut win, None).unwrap();
            }
            assert!(win.filters_done());
            win.sel.selected_indices().collect()
        };

        let sparse = sparse_window_selection(10, &[1, 3, 5, 7, 9]);
        let cases: &[(&str, Vec<ScanFilter>, WindowSelection, Vec<usize>)] = &[
            (
                "always_true",
                vec![row_number().is_not_null().into()],
                WindowSelection::All(10),
                (0..10).collect(),
            ),
            (
                "always_false",
                vec![row_number().is_null().into()],
                WindowSelection::All(10),
                vec![],
            ),
            (
                "rg_eq_match",
                vec![col("rg").eq(1_i64).into()],
                sparse.clone(),
                vec![1, 3, 5, 7, 9],
            ),
            (
                "rg_eq_miss",
                vec![row_group_index().eq(0_i64).into()],
                WindowSelection::All(10),
                vec![],
            ),
            (
                "rn_eq_hit",
                vec![row_number().eq(27_i64).into()],
                WindowSelection::All(10),
                vec![3],
            ),
            (
                "rn_eq_miss_out_of_window",
                vec![row_number().eq(50_i64).into()],
                WindowSelection::All(10),
                vec![],
            ),
            (
                "rn_eq_miss_unselected_sparse",
                vec![row_number().eq(26_i64).into()],
                sparse.clone(),
                vec![],
            ),
            (
                "rn_ne_partial",
                vec![row_number().ne(27_i64).into()],
                sparse.clone(),
                vec![1, 5, 7, 9],
            ),
            (
                "rn_ne_single_selected_drop",
                vec![row_number().ne(27_i64).into()],
                sparse_window_selection(10, &[3]),
                vec![],
            ),
            (
                "rn_ne_miss_out_of_window",
                vec![row_number().ne(50_i64).into()],
                sparse.clone(),
                vec![1, 3, 5, 7, 9],
            ),
            (
                "rn_ne_miss_unselected_sparse",
                vec![row_number().ne(26_i64).into()],
                sparse.clone(),
                vec![1, 3, 5, 7, 9],
            ),
            (
                "rn_range_partial",
                vec![row_number().between(26_i64, 30_i64).into()],
                WindowSelection::All(10),
                vec![2, 3, 4, 5, 6],
            ),
            (
                "rn_range_covers_all_sparse",
                vec![row_number().between(25_i64, 33_i64).into()],
                sparse.clone(),
                vec![1, 3, 5, 7, 9],
            ),
            (
                "rn_range_skips_sparse_gap",
                vec![row_number().between(25_i64, 28_i64).into()],
                sparse_window_selection(10, &[0, 5]),
                vec![],
            ),
            (
                "rn_in_covers_all_bounds",
                vec![row_number().is_in([25_i64, 26, 27]).into()],
                sparse_window_selection(10, &[1, 3]),
                vec![1, 3],
            ),
            (
                "rn_pos_in_and_rn_neg_not_in",
                vec![
                    col("rn_pos").is_in([1_025_i64, 1_027, 1_029, 1_033]).into(),
                    col("rn_neg").not_in([-23_i64, -17]).into(),
                ],
                sparse.clone(),
                vec![1, 5],
            ),
            (
                "rn_not_in_drops_all_bounds",
                vec![row_number().not_in([25_i64, 26, 27]).into()],
                sparse_window_selection(10, &[1, 3]),
                vec![],
            ),
        ];

        for (label, filters, sel, want) in cases {
            for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
                for use_prepass in [false, true] {
                    assert_eq!(
                        run_case(filters, sel.clone(), use_prepass, order),
                        *want,
                        "mismatch for {label} (order={order:?}, prepass={use_prepass})"
                    );
                }
            }
        }

        // Verify `WindowColumn::Selected` compaction and drop when a static
        // `VirtualPred` narrows or empties a window directly in `FilterRuntime`.
        let mut state = test_decode_state(1, 20, true);
        let mut rt = build_virtual_runtime(
            &footer,
            &resolved,
            &vcols,
            &[row_number().between(26_i64, 29_i64).into()],
            FilterOrder::Fixed,
            1,
            20,
        );
        let vals = IrColumn::try_new(
            IrData::from_scalar(IrBuf::from_vec((24_i64..34).collect::<Vec<_>>())),
            0,
            10,
            None,
        )
        .unwrap();
        let mut win = make_window(
            4,
            WindowSelection::All(10),
            vec![WindowColumn::Selected {
                col: vals,
                rel_pos: None,
            }],
        );
        run_filters(&mut state, Some(&mut rt), &mut win, None).unwrap();
        assert_eq!(
            win.sel.selected_indices().collect::<Vec<_>>(),
            vec![2, 3, 4, 5]
        );
        match &mut win.columns[0] {
            WindowColumn::Selected { col, rel_pos } => {
                let gathered = WindowColumn::materialize_selected(
                    col.clone(),
                    &IrType::Int64,
                    rel_pos.clone(),
                )
                .unwrap();
                assert_eq!(
                    gathered.as_scalar_slice::<i64>().unwrap(),
                    &[26_i64, 27, 28, 29]
                );
            }
            other => panic!("expected compacted Selected column, got {other:?}"),
        }

        // Dropping every remaining row turns `WindowColumn::Selected` into `Consumed`.
        let mut rt_empty = build_virtual_runtime(
            &footer,
            &resolved,
            &vcols,
            &[row_number().eq(999_i64).into()],
            FilterOrder::Fixed,
            1,
            20,
        );
        let vals2 = IrColumn::try_new(
            IrData::from_scalar(IrBuf::from_vec((0_i64..10).collect::<Vec<_>>())),
            0,
            10,
            None,
        )
        .unwrap();
        let mut win_empty = make_window(
            4,
            WindowSelection::All(10),
            vec![WindowColumn::Selected {
                col: vals2,
                rel_pos: None,
            }],
        );
        run_filters(&mut state, Some(&mut rt_empty), &mut win_empty, None).unwrap();
        assert!(win_empty.sel.is_empty());
        assert!(matches!(win_empty.columns[0], WindowColumn::Consumed));
    }

    #[test]
    fn filter_runtime_evaluates_virtual_dynamic_and_tightening_directly() {
        let (footer, resolved) = test_virtual_fixture(&[30, 30]);
        let vcols = [VirtualColumn::row_number_with_offset("rn_pos", 100)];

        for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
            let dyn_rn = MutableDyn::new(None);
            let dyn_rg = MutableDyn::new(Some(ValuePredicate::Eq(ScalarValue::Int64(1))));
            let filters = vec![
                ScanFilter::from(col("rn_pos").ge(132_i64)),
                ScanFilter::dynamic(
                    row_number(),
                    Arc::clone(&dyn_rn) as Arc<dyn DynamicPredicateSource>,
                ),
                ScanFilter::dynamic(
                    row_group_index(),
                    Arc::clone(&dyn_rg) as Arc<dyn DynamicPredicateSource>,
                ),
            ];
            let mut state = test_decode_state(1, 30, false);
            let mut rt = build_virtual_runtime(&footer, &resolved, &vcols, &filters, order, 1, 30);

            // Window 0 (rg_start = 0, file rows 30..40, rn_pos 130..140):
            // static `rn_pos >= 132` keeps 2..10; `dyn_rn` is None; `dyn_rg == 1` matches.
            let mut w0 = make_window(0, WindowSelection::All(10), Vec::new());
            run_filters(&mut state, Some(&mut rt), &mut w0, None).unwrap();
            assert_eq!(
                w0.sel.selected_indices().collect::<Vec<_>>(),
                (2..10).collect::<Vec<_>>()
            );
            assert_eq!(rt.dynamic_generations[1], Some(0));

            // Tighten `dyn_rn` to `row_number() <= 45` before Window 1 (file rows 40..50).
            dyn_rn.set(Some(ValuePredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Int64(45), true)),
            }));
            let mut w1 = make_window(10, WindowSelection::All(10), Vec::new());
            run_virtual_prepass(&mut state, Some(&mut rt), &mut w1).unwrap();
            assert!(w1.filters_done());
            assert_eq!(
                w1.sel.selected_indices().collect::<Vec<_>>(),
                vec![0, 1, 2, 3, 4, 5]
            );
            assert_eq!(rt.dynamic_generations[1], Some(1));

            // Tighten `dyn_rg` to `row_group_index() != 1` before Window 2 (file rows 50..60):
            // eliminates entire window cleanly.
            dyn_rg.set(Some(ValuePredicate::NotEq(ScalarValue::Int64(1))));
            let mut w2 = make_window(20, WindowSelection::All(10), Vec::new());
            run_filters(&mut state, Some(&mut rt), &mut w2, None).unwrap();
            assert!(w2.sel.is_empty());
            assert_eq!(rt.dynamic_generations[2], Some(1));

            // Window evaluator directly returns `Err` when `offset + file_row_offset + rg_start + max_rel`
            // overflows `i64`.
            let overflow_filters = vec![ScanFilter::from(col("rn_pos").ge(0_i64))];
            let mut overflow_state = test_decode_state(1, 30, false);
            let mut overflow_rt = build_virtual_runtime(
                &footer,
                &resolved,
                &vcols,
                &overflow_filters,
                order,
                1,
                i64::MAX - 50,
            );
            let mut w_ovf = make_window(0, WindowSelection::All(10), Vec::new());
            let err = run_filters(
                &mut overflow_state,
                Some(&mut overflow_rt),
                &mut w_ovf,
                None,
            )
            .unwrap_err();
            assert!(matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::General(_)
            ));
        }
    }
}
