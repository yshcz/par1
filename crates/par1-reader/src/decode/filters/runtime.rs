//! Active per-row-group filter runtime ([`FilterRuntime`]), adaptive
//! reordering, and window-level filter execution.

use std::sync::Arc;
use std::time::Instant;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::FooterView;
use par1_ir::buffer::BufPool;
use par1_ir::schema::IrType;
use par1_ir::{IrBatch, Validity};

use super::super::binding::{BoundColumn, FilterBinding};
use super::super::expr_eval::{ExprEvalScratch, eval_physical_window_expr};
use super::super::state::DecodeState;
use super::super::virtual_columns::materialize_virtual_column;
use super::super::window::{RowWindow, WindowColumn};
use super::plan::{
    IntervalPlan, RowGroupFilterPlan, build_residual_plan_for, build_residual_plans,
    build_window_plans, cold_filter_keys_with_residuals,
};
use super::prefilter::{ImpliedPrefilter, build_expr_prefilters, build_expr_prefilters_for_id};
use super::recorder::{FilterRecorder, SampleMode, refresh_dynamic_generation};
use super::single::{
    ColumnFilterSpec, run_compiled_pred_filter, run_compiled_pred_filter_with_mode,
    run_single_column_filter,
};
use super::virtual_pass::{
    compute_has_active_zero_io_virtual, is_zero_io_virtual_prog, run_virtual_pred_filter,
    run_virtual_pred_filter_with_mode, run_zero_io_virtual_prog,
};
use crate::adaptive::{AdaptiveFeedback, FilterFeedback, FilterMetrics, rank_adaptive_filters};
use crate::file::footer::RowGroupChunkCache;
use crate::filter::FilterOrder;
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::eval::materialized::{run_batch_filter, run_column_filter, struct_leaf};
use crate::filter::optimize::ResidualExpr;
use crate::filter::plan::{PredicateTerm, ResidualPlan};
use crate::page_filter::filter_dict_hook;
use crate::pruning::page_index::{IntervalAction, IntervalResiduals};
use crate::selection::RowSelection;
use crate::transform::{compact_column, compact_shared_column, compact_validity};

/// Active filter chain together with its per-row-group counters, adaptive
/// feedback, and dynamic-filter generation snapshots.
#[derive(Debug)]
pub(crate) struct FilterRuntime {
    pub(crate) plan: RowGroupFilterPlan,
    pub(in super::super) stats: FilterRecorder,
    /// Per-filter active implied prefilters for compound [`CompiledFilter::Expr`]
    /// entries on this row group (indexed by `CompiledFilter::id`, empty when no
    /// compound expression has prefilters).
    expr_prefilters: Vec<Vec<ImpliedPrefilter>>,
    /// File-global 0-based starting row index of this row group (`0` when no
    /// row-number filter is active).
    file_row_offset: i64,
    /// Last observed `DynamicPredicateSource::generation()` per filter index, captured
    /// alongside `prior_feedback` before chunk I/O so later generation bumps
    /// invalidate stale priors before the first window runs.
    pub(super) dynamic_generations: Vec<Option<u64>>,
    /// Number of filtered windows processed in this row group (controls
    /// periodic reordering cadence under [`FilterOrder::Adaptive`]).
    windows_filtered: u64,
    /// Whether at least one active zero-I/O virtual filter can run before
    /// fetching physical filter leaves under on-demand (`FilterFirst`) reads.
    has_active_zero_io_virtual: bool,
    /// Reusable evaluator stacks for compound [`CompiledFilter::Expr`] execution.
    expr_scratch: ExprEvalScratch,
    /// Whether a dynamic filter generation advanced during a pre-I/O virtual
    /// pass on a window that continues through physical filters, so adaptive
    /// reranking runs once the window completes.
    pending_rerank: bool,
}

impl FilterRuntime {
    #[cfg(test)]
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
        Self::new_with_exprs(
            plan,
            skip_filter,
            Vec::new(),
            bindings,
            &[],
            footer,
            row_group,
            file_row_offset,
            rg_chunks,
            adaptive,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor taking per-RG scan context, specialized exprs, and chunk cache"
    )]
    pub(crate) fn new_with_exprs(
        plan: Arc<ScanFilterPlan>,
        skip_filter: Vec<bool>,
        residual_exprs: Vec<Option<ResidualExpr>>,
        bindings: Arc<[FilterBinding]>,
        bound_columns: &[BoundColumn],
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
        let residual_plans = build_residual_plans(
            &plan,
            &bindings,
            &residual_exprs,
            footer,
            row_group,
            rg_chunks,
        )?;
        let window_plans = build_window_plans(
            &plan,
            &skip_filter,
            &bindings,
            &residual_plans,
            footer,
            row_group,
            rg_chunks,
        )?;
        let expr_prefilters = build_expr_prefilters(
            &plan,
            &skip_filter,
            &bindings,
            &residual_exprs,
            &residual_plans,
            bound_columns,
            footer,
            row_group,
            rg_chunks,
        )?;
        let (cold_keys, prior_feedback, run_order) = if plan.order() == FilterOrder::Adaptive {
            let cold_keys = cold_filter_keys_with_residuals(
                &plan,
                &skip_filter,
                footer,
                row_group,
                rg_chunks,
                (!residual_plans.is_empty()).then_some((bound_columns, residual_plans.as_slice())),
            )?;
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
        let has_active_zero_io_virtual = compute_has_active_zero_io_virtual(
            &plan,
            &skip_filter,
            &bindings,
            &residual_plans,
            &[],
            &run_order,
        );
        Ok(Self {
            plan: RowGroupFilterPlan {
                scan_plan: plan,
                skip_filter,
                bindings,
                residual_exprs,
                residual_plans,
                window_plans,
                interval_plans: Vec::new(),
                cold_keys,
                prior_feedback,
                run_order,
            },
            stats: FilterRecorder {
                metrics: vec![FilterMetrics::default(); n],
                input_rows: vec![0; n],
                rg_adaptive: vec![FilterFeedback::default(); n],
            },
            expr_prefilters,
            file_row_offset,
            dynamic_generations,
            windows_filtered: 0,
            has_active_zero_io_virtual,
            expr_scratch: ExprEvalScratch::default(),
            pending_rerank: false,
        })
    }

    /// Whether the active execution order holds at least one filter.
    #[inline]
    pub(in super::super) fn has_filters(&self) -> bool {
        !self.plan.run_order.is_empty()
    }

    /// Whether any active zero-I/O virtual filter is eligible to run before
    /// fetching physical filter leaves under on-demand (`FilterFirst`) reads.
    #[inline]
    pub(in super::super) fn has_active_zero_io_virtual_filters(&self) -> bool {
        self.has_active_zero_io_virtual
    }

    /// File-global 0-based starting row index of this row group.
    #[inline]
    pub(crate) fn file_row_offset(&self) -> i64 {
        self.file_row_offset
    }

    /// Marks filter `id` skipped on this row group and clears any per-RG
    /// specialized expression state for it.
    fn mark_filter_skipped(&mut self, id: usize) {
        if id < self.plan.skip_filter.len() {
            self.plan.skip_filter[id] = true;
            if let Some(slot) = self.plan.residual_exprs.get_mut(id) {
                *slot = None;
            }
            if let Some(slot) = self.plan.residual_plans.get_mut(id) {
                *slot = None;
            }
            if let Some(slot) = self.plan.window_plans.get_mut(id) {
                *slot = None;
            }
            if let Some(slot) = self.plan.interval_plans.get_mut(id) {
                *slot = None;
            }
            if let Some(slot) = self.expr_prefilters.get_mut(id) {
                slot.clear();
            }
        }
    }

    fn promote_residual_expr(
        &mut self,
        id: usize,
        state: ResidualExpr,
        bound_columns: &[BoundColumn],
        footer: FooterView<'_>,
        row_group: usize,
        rg_chunks: &mut RowGroupChunkCache,
    ) -> Result<()> {
        let n = self.plan.scan_plan.filters().len();
        if self.plan.residual_exprs.len() < n {
            self.plan.residual_exprs.resize(n, None);
        }
        if self.plan.residual_plans.len() < n {
            self.plan.residual_plans.resize(n, None);
        }
        if self.expr_prefilters.len() < n {
            self.expr_prefilters.resize_with(n, Vec::new);
        }
        self.plan.residual_plans[id] = build_residual_plan_for(
            &self.plan.scan_plan,
            &self.plan.bindings,
            id,
            &state,
            footer,
            row_group,
            rg_chunks,
        )?;
        self.plan.residual_exprs[id] = Some(state);
        if let Some(slot) = self.plan.window_plans.get_mut(id) {
            *slot = None;
        }
        self.expr_prefilters[id] = build_expr_prefilters_for_id(
            &self.plan.scan_plan,
            &self.plan.skip_filter,
            &self.plan.bindings,
            &self.plan.residual_exprs,
            &self.plan.residual_plans,
            bound_columns,
            id,
            footer,
            row_group,
            rg_chunks,
        )?;
        Ok(())
    }

    /// Applies Bloom-pruning updates (newly `AllMatched` filter IDs and
    /// specialized per-RG expression states), recomputing adaptive cold keys
    /// and execution order when specialization changes active columns or tiers.
    /// Returns `Ok(true)` when every filter in the chain is now skipped.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal per-RG Bloom update reusing chunk cache and adaptive feedback"
    )]
    pub(crate) fn apply_bloom_updates(
        &mut self,
        matched_ids: &[usize],
        updated_residuals: Vec<(usize, ResidualExpr)>,
        bound_columns: &[BoundColumn],
        footer: FooterView<'_>,
        row_group: usize,
        rg_chunks: &mut RowGroupChunkCache,
        adaptive: &AdaptiveFeedback,
    ) -> Result<bool> {
        let n = self.plan.scan_plan.filters().len();
        for &id in matched_ids {
            self.mark_filter_skipped(id);
        }
        let mut any_updated = false;
        for (id, residual) in updated_residuals {
            if id < n && !self.plan.skip_filter[id] {
                self.promote_residual_expr(
                    id,
                    residual,
                    bound_columns,
                    footer,
                    row_group,
                    rg_chunks,
                )?;
                any_updated = true;
            }
        }
        self.refresh_after_updates(
            any_updated,
            bound_columns,
            footer,
            row_group,
            rg_chunks,
            adaptive,
        )
    }

    /// Applies page-index per-interval residual plans and newly `AllMatched`
    /// expression IDs for this row group.
    ///
    /// Single-variant residual plans are promoted directly to row-group-level
    /// overrides (eliminating dead columns with zero window splitting), while
    /// multi-variant plans compile each deduplicated residual variant once into
    /// [`IntervalPlan`]. Returns `Ok(true)` when every filter in the
    /// chain is now skipped.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal per-RG page-index update reusing chunk cache and adaptive feedback"
    )]
    pub(crate) fn apply_page_index_updates(
        &mut self,
        matched_expr_ids: &[usize],
        interval_residuals: Vec<IntervalResiduals>,
        bound_columns: &[BoundColumn],
        footer: FooterView<'_>,
        row_group: usize,
        rg_chunks: &mut RowGroupChunkCache,
        adaptive: &AdaptiveFeedback,
    ) -> Result<bool> {
        let n = self.plan.scan_plan.filters().len();
        let mut any_rg_override_updated = false;
        for &id in matched_expr_ids {
            self.mark_filter_skipped(id);
        }

        for page_iv in interval_residuals {
            let id = page_iv.filter_id;
            if id >= n || self.plan.skip_filter[id] {
                continue;
            }
            if page_iv.spans.len() == 1
                && let IntervalAction::EvaluateResidual(v) = page_iv.spans[0].variant
            {
                let state = page_iv.variants[v as usize].clone();
                self.promote_residual_expr(id, state, bound_columns, footer, row_group, rg_chunks)?;
                any_rg_override_updated = true;
                continue;
            }

            let mut compiled_variants = Vec::with_capacity(page_iv.variants.len());
            let mut ok = true;
            for state in &page_iv.variants {
                match build_residual_plan_for(
                    &self.plan.scan_plan,
                    &self.plan.bindings,
                    id,
                    state,
                    footer,
                    row_group,
                    rg_chunks,
                )? {
                    Some(ov) => compiled_variants.push(ov),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }

            let rg_cols = self.plan.rg_multi_col_indices(id).unwrap_or(&[]);
            let mut active_col_indices = Vec::new();
            for span in &page_iv.spans {
                let cols: &[usize] = match span.variant {
                    IntervalAction::AcceptAll => &[],
                    IntervalAction::EvaluateFull => rg_cols,
                    IntervalAction::EvaluateResidual(v) => {
                        compiled_variants[v as usize].column_indices()
                    }
                };
                active_col_indices.extend_from_slice(cols);
            }
            par1_ir::sort::sort_usize(&mut active_col_indices);
            active_col_indices.dedup();

            if self.plan.interval_plans.len() < n {
                self.plan.interval_plans.resize(n, None);
            }
            self.plan.interval_plans[id] = Some(IntervalPlan {
                variants: compiled_variants,
                spans: page_iv.spans,
                active_col_indices,
            });
        }

        self.refresh_after_updates(
            any_rg_override_updated,
            bound_columns,
            footer,
            row_group,
            rg_chunks,
            adaptive,
        )
    }

    fn refresh_after_updates(
        &mut self,
        any_rg_override_updated: bool,
        bound_columns: &[BoundColumn],
        footer: FooterView<'_>,
        row_group: usize,
        rg_chunks: &mut RowGroupChunkCache,
        adaptive: &AdaptiveFeedback,
    ) -> Result<bool> {
        if self.plan.skip_filter.iter().all(|&skipped| skipped) {
            self.has_active_zero_io_virtual = false;
            return Ok(true);
        }
        if any_rg_override_updated && self.plan.scan_plan.order() == FilterOrder::Adaptive {
            self.plan.cold_keys = cold_filter_keys_with_residuals(
                &self.plan.scan_plan,
                &self.plan.skip_filter,
                footer,
                row_group,
                rg_chunks,
                (!self.plan.residual_plans.is_empty())
                    .then_some((bound_columns, self.plan.residual_plans.as_slice())),
            )?;
            self.plan.run_order = adaptive.rank_filters(&self.plan.cold_keys);
        }
        self.has_active_zero_io_virtual = compute_has_active_zero_io_virtual(
            &self.plan.scan_plan,
            &self.plan.skip_filter,
            &self.plan.bindings,
            &self.plan.residual_plans,
            &self.plan.interval_plans,
            &self.plan.run_order,
        );
        Ok(false)
    }

    /// Returns sorted, unique row-group-local interval transition boundaries
    /// strictly inside `1..rg_rows` across all active per-interval expression
    /// plans (empty when no expression uses per-interval dispatch).
    pub(crate) fn interval_boundaries(&self, rg_rows: usize) -> Vec<usize> {
        if self.plan.interval_plans.is_empty() {
            return Vec::new();
        }
        let mut boundaries = Vec::new();
        for (id, slot) in self.plan.interval_plans.iter().enumerate() {
            if self.plan.skip_filter.get(id).copied().unwrap_or(false) {
                continue;
            }
            if let Some(iv) = slot {
                for span in &iv.spans {
                    if span.range.start > 0 && span.range.start < rg_rows {
                        boundaries.push(span.range.start);
                    }
                    if span.range.end > 0 && span.range.end < rg_rows {
                        boundaries.push(span.range.end);
                    }
                }
            }
        }
        par1_ir::sort::sort_usize(&mut boundaries);
        boundaries.dedup();
        boundaries
    }

    /// Computes narrowed per-leaf [`RowSelection`]s (sorted ascending by leaf
    /// index) for filter-only leaves that are dead on one or more surviving
    /// intervals of this row group.
    ///
    /// Leaves referenced by any projected output column or by any non-interval
    /// active filter always retain the full surviving `selection` and are
    /// omitted from the returned list.
    pub(crate) fn leaf_filter_selections(
        &self,
        columns: &[BoundColumn],
        output_columns: usize,
        selection: &RowSelection,
    ) -> Vec<(usize, RowSelection)> {
        if self.plan.interval_plans.is_empty() {
            return Vec::new();
        }
        let num_cols = columns.len();
        let mut col_needs_all = vec![false; num_cols];
        let mut col_ranges: Vec<Vec<std::ops::Range<usize>>> = vec![Vec::new(); num_cols];

        for c in col_needs_all.iter_mut().take(output_columns.min(num_cols)) {
            *c = true;
        }

        for prog in self.plan.scan_plan.filters() {
            let id = prog.id();
            if self.plan.skip_filter.get(id).copied().unwrap_or(false) {
                continue;
            }
            if let Some(iv) = self.plan.interval_plan(id) {
                let rg_cols = self.plan.rg_multi_col_indices(id).unwrap_or(&[]);
                for span in &iv.spans {
                    let cols: &[usize] = match span.variant {
                        IntervalAction::AcceptAll => &[],
                        IntervalAction::EvaluateFull => rg_cols,
                        IntervalAction::EvaluateResidual(v) => {
                            iv.variants[v as usize].column_indices()
                        }
                    };
                    for &c in cols {
                        if c < num_cols && !col_needs_all[c] {
                            col_ranges[c].push(span.range.clone());
                        }
                    }
                }
            } else {
                match &self.plan.bindings[id] {
                    FilterBinding::Single { col_idx, .. } => {
                        if *col_idx < num_cols {
                            col_needs_all[*col_idx] = true;
                        }
                    }
                    FilterBinding::Expr { .. } | FilterBinding::Batch { .. } => {
                        for &c in self.plan.active_multi_col_indices(id).unwrap_or(&[]) {
                            if c < num_cols {
                                col_needs_all[c] = true;
                            }
                        }
                    }
                    FilterBinding::Virtual => {}
                }
            }
        }

        let active_filter_mask = self.plan.active_filter_column_mask(num_cols);
        let mut leaf_needs_all: std::collections::HashMap<usize, bool> =
            std::collections::HashMap::new();
        let mut leaf_ranges: std::collections::HashMap<usize, Vec<std::ops::Range<usize>>> =
            std::collections::HashMap::new();

        for (c, col) in columns.iter().enumerate() {
            if c >= output_columns && !active_filter_mask[c] {
                continue;
            }
            for l in &col.leaves {
                if col_needs_all[c] {
                    leaf_needs_all.insert(l.leaf, true);
                } else {
                    leaf_needs_all.entry(l.leaf).or_insert(false);
                    leaf_ranges
                        .entry(l.leaf)
                        .or_default()
                        .extend(col_ranges[c].iter().cloned());
                }
            }
        }

        let rg_rows = selection.total_rows();
        let full_selected = selection.selected_rows();
        let mut out = Vec::new();
        for (leaf, ranges) in leaf_ranges {
            if leaf_needs_all.get(&leaf).copied().unwrap_or(false) {
                continue;
            }
            let leaf_sel = RowSelection::from_ranges(rg_rows, ranges).intersect(selection);
            if leaf_sel.selected_rows() < full_selected {
                out.push((leaf, leaf_sel));
            }
        }
        out.sort_unstable_by_key(|(leaf, _)| *leaf);
        out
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
pub(in super::super) fn run_virtual_prepass(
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
pub(in super::super) fn run_filters(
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
        let overrides = &self.plan.residual_plans;
        let intervals = &self.plan.interval_plans;
        let skip = &self.plan.skip_filter;
        let mut seen_physical = false;
        let mut needs_partition = false;
        for &idx in &self.plan.run_order {
            let prog = &filters[idx];
            if skip[prog.id()] {
                continue;
            }
            if is_zero_io_virtual_prog(
                prog,
                &bindings[prog.id()],
                overrides.get(prog.id()).and_then(Option::as_ref),
                intervals.get(prog.id()).and_then(Option::as_ref).is_some(),
            ) {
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
            if !skip[prog.id()]
                && is_zero_io_virtual_prog(
                    prog,
                    &bindings[prog.id()],
                    overrides.get(prog.id()).and_then(Option::as_ref),
                    intervals.get(prog.id()).and_then(Option::as_ref).is_some(),
                )
            {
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

        if win.is_at_filter_start() {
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
            if !is_zero_io_virtual_prog(
                prog,
                &self.plan.bindings[prog.id()],
                self.plan.residual_plan(prog.id()),
                self.plan.interval_plan(prog.id()).is_some(),
            ) {
                break;
            }
            run_zero_io_virtual_prog(
                &mut self.stats,
                &mut self.dynamic_generations,
                &mut self.plan.prior_feedback,
                &self.plan.bindings,
                &self.plan.residual_plans,
                &self.plan.window_plans,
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
        if win.is_at_filter_start() {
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
                        dict_sub_id: 0,
                        dict_generation: 0,
                        col_idx,
                        struct_path,
                        try_offload: allow_dict,
                        allow_dict,
                        allow_exclusive: true,
                        sample_mode: SampleMode::Standalone,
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
                        &self.plan.residual_plans,
                        &self.plan.window_plans,
                        self.file_row_offset,
                        state,
                        win,
                        prog,
                        &mut dynamic_gen_changed,
                    )?;
                }
                CompiledFilter::Expr { id, .. } => {
                    let id = *id;
                    let interval_choice = self
                        .plan
                        .interval_plan(id)
                        .map(|iv| iv.variant_at(win.rg_start));
                    let (specialized, dict_gen_base, use_rg_prefilters) = match interval_choice {
                        Some(IntervalAction::AcceptAll) => {
                            let rows_in = win.sel.selected_count() as u64;
                            self.stats.record_sample(id, rows_in, rows_in, rows_in, 0);
                            win.advance_filter(num_filters);
                            continue;
                        }
                        Some(IntervalAction::EvaluateResidual(v)) => {
                            let iv = self.plan.interval_plan(id).expect("checked interval plan");
                            (
                                Some(&iv.variants[v as usize]),
                                ((v as u64) + 1) << 32,
                                false,
                            )
                        }
                        None | Some(IntervalAction::EvaluateFull) => {
                            (self.plan.residual_plan(id), 0, true)
                        }
                    };
                    match specialized {
                        Some(ResidualPlan::Predicate {
                            pred,
                            col_idx,
                            struct_path,
                        }) => {
                            run_compiled_pred_filter(
                                &mut self.stats,
                                &self.plan,
                                state,
                                win,
                                id,
                                dict_gen_base,
                                *col_idx,
                                struct_path,
                                pred,
                                pool.as_deref_mut(),
                            )?;
                        }
                        Some(ResidualPlan::VirtualPredicate(pred)) => {
                            run_virtual_pred_filter(
                                &mut self.stats,
                                state,
                                win,
                                id,
                                self.file_row_offset,
                                pred,
                            )?;
                        }
                        Some(ResidualPlan::Conjunction { terms, .. }) => {
                            let start_sub = win.filter_sub_step();
                            for sub in start_sub..terms.len() {
                                if win.sel.is_empty() {
                                    win.mark_filters_done();
                                    break;
                                }
                                let mode = SampleMode::SubStep {
                                    is_first_sub: !win.filter_started(),
                                };
                                match &terms[sub] {
                                    PredicateTerm::Virtual(pred) => {
                                        run_virtual_pred_filter_with_mode(
                                            &mut self.stats,
                                            state,
                                            win,
                                            id,
                                            self.file_row_offset,
                                            pred,
                                            mode,
                                        )?;
                                    }
                                    PredicateTerm::Physical {
                                        pred,
                                        col_idx,
                                        struct_path,
                                    } => {
                                        let used_later = terms[sub + 1..].iter().any(|t| {
                                            matches!(
                                                t,
                                                PredicateTerm::Physical { col_idx: c, .. }
                                                    if *c == *col_idx
                                            )
                                        });
                                        run_compiled_pred_filter_with_mode(
                                            &mut self.stats,
                                            &self.plan,
                                            state,
                                            win,
                                            id,
                                            sub,
                                            dict_gen_base,
                                            *col_idx,
                                            struct_path,
                                            pred,
                                            !used_later,
                                            mode,
                                            pool.as_deref_mut(),
                                        )?;
                                    }
                                }
                                if win.sel.is_empty() {
                                    win.mark_filters_done();
                                    break;
                                }
                                win.set_filter_sub_step(sub + 1, true);
                            }
                        }
                        None | Some(ResidualPlan::Compound(_)) => {
                            if is_zero_io_virtual_prog(
                                prog,
                                &self.plan.bindings[id],
                                specialized,
                                self.plan.interval_plan(id).is_some(),
                            ) {
                                run_zero_io_virtual_prog(
                                    &mut self.stats,
                                    &mut self.dynamic_generations,
                                    &mut self.plan.prior_feedback,
                                    &self.plan.bindings,
                                    &self.plan.residual_plans,
                                    &self.plan.window_plans,
                                    self.file_row_offset,
                                    state,
                                    win,
                                    prog,
                                    &mut dynamic_gen_changed,
                                )?;
                            } else {
                                let prefilter_len = if use_rg_prefilters {
                                    self.expr_prefilters.get(id).map_or(0, Vec::len)
                                } else {
                                    0
                                };
                                let start_sub = win.filter_sub_step();
                                if start_sub < prefilter_len {
                                    for sub in start_sub..prefilter_len {
                                        if win.sel.is_empty() {
                                            win.mark_filters_done();
                                            break;
                                        }
                                        if self.expr_prefilters[id][sub].disabled {
                                            continue;
                                        }
                                        win.set_filter_sub_step(sub, win.filter_started());
                                        let mode = SampleMode::SubStep {
                                            is_first_sub: !win.filter_started(),
                                        };
                                        let (step_in, step_out) = {
                                            let pf = &self.expr_prefilters[id][sub];
                                            run_compiled_pred_filter_with_mode(
                                                &mut self.stats,
                                                &self.plan,
                                                state,
                                                win,
                                                id,
                                                pf.dict_sub_id,
                                                0,
                                                pf.col_idx,
                                                &[],
                                                &pf.pred,
                                                false,
                                                mode,
                                                pool.as_deref_mut(),
                                            )?
                                        };
                                        self.expr_prefilters[id][sub]
                                            .record_sample(step_in, step_out);
                                        if win.sel.is_empty() {
                                            win.mark_filters_done();
                                            break;
                                        }
                                        win.set_filter_sub_step(sub + 1, true);
                                    }
                                }
                                if win.sel.is_empty() {
                                    win.mark_filters_done();
                                    break;
                                }
                                win.set_filter_sub_step(prefilter_len, win.filter_started());
                                let window_plan = match specialized {
                                    Some(ResidualPlan::Compound(c)) => c.plan.as_ref(),
                                    None => self.plan.window_plan(id).ok_or_else(|| {
                                        ParquetError::general("Missing window expression plan")
                                    })?,
                                    Some(_) => unreachable!("non-compound handled above"),
                                };
                                let Some((mask, eval_nanos)) = eval_physical_window_expr(
                                    id,
                                    prefilter_len + 1,
                                    dict_gen_base,
                                    window_plan,
                                    &self.plan,
                                    state,
                                    win,
                                    self.file_row_offset,
                                    pool.as_deref_mut(),
                                    &mut self.expr_scratch,
                                )?
                                else {
                                    win.mark_filters_done();
                                    break;
                                };
                                let rows_in = win.sel.selected_count() as u64;
                                state.apply_selected_mask(win, mask.mask())?;
                                let rows_out = win.sel.selected_count() as u64;
                                let mode = SampleMode::SubStep {
                                    is_first_sub: !win.filter_started(),
                                };
                                self.stats.record_sample_with_mode(
                                    id, rows_in, rows_out, rows_in, eval_nanos, mode,
                                );
                            }
                        }
                    }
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
