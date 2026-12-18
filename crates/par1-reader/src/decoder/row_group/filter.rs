//! Conjunctive [`FilterChain`] execution for
//! [`RowGroupDecoder`](super::RowGroupDecoder): page-level
//! offload dispatch (nullability, dictionary masks, `PLAIN` byte-array and
//! fixed-width scans), host-side fallback execution, adaptive filter
//! reordering, and live-column mask compaction.

use std::sync::Arc;
use std::time::Instant;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::{BitChunks, low_bits};
use par1_ir::buffer::BufPool;
use par1_ir::schema::IrType;
use par1_ir::{BitBuf, BitSlice, IrBatch, IrColumn, Validity};

use super::super::adaptive::{FilterFeedback, rank_adaptive_filters};
use super::types::{
    FilterBinding, FilterChain, FilterRuntime, FilterStats, MAX_FILTER_WINDOW_ROWS, RowWindow,
    WindowColumn,
};
use super::{RowGroupState, RowGroupStepper, chunk_ended};
use crate::filter::FilterOrder;
use crate::filter::compile::{CompiledPred, CompiledPredKind, FilterProg};
use crate::filter::run::{filter_column, run_batch_filter, run_column_filter, struct_leaf};
use crate::leaf::FlatLeafDecoder;
use crate::page_filter::{
    DictCacheKey, DictFilterCtl, DictFilterMode, FilterStep, PredFilterCtl, filter_dict_hook,
    filter_pred,
};
use crate::selection::{SelectionView, WindowSelection};
use crate::transform::{
    compact_column, compact_column_view, compact_shared_column, compact_sparse_view_column,
    compact_validity, gather_u16_indices,
};

/// Configuration governing offload and selective decode for one single-column
/// filter evaluation.
struct SingleColFilter<'a> {
    filter_id: usize,
    col_idx: usize,
    struct_path: &'a [usize],
    try_offload: bool,
    allow_dict: bool,
    exclusive_skip_denom: usize,
    select_denom: usize,
}

impl RowGroupStepper {
    /// Runs active filters on `win` if any remain, borrowing `self.filters` and
    /// `self.state` disjointly, records pre/post-filter payload page survival
    /// before `OFFSET`/`LIMIT`, and updates [`FilterOrder::Adaptive`] order at
    /// clean window boundaries.
    pub(super) fn run_active_filters_on_window(
        &mut self,
        win: &mut RowWindow,
        pool: Option<&mut BufPool>,
    ) -> Result<()> {
        let Some(filters) = self.filters.as_mut() else {
            return Ok(());
        };
        if !win.filters_done() {
            filters.run_window(&mut self.state, win, pool)?;
        }
        if win.filters_done() {
            self.state.record_payload_pages_for_window(win);
        }
        Ok(())
    }
}

/// Records the current generation of dynamic filter `id`, resetting its
/// feedback if the generation advanced since it was last seen.
/// Returns whether it advanced.
fn refresh_dynamic_generation(
    dynamic_generations: &mut [Option<u64>],
    rg_adaptive: &mut [FilterFeedback],
    prior_feedback: &mut [FilterFeedback],
    id: usize,
    generation: u64,
) -> bool {
    let advanced = dynamic_generations[id].is_some_and(|prev| prev != generation);
    if advanced {
        rg_adaptive[id] = FilterFeedback::default();
        if let Some(prior) = prior_feedback.get_mut(id) {
            *prior = FilterFeedback::default();
        }
    }
    dynamic_generations[id] = Some(generation);
    advanced
}

impl FilterStats {
    /// Records one filter runtime measurement for both
    /// [`RowGroupReport`](super::super::RowGroupReport) and intra-RG
    /// [`FilterOrder::Adaptive`] ranking.
    fn record_sample(
        &mut self,
        id: usize,
        rows_in: u64,
        rows_out: u64,
        rows_scanned: u64,
        run_nanos: u64,
    ) {
        if let Some(m) = self.metrics.get_mut(id) {
            m.rows_in = m.rows_in.saturating_add(rows_in);
            m.rows_out = m.rows_out.saturating_add(rows_out);
            m.run_nanos = m.run_nanos.saturating_add(run_nanos);
        }
        if let Some(ev) = self.input_rows.get_mut(id) {
            *ev = ev.saturating_add(rows_scanned.max(rows_in));
        }
        if let Some(stat) = self.rg_adaptive.get_mut(id) {
            stat.add_window(rows_in, rows_out, rows_scanned, run_nanos);
        }
    }

    /// Commits a page-level [`FilterStep`] onto `win`, splitting any short-read
    /// tail, narrowing `win.sel`, updating `win.columns[spec.col_idx]` and
    /// view-sharing flags, and recording filter metrics. Returns `Ok(false)` on
    /// [`FilterStep::Fallback`].
    fn apply_filter_step(
        &mut self,
        state: &mut RowGroupState,
        win: &mut RowWindow,
        spec: &SingleColFilter<'_>,
        step: FilterStep,
        rows_scanned_all: bool,
        start: Instant,
    ) -> Result<bool> {
        let col_idx = spec.col_idx;
        let want = win.sel.len();
        let (mask, values, peeked) = match step {
            FilterStep::Fallback => return Ok(false),
            FilterStep::Consumed(mask) => (mask, None, false),
            FilterStep::Peeked(mask) => (mask, None, true),
            FilterStep::Selected { mask, values } => (mask, Some(*values), false),
        };
        if mask.is_empty() {
            return Err(chunk_ended(&state.columns[col_idx], state.row_group));
        }
        if mask.len() < want {
            state.split_open_window(win, mask.len());
        }
        let rows_in = win.sel.selected_count() as u64;
        let rows_scanned = if rows_scanned_all {
            win.sel.len() as u64
        } else {
            rows_in
        };
        state.apply_window_mask(win, mask.mask())?;
        if peeked {
            win.peeked = true;
        } else {
            win.columns[col_idx] = match values {
                Some(values) if !win.sel.is_empty() => {
                    debug_assert_eq!(values.len(), win.sel.selected_count());
                    WindowColumn::Selected {
                        col: values,
                        rel_pos: None,
                    }
                }
                _ => WindowColumn::Consumed,
            };
        }
        if col_idx < state.output_columns
            && matches!(
                state.columns[col_idx].ir_type,
                IrType::Utf8View | IrType::BinaryView
            )
            && win.columns[col_idx].is_undecoded()
            && !win.shared_view_columns.contains(&col_idx)
        {
            win.shared_view_columns.push(col_idx);
        }
        self.record_window_sample(win, spec.filter_id, rows_in, rows_scanned, start);
        Ok(true)
    }

    /// Runs a single-column filter (compiled predicate or opaque hook) on
    /// `win`, attempting `offload` when the column is flat and undecoded and
    /// falling back to [`RowGroupState::prepare_filter_columns`] plus
    /// `match_selected` / `match_dense`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing offload and fallback dispatch for single-column filters"
    )]
    fn run_single_column_filter(
        &mut self,
        chain: &FilterChain,
        state: &mut RowGroupState,
        win: &mut RowWindow,
        spec: SingleColFilter<'_>,
        pool: Option<&mut BufPool>,
        offload: impl FnOnce(
            &mut FlatLeafDecoder,
            &IrType,
            &WindowSelection,
            Option<DictFilterCtl<'_>>,
            bool,
        ) -> Result<(FilterStep, bool)>,
        match_selected: impl FnOnce(&IrColumn) -> Result<BitBuf>,
        match_dense: impl FnOnce(&IrColumn, &WindowSelection) -> Result<(BitBuf, bool, u64)>,
    ) -> Result<()> {
        let cur_pos = win
            .next_filter_pos()
            .expect("running filter has active position");
        let exclusive_filter_only = state.is_exclusive_filter_only(spec.col_idx, chain, cur_pos);
        let flat_undecoded = spec.struct_path.is_empty()
            && win.columns[spec.col_idx].is_undecoded()
            && state.columns[spec.col_idx].nested.is_none();

        if flat_undecoded && spec.try_offload {
            state.open_and_flush_column(spec.col_idx)?;
            let col_ty = &state.columns[spec.col_idx].ir_type;
            let dict_key = spec.allow_dict.then(|| DictCacheKey {
                filter_id: spec.filter_id,
                target_type: col_ty.clone(),
            });
            let dict = dict_key.as_ref().map(|key| DictFilterCtl {
                mode: self.choose_dict_filter_mode(
                    chain,
                    col_ty,
                    win,
                    &spec,
                    exclusive_filter_only,
                ),
                key,
                budget_bytes: state.dict_filter_budget,
            });
            let start = Instant::now();
            let decoder = state.stage.flat_decoder_mut(spec.col_idx)?;
            let (step, rows_scanned_all) =
                offload(decoder, col_ty, &win.sel, dict, exclusive_filter_only)?;
            if self.apply_filter_step(state, win, &spec, step, rows_scanned_all, start)? {
                return Ok(());
            }
        }

        if !state.prepare_filter_columns(
            chain,
            win,
            &[spec.col_idx],
            flat_undecoded,
            spec.select_denom,
            pool,
        )? {
            return Ok(());
        }
        let rows_in = win.sel.selected_count() as u64;
        let start = Instant::now();
        let rows_scanned = match &win.columns[spec.col_idx] {
            WindowColumn::Selected { col: arr, rel_pos } => {
                debug_assert!(rel_pos.is_none());
                debug_assert!(spec.struct_path.is_empty());
                debug_assert_eq!(arr.len(), win.sel.selected_count());
                let rel_mask = match_selected(arr)?;
                if exclusive_filter_only {
                    win.columns[spec.col_idx] = WindowColumn::Consumed;
                }
                state.apply_relative_mask(win, rel_mask.mask())?;
                rows_in
            }
            WindowColumn::Dense(arr) => {
                let (mask, is_relative, rows_scanned) = match_dense(arr, &win.sel)?;
                if is_relative {
                    state.apply_relative_mask(win, mask.mask())?;
                } else {
                    state.apply_window_mask(win, mask.mask())?;
                }
                rows_scanned
            }
            WindowColumn::Undecoded | WindowColumn::Consumed => {
                unreachable!("filter column decoded")
            }
        };
        self.record_window_sample(win, spec.filter_id, rows_in, rows_scanned, start);
        Ok(())
    }

    /// Runs a compiled single-column predicate (static or dynamic snapshot) on
    /// `win`, offloading onto the flat leaf's page stream when possible and
    /// falling back to selective or dense decode plus [`filter_column`]
    /// otherwise.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing Pred and Dynamic filter execution"
    )]
    fn run_compiled_pred_filter(
        &mut self,
        chain: &FilterChain,
        state: &mut RowGroupState,
        win: &mut RowWindow,
        filter_id: usize,
        allow_dictionary_cache: bool,
        col_idx: usize,
        struct_path: &[usize],
        compiled: &CompiledPred,
        pool: Option<&mut BufPool>,
    ) -> Result<()> {
        let keeps_all = matches!(compiled.kind, CompiledPredKind::AlwaysTrue);
        if keeps_all || matches!(compiled.kind, CompiledPredKind::AlwaysFalse) {
            let rows_in = win.sel.selected_count() as u64;
            let rows_scanned = win.sel.len() as u64;
            let rows_out = if keeps_all {
                rows_in
            } else {
                win.sel = WindowSelection::None(win.sel.len());
                drop_selected_columns(win);
                0
            };
            self.record_sample(filter_id, rows_in, rows_out, rows_scanned, 0);
            return Ok(());
        }

        let is_null_only = matches!(
            compiled.kind,
            CompiledPredKind::IsNull | CompiledPredKind::IsNotNull
        );
        let is_var_bytes = matches!(
            state.columns[col_idx].ir_type,
            IrType::Utf8
                | IrType::LargeUtf8
                | IrType::Utf8View
                | IrType::Binary
                | IrType::LargeBinary
                | IrType::BinaryView
        );
        let spec = SingleColFilter {
            filter_id,
            col_idx,
            struct_path,
            try_offload: true,
            allow_dict: allow_dictionary_cache && state.dictionary_pruning && !is_null_only,
            exclusive_skip_denom: 0,
            select_denom: if is_var_bytes { 2 } else { 8 },
        };
        self.run_single_column_filter(
            chain,
            state,
            win,
            spec,
            pool,
            // Try page-level offload (Null -> Dict -> PLAIN bytes -> PLAIN fixed)
            // before decoding values into a window column.
            |decoder, _col_ty, sel, dict, exclusive_filter_only| {
                let ctl = PredFilterCtl {
                    sel,
                    pred: &compiled.kind,
                    exclusive_filter_only,
                    dict,
                };
                let step = filter_pred(decoder, &ctl, &mut |dict_col| {
                    filter_column(dict_col, None, compiled)
                })?;
                let rows_scanned_all =
                    matches!(step, FilterStep::Consumed(_) | FilterStep::Peeked(_));
                Ok((step, rows_scanned_all))
            },
            |arr| filter_column(arr, None, compiled),
            |arr, sel| {
                let mask = if struct_path.is_empty() {
                    filter_column(arr, None, compiled)?
                } else {
                    struct_leaf(arr, struct_path)?.filter(compiled)?
                };
                Ok((mask, false, sel.len() as u64))
            },
        )
    }

    /// Whether peeking the dictionary keys of the view column that filter
    /// `filter_id` reads pays off: when most rows fail the filter, so the
    /// gather of the few survivors costs less than gathering every row and
    /// comparing views. Unknown until the filter ran on a window, in this row
    /// group or (with adaptive order) an earlier one.
    fn view_peek_pays(&self, chain: &FilterChain, filter_id: usize) -> bool {
        /// Above this pass ratio the second walk over the keys costs more
        /// than the views it saves.
        const MAX_PASS_RATIO: f64 = 0.5;
        let ratio = match self.metrics.get(filter_id) {
            Some(m) if m.rows_in > 0 => Some(m.rows_out as f64 / m.rows_in as f64),
            _ => chain
                .prior_feedback
                .get(filter_id)
                .and_then(FilterFeedback::pass_ratio),
        };
        ratio.is_some_and(|r| r < MAX_PASS_RATIO)
    }

    /// Chooses the [`DictFilterMode`] for running `spec` against a
    /// dictionary-encoded column across both built-in predicates and user
    /// [`ColumnFilter`](crate::filter::ColumnFilter) hooks.
    fn choose_dict_filter_mode(
        &self,
        chain: &FilterChain,
        col_ty: &IrType,
        win: &RowWindow,
        spec: &SingleColFilter<'_>,
        exclusive_filter_only: bool,
    ) -> DictFilterMode {
        let is_view = matches!(col_ty, IrType::Utf8View | IrType::BinaryView);
        if exclusive_filter_only {
            if spec.exclusive_skip_denom > 0
                && !win.sel.is_all()
                && win
                    .sel
                    .selected_count()
                    .saturating_mul(spec.exclusive_skip_denom)
                    <= win.sel.len()
            {
                DictFilterMode::PruneOnly
            } else {
                DictFilterMode::Consume
            }
        } else if matches!(win.sel, WindowSelection::All(_)) {
            DictFilterMode::Select
        } else if win.sel.selected_count().saturating_mul(2) <= win.sel.len()
            || (is_view && !self.view_peek_pays(chain, spec.filter_id))
        {
            DictFilterMode::PruneOnly
        } else {
            DictFilterMode::Peek
        }
    }

    /// Records the sample of filter `filter_id` once its mask is applied to
    /// `win`: `rows_in` rows were selected before it, `rows_scanned` were
    /// examined, and execution started at `start`.
    fn record_window_sample(
        &mut self,
        win: &RowWindow,
        filter_id: usize,
        rows_in: u64,
        rows_scanned: u64,
        start: Instant,
    ) {
        let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let rows_out = win.sel.selected_count() as u64;
        self.record_sample(filter_id, rows_in, rows_out, rows_scanned, elapsed);
    }
}

impl FilterRuntime {
    /// Re-ranks `self.chain.run_order` under [`FilterOrder::Adaptive`] from
    /// this row group's feedback, falling back to the prior feedback of filters
    /// without enough samples yet. Does nothing for fixed order, a single
    /// filter, or while a queued window is mid-way through filtering.
    fn rerank_filters(&mut self, state: &RowGroupState) {
        let num_filters = self.chain.run_order.len();
        if self.chain.plan.order() != FilterOrder::Adaptive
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
                    self.chain
                        .prior_feedback
                        .get(i)
                        .copied()
                        .unwrap_or_default()
                }
            })
            .collect();
        self.chain.run_order = rank_adaptive_filters(&self.chain.cold_keys, &effective);
    }

    /// Runs active filters on `win` starting at `win.next_filter_pos()`,
    /// preserving `FilterOrder::Fixed` registration order, snapshotting
    /// `DynamicFilter` at window start, sharing decoded columns in
    /// `win.columns`, measuring execution time excluding column decode and
    /// initialization overhead, and periodically reordering under
    /// `FilterOrder::Adaptive`.
    pub(super) fn run_window(
        &mut self,
        state: &mut RowGroupState,
        win: &mut RowWindow,
        mut pool: Option<&mut BufPool>,
    ) -> Result<()> {
        let num_filters = self.chain.run_order.len();
        let mut dynamic_gen_changed = false;

        // Before running window filters from scratch, check if any
        // DynamicFilter generation advanced since setup or the prior window
        // (e.g. during chunk I/O or after hand-off) so stale prior stats are
        // invalidated before selecting window 0's execution order.
        if win.next_filter_pos() == Some(0) {
            for prog in self.chain.plan.filters() {
                if let FilterProg::Dynamic { id, source, .. } = prog {
                    dynamic_gen_changed |= refresh_dynamic_generation(
                        &mut self.dynamic_generations,
                        &mut self.stats.rg_adaptive,
                        &mut self.chain.prior_feedback,
                        *id,
                        source.generation(),
                    );
                }
            }
            if dynamic_gen_changed {
                self.rerank_filters(state);
            }
        }

        while let Some(pos) = win.next_filter_pos() {
            if win.sel.is_empty() {
                win.mark_filters_done();
                break;
            }
            let filter_idx = self.chain.run_order[pos];
            let prog = &self.chain.plan.filters()[filter_idx];
            if self.chain.skip_filter[prog.id()] {
                win.advance_filter(num_filters);
                continue;
            }
            match prog {
                FilterProg::Pred { id, pred: compiled } => {
                    let (col_idx, struct_path) = self.chain.single_binding(*id)?;
                    self.stats.run_compiled_pred_filter(
                        &self.chain,
                        state,
                        win,
                        *id,
                        true,
                        col_idx,
                        struct_path,
                        compiled,
                        pool.as_deref_mut(),
                    )?;
                }
                FilterProg::Dynamic { id, source, .. } => {
                    let id = *id;
                    dynamic_gen_changed |= refresh_dynamic_generation(
                        &mut self.dynamic_generations,
                        &mut self.stats.rg_adaptive,
                        &mut self.chain.prior_feedback,
                        id,
                        source.generation(),
                    );

                    // Snapshot at THIS window (never cache None across the RG).
                    let compiled = prog.compile_dynamic_snapshot(source.current().as_ref())?;
                    if let Some(compiled) = compiled {
                        let (col_idx, struct_path) = self.chain.single_binding(id)?;
                        // Generation and predicate reads are not an atomic
                        // snapshot, so no dictionary mask can be reused.
                        self.stats.run_compiled_pred_filter(
                            &self.chain,
                            state,
                            win,
                            id,
                            false,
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
                FilterProg::Column { id, filter, target } => {
                    let (col_idx, struct_path) = self.chain.single_binding(*id)?;
                    // Run once on the dictionary page rather than per window.
                    // A hook on Dictionary(K, V) expects the full dictionary
                    // layout, not just the values column.
                    let allow_dict = state.dictionary_pruning
                        && !matches!(state.columns[col_idx].ir_type, IrType::Dict { .. });
                    let spec = SingleColFilter {
                        filter_id: *id,
                        col_idx,
                        struct_path,
                        try_offload: allow_dict,
                        allow_dict,
                        exclusive_skip_denom: 8,
                        select_denom: 2,
                    };
                    self.stats.run_single_column_filter(
                        &self.chain,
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
                FilterProg::Batch { id, filter, .. } => {
                    let FilterBinding::Batch {
                        schema,
                        col_indices,
                    } = &self.chain.bindings[*id]
                    else {
                        return Err(ParquetError::general("Batch filter binding mismatch"));
                    };
                    if !state.prepare_filter_columns(
                        &self.chain,
                        win,
                        col_indices,
                        true,
                        2,
                        pool.as_deref_mut(),
                    )? {
                        win.mark_filters_done();
                        break;
                    }
                    let rows_in = win.sel.selected_count() as u64;
                    let start = Instant::now();
                    let mut cols = Vec::with_capacity(col_indices.len());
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
                    let batch =
                        IrBatch::try_new(Arc::clone(schema), cols, win.sel.selected_count())?;
                    let mask = run_batch_filter(&batch, filter.as_ref())?;
                    if win.sel.is_all() {
                        state.apply_window_mask(win, mask.mask())?;
                    } else {
                        state.apply_relative_mask(win, mask.mask())?;
                    }
                    self.stats
                        .record_window_sample(win, *id, rows_in, rows_in, start);
                }
            }
            win.advance_filter(num_filters);
        }

        self.windows_filtered = self.windows_filtered.saturating_add(1);
        if dynamic_gen_changed
            || self.windows_filtered <= 2
            || self.windows_filtered.is_multiple_of(4)
        {
            self.rerank_filters(state);
        }

        Ok(())
    }
}

/// Drops any `WindowColumn::Selected` entries once `win.sel` becomes empty.
fn drop_selected_columns(win: &mut RowWindow) {
    for col in &mut win.columns {
        if matches!(col, WindowColumn::Selected { .. }) {
            *col = WindowColumn::Consumed;
        }
    }
}

impl RowGroupState {
    /// Whether no queued short-read tail is mid-way through filter execution,
    /// so mutating `chain.run_order` cannot skip or duplicate a filter.
    fn can_reorder_filters(&self) -> bool {
        match self.stage.as_open() {
            Some(open) => open
                .pending_windows
                .iter()
                .all(RowWindow::is_filter_boundary),
            None => true,
        }
    }

    /// Whether `col_idx` is a filter-only column not referenced by any later
    /// active filter in `chain.run_order[cur_pos + 1..]`, making
    /// non-materializing page offloads sound.
    fn is_exclusive_filter_only(
        &self,
        col_idx: usize,
        chain: &FilterChain,
        cur_pos: usize,
    ) -> bool {
        if !self.columns[col_idx].usage.is_filter_only() {
            return false;
        }
        for &later_idx in &chain.run_order[cur_pos + 1..] {
            let later_prog = &chain.plan.filters()[later_idx];
            if chain.skip_filter[later_prog.id()] {
                continue;
            }
            match &chain.bindings[later_prog.id()] {
                FilterBinding::Single { col_idx: c, .. } if *c == col_idx => return false,
                FilterBinding::Batch { col_indices, .. } if col_indices.contains(&col_idx) => {
                    return false;
                }
                _ => {}
            }
        }
        true
    }

    /// Decodes (selectively when `allow_selected` holds and survival is at most
    /// `1 / select_denom`, otherwise densely) and materializes `cols` in `win`.
    /// Returns `Ok(false)` when a short-read split leaves `win.sel` empty.
    fn prepare_filter_columns(
        &mut self,
        chain: &FilterChain,
        win: &mut RowWindow,
        cols: &[usize],
        allow_selected: bool,
        select_denom: usize,
        mut pool: Option<&mut BufPool>,
    ) -> Result<bool> {
        if allow_selected
            && !win.sel.is_all()
            && win.sel.selected_count().saturating_mul(select_denom) <= win.sel.len()
        {
            let cur_pos = win
                .next_filter_pos()
                .expect("running filter has active position");
            for &c in cols {
                if win.columns[c].is_undecoded() && self.columns[c].nested.is_none() {
                    let compact_views = !self.is_exclusive_filter_only(c, chain, cur_pos);
                    self.decode_filter_column_selected(win, c, compact_views, pool.as_deref_mut())?;
                    if win.sel.is_empty() {
                        break;
                    }
                }
            }
        }
        if !win.sel.is_empty() && cols.iter().any(|&c| win.columns[c].is_undecoded()) {
            self.ensure_columns_decoded(win, cols, pool)?;
        }
        if win.sel.is_empty() {
            return Ok(false);
        }
        for &c in cols {
            win.columns[c].materialize(&self.columns[c].ir_type)?;
        }
        Ok(true)
    }

    /// Narrows any existing `WindowColumn::Selected` columns in `win` according
    /// to `rel_sel` (whose length equals the prior `selected_count`), deferring
    /// physical gathering via ascending `u16` positions when `col.len() <= 65_536`.
    /// Sparse byte-view columns dropping below 25% cumulative survival are still
    /// compacted eagerly so dead page buffers are released right away.
    fn compact_selected_columns(
        &self,
        win: &mut RowWindow,
        rel_sel: RelativeMask<'_>,
    ) -> Result<()> {
        let rel_len = rel_sel.len();
        let next_len = rel_sel.selected_count();
        if next_len == 0 {
            drop_selected_columns(win);
            return Ok(());
        }
        if next_len == rel_len {
            return Ok(());
        }
        let eager_release_views = next_len.saturating_mul(4) < rel_len;
        let mut owned_rel: Option<WindowSelection> = None;
        for (c, win_col) in win.columns.iter_mut().enumerate() {
            if !matches!(win_col, WindowColumn::Selected { .. }) {
                continue;
            }
            let WindowColumn::Selected { col, rel_pos } =
                std::mem::replace(win_col, WindowColumn::Consumed)
            else {
                unreachable!();
            };
            if col.len() <= MAX_FILTER_WINDOW_ROWS {
                let next_pos = match rel_pos {
                    Some(mut pos) => {
                        debug_assert_eq!(pos.len(), rel_len);
                        compact_u16_in_place(&mut pos, rel_sel);
                        pos
                    }
                    None => {
                        debug_assert_eq!(col.len(), rel_len);
                        collect_u16_positions(next_len, rel_sel)
                    }
                };
                let is_view = matches!(
                    self.columns[c].ir_type,
                    IrType::Utf8View | IrType::BinaryView
                );
                if is_view && next_len.saturating_mul(4) < col.len() {
                    let gathered = gather_u16_indices(&col, &self.columns[c].ir_type, &next_pos)?;
                    let compacted = compact_sparse_view_column(gathered, &[], 0, false)?;
                    *win_col = WindowColumn::Selected {
                        col: compacted,
                        rel_pos: None,
                    };
                } else {
                    *win_col = WindowColumn::Selected {
                        col,
                        rel_pos: Some(next_pos),
                    };
                }
            } else {
                let materialized =
                    WindowColumn::materialize_selected(col, &self.columns[c].ir_type, rel_pos)?;
                let rel_view = match rel_sel {
                    RelativeMask::View(view) => view,
                    RelativeMask::Borrowed { mask, .. } => owned_rel
                        .get_or_insert_with(|| WindowSelection::from_mask(mask))
                        .as_view(),
                };
                let mut compacted =
                    compact_column_view(materialized, &self.columns[c].ir_type, rel_view)?;
                if eager_release_views {
                    compacted = compact_sparse_view_column(compacted, &[], 0, false)?;
                }
                *win_col = WindowColumn::Selected {
                    col: compacted,
                    rel_pos: None,
                };
            }
        }
        Ok(())
    }

    /// Intersects `win.sel` with full-window `mask` while keeping any existing
    /// `WindowColumn::Selected` columns aligned to `win.sel.selected_count()`.
    fn apply_window_mask(&self, win: &mut RowWindow, mask: BitSlice<'_>) -> Result<()> {
        let has_selected = win
            .columns
            .iter()
            .any(|col| matches!(col, WindowColumn::Selected { .. }));
        if !has_selected {
            win.sel.and_mask(mask);
            return Ok(());
        }
        if matches!(win.sel, WindowSelection::All(_)) {
            assert_eq!(
                mask.len(),
                win.sel.len(),
                "WindowSelection::and_mask_returning_relative length mismatch"
            );
            let selected = mask.valid_count();
            win.sel = WindowSelection::from_mask(mask);
            return self.compact_selected_columns(win, RelativeMask::Borrowed { mask, selected });
        }
        let rel_sel = win.sel.and_mask_returning_relative(mask);
        self.compact_selected_columns(win, RelativeMask::View(rel_sel.as_view()))
    }

    /// Intersects `win.sel` with relative `rel_mask` (length `win.sel.selected_count()`)
    /// while keeping any existing `WindowColumn::Selected` columns aligned.
    fn apply_relative_mask(&self, win: &mut RowWindow, rel_mask: BitSlice<'_>) -> Result<()> {
        let prev_sel = win.sel.selected_count();
        let next_sel = rel_mask.valid_count();
        win.sel.and_relative(rel_mask);
        if next_sel == 0 {
            drop_selected_columns(win);
            return Ok(());
        }
        if next_sel == prev_sel {
            return Ok(());
        }
        self.compact_selected_columns(
            win,
            RelativeMask::Borrowed {
                mask: rel_mask,
                selected: next_sel,
            },
        )
    }
}

/// Borrowed relative narrowing mask for [`RowGroupState::compact_selected_columns`],
/// avoiding [`WindowSelection`] allocation when narrowing `u16` index buffers.
#[derive(Clone, Copy)]
enum RelativeMask<'a> {
    View(SelectionView<'a>),
    Borrowed { mask: BitSlice<'a>, selected: usize },
}

impl RelativeMask<'_> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::View(view) => view.len(),
            Self::Borrowed { mask, .. } => mask.len(),
        }
    }

    #[inline]
    fn selected_count(self) -> usize {
        match self {
            Self::View(view) => view.selected_count(),
            Self::Borrowed { selected, .. } => selected,
        }
    }

    #[inline]
    fn for_each_word(self, mut f: impl FnMut(usize, u64)) {
        match self {
            Self::View(SelectionView::Empty(_)) => {}
            Self::View(SelectionView::All(len)) => {
                let full = len / 64;
                for wi in 0..full {
                    f(wi * 64, u64::MAX);
                }
                let rem = len % 64;
                if rem > 0 {
                    f(full * 64, low_bits(rem as u32));
                }
            }
            Self::View(SelectionView::Mask(mask)) => {
                if mask.bit_offset() == 0 {
                    let words = mask.words();
                    let full = mask.len() / 64;
                    for (wi, &word) in words[..full].iter().enumerate() {
                        f(wi * 64, word);
                    }
                    let rem = mask.len() % 64;
                    if rem > 0 {
                        f(full * 64, words[full] & low_bits(rem as u32));
                    }
                } else {
                    let mut base = 0usize;
                    while base < mask.len() {
                        let (word, width) = mask.word_at(base);
                        f(base, word);
                        base += width;
                    }
                }
            }
            Self::Borrowed { mask, .. } => {
                let chunks = BitChunks::new(mask.bytes(), mask.offset(), mask.len());
                let full = chunks.chunk_len();
                for (wi, word) in chunks.iter().enumerate() {
                    f(wi * 64, word);
                }
                let rem = chunks.remainder_len();
                if rem > 0 {
                    f(full * 64, chunks.remainder_bits() & low_bits(rem as u32));
                }
            }
        }
    }
}

/// Compacts deferred `u16` row positions in place across set bit words of
/// `rel_sel`, avoiding per-bit run stitching on scattered filter masks.
#[inline]
fn compact_u16_in_place(pos: &mut Vec<u16>, rel_sel: RelativeMask<'_>) {
    let mut write = 0usize;
    rel_sel.for_each_word(|base, mut word| {
        if word == 0 {
            return;
        }
        if word == u64::MAX {
            if write != base {
                pos.copy_within(base..base + 64, write);
            }
            write += 64;
            return;
        }
        while word != 0 {
            let tz = word.trailing_zeros() as usize;
            pos[write] = pos[base + tz];
            write += 1;
            word &= word - 1;
        }
    });
    pos.truncate(write);
}

/// Collects ascending set bit indices (`< 65_536`) of `rel_sel` via a 64-entry
/// stack buffer so each 64-bit word performs one slice extend without per-bit
/// capacity checks.
#[inline]
fn collect_u16_positions(next_len: usize, rel_sel: RelativeMask<'_>) -> Vec<u16> {
    let mut pos = Vec::with_capacity(next_len);
    let mut tmp = [0u16; 64];
    rel_sel.for_each_word(|base, mut word| {
        if word == 0 {
            return;
        }
        let mut n = 0usize;
        while word != 0 {
            tmp[n & 63] = (base + word.trailing_zeros() as usize) as u16;
            n += 1;
            word &= word - 1;
        }
        pos.extend_from_slice(&tmp[..n]);
    });
    debug_assert_eq!(pos.len(), next_len);
    pos
}
