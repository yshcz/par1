//! Conjunctive [`FilterChain`] execution for [`RowGroupDecoder`]: page-level
//! offload dispatch (nullability, dictionary masks, `PLAIN` byte-array and
//! fixed-width scans), host-side fallback execution, adaptive filter
//! reordering, and live-column mask compaction.

use std::time::Instant;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::schema::IrType;
use std::sync::Arc;

use par1_ir::{IrBatch, Mask, Validity};

use super::super::adaptive::{FilterFeedback, rank_adaptive_filters};
use super::types::{FilterBinding, FilterChain, MAX_FILTER_WINDOW_ROWS, RowWindow, WindowColumn};
use super::{RowGroupDecoder, chunk_ended};
use crate::compact::{
    compact_column, compact_shared_column, compact_sparse_view_column, compact_validity,
};
use crate::filter::FilterOrder;
use crate::filter::compile::{CompiledPred, FilterProg, TypedPred};
use crate::filter::run::{filter_column, run_batch_filter, run_column_filter, struct_leaf};
use crate::flat::{DictFilterCtl, DictFilterMode, FilterStep, PredFilterCtl};
use crate::selection::WindowSelection;
use crate::value::dict_filter::DictCacheKey;

impl RowGroupDecoder {
    /// Runs active filters on `win` if any remain, without cloning
    /// [`FilterChain`] per window, records pre/post-filter payload page
    /// survival before `OFFSET`/`LIMIT`, and updates [`FilterOrder::Adaptive`]
    /// order at clean window boundaries.
    pub(super) fn run_active_filters_on_window(&mut self, win: &mut RowWindow) -> Result<()> {
        let Some(mut chain) = self.filter_chain.take() else {
            return Ok(());
        };
        let res = if win.next_filter_pos < chain.run_order.len() {
            self.run_window_filters(win, &mut chain)
        } else {
            Ok(())
        };
        let filters_done = win.next_filter_pos >= chain.run_order.len();
        self.filter_chain = Some(chain);
        res?;
        if filters_done {
            self.record_payload_pages_for_window(win);
        }
        Ok(())
    }

    /// Records one filter runtime measurement for both [`RowGroupReport`] and
    /// intra-RG [`FilterOrder::Adaptive`] ranking.
    fn record_filter_sample(
        &mut self,
        id: usize,
        rows_in: u64,
        rows_out: u64,
        rows_scanned: u64,
        run_nanos: u64,
    ) {
        if let Some(m) = self.filter_metrics.get_mut(id) {
            m.rows_in = m.rows_in.saturating_add(rows_in);
            m.rows_out = m.rows_out.saturating_add(rows_out);
            m.run_nanos = m.run_nanos.saturating_add(run_nanos);
        }
        if let Some(ev) = self.filter_eval_rows.get_mut(id) {
            *ev = ev.saturating_add(rows_scanned.max(rows_in));
        }
        if let Some(stat) = self.rg_adaptive_stats.get_mut(id) {
            stat.add_window(rows_in, rows_out, rows_scanned, run_nanos);
        }
    }

    /// Whether no queued short-read tail is mid-way through filter execution,
    /// so mutating `chain.run_order` cannot skip or duplicate a filter.
    fn can_reorder_filters(&self, num_filters: usize) -> bool {
        match self.stage.as_open() {
            Some(open) => open
                .pending_windows
                .iter()
                .all(|w| w.next_filter_pos == 0 || w.next_filter_pos >= num_filters),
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

    /// Commits a page-level [`FilterStep`] onto `win`, splitting any short-read
    /// tail, narrowing `win.sel`, updating `win.columns[col_idx]` and view-sharing
    /// flags, and recording filter metrics. Returns `Ok(false)` on
    /// [`FilterStep::Fallback`].
    fn apply_filter_step(
        &mut self,
        win: &mut RowWindow,
        col_idx: usize,
        filter_id: usize,
        step: FilterStep,
        rows_scanned_all: bool,
        start: Instant,
    ) -> Result<bool> {
        let want = win.sel.len();
        let (mask, values, peeked) = match step {
            FilterStep::Fallback => return Ok(false),
            FilterStep::Consumed(mask) => (mask, None, false),
            FilterStep::Peeked(mask) => (mask, None, true),
            FilterStep::Selected { mask, values } => (mask, Some(*values), false),
        };
        if mask.is_empty() {
            return Err(chunk_ended(&self.columns[col_idx], self.row_group));
        }
        if mask.len() < want {
            self.split_open_window(win, mask.len());
        }
        let rows_in = win.sel.selected_count() as u64;
        let rows_scanned = if rows_scanned_all {
            win.sel.len() as u64
        } else {
            rows_in
        };
        self.apply_window_mask(win, mask.mask())?;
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
        if col_idx < self.output_columns
            && matches!(
                self.columns[col_idx].ir_type,
                IrType::Utf8View | IrType::BinaryView
            )
            && win.columns[col_idx].is_undecoded()
            && !win.shared_view_columns.contains(&col_idx)
        {
            win.shared_view_columns.push(col_idx);
        }
        self.record_window_sample(win, filter_id, rows_in, rows_scanned, start);
        Ok(true)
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
        win: &mut RowWindow,
        chain: &FilterChain,
        filter_id: usize,
        allow_dictionary_cache: bool,
        col_idx: usize,
        struct_path: &[usize],
        compiled: &CompiledPred,
    ) -> Result<()> {
        let keeps_all = match compiled.pred {
            TypedPred::AlwaysTrue => true,
            TypedPred::IsNotNull => compiled.null_allowed,
            _ => false,
        };
        if keeps_all || matches!(compiled.pred, TypedPred::AlwaysFalse) {
            let rows_in = win.sel.selected_count() as u64;
            let rows_scanned = win.sel.len() as u64;
            let rows_out = if keeps_all {
                rows_in
            } else {
                win.sel = WindowSelection::None(win.sel.len());
                Self::drop_selected_columns(win);
                0
            };
            self.record_filter_sample(filter_id, rows_in, rows_out, rows_scanned, 0);
            return Ok(());
        }

        let exclusive_filter_only =
            self.is_exclusive_filter_only(col_idx, chain, win.next_filter_pos);
        let flat_undecoded = struct_path.is_empty()
            && win.columns[col_idx].is_undecoded()
            && self.columns[col_idx].nested.is_none();

        if flat_undecoded {
            let is_null_only = matches!(compiled.pred, TypedPred::IsNull | TypedPred::IsNotNull);

            // Try page-level offload (Null -> Dict -> PLAIN bytes -> PLAIN fixed)
            // before decoding values into a window column.
            self.open_and_flush_column(col_idx)?;
            let dict_key = (allow_dictionary_cache && self.dictionary_pruning && !is_null_only)
                .then(|| DictCacheKey {
                    filter_id,
                    target_type: self.columns[col_idx].ir_type.clone(),
                });
            let dict = dict_key.as_ref().map(|key| DictFilterCtl {
                mode: self.choose_dict_filter_mode(
                    win,
                    chain,
                    filter_id,
                    col_idx,
                    exclusive_filter_only,
                    0,
                ),
                key,
                budget_bytes: self.dict_filter_budget,
            });
            let ctl = PredFilterCtl {
                sel: &win.sel,
                pred: &compiled.pred,
                null_allowed: compiled.null_allowed,
                exclusive_filter_only,
                dict,
            };
            let start = Instant::now();
            let step = self
                .flat_decoder_mut(col_idx)?
                .filter_pred(&ctl, &mut |dict_col| {
                    filter_column(dict_col, None, compiled)
                })?;
            let rows_scanned_all = matches!(step, FilterStep::Consumed(_) | FilterStep::Peeked(_));
            if self.apply_filter_step(win, col_idx, filter_id, step, rows_scanned_all, start)? {
                return Ok(());
            }

            let is_var_bytes = matches!(
                self.columns[col_idx].ir_type,
                IrType::Utf8
                    | IrType::LargeUtf8
                    | IrType::Utf8View
                    | IrType::Binary
                    | IrType::LargeBinary
                    | IrType::BinaryView
            );
            let use_selected = if is_var_bytes {
                win.sel.selected_count().saturating_mul(2) <= win.sel.len()
            } else {
                win.sel.selected_count().saturating_mul(8) <= win.sel.len()
            };
            if !win.sel.is_all() && use_selected {
                self.decode_filter_column_selected(win, col_idx, !exclusive_filter_only)?;
            }
        }

        if win.columns[col_idx].is_undecoded() {
            self.ensure_columns_decoded(win, &[col_idx])?;
        }
        if win.sel.is_empty() {
            return Ok(());
        }
        win.columns[col_idx].materialize(&self.columns[col_idx].ir_type)?;
        let rows_in = win.sel.selected_count() as u64;
        let start = Instant::now();
        match &win.columns[col_idx] {
            WindowColumn::Selected { col: arr, rel_pos } => {
                debug_assert!(rel_pos.is_none());
                debug_assert!(struct_path.is_empty());
                debug_assert_eq!(arr.len(), win.sel.selected_count());
                let rel_mask = filter_column(arr, None, compiled)?;
                if exclusive_filter_only {
                    win.columns[col_idx] = WindowColumn::Consumed;
                }
                self.apply_relative_mask(win, rel_mask.mask())?;
                self.record_window_sample(win, filter_id, rows_in, rows_in, start);
            }
            WindowColumn::Dense(arr) => {
                let rows_scanned = win.sel.len() as u64;
                let mask = if struct_path.is_empty() {
                    filter_column(arr, None, compiled)?
                } else {
                    struct_leaf(arr, struct_path)?.filter(compiled)?
                };
                self.apply_window_mask(win, mask.mask())?;
                self.record_window_sample(win, filter_id, rows_in, rows_scanned, start);
            }
            WindowColumn::Undecoded | WindowColumn::Consumed => {
                unreachable!("filter column decoded")
            }
        }
        Ok(())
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
        let ratio = match self.filter_metrics.get(filter_id) {
            Some(m) if m.rows_in > 0 => Some(m.rows_out as f64 / m.rows_in as f64),
            _ => chain
                .prior_feedback
                .get(filter_id)
                .and_then(FilterFeedback::pass_ratio),
        };
        ratio.is_some_and(|r| r < MAX_PASS_RATIO)
    }

    /// Chooses the [`DictFilterMode`] for running filter `filter_id` against
    /// dictionary-encoded `col_idx` across both built-in predicates and user
    /// [`ColumnFilter`](crate::filter::ColumnFilter) hooks.
    fn choose_dict_filter_mode(
        &self,
        win: &RowWindow,
        chain: &FilterChain,
        filter_id: usize,
        col_idx: usize,
        exclusive_filter_only: bool,
        exclusive_skip_denom: usize,
    ) -> DictFilterMode {
        let is_view = matches!(
            self.columns[col_idx].ir_type,
            IrType::Utf8View | IrType::BinaryView
        );
        if exclusive_filter_only {
            if exclusive_skip_denom > 0
                && !win.sel.is_all()
                && win
                    .sel
                    .selected_count()
                    .saturating_mul(exclusive_skip_denom)
                    <= win.sel.len()
            {
                DictFilterMode::PruneOnly
            } else {
                DictFilterMode::Consume
            }
        } else if matches!(win.sel, WindowSelection::All(_)) {
            DictFilterMode::Select
        } else if win.sel.selected_count().saturating_mul(2) <= win.sel.len()
            || (is_view && !self.view_peek_pays(chain, filter_id))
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
        self.record_filter_sample(filter_id, rows_in, rows_out, rows_scanned, elapsed);
    }

    /// Records the current generation of the dynamic filter `id`, resetting
    /// its feedback if the generation advanced since it was last seen.
    /// Returns whether it advanced.
    fn refresh_dynamic_generation(
        &mut self,
        prior_feedback: &mut [FilterFeedback],
        id: usize,
        generation: u64,
    ) -> bool {
        let advanced = self.dynamic_generations[id].is_some_and(|prev| prev != generation);
        if advanced {
            self.rg_adaptive_stats[id] = FilterFeedback::default();
            if let Some(prior) = prior_feedback.get_mut(id) {
                *prior = FilterFeedback::default();
            }
        }
        self.dynamic_generations[id] = Some(generation);
        advanced
    }

    /// Re-ranks `chain.run_order` under [`FilterOrder::Adaptive`] from this
    /// row group's feedback, falling back to the prior feedback of filters
    /// without enough samples yet. Does nothing for fixed order, a single
    /// filter, or while a queued window is mid-way through filtering.
    fn rerank_filters(&self, chain: &mut FilterChain) {
        let num_filters = chain.run_order.len();
        if chain.plan.order() != FilterOrder::Adaptive
            || num_filters <= 1
            || !self.can_reorder_filters(num_filters)
        {
            return;
        }
        let effective: Vec<FilterFeedback> = (0..num_filters)
            .map(|i| {
                if self.rg_adaptive_stats[i].has_min_samples() {
                    self.rg_adaptive_stats[i]
                } else {
                    chain.prior_feedback.get(i).copied().unwrap_or_default()
                }
            })
            .collect();
        chain.run_order = rank_adaptive_filters(&chain.cold_keys, &effective);
    }

    /// Runs active filters on `win` starting at `win.next_filter_pos`,
    /// preserving `FilterOrder::Fixed` registration order, snapshotting
    /// `DynamicFilter` at window start, sharing decoded columns in
    /// `win.columns`, measuring execution time excluding column decode and
    /// initialization overhead, and periodically reordering under
    /// `FilterOrder::Adaptive`.
    fn run_window_filters(&mut self, win: &mut RowWindow, chain: &mut FilterChain) -> Result<()> {
        let num_filters = chain.run_order.len();
        let mut dynamic_gen_changed = false;

        // Before running window filters from scratch, check if any
        // DynamicFilter generation advanced since setup or the prior window
        // (e.g. during chunk I/O or after hand-off) so stale prior stats are
        // invalidated before selecting window 0's execution order.
        if win.next_filter_pos == 0 {
            for prog in chain.plan.filters() {
                if let FilterProg::Dynamic { id, source, .. } = prog {
                    dynamic_gen_changed |= self.refresh_dynamic_generation(
                        &mut chain.prior_feedback,
                        *id,
                        source.generation(),
                    );
                }
            }
            if dynamic_gen_changed {
                self.rerank_filters(chain);
            }
        }

        while win.next_filter_pos < num_filters {
            if win.sel.is_empty() {
                win.next_filter_pos = num_filters;
                break;
            }
            let filter_idx = chain.run_order[win.next_filter_pos];
            let prog = &chain.plan.filters()[filter_idx];
            if chain.skip_filter[prog.id()] {
                win.next_filter_pos += 1;
                continue;
            }
            match prog {
                FilterProg::Pred { id, pred: compiled } => {
                    let (col_idx, struct_path) = chain.single_binding(*id)?;
                    self.run_compiled_pred_filter(
                        win,
                        chain,
                        *id,
                        true,
                        col_idx,
                        struct_path,
                        compiled,
                    )?;
                }
                FilterProg::Dynamic { id, source, .. } => {
                    let id = *id;
                    dynamic_gen_changed |= self.refresh_dynamic_generation(
                        &mut chain.prior_feedback,
                        id,
                        source.generation(),
                    );

                    // Snapshot at THIS window (never cache None across the RG).
                    let compiled = match source.current() {
                        Some(pred) => prog.compile_dynamic_snapshot(Some(&pred))?,
                        None => None,
                    };
                    if let Some(compiled) = compiled {
                        let (col_idx, struct_path) = chain.single_binding(id)?;
                        // Generation and predicate reads are not an atomic
                        // snapshot, so no dictionary mask can be reused.
                        self.run_compiled_pred_filter(
                            win,
                            chain,
                            id,
                            false,
                            col_idx,
                            struct_path,
                            &compiled,
                        )?;
                    } else {
                        let rows_in = win.sel.selected_count() as u64;
                        self.record_filter_sample(id, rows_in, rows_in, rows_in, 0);
                    }
                }
                FilterProg::Column { id, filter, target } => {
                    let (col_idx, struct_path) = chain.single_binding(*id)?;
                    let exclusive_filter_only =
                        self.is_exclusive_filter_only(col_idx, chain, win.next_filter_pos);
                    let flat_undecoded = struct_path.is_empty()
                        && win.columns[col_idx].is_undecoded()
                        && self.columns[col_idx].nested.is_none();
                    // Run once on the dictionary page rather than per window.
                    // A hook on Dictionary(K, V) expects the full dictionary
                    // layout, not just the values column.
                    if self.dictionary_pruning
                        && flat_undecoded
                        && !matches!(self.columns[col_idx].ir_type, IrType::Dict { .. })
                    {
                        self.open_and_flush_column(col_idx)?;
                        let dict_key = DictCacheKey {
                            filter_id: *id,
                            target_type: self.columns[col_idx].ir_type.clone(),
                        };
                        let dict = DictFilterCtl {
                            mode: self.choose_dict_filter_mode(
                                win,
                                chain,
                                *id,
                                col_idx,
                                exclusive_filter_only,
                                8,
                            ),
                            key: &dict_key,
                            budget_bytes: self.dict_filter_budget,
                        };
                        let col_ty = self.columns[col_idx].ir_type.clone();
                        let start = Instant::now();
                        let step = self.flat_decoder_mut(col_idx)?.filter_dict_hook(
                            &win.sel,
                            &dict,
                            filter.passes_null(),
                            &mut |dict_col| {
                                run_column_filter(dict_col, &col_ty, None, filter.as_ref())
                            },
                        )?;
                        if self.apply_filter_step(win, col_idx, *id, step, false, start)? {
                            win.next_filter_pos += 1;
                            continue;
                        }
                    }

                    if flat_undecoded
                        && !win.sel.is_all()
                        && win.sel.selected_count().saturating_mul(2) <= win.sel.len()
                    {
                        self.decode_filter_column_selected(win, col_idx, !exclusive_filter_only)?;
                    } else if win.columns[col_idx].is_undecoded() {
                        self.ensure_columns_decoded(win, &[col_idx])?;
                    }
                    if win.sel.is_empty() {
                        win.next_filter_pos = num_filters;
                        break;
                    }
                    win.columns[col_idx].materialize(&self.columns[col_idx].ir_type)?;
                    let rows_in = win.sel.selected_count() as u64;
                    let start = Instant::now();
                    match &win.columns[col_idx] {
                        WindowColumn::Selected { col: arr, rel_pos } => {
                            debug_assert!(rel_pos.is_none());
                            debug_assert!(struct_path.is_empty());
                            debug_assert_eq!(arr.len(), win.sel.selected_count());
                            let rel_mask =
                                run_column_filter(arr, &target.data_type, None, filter.as_ref())?;
                            if exclusive_filter_only {
                                win.columns[col_idx] = WindowColumn::Consumed;
                            }
                            self.apply_relative_mask(win, rel_mask.mask())?;
                        }
                        WindowColumn::Dense(arr) => {
                            let leaf = struct_leaf(arr, struct_path)?;
                            if win.sel.is_all() {
                                let mask = run_column_filter(
                                    leaf.column(),
                                    &target.data_type,
                                    leaf.ancestor_mask(),
                                    filter.as_ref(),
                                )?;
                                self.apply_window_mask(win, mask.mask())?;
                            } else {
                                let leaf_column = leaf.column().clone();
                                let compact_leaf =
                                    compact_column(leaf_column, &target.data_type, &win.sel)?;
                                let compact_ancestor = if let Some(mask) = leaf.ancestor_mask() {
                                    let mut bits = BitBufferBuilder::new(mask.len());
                                    bits.append_bitmap(mask.bytes(), mask.offset(), mask.len());
                                    match Validity::from_bitmap(bits.finish_bitmap()) {
                                        Some(v) => compact_validity(v, &win.sel)?,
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
                                self.apply_relative_mask(win, rel_mask.mask())?;
                            }
                        }
                        WindowColumn::Undecoded | WindowColumn::Consumed => {
                            unreachable!("Column filter column decoded")
                        }
                    }
                    self.record_window_sample(win, *id, rows_in, rows_in, start);
                }
                FilterProg::Batch { id, filter, .. } => {
                    let FilterBinding::Batch {
                        schema,
                        col_indices,
                    } = &chain.bindings[*id]
                    else {
                        return Err(ParquetError::general("Batch filter binding mismatch"));
                    };
                    if !win.sel.is_all()
                        && win.sel.selected_count().saturating_mul(2) <= win.sel.len()
                    {
                        for &c in col_indices {
                            if win.columns[c].is_undecoded() && self.columns[c].nested.is_none() {
                                let compact_views =
                                    !self.is_exclusive_filter_only(c, chain, win.next_filter_pos);
                                self.decode_filter_column_selected(win, c, compact_views)?;
                                if win.sel.is_empty() {
                                    break;
                                }
                            }
                        }
                    }
                    if !win.sel.is_empty() {
                        self.ensure_columns_decoded(win, col_indices)?;
                    }
                    if win.sel.is_empty() {
                        win.next_filter_pos = num_filters;
                        break;
                    }
                    for &c in col_indices {
                        win.columns[c].materialize(&self.columns[c].ir_type)?;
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
                        self.apply_window_mask(win, mask.mask())?;
                    } else {
                        self.apply_relative_mask(win, mask.mask())?;
                    }
                    self.record_window_sample(win, *id, rows_in, rows_in, start);
                }
            }
            win.next_filter_pos += 1;
        }

        self.windows_filtered = self.windows_filtered.saturating_add(1);
        if dynamic_gen_changed
            || self.windows_filtered <= 2
            || self.windows_filtered.is_multiple_of(4)
        {
            self.rerank_filters(chain);
        }

        Ok(())
    }

    /// Drops any `WindowColumn::Selected` entries once `win.sel` becomes empty.
    fn drop_selected_columns(win: &mut RowWindow) {
        for col in &mut win.columns {
            if matches!(col, WindowColumn::Selected { .. }) {
                *col = WindowColumn::Consumed;
            }
        }
    }

    /// Narrows any existing `WindowColumn::Selected` columns in `win` according
    /// to `rel_sel` (whose length equals the prior `selected_count`), deferring
    /// physical gathering via ascending `u16` positions when `col.len() <= 65_536`.
    /// Sparse byte-view columns dropping below 25% cumulative survival are still
    /// compacted eagerly so dead page buffers are released right away.
    fn compact_selected_columns(
        &self,
        win: &mut RowWindow,
        rel_sel: &WindowSelection,
    ) -> Result<()> {
        if rel_sel.is_empty() {
            Self::drop_selected_columns(win);
            return Ok(());
        }
        if rel_sel.is_all() {
            return Ok(());
        }
        let next_len = rel_sel.selected_count();
        let eager_release_views = next_len.saturating_mul(4) < rel_sel.len();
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
                        debug_assert_eq!(pos.len(), rel_sel.len());
                        let mut write = 0usize;
                        for run in rel_sel.iter_runs() {
                            for r in run {
                                pos[write] = pos[r];
                                write += 1;
                            }
                        }
                        pos.truncate(write);
                        pos
                    }
                    None => {
                        debug_assert_eq!(col.len(), rel_sel.len());
                        let mut pos = Vec::with_capacity(next_len);
                        for run in rel_sel.iter_runs() {
                            for r in run {
                                pos.push(r as u16);
                            }
                        }
                        pos
                    }
                };
                let is_view = matches!(
                    self.columns[c].ir_type,
                    IrType::Utf8View | IrType::BinaryView
                );
                if is_view && next_len.saturating_mul(4) < col.len() {
                    let gathered = crate::gather::gather_u16_indices(
                        &col,
                        &self.columns[c].ir_type,
                        &next_pos,
                    )?;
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
                let mut compacted =
                    compact_column(materialized, &self.columns[c].ir_type, rel_sel)?;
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
    fn apply_window_mask(&self, win: &mut RowWindow, mask: Mask<'_>) -> Result<()> {
        let has_selected = win
            .columns
            .iter()
            .any(|col| matches!(col, WindowColumn::Selected { .. }));
        if !has_selected {
            win.sel.and_mask(mask);
            return Ok(());
        }
        let rel_sel = win.sel.and_mask_returning_relative(mask);
        self.compact_selected_columns(win, &rel_sel)
    }

    /// Intersects `win.sel` with relative `rel_mask` (length `win.sel.selected_count()`)
    /// while keeping any existing `WindowColumn::Selected` columns aligned.
    fn apply_relative_mask(&self, win: &mut RowWindow, rel_mask: Mask<'_>) -> Result<()> {
        let prev_sel = win.sel.selected_count();
        let next_sel = rel_mask.valid_count();
        win.sel.and_relative(rel_mask);
        if next_sel == 0 {
            Self::drop_selected_columns(win);
            return Ok(());
        }
        if next_sel == prev_sel {
            return Ok(());
        }
        let has_selected = win
            .columns
            .iter()
            .any(|col| matches!(col, WindowColumn::Selected { .. }));
        if has_selected {
            let rel_sel = WindowSelection::from_mask(rel_mask);
            self.compact_selected_columns(win, &rel_sel)?;
        }
        Ok(())
    }
}
