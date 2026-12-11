//! Conjunctive window filter dispatch, dictionary and PLAIN byte-array fast
//! paths, adaptive filter reordering, and live-column mask compaction for
//! [`RowGroupDecoder`].

use std::time::Instant;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::schema::DataType as IrType;
use par1_ir::{Bitmap, IrColumn, IrNulls, Mask};

use super::super::adaptive::{FilterFeedback, rank_adaptive_filters};
use super::types::{ActiveFilters, BoundColumn, FilterBinding, RowWindow, WindowColumn};
use super::{RowGroupDecoder, checked_batch, chunk_ended};
use crate::compact::{
    compact_column, compact_ir_nulls, compact_shared_column, compact_sparse_view_column,
};
use crate::filter::FilterOrder;
use crate::filter::compile::{BytesPred, CompiledColumnPredicate, CompiledFilter, TypedPredicate};
use crate::filter::eval::{eval_batch_evaluator, eval_column, eval_column_evaluator, struct_leaf};
use crate::flat::{DictEvalMode, DictFilterOutcome as IrDictFilterOutcome, PlainEvalMode};
use crate::selection::WindowSelection;
use crate::value::dict_filter::DictCacheKey;

impl RowGroupDecoder {
    /// Runs active filters on `win` if any remain, without cloning
    /// [`ActiveFilters`] per window, records pre/post-filter payload page
    /// survival before `OFFSET`/`LIMIT`, and updates [`FilterOrder::Adaptive`]
    /// order at clean window boundaries.
    pub(super) fn run_active_filters_on_window(&mut self, win: &mut RowWindow) -> Result<()> {
        let Some(mut af) = self.active_filters.take() else {
            return Ok(());
        };
        let res = if win.next_filter_pos < af.eval_order.len() {
            self.evaluate_window_filters(win, &mut af)
        } else {
            Ok(())
        };
        let filters_done = win.next_filter_pos >= af.eval_order.len();
        self.active_filters = Some(af);
        res?;
        if filters_done {
            self.record_payload_pages_for_window(win);
        }
        Ok(())
    }

    /// Records one filter evaluation measurement for both [`RowGroupReport`]
    /// and intra-RG [`FilterOrder::Adaptive`] ranking.
    fn record_filter_sample(
        &mut self,
        id: usize,
        rows_in: u64,
        rows_out: u64,
        rows_evaluated: u64,
        eval_nanos: u64,
    ) {
        if let Some(m) = self.filter_metrics.get_mut(id) {
            m.rows_in = m.rows_in.saturating_add(rows_in);
            m.rows_out = m.rows_out.saturating_add(rows_out);
            m.eval_nanos = m.eval_nanos.saturating_add(eval_nanos);
        }
        if let Some(ev) = self.filter_eval_rows.get_mut(id) {
            *ev = ev.saturating_add(rows_evaluated.max(rows_in));
        }
        if let Some(stat) = self.rg_adaptive_stats.get_mut(id) {
            stat.add_window(rows_in, rows_out, rows_evaluated, eval_nanos);
        }
    }

    /// Whether no queued short-read tail is mid-way through filter evaluation,
    /// so mutating `af.eval_order` cannot skip or duplicate a filter.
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
    /// active filter in `af.eval_order[cur_pos + 1..]`, making non-materializing
    /// fast paths (`eval_nulls` and dictionary key evaluation) sound.
    fn is_exclusive_filter_only(&self, col_idx: usize, af: &ActiveFilters, cur_pos: usize) -> bool {
        if !self.columns[col_idx].usage.is_filter_only() {
            return false;
        }
        for &later_idx in &af.eval_order[cur_pos + 1..] {
            let later_cf = &af.compiled.filters()[later_idx];
            if af.skip_filter[later_cf.id()] {
                continue;
            }
            match &af.bindings[later_cf.id()] {
                FilterBinding::Single { col_idx: c, .. } if *c == col_idx => return false,
                FilterBinding::Batch { col_indices, .. } if col_indices.contains(&col_idx) => {
                    return false;
                }
                _ => {}
            }
        }
        true
    }

    /// Evaluates a compiled single-column predicate (static or dynamic snapshot)
    /// on `win`, using the nulls-only and dictionary pre-evaluation fast paths
    /// whenever eligible and falling back to row-level decoding otherwise.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing Column and DynamicColumn evaluation logic"
    )]
    fn eval_compiled_column_filter(
        &mut self,
        win: &mut RowWindow,
        af: &ActiveFilters,
        filter_id: usize,
        allow_dictionary_cache: bool,
        col_idx: usize,
        struct_path: &[usize],
        compiled: &CompiledColumnPredicate,
    ) -> Result<()> {
        let keeps_all = match compiled.predicate {
            TypedPredicate::AlwaysTrue => true,
            TypedPredicate::IsNotNull => compiled.null_allowed,
            _ => false,
        };
        if keeps_all || matches!(compiled.predicate, TypedPredicate::AlwaysFalse) {
            let rows_in = win.sel.selected_count() as u64;
            let rows_eval = win.sel.len() as u64;
            let rows_out = if keeps_all {
                rows_in
            } else {
                win.sel = WindowSelection::None(win.sel.len());
                Self::drop_selected_columns(win);
                0
            };
            self.record_filter_sample(filter_id, rows_in, rows_out, rows_eval, 0);
            return Ok(());
        }

        let exclusive_filter_only = self.is_exclusive_filter_only(col_idx, af, win.next_filter_pos);
        let flat_undecoded = struct_path.is_empty()
            && win.columns[col_idx].is_undecoded()
            && self.columns[col_idx].nested.is_none();

        if flat_undecoded {
            let is_null_only = matches!(
                compiled.predicate,
                TypedPredicate::IsNull | TypedPredicate::IsNotNull
            );

            // Nulls-only fast path for flat exclusive filter-only IsNull/IsNotNull.
            if is_null_only && exclusive_filter_only {
                let keep_nulls = matches!(compiled.predicate, TypedPredicate::IsNull);
                self.open_and_flush_column(col_idx)?;
                let want = win.sel.len();
                let start = Instant::now();
                let mask = self
                    .flat_decoder_mut(col_idx)?
                    .eval_nulls_ir(want, keep_nulls)?;
                if mask.is_empty() {
                    return Err(chunk_ended(&self.columns[col_idx], self.row_group));
                }
                if mask.len() < want {
                    self.split_open_window(win, mask.len());
                }
                let rows_in = win.sel.selected_count() as u64;
                let rows_eval = win.sel.len() as u64;
                win.columns[col_idx] = WindowColumn::Consumed;
                self.apply_window_mask(win, mask.mask())?;
                self.record_window_sample(win, filter_id, rows_in, rows_eval, start);
                return Ok(());
            }

            // Dictionary pre-evaluation & whole-page skip fast path.
            if allow_dictionary_cache && self.dictionary_pruning && !is_null_only {
                let mode = self.choose_dict_eval_mode(
                    win,
                    af,
                    filter_id,
                    col_idx,
                    exclusive_filter_only,
                    0,
                );
                let bytes_pred = match &compiled.predicate {
                    TypedPredicate::Bytes(pred) => Some(pred),
                    _ => None,
                };
                if self.try_dict_filter(
                    win,
                    col_idx,
                    filter_id,
                    mode,
                    compiled.null_allowed,
                    true,
                    bytes_pred,
                    &mut |dict| eval_column(dict, None, compiled),
                )? {
                    return Ok(());
                }
            }

            // Page-wide raw-buffer byte-array predicate evaluation on PLAIN
            // pages: a column only filtered builds no values, an output or
            // shared view column builds views only for passing rows, and
            // narrowed windows skip zero-selected pages without decompressing.
            if let TypedPredicate::Bytes(bytes_pred) = &compiled.predicate {
                let mode = if exclusive_filter_only {
                    PlainEvalMode::Consume
                } else {
                    PlainEvalMode::Select
                };
                if self.try_plain_bytes_filter(
                    win,
                    col_idx,
                    filter_id,
                    bytes_pred,
                    compiled.null_allowed,
                    mode,
                )? {
                    return Ok(());
                }
            } else if !is_null_only {
                // Page-wide raw-buffer fixed-width primitive predicate
                // evaluation on PLAIN pages: FilterOnly allocates no value
                // vector; FilterAndOutput fuses SIMD comparison with
                // compress-store directly into the surviving column.
                let mode = if exclusive_filter_only {
                    PlainEvalMode::Consume
                } else {
                    PlainEvalMode::Select
                };
                if self.try_plain_fixed_filter(
                    win,
                    col_idx,
                    filter_id,
                    &compiled.predicate,
                    compiled.null_allowed,
                    mode,
                )? {
                    return Ok(());
                }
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
        let rows_in = win.sel.selected_count() as u64;
        let start = Instant::now();
        match &win.columns[col_idx] {
            WindowColumn::Selected(arr) => {
                debug_assert!(struct_path.is_empty());
                debug_assert_eq!(arr.len(), win.sel.selected_count());
                let rel_mask = eval_column(arr, None, compiled)?;
                if exclusive_filter_only {
                    win.columns[col_idx] = WindowColumn::Consumed;
                }
                self.apply_relative_mask(win, rel_mask.mask())?;
                self.record_window_sample(win, filter_id, rows_in, rows_in, start);
            }
            WindowColumn::Dense(arr) => {
                let rows_eval = win.sel.len() as u64;
                let mask = if struct_path.is_empty() {
                    eval_column(arr, None, compiled)?
                } else {
                    struct_leaf(arr, struct_path)?.eval(compiled)?
                };
                self.apply_window_mask(win, mask.mask())?;
                self.record_window_sample(win, filter_id, rows_in, rows_eval, start);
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
    fn view_peek_pays(&self, af: &ActiveFilters, filter_id: usize) -> bool {
        /// Above this pass ratio the second walk over the keys costs more
        /// than the views it saves.
        const MAX_PASS_RATIO: f64 = 0.5;
        let ratio = match self.filter_metrics.get(filter_id) {
            Some(m) if m.rows_in > 0 => Some(m.rows_out as f64 / m.rows_in as f64),
            _ => af
                .prior_feedback
                .get(filter_id)
                .and_then(FilterFeedback::pass_ratio),
        };
        ratio.is_some_and(|r| r < MAX_PASS_RATIO)
    }

    /// Chooses the [`DictEvalMode`] for evaluating filter `filter_id` against
    /// dictionary-encoded `col_idx` across both built-in compiled predicates
    /// and user `ColumnEval` callbacks.
    fn choose_dict_eval_mode(
        &self,
        win: &RowWindow,
        af: &ActiveFilters,
        filter_id: usize,
        col_idx: usize,
        exclusive_filter_only: bool,
        exclusive_skip_denom: usize,
    ) -> DictEvalMode {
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
                DictEvalMode::SkipOnly
            } else {
                DictEvalMode::FilterOnly
            }
        } else if matches!(win.sel, WindowSelection::All(_)) {
            DictEvalMode::Select
        } else if win.sel.selected_count().saturating_mul(2) <= win.sel.len()
            || (is_view && !self.view_peek_pays(af, filter_id))
        {
            DictEvalMode::SkipOnly
        } else {
            DictEvalMode::PeekMask
        }
    }

    /// Evaluates byte predicate `pred`, filter `filter_id`, directly over the
    /// `PLAIN` pages of the flat, undecoded byte-array column `col_idx` against
    /// `win.sel` and consumes the evaluated prefix: with `Select`, the views of
    /// passing rows become the column's selected array. Returns `false`, having
    /// read nothing, when the next page is not `PLAIN` or the column does not
    /// support plain byte-array evaluation (or views, for `Select`).
    fn try_plain_bytes_filter(
        &mut self,
        win: &mut RowWindow,
        col_idx: usize,
        filter_id: usize,
        pred: &BytesPred,
        null_allowed: bool,
        mode: PlainEvalMode,
    ) -> Result<bool> {
        self.open_and_flush_column(col_idx)?;
        let want = win.sel.len();
        let start = Instant::now();
        let Some((mask, array)) = self.flat_decoder_mut(col_idx)?.eval_plain_bytes_ir(
            &win.sel,
            pred,
            null_allowed,
            mode,
        )?
        else {
            return Ok(false);
        };
        if mask.len() < want {
            self.split_open_window(win, mask.len());
        }
        let rows_in = win.sel.selected_count() as u64;
        self.apply_window_mask(win, mask.mask())?;
        win.columns[col_idx] = match array {
            Some(array) if !win.sel.is_empty() => {
                debug_assert_eq!(array.len(), win.sel.selected_count());
                Self::filter_selected_column(&self.columns[col_idx], self.dynamic, array)
            }
            _ => WindowColumn::Consumed,
        };
        self.record_window_sample(win, filter_id, rows_in, rows_in, start);
        Ok(true)
    }

    /// Evaluates a primitive predicate directly over `PLAIN` fixed-width pages
    /// of the flat, undecoded column `col_idx` without materializing rejected
    /// values; in [`PlainEvalMode::Select`], fuses SIMD evaluation with
    /// compress-store compaction into `win.columns[col_idx]`.
    fn try_plain_fixed_filter(
        &mut self,
        win: &mut RowWindow,
        col_idx: usize,
        filter_id: usize,
        pred: &TypedPredicate,
        null_allowed: bool,
        mode: PlainEvalMode,
    ) -> Result<bool> {
        self.open_and_flush_column(col_idx)?;
        let want = win.sel.len();
        let start = Instant::now();
        let Some((mask, array)) = self.flat_decoder_mut(col_idx)?.eval_plain_fixed_ir(
            &win.sel,
            pred,
            null_allowed,
            mode,
        )?
        else {
            return Ok(false);
        };
        if mask.len() < want {
            self.split_open_window(win, mask.len());
        }
        let rows_in = win.sel.selected_count() as u64;
        self.apply_window_mask(win, mask.mask())?;
        win.columns[col_idx] = match array {
            Some(array) if !win.sel.is_empty() => {
                debug_assert_eq!(array.len(), win.sel.selected_count());
                Self::filter_selected_column(&self.columns[col_idx], self.dynamic, array)
            }
            _ => WindowColumn::Consumed,
        };
        self.record_window_sample(win, filter_id, rows_in, rows_in, start);
        Ok(true)
    }

    /// Evaluates filter `filter_id` on the dictionary page of the flat,
    /// undecoded column `col_idx` with `eval`, applying the resulting mask
    /// to `win`. Returns `false` when the column cannot be evaluated through
    /// its dictionary and must be decoded instead.
    ///
    /// `rows_eval_all` records the window's full length as the rows
    /// evaluated rather than its selected rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing Column and ColumnEval dictionary evaluation"
    )]
    fn try_dict_filter(
        &mut self,
        win: &mut RowWindow,
        col_idx: usize,
        filter_id: usize,
        mode: DictEvalMode,
        null_matches: bool,
        rows_eval_all: bool,
        bytes_pred: Option<&BytesPred>,
        eval: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<bool> {
        self.open_and_flush_column(col_idx)?;
        let want = win.sel.len();
        let key = DictCacheKey {
            filter_id,
            target_type: self.columns[col_idx].ir_type.clone(),
        };
        let dict_budget = self.dict_filter_budget;
        let start = Instant::now();
        let outcome = self.flat_decoder_mut(col_idx)?.eval_dict_filter_ir(
            &win.sel,
            mode,
            &key,
            null_matches,
            dict_budget,
            bytes_pred,
            eval,
        )?;
        let (win_col, mask, peeked) = match outcome {
            IrDictFilterOutcome::Evaluated(mask) => (WindowColumn::Consumed, mask, false),
            IrDictFilterOutcome::Peeked(mask) => (WindowColumn::Undecoded, mask, true),
            IrDictFilterOutcome::Selected { array, mask } => (
                Self::filter_selected_column(&self.columns[col_idx], self.dynamic, array),
                mask,
                false,
            ),
            IrDictFilterOutcome::Fallback => return Ok(false),
        };
        if mask.len() < want {
            self.split_open_window(win, mask.len());
        }
        let rows_in = win.sel.selected_count() as u64;
        let rows_eval = if rows_eval_all {
            win.sel.len() as u64
        } else {
            rows_in
        };
        self.apply_window_mask(win, mask.mask())?;
        if peeked {
            win.peeked = true;
        } else {
            win.columns[col_idx] = match win_col {
                WindowColumn::Selected(_) if win.sel.is_empty() => WindowColumn::Consumed,
                other => other,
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
        self.record_window_sample(win, filter_id, rows_in, rows_eval, start);
        Ok(true)
    }

    /// Records the sample of filter `filter_id` once its mask is applied to
    /// `win`: `rows_in` rows were selected before it, `rows_eval` were
    /// evaluated, and evaluation started at `start`.
    fn record_window_sample(
        &mut self,
        win: &RowWindow,
        filter_id: usize,
        rows_in: u64,
        rows_eval: u64,
        start: Instant,
    ) {
        let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let rows_out = win.sel.selected_count() as u64;
        self.record_filter_sample(filter_id, rows_in, rows_out, rows_eval, elapsed);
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

    /// Re-ranks `af.eval_order` under [`FilterOrder::Adaptive`] from this
    /// row group's feedback, falling back to the prior feedback of filters
    /// without enough samples yet. Does nothing for fixed order, a single
    /// filter, or while a queued window is mid-way through evaluation.
    fn rerank_filters(&self, af: &mut ActiveFilters) {
        let num_filters = af.eval_order.len();
        if af.compiled.order() != FilterOrder::Adaptive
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
                    af.prior_feedback.get(i).copied().unwrap_or_default()
                }
            })
            .collect();
        af.eval_order = rank_adaptive_filters(&af.cold_keys, &effective);
    }

    /// Evaluates active filters on `win` starting at `win.next_filter_pos`,
    /// preserving `FilterOrder::Fixed` registration order, snapshotting
    /// `DynamicColumnFilter` at window start, sharing decoded columns in
    /// `win.columns`, measuring evaluation time excluding column decode
    /// and initialization overhead, and periodically reordering under
    /// `FilterOrder::Adaptive`.
    fn evaluate_window_filters(
        &mut self,
        win: &mut RowWindow,
        af: &mut ActiveFilters,
    ) -> Result<()> {
        let num_filters = af.eval_order.len();
        let mut dynamic_gen_changed = false;

        // Before running window filters from scratch, check if any
        // DynamicColumnFilter generation advanced since setup or the prior
        // window (e.g. during chunk I/O or after hand-off) so stale prior
        // stats are invalidated before selecting window 0's execution order.
        if win.next_filter_pos == 0 {
            for cf in af.compiled.filters() {
                if let CompiledFilter::DynamicColumn { id, source, .. } = cf {
                    dynamic_gen_changed |= self.refresh_dynamic_generation(
                        &mut af.prior_feedback,
                        *id,
                        source.generation(),
                    );
                }
            }
            if dynamic_gen_changed {
                self.rerank_filters(af);
            }
        }

        while win.next_filter_pos < num_filters {
            if win.sel.is_empty() {
                win.next_filter_pos = num_filters;
                break;
            }
            let filter_idx = af.eval_order[win.next_filter_pos];
            let cf = &af.compiled.filters()[filter_idx];
            if af.skip_filter[cf.id()] {
                win.next_filter_pos += 1;
                continue;
            }
            match cf {
                CompiledFilter::Column { id, compiled } => {
                    let (col_idx, struct_path) = af.single_binding(*id)?;
                    self.eval_compiled_column_filter(
                        win,
                        af,
                        *id,
                        true,
                        col_idx,
                        struct_path,
                        compiled,
                    )?;
                }
                CompiledFilter::DynamicColumn { id, source, .. } => {
                    let id = *id;
                    dynamic_gen_changed |= self.refresh_dynamic_generation(
                        &mut af.prior_feedback,
                        id,
                        source.generation(),
                    );

                    // Snapshot at THIS window (never cache None across the RG).
                    let compiled = match source.current() {
                        Some(pred) => cf.compile_dynamic_snapshot(Some(&pred))?,
                        None => None,
                    };
                    if let Some(compiled) = compiled {
                        let (col_idx, struct_path) = af.single_binding(id)?;
                        // Generation and predicate reads are not an atomic
                        // snapshot, so no dictionary mask can be reused.
                        self.eval_compiled_column_filter(
                            win,
                            af,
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
                CompiledFilter::ColumnEval {
                    id,
                    evaluator,
                    target,
                } => {
                    let (col_idx, struct_path) = af.single_binding(*id)?;
                    let exclusive_filter_only =
                        self.is_exclusive_filter_only(col_idx, af, win.next_filter_pos);
                    let flat_undecoded = struct_path.is_empty()
                        && win.columns[col_idx].is_undecoded()
                        && self.columns[col_idx].nested.is_none();
                    // Run once on the dictionary page rather than per window.
                    // A callback on Dictionary(K, V) expects the full dictionary
                    // layout, not just the values column.
                    if self.dictionary_pruning
                        && flat_undecoded
                        && !matches!(self.columns[col_idx].ir_type, IrType::Dictionary(_, _))
                    {
                        let mode = self.choose_dict_eval_mode(
                            win,
                            af,
                            *id,
                            col_idx,
                            exclusive_filter_only,
                            8,
                        );
                        if self.try_dict_filter(
                            win,
                            col_idx,
                            *id,
                            mode,
                            evaluator.null_matches(),
                            false,
                            None,
                            &mut |dict| {
                                eval_column_evaluator(
                                    dict,
                                    &target.data_type,
                                    0,
                                    dict.len(),
                                    None,
                                    evaluator.as_ref(),
                                )
                            },
                        )? {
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
                    let rows_in = win.sel.selected_count() as u64;
                    let start = Instant::now();
                    match &win.columns[col_idx] {
                        WindowColumn::Selected(arr) => {
                            debug_assert!(struct_path.is_empty());
                            debug_assert_eq!(arr.len(), win.sel.selected_count());
                            let rel_mask = eval_column_evaluator(
                                arr,
                                &target.data_type,
                                0,
                                arr.len(),
                                None,
                                evaluator.as_ref(),
                            )?;
                            if exclusive_filter_only {
                                win.columns[col_idx] = WindowColumn::Consumed;
                            }
                            self.apply_relative_mask(win, rel_mask.mask())?;
                        }
                        WindowColumn::Dense(arr) => {
                            let leaf = struct_leaf(arr, struct_path)?;
                            if win.sel.is_all() {
                                let mask = eval_column_evaluator(
                                    leaf.column,
                                    &target.data_type,
                                    leaf.start,
                                    leaf.len,
                                    leaf.ancestor_mask(),
                                    evaluator.as_ref(),
                                )?;
                                self.apply_window_mask(win, mask.mask())?;
                            } else {
                                let leaf_column =
                                    leaf.column.clone_shared()?.slice(leaf.start, leaf.len)?;
                                let compact_leaf =
                                    compact_column(leaf_column, &target.data_type, &win.sel)?
                                        .into_shared();
                                let compact_ancestor = if let Some(mask) = leaf.ancestor_mask() {
                                    let mut bits = BitBufferBuilder::new(mask.len());
                                    bits.append_bitmap(mask.bytes(), mask.offset(), mask.len());
                                    compact_ir_nulls(
                                        IrNulls::from_valid_bits(bits.finish_bitmap()),
                                        &win.sel,
                                    )?
                                } else {
                                    None
                                };
                                let rel_mask = eval_column_evaluator(
                                    &compact_leaf,
                                    &target.data_type,
                                    0,
                                    compact_leaf.len(),
                                    compact_ancestor.as_ref().map(IrNulls::mask),
                                    evaluator.as_ref(),
                                )?;
                                self.apply_relative_mask(win, rel_mask.mask())?;
                            }
                        }
                        WindowColumn::Undecoded | WindowColumn::Consumed => {
                            unreachable!("ColumnEval column decoded")
                        }
                    }
                    self.record_window_sample(win, *id, rows_in, rows_in, start);
                }
                CompiledFilter::Batch { id, evaluator, .. } => {
                    let FilterBinding::Batch {
                        schema,
                        col_indices,
                    } = &af.bindings[*id]
                    else {
                        return Err(ParquetError::General(
                            "Batch filter binding mismatch".to_string(),
                        ));
                    };
                    if !win.sel.is_all()
                        && win.sel.selected_count().saturating_mul(2) <= win.sel.len()
                    {
                        for &c in col_indices {
                            if win.columns[c].is_undecoded() && self.columns[c].nested.is_none() {
                                let compact_views =
                                    !self.is_exclusive_filter_only(c, af, win.next_filter_pos);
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
                    let rows_in = win.sel.selected_count() as u64;
                    let start = Instant::now();
                    let mut cols = Vec::with_capacity(col_indices.len());
                    for (&c, field) in col_indices.iter().zip(schema.fields()) {
                        let col = match &win.columns[c] {
                            WindowColumn::Dense(col) => {
                                compact_shared_column(col, field.data_type(), &win.sel)?
                                    .into_shared()
                            }
                            WindowColumn::Selected(col) => {
                                debug_assert_eq!(col.len(), win.sel.selected_count());
                                col.clone_shared()?
                            }
                            WindowColumn::Undecoded | WindowColumn::Consumed => {
                                unreachable!("Batch column decoded")
                            }
                        };
                        cols.push(col);
                    }
                    let batch = checked_batch(schema, cols, win.sel.selected_count())?;
                    let mask = eval_batch_evaluator(&batch, evaluator.as_ref())?;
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

        self.windows_evaluated = self.windows_evaluated.saturating_add(1);
        if dynamic_gen_changed
            || self.windows_evaluated <= 2
            || self.windows_evaluated.is_multiple_of(4)
        {
            self.rerank_filters(af);
        }

        Ok(())
    }

    pub(super) fn filter_column(
        column: &BoundColumn,
        filters_active: bool,
        data: IrColumn,
    ) -> WindowColumn {
        if filters_active && column.share_for_callbacks {
            WindowColumn::Dense(data.into_shared())
        } else {
            WindowColumn::Dense(data)
        }
    }

    pub(super) fn filter_selected_column(
        column: &BoundColumn,
        filters_active: bool,
        data: IrColumn,
    ) -> WindowColumn {
        if filters_active && column.share_for_callbacks {
            WindowColumn::Selected(data.into_shared())
        } else {
            WindowColumn::Selected(data)
        }
    }

    /// Drops any `WindowColumn::Selected` entries once `win.sel` becomes empty.
    fn drop_selected_columns(win: &mut RowWindow) {
        for col in &mut win.columns {
            if matches!(col, WindowColumn::Selected(_)) {
                *col = WindowColumn::Consumed;
            }
        }
    }

    /// Compacts any existing `WindowColumn::Selected` columns in `win`
    /// according to `rel_sel` (whose length equals the prior `selected_count`).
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
        let release_sparse_views = rel_sel.selected_count().saturating_mul(4) < rel_sel.len();
        for (c, win_col) in win.columns.iter_mut().enumerate() {
            if matches!(win_col, WindowColumn::Selected(_)) {
                let WindowColumn::Selected(col) =
                    std::mem::replace(win_col, WindowColumn::Consumed)
                else {
                    unreachable!();
                };
                let mut compacted = compact_column(col, &self.columns[c].ir_type, rel_sel)?;
                if release_sparse_views {
                    compacted = compact_sparse_view_column(compacted, &[], 0, false)?;
                }
                *win_col = Self::filter_selected_column(&self.columns[c], self.dynamic, compacted);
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
            .any(|col| matches!(col, WindowColumn::Selected(_)));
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
            .any(|col| matches!(col, WindowColumn::Selected(_)));
        if has_selected {
            let rel_sel = WindowSelection::from_mask(rel_mask);
            self.compact_selected_columns(win, &rel_sel)?;
        }
        Ok(())
    }
}
