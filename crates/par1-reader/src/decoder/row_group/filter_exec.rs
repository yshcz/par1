//! Conjunctive window filter dispatch, dictionary fast paths, adaptive filter
//! reordering, and live-column mask compaction for [`RowGroupDecoder`].

use std::time::Instant;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::schema::DataType as IrType;
use par1_ir::{Bitmap, IrColumn, IrNulls};

use super::super::adaptive::{FilterFeedback, rank_adaptive_filters};
use super::types::{
    ActiveFilters, ColumnRole, Columns, DecodeColumn, FilterBinding, LiveColumn, PendingWindow,
};
use super::{RowGroupDecoder, checked_batch, chunk_ended};
use crate::column::{DictEvalMode, DictFilterKey, IrDictFilterOutcome, PlainEvalMode};
use crate::compact::{compact_column, compact_ir_nulls, compact_shared_column};
use crate::filter::FilterOrder;
use crate::filter::compile::{BytesPred, CompiledColumnPredicate, CompiledFilter, TypedPredicate};
use crate::filter::eval::{eval_batch_evaluator, eval_column, eval_column_evaluator, struct_leaf};
use crate::selection::WindowSelection;

impl RowGroupDecoder {
    /// Runs active filters on `win` if any remain, without cloning
    /// [`ActiveFilters`] per window, records pre/post-filter payload page
    /// survival before `OFFSET`/`LIMIT`, and updates [`FilterOrder::Adaptive`]
    /// order at clean window boundaries.
    pub(super) fn run_active_filters_on_window(&mut self, win: &mut PendingWindow) -> Result<()> {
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
    pub(super) fn record_filter_sample(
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
    pub(super) fn can_reorder_filters(&self, num_filters: usize) -> bool {
        match &self.state {
            Columns::Open {
                pending_windows, ..
            } => pending_windows
                .iter()
                .all(|w| w.next_filter_pos == 0 || w.next_filter_pos >= num_filters),
            _ => true,
        }
    }

    /// Whether `col_idx` is a `FilterOnly` column not referenced by any later
    /// active filter in `af.eval_order[cur_pos + 1..]`, making non-materializing
    /// fast paths (`eval_nulls` and dictionary key evaluation) sound.
    pub(super) fn is_exclusive_filter_only(
        &self,
        col_idx: usize,
        af: &ActiveFilters,
        cur_pos: usize,
    ) -> bool {
        if self.columns[col_idx].role != ColumnRole::FilterOnly {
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
    pub(super) fn eval_compiled_column_filter(
        &mut self,
        win: &mut PendingWindow,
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
                0
            };
            self.record_filter_sample(filter_id, rows_in, rows_out, rows_eval, 0);
            return Ok(());
        }

        let flat_undecoded = struct_path.is_empty()
            && win.live_columns[col_idx].is_undecoded()
            && self.columns[col_idx].nested.is_none();

        if flat_undecoded {
            let is_null_only = matches!(
                compiled.predicate,
                TypedPredicate::IsNull | TypedPredicate::IsNotNull
            );
            let exclusive_filter_only =
                self.is_exclusive_filter_only(col_idx, af, win.next_filter_pos);

            // Nulls-only fast path for flat exclusive FilterOnly IsNull/IsNotNull.
            if is_null_only && exclusive_filter_only {
                let keep_nulls = matches!(compiled.predicate, TypedPredicate::IsNull);
                self.open_and_flush_column(col_idx)?;
                let want = win.sel.len();
                let start = Instant::now();
                let mask = self
                    .flat_reader_mut(col_idx)?
                    .eval_nulls_ir(want, keep_nulls)?;
                if mask.is_empty() {
                    return Err(chunk_ended(&self.columns[col_idx], self.row_group));
                }
                if mask.len() < want {
                    self.split_open_window(win, mask.len());
                }
                let rows_in = win.sel.selected_count() as u64;
                let rows_eval = win.sel.len() as u64;
                win.live_columns[col_idx] = LiveColumn::Consumed;
                win.sel.and_mask(mask.mask());
                self.record_window_sample(win, filter_id, rows_in, rows_eval, start);
                return Ok(());
            }

            // Dictionary pre-evaluation & whole-page skip fast path.
            if allow_dictionary_cache && self.dictionary_pruning && !is_null_only {
                let mode = if exclusive_filter_only {
                    DictEvalMode::FilterOnly
                } else if matches!(win.sel, WindowSelection::All(_))
                    && win.next_filter_pos + 1 == af.eval_order.len()
                {
                    DictEvalMode::Select
                } else if win.sel.selected_count().saturating_mul(2) <= win.sel.len() {
                    DictEvalMode::SkipOnly
                } else {
                    DictEvalMode::PeekMask
                };
                if self.try_dict_filter(
                    win,
                    col_idx,
                    filter_id,
                    mode,
                    compiled.null_allowed,
                    true,
                    &mut |dict| eval_column(dict, None, compiled),
                )? {
                    return Ok(());
                }
            }

            // Page-wide raw-buffer byte-array predicate evaluation on PLAIN pages.
            if let TypedPredicate::Bytes(bytes_pred) = &compiled.predicate {
                let mode = if exclusive_filter_only {
                    Some(PlainEvalMode::Consume)
                } else if win.next_filter_pos + 1 == af.eval_order.len() {
                    Some(PlainEvalMode::Select)
                } else {
                    None
                };
                if let Some(mode) = mode
                    && self.try_plain_bytes_filter(
                        win,
                        col_idx,
                        filter_id,
                        bytes_pred,
                        compiled.null_allowed,
                        mode,
                    )?
                {
                    return Ok(());
                }
            }
        }

        self.ensure_columns_decoded(win, &[col_idx])?;
        if win.sel.is_empty() {
            return Ok(());
        }
        let rows_in = win.sel.selected_count() as u64;
        let rows_eval = win.sel.len() as u64;
        let start = Instant::now();
        let arr = win.live_columns[col_idx]
            .as_column()
            .expect("filter column decoded");
        let mask = if struct_path.is_empty() {
            eval_column(arr, None, compiled)?
        } else {
            struct_leaf(arr, struct_path)?.eval(compiled)?
        };
        win.sel.and_mask(mask.mask());
        self.record_window_sample(win, filter_id, rows_in, rows_eval, start);
        Ok(())
    }

    fn try_plain_bytes_filter(
        &mut self,
        win: &mut PendingWindow,
        col_idx: usize,
        filter_id: usize,
        pred: &BytesPred,
        null_allowed: bool,
        mode: PlainEvalMode,
    ) -> Result<bool> {
        self.open_and_flush_column(col_idx)?;
        let want = win.sel.len();
        let start = Instant::now();
        let Some((mask, array)) = self.flat_reader_mut(col_idx)?.eval_plain_bytes_ir(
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
        win.sel.and_mask(mask.mask());
        win.live_columns[col_idx] = match array {
            Some(array) if !win.sel.is_empty() => {
                debug_assert_eq!(array.len(), win.sel.selected_count());
                Self::filter_selected_column(&self.columns[col_idx], self.dynamic, array)
            }
            _ => LiveColumn::Consumed,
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
    pub(super) fn try_dict_filter(
        &mut self,
        win: &mut PendingWindow,
        col_idx: usize,
        filter_id: usize,
        mode: DictEvalMode,
        null_matches: bool,
        rows_eval_all: bool,
        eval: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<bool> {
        self.open_and_flush_column(col_idx)?;
        let want = win.sel.len();
        let active_rows = win.sel.selected_count();
        let key = DictFilterKey {
            filter_id,
            target_type: self.columns[col_idx].ir_type.clone(),
        };
        let dict_budget = self.dict_filter_budget;
        let start = Instant::now();
        let outcome = self.flat_reader_mut(col_idx)?.eval_dict_filter_ir(
            want,
            mode,
            &key,
            null_matches,
            active_rows,
            dict_budget,
            eval,
        )?;
        let (live, mask, peeked) = match outcome {
            IrDictFilterOutcome::Evaluated(mask) => (LiveColumn::Consumed, mask, false),
            IrDictFilterOutcome::Peeked(mask) => (LiveColumn::Undecoded, mask, true),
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
        win.sel.and_mask(mask.mask());
        if !peeked {
            win.live_columns[col_idx] = match live {
                LiveColumn::Selected(_) if win.sel.is_empty() => LiveColumn::Consumed,
                other => other,
            };
        }
        self.record_window_sample(win, filter_id, rows_in, rows_eval, start);
        Ok(true)
    }

    /// Records the sample of filter `filter_id` once its mask is applied to
    /// `win`: `rows_in` rows were selected before it, `rows_eval` were
    /// evaluated, and evaluation started at `start`.
    pub(super) fn record_window_sample(
        &mut self,
        win: &PendingWindow,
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
    pub(super) fn refresh_dynamic_generation(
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
    pub(super) fn rerank_filters(&self, af: &mut ActiveFilters) {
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
    /// `win.live_columns`, measuring evaluation time excluding column decode
    /// and initialization overhead, and periodically reordering under
    /// `FilterOrder::Adaptive`.
    pub(super) fn evaluate_window_filters(
        &mut self,
        win: &mut PendingWindow,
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
                    // Run once on the dictionary page rather than per window.
                    // A callback on Dictionary(K, V) expects the full dictionary
                    // layout, not just the values column.
                    if self.dictionary_pruning
                        && struct_path.is_empty()
                        && win.live_columns[col_idx].is_undecoded()
                        && self.columns[col_idx].nested.is_none()
                        && !matches!(self.columns[col_idx].ir_type, IrType::Dictionary(_, _))
                    {
                        let mode =
                            if self.is_exclusive_filter_only(col_idx, af, win.next_filter_pos) {
                                DictEvalMode::FilterOnly
                            } else if matches!(win.sel, WindowSelection::All(_))
                                && win.next_filter_pos + 1 == af.eval_order.len()
                            {
                                DictEvalMode::Select
                            } else {
                                DictEvalMode::PeekMask
                            };
                        if self.try_dict_filter(
                            win,
                            col_idx,
                            *id,
                            mode,
                            evaluator.null_matches(),
                            false,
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

                    self.ensure_columns_decoded(win, &[col_idx])?;
                    if win.sel.is_empty() {
                        win.next_filter_pos = num_filters;
                        break;
                    }
                    let rows_in = win.sel.selected_count() as u64;
                    let start = Instant::now();
                    let arr = win.live_columns[col_idx]
                        .as_column()
                        .expect("ColumnEval column decoded");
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
                        win.sel.and_mask(mask.mask());
                    } else {
                        let leaf_column =
                            leaf.column.clone_shared()?.slice(leaf.start, leaf.len)?;
                        let compact_leaf =
                            compact_column(leaf_column, &target.data_type, &win.sel)?.into_shared();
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
                        win.sel.and_relative(rel_mask.mask());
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
                    self.ensure_columns_decoded(win, col_indices)?;
                    if win.sel.is_empty() {
                        win.next_filter_pos = num_filters;
                        break;
                    }
                    let rows_in = win.sel.selected_count() as u64;
                    let start = Instant::now();
                    let mut cols = Vec::with_capacity(col_indices.len());
                    for (&c, field) in col_indices.iter().zip(schema.fields()) {
                        let col = win.live_columns[c]
                            .as_column()
                            .expect("Batch column decoded");
                        cols.push(
                            compact_shared_column(col, field.data_type(), &win.sel)?.into_shared(),
                        );
                    }
                    let batch = checked_batch(schema, cols, win.sel.selected_count())?;
                    let mask = eval_batch_evaluator(&batch, evaluator.as_ref())?;
                    if win.sel.is_all() {
                        win.sel.and_mask(mask.mask());
                    } else {
                        win.sel.and_relative(mask.mask());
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
        column: &DecodeColumn,
        filters_active: bool,
        data: IrColumn,
    ) -> LiveColumn {
        if filters_active && column.share_for_callbacks {
            LiveColumn::Materialized(data.into_shared())
        } else {
            LiveColumn::Materialized(data)
        }
    }

    fn filter_selected_column(
        column: &DecodeColumn,
        filters_active: bool,
        data: IrColumn,
    ) -> LiveColumn {
        if filters_active && column.share_for_callbacks {
            LiveColumn::Selected(data.into_shared())
        } else {
            LiveColumn::Selected(data)
        }
    }
}
