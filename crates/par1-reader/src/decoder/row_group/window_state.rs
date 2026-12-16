//! Unified demand-driven stepping loop, window queue management, OFFSET/LIMIT
//! trimming, batch coalescing, and short-read window splitting for
//! [`RowGroupStepper`].

use std::collections::VecDeque;
use std::convert::Infallible;
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::Result;
use par1_ir::buffer::BufPool;
use par1_ir::{IrBatch, IrColumn};

use super::super::plan::LeafFetchStore;
use super::types::{
    ColumnUsage, FilterProgress, FilterRuntime, LeafDemand, MAX_FILTER_WINDOW_ROWS, Resident,
    RowBudget, RowGroupStage, RowGroupStep, RowWindow, StepWindow, WindowColumn,
};
use super::{PROJECTION_NONE_FILTER_WINDOW, RowGroupState, RowGroupStepper};
use crate::col_ops::{
    IrCoalesceBudget, compact_column, concat_ir_batches, gather_u16_indices, retained_batch_bytes,
};
use crate::selection::WindowSelection;

/// Residency adapter parameterizing [`RowGroupStepper::step_raw`] between
/// proven-resident row-group decoding (`Missing = Infallible`) and on-demand
/// fetching (`Missing = LeafDemand`).
trait ResidencySource {
    type Missing;

    /// Flushes all leaf bytes matching `usage` covering `rows` into `state`,
    /// returning `Err(Self::Missing)` without flushing partial leaves when any
    /// matching slot is not yet resident.
    fn ensure(
        &mut self,
        state: &mut RowGroupState,
        usage: ColumnUsage,
        rows: Range<usize>,
    ) -> std::result::Result<(), Self::Missing>;

    /// Whether leaves are fetched lazily per window (`FilterFirst`): on-demand
    /// stepping skips speculative multi-window joining and cross-window output
    /// coalescing, and trims/splits filtered payload windows across page gaps.
    fn is_on_demand(&self) -> bool;

    /// Whether skipping `gap` omits at least one complete output-only page.
    fn gap_skips_payload_page(&self, gap: Range<usize>) -> bool;
}

/// Zero-sized [`ResidencySource`] backed by a compile-time [`Resident`] token.
struct AllResident(Resident);

impl ResidencySource for AllResident {
    type Missing = Infallible;

    #[inline]
    fn ensure(
        &mut self,
        _state: &mut RowGroupState,
        _usage: ColumnUsage,
        _rows: Range<usize>,
    ) -> std::result::Result<(), Infallible> {
        let _ = self.0;
        Ok(())
    }

    #[inline]
    fn is_on_demand(&self) -> bool {
        false
    }

    #[inline]
    fn gap_skips_payload_page(&self, _gap: Range<usize>) -> bool {
        false
    }
}

/// On-demand [`ResidencySource`] backed by a row group's [`LeafFetchStore`].
struct OnDemandSource<'a> {
    store: &'a mut LeafFetchStore,
}

impl ResidencySource for OnDemandSource<'_> {
    type Missing = LeafDemand;

    fn ensure(
        &mut self,
        state: &mut RowGroupState,
        usage: ColumnUsage,
        rows: Range<usize>,
    ) -> std::result::Result<(), LeafDemand> {
        if self.store.flush_range_into(rows.clone(), usage, state) {
            Ok(())
        } else {
            Err(LeafDemand { usage, rows })
        }
    }

    fn is_on_demand(&self) -> bool {
        true
    }

    fn gap_skips_payload_page(&self, gap: Range<usize>) -> bool {
        self.store.gap_skips_payload_page(gap)
    }
}

/// Internal step result returned prior to updating emission counters.
enum RawStep<M> {
    Batch(IrBatch, usize),
    NeedLeaves(M),
    Done,
}

/// Result of committing the active [`RowBudget`] to a decoded window and
/// compacting its surviving rows.
enum WindowOutcome {
    Empty,
    Skipped,
    ProjectionNone { rows: usize, rg_end: usize },
    Batch { batch: IrBatch, rg_end: usize },
}

impl RowGroupState {
    /// Commits the final survivor count after any window splitting and returns
    /// how many survivors to skip and emit.
    fn commit_window_survivors(
        &mut self,
        survivors: usize,
        budget: &mut RowBudget,
    ) -> (usize, usize) {
        self.metrics.total_survivors += survivors;
        self.metrics.handoff.survivors += survivors;
        let skip = budget.offset.min(survivors);
        budget.offset -= skip;
        self.metrics.handoff.offset_consumed += skip;
        let after_offset = survivors - skip;
        let take = if let Some(limit) = &mut budget.limit {
            let take = after_offset.min(*limit);
            *limit -= take;
            take
        } else {
            after_offset
        };
        (skip, take)
    }

    /// Commits `budget` against `win`, advances undecoded columns and row-group
    /// coordinates, and materializes surviving projected columns once.
    fn commit_and_emit_window(
        &mut self,
        win: RowWindow,
        budget: &mut RowBudget,
    ) -> Result<WindowOutcome> {
        let cur_len = win.sel.len();
        let survivors = win.sel.selected_count();
        if survivors == 0 {
            self.skip_undecoded_and_advance(&win, cur_len, 0);
            return Ok(WindowOutcome::Empty);
        }
        let (skip_off, take_n) = self.commit_window_survivors(survivors, budget);
        self.skip_undecoded_and_advance(&win, cur_len, survivors);
        if take_n == 0 {
            return Ok(WindowOutcome::Skipped);
        }
        let rg_end = self.orig_rg_cursor;
        if self.output_columns == 0 {
            return Ok(WindowOutcome::ProjectionNone {
                rows: take_n,
                rg_end,
            });
        }
        let emit_sel = win.sel.slice_selected(skip_off, take_n);
        debug_assert_eq!(emit_sel.selected_count(), take_n);
        let batch = self.emit_window(win, &emit_sel, skip_off, take_n, survivors)?;
        Ok(WindowOutcome::Batch { batch, rg_end })
    }

    /// Takes decoded columns and compacts them once into a native batch.
    fn emit_window(
        &self,
        win: RowWindow,
        selection: &WindowSelection,
        skip: usize,
        take: usize,
        survivors: usize,
    ) -> Result<IrBatch> {
        let mut columns = Vec::with_capacity(self.output_columns);
        for (win_col, column) in win
            .columns
            .into_iter()
            .zip(&*self.columns)
            .take(self.output_columns)
        {
            let column = match win_col {
                WindowColumn::Dense(col) => compact_column(col, &column.ir_type, selection)?,
                WindowColumn::Selected { col, rel_pos } => match rel_pos {
                    Some(pos) => {
                        debug_assert_eq!(pos.len(), survivors);
                        gather_u16_indices(&col, &column.ir_type, &pos[skip..skip + take])?
                    }
                    None => {
                        debug_assert_eq!(col.len(), survivors);
                        col.into_slice(skip, take)?
                    }
                },
                WindowColumn::Undecoded | WindowColumn::Consumed => {
                    unreachable!("output column decoded before emission")
                }
            };
            columns.push(column);
        }
        Ok(IrBatch::try_new(Arc::clone(&self.schema), columns, take)?)
    }

    /// Keeps the supplied bounds, preserving filter progress in any tail.
    fn trim_payload_window(&mut self, win: &mut RowWindow, bounds: Range<usize>) {
        let end = bounds.end - bounds.start;
        if bounds.start > 0 {
            self.trim_window_leading(win, bounds.start);
        }
        if end < win.sel.len()
            && let Some(open) = self.stage.as_open_mut()
        {
            split_window(win, end, &mut open.pending_windows);
        }
    }

    /// Trims `lead` leading unselected rows off `win`, advancing decoders
    /// through the same accounting as an eliminated window.
    fn trim_window_leading(&mut self, win: &mut RowWindow, lead: usize) {
        debug_assert!(lead > 0 && lead < win.sel.len());
        if win.peeked || win.columns.iter().any(|c| !c.is_undecoded()) {
            self.metrics.handoff.decode.rows_decoded += lead as u64;
        }
        if let Some(open) = self.stage.as_open_mut() {
            for (cursor, col) in open.columns.iter_mut().zip(&mut win.columns) {
                match col {
                    WindowColumn::Dense(_) => {
                        let WindowColumn::Dense(arr) =
                            std::mem::replace(col, WindowColumn::Undecoded)
                        else {
                            unreachable!()
                        };
                        let len = arr.len();
                        *col = WindowColumn::Dense(
                            arr.into_slice(lead, len - lead).expect("valid window trim"),
                        );
                    }
                    WindowColumn::Undecoded => cursor.pending_skips += lead,
                    WindowColumn::Selected { .. } | WindowColumn::Consumed => {}
                }
            }
        }
        win.sel = win.sel.slice(lead, win.sel.len() - lead);
        win.rg_start += lead;
        self.orig_rg_cursor += lead;
        self.reclaim_consumed_sparse_pages();
    }

    /// Splits `win` at `keep` (`0 < keep < win.sel.len()`), queuing the tail on
    /// `pending_windows`.
    pub(super) fn split_open_window(&mut self, win: &mut RowWindow, keep: usize) {
        if let Some(open) = self.stage.as_open_mut() {
            split_window(win, keep, &mut open.pending_windows);
        }
    }

    /// Bounds a filtered window to the last survivor needed for OFFSET and
    /// LIMIT, before any payload fetch or decode. Keep the tail queued so a
    /// payload short read can split the retained prefix in the normal order.
    fn truncate_terminal_payload_window(&mut self, win: &mut RowWindow, budget: RowBudget) {
        let Some(limit) = budget.limit.filter(|&limit| limit != 0) else {
            return;
        };
        let needed = budget.offset.saturating_add(limit);
        if needed >= win.sel.selected_count() {
            return;
        }
        let prefix = win
            .sel
            .as_mask_slice()
            .map_or(needed, |mask| mask.prefix_for_selected(needed));
        self.split_open_window(win, prefix);
    }

    /// Trims unselected boundary rows and splits before the first unselected
    /// gap spanning a full output-only data page.
    fn narrow_on_demand_payload_window<S: ResidencySource>(
        &mut self,
        win: &mut RowWindow,
        source: &S,
    ) {
        if let Some(bounds) = win.sel.selected_bounds() {
            self.trim_payload_window(win, bounds);
        }
        let win_rg_start = win.rg_start;
        if let Some(split_at) = win.sel.find_page_skipping_gap(|g| {
            source.gap_skips_payload_page(win_rg_start + g.start..win_rg_start + g.end)
        }) {
            self.split_open_window(win, split_at);
        }
    }
}

impl RowGroupStepper {
    /// Bounds newly pulled filter windows to [`MAX_FILTER_WINDOW_ROWS`] so
    /// deferred relative survivor positions fit in `u16`, leaving unfiltered
    /// scans at the caller's configured batch length.
    #[inline]
    pub(super) fn cap_window_len(&self, max_len: usize) -> usize {
        if self.is_dynamic() {
            max_len.min(MAX_FILTER_WINDOW_ROWS)
        } else {
            max_len
        }
    }

    /// Peeks the row-group-local span of the next queued or cursor filter
    /// window without mutating decoder state, skipping Page Index /
    /// `RowSelection` gaps so prefetches never touch already-skipped filter
    /// pages.
    pub(crate) fn peek_next_filter_window_range(&self, budget: RowBudget) -> Option<Range<usize>> {
        if budget.limit == Some(0) {
            return None;
        }
        let open = self.state.stage.as_open()?;
        if let Some(pending) = open.pending_windows.front() {
            if pending.filters_done() {
                return None;
            }
            return pending
                .sel
                .selected_bounds()
                .map(|b| pending.rg_start + b.start..pending.rg_start + b.end);
        }
        let max_len = self.cap_window_len(if self.state.output_columns == 0 {
            self.state
                .window_rows
                .clamp(1, PROJECTION_NONE_FILTER_WINDOW)
        } else {
            self.state.window_rows.max(1)
        });
        if self.state.leaf_page_indexes.is_empty() {
            self.state
                .cursor
                .peek_next_selected_range(max_len, |_| false)
        } else {
            let indexes = &self.state.leaf_page_indexes;
            self.state.cursor.peek_next_selected_range(max_len, |gap| {
                indexes.iter().any(|oi| oi.has_page_within(&gap))
            })
        }
    }

    /// Visits surviving row runs in the already-evaluated tail following the
    /// currently suspended payload window, applying `OFFSET` and `LIMIT` on
    /// copies because delivery still owns the budget.
    pub(crate) fn visit_filtered_payload_tail(
        &self,
        budget: RowBudget,
        max_rows: usize,
        mut visit: impl FnMut(Range<usize>) -> bool,
    ) {
        let Some(StepWindow::Payload(head)) = &self.active_window else {
            return;
        };
        let Some(open) = self.state.stage.as_open() else {
            return;
        };
        let head_selected = head.sel.selected_count();
        let mut offset = budget.offset.saturating_sub(head_selected);
        let mut limit = budget
            .limit
            .unwrap_or(usize::MAX)
            .saturating_sub(head_selected.saturating_sub(budget.offset));
        let mut next_start = head.rg_start + head.sel.len();
        let end = next_start.saturating_add(max_rows);
        for tail in &open.pending_windows {
            if limit == 0
                || next_start >= end
                || tail.rg_start != next_start
                || !tail.filters_done()
            {
                break;
            }
            let len = tail.sel.len();
            let survivors = tail.sel.selected_count();
            if offset >= survivors {
                offset -= survivors;
            } else {
                for run in tail.sel.iter_runs_in_prefix(end - next_start) {
                    let skip = offset.min(run.len());
                    offset -= skip;
                    let take = limit.min(run.len() - skip);
                    if take != 0 {
                        let start = tail.rg_start + run.start + skip;
                        limit -= take;
                        if !visit(start..start + take) || limit == 0 {
                            return;
                        }
                    }
                }
            }
            next_start += len;
        }
    }

    /// Moves any suspended window back to the front of `pending_windows`
    /// before switching to resident decoding or hand-off.
    pub(crate) fn requeue_active_window(&mut self) {
        if let Some(step_win) = self.active_window.take()
            && let Some(open) = self.state.stage.as_open_mut()
        {
            open.pending_windows.push_front(step_win.into_window());
        }
    }

    /// Advances an on-demand row group, pulling resident bytes from `store` and
    /// yielding [`RowGroupStep::NeedLeaves`] whenever required filter or output
    /// leaves are not yet available.
    pub(crate) fn step_on_demand(
        &mut self,
        store: &mut LeafFetchStore,
        budget: &mut RowBudget,
        pool: Option<&mut BufPool>,
    ) -> Result<RowGroupStep> {
        let mut source = OnDemandSource { store };
        match self.run_step(&mut source, budget, pool)? {
            RawStep::Batch(batch, rg_end) => {
                self.state.metrics.record_emitted(batch.num_rows(), rg_end);
                Ok(RowGroupStep::Batch(batch))
            }
            RawStep::NeedLeaves(LeafDemand { usage, rows }) => {
                Ok(RowGroupStep::NeedLeaves { usage, rows })
            }
            RawStep::Done => Ok(RowGroupStep::Done),
        }
    }

    /// Advances a proven-resident row group, recording emission counters and
    /// statically ruling out [`RawStep::NeedLeaves`] via `resident`.
    pub(crate) fn step_resident(
        &mut self,
        resident: Resident,
        budget: Option<&mut RowBudget>,
        pool: Option<&mut BufPool>,
    ) -> Option<Result<IrBatch>> {
        let res = match budget {
            Some(budget) => self.next_raw_resident(resident, budget, pool),
            None => {
                let mut budget = self.budget;
                let res = self.next_raw_resident(resident, &mut budget, pool);
                self.budget = budget;
                res
            }
        };
        match res {
            Ok(Some((batch, rg_end))) => {
                self.state.metrics.record_emitted(batch.num_rows(), rg_end);
                Some(Ok(batch))
            }
            Ok(None) => None,
            Err(err) => Some(Err(err)),
        }
    }

    /// Produces the next resident batch without updating emission counters, so
    /// [`super::RowGroupDecoder::resolve_remaining_for_handoff`] can buffer
    /// batches without double counting.
    pub(super) fn next_raw_resident(
        &mut self,
        resident: Resident,
        budget: &mut RowBudget,
        pool: Option<&mut BufPool>,
    ) -> Result<Option<(IrBatch, usize)>> {
        let mut source = AllResident(resident);
        match self.run_step(&mut source, budget, pool)? {
            RawStep::Batch(batch, rg_end) => Ok(Some((batch, rg_end))),
            RawStep::NeedLeaves(never) => match never {},
            RawStep::Done => Ok(None),
        }
    }

    /// Wraps [`Self::step_raw`] with page-metric draining, shared-page cache
    /// cleanup, and terminal failure transition.
    fn run_step<S: ResidencySource>(
        &mut self,
        source: &mut S,
        budget: &mut RowBudget,
        pool: Option<&mut BufPool>,
    ) -> Result<RawStep<S::Missing>> {
        let result = self.step_raw(source, budget, pool);
        self.state.drain_page_metrics();
        match result {
            Ok(RawStep::Done) => {
                self.state.clear_shared_pages();
                Ok(RawStep::Done)
            }
            Err(err) => {
                self.state.stage = RowGroupStage::Failed;
                self.active_window = None;
                self.state.clear_shared_pages();
                Err(err)
            }
            other => other,
        }
    }

    /// Single demand-driven window loop producing the next non-empty batch
    /// (joining and coalescing consecutive resident surviving windows up to
    /// `batch_size` / `batch_bytes`), suspending with `RawStep::NeedLeaves`
    /// only when required bytes are absent and no decoded batch is waiting to
    /// be returned, or returning `RawStep::Done`.
    fn step_raw<S: ResidencySource>(
        &mut self,
        source: &mut S,
        budget: &mut RowBudget,
        mut pool: Option<&mut BufPool>,
    ) -> Result<RawStep<S::Missing>> {
        if matches!(self.state.stage, RowGroupStage::Failed)
            || (!self.state.started && !source.is_on_demand() && self.is_done_with(*budget))
        {
            return Ok(RawStep::Done);
        }
        if let Some((batch, rg_end)) = self.state.output.pop_batch() {
            return Ok(RawStep::Batch(batch, rg_end));
        }
        if matches!(self.state.stage, RowGroupStage::Drained) || budget.limit == Some(0) {
            return Ok(
                match self
                    .state
                    .output
                    .take_projection_none(&self.state.schema, self.state.orig_rg_cursor)?
                {
                    Some((batch, rg_end)) => RawStep::Batch(batch, rg_end),
                    None => RawStep::Done,
                },
            );
        }

        if !self.state.started {
            self.state.started = true;
            self.state.metrics.handoff.decode.row_groups_read = 1;
        }

        // Fast path: Projection::None without active filters emits one 0-column
        // batch for all selected rows in the row group (subject to limit).
        if self.state.output_columns == 0 && !self.is_dynamic() {
            let available = self.state.cursor.remaining_selected();
            let take = match budget.limit {
                Some(lim) => available.min(lim),
                None => available,
            };
            if let Some(lim) = &mut budget.limit {
                *lim -= take;
            }
            // Advance cursor to end in O(1) without allocating a bitmask.
            let rem = self.state.cursor.remaining_rows();
            self.state.cursor.finish();
            self.state.orig_rg_cursor += rem;
            self.state.selected_ordinal += available;
            self.state.metrics.total_survivors += take;
            self.state.stage = RowGroupStage::Drained;
            let (carried, _) = self.state.output.take_projection_none_raw(0);
            let total_rows = take + carried;
            if total_rows == 0 {
                return Ok(RawStep::Done);
            }
            self.state.metrics.handoff.decode.rows_decoded += take as u64;
            let batch = IrBatch::try_new(Arc::clone(&self.state.schema), Vec::new(), total_rows)?;
            return Ok(RawStep::Batch(batch, self.state.row_range.end));
        }

        let mut accum: Vec<IrBatch> = Vec::new();
        let mut coalesce_budget: Option<IrCoalesceBudget> = None;
        let mut accum_rows = 0usize;
        let mut accum_bytes = 0usize;
        let mut accum_rg_end = self.state.orig_rg_cursor;

        let pending_missing = loop {
            if budget.limit == Some(0) {
                break None;
            }
            if self.state.output_columns > 0
                && (accum_rows >= self.state.batch_size || accum_bytes >= self.state.batch_bytes)
            {
                break None;
            }

            let step_win = match self.active_window.take() {
                Some(existing) => existing,
                None => {
                    let Some(win) = self.pop_or_take_window(accum_rows, *budget) else {
                        break None;
                    };
                    StepWindow::Filter(win)
                }
            };

            let mut win = match step_win {
                StepWindow::Filter(mut win) => {
                    if !win.filters_done() {
                        if let Err(missing) =
                            source.ensure(&mut self.state, ColumnUsage::FILTER, win.row_range())
                        {
                            self.active_window = Some(StepWindow::Filter(win));
                            break Some(missing);
                        }
                        self.run_active_filters_on_window(&mut win, pool.as_deref_mut())?;
                    }

                    let cur_len = win.sel.len();
                    let survivors = win.sel.selected_count();
                    if survivors == 0 {
                        self.state.skip_undecoded_and_advance(&win, cur_len, 0);
                        continue;
                    }
                    if budget.offset >= survivors {
                        self.state.commit_window_survivors(survivors, budget);
                        self.state
                            .skip_undecoded_and_advance(&win, cur_len, survivors);
                        continue;
                    }
                    if self.state.output_columns == 0 {
                        let (_, take_n) = self.state.commit_window_survivors(survivors, budget);
                        self.state
                            .skip_undecoded_and_advance(&win, cur_len, survivors);
                        self.state
                            .output
                            .carry_projection_none(take_n, self.state.orig_rg_cursor);
                        continue;
                    }

                    if !source.is_on_demand() {
                        self.join_following_windows(
                            &mut win,
                            *budget,
                            self.state.batch_size.saturating_sub(accum_rows),
                            pool.as_deref_mut(),
                        )?;
                    }
                    if self.is_dynamic() {
                        self.state
                            .truncate_terminal_payload_window(&mut win, *budget);
                        if source.is_on_demand() {
                            self.state.narrow_on_demand_payload_window(&mut win, source);
                        }
                    }
                    win
                }
                StepWindow::Payload(mut win) => {
                    if self.is_dynamic() {
                        self.state
                            .truncate_terminal_payload_window(&mut win, *budget);
                        if source.is_on_demand() {
                            self.state.narrow_on_demand_payload_window(&mut win, source);
                        }
                    }
                    win
                }
            };

            if self.state.output_columns > 0 {
                if let Err(missing) =
                    source.ensure(&mut self.state, ColumnUsage::OUTPUT, win.row_range())
                {
                    self.active_window = Some(StepWindow::Payload(win));
                    break Some(missing);
                }
                let dynamic = self.is_dynamic();
                self.state
                    .ensure_output_columns_decoded(&mut win, dynamic, pool.as_deref_mut())?;
            }

            let (batch, window_rg_end) = match self.state.commit_and_emit_window(win, budget)? {
                WindowOutcome::Empty | WindowOutcome::Skipped => continue,
                WindowOutcome::ProjectionNone { rows, rg_end } => {
                    self.state.output.carry_projection_none(rows, rg_end);
                    continue;
                }
                WindowOutcome::Batch { batch, rg_end } => (batch, rg_end),
            };

            // Fast path: on-demand window, full-size, near-full (> half
            // batch_size), or single-shot unfiltered batch -> return
            // immediately without split+concat copying.
            if accum.is_empty()
                && (source.is_on_demand()
                    || batch.num_rows() > self.state.batch_size / 2
                    || !self.is_dynamic())
            {
                if batch.num_rows() > self.state.batch_size {
                    let (head, tail) = batch.split_at(self.state.batch_size)?;
                    self.state.output.push_batch(tail, window_rg_end);
                    return Ok(RawStep::Batch(head, window_rg_end));
                }
                return Ok(RawStep::Batch(batch, window_rg_end));
            }

            // Coalesce small surviving windows up to `self.state.batch_size` /
            // `self.state.batch_bytes`.
            let batch_mem = retained_batch_bytes(&batch);
            if let Some(cb) = &coalesce_budget
                && (!cb.admits(&batch)
                    || accum_bytes.saturating_add(batch_mem) > self.state.batch_bytes)
            {
                self.state.output.push_batch(batch, window_rg_end);
                break None;
            }
            if accum_rows + batch.num_rows() <= self.state.batch_size {
                accum_rows += batch.num_rows();
                accum_bytes = accum_bytes.saturating_add(batch_mem);
                accum_rg_end = window_rg_end;
                match &mut coalesce_budget {
                    Some(cb) => cb.add(&batch)?,
                    None => coalesce_budget = Some(IrCoalesceBudget::new(&batch)?),
                }
                accum.push(batch);
            } else {
                let need = self.state.batch_size - accum_rows;
                let (head, tail) = batch.split_at(need)?;
                accum_rg_end = window_rg_end;
                accum.push(head);
                self.state.output.push_batch(tail, window_rg_end);
                break None;
            }
        };

        if !accum.is_empty() {
            let combined = concat_ir_batches(&self.state.schema, accum)?;
            return Ok(RawStep::Batch(combined, accum_rg_end));
        }
        if let Some(missing) = pending_missing {
            return Ok(RawStep::NeedLeaves(missing));
        }
        Ok(
            match self
                .state
                .output
                .take_projection_none(&self.state.schema, self.state.orig_rg_cursor)?
            {
                Some((batch, rg_end)) => RawStep::Batch(batch, rg_end),
                None => RawStep::Done,
            },
        )
    }

    /// Pops the next [`RowWindow`] or pulls a new window from `self.state.cursor`
    /// (skipping leading unselected runs in O(1)).
    fn pop_or_take_window(&mut self, accum_rows: usize, budget: RowBudget) -> Option<RowWindow> {
        let open = self.state.stage.as_open_mut()?;
        if let Some(win) = open.pending_windows.pop_front() {
            return Some(win);
        }
        // Skip leading unselected runs without allocating a bitmask.
        let lead_skip = self.state.cursor.take_leading_skip();
        if lead_skip > 0 {
            for cursor in &mut open.columns {
                cursor.pending_skips += lead_skip;
            }
            self.state.orig_rg_cursor += lead_skip;
        }
        if self.state.cursor.is_finished() {
            return None;
        }
        let max_len = self.cap_window_len(if self.state.output_columns == 0 {
            self.state
                .window_rows
                .clamp(1, PROJECTION_NONE_FILTER_WINDOW)
        } else if !self.is_dynamic() {
            let need = self.state.batch_size.saturating_sub(accum_rows).max(1);
            match budget.limit {
                Some(lim) => need.min(lim.max(1)),
                None => need,
            }
        } else {
            self.state.window_rows.max(1)
        });
        let rg_start = self.state.orig_rg_cursor;
        Some(self.take_cursor_window(rg_start, max_len))
    }

    /// Takes the next window of at most `max_len` rows from `self.state.cursor`,
    /// starting at the row-group-local row `rg_start`, with every column
    /// undecoded and `FilterProgress::At(0)` when filters are non-empty.
    pub(super) fn take_cursor_window(&mut self, rg_start: usize, max_len: usize) -> RowWindow {
        let sel = if self.state.leaf_page_indexes.is_empty() {
            self.state.cursor.take_window(max_len)
        } else {
            let indexes = &self.state.leaf_page_indexes;
            self.state.cursor.take_window_stopping_at(max_len, |gap| {
                indexes.iter().any(|oi| oi.has_page_within(&gap))
            })
        };
        debug_assert_ne!(sel.len(), 0);
        let pre_filter_sel = (!self.state.payload_page_trackers.is_empty()).then(|| sel.clone());
        let filter_progress = if self
            .filters
            .as_ref()
            .is_some_and(FilterRuntime::has_filters)
        {
            FilterProgress::At(0)
        } else {
            FilterProgress::Done
        };
        RowWindow {
            rg_start,
            sel,
            pre_filter_sel,
            columns: (0..self.state.active_columns)
                .map(|_| WindowColumn::Undecoded)
                .collect(),
            filter_progress,
            peeked: false,
            shared_view_columns: Vec::new(),
        }
    }
}

/// Splits `win` at `keep` (`0 < keep < win.sel.len()`), keeping `0..keep` in
/// `win` and pushing the `keep..` tail onto the front of `pending_windows`.
pub(super) fn split_window(
    win: &mut RowWindow,
    keep: usize,
    pending_windows: &mut VecDeque<RowWindow>,
) {
    let total = win.sel.len();
    debug_assert!(keep > 0 && keep < total);
    let tail_sel = win.sel.slice(keep, total - keep);
    let head_sel = win.sel.slice(0, keep);
    let head_selected = head_sel.selected_count();
    win.sel = head_sel;
    let tail_pre_filter_sel = win.pre_filter_sel.as_mut().map(|pre| {
        let tail_pre = pre.slice(keep, total - keep);
        *pre = pre.slice(0, keep);
        tail_pre
    });
    let mut tail_cols = Vec::with_capacity(win.columns.len());
    for col in &mut win.columns {
        match std::mem::replace(col, WindowColumn::Undecoded) {
            WindowColumn::Dense(arr) => {
                let (head, tail) = split_column(arr, keep);
                *col = WindowColumn::Dense(head);
                tail_cols.push(WindowColumn::Dense(tail));
            }
            WindowColumn::Selected { col: arr, rel_pos } => match rel_pos {
                Some(mut pos) => {
                    debug_assert_eq!(pos.len(), head_selected + tail_sel.selected_count());
                    let tail_pos = pos.split_off(head_selected);
                    match (pos.is_empty(), tail_pos.is_empty()) {
                        (true, true) => {
                            *col = WindowColumn::Consumed;
                            tail_cols.push(WindowColumn::Consumed);
                        }
                        (true, false) => {
                            *col = WindowColumn::Consumed;
                            tail_cols.push(WindowColumn::Selected {
                                col: arr,
                                rel_pos: Some(tail_pos),
                            });
                        }
                        (false, true) => {
                            *col = WindowColumn::Selected {
                                col: arr,
                                rel_pos: Some(pos),
                            };
                            tail_cols.push(WindowColumn::Consumed);
                        }
                        (false, false) => {
                            let tail_arr = arr.clone();
                            *col = WindowColumn::Selected {
                                col: arr,
                                rel_pos: Some(pos),
                            };
                            tail_cols.push(WindowColumn::Selected {
                                col: tail_arr,
                                rel_pos: Some(tail_pos),
                            });
                        }
                    }
                }
                None => {
                    debug_assert_eq!(arr.len(), head_selected + tail_sel.selected_count());
                    let (head, tail) = split_column(arr, head_selected);
                    *col = WindowColumn::Selected {
                        col: head,
                        rel_pos: None,
                    };
                    tail_cols.push(WindowColumn::Selected {
                        col: tail,
                        rel_pos: None,
                    });
                }
            },
            WindowColumn::Undecoded => tail_cols.push(WindowColumn::Undecoded),
            WindowColumn::Consumed => {
                *col = WindowColumn::Consumed;
                tail_cols.push(WindowColumn::Consumed);
            }
        }
    }
    pending_windows.push_front(RowWindow {
        rg_start: win.rg_start + keep,
        sel: tail_sel,
        pre_filter_sel: tail_pre_filter_sel,
        columns: tail_cols,
        filter_progress: win.filter_progress,
        peeked: win.peeked,
        shared_view_columns: win.shared_view_columns.clone(),
    });
}

pub(super) fn split_column(col: IrColumn, at: usize) -> (IrColumn, IrColumn) {
    col.split_at(at).expect("split fits column")
}
