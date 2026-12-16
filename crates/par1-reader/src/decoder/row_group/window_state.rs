//! Window queue management, `FilterFirst` stepping, OFFSET/LIMIT trimming,
//! batch coalescing, and short-read window splitting for [`RowGroupDecoder`].

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::Result;
use par1_ir::{IrBatch, IrColumn};

use super::super::coalesce::{IrCoalesceBudget, concat_ir_batches, retained_batch_bytes};
use super::types::{
    MAX_FILTER_WINDOW_ROWS, RowGroupStage, RowWindow, WindowColumn, WindowFilterStep,
};
use super::{PROJECTION_NONE_FILTER_WINDOW, RowGroupDecoder};
use crate::compact::compact_column;
use crate::gather::gather_u16_indices;
use crate::selection::WindowSelection;

impl RowGroupDecoder {
    /// Bounds newly pulled filter windows to [`MAX_FILTER_WINDOW_ROWS`] so
    /// deferred relative survivor positions fit in `u16`, leaving unfiltered
    /// scans at the caller's configured batch length.
    #[inline]
    pub(super) fn cap_window_len(&self, max_len: usize) -> usize {
        if self.filter_chain.is_some() {
            max_len.min(MAX_FILTER_WINDOW_ROWS)
        } else {
            max_len
        }
    }

    /// Pops the next buffered ready batch, updating emission counters.
    pub(crate) fn pop_ready_batch(&mut self) -> Option<IrBatch> {
        let (batch, rg_end) = self.ready_batches.pop_front()?;
        let rows = batch.num_rows();
        self.rows_emitted += rows;
        self.total_emitted_ever += rows;
        self.emitted_rg_end = self.emitted_rg_end.max(rg_end);
        self.metrics.rows_emitted += rows as u64;
        Some(batch)
    }

    /// Pulls the next window for incremental `FilterFirst` execution (skipping
    /// leading unselected runs in O(1)), returning `None` when the RG or
    /// `limit_remaining` is exhausted.
    pub(crate) fn take_next_filter_window(&mut self) -> Option<RowWindow> {
        if self.limit_remaining == Some(0)
            || matches!(self.stage, RowGroupStage::Drained | RowGroupStage::Failed)
        {
            return None;
        }
        self.pop_or_take_window(0)
    }

    /// Peeks the row-group-local span of the next filter window without
    /// mutating decoder state, skipping Page Index / `RowSelection` gaps so
    /// `FilterFirst` prefetches never touch already-skipped filter pages.
    pub(crate) fn peek_next_filter_window_range(&self) -> Option<Range<usize>> {
        if self.limit_remaining == Some(0) {
            return None;
        }
        let open = self.stage.as_open()?;
        if let Some(pending) = open.pending_windows.front() {
            let needs_filter = self
                .filter_chain
                .as_ref()
                .is_some_and(|chain| pending.next_filter_pos < chain.run_order.len());
            if !needs_filter {
                return None;
            }
            return pending
                .sel
                .selected_bounds()
                .map(|b| pending.rg_start + b.start..pending.rg_start + b.end);
        }
        let max_len = self.cap_window_len(if self.output_columns == 0 {
            self.window_rows.clamp(1, PROJECTION_NONE_FILTER_WINDOW)
        } else {
            self.window_rows.max(1)
        });
        if self.leaf_page_indexes.is_empty() {
            self.cursor.peek_next_selected_range(max_len, |_| false)
        } else {
            let indexes = &self.leaf_page_indexes;
            self.cursor.peek_next_selected_range(max_len, |gap| {
                indexes.iter().any(|oi| oi.has_page_within(&gap))
            })
        }
    }

    /// Visits surviving row runs in the already evaluated tail of `head`.
    /// The incremental payload phase only queues fragments of this window via
    /// `split_window`; it has not pulled the next source window from the cursor.
    /// Apply OFFSET and LIMIT on copies, since delivery still owns the budget.
    pub(crate) fn visit_filtered_payload_tail(
        &self,
        head: &RowWindow,
        max_rows: usize,
        mut visit: impl FnMut(Range<usize>) -> bool,
    ) {
        let Some(open) = self.stage.as_open() else {
            return;
        };
        let filters = self
            .filter_chain
            .as_ref()
            .map_or(0, |chain| chain.run_order.len());
        let head_selected = head.sel.selected_count();
        let mut offset = self.offset_remaining.saturating_sub(head_selected);
        let mut limit = self
            .limit_remaining
            .unwrap_or(usize::MAX)
            .saturating_sub(head_selected.saturating_sub(self.offset_remaining));
        let mut next_start = head.rg_start + head.sel.len();
        let end = next_start.saturating_add(max_rows);
        for tail in &open.pending_windows {
            if limit == 0
                || next_start >= end
                || tail.rg_start != next_start
                || tail.next_filter_pos < filters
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

    /// Pushes an in-progress window back onto the front of `pending_windows`
    /// (used when transitioning a `FilterFirst` RG to `poll_row_group()`).
    pub(crate) fn push_front_pending_window(&mut self, win: RowWindow) {
        if let Some(open) = self.stage.as_open_mut() {
            open.pending_windows.push_front(win);
        }
    }

    /// Evaluates active filters on `win` in incremental `FilterFirst` mode,
    /// trimming leading/trailing unselected rows and splitting before any
    /// unselected gap that skips a full payload page.
    pub(crate) fn run_filter_step(
        &mut self,
        win: &mut RowWindow,
        mut gap_skips_payload_page: impl FnMut(Range<usize>) -> bool,
    ) -> Result<WindowFilterStep> {
        self.run_active_filters_on_window(win)?;
        self.drain_page_metrics();

        let cur_len = win.sel.len();
        let survivors = win.sel.selected_count();
        if survivors == 0 {
            self.skip_undecoded_and_advance(win, cur_len, 0);
            return Ok(WindowFilterStep::Eliminated);
        }
        if self.offset_remaining >= survivors {
            self.commit_window_survivors(survivors);
            self.skip_undecoded_and_advance(win, cur_len, survivors);
            return Ok(WindowFilterStep::Eliminated);
        }

        // Projection::None: commit offset/limit without any payload I/O.
        if self.output_columns == 0 {
            let (_, take_n) = self.commit_window_survivors(survivors);
            self.skip_undecoded_and_advance(win, cur_len, survivors);
            return Ok(WindowFilterStep::ProjectionNone {
                rows: take_n,
                rg_end: self.orig_rg_cursor,
            });
        }

        self.truncate_terminal_payload_window(win);
        if let Some(bounds) = win.sel.selected_bounds() {
            self.trim_payload_window(win, bounds);
        }
        let win_rg_start = win.rg_start;
        if let Some(split_at) = win.sel.find_page_skipping_gap(|g| {
            gap_skips_payload_page(win_rg_start + g.start..win_rg_start + g.end)
        }) && let Some(open) = self.stage.as_open_mut()
        {
            split_window(win, split_at, &mut open.pending_windows);
        }

        Ok(WindowFilterStep::NeedsPayload {
            row_range: win.rg_start..win.rg_start + win.sel.len(),
        })
    }

    /// Commits the final survivor count after any window splitting and returns
    /// how many survivors to skip and emit.
    fn commit_window_survivors(&mut self, survivors: usize) -> (usize, usize) {
        self.total_survivors += survivors;
        self.handoff_survivors += survivors;
        let skip = self.offset_remaining.min(survivors);
        self.offset_remaining -= skip;
        self.offset_consumed += skip;
        let after_offset = survivors - skip;
        let take = if let Some(limit) = &mut self.limit_remaining {
            let take = after_offset.min(*limit);
            *limit -= take;
            take
        } else {
            after_offset
        };
        (skip, take)
    }

    /// Materializes output-only columns for `win`, commits offset/limit,
    /// compacts output columns once, and emits an [`IrBatch`] (pushing any
    /// overflow slice to `ready_batches`).
    pub(crate) fn materialize_window_payload(
        &mut self,
        mut win: RowWindow,
    ) -> Result<Option<IrBatch>> {
        if self.output_columns > 0 {
            self.ensure_output_columns_decoded(&mut win)?;
        }
        self.drain_page_metrics();

        let cur_len = win.sel.len();
        let survivors = win.sel.selected_count();
        if survivors == 0 {
            self.skip_undecoded_and_advance(&win, cur_len, 0);
            return Ok(None);
        }

        let (skip_off, take_n) = self.commit_window_survivors(survivors);
        if take_n == 0 {
            self.skip_undecoded_and_advance(&win, cur_len, survivors);
            return Ok(None);
        }

        self.skip_undecoded_and_advance(&win, cur_len, survivors);
        let window_rg_end = self.orig_rg_cursor;

        let emit_sel = win.sel.slice_selected(skip_off, take_n);
        debug_assert_eq!(emit_sel.selected_count(), take_n);

        let batch = self.emit_window(win, &emit_sel, skip_off, take_n, survivors)?;

        let out = if batch.num_rows() > self.batch_size {
            let (head, tail) = batch.split_at(self.batch_size)?;
            self.ready_batches.push_back((tail, window_rg_end));
            head
        } else {
            batch
        };
        let rows = out.num_rows();
        self.rows_emitted += rows;
        self.total_emitted_ever += rows;
        self.emitted_rg_end = self.emitted_rg_end.max(window_rg_end);
        self.metrics.rows_emitted += rows as u64;
        Ok(Some(out))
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

    /// Emits a single coalesced 0-column batch for `Projection::None` after
    /// incremental filtering finishes.
    pub(crate) fn finalize_projection_none(
        &mut self,
        rows: usize,
        rg_end: usize,
    ) -> Result<Option<IrBatch>> {
        if rows == 0 {
            return Ok(None);
        }
        let batch = IrBatch::try_new(Arc::clone(&self.schema), Vec::new(), rows)?;
        self.rows_emitted += rows;
        self.total_emitted_ever += rows;
        self.emitted_rg_end = self.emitted_rg_end.max(rg_end);
        self.metrics.rows_emitted += rows as u64;
        Ok(Some(batch))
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
            self.metrics.rows_decoded += lead as u64;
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
    }

    /// Produces the next non-empty [`IrBatch`] (coalescing small surviving
    /// windows up to `self.batch_size`), or `Ok(None)` when the row group or
    /// `limit_remaining` is exhausted.
    pub(super) fn next_window_batch(&mut self) -> Result<Option<(IrBatch, usize)>> {
        if let Some(ready) = self.ready_batches.pop_front() {
            return Ok(Some(ready));
        }
        if matches!(self.stage, RowGroupStage::Drained) || self.limit_remaining == Some(0) {
            if self.carried_proj_none_rows > 0 {
                let rows = std::mem::take(&mut self.carried_proj_none_rows);
                let rg_end = self.carried_proj_none_rg_end.max(self.orig_rg_cursor);
                let batch = IrBatch::try_new(Arc::clone(&self.schema), Vec::new(), rows)?;
                return Ok(Some((batch, rg_end)));
            }
            return Ok(None);
        }

        // Fast path: Projection::None without active filters emits one 0-column
        // batch for all selected rows in the row group (subject to limit).
        if self.output_columns == 0 && self.filter_chain.is_none() {
            let available = self.cursor.remaining_selected();
            let take = match self.limit_remaining {
                Some(lim) => available.min(lim),
                None => available,
            };
            if let Some(lim) = &mut self.limit_remaining {
                *lim -= take;
            }
            // Advance cursor to end in O(1) without allocating a bitmask.
            let rem = self.cursor.remaining_rows();
            self.cursor.finish();
            self.orig_rg_cursor += rem;
            self.selected_ordinal += available;
            self.total_survivors += take;
            self.stage = RowGroupStage::Drained;
            let total_rows = take + std::mem::take(&mut self.carried_proj_none_rows);
            if total_rows == 0 {
                return Ok(None);
            }
            self.metrics.rows_decoded += take as u64;
            let batch = IrBatch::try_new(Arc::clone(&self.schema), Vec::new(), total_rows)?;
            return Ok(Some((batch, self.row_range.end)));
        }

        let mut accum: Vec<IrBatch> = Vec::new();
        let mut budget: Option<IrCoalesceBudget> = None;
        let mut accum_rows = 0usize;
        let mut accum_bytes = 0usize;
        let mut accum_rg_end = self.orig_rg_cursor.max(self.carried_proj_none_rg_end);
        let mut proj_none_rows = std::mem::take(&mut self.carried_proj_none_rows);

        loop {
            if self.limit_remaining == Some(0) {
                break;
            }
            if self.output_columns > 0
                && (accum_rows >= self.batch_size || accum_bytes >= self.batch_bytes)
            {
                break;
            }

            // Pop a pending short-read window, or pull the next window from cursor.
            let Some(mut win) = self.pop_or_take_window(accum_rows) else {
                break;
            };

            // If filters are active and haven't all run yet on `win`, evaluate them.
            self.run_active_filters_on_window(&mut win)?;

            let cur_len = win.sel.len();
            let survivors = win.sel.selected_count();

            // Zero survivors (from initial RowSelection or filters): skip all
            // undecoded columns in O(1) and move to the next window.
            if survivors == 0 {
                self.skip_undecoded_and_advance(&win, cur_len, 0);
                continue;
            }

            // Check if all survivors are consumed by global `offset_remaining`
            // BEFORE decoding any OutputOnly columns (saves all payload decode!).
            if self.offset_remaining >= survivors {
                self.commit_window_survivors(survivors);
                self.skip_undecoded_and_advance(&win, cur_len, survivors);
                continue;
            }

            // Some rows survive past `offset_remaining`: decode any remaining
            // OutputOnly columns (`0..self.output_columns`) BEFORE mutating
            // `offset_remaining`/`limit_remaining` so a short read in an
            // OutputOnly column splits `win` without double-counting.
            if self.output_columns > 0 {
                self.join_following_windows(&mut win, self.batch_size.saturating_sub(accum_rows))?;
                if self.dynamic {
                    self.truncate_terminal_payload_window(&mut win);
                }
                self.ensure_output_columns_decoded(&mut win)?;
            }

            // Recompute lengths after any possible OutputOnly short-read split!
            let cur_len = win.sel.len();
            let survivors = win.sel.selected_count();
            if survivors == 0 {
                self.skip_undecoded_and_advance(&win, cur_len, 0);
                continue;
            }

            let (skip_off, take_n) = self.commit_window_survivors(survivors);
            if skip_off == survivors {
                self.skip_undecoded_and_advance(&win, cur_len, survivors);
                continue;
            }
            if take_n == 0 {
                self.skip_undecoded_and_advance(&win, cur_len, survivors);
                break;
            }

            // Advance `pending_skips` for any undecoded FilterOnly columns and
            // advance RG coordinates.
            self.skip_undecoded_and_advance(&win, cur_len, survivors);
            let window_rg_end = self.orig_rg_cursor;

            // Projection::None with active filters: just accumulate surviving row count.
            if self.output_columns == 0 {
                proj_none_rows += take_n;
                accum_rg_end = window_rg_end;
                continue;
            }

            let emit_sel = win.sel.slice_selected(skip_off, take_n);
            debug_assert_eq!(emit_sel.selected_count(), take_n);

            let batch = self.emit_window(win, &emit_sel, skip_off, take_n, survivors)?;

            // Fast path: full-size, near-full (> half batch_size), or single-shot
            // unfiltered batch -> return immediately without split+concat copying.
            if accum.is_empty() && (batch.num_rows() > self.batch_size / 2 || !self.dynamic) {
                if batch.num_rows() > self.batch_size {
                    let (head, tail) = batch.split_at(self.batch_size)?;
                    self.ready_batches.push_back((tail, window_rg_end));
                    return Ok(Some((head, window_rg_end)));
                }
                return Ok(Some((batch, window_rg_end)));
            }

            // Coalesce small surviving windows up to `self.batch_size` / `self.batch_bytes`.
            let batch_mem = retained_batch_bytes(&batch);
            if let Some(budget) = &budget
                && (!budget.admits(&batch)
                    || accum_bytes.saturating_add(batch_mem) > self.batch_bytes)
            {
                self.ready_batches.push_back((batch, window_rg_end));
                break;
            }
            if accum_rows + batch.num_rows() <= self.batch_size {
                accum_rows += batch.num_rows();
                accum_bytes = accum_bytes.saturating_add(batch_mem);
                accum_rg_end = window_rg_end;
                match &mut budget {
                    Some(budget) => budget.add(&batch)?,
                    None => budget = Some(IrCoalesceBudget::new(&batch)?),
                }
                accum.push(batch);
            } else {
                let need = self.batch_size - accum_rows;
                let (head, tail) = batch.split_at(need)?;
                accum_rg_end = window_rg_end;
                accum.push(head);
                self.ready_batches.push_back((tail, window_rg_end));
                break;
            }
        }

        if self.output_columns == 0 {
            if proj_none_rows == 0 {
                return Ok(None);
            }
            let batch = IrBatch::try_new(Arc::clone(&self.schema), Vec::new(), proj_none_rows)?;
            return Ok(Some((batch, accum_rg_end)));
        }

        if accum.is_empty() {
            return Ok(None);
        }
        let combined = concat_ir_batches(&self.schema, accum)?;
        Ok(Some((combined, accum_rg_end)))
    }

    /// Pops the next [`RowWindow`] or pulls a new window from `self.cursor`
    /// (skipping leading unselected runs in O(1)).
    fn pop_or_take_window(&mut self, accum_rows: usize) -> Option<RowWindow> {
        let open = self.stage.as_open_mut()?;
        if let Some(win) = open.pending_windows.pop_front() {
            return Some(win);
        }
        // Skip leading unselected runs without allocating a bitmask.
        let lead_skip = self.cursor.take_leading_skip();
        if lead_skip > 0 {
            for cursor in &mut open.columns {
                cursor.pending_skips += lead_skip;
            }
            self.orig_rg_cursor += lead_skip;
        }
        if self.cursor.is_finished() {
            return None;
        }
        let max_len = self.cap_window_len(if self.output_columns == 0 {
            self.window_rows.clamp(1, PROJECTION_NONE_FILTER_WINDOW)
        } else if !self.dynamic {
            let need = self.batch_size.saturating_sub(accum_rows).max(1);
            match self.limit_remaining {
                Some(lim) => need.min(lim.max(1)),
                None => need,
            }
        } else {
            self.window_rows.max(1)
        });
        let rg_start = self.orig_rg_cursor;
        Some(self.take_cursor_window(rg_start, max_len))
    }

    /// Takes the next window of at most `max_len` rows from `self.cursor`,
    /// starting at the row-group-local row `rg_start`, with every column
    /// undecoded and no filter run.
    pub(super) fn take_cursor_window(&mut self, rg_start: usize, max_len: usize) -> RowWindow {
        let sel = if self.leaf_page_indexes.is_empty() {
            self.cursor.take_window(max_len)
        } else {
            let indexes = &self.leaf_page_indexes;
            self.cursor.take_window_stopping_at(max_len, |gap| {
                indexes.iter().any(|oi| oi.has_page_within(&gap))
            })
        };
        debug_assert_ne!(sel.len(), 0);
        let pre_filter_sel = (!self.payload_page_trackers.is_empty()).then(|| sel.clone());
        RowWindow {
            rg_start,
            sel,
            pre_filter_sel,
            columns: (0..self.active_columns)
                .map(|_| WindowColumn::Undecoded)
                .collect(),
            next_filter_pos: 0,
            peeked: false,
            shared_view_columns: Vec::new(),
        }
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
    fn truncate_terminal_payload_window(&mut self, win: &mut RowWindow) {
        let Some(limit) = self.limit_remaining.filter(|&limit| limit != 0) else {
            return;
        };
        let needed = self.offset_remaining.saturating_add(limit);
        if needed >= win.sel.selected_count() {
            return;
        }
        let prefix = win
            .sel
            .as_mask_slice()
            .map_or(needed, |mask| mask.prefix_for_selected(needed));
        self.split_open_window(win, prefix);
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
        next_filter_pos: win.next_filter_pos,
        peeked: win.peeked,
        shared_view_columns: win.shared_view_columns.clone(),
    });
}

pub(super) fn split_column(col: IrColumn, at: usize) -> (IrColumn, IrColumn) {
    col.split_at(at).expect("split fits column")
}
