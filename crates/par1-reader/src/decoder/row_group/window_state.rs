//! Window queue management, `FilterFirst` stepping, OFFSET/LIMIT trimming,
//! batch coalescing, and short-read window splitting for [`RowGroupDecoder`].

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::Result;
use par1_ir::{IrBatch, IrColumn};

use super::super::coalesce::{IrCoalesceBudget, concat_ir_batches, retained_batch_bytes};
use super::types::{ColumnRole, Columns, LiveColumn, PendingWindow, WindowFilterStep};
use super::{PROJECTION_NONE_FILTER_WINDOW, RowGroupDecoder, checked_batch, split_batch};
use crate::compact::compact_column;
use crate::selection::WindowSelection;

impl RowGroupDecoder {
    /// Pops the next buffered ready batch, updating emission counters.
    pub(crate) fn pop_ready_batch(&mut self) -> Option<IrBatch> {
        let (batch, rg_end) = self.ready_batches.pop_front()?;
        let rows = batch.row_count();
        self.rows_emitted += rows;
        self.total_emitted_ever += rows;
        self.emitted_rg_end = self.emitted_rg_end.max(rg_end);
        self.metrics.rows_emitted += rows as u64;
        Some(batch)
    }

    /// Pulls the next window for incremental `FilterFirst` execution (skipping
    /// leading unselected runs in O(1)), returning `None` when the RG or
    /// `limit_remaining` is exhausted.
    pub(crate) fn take_next_filter_window(&mut self) -> Option<PendingWindow> {
        if self.limit_remaining == Some(0)
            || matches!(self.state, Columns::Drained | Columns::Failed)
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
        let Columns::Open {
            pending_windows, ..
        } = &self.state
        else {
            return None;
        };
        if let Some(pending) = pending_windows.front() {
            let needs_filter = self
                .active_filters
                .as_ref()
                .is_some_and(|af| pending.next_filter_pos < af.eval_order.len());
            if !needs_filter {
                return None;
            }
            return pending
                .sel
                .selected_bounds()
                .map(|b| pending.rg_start + b.start..pending.rg_start + b.end);
        }
        let max_len = if self.output_columns == 0 {
            self.window_rows.clamp(1, PROJECTION_NONE_FILTER_WINDOW)
        } else {
            self.window_rows.max(1)
        };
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
        head: &PendingWindow,
        max_rows: usize,
        mut visit: impl FnMut(Range<usize>) -> bool,
    ) {
        let Columns::Open {
            pending_windows, ..
        } = &self.state
        else {
            return;
        };
        let filters = self
            .active_filters
            .as_ref()
            .map_or(0, |af| af.eval_order.len());
        let head_selected = head.sel.selected_count();
        let mut offset = self.offset_remaining.saturating_sub(head_selected);
        let mut limit = self
            .limit_remaining
            .unwrap_or(usize::MAX)
            .saturating_sub(head_selected.saturating_sub(self.offset_remaining));
        let mut next_start = head.rg_start + head.sel.len();
        let end = next_start.saturating_add(max_rows);
        for tail in pending_windows {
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
    pub(crate) fn push_front_pending_window(&mut self, win: PendingWindow) {
        if let Columns::Open {
            pending_windows, ..
        } = &mut self.state
        {
            pending_windows.push_front(win);
        }
    }

    /// Evaluates active filters on `win` in incremental `FilterFirst` mode,
    /// trimming leading/trailing unselected rows and splitting before any
    /// unselected gap that skips a full payload page.
    pub(crate) fn run_filter_step(
        &mut self,
        win: &mut PendingWindow,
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
        }) && let Columns::Open {
            pending_windows, ..
        } = &mut self.state
        {
            split_window(win, split_at, pending_windows);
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

    /// Materializes `OutputOnly` columns for `win`, commits offset/limit,
    /// compacts output columns once, and emits an [`IrBatch`] (pushing any
    /// overflow slice to `ready_batches`).
    pub(crate) fn materialize_window_payload(
        &mut self,
        mut win: PendingWindow,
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

        let out = if batch.row_count() > self.batch_size {
            let (head, tail) = split_batch(batch, self.batch_size)?;
            self.ready_batches.push_back((tail, window_rg_end));
            head
        } else {
            batch
        };
        let rows = out.row_count();
        self.rows_emitted += rows;
        self.total_emitted_ever += rows;
        self.emitted_rg_end = self.emitted_rg_end.max(window_rg_end);
        self.metrics.rows_emitted += rows as u64;
        Ok(Some(out))
    }

    /// Takes decoded columns and compacts them once into a native batch.
    fn emit_window(
        &self,
        win: PendingWindow,
        selection: &WindowSelection,
        skip: usize,
        take: usize,
        survivors: usize,
    ) -> Result<IrBatch> {
        let mut columns = Vec::with_capacity(self.output_columns);
        for (slot, column) in win
            .live_columns
            .into_iter()
            .zip(&*self.columns)
            .take(self.output_columns)
        {
            let column = match slot {
                LiveColumn::Materialized(col) => compact_column(col, &column.ir_type, selection)?,
                LiveColumn::Selected(col) => {
                    debug_assert_eq!(col.len(), survivors);
                    col.slice(skip, take)?
                }
                LiveColumn::Undecoded | LiveColumn::Consumed => {
                    unreachable!("output column decoded before emission")
                }
            };
            columns.push(column);
        }
        checked_batch(&self.schema, columns, take)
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
        let batch = IrBatch::new(Arc::clone(&self.schema), Vec::new(), rows)?;
        self.rows_emitted += rows;
        self.total_emitted_ever += rows;
        self.emitted_rg_end = self.emitted_rg_end.max(rg_end);
        self.metrics.rows_emitted += rows as u64;
        Ok(Some(batch))
    }

    /// Keeps the supplied bounds, preserving filter progress in any tail.
    fn trim_payload_window(&mut self, win: &mut PendingWindow, bounds: Range<usize>) {
        let end = bounds.end - bounds.start;
        if bounds.start > 0 {
            self.trim_window_leading(win, bounds.start);
        }
        if end < win.sel.len()
            && let Columns::Open {
                pending_windows, ..
            } = &mut self.state
        {
            split_window(win, end, pending_windows);
        }
    }

    /// Trims `lead` leading unselected rows off `win`, advancing readers
    /// through the same accounting as an eliminated window.
    fn trim_window_leading(&mut self, win: &mut PendingWindow, lead: usize) {
        debug_assert!(lead > 0 && lead < win.sel.len());
        if win.peeked || win.live_columns.iter().any(|c| !c.is_undecoded()) {
            self.metrics.rows_decoded += lead as u64;
        }
        if let Columns::Open { pending_skips, .. } = &mut self.state {
            for (c, slot) in win.live_columns.iter_mut().enumerate() {
                match slot {
                    LiveColumn::Materialized(_) => {
                        let LiveColumn::Materialized(arr) =
                            std::mem::replace(slot, LiveColumn::Undecoded)
                        else {
                            unreachable!()
                        };
                        let len = arr.len();
                        *slot = LiveColumn::Materialized(
                            arr.slice(lead, len - lead).expect("valid window trim"),
                        );
                    }
                    LiveColumn::Undecoded => pending_skips[c] += lead,
                    LiveColumn::Selected(_) | LiveColumn::Consumed => {}
                }
            }
        }
        win.sel = win.sel.slice(lead, win.sel.len() - lead);
        win.rg_start += lead;
        self.orig_rg_cursor += lead;
    }

    /// Avoids planning/assembling rejected rows in nested payloads. Flat
    /// payload readers already take the selection directly.
    fn trim_nested_payload_window(&mut self, win: &mut PendingWindow) {
        if win.sel.is_all()
            || self.active_filters.is_none()
            || !self.columns[..self.output_columns]
                .iter()
                .zip(&win.live_columns)
                .any(|(col, slot)| {
                    col.role == ColumnRole::OutputOnly
                        && col.nested.is_some()
                        && slot.is_undecoded()
                })
        {
            return;
        }
        let Some(bounds) = win.sel.selected_bounds() else {
            return;
        };
        // Require substantial savings per split. Index hints must not turn a
        // scattered mask into many tiny nested plans and output batches.
        // Base this on the original window cap, not on each shrinking tail.
        let min_gap = self.window_rows.div_ceil(8);
        let trackers = &self.payload_page_trackers;
        let split_at = if trackers.iter().any(|t| t.nested_min_page_rows.is_some()) {
            win.sel.find_page_skipping_gap(|gap| {
                if gap.len() < min_gap {
                    return false;
                }
                let gap = win.rg_start + gap.start..win.rg_start + gap.end;
                trackers.iter().any(|t| t.nested_page_fits(&gap))
            })
        } else {
            None
        };
        // Offsets only identify a profitable split in a gap already proven
        // empty by the predicate. Readers advance using actual decoded rows.
        let start = if bounds.start >= min_gap {
            bounds.start
        } else {
            0
        };
        let end = split_at.unwrap_or_else(|| {
            if win.sel.len() - bounds.end >= min_gap {
                bounds.end
            } else {
                win.sel.len()
            }
        });
        self.trim_payload_window(win, start..end);
    }

    /// Produces the next non-empty [`IrBatch`] (coalescing small surviving
    /// windows up to `self.batch_size`), or `Ok(None)` when the row group or
    /// `limit_remaining` is exhausted.
    pub(super) fn next_window_batch(&mut self) -> Result<Option<(IrBatch, usize)>> {
        if let Some(ready) = self.ready_batches.pop_front() {
            return Ok(Some(ready));
        }
        if matches!(self.state, Columns::Drained) || self.limit_remaining == Some(0) {
            if self.carried_proj_none_rows > 0 {
                let rows = std::mem::take(&mut self.carried_proj_none_rows);
                let rg_end = self.carried_proj_none_rg_end.max(self.orig_rg_cursor);
                let batch = IrBatch::new(Arc::clone(&self.schema), Vec::new(), rows)?;
                return Ok(Some((batch, rg_end)));
            }
            return Ok(None);
        }

        // Fast path: Projection::None without active filters emits one 0-column
        // batch for all selected rows in the row group (subject to limit).
        if self.output_columns == 0 && self.active_filters.is_none() {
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
            self.state = Columns::Drained;
            let total_rows = take + std::mem::take(&mut self.carried_proj_none_rows);
            if total_rows == 0 {
                return Ok(None);
            }
            self.metrics.rows_decoded += take as u64;
            let batch = IrBatch::new(Arc::clone(&self.schema), Vec::new(), total_rows)?;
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
                self.trim_nested_payload_window(&mut win);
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
            if accum.is_empty() && (batch.row_count() > self.batch_size / 2 || !self.dynamic) {
                if batch.row_count() > self.batch_size {
                    let (head, tail) = split_batch(batch, self.batch_size)?;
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
            if accum_rows + batch.row_count() <= self.batch_size {
                accum_rows += batch.row_count();
                accum_bytes = accum_bytes.saturating_add(batch_mem);
                accum_rg_end = window_rg_end;
                match &mut budget {
                    Some(budget) => budget.add(&batch)?,
                    None => budget = Some(IrCoalesceBudget::new(&batch)?),
                }
                accum.push(batch);
            } else {
                let need = self.batch_size - accum_rows;
                let (head, tail) = split_batch(batch, need)?;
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
            let batch = IrBatch::new(Arc::clone(&self.schema), Vec::new(), proj_none_rows)?;
            return Ok(Some((batch, accum_rg_end)));
        }

        if accum.is_empty() {
            return Ok(None);
        }
        let combined = concat_ir_batches(&self.schema, accum)?;
        Ok(Some((combined, accum_rg_end)))
    }

    /// Pops the next [`PendingWindow`] or pulls a new window from `self.cursor`
    /// (skipping leading unselected runs in O(1)).
    fn pop_or_take_window(&mut self, accum_rows: usize) -> Option<PendingWindow> {
        let Columns::Open {
            pending_skips,
            pending_windows,
            ..
        } = &mut self.state
        else {
            return None;
        };
        if let Some(win) = pending_windows.pop_front() {
            return Some(win);
        }
        // Skip leading unselected runs without allocating a bitmask.
        let lead_skip = self.cursor.take_leading_skip();
        if lead_skip > 0 {
            for s in pending_skips.iter_mut() {
                *s += lead_skip;
            }
            self.orig_rg_cursor += lead_skip;
        }
        if self.cursor.is_finished() {
            return None;
        }
        let max_len = if self.output_columns == 0 {
            self.window_rows.clamp(1, PROJECTION_NONE_FILTER_WINDOW)
        } else if !self.dynamic {
            let need = self.batch_size.saturating_sub(accum_rows).max(1);
            match self.limit_remaining {
                Some(lim) => need.min(lim.max(1)),
                None => need,
            }
        } else {
            self.window_rows.max(1)
        };
        let rg_start = self.orig_rg_cursor;
        Some(self.take_cursor_window(rg_start, max_len))
    }

    /// Takes the next window of at most `max_len` rows from `self.cursor`,
    /// starting at the row-group-local row `rg_start`, with every column
    /// undecoded and no filter run.
    pub(super) fn take_cursor_window(&mut self, rg_start: usize, max_len: usize) -> PendingWindow {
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
        PendingWindow {
            rg_start,
            sel,
            pre_filter_sel,
            live_columns: (0..self.active_columns)
                .map(|_| LiveColumn::Undecoded)
                .collect(),
            next_filter_pos: 0,
            peeked: false,
            shared_view_columns: Vec::new(),
        }
    }

    /// Splits `win` at `keep` (`0 < keep < win.sel.len()`), queuing the tail on
    /// `pending_windows`.
    pub(super) fn split_open_window(&mut self, win: &mut PendingWindow, keep: usize) {
        if let Columns::Open {
            pending_windows, ..
        } = &mut self.state
        {
            split_window(win, keep, pending_windows);
        }
    }

    /// Bounds a filtered window to the last survivor needed for OFFSET and
    /// LIMIT, before any payload fetch or decode. Keep the tail queued so a
    /// payload short read can split the retained prefix in the normal order.
    fn truncate_terminal_payload_window(&mut self, win: &mut PendingWindow) {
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
    win: &mut PendingWindow,
    keep: usize,
    pending_windows: &mut VecDeque<PendingWindow>,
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
    let mut tail_live = Vec::with_capacity(win.live_columns.len());
    for slot in &mut win.live_columns {
        match std::mem::replace(slot, LiveColumn::Undecoded) {
            LiveColumn::Materialized(col) => {
                let (head, tail) = split_column(col, keep);
                *slot = LiveColumn::Materialized(head);
                tail_live.push(LiveColumn::Materialized(tail));
            }
            LiveColumn::Selected(col) => {
                debug_assert_eq!(col.len(), head_selected + tail_sel.selected_count());
                let (head, tail) = split_column(col, head_selected);
                *slot = LiveColumn::Selected(head);
                tail_live.push(LiveColumn::Selected(tail));
            }
            LiveColumn::Undecoded => tail_live.push(LiveColumn::Undecoded),
            LiveColumn::Consumed => {
                *slot = LiveColumn::Consumed;
                tail_live.push(LiveColumn::Consumed);
            }
        }
    }
    pending_windows.push_front(PendingWindow {
        rg_start: win.rg_start + keep,
        sel: tail_sel,
        pre_filter_sel: tail_pre_filter_sel,
        live_columns: tail_live,
        next_filter_pos: win.next_filter_pos,
        peeked: win.peeked,
        shared_view_columns: win.shared_view_columns.clone(),
    });
}

pub(super) fn split_column(col: IrColumn, at: usize) -> (IrColumn, IrColumn) {
    let col = col.into_shared();
    let tail = col
        .clone_shared()
        .expect("shared column")
        .slice(at, col.len() - at)
        .expect("tail fits column");
    let head = col.slice(0, at).expect("head fits column");
    (head, tail)
}
