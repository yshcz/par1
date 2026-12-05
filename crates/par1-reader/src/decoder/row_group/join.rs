//! Speculative lookahead window joining and `FilterAndOutput` column
//! concatenation for [`RowGroupDecoder`].

use par1_format::errors::Result;
use par1_ir::IrColumn;
use par1_ir::schema::DataType as IrType;

use super::super::coalesce::{IrColumnBudget, concat_ir_columns, unique_retained_column_bytes};
use super::RowGroupDecoder;
use super::types::{
    ActiveFilters, ColumnRole, Columns, DecodeColumn, FilterBinding, LiveColumn, PendingWindow,
};
use crate::compact::{compact_column, compact_sparse_view_column};
use crate::selection::WindowSelection;

/// Accumulator for already-evaluated `FilterAndOutput` columns across joined
/// lookahead windows, tracking unique pinned view buffers and per-column
/// concatenation budgets so joined windows stay within `batch_bytes`.
struct JoinedFilterCols {
    parts: Vec<Vec<IrColumn>>,
    budgets: Vec<IrColumnBudget>,
    seen_view_bufs: Vec<(*const u8, usize)>,
    retained_bytes: usize,
}

impl JoinedFilterCols {
    fn from_first_window(
        columns: &[DecodeColumn],
        filtered_out_cols: &[usize],
        win: &mut PendingWindow,
    ) -> Result<Self> {
        let mut parts = Vec::with_capacity(filtered_out_cols.len());
        let mut budgets = Vec::with_capacity(filtered_out_cols.len());
        let mut seen_view_bufs = Vec::new();
        let mut retained_bytes = 0usize;
        for &c in filtered_out_cols {
            let slot = std::mem::replace(&mut win.live_columns[c], LiveColumn::Consumed);
            let col = extract_surviving_column(
                slot,
                &columns[c].ir_type,
                &win.sel,
                &seen_view_bufs,
                true,
            )?;
            retained_bytes = retained_bytes
                .saturating_add(unique_retained_column_bytes(&col, &mut seen_view_bufs));
            budgets.push(IrColumnBudget::new(&col)?);
            parts.push(vec![col]);
        }
        Ok(Self {
            parts,
            budgets,
            seen_view_bufs,
            retained_bytes,
        })
    }

    /// Compacts `next`'s filtered output columns and appends them if they fit
    /// within `batch_bytes` and per-column budgets; otherwise restores them
    /// onto `next.live_columns` as [`LiveColumn::Selected`] and returns `false`.
    fn try_append_window(
        &mut self,
        columns: &[DecodeColumn],
        filtered_out_cols: &[usize],
        next: &mut PendingWindow,
        batch_bytes: usize,
    ) -> Result<bool> {
        // Keep `LiveColumn::Selected` views (e.g. `PlainEvalMode::Select`
        // sharing one 1 MiB page across joined windows) zero-copy while
        // unique pinned bytes stay within 2 MiB; compact ultra-sparse
        // multi-page scans once more pages accumulate.
        let defer_selected = self.retained_bytes < (2 << 20);
        let mut next_parts = Vec::with_capacity(filtered_out_cols.len());
        let mut next_seen = self.seen_view_bufs.clone();
        let mut next_bytes = 0usize;
        for &c in filtered_out_cols {
            let slot = std::mem::replace(&mut next.live_columns[c], LiveColumn::Consumed);
            let col = extract_surviving_column(
                slot,
                &columns[c].ir_type,
                &next.sel,
                &next_seen,
                defer_selected,
            )?;
            next_bytes =
                next_bytes.saturating_add(unique_retained_column_bytes(&col, &mut next_seen));
            next_parts.push(col);
        }
        let budget_fits = self.retained_bytes.saturating_add(next_bytes) <= batch_bytes
            && self
                .budgets
                .iter()
                .zip(&next_parts)
                .all(|(b, col)| b.admits(col));
        if !budget_fits {
            for (&c, col) in filtered_out_cols.iter().zip(next_parts) {
                next.live_columns[c] = LiveColumn::Selected(col);
            }
            return Ok(false);
        }
        for ((parts, budget), col) in self.parts.iter_mut().zip(&mut self.budgets).zip(next_parts) {
            budget.add(&col)?;
            parts.push(col);
        }
        self.seen_view_bufs = next_seen;
        self.retained_bytes = self.retained_bytes.saturating_add(next_bytes);
        Ok(true)
    }

    fn finish_into_window(
        self,
        columns: &[DecodeColumn],
        filtered_out_cols: &[usize],
        win: &mut PendingWindow,
    ) -> Result<()> {
        for (&c, parts) in filtered_out_cols.iter().zip(self.parts) {
            let combined = concat_ir_columns(&columns[c].ir_type, parts)?;
            debug_assert_eq!(combined.len(), win.sel.selected_count());
            win.live_columns[c] = LiveColumn::Selected(combined);
        }
        Ok(())
    }
}

impl RowGroupDecoder {
    /// Whether the output columns of a filtered window can be deferred and
    /// read once across consecutive windows: dynamic filters are active, there
    /// is no `OFFSET`/`LIMIT` that could cut mid-span, every output column is
    /// flat, and at least one output column is [`ColumnRole::OutputOnly`] so
    /// joining amortizes undecoded output reads across windows.
    fn joins_filtered_windows(&self) -> bool {
        self.dynamic
            && self.active_filters.is_some()
            && self.output_columns > 0
            && self.offset_remaining == 0
            && self.limit_remaining.is_none()
            && self.columns[..self.output_columns]
                .iter()
                .all(|c| c.nested.is_none())
            && self.columns[..self.output_columns]
                .iter()
                .any(|c| c.role == ColumnRole::OutputOnly)
    }

    /// Projected output columns (`0..self.output_columns`) referenced by at
    /// least one active (non-skipped) filter in `af`.
    fn actively_filtered_output_columns(&self, af: &ActiveFilters) -> Vec<usize> {
        let mut cols = Vec::new();
        for cf in af.compiled.filters() {
            if af.skip_filter[cf.id()] {
                continue;
            }
            match &af.bindings[cf.id()] {
                FilterBinding::Single { col_idx, .. } => {
                    if *col_idx < self.output_columns && !cols.contains(col_idx) {
                        cols.push(*col_idx);
                    }
                }
                FilterBinding::Batch { col_indices, .. } => {
                    for &col_idx in col_indices {
                        if col_idx < self.output_columns && !cols.contains(&col_idx) {
                            cols.push(col_idx);
                        }
                    }
                }
            }
        }
        cols
    }

    /// Whether `win` has finished all filters and can participate in window
    /// joining: every non-filtered output column stands undecoded at `win`'s
    /// start, and every actively-filtered `FilterAndOutput` column has already
    /// advanced past `win` (materialized or selected when `win` has survivors,
    /// or any state when empty).
    fn filtered_window_joinable(&self, win: &PendingWindow, filtered_out_cols: &[usize]) -> bool {
        let filters = self
            .active_filters
            .as_ref()
            .map_or(usize::MAX, |af| af.eval_order.len());
        if win.next_filter_pos < filters || win.peeked || win.pre_filter_sel.is_some() {
            return false;
        }
        let has_survivors = !win.sel.is_empty();
        for (c, slot) in win.live_columns[..self.output_columns].iter().enumerate() {
            if filtered_out_cols.contains(&c) {
                if has_survivors
                    && !matches!(slot, LiveColumn::Materialized(_) | LiveColumn::Selected(_))
                {
                    return false;
                }
            } else if !slot.is_undecoded() {
                return false;
            }
        }
        true
    }

    /// Before the undecoded `OutputOnly` columns of the filtered window `win`
    /// are decoded, runs the filters on the windows right after it and joins
    /// them to `win` while survivors stay within `max_survivors` and column
    /// budgets admit them, so each `OutputOnly` column is read once over the
    /// joined span rather than once per tiny window.
    ///
    /// Already-evaluated `FilterAndOutput` columns are compacted per joined
    /// window (releasing sparse page buffers immediately) and concatenated once
    /// into [`LiveColumn::Selected`] at the end of joining, while every
    /// `OutputOnly` reader stays at `win.rg_start`. Any window that does not
    /// fit is queued on the front of `pending_windows` with its filters done.
    pub(super) fn join_following_windows(
        &mut self,
        win: &mut PendingWindow,
        max_survivors: usize,
    ) -> Result<()> {
        if !self.joins_filtered_windows() {
            return Ok(());
        }
        let all_output_only = self.columns[..self.output_columns]
            .iter()
            .all(|c| c.role == ColumnRole::OutputOnly);
        // When every output column is `OutputOnly`, joining has zero
        // `FilterAndOutput` concat cost, so keep joining up to `max_survivors`.
        // When `FilterAndOutput` columns are present, skip speculative
        // lookahead on already-dense (`> max_survivors / 2`) windows.
        if !all_output_only && win.sel.selected_count() > max_survivors / 2 {
            return Ok(());
        }
        let filtered_out_cols = if all_output_only {
            Vec::new()
        } else {
            match self.active_filters.as_ref() {
                Some(af) => self.actively_filtered_output_columns(af),
                None => return Ok(()),
            }
        };
        if !self.filtered_window_joinable(win, &filtered_out_cols) {
            return Ok(());
        }

        let mut settled_win = false;
        let mut joined_cols: Option<JoinedFilterCols> = None;

        while win.sel.selected_count() < max_survivors {
            let Columns::Open {
                pending_windows, ..
            } = &self.state
            else {
                break;
            };
            // Windows join only in row order: none queued ahead, and none
            // starting after skipped rows
            if !pending_windows.is_empty() || !self.cursor.next_row_selected() {
                break;
            }
            if !settled_win {
                self.settle_filter_columns(win);
                settled_win = true;
            }
            let rg_start = win.rg_start + win.sel.len();
            let mut next = self.take_cursor_window(rg_start, self.window_rows.max(1));
            self.run_active_filters_on_window(&mut next)?;
            let next_survivors = next.sel.selected_count();
            let basic_fits = self.filtered_window_joinable(&next, &filtered_out_cols)
                && win.sel.selected_count() + next_survivors <= max_survivors;
            let split = matches!(
                &self.state,
                Columns::Open { pending_windows, .. } if !pending_windows.is_empty()
            );
            if !basic_fits {
                if let Columns::Open {
                    pending_windows, ..
                } = &mut self.state
                {
                    pending_windows.push_front(next);
                }
                break;
            }

            if !filtered_out_cols.is_empty() {
                if joined_cols.is_none() {
                    joined_cols = Some(JoinedFilterCols::from_first_window(
                        &self.columns,
                        &filtered_out_cols,
                        win,
                    )?);
                }

                if next_survivors == 0 {
                    if let Columns::Open { pending_skips, .. } = &mut self.state {
                        let rows = next.sel.len();
                        for &c in &filtered_out_cols {
                            if next.live_columns[c].is_undecoded() {
                                pending_skips[c] += rows;
                            }
                        }
                    }
                } else {
                    let jc = joined_cols.as_mut().expect("initialized above");
                    if !jc.try_append_window(
                        &self.columns,
                        &filtered_out_cols,
                        &mut next,
                        self.batch_bytes,
                    )? {
                        if let Columns::Open {
                            pending_windows, ..
                        } = &mut self.state
                        {
                            pending_windows.push_front(next);
                        }
                        break;
                    }
                }
            }

            self.settle_filter_columns(&mut next);
            win.sel.append(&next.sel);
            if split {
                break;
            }
        }

        if let Some(jc) = joined_cols {
            jc.finish_into_window(&self.columns, &filtered_out_cols, win)?;
        }
        Ok(())
    }

    /// Marks every non-output column of `win`, whose filters are done, as
    /// consumed: dropping the arrays the filters read, and deferring the
    /// rows of `win` in `pending_skips` for a column they left unread.
    fn settle_filter_columns(&mut self, win: &mut PendingWindow) {
        let Columns::Open { pending_skips, .. } = &mut self.state else {
            return;
        };
        let rows = win.sel.len();
        for (slot, skip) in win.live_columns[self.output_columns..]
            .iter_mut()
            .zip(&mut pending_skips[self.output_columns..])
        {
            if slot.is_undecoded() {
                *skip += rows;
            }
            *slot = LiveColumn::Consumed;
        }
    }

    /// Records evaluated (pre-filter) and surviving (post-filter) payload pages
    /// for `win` once filter evaluation finishes, before `OFFSET`/`LIMIT`.
    pub(super) fn record_payload_pages_for_window(&mut self, win: &mut PendingWindow) {
        let Some(pre) = win.pre_filter_sel.take() else {
            return;
        };
        for tracker in &mut self.payload_page_trackers {
            tracker.record_evaluated(win.rg_start, &pre);
            tracker.record_surviving(win.rg_start, &win.sel);
        }
    }
}

/// Compacts a `FilterAndOutput` column slot down to the rows surviving `sel`,
/// releasing ultra-sparse newly introduced view buffers while preserving
/// zero-copy sharing across windows from the same page or dictionary buffer.
fn extract_surviving_column(
    slot: LiveColumn,
    ty: &IrType,
    sel: &WindowSelection,
    seen_view_bufs: &[(*const u8, usize)],
    defer_selected: bool,
) -> Result<IrColumn> {
    let (col, is_selected) = match slot {
        LiveColumn::Materialized(col) => (compact_column(col, ty, sel)?, false),
        LiveColumn::Selected(col) => {
            debug_assert_eq!(col.len(), sel.selected_count());
            (col, true)
        }
        LiveColumn::Undecoded | LiveColumn::Consumed => {
            unreachable!("filtered output column decoded before joining")
        }
    };
    compact_sparse_view_column(col, seen_view_bufs, 64 << 10, is_selected && defer_selected)
}
