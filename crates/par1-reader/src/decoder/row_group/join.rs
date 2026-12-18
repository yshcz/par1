//! Speculative lookahead window joining and `FilterAndOutput` column
//! concatenation for [`RowGroupDecoder`](super::RowGroupDecoder).

use std::borrow::Cow;

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::{AllocId, BufPool};
use par1_ir::column::DictId;
use par1_ir::schema::IrType;
use par1_ir::{IrColumn, IrData};

use super::types::{BoundColumn, FilterBinding, FilterChain, RowBudget, RowWindow, WindowColumn};
use super::{RowGroupState, RowGroupStepper};
use crate::selection::WindowSelection;
use crate::transform::gather::{GatherOffset, dict_key_max};
use crate::transform::{
    compact_column, compact_sparse_view_column, concat_ir_columns, unique_retained_column_bytes,
};

/// Accumulator for already-evaluated filter-and-output columns across joined
/// lookahead windows, tracking unique pinned view buffers and per-column
/// concatenation budgets so joined windows stay within `batch_bytes`.
struct JoinedFilterCols {
    parts: Vec<Vec<IrColumn>>,
    budgets: Vec<IrColumnBudget>,
    seen_view_bufs: Vec<(AllocId, usize, usize)>,
    retained_bytes: usize,
}

impl JoinedFilterCols {
    fn from_first_window(
        columns: &[BoundColumn],
        filtered_out_cols: &[usize],
        win: &mut RowWindow,
    ) -> Result<Self> {
        let mut parts = Vec::with_capacity(filtered_out_cols.len());
        let mut budgets = Vec::with_capacity(filtered_out_cols.len());
        let mut seen_view_bufs = Vec::new();
        let mut retained_bytes = 0usize;
        for &c in filtered_out_cols {
            let win_col = std::mem::replace(&mut win.columns[c], WindowColumn::Consumed);
            let col = extract_surviving_column(
                win_col,
                &columns[c].ir_type,
                &win.sel,
                &seen_view_bufs,
                true,
            )?;
            retained_bytes = retained_bytes
                .saturating_add(unique_retained_column_bytes(&col, &mut seen_view_bufs));
            budgets.push(IrColumnBudget::new(&col, &columns[c].ir_type)?);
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
    /// onto `next.columns` as [`WindowColumn::Selected`] and returns `false`.
    fn try_append_window(
        &mut self,
        columns: &[BoundColumn],
        filtered_out_cols: &[usize],
        next: &mut RowWindow,
        batch_bytes: usize,
    ) -> Result<bool> {
        // Keep `WindowColumn::Selected` views (e.g. `FilterMode::Select`
        // sharing one 1 MiB page across joined windows) zero-copy while
        // unique pinned bytes stay within 2 MiB; compact ultra-sparse
        // multi-page scans once more pages accumulate.
        let defer_selected = self.retained_bytes < (2 << 20);
        let mut next_parts = Vec::with_capacity(filtered_out_cols.len());
        let mut next_seen = self.seen_view_bufs.clone();
        let mut next_bytes = 0usize;
        for &c in filtered_out_cols {
            let win_col = std::mem::replace(&mut next.columns[c], WindowColumn::Consumed);
            let col = extract_surviving_column(
                win_col,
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
                .zip(filtered_out_cols)
                .all(|((b, col), &c)| b.admits(col, &columns[c].ir_type));
        if !budget_fits {
            for (&c, col) in filtered_out_cols.iter().zip(next_parts) {
                next.columns[c] = WindowColumn::Selected { col, rel_pos: None };
            }
            return Ok(false);
        }
        for (((parts, budget), col), &c) in self
            .parts
            .iter_mut()
            .zip(&mut self.budgets)
            .zip(next_parts)
            .zip(filtered_out_cols)
        {
            budget.add(&col, &columns[c].ir_type)?;
            parts.push(col);
        }
        self.seen_view_bufs = next_seen;
        self.retained_bytes = self.retained_bytes.saturating_add(next_bytes);
        Ok(true)
    }

    fn finish_into_window(
        self,
        columns: &[BoundColumn],
        filtered_out_cols: &[usize],
        win: &mut RowWindow,
    ) -> Result<()> {
        for (&c, parts) in filtered_out_cols.iter().zip(self.parts) {
            let combined = concat_ir_columns(&columns[c].ir_type, parts)?;
            debug_assert_eq!(combined.len(), win.sel.selected_count());
            win.columns[c] = WindowColumn::Selected {
                col: combined,
                rel_pos: None,
            };
        }
        Ok(())
    }
}

impl RowGroupState {
    /// Projected output columns (`0..self.output_columns`) referenced by at
    /// least one active (non-skipped) filter in `chain`.
    fn actively_filtered_output_columns(&self, chain: &FilterChain) -> Vec<usize> {
        let mut cols = Vec::new();
        for prog in chain.plan.filters() {
            if chain.skip_filter[prog.id()] {
                continue;
            }
            match &chain.bindings[prog.id()] {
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
    fn filtered_window_joinable(&self, win: &RowWindow, filtered_out_cols: &[usize]) -> bool {
        if !win.filters_done() || win.peeked || win.pre_filter_sel.is_some() {
            return false;
        }
        let has_survivors = !win.sel.is_empty();
        for (c, win_col) in win.columns[..self.output_columns].iter().enumerate() {
            if filtered_out_cols.contains(&c) {
                if has_survivors
                    && !matches!(
                        win_col,
                        WindowColumn::Dense(_) | WindowColumn::Selected { .. }
                    )
                {
                    return false;
                }
            } else if !win_col.is_undecoded() {
                return false;
            }
        }
        true
    }

    /// Marks every non-output column of `win`, whose filters are done, as
    /// consumed: dropping the columns the filters read, and deferring the
    /// rows of `win` in `pending_skips` for a column they left unread.
    fn settle_filter_columns(&mut self, win: &mut RowWindow) {
        let Some(open) = self.stage.as_open_mut() else {
            return;
        };
        let rows = win.sel.len();
        for (win_col, cursor) in win.columns[self.output_columns..]
            .iter_mut()
            .zip(&mut open.columns[self.output_columns..])
        {
            if win_col.is_undecoded() {
                cursor.pending_skips += rows;
            }
            *win_col = WindowColumn::Consumed;
        }
    }

    /// Records candidate (pre-filter) and surviving (post-filter) payload pages
    /// for `win` once filter evaluation finishes, before `OFFSET`/`LIMIT`.
    pub(super) fn record_payload_pages_for_window(&mut self, win: &mut RowWindow) {
        let Some(pre) = win.pre_filter_sel.take() else {
            return;
        };
        for tracker in &mut self.payload_page_trackers {
            tracker.record_candidates(win.rg_start, &pre);
            tracker.record_surviving(win.rg_start, &win.sel);
        }
    }
}

impl RowGroupStepper {
    /// Whether the output columns of a filtered window can be deferred and
    /// read once across consecutive windows: dynamic filters are active, there
    /// is no `OFFSET`/`LIMIT` that could cut mid-span, every output column is
    /// either flat or an output-only nested column (which decodes selectively
    /// over the joined selection), and at least one output column is
    /// output-only so joining amortizes undecoded output reads across windows.
    fn joins_filtered_windows(&self, budget: RowBudget) -> bool {
        self.is_dynamic()
            && self.state.output_columns > 0
            && budget.offset == 0
            && budget.limit.is_none()
            && self.state.columns[..self.state.output_columns]
                .iter()
                .all(|c| c.nested.is_none() || c.usage.is_output_only())
            && self.state.columns[..self.state.output_columns]
                .iter()
                .any(|c| c.usage.is_output_only())
    }

    /// Before the undecoded output-only columns of the filtered window `win`
    /// are decoded, runs the filters on the windows right after it and joins
    /// them to `win` while survivors stay within `max_survivors` and column
    /// budgets admit them, so each output-only column is read once over the
    /// joined span rather than once per tiny window.
    ///
    /// Already-evaluated filter-and-output columns are compacted per joined
    /// window (releasing sparse page buffers immediately) and concatenated once
    /// into [`WindowColumn::Selected`] at the end of joining, while every
    /// output-only decoder stays at `win.rg_start`. Any window that does not
    /// fit is queued on the front of `pending_windows` with its filters done.
    pub(super) fn join_following_windows(
        &mut self,
        win: &mut RowWindow,
        budget: RowBudget,
        max_survivors: usize,
        mut pool: Option<&mut BufPool>,
    ) -> Result<()> {
        if !self.joins_filtered_windows(budget) {
            return Ok(());
        }
        let all_output_only = self.state.columns[..self.state.output_columns]
            .iter()
            .all(|c| c.usage.is_output_only());
        // When every output column is output-only, joining has zero
        // filter-and-output concat cost, so keep joining up to `max_survivors`.
        // When filter-and-output columns are present, skip speculative
        // lookahead on already-dense (`> max_survivors / 2`) windows.
        if !all_output_only && win.sel.selected_count() > max_survivors / 2 {
            return Ok(());
        }
        let filtered_out_cols = if all_output_only {
            Vec::new()
        } else {
            match self.filters.as_ref() {
                Some(filters) => self.state.actively_filtered_output_columns(&filters.chain),
                None => return Ok(()),
            }
        };
        if !self.state.filtered_window_joinable(win, &filtered_out_cols) {
            return Ok(());
        }

        let mut settled_win = false;
        let mut joined_cols: Option<JoinedFilterCols> = None;

        while win.sel.selected_count() < max_survivors {
            let Some(open) = self.state.stage.as_open() else {
                break;
            };
            // Windows join only in row order: none queued ahead, and none
            // starting after skipped rows
            if !open.pending_windows.is_empty() || !self.state.cursor.next_row_selected() {
                break;
            }
            let rg_start = win.rg_start + win.sel.len();
            let max_len = self.cap_window_len(self.state.window_rows.max(1));
            let mut next = self.take_cursor_window(rg_start, max_len);
            if !settled_win {
                self.state.settle_filter_columns(win);
                settled_win = true;
            }
            self.run_active_filters_on_window(&mut next, pool.as_deref_mut())?;
            let next_survivors = next.sel.selected_count();
            let basic_fits = self
                .state
                .filtered_window_joinable(&next, &filtered_out_cols)
                && win.sel.selected_count() + next_survivors <= max_survivors;
            let split = self
                .state
                .stage
                .as_open()
                .is_some_and(|open| !open.pending_windows.is_empty());
            if !basic_fits {
                if let Some(open) = self.state.stage.as_open_mut() {
                    open.pending_windows.push_front(next);
                }
                break;
            }

            if !filtered_out_cols.is_empty() {
                if joined_cols.is_none() {
                    joined_cols = Some(JoinedFilterCols::from_first_window(
                        &self.state.columns,
                        &filtered_out_cols,
                        win,
                    )?);
                }

                if next_survivors == 0 {
                    if let Some(open) = self.state.stage.as_open_mut() {
                        let rows = next.sel.len();
                        for &c in &filtered_out_cols {
                            if next.columns[c].is_undecoded() {
                                open.columns[c].pending_skips += rows;
                            }
                        }
                    }
                } else {
                    let jc = joined_cols.as_mut().expect("initialized above");
                    if !jc.try_append_window(
                        &self.state.columns,
                        &filtered_out_cols,
                        &mut next,
                        self.state.batch_bytes,
                    )? {
                        if let Some(open) = self.state.stage.as_open_mut() {
                            open.pending_windows.push_front(next);
                        }
                        break;
                    }
                }
            }

            self.state.settle_filter_columns(&mut next);
            win.sel.append(&next.sel);
            if split {
                break;
            }
        }

        if let Some(jc) = joined_cols {
            jc.finish_into_window(&self.state.columns, &filtered_out_cols, win)?;
        }
        Ok(())
    }
}

/// Compacts a filter-and-output column down to the rows surviving `sel`,
/// releasing ultra-sparse newly introduced view buffers while preserving
/// zero-copy sharing across windows from the same page or dictionary buffer.
fn extract_surviving_column(
    win_col: WindowColumn,
    ty: &IrType,
    sel: &WindowSelection,
    seen_view_bufs: &[(AllocId, usize, usize)],
    defer_selected: bool,
) -> Result<IrColumn> {
    let (col, is_selected) = match win_col {
        WindowColumn::Dense(col) => (compact_column(col, ty, sel)?, false),
        WindowColumn::Selected { col, rel_pos } => {
            debug_assert_eq!(
                rel_pos.as_ref().map_or(col.len(), Vec::len),
                sel.selected_count()
            );
            (WindowColumn::materialize_selected(col, ty, rel_pos)?, true)
        }
        WindowColumn::Undecoded | WindowColumn::Consumed => {
            unreachable!("filtered output column decoded before joining")
        }
    };
    compact_sparse_view_column(col, seen_view_bufs, 64 << 10, is_selected && defer_selected)
}

#[cold]
#[inline(never)]
fn invalid_ir_concat() -> ParquetError {
    ParquetError::invalid_input("column layout or range does not match native concatenation")
}

/// Running representability bounds for concatenating one native column across
/// windows (e.g. 32-bit offset limits and dictionary key capacities).
pub(super) struct IrColumnBudget(IrBudget);

impl IrColumnBudget {
    pub(super) fn new(first: &IrColumn, ty: &IrType) -> Result<Self> {
        Ok(Self(IrBudget::new(first, 0, first.len(), ty)?))
    }

    pub(super) fn admits(&self, next: &IrColumn, ty: &IrType) -> bool {
        self.0.admits(next, 0, next.len(), ty).unwrap_or(false)
    }

    pub(super) fn add(&mut self, next: &IrColumn, ty: &IrType) -> Result<()> {
        self.0.add(next, 0, next.len(), ty)
    }
}

struct IrBudget {
    total: usize,
    max: usize,
    dictionary: Option<(DictId, bool, bool)>,
    children: Vec<Self>,
}

struct IrCharge {
    used: usize,
    max: usize,
    dictionary: Option<(DictId, bool)>,
}

type ChildWindow<'a> = (&'a IrColumn, usize, usize, Cow<'a, IrType>);

fn measure_column<'a>(
    col: &'a IrColumn,
    start: usize,
    len: usize,
    ty: &'a IrType,
) -> Result<(IrCharge, Vec<ChildWindow<'a>>)> {
    let end = start.checked_add(len).ok_or_else(invalid_ir_concat)?;
    if end > col.len() {
        return Err(invalid_ir_concat());
    }
    let mut charge = IrCharge {
        used: 0,
        max: usize::MAX,
        dictionary: None,
    };
    let mut children = Vec::new();
    match (col.data(), ty) {
        (IrData::Binary(leaf), _) => {
            let offs = leaf.offsets().as_slice();
            charge.used = (offs[end] - offs[start]) as usize;
            charge.max = i32::max_usize();
        }
        (IrData::Utf8(leaf), _) => {
            let offs = leaf.offsets().as_slice();
            charge.used = (offs[end] - offs[start]) as usize;
            charge.max = i32::max_usize();
        }
        (IrData::LargeBinary(leaf), _) => {
            let offs = leaf.offsets().as_slice();
            charge.used = (offs[end] - offs[start]) as usize;
            charge.max = i64::max_usize();
        }
        (IrData::LargeUtf8(leaf), _) => {
            let offs = leaf.offsets().as_slice();
            charge.used = (offs[end] - offs[start]) as usize;
            charge.max = i64::max_usize();
        }
        (IrData::List { offsets, child }, IrType::List(f)) => {
            let offs = offsets.as_slice();
            let cstart = offs[start] as usize;
            let child_len = offs[end] as usize - cstart;
            charge.used = child_len;
            charge.max = i32::max_usize();
            children.push((
                child.as_ref(),
                cstart,
                child_len,
                Cow::Borrowed(f.data_type()),
            ));
        }
        (IrData::List { offsets, child }, IrType::Map(map)) => {
            let offs = offsets.as_slice();
            let cstart = offs[start] as usize;
            let child_len = offs[end] as usize - cstart;
            charge.used = child_len;
            charge.max = i32::max_usize();
            children.push((
                child.as_ref(),
                cstart,
                child_len,
                Cow::Owned(map.entries_field().data_type().clone()),
            ));
        }
        (IrData::LargeList { offsets, child }, IrType::LargeList(f)) => {
            let offs = offsets.as_slice();
            let cstart = offs[start] as usize;
            let child_len = offs[end] as usize - cstart;
            charge.used = child_len;
            charge.max = i64::max_usize();
            children.push((
                child.as_ref(),
                cstart,
                child_len,
                Cow::Borrowed(f.data_type()),
            ));
        }
        (IrData::ListView { child, .. }, IrType::ListView(f)) => {
            let child_len = if len == 0 { 0 } else { child.len() };
            charge.used = child_len;
            charge.max = i32::max_usize();
            children.push((child.as_ref(), 0, child_len, Cow::Borrowed(f.data_type())));
        }
        (IrData::LargeListView { child, .. }, IrType::LargeListView(f)) => {
            let child_len = if len == 0 { 0 } else { child.len() };
            charge.used = child_len;
            charge.max = i64::max_usize();
            children.push((child.as_ref(), 0, child_len, Cow::Borrowed(f.data_type())));
        }
        (IrData::FixedSizeList { size, child, .. }, IrType::FixedSizeList(f, _)) => {
            let s = *size as usize;
            children.push((
                child.as_ref(),
                (col.offset() + start) * s,
                len * s,
                Cow::Borrowed(f.data_type()),
            ));
        }
        (IrData::Struct { fields: cols, .. }, IrType::Struct(fields))
            if cols.len() == fields.len() =>
        {
            children.reserve(cols.len());
            let cstart = col.offset() + start;
            for (c, f) in cols.iter().zip(fields.iter()) {
                children.push((c, cstart, len, Cow::Borrowed(f.data_type())));
            }
        }
        (IrData::Dict(dict), IrType::Dict { value, ordered, .. }) => {
            let max = dict_key_max(dict.key_type())
                .checked_add(1)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(usize::MAX);
            charge.used = dict.values().len();
            charge.max = max;
            charge.dictionary = Some((dict.values().id(), *ordered));
            children.push((
                dict.values().values(),
                0,
                dict.values().len(),
                Cow::Borrowed(value.as_ref()),
            ));
        }
        (
            IrData::List { .. }
            | IrData::LargeList { .. }
            | IrData::ListView { .. }
            | IrData::LargeListView { .. }
            | IrData::FixedSizeList { .. }
            | IrData::Struct { .. }
            | IrData::Dict(_),
            _,
        ) => return Err(invalid_ir_concat()),
        _ => {}
    }
    Ok((charge, children))
}

impl IrBudget {
    fn new(col: &IrColumn, start: usize, len: usize, ty: &IrType) -> Result<Self> {
        let (charge, children) = measure_column(col, start, len, ty)?;
        Ok(Self {
            total: charge.used,
            max: charge.max,
            dictionary: charge.dictionary.map(|(id, ordered)| (id, true, ordered)),
            children: children
                .into_iter()
                .map(|(c, s, l, t)| Self::new(c, s, l, &t))
                .collect::<Result<_>>()?,
        })
    }

    fn admits(&self, col: &IrColumn, start: usize, len: usize, ty: &IrType) -> Result<bool> {
        let (charge, children) = measure_column(col, start, len, ty)?;
        if let (Some((first, shared, ordered)), Some((next, next_ordered))) =
            (self.dictionary, charge.dictionary)
        {
            if shared && first == next && ordered == next_ordered {
                return Ok(true);
            }
            if ordered || next_ordered {
                return Ok(false);
            }
        }
        if self
            .total
            .checked_add(charge.used)
            .is_none_or(|total| total > self.max)
        {
            return Ok(false);
        }
        if children.len() != self.children.len() {
            return Ok(false);
        }
        for (budget, (c, s, l, t)) in self.children.iter().zip(children) {
            if !budget.admits(c, s, l, &t)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn add(&mut self, col: &IrColumn, start: usize, len: usize, ty: &IrType) -> Result<()> {
        let (charge, children) = measure_column(col, start, len, ty)?;
        self.total = self.total.saturating_add(charge.used);
        if let Some((first, shared, _)) = &mut self.dictionary {
            *shared &= charge.dictionary.is_some_and(|(id, _)| id == *first);
        }
        if children.len() != self.children.len() {
            return Err(invalid_ir_concat());
        }
        for (budget, (c, s, l, t)) in self.children.iter_mut().zip(children) {
            budget.add(c, s, l, &t)?;
        }
        Ok(())
    }
}
