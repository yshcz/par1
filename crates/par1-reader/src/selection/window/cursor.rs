//! Owned forward streaming cursor ([`OwnedSelectionCursor`]) advancing over a
//! [`RowSelection`] in row-group-local windows.

use std::ops::Range;

use super::super::{RowSelection, RowSelector};
use super::{WindowSelection, set_bit_range};

/// Owned, `Send + 'static` forward streaming cursor advancing over a
/// [`RowSelection`] in row-group-local windows.
#[derive(Debug, Clone)]
pub(crate) struct OwnedSelectionCursor {
    selectors: Vec<RowSelector>,
    run_idx: usize,
    taken: usize,
    total_rows: usize,
    total_selected: usize,
    orig_row_cursor: usize,
    selected_ordinal: usize,
}

impl OwnedSelectionCursor {
    /// Creates a cursor positioned at row 0 of `selection`.
    pub(crate) fn new(selection: RowSelection) -> Self {
        Self {
            total_rows: selection.total,
            total_selected: selection.selected,
            selectors: selection.selectors,
            run_idx: 0,
            taken: 0,
            orig_row_cursor: 0,
            selected_ordinal: 0,
        }
    }

    /// Number of row-group-local rows remaining to be consumed.
    #[inline]
    pub(crate) fn remaining_rows(&self) -> usize {
        self.total_rows - self.orig_row_cursor
    }

    /// Number of selected rows remaining to be consumed.
    #[inline]
    pub(crate) fn remaining_selected(&self) -> usize {
        self.total_selected - self.selected_ordinal
    }

    /// Whether all rows of the underlying [`RowSelection`] have been consumed.
    #[inline]
    pub(crate) fn is_finished(&self) -> bool {
        self.orig_row_cursor == self.total_rows
    }

    /// Whether all remaining selected rows form a single contiguous run
    /// starting immediately at `orig_row_cursor` (followed only by skips, if
    /// any).
    #[inline]
    pub(crate) fn is_remaining_contiguous(&self) -> bool {
        self.selectors.iter().skip(self.run_idx + 1).all(|r| r.skip)
    }

    /// Whether the next row is selected, so that a window taken now starts
    /// right here, with no leading skip.
    #[inline]
    pub(crate) fn next_row_selected(&self) -> bool {
        self.selectors
            .get(self.run_idx)
            .is_some_and(|run| !run.skip && run.count > self.taken)
    }

    /// Marks the entire remaining selection as consumed in O(1) without
    /// allocating a bitmask.
    #[inline]
    pub(crate) fn finish(&mut self) {
        self.run_idx = self.selectors.len();
        self.taken = 0;
        self.orig_row_cursor = self.total_rows;
        self.selected_ordinal = self.total_selected;
    }

    /// Consumes up to `max_len` row-group-local rows and returns them as a
    /// [`WindowSelection`], advancing `orig_row_cursor` and `selected_ordinal`.
    pub(crate) fn take_window(&mut self, max_len: usize) -> WindowSelection {
        let len = max_len.min(self.remaining_rows());
        if len == 0 {
            return WindowSelection::None(0);
        }
        // Fast path: the entire window lies inside a single uniform run.
        if let Some(run) = self.selectors.get(self.run_idx) {
            let avail = run.count - self.taken;
            if avail >= len {
                let selected = !run.skip;
                self.taken += len;
                if self.taken == run.count {
                    self.run_idx += 1;
                    self.taken = 0;
                }
                self.orig_row_cursor += len;
                return if selected {
                    self.selected_ordinal += len;
                    WindowSelection::All(len)
                } else {
                    WindowSelection::None(len)
                };
            }
        }

        let mut words = vec![0u64; len.div_ceil(64)];
        let mut pos = 0usize;
        let mut selected = 0usize;
        while pos < len {
            let run = self.selectors[self.run_idx];
            let n = (run.count - self.taken).min(len - pos);
            self.taken += n;
            if self.taken == run.count {
                self.run_idx += 1;
                self.taken = 0;
            }
            if !run.skip {
                set_bit_range(&mut words, pos, n);
                selected += n;
            }
            pos += n;
        }
        self.orig_row_cursor += len;
        self.selected_ordinal += selected;
        WindowSelection::from_words(words, len, selected)
    }

    /// Consumes up to `max_len` row-group-local rows, stopping before any
    /// internal skipped run `gap_start..gap_end` for which `stop_at_skip`
    /// returns `true` (provided at least one row precedes that skip run).
    pub(crate) fn take_window_stopping_at(
        &mut self,
        max_len: usize,
        mut stop_at_skip: impl FnMut(Range<usize>) -> bool,
    ) -> WindowSelection {
        let mut cap = max_len.min(self.remaining_rows());
        if cap == 0 {
            return WindowSelection::None(0);
        }
        let mut idx = self.run_idx;
        let mut taken = self.taken;
        let mut pos = 0usize;
        while pos < cap
            && let Some(run) = self.selectors.get(idx)
        {
            let avail = run.count - taken;
            let rg_run_start = self.orig_row_cursor + pos;
            if run.skip && pos > 0 && stop_at_skip(rg_run_start..rg_run_start + avail) {
                cap = pos;
                break;
            }
            pos = pos.saturating_add(avail).min(cap);
            idx += 1;
            taken = 0;
        }
        self.take_window(cap)
    }

    /// Peeks the row-group-local bounding span of the next selected window of
    /// at most `max_len` rows without mutating cursor state, skipping leading
    /// unselected runs and stopping before any internal skipped run where
    /// `stop_at_skip` returns `true`.
    pub(crate) fn peek_next_selected_range(
        &self,
        max_len: usize,
        mut stop_at_skip: impl FnMut(Range<usize>) -> bool,
    ) -> Option<Range<usize>> {
        if max_len == 0 || self.is_finished() {
            return None;
        }
        let mut idx = self.run_idx;
        let mut taken = self.taken;
        let mut rg_pos = self.orig_row_cursor;

        // Skip leading unselected runs without mutating `self`.
        while let Some(run) = self.selectors.get(idx) {
            if !run.skip {
                break;
            }
            rg_pos += run.count - taken;
            idx += 1;
            taken = 0;
        }
        if idx >= self.selectors.len() {
            return None;
        }

        let start = rg_pos;
        let mut last_selected_end = start;
        let mut pos = 0usize;
        while pos < max_len
            && let Some(run) = self.selectors.get(idx)
        {
            let avail = run.count - taken;
            let rg_run_start = start + pos;
            if run.skip && pos > 0 && stop_at_skip(rg_run_start..rg_run_start + avail) {
                break;
            }
            let take = avail.min(max_len - pos);
            if !run.skip && take > 0 {
                last_selected_end = rg_run_start + take;
            }
            pos += take;
            idx += 1;
            taken = 0;
        }
        (last_selected_end > start).then_some(start..last_selected_end)
    }

    /// Advances the cursor past any leading skipped runs without allocating a
    /// bitmask, returning the number of skipped rows.
    pub(crate) fn take_leading_skip(&mut self) -> usize {
        let mut skipped = 0usize;
        while let Some(run) = self.selectors.get(self.run_idx) {
            if !run.skip {
                break;
            }
            let n = run.count - self.taken;
            self.run_idx += 1;
            self.taken = 0;
            self.orig_row_cursor += n;
            skipped += n;
        }
        skipped
    }

    /// Returns the row-group-local bounding span `[first_selected..last_selected_end)`
    /// of all selected rows in `selection`, or `0..0` if none are selected.
    pub(crate) fn selected_bounds(selection: &RowSelection) -> Range<usize> {
        let mut pos = 0usize;
        let mut start: Option<usize> = None;
        let mut end = 0usize;
        for sel in selection.selectors() {
            if !sel.skip && sel.count > 0 {
                if start.is_none() {
                    start = Some(pos);
                }
                end = pos + sel.count;
            }
            pos += sel.count;
        }
        start.map_or(0..0, |s| s..end)
    }
}
