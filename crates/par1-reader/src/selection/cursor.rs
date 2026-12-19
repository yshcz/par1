//! Owned forward streaming cursor ([`SelectionCursor`]) advancing over a
//! [`RowSelection`] in row-group-local windows without expanding bitmaps to
//! run-length selectors.

use std::ops::Range;
use std::sync::Arc;

use par1_ir::BitBuf;
use par1_ir::bit::{BitChunks, low_bits, read_bits64_at};

#[cfg(test)]
use super::bitmap_all_set;
use super::window::{WindowSelection, set_bit_range};
use super::{RowSelection, SelectionRepr};

/// Backing representation owned by [`SelectionCursor`].
#[derive(Debug, Clone)]
enum CursorRepr {
    All,
    None,
    Range(Range<usize>),
    /// Invariant: `idx` is the smallest index with `rows[idx].end > orig_row_cursor`,
    /// or `rows.len()` when no selected range remains past `orig_row_cursor`.
    Ranges {
        rows: Arc<[Range<usize>]>,
        idx: usize,
    },
    Bitmap(BitBuf),
    Released,
}

/// Owned, `Send + 'static` forward streaming cursor advancing over a
/// [`RowSelection`] in row-group-local windows.
#[derive(Debug, Clone)]
pub(crate) struct SelectionCursor {
    repr: CursorRepr,
    total_rows: usize,
    total_selected: usize,
    orig_row_cursor: usize,
    selected_ordinal: usize,
}

impl SelectionCursor {
    /// Creates a cursor positioned at row 0 of `selection`.
    pub(crate) fn new(selection: RowSelection) -> Self {
        let total_rows = selection.total_rows();
        let total_selected = selection.selected_rows();
        let repr = match selection.into_repr() {
            SelectionRepr::All(_) => CursorRepr::All,
            SelectionRepr::None(_) => CursorRepr::None,
            SelectionRepr::Range { rows, .. } => CursorRepr::Range(rows),
            SelectionRepr::Ranges { rows, .. } => CursorRepr::Ranges { rows, idx: 0 },
            SelectionRepr::Bitmap(buf) => {
                if total_selected == 0 {
                    CursorRepr::None
                } else if total_selected == total_rows {
                    CursorRepr::All
                } else {
                    CursorRepr::Bitmap(buf)
                }
            }
        };
        Self {
            repr,
            total_rows,
            total_selected,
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
    #[cfg(test)]
    #[inline]
    pub(crate) fn is_remaining_contiguous(&self) -> bool {
        let rem_sel = self.remaining_selected();
        if rem_sel == 0 {
            return true;
        }
        match &self.repr {
            CursorRepr::All => true,
            CursorRepr::None | CursorRepr::Released => false,
            CursorRepr::Range(r) => r.start <= self.orig_row_cursor,
            CursorRepr::Ranges { rows, idx } => {
                *idx + 1 == rows.len() && rows[*idx].start <= self.orig_row_cursor
            }
            CursorRepr::Bitmap(buf) => {
                bitmap_all_set(buf, self.orig_row_cursor..self.orig_row_cursor + rem_sel)
            }
        }
    }

    /// Whether the next row is selected, so that a window taken now starts
    /// right here, with no leading skip.
    #[inline]
    pub(crate) fn next_row_selected(&self) -> bool {
        if self.orig_row_cursor >= self.total_rows {
            return false;
        }
        match &self.repr {
            CursorRepr::All => true,
            CursorRepr::None | CursorRepr::Released => false,
            CursorRepr::Range(r) => r.contains(&self.orig_row_cursor),
            CursorRepr::Ranges { rows, idx } => rows
                .get(*idx)
                .is_some_and(|r| r.start <= self.orig_row_cursor && self.orig_row_cursor < r.end),
            CursorRepr::Bitmap(buf) => buf.is_valid(self.orig_row_cursor),
        }
    }

    /// Marks the entire remaining selection as consumed in O(1) without
    /// allocating a bitmask and releases any heap-backed selection storage.
    #[inline]
    pub(crate) fn finish(&mut self) {
        self.repr = CursorRepr::Released;
        self.orig_row_cursor = self.total_rows;
        self.selected_ordinal = self.total_selected;
    }

    /// Releases any heap-backed selection storage (`Ranges` / `Bitmap`) once
    /// this cursor will no longer be stepped (for example when transitioning
    /// to `Drained` or `Failed`), while preserving `is_finished()` and
    /// remaining-row counters.
    #[inline]
    pub(crate) fn release_storage(&mut self) {
        self.repr = CursorRepr::Released;
    }

    /// Whether this cursor currently retains heap-backed selection storage
    /// (`Ranges` or `Bitmap`), for unit tests verifying storage release.
    #[cfg(test)]
    #[inline]
    pub(crate) fn retains_storage(&self) -> bool {
        matches!(self.repr, CursorRepr::Ranges { .. } | CursorRepr::Bitmap(_))
    }

    /// Consumes up to `max_len` row-group-local rows and returns them as a
    /// [`WindowSelection`], advancing `orig_row_cursor` and `selected_ordinal`.
    pub(crate) fn take_window(&mut self, max_len: usize) -> WindowSelection {
        let len = max_len.min(self.remaining_rows());
        if len == 0 {
            return WindowSelection::None(0);
        }
        let win_start = self.orig_row_cursor;
        let win_end = win_start + len;
        match &mut self.repr {
            CursorRepr::All => {
                self.orig_row_cursor = win_end;
                self.selected_ordinal += len;
                WindowSelection::All(len)
            }
            CursorRepr::None | CursorRepr::Released => {
                self.orig_row_cursor = win_end;
                WindowSelection::None(len)
            }
            CursorRepr::Range(r) => {
                let s = r.start.max(win_start);
                let e = r.end.min(win_end);
                self.orig_row_cursor = win_end;
                if s >= e {
                    WindowSelection::None(len)
                } else if s == win_start && e == win_end {
                    self.selected_ordinal += len;
                    WindowSelection::All(len)
                } else {
                    let sel = e - s;
                    let mut words = vec![0u64; len.div_ceil(64)];
                    set_bit_range(&mut words, s - win_start, sel);
                    self.selected_ordinal += sel;
                    WindowSelection::from_words(words, len, sel)
                }
            }
            CursorRepr::Ranges { rows, idx } => {
                while rows.get(*idx).is_some_and(|r| r.end <= win_start) {
                    *idx += 1;
                }
                let Some(first) = rows.get(*idx) else {
                    self.orig_row_cursor = win_end;
                    return WindowSelection::None(len);
                };
                if first.start >= win_end {
                    self.orig_row_cursor = win_end;
                    return WindowSelection::None(len);
                }
                if first.start <= win_start && first.end >= win_end {
                    if first.end == win_end {
                        *idx += 1;
                    }
                    self.orig_row_cursor = win_end;
                    self.selected_ordinal += len;
                    return WindowSelection::All(len);
                }

                let mut words = vec![0u64; len.div_ceil(64)];
                let mut selected = 0usize;
                while let Some(r) = rows.get(*idx) {
                    if r.start >= win_end {
                        break;
                    }
                    let s = r.start.max(win_start);
                    let e = r.end.min(win_end);
                    if s < e {
                        let n = e - s;
                        set_bit_range(&mut words, s - win_start, n);
                        selected += n;
                    }
                    if r.end <= win_end {
                        *idx += 1;
                    } else {
                        break;
                    }
                }
                self.orig_row_cursor = win_end;
                self.selected_ordinal += selected;
                WindowSelection::from_words(words, len, selected)
            }
            CursorRepr::Bitmap(buf) => {
                let slice = buf
                    .mask()
                    .window(win_start, len)
                    .expect("cursor window within bitmap bounds");
                let win = WindowSelection::from_mask(slice);
                self.orig_row_cursor = win_end;
                self.selected_ordinal += win.selected_count();
                win
            }
        }
    }

    /// Consumes up to `max_len` row-group-local rows, stopping before any
    /// internal skipped run `gap_start..gap_end` of length at least
    /// `min_gap_len` for which `stop_at_skip` returns `true` (provided at
    /// least one row precedes that skip run).
    pub(crate) fn take_window_stopping_at(
        &mut self,
        max_len: usize,
        min_gap_len: usize,
        mut stop_at_skip: impl FnMut(Range<usize>) -> bool,
    ) -> WindowSelection {
        let mut cap = max_len.min(self.remaining_rows());
        if cap == 0 {
            return WindowSelection::None(0);
        }
        let min_gap = min_gap_len.max(1);
        let start = self.orig_row_cursor;
        let win_end = start + cap;
        match &self.repr {
            CursorRepr::All | CursorRepr::None | CursorRepr::Released => {}
            CursorRepr::Range(r) => {
                if r.end > start
                    && r.end < win_end
                    && r.end < self.total_rows
                    && self.total_rows - r.end >= min_gap
                    && stop_at_skip(r.end..self.total_rows)
                {
                    cap = r.end - start;
                }
            }
            CursorRepr::Ranges { rows, idx } => {
                let mut i = *idx;
                while let Some(r) = rows.get(i) {
                    if r.start >= win_end {
                        break;
                    }
                    let gap_start = r.end;
                    if gap_start <= start {
                        i += 1;
                        continue;
                    }
                    if gap_start >= win_end {
                        break;
                    }
                    let gap_end = rows.get(i + 1).map_or(self.total_rows, |next| next.start);
                    if gap_start < gap_end
                        && gap_end - gap_start >= min_gap
                        && stop_at_skip(gap_start..gap_end)
                    {
                        cap = gap_start - start;
                        break;
                    }
                    i += 1;
                }
            }
            CursorRepr::Bitmap(buf) => {
                cap = find_bitmap_stop(buf, start, cap, min_gap, &mut stop_at_skip);
            }
        }
        self.take_window(cap)
    }

    /// Peeks the row-group-local bounding span of the next selected window of
    /// at most `max_len` rows without mutating cursor state, skipping leading
    /// unselected runs and stopping before any internal skipped run of length
    /// at least `min_gap_len` where `stop_at_skip` returns `true`.
    pub(crate) fn peek_next_selected_range(
        &self,
        max_len: usize,
        min_gap_len: usize,
        mut stop_at_skip: impl FnMut(Range<usize>) -> bool,
    ) -> Option<Range<usize>> {
        if max_len == 0 || self.is_finished() {
            return None;
        }
        let min_gap = min_gap_len.max(1);
        match &self.repr {
            CursorRepr::None | CursorRepr::Released => None,
            CursorRepr::All => {
                let start = self.orig_row_cursor;
                let end = start.saturating_add(max_len).min(self.total_rows);
                (end > start).then_some(start..end)
            }
            CursorRepr::Range(r) => {
                if self.orig_row_cursor >= r.end {
                    return None;
                }
                let start = self.orig_row_cursor.max(r.start);
                let end = r.end.min(start.saturating_add(max_len));
                (end > start).then_some(start..end)
            }
            CursorRepr::Ranges { rows, idx } => {
                let mut i = *idx;
                while rows.get(i).is_some_and(|r| r.end <= self.orig_row_cursor) {
                    i += 1;
                }
                let first = rows.get(i)?;
                let start = self.orig_row_cursor.max(first.start);
                let limit = start.saturating_add(max_len).min(self.total_rows);
                let mut last_end = first.end.min(limit);
                let mut j = i;
                while rows[j].end < limit {
                    let Some(next) = rows.get(j + 1) else {
                        break;
                    };
                    let gap_start = rows[j].end;
                    let gap_end = next.start;
                    if gap_start < gap_end
                        && gap_end - gap_start >= min_gap
                        && stop_at_skip(gap_start..gap_end)
                    {
                        break;
                    }
                    j += 1;
                    if next.start >= limit {
                        break;
                    }
                    last_end = next.end.min(limit);
                }
                (last_end > start).then_some(start..last_end)
            }
            CursorRepr::Bitmap(buf) => {
                let start = find_next_set(buf, self.orig_row_cursor, self.total_rows)?;
                let cap = max_len.min(self.total_rows - start);
                let eff_cap = find_bitmap_stop(buf, start, cap, min_gap, &mut stop_at_skip);
                let last_end = find_last_set_end(buf, start, start + eff_cap)?;
                (last_end > start).then_some(start..last_end)
            }
        }
    }

    /// Advances the cursor past any leading skipped runs without allocating a
    /// bitmask, returning the number of skipped rows.
    pub(crate) fn take_leading_skip(&mut self) -> usize {
        if self.orig_row_cursor >= self.total_rows {
            return 0;
        }
        let start = self.orig_row_cursor;
        match &mut self.repr {
            CursorRepr::All | CursorRepr::Released => 0,
            CursorRepr::None => {
                self.orig_row_cursor = self.total_rows;
                self.total_rows - start
            }
            CursorRepr::Range(r) => {
                let target = if start < r.start {
                    r.start
                } else if start >= r.end {
                    self.total_rows
                } else {
                    start
                };
                self.orig_row_cursor = target;
                target - start
            }
            CursorRepr::Ranges { rows, idx } => {
                while rows.get(*idx).is_some_and(|r| r.end <= start) {
                    *idx += 1;
                }
                let target = match rows.get(*idx) {
                    Some(r) if start < r.start => r.start,
                    Some(_) => start,
                    None => self.total_rows,
                };
                self.orig_row_cursor = target;
                target - start
            }
            CursorRepr::Bitmap(buf) => {
                let target = find_next_set(buf, start, self.total_rows).unwrap_or(self.total_rows);
                self.orig_row_cursor = target;
                target - start
            }
        }
    }

    /// Returns the row-group-local bounding span `[first_selected..last_selected_end)`
    /// of all selected rows in `selection`, or `0..0` if none are selected.
    #[cfg(test)]
    pub(crate) fn selected_bounds(selection: &RowSelection) -> Range<usize> {
        match selection.repr() {
            SelectionRepr::None(_) => 0..0,
            SelectionRepr::All(len) => 0..*len,
            SelectionRepr::Range { rows, .. } => rows.clone(),
            SelectionRepr::Ranges { rows, .. } => rows[0].start..rows[rows.len() - 1].end,
            SelectionRepr::Bitmap(buf) => {
                let len = buf.len();
                if let Some(count) = buf.known_set_count() {
                    if count == 0 {
                        return 0..0;
                    }
                    if count == len {
                        return 0..len;
                    }
                }
                let Some(first) = find_next_set(buf, 0, len) else {
                    return 0..0;
                };
                let last_end = find_last_set_end(buf, first, len)
                    .expect("non-empty bitmap has a last set bit");
                first..last_end
            }
        }
    }
}

/// Returns the lowest set bit index in `start..end`, or `None` if all bits in
/// that range are `0`.
fn find_next_set(buf: &BitBuf, start: usize, end: usize) -> Option<usize> {
    if start >= end {
        return None;
    }
    let chunks = BitChunks::new(buf.bits().as_bytes(), buf.offset() + start, end - start);
    let mut pos = start;
    for (word, width) in chunks.iter_sized() {
        if word != 0 {
            return Some(pos + word.trailing_zeros() as usize);
        }
        pos += width;
    }
    None
}

/// Returns `last_set + 1` for the highest set bit in `start..end`, or `None` if
/// all bits in that range are `0`.
fn find_last_set_end(buf: &BitBuf, start: usize, end: usize) -> Option<usize> {
    if start >= end {
        return None;
    }
    let bytes = buf.bits().as_bytes();
    let off = buf.offset();
    let len = end - start;
    let mut pos = end;
    let rem = len % 64;
    if rem > 0 {
        pos -= rem;
        let w = read_bits64_at(bytes, off + pos, rem);
        if w != 0 {
            return Some(pos + (64 - w.leading_zeros() as usize));
        }
    }
    while pos > start {
        pos -= 64;
        let w = read_bits64_at(bytes, off + pos, 64);
        if w != 0 {
            return Some(pos + (64 - w.leading_zeros() as usize));
        }
    }
    None
}

/// Finds the earliest internal maximal zero-run `gap_start..gap_end` with
/// `start < gap_start < start + cap` and `gap_end - gap_start >= min_gap_len`
/// where `stop_at_skip` returns `true`, returning `gap_start - start` or `cap`.
fn find_bitmap_stop(
    buf: &BitBuf,
    start: usize,
    cap: usize,
    min_gap_len: usize,
    stop_at_skip: &mut impl FnMut(Range<usize>) -> bool,
) -> usize {
    let win_end = start + cap;
    // Skip any leading zero run starting at `start` (pos == 0 is not an internal skip).
    let Some(first_one) = find_next_set(buf, start, win_end) else {
        return cap;
    };
    let total_rows = buf.len();
    let chunks = BitChunks::new(
        buf.bits().as_bytes(),
        buf.offset() + first_one,
        win_end - first_one,
    );
    let mut word_pos = first_one;
    let mut zero_run_start: Option<usize> = None;

    if min_gap_len >= 63 {
        // Any zero run bounded by two set bits inside one 64-bit word has
        // length <= 62 < min_gap_len, so only cross-word and boundary-adjacent
        // zero runs can qualify.
        for (word, width) in chunks.iter_sized() {
            if word == 0 {
                if zero_run_start.is_none() {
                    zero_run_start = Some(word_pos);
                }
            } else {
                let lead_zeros = word.trailing_zeros() as usize;
                let gs = zero_run_start.take().unwrap_or(word_pos);
                let ge = word_pos + lead_zeros;
                if gs < ge && ge - gs >= min_gap_len && stop_at_skip(gs..ge) {
                    return gs - start;
                }
                let hi = 63 - word.leading_zeros() as usize;
                if hi + 1 < width {
                    zero_run_start = Some(word_pos + hi + 1);
                }
            }
            word_pos += width;
        }
    } else {
        for (word, width) in chunks.iter_sized() {
            if word == 0 {
                if zero_run_start.is_none() {
                    zero_run_start = Some(word_pos);
                }
            } else if word == low_bits(width as u32) {
                if let Some(gs) = zero_run_start.take() {
                    let ge = word_pos;
                    if ge - gs >= min_gap_len && stop_at_skip(gs..ge) {
                        return gs - start;
                    }
                }
            } else {
                let mut bit = 0usize;
                while bit < width {
                    let rem_bits = width - bit;
                    let shifted = word >> bit;
                    if (shifted & 1) == 0 {
                        let run = (shifted.trailing_zeros() as usize).min(rem_bits);
                        let gs = zero_run_start.take().unwrap_or(word_pos + bit);
                        bit += run;
                        if bit < width {
                            let ge = word_pos + bit;
                            if ge - gs >= min_gap_len && stop_at_skip(gs..ge) {
                                return gs - start;
                            }
                        } else {
                            zero_run_start = Some(gs);
                        }
                    } else {
                        if let Some(gs) = zero_run_start.take() {
                            let ge = word_pos + bit;
                            if ge - gs >= min_gap_len && stop_at_skip(gs..ge) {
                                return gs - start;
                            }
                        }
                        let ones = (shifted.trailing_ones() as usize).min(rem_bits);
                        bit += ones;
                    }
                }
            }
            word_pos += width;
        }
    }

    if let Some(gs) = zero_run_start {
        let ge = find_next_set(buf, win_end, total_rows).unwrap_or(total_rows);
        if ge - gs >= min_gap_len && stop_at_skip(gs..ge) {
            return gs - start;
        }
    }
    cap
}
