//! Row-level selection masks ([`RowSelection`], [`RowSelector`]) representing
//! runs of selected and skipped rows within a single row group.
//!
//! Pass selections to a read plan via
//! [`RowGroupSpec::with_selection`](crate::RowGroupSpec::with_selection) and
//! [`ReadOptions::with_row_group_specs`](crate::ReadOptions::with_row_group_specs)
//! to restrict decoding to specific row ranges (for example after external
//! index lookup or page-index pruning).

mod cursor;
mod mask;
mod nullable;
mod view;
mod window;

pub(crate) use cursor::SelectionCursor;
pub(crate) use mask::{MaskSlice, MaskSliceRuns};
pub(crate) use nullable::{
    NullableChunkOp, NullableFilterOp, NullableWord, for_each_nullable_chunk,
    for_each_nullable_filter_chunk,
};
pub(crate) use view::SelectionView;
pub(crate) use window::WindowSelection;

use std::ops::Range;

use par1_ir::bitmap::BitBuilder;
use par1_ir::{BitBuf, BitSlice};

/// One run of a [`RowSelection`]: `count` rows, skipped or selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowSelector {
    /// The number of rows.
    pub count: usize,
    /// Whether the rows are skipped (`true`) or selected (`false`).
    pub skip: bool,
}

/// The rows of one row group to read, in row-group-local coordinates (row 0
/// is the row group's first row; there are no file-global selections).
///
/// It covers [`total_rows`](Self::total_rows) rows, each selected or not,
/// and is kept as runs: no run is empty, and neighboring runs differ, so
/// two selections of the same rows are equal. The binary operations accept
/// selections of different lengths: a row past the end of a selection
/// counts as not selected. A selection never covers more than `usize::MAX`
/// rows; rows past that are dropped. A selection of zero rows is
/// [`none(0)`](Self::none), which is also [`all(0)`](Self::all) and the
/// default.
///
/// # Example
///
/// ```
/// use par1_reader::RowSelection;
///
/// // Select rows 1..5 and 8..10 out of a 10-row group (6 rows selected).
/// let base = RowSelection::from_ranges(10, [1..5, 8..10]);
/// let window = RowSelection::from_ranges(10, [2..9]);
///
/// // Rows selected by both: 2..5 and 8..9 (4 rows).
/// let both = base.intersect(&window);
/// assert_eq!(both.selected_rows(), 4);
///
/// // Refine relative to `both`'s 4 selected rows: keep the 2nd and 4th (rows 3 and 8).
/// let refined = both.and_then(&RowSelection::from_ranges(4, [1..2, 3..4]));
/// assert_eq!(refined, RowSelection::from_ranges(10, [3..4, 8..9]));
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RowSelection {
    selectors: Vec<RowSelector>,
    total: usize,
    selected: usize,
}

impl RowSelection {
    /// All of `num_rows` rows.
    pub fn all(num_rows: usize) -> Self {
        let mut s = Self::default();
        s.push(num_rows, false);
        s
    }

    /// None of `num_rows` rows.
    pub fn none(num_rows: usize) -> Self {
        let mut s = Self::default();
        s.push(num_rows, true);
        s
    }

    /// The selection of these runs, in order. Empty runs are dropped and
    /// neighboring runs of the same kind are merged.
    pub fn from_selectors(selectors: Vec<RowSelector>) -> Self {
        let mut s = Self::default();
        for r in selectors {
            s.push(r.count, r.skip);
        }
        s
    }

    /// The rows of `ranges` out of `total_rows`. The ranges may come in any
    /// order and overlap; the parts past `total_rows` are dropped.
    pub fn from_ranges(total_rows: usize, ranges: impl IntoIterator<Item = Range<usize>>) -> Self {
        let ranges: Vec<Range<usize>> = ranges
            .into_iter()
            .map(|r| r.start..r.end.min(total_rows))
            .filter(|r| r.start < r.end)
            .collect();
        Self::from_ranges_vec(total_rows, ranges)
    }

    #[inline(never)]
    fn from_ranges_vec(total_rows: usize, mut ranges: Vec<Range<usize>>) -> Self {
        par1_ir::sort::sort_by(&mut ranges, |a, b| a.start < b.start);
        let mut s = Self::default();
        let mut at = 0;
        for r in ranges {
            if r.end <= at {
                continue;
            }
            let start = r.start.max(at);
            s.push(start - at, true);
            s.push(r.end - start, false);
            at = r.end;
        }
        s.push(total_rows - at, true);
        s
    }

    /// The rows set in `mask`, in its logical bit window.
    pub fn from_mask(mask: BitSlice<'_>) -> Self {
        let mut s = Self::default();
        let mut at = 0;
        for (start, end) in mask.valid_runs() {
            s.push(start - at, true);
            s.push(end - start, false);
            at = end;
        }
        s.push(mask.len() - at, true);
        s
    }

    /// The rows selected by both, over the longer of the two.
    pub fn intersect(&self, other: &Self) -> Self {
        self.combine(other, |a, b| a && b)
    }

    /// The rows selected by either, over the longer of the two.
    pub fn union(&self, other: &Self) -> Self {
        self.combine(other, |a, b| a || b)
    }

    /// The rows of `self` that `relative` selects, where `relative` counts
    /// only the rows `self` selects (its row `i` is the `i`-th selected row
    /// of `self`). The result covers the rows of `self`. Rows of `relative`
    /// past [`self.selected_rows()`](Self::selected_rows) are ignored, and
    /// selected rows of `self` past the end of `relative` are not selected.
    pub fn and_then(&self, relative: &Self) -> Self {
        let mut out = Self::default();
        let mut rel = Runs::new(&relative.selectors);
        for r in &self.selectors {
            if r.skip {
                out.push(r.count, true);
                continue;
            }
            let mut left = r.count;
            while left > 0 {
                match rel.take(left) {
                    Some((n, selected)) => {
                        out.push(n, !selected);
                        left -= n;
                    }
                    None => {
                        out.push(left, true);
                        left = 0;
                    }
                }
            }
        }
        out
    }

    /// Rows `offset..offset + len` of the selection, as a selection that
    /// starts at row 0; cut short at the end of the selection.
    pub fn slice(&self, offset: usize, len: usize) -> Self {
        let mut out = Self::default();
        let mut runs = Runs::new(&self.selectors);
        let mut skip = offset;
        while skip > 0 {
            match runs.take(skip) {
                Some((n, _)) => skip -= n,
                None => return out,
            }
        }
        let mut left = len;
        while left > 0 {
            match runs.take(left) {
                Some((n, selected)) => {
                    out.push(n, !selected);
                    left -= n;
                }
                None => break,
            }
        }
        out
    }

    /// The number of rows selected.
    pub fn selected_rows(&self) -> usize {
        self.selected
    }

    /// The number of rows covered, selected or not.
    pub fn total_rows(&self) -> usize {
        self.total
    }

    /// Whether every row covered is selected (true of a zero-row selection).
    pub fn selects_all(&self) -> bool {
        self.selected == self.total
    }

    /// Whether no row is selected (true of a zero-row selection).
    pub fn selects_none(&self) -> bool {
        self.selected == 0
    }

    /// The runs of the selection, in row order: none is empty, and
    /// neighboring runs differ.
    pub fn selectors(&self) -> impl ExactSizeIterator<Item = RowSelector> + '_ {
        self.selectors.iter().copied()
    }

    /// Packs one bit per row covered, set where selected.
    pub fn to_mask(&self) -> BitBuf {
        let mut builder = BitBuilder::new(self.total);
        for run in &self.selectors {
            builder.append_n(run.count, !run.skip);
        }
        builder.finish_bit_buf()
    }

    /// Keeps at most `take_selected` selected rows after skipping the first
    /// `skip_selected` selected rows, preserving [`Self::total_rows`] in
    /// row-group-local coordinates (dropped selected rows become skipped runs).
    pub(crate) fn slice_selected(&self, skip_selected: usize, take_selected: usize) -> Self {
        if take_selected == 0 || skip_selected >= self.selected {
            return Self::none(self.total);
        }
        if skip_selected == 0 && take_selected >= self.selected {
            return self.clone();
        }
        let mut out = Self::default();
        let mut skip_left = skip_selected;
        let mut take_left = take_selected;
        for r in &self.selectors {
            if r.skip {
                out.push(r.count, true);
                continue;
            }
            let mut rem = r.count;
            if skip_left > 0 {
                let s = rem.min(skip_left);
                out.push(s, true);
                skip_left -= s;
                rem -= s;
            }
            if rem > 0 && take_left > 0 {
                let t = rem.min(take_left);
                out.push(t, false);
                take_left -= t;
                rem -= t;
            }
            if rem > 0 {
                out.push(rem, true);
            }
        }
        out
    }

    /// Maps page row ranges `(first_row_index, row_count)` and a parallel
    /// `keep` mask into a normalized `RowSelection` of length `total_rows`.
    ///
    /// Runs in O(pages) without sorting when `page_ranges` are ordered and
    /// non-overlapping (the standard `OffsetIndex` layout), and falls back to
    /// [`Self::from_ranges`] for unsorted or overlapping inputs.
    pub(crate) fn from_page_mask(
        total_rows: usize,
        page_ranges: &[(usize, usize)],
        keep: &[bool],
    ) -> Self {
        debug_assert_eq!(page_ranges.len(), keep.len());
        let mut out = Self::default();
        let mut at = 0usize;
        for (&(first, count), &kept) in page_ranges.iter().zip(keep) {
            if !kept || count == 0 || first >= total_rows {
                continue;
            }
            let end = first.saturating_add(count).min(total_rows);
            if first < at {
                // Out-of-order or overlapping pages: normalize via `from_ranges`.
                return Self::from_ranges(
                    total_rows,
                    page_ranges
                        .iter()
                        .zip(keep)
                        .filter(|&(_, &k)| k)
                        .map(|(&(f, c), _)| f..f.saturating_add(c)),
                );
            }
            out.push(first - at, true);
            out.push(end - first, false);
            at = end;
        }
        out.push(total_rows - at, true);
        out
    }

    /// Appends `count` rows, merged into the last run if of the same kind.
    fn push(&mut self, count: usize, skip: bool) {
        let count = count.min(usize::MAX - self.total);
        if count == 0 {
            return;
        }
        self.total += count;
        if !skip {
            self.selected += count;
        }
        match self.selectors.last_mut() {
            Some(last) if last.skip == skip => last.count += count,
            _ => self.selectors.push(RowSelector { count, skip }),
        }
    }

    /// Row by row `f(self, other)`, over the longer of the two.
    fn combine(&self, other: &Self, f: impl Fn(bool, bool) -> bool) -> Self {
        let mut out = Self::default();
        let mut a = Runs::new(&self.selectors);
        let mut b = Runs::new(&other.selectors);
        loop {
            let n = match (a.peek(), b.peek()) {
                (None, None) => break,
                (Some(n), None) | (None, Some(n)) => n,
                (Some(x), Some(y)) => x.min(y),
            };
            let x = a.take(n).is_some_and(|(_, selected)| selected);
            let y = b.take(n).is_some_and(|(_, selected)| selected);
            out.push(n, !f(x, y));
        }
        out
    }
}

/// A cursor over runs that takes rows from them in any amounts.
#[derive(Debug, Clone)]
struct Runs<'a> {
    rest: &'a [RowSelector],
    /// The rows of `rest[0]` taken already.
    taken: usize,
}

impl<'a> Runs<'a> {
    fn new(selectors: &'a [RowSelector]) -> Self {
        Self {
            rest: selectors,
            taken: 0,
        }
    }

    /// The rows left in the current run.
    fn peek(&self) -> Option<usize> {
        self.rest.first().map(|r| r.count - self.taken)
    }

    /// Takes up to `max` (> 0) rows from the current run: how many, and
    /// whether they are selected. `None` at the end.
    fn take(&mut self, max: usize) -> Option<(usize, bool)> {
        let r = *self.rest.first()?;
        let n = (r.count - self.taken).min(max);
        self.taken += n;
        if self.taken == r.count {
            self.rest = &self.rest[1..];
            self.taken = 0;
        }
        Some((n, !r.skip))
    }
}

#[cfg(test)]
mod tests;
