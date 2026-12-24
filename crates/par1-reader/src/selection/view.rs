//! Borrows the selected rows of a window without copying its mask.
//!
//! [`SelectionView`] represents an empty or fully selected window by its
//! length alone. For a mixed window, callers can walk runs or individual
//! positions using the original indices within the window.

use std::ops::Range;

use super::mask::{MaskSlice, MaskSliceRuns, tail_mask};

/// Contiguous range or single selected index yielded by
/// [`SelectionView::for_each_selected_chunk`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SelectedIndexChunk {
    Range(Range<usize>),
    Index(usize),
}

/// Canonical zero-allocation borrowed view over a row (or level) selection.
///
/// Constructors normalize degenerate inputs:
/// - `len == 0` and `selected == 0` yield [`Self::Empty`], so [`Self::All`]
///   always holds a strictly positive row count (`n > 0`).
/// - `selected == len` with `len > 0` yields [`Self::All`].
/// - [`Self::Mask`] always satisfies `0 < mask.selected() < mask.len()`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SelectionView<'a> {
    /// Zero rows selected out of `len`.
    Empty(usize),
    /// Every row selected out of `len` (`len > 0`).
    All(usize),
    /// Strictly mixed selection (`0 < mask.selected() < mask.len()`).
    Mask(MaskSlice<'a>),
}

impl<'a> SelectionView<'a> {
    /// Returns a normalized all-selected view, mapping length `0` to
    /// [`Self::Empty`]`(0)`.
    #[inline]
    pub(crate) const fn all(len: usize) -> Self {
        if len == 0 {
            Self::Empty(0)
        } else {
            Self::All(len)
        }
    }

    /// Normalizes a [`MaskSlice`] into [`Self::Empty`], [`Self::All`], or
    /// [`Self::Mask`].
    #[inline]
    pub(crate) const fn from_mask_slice(mask: MaskSlice<'a>) -> Self {
        if mask.selected == 0 {
            Self::Empty(mask.len)
        } else if mask.selected == mask.len {
            Self::All(mask.len)
        } else {
            Self::Mask(mask)
        }
    }

    /// Total number of rows covered by this view.
    #[inline]
    pub(crate) const fn len(self) -> usize {
        match self {
            Self::Empty(n) | Self::All(n) => n,
            Self::Mask(mask) => mask.len,
        }
    }

    /// Number of selected rows in this view.
    #[inline]
    pub(crate) const fn selected_count(self) -> usize {
        match self {
            Self::Empty(_) => 0,
            Self::All(n) => n,
            Self::Mask(mask) => mask.selected,
        }
    }

    /// Returns a normalized zero-allocation sub-view covering
    /// `offset..offset + len` (clamped to `self.len()`).
    #[inline]
    pub(crate) fn subslice(self, offset: usize, len: usize) -> Self {
        let total = self.len();
        let start = offset.min(total);
        let actual_len = len.min(total - start);
        if actual_len == 0 {
            return Self::Empty(0);
        }
        match self {
            Self::Empty(_) => Self::Empty(actual_len),
            Self::All(_) => Self::All(actual_len),
            Self::Mask(mask) => Self::from_mask_slice(mask.subslice(start, actual_len)),
        }
    }

    /// Average length of maximal contiguous selected runs (`0.0` when empty).
    #[inline]
    pub(crate) fn avg_run_len(self) -> f64 {
        match self {
            Self::Empty(_) => 0.0,
            Self::All(n) => n as f64,
            Self::Mask(mask) => mask.avg_run_len(),
        }
    }

    /// Tight `[first_selected, last_selected + 1)` bounds in view-local
    /// coordinates, or `None` when empty.
    #[inline]
    pub(crate) fn selected_bounds(self) -> Option<Range<usize>> {
        match self {
            Self::Empty(_) => None,
            Self::All(n) => (n > 0).then_some(0..n),
            Self::Mask(mask) => mask.selected_bounds(),
        }
    }

    /// Visits selected view-local indices in ascending order without exposing
    /// [`MaskSlice`]'s packed word layout, yielding dense ranges for
    /// [`Self::All`] and aligned all-ones 64-bit words and single indices for
    /// sparse set bits.
    #[inline]
    pub(crate) fn for_each_selected_chunk(self, mut visit: impl FnMut(SelectedIndexChunk)) {
        match self {
            Self::Empty(_) => {}
            Self::All(n) => {
                if n > 0 {
                    visit(SelectedIndexChunk::Range(0..n));
                }
            }
            Self::Mask(mask) => {
                if mask.selected == 0 {
                    return;
                }
                if mask.bit_offset.is_multiple_of(64) {
                    let base_word = mask.bit_offset / 64;
                    let first_w = mask.first_set / 64;
                    let last_w = mask.last_set / 64;
                    for (rel_w, &word) in mask.words[base_word + first_w..=base_word + last_w]
                        .iter()
                        .enumerate()
                    {
                        let word_base = (first_w + rel_w) * 64;
                        let mut w = word;
                        if word_base + 64 > mask.len {
                            w &= tail_mask(mask.len - word_base);
                        }
                        if w == 0 {
                            continue;
                        }
                        if w == u64::MAX {
                            visit(SelectedIndexChunk::Range(word_base..word_base + 64));
                        } else {
                            while w != 0 {
                                let bit = w.trailing_zeros() as usize;
                                visit(SelectedIndexChunk::Index(word_base + bit));
                                w &= w - 1;
                            }
                        }
                    }
                } else {
                    let mut pos = mask.first_set;
                    let end = mask.last_set + 1;
                    while pos < end {
                        let (mut w, width) = mask.word_at(pos);
                        if w == 0 {
                            pos += width;
                            continue;
                        }
                        if width == 64 && w == u64::MAX {
                            visit(SelectedIndexChunk::Range(pos..pos + 64));
                        } else {
                            while w != 0 {
                                let bit = w.trailing_zeros() as usize;
                                visit(SelectedIndexChunk::Index(pos + bit));
                                w &= w - 1;
                            }
                        }
                        pos += width;
                    }
                }
            }
        }
    }

    /// Iterates maximal contiguous selected runs in view-local coordinates.
    #[inline]
    pub(crate) fn iter_runs(self) -> SelectionRuns<'a> {
        match self {
            Self::Empty(_) => SelectionRuns::Empty,
            Self::All(n) => SelectionRuns::Single(Some(0..n)),
            Self::Mask(mask) => SelectionRuns::Mask(mask.iter_runs()),
        }
    }

    /// Iterates maximal contiguous selected runs within the first `rows`
    /// positions without counting bits in the prefix.
    #[inline]
    pub(crate) fn iter_runs_in_prefix(self, rows: usize) -> SelectionRuns<'a> {
        if rows == 0 {
            return SelectionRuns::Empty;
        }
        match self {
            Self::Empty(_) => SelectionRuns::Empty,
            Self::All(n) => SelectionRuns::Single(Some(0..n.min(rows))),
            Self::Mask(mask) => SelectionRuns::Mask(mask.runs_in(0, rows)),
        }
    }
}

/// Iterator over maximal contiguous selected runs (`Range<usize>`) of a
/// [`SelectionView`] or [`super::WindowSelection`].
#[derive(Debug, Clone)]
pub(crate) enum SelectionRuns<'a> {
    Empty,
    Single(Option<Range<usize>>),
    Mask(MaskSliceRuns<'a>),
}

impl Iterator for SelectionRuns<'_> {
    type Item = Range<usize>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::Single(range) => range.take(),
            Self::Mask(runs) => runs.next(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_view_normalization_runs_and_avg_run_len() {
        use super::super::WindowSelection;

        assert!(matches!(SelectionView::all(0), SelectionView::Empty(0)));
        assert!(matches!(SelectionView::all(5), SelectionView::All(5)));
        assert!(matches!(
            WindowSelection::All(0).as_view(),
            SelectionView::Empty(0)
        ));

        let words = [0b111_10110_11111u64, u64::MAX];
        let zero = MaskSlice::from_words(&words, 0);
        assert!(matches!(
            SelectionView::from_mask_slice(zero),
            SelectionView::Empty(0)
        ));

        // Bits 5..10 are `10110` (indices 1, 2, 4 set -> runs 1..3 and 4..5).
        let sub = MaskSlice::from_words(&words, 64).subslice(5, 5);
        assert_eq!(sub.avg_run_len(), 1.5);
        let mut runs = sub.iter_runs();
        assert_eq!(runs.next(), Some(1..3));
        assert_eq!(runs.next(), Some(4..5));
        assert_eq!(runs.next(), None);
        assert_eq!(runs.next(), None);

        // Bits 0..5 are all set; normalizing must yield `All(5)`.
        let all_sub = MaskSlice::from_words(&words, 64).subslice(0, 5);
        assert!(matches!(
            SelectionView::from_mask_slice(all_sub),
            SelectionView::All(5)
        ));
        assert!(matches!(
            SelectionView::from_mask_slice(MaskSlice::from_words(&[0u64], 5)),
            SelectionView::Empty(5)
        ));
        assert_eq!(SelectionView::all(4).iter_runs_in_prefix(0).next(), None);
        assert_eq!(
            SelectionView::all(4)
                .iter_runs_in_prefix(2)
                .collect::<Vec<_>>(),
            vec![0..2]
        );
        let sliced = WindowSelection::All(130).slice_selected(3, 70);
        assert_eq!(sliced.iter_runs().collect::<Vec<_>>(), vec![3..73]);
    }

    #[test]
    fn for_each_selected_chunk_and_selected_bounds_match_model_across_offsets() {
        let mut words = [0u64; 5];
        // Populate word 0 sparse, word 1 all-ones, word 2 zero, word 3 mixed, word 4 all-ones.
        words[0] = (1u64 << 0) | (1u64 << 5) | (1u64 << 63);
        words[1] = u64::MAX;
        words[2] = 0;
        words[3] = (1u64 << 0) | (1u64 << 31) | (1u64 << 62);
        words[4] = u64::MAX;
        let full = MaskSlice::from_words(&words, 320);

        assert_eq!(SelectionView::Empty(10).selected_bounds(), None);
        assert_eq!(SelectionView::All(7).selected_bounds(), Some(0..7));

        for bit_off in [0usize, 1, 17, 63, 64, 65, 128, 191] {
            for len in [0usize, 1, 7, 63, 64, 65, 130, 195] {
                if bit_off + len > 320 {
                    continue;
                }
                let sub = full.subslice(bit_off, len);
                let view = SelectionView::from_mask_slice(sub);
                let want: Vec<usize> = (0..len).filter(|&i| sub.bit(i)).collect();
                let want_bounds = want
                    .first()
                    .zip(want.last())
                    .map(|(&first, &last)| first..last + 1);
                assert_eq!(
                    view.selected_bounds(),
                    want_bounds,
                    "bounds bit_off={bit_off} len={len}"
                );

                let mut got = Vec::new();
                view.for_each_selected_chunk(|chunk| match chunk {
                    SelectedIndexChunk::Range(r) => got.extend(r),
                    SelectedIndexChunk::Index(i) => got.push(i),
                });
                assert_eq!(got, want, "chunks bit_off={bit_off} len={len}");
            }
        }
    }
}
