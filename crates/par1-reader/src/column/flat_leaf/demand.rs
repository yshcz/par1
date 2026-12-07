//! Page-local input pruning summary ([`PageDemand`]) shared across selective
//! decoding and PLAIN predicate evaluation.

use super::super::bytes::ViewRetentionBudget;
use super::super::value::ViewPackMode;
use super::decide_view_pack_mode;
use crate::selection::{MaskSlice, MaskSliceRuns};

/// Page-local selection mask for a slice of `span` rows within a data page.
#[derive(Clone, Copy)]
pub(super) enum PageMask<'a> {
    /// Every row in `0..span` is selected.
    All,
    /// Zero rows in `0..span` are selected.
    Empty,
    /// Non-empty, non-full slice; when `dead_tail > 0` (only possible when
    /// `is_page_tail` is true), `active` is truncated to `0..active_rows`
    /// (`active_rows + dead_tail == span`).
    Narrowed {
        active: MaskSlice<'a>,
        dead_tail: usize,
    },
    /// Clustered non-empty slice with popcount intentionally deferred so
    /// clustered non-view scans avoid `subslice` popcount overhead.
    Clustered { full: MaskSlice<'a>, offset: usize },
}

/// Concrete input-pruning summary computed once per page slice.
#[derive(Clone, Copy)]
pub(super) struct PageDemand<'a> {
    pub(super) span: usize,
    /// True iff `span == page_rows_left` (this window reaches the end of the page).
    pub(super) is_page_tail: bool,
    pub(super) mask: PageMask<'a>,
}

impl<'a> PageDemand<'a> {
    /// Summarizes the selection demand for `offset..offset + span` within a
    /// page slice.
    ///
    /// Preserves the `any_in` fast path without eager popcount when
    /// `clustered && !need_selected_count`.
    #[inline]
    pub(super) fn for_window(
        sel: Option<MaskSlice<'a>>,
        offset: usize,
        span: usize,
        is_page_tail: bool,
        clustered: bool,
        need_selected_count: bool,
    ) -> Self {
        let mask = match sel {
            None => PageMask::All,
            Some(full) if clustered && !need_selected_count => {
                if !full.any_in(offset, span) {
                    PageMask::Empty
                } else {
                    PageMask::Clustered { full, offset }
                }
            }
            Some(full) => {
                let sub = full.subslice(offset, span);
                if sub.is_empty() {
                    PageMask::Empty
                } else if sub.selected() == span {
                    PageMask::All
                } else if is_page_tail {
                    let active_rows = sub.last_selected_row().expect("non-empty") + 1;
                    let dead_tail = span - active_rows;
                    let active = if dead_tail > 0 {
                        sub.truncate_unselected_tail(active_rows)
                    } else {
                        sub
                    };
                    PageMask::Narrowed { active, dead_tail }
                } else {
                    PageMask::Narrowed {
                        active: sub,
                        dead_tail: 0,
                    }
                }
            }
        };
        Self {
            span,
            is_page_tail,
            mask,
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        matches!(self.mask, PageMask::Empty)
    }

    /// Trailing unselected rows at the end of a page slice that need not be
    /// decoded or decompressed (guaranteed `0` unless `self.is_page_tail`).
    #[inline]
    pub(super) fn dead_tail(&self) -> usize {
        match self.mask {
            PageMask::Narrowed { dead_tail, .. } => dead_tail,
            _ => 0,
        }
    }

    /// Rows in `0..active_rows` that precede any truncated dead tail.
    #[inline]
    pub(super) fn active_rows(&self) -> usize {
        self.span - self.dead_tail()
    }

    /// Index (`0..span`) of the last selected row in this page slice, if any.
    #[inline]
    pub(super) fn last_selected_row(&self) -> Option<usize> {
        match self.mask {
            PageMask::Empty => None,
            PageMask::All => self.span.checked_sub(1),
            PageMask::Narrowed { active, dead_tail } => {
                if dead_tail > 0 {
                    Some(active.len() - 1)
                } else {
                    active.last_selected_row()
                }
            }
            PageMask::Clustered { full, offset } => full.last_selected_in(offset, self.span),
        }
    }

    /// Number of selected rows in this page slice, or `None` when popcount was
    /// intentionally deferred for a clustered non-view scan.
    #[inline]
    pub(super) fn selected_count(&self) -> Option<usize> {
        match self.mask {
            PageMask::Empty => Some(0),
            PageMask::All => Some(self.span),
            PageMask::Narrowed { active, .. } => Some(active.selected()),
            PageMask::Clustered { .. } => None,
        }
    }

    /// Chooses the byte-view packing mode for this page slice under the
    /// column's current batch retention `budget`.
    #[inline]
    pub(super) fn view_pack_mode(
        &self,
        compact_views: bool,
        total_rows: usize,
        shared_zero_copy: bool,
        page_bytes: usize,
        budget: ViewRetentionBudget,
    ) -> ViewPackMode {
        if !compact_views {
            return ViewPackMode::Default;
        }
        let selected = match self.mask {
            PageMask::Empty => return ViewPackMode::DirectPack,
            PageMask::All => self.span,
            PageMask::Narrowed { active, .. } => active.selected(),
            PageMask::Clustered { full, offset } => full.subslice(offset, self.span).selected(),
        };
        decide_view_pack_mode(
            true,
            selected,
            self.span,
            total_rows,
            shared_zero_copy,
            page_bytes,
            budget,
        )
    }

    /// Iterator over clustered selected runs in `0..active_span` (`None` for
    /// `All` or `Empty`).
    #[inline]
    pub(super) fn clustered_runs(&self, active_span: usize) -> Option<MaskSliceRuns<'a>> {
        match self.mask {
            PageMask::Narrowed { active, .. } => Some(active.iter_runs()),
            PageMask::Clustered { full, offset } => Some(full.runs_in(offset, active_span)),
            PageMask::All | PageMask::Empty => None,
        }
    }
}
