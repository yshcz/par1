//! Page-local selection classification ([`PageExtent`] / [`ExtentMask`]) and
//! byte-view buffer ownership ([`BufMode`]) shared by flat and nested leaves.

use crate::page::PageBuffer;
use crate::selection::{MaskSlice, MaskSliceRuns, SelectionView};
#[cfg(test)]
pub(crate) use crate::transform::retention::MAX_BATCH_PINNED_WASTE_BYTES;
pub(crate) use crate::transform::retention::{
    ViewRetentionBudget, ViewRetentionPolicy, estimate_pinned_bytes,
};

#[cfg(test)]
pub(crate) use par1_ir::values::MAX_VIEW_BUF_INDEX;
pub(crate) use par1_ir::values::{MAX_VIEW_OFFSET, checked_view_offset};

/// How byte-view decoders own long (`> 12B`) string bytes for the current
/// data page slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum BufMode {
    /// Reference `page.buffer()` directly; if `finish_selected_ir` runs later,
    /// `compact_sparse_buffers` decides whether to pin or pack it.
    #[default]
    Auto,
    /// Page-lifetime zero-copy mode: pin `page.buffer()` directly and mark its
    /// slot kept so `compact_sparse_buffers` skips it without scanning or
    /// copying.
    Pin,
    /// Single-pass pack mode: never register `page.buffer()`; copy surviving
    /// `> 12B` strings directly into a compact pooled arena while L1-hot and
    /// mark that arena kept.
    Pack,
}

/// Control block for the page that values come from.
#[derive(Clone, Copy)]
pub(crate) struct PageCtl<'a> {
    /// The body of the page, levels included.
    buffer: &'a PageBuffer,
    /// Where the values section starts in `buffer`.
    values_start: usize,
    /// A number unique to the page among the pages of the chunk.
    id: u64,
    /// The rows of the page not read yet, those being decoded included: at
    /// least its values left.
    rows_left: usize,
    /// Byte-view buffer ownership mode for this page slice.
    buf_mode: BufMode,
}

impl<'a> PageCtl<'a> {
    #[inline(always)]
    pub(crate) fn new(
        buffer: &'a PageBuffer,
        values_start: usize,
        id: u64,
        rows_left: usize,
        buf_mode: BufMode,
    ) -> Self {
        assert!(
            values_start <= buffer.len(),
            "page values_start ({values_start}) exceeds buffer length ({})",
            buffer.len()
        );
        Self {
            buffer,
            values_start,
            id,
            rows_left,
            buf_mode,
        }
    }

    #[inline(always)]
    pub(crate) fn buffer(&self) -> &'a PageBuffer {
        self.buffer
    }

    #[inline(always)]
    pub(crate) fn values_start(&self) -> usize {
        self.values_start
    }

    #[inline(always)]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    #[inline(always)]
    pub(crate) fn rows_left(&self) -> usize {
        self.rows_left
    }

    #[inline(always)]
    pub(crate) fn set_rows_left(&mut self, rows_left: usize) {
        self.rows_left = rows_left;
    }

    #[inline(always)]
    pub(crate) fn buf_mode(&self) -> BufMode {
        self.buf_mode
    }

    #[inline(always)]
    pub(crate) fn with_buf_mode(&self, buf_mode: BufMode) -> Self {
        Self { buf_mode, ..*self }
    }
}

/// Page-local selection mask for a slice of `len` rows (or levels) within a
/// data page.
#[derive(Clone, Copy)]
pub(crate) enum ExtentMask<'a> {
    /// Zero entries in `0..len` are selected; the page slice can be skipped.
    Hole,
    /// Every entry in `0..len` is selected; dense decode applies directly.
    Full,
    /// Non-empty, non-full slice; when `dead_tail > 0` (only possible when
    /// `is_page_tail` is true), `active` is truncated to `0..active_rows`
    /// (`active_rows + dead_tail == len`).
    Masked {
        active: MaskSlice<'a>,
        dead_tail: usize,
    },
    /// Clustered non-empty slice with popcount intentionally deferred so
    /// clustered non-view scans avoid `subslice` popcount overhead.
    Runs { full: MaskSlice<'a>, offset: usize },
}

/// Concrete page-slice selection summary computed once per page window.
#[derive(Clone, Copy)]
pub(crate) struct PageExtent<'a> {
    pub(crate) len: usize,
    /// True iff `len == page_rows_left` (this slice reaches the end of the page).
    pub(crate) is_page_tail: bool,
    pub(crate) mask: ExtentMask<'a>,
}

impl<'a> PageExtent<'a> {
    /// Classifies selection demand for `offset..offset + len` within a page
    /// slice.
    ///
    /// Preserves the `any_in` fast path without eager popcount when
    /// `clustered && !need_selected_count`.
    #[inline]
    pub(crate) fn classify(
        sel: SelectionView<'a>,
        offset: usize,
        len: usize,
        is_page_tail: bool,
        clustered: bool,
        need_selected_count: bool,
    ) -> Self {
        let mask = match sel {
            SelectionView::Empty(_) => ExtentMask::Hole,
            SelectionView::All(_) => ExtentMask::Full,
            SelectionView::Mask(full) if clustered && !need_selected_count => {
                if !full.any_in(offset, len) {
                    ExtentMask::Hole
                } else {
                    ExtentMask::Runs { full, offset }
                }
            }
            SelectionView::Mask(full) => {
                match SelectionView::from_mask_slice(full.subslice(offset, len)) {
                    SelectionView::Empty(_) => ExtentMask::Hole,
                    SelectionView::All(_) => ExtentMask::Full,
                    SelectionView::Mask(sub) if is_page_tail => {
                        let active_rows = sub.last_selected_row().expect("non-empty") + 1;
                        let dead_tail = len - active_rows;
                        let active = if dead_tail > 0 {
                            sub.truncate_unselected_tail(active_rows)
                        } else {
                            sub
                        };
                        ExtentMask::Masked { active, dead_tail }
                    }
                    SelectionView::Mask(sub) => ExtentMask::Masked {
                        active: sub,
                        dead_tail: 0,
                    },
                }
            }
        };
        Self {
            len,
            is_page_tail,
            mask,
        }
    }

    #[inline]
    pub(crate) fn is_hole(&self) -> bool {
        matches!(self.mask, ExtentMask::Hole)
    }

    /// Trailing unselected rows at the end of a page slice that need not be
    /// decoded or decompressed (guaranteed `0` unless `self.is_page_tail`).
    #[inline]
    pub(crate) fn dead_tail(&self) -> usize {
        match self.mask {
            ExtentMask::Masked { dead_tail, .. } => dead_tail,
            _ => 0,
        }
    }

    /// Rows in `0..active_rows` that precede any truncated dead tail.
    #[inline]
    pub(crate) fn active_rows(&self) -> usize {
        self.len - self.dead_tail()
    }

    /// Number of selected rows in this page slice, or `None` when popcount was
    /// intentionally deferred for a clustered non-view scan.
    #[inline]
    pub(crate) fn selected_count(&self) -> Option<usize> {
        match self.mask {
            ExtentMask::Hole => Some(0),
            ExtentMask::Full => Some(self.len),
            ExtentMask::Masked { active, .. } => Some(active.selected()),
            ExtentMask::Runs { .. } => None,
        }
    }

    /// Chooses the byte-view buffer mode for this page slice under the column's
    /// current batch retention `budget`.
    #[inline]
    pub(crate) fn buf_mode(
        &self,
        compact_views: bool,
        total_rows: usize,
        shared_zero_copy: bool,
        page_bytes: usize,
        budget: ViewRetentionBudget,
    ) -> BufMode {
        if !compact_views {
            return BufMode::Auto;
        }
        let selected = match self.mask {
            ExtentMask::Hole => return BufMode::Pack,
            ExtentMask::Full => self.len,
            ExtentMask::Masked { active, .. } => active.selected(),
            ExtentMask::Runs { full, offset } => full.subslice(offset, self.len).selected(),
        };
        decide_buf_mode(
            true,
            selected,
            self.len,
            total_rows,
            shared_zero_copy,
            page_bytes,
            budget,
        )
    }

    /// Iterator over clustered selected runs in `0..active_span` (`None` for
    /// `Full` or `Hole`).
    #[inline]
    pub(crate) fn clustered_runs(&self, active_span: usize) -> Option<MaskSliceRuns<'a>> {
        match self.mask {
            ExtentMask::Masked { active, .. } => Some(active.iter_runs()),
            ExtentMask::Runs { full, offset } => Some(full.runs_in(offset, active_span)),
            ExtentMask::Full | ExtentMask::Hole => None,
        }
    }
}

/// Chooses how flat byte-view decoders own long (`> 12B`) string bytes for a
/// data page slice of `consumed_in_page` rows (`selected_in_page` selected)
/// out of `total_rows`, given `page_bytes` and the column's current batch
/// retention `budget`.
///
/// - Unfiltered / shared-view reads (`!compact_views`) use [`BufMode::Auto`].
/// - Selective reads (`compact_views`) pin (`BufMode::Pin`) when local density
///   is `>= 50%` over a substantial page share (or continuing an already-pinned
///   page), or `>= 16.7%` while cumulative pinned waste stays within
///   [`crate::transform::retention::MAX_BATCH_PINNED_WASTE_BYTES`] (`4 MiB`) and `5x` live bytes; otherwise
///   [`BufMode::Pack`] copies surviving `> 12B` strings straight into a pooled
///   arena in one pass without registering `page.buffer`.
#[inline]
pub(crate) fn decide_buf_mode(
    compact_views: bool,
    selected_in_page: usize,
    consumed_in_page: usize,
    total_rows: usize,
    shared_zero_copy: bool,
    page_bytes: usize,
    budget: ViewRetentionBudget,
) -> BufMode {
    if !compact_views {
        return BufMode::Auto;
    }
    if selected_in_page == 0 || consumed_in_page == 0 {
        return BufMode::Pack;
    }
    let policy = ViewRetentionPolicy::FLAT_PAGE;
    if let Some(tier) = policy.direct_pin
        && tier.matches(
            selected_in_page,
            consumed_in_page,
            total_rows,
            shared_zero_copy,
        )
    {
        return BufMode::Pin;
    }
    if let Some(tier) = policy.budgeted_pin
        && tier.matches(
            selected_in_page,
            consumed_in_page,
            total_rows,
            shared_zero_copy,
        )
    {
        let (add_live, add_waste) =
            estimate_pinned_bytes(page_bytes, selected_in_page, total_rows, shared_zero_copy);
        let total_live = budget.pinned_live_bytes.saturating_add(add_live);
        let total_waste = budget.pinned_waste_bytes.saturating_add(add_waste);
        if total_waste <= policy.max_batch_waste_bytes
            && total_waste <= total_live.saturating_mul(policy.max_waste_to_live_ratio)
        {
            return BufMode::Pin;
        }
    }
    BufMode::Pack
}

/// Chooses the byte-view buffer mode for a selective nested window
/// (`< 12.5%` selects [`BufMode::Pack`] to avoid pinning sparse pages;
/// `>= 12.5%` selects [`BufMode::Pin`]).
#[inline]
pub(crate) fn choose_nested_buf_mode(
    compact_views: bool,
    selected_rows: usize,
    window_rows: usize,
) -> BufMode {
    if !compact_views {
        BufMode::Auto
    } else if ViewRetentionPolicy::NESTED_WINDOW
        .min_live
        .meets(selected_rows, window_rows)
    {
        BufMode::Pin
    } else {
        BufMode::Pack
    }
}
