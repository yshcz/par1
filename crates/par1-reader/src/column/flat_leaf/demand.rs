//! Page-local selection classification ([`PageExtent`] / [`ExtentMask`]) and
//! byte-view buffer ownership ([`BufMode`]) shared by flat and nested leaves.

use super::super::bytes::{MAX_BATCH_PINNED_WASTE_BYTES, ViewRetentionBudget};
use super::super::value::BufMode;
use crate::selection::{MaskSlice, MaskSliceRuns};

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
        sel: Option<MaskSlice<'a>>,
        offset: usize,
        len: usize,
        is_page_tail: bool,
        clustered: bool,
        need_selected_count: bool,
    ) -> Self {
        let mask = match sel {
            None => ExtentMask::Full,
            Some(full) if clustered && !need_selected_count => {
                if !full.any_in(offset, len) {
                    ExtentMask::Hole
                } else {
                    ExtentMask::Runs { full, offset }
                }
            }
            Some(full) => {
                let sub = full.subslice(offset, len);
                if sub.is_empty() {
                    ExtentMask::Hole
                } else if sub.selected() == len {
                    ExtentMask::Full
                } else if is_page_tail {
                    let active_rows = sub.last_selected_row().expect("non-empty") + 1;
                    let dead_tail = len - active_rows;
                    let active = if dead_tail > 0 {
                        sub.truncate_unselected_tail(active_rows)
                    } else {
                        sub
                    };
                    ExtentMask::Masked { active, dead_tail }
                } else {
                    ExtentMask::Masked {
                        active: sub,
                        dead_tail: 0,
                    }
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

/// Estimates `(live_bytes, waste_bytes)` pinned when a page of `page_bytes`
/// holding `total_rows` rows is retained zero-copy for `selected_in_page`
/// rows. When `shared_zero_copy` is already set, the page is already pinned by
/// an earlier slice so `waste_bytes == 0`.
#[inline]
pub(crate) fn estimate_pinned_bytes(
    page_bytes: usize,
    selected_in_page: usize,
    total_rows: usize,
    shared_zero_copy: bool,
) -> (usize, usize) {
    let live = ((page_bytes as u128).saturating_mul(selected_in_page as u128)
        / (total_rows.max(1) as u128)) as usize;
    let live = live.min(page_bytes);
    let waste = if shared_zero_copy {
        0
    } else {
        page_bytes.saturating_sub(live)
    };
    (live, waste)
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
///   [`MAX_BATCH_PINNED_WASTE_BYTES`] (`4 MiB`) and `5x` live bytes; otherwise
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
    if selected_in_page.saturating_mul(2) >= consumed_in_page
        && (shared_zero_copy
            || consumed_in_page.saturating_mul(2) >= total_rows
            || (consumed_in_page.saturating_mul(4) >= total_rows && selected_in_page >= 1024)
            || selected_in_page >= 4096)
    {
        return BufMode::Pin;
    }
    if selected_in_page.saturating_mul(6) >= consumed_in_page
        && (shared_zero_copy
            || consumed_in_page.saturating_mul(2) >= total_rows
            || (consumed_in_page.saturating_mul(4) >= total_rows && selected_in_page >= 512)
            || selected_in_page >= 2048)
    {
        let (add_live, add_waste) =
            estimate_pinned_bytes(page_bytes, selected_in_page, total_rows, shared_zero_copy);
        let total_live = budget.pinned_live_bytes.saturating_add(add_live);
        let total_waste = budget.pinned_waste_bytes.saturating_add(add_waste);
        if total_waste <= MAX_BATCH_PINNED_WASTE_BYTES
            && total_waste <= total_live.saturating_mul(5)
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
    } else if selected_rows.saturating_mul(8) < window_rows {
        BufMode::Pack
    } else {
        BufMode::Pin
    }
}
