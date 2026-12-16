//! Page-local selection classification ([`PageExtent`] / [`ExtentMask`]) and
//! byte-view buffer ownership ([`BufMode`]) shared by flat and nested leaves.

use super::BufMode;
use super::bytes::ViewRetentionBudget;
use crate::selection::{MaskSlice, MaskSliceRuns, SelectionView};

/// Maximum byte-view backing buffer index accepted across view decoders,
/// compaction, and span remapping (matching Arrow's signed 32-bit index field).
pub(crate) const MAX_VIEW_BUF_INDEX: usize = i32::MAX as usize;

/// Maximum byte-view payload offset (and inclusive end offset `offset + len`)
/// within a single backing buffer (matching Arrow's signed 32-bit offset).
pub(crate) const MAX_VIEW_OFFSET: usize = i32::MAX as usize;

/// Maximum cumulative unselected bytes a single column may pin across
/// zero-copy page buffers within one selective batch (`4 MiB`).
pub(crate) const MAX_BATCH_PINNED_WASTE_BYTES: usize = 4 << 20;

/// Converts a byte-view buffer index to its wire `u32` representation when it
/// does not exceed [`MAX_VIEW_BUF_INDEX`].
#[inline]
pub(crate) const fn checked_view_buf_index(index: usize) -> Option<u32> {
    if index <= MAX_VIEW_BUF_INDEX {
        Some(index as u32)
    } else {
        None
    }
}

/// Converts the start of byte range `offset..offset + len` to its wire `u32`
/// representation when `offset + len` does not overflow or exceed
/// [`MAX_VIEW_OFFSET`].
#[inline]
pub(crate) const fn checked_view_offset(offset: usize, len: usize) -> Option<u32> {
    match offset.checked_add(len) {
        Some(end) if end <= MAX_VIEW_OFFSET => Some(offset as u32),
        _ => None,
    }
}

/// Minimum surviving or selected fraction expressed as `num / den`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DensityRatio {
    pub(crate) num: usize,
    pub(crate) den: usize,
}

impl DensityRatio {
    #[inline]
    pub(crate) const fn new(num: usize, den: usize) -> Self {
        Self { num, den }
    }

    /// Returns `true` when `kept / total >= self.num / self.den` under
    /// saturating multiplication.
    #[inline]
    pub(crate) const fn meets(self, kept: usize, total: usize) -> bool {
        kept.saturating_mul(self.den) >= total.saturating_mul(self.num)
    }
}

/// Page-coverage tier for zero-copy pinning of a selective flat data page
/// slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PagePinTier {
    pub(crate) min_density: DensityRatio,
    pub(crate) page_share_den: usize,
    pub(crate) mid_page_share_den: usize,
    pub(crate) mid_min_selected: usize,
    pub(crate) abs_min_selected: usize,
}

impl PagePinTier {
    #[inline]
    const fn matches(
        self,
        selected_in_page: usize,
        consumed_in_page: usize,
        total_rows: usize,
        shared_zero_copy: bool,
    ) -> bool {
        self.min_density.meets(selected_in_page, consumed_in_page)
            && (shared_zero_copy
                || consumed_in_page.saturating_mul(self.page_share_den) >= total_rows
                || (consumed_in_page.saturating_mul(self.mid_page_share_den) >= total_rows
                    && selected_in_page >= self.mid_min_selected)
                || selected_in_page >= self.abs_min_selected)
    }
}

/// Named retention threshold presets controlling zero-copy pinning versus
/// direct-packing or compaction of byte-view backing buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ViewRetentionPolicy {
    pub(crate) min_live: DensityRatio,
    pub(crate) direct_pin: Option<PagePinTier>,
    pub(crate) budgeted_pin: Option<PagePinTier>,
    pub(crate) max_batch_waste_bytes: usize,
    pub(crate) max_waste_to_live_ratio: usize,
    pub(crate) max_shared_dict_bytes: usize,
    pub(crate) shared_dict_min_live: DensityRatio,
    pub(crate) span_min_live: DensityRatio,
    pub(crate) span_min_density: DensityRatio,
    pub(crate) arena_max_cap_num: usize,
    pub(crate) arena_max_cap_den: usize,
}

impl ViewRetentionPolicy {
    const fn ratio_only(min_live: DensityRatio) -> Self {
        Self {
            min_live,
            direct_pin: None,
            budgeted_pin: None,
            max_batch_waste_bytes: 0,
            max_waste_to_live_ratio: 0,
            max_shared_dict_bytes: 0,
            shared_dict_min_live: DensityRatio::new(1, 1),
            span_min_live: DensityRatio::new(1, 1),
            span_min_density: DensityRatio::new(1, 1),
            arena_max_cap_num: 1,
            arena_max_cap_den: 1,
        }
    }

    /// Selective flat data-page decode (`>= 50%` unconditional tier; `>= 16.7%`
    /// tier gated by [`MAX_BATCH_PINNED_WASTE_BYTES`] and `5x` live bytes).
    pub(crate) const FLAT_PAGE: Self = Self {
        min_live: DensityRatio::new(1, 2),
        direct_pin: Some(PagePinTier {
            min_density: DensityRatio::new(1, 2),
            page_share_den: 2,
            mid_page_share_den: 4,
            mid_min_selected: 1024,
            abs_min_selected: 4096,
        }),
        budgeted_pin: Some(PagePinTier {
            min_density: DensityRatio::new(1, 6),
            page_share_den: 2,
            mid_page_share_den: 4,
            mid_min_selected: 512,
            abs_min_selected: 2048,
        }),
        max_batch_waste_bytes: MAX_BATCH_PINNED_WASTE_BYTES,
        max_waste_to_live_ratio: 5,
        ..Self::ratio_only(DensityRatio::new(1, 2))
    };

    /// Selective nested-window decode (`>= 12.5%` pins; `< 12.5%` packs).
    pub(crate) const NESTED_WINDOW: Self = Self::ratio_only(DensityRatio::new(1, 8));

    /// Adaptive chunked `PLAIN` filter sink (`>= 50%` passing rows in a chunk
    /// reference the page buffer zero-copy).
    pub(crate) const FILTER_CHUNK: Self = Self::ratio_only(DensityRatio::new(1, 2));

    /// Post-selection per-batch view buffer compaction (`>= 75%` kept verbatim;
    /// shared dictionaries `<= 1 MiB` kept at `>= 20%`; dense contiguous spans
    /// covering `>= 50%` of the page with `>= 75%` span density copied once;
    /// pooled arenas bounded to `4/3` of needed bytes).
    pub(crate) const BATCH_COMPACT: Self = Self {
        min_live: DensityRatio::new(3, 4),
        max_shared_dict_bytes: 1 << 20,
        shared_dict_min_live: DensityRatio::new(1, 5),
        span_min_live: DensityRatio::new(1, 2),
        span_min_density: DensityRatio::new(3, 4),
        arena_max_cap_num: 4,
        arena_max_cap_den: 3,
        ..Self::ratio_only(DensityRatio::new(3, 4))
    };

    /// Cross-window sparse byte-view column compaction (`< 25%` live triggers
    /// packing when newly introduced buffers reach `min_buf_bytes`).
    pub(crate) const COLUMN_COMPACT: Self = Self::ratio_only(DensityRatio::new(1, 4));

    /// Maximum pooled arena capacity permitted for `need` payload bytes.
    #[inline]
    pub(crate) const fn max_arena_cap(self, need: usize) -> usize {
        need.saturating_mul(self.arena_max_cap_num) / self.arena_max_cap_den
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
