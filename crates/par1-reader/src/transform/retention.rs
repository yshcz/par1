//! Retention ratio thresholds and retained-byte accounting helpers for decoded
//! [`par1_ir::IrBatch`] and [`par1_ir::IrColumn`] buffers.

use par1_ir::buffer::AllocId;
use par1_ir::{IrBatch, IrColumn, IrData};

/// Maximum cumulative unselected bytes a single column may pin across
/// zero-copy page buffers within one selective batch (`4 MiB`).
pub(crate) const MAX_BATCH_PINNED_WASTE_BYTES: usize = 4 << 20;

/// Per-column-per-batch zero-copy retention counters used to bound cumulative
/// pinned waste bytes.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ViewRetentionBudget {
    pub(crate) pinned_live_bytes: usize,
    pub(crate) pinned_waste_bytes: usize,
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

/// Page-coverage policy entry for zero-copy pinning of a selective flat data
/// page slice.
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
    pub(crate) const fn matches(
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

    /// Selective flat data-page decode (`>= 50%` unconditional cutoff;
    /// `>= 16.7%` cutoff gated by [`MAX_BATCH_PINNED_WASTE_BYTES`] and `5x`
    /// live bytes).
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

/// Estimates retained buffer bytes in `batch` without scanning its rows.
pub(crate) fn retained_batch_bytes(batch: &IrBatch) -> usize {
    batch.columns().iter().fold(0usize, |acc, col| {
        acc.saturating_add(retained_col_bytes(col))
    })
}

fn retained_col_bytes(col: &IrColumn) -> usize {
    let mut bytes = size_of::<IrColumn>();
    col.visit_buffers(&mut |buf| {
        bytes = bytes.saturating_add(buf.allocation_size());
    });
    bytes
}

/// Retained bytes added by `col`, charging each shared byte-view backing buffer
/// `(alloc_id, offset, len)` at most once across `seen_view_bufs`.
pub(crate) fn unique_retained_column_bytes(
    col: &IrColumn,
    seen_view_bufs: &mut Vec<(AllocId, usize, usize)>,
) -> usize {
    let (views_raw, buffers) = match col.data() {
        IrData::BinaryView(leaf) => (leaf.views_buffer().as_raw(), leaf.buffers()),
        IrData::Utf8View(leaf) => (leaf.views_buffer().as_raw(), leaf.buffers()),
        _ => return retained_col_bytes(col),
    };
    let validity_bytes = col.validity().map_or(0, |v| v.bits().allocation_size());
    let mut bytes = views_raw
        .allocation_size()
        .saturating_add(size_of::<IrColumn>())
        .saturating_add(validity_bytes);
    for b in buffers {
        let key = (b.alloc_id(), b.offset(), b.len());
        if !seen_view_bufs.contains(&key) {
            seen_view_bufs.push(key);
            bytes = bytes.saturating_add(b.allocation_size());
        }
    }
    bytes
}
