//! Execution planning for newly opened `PLAIN` byte-array pages in
//! [`super::FlatLeaf::filter_bytes_rows`].

use super::{FilterMode, PlainFilterCtl};
use crate::page::DataHeader;
use crate::value::BufMode;
use crate::value::bytes::ViewRetentionBudget;
use crate::value::extent::PageExtent;

/// Execution strategy for a newly opened `PLAIN` byte-array page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PlainPagePlan {
    /// Open [`PageStage::Decompressing`](super::super::page::PageStage::Decompressing)
    /// and stream L2-hot tiles directly into `Pack` (or mask-only) output.
    StreamDirectPack,
    /// Decompress the full page into [`PageStage::Materialized`](super::super::page::PageStage::Materialized).
    LoadFullPage,
}

/// Chooses the execution plan for a newly opened `PLAIN` byte-array page given
/// its `header`, page-local `extent`, codec streaming support, and filter
/// control block.
pub(super) fn plan_plain_page(
    header: &DataHeader,
    extent: &PageExtent<'_>,
    supports_streaming: bool,
    has_sel_mask: bool,
    cfg: PlainFilterCtl<'_>,
    budget: ViewRetentionBudget,
) -> PlainPagePlan {
    let k = extent.len;
    let select = cfg.mode == FilterMode::Select;
    let uncompressed = header.body.uncompressed_size();
    let page_is_streamable = uncompressed >= (64 << 10) && supports_streaming;
    let avg_row_bytes = uncompressed / header.rows.max(1);

    let sparse_narrowed_direct_pack = page_is_streamable
        && select
        && cfg.dense_survival
        && cfg.want_empty != Some(true)
        && (cfg.want_empty.is_none() || extent.is_page_tail)
        && has_sel_mask
        && extent.buf_mode(true, header.rows, false, uncompressed, budget) == BufMode::Pack;

    let tiny_not_empty_prefix = cfg.want_empty == Some(false)
        && !has_sel_mask
        && k < 1024
        && k.saturating_mul(4) < header.rows;

    let use_plain_stream = page_is_streamable
        && (!select
            || !cfg.dense_survival
            || cfg.want_empty == Some(true)
            || sparse_narrowed_direct_pack
            || (cfg.want_empty == Some(false) && !has_sel_mask && avg_row_bytes < 20)
            || tiny_not_empty_prefix);
    if use_plain_stream {
        return PlainPagePlan::StreamDirectPack;
    }

    PlainPagePlan::LoadFullPage
}
