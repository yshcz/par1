//! Execution planning for newly opened `PLAIN` byte-array pages in
//! [`super::FlatLeaf::eval_plain_bytes_rows`].

use super::super::super::bytes::ViewRetentionBudget;
use super::super::super::page::DataHeader;
use super::super::super::value::ViewPackMode;
use super::super::demand::PageDemand;
use super::{PlainEvalConfig, PlainEvalMode};

/// Execution strategy for a newly opened `PLAIN` byte-array page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PlainEvalPlan {
    /// Open [`PageStage::Decompressing`](super::super::page_decoder::PageStage::Decompressing)
    /// and stream L2-hot tiles directly into `DirectPack` (or mask-only) output.
    StreamDirectPack,
    /// Stream a large dense `= ''` / `<> ''` page in 64-128 KiB tiles directly
    /// into zero-copy views via [`PendingViewBuffer`](super::super::super::bytes::PendingViewBuffer),
    /// sealing the page buffer once.
    StreamZeroCopyEmpty,
    /// Decompress the full page into [`PageStage::Materialized`](super::super::page_decoder::PageStage::Materialized).
    LoadFullPage,
}

/// Chooses the execution plan for a newly opened `PLAIN` byte-array page given
/// its `header`, page-local `demand`, codec streaming support, and predicate
/// configuration.
pub(super) fn plan_plain_eval(
    header: &DataHeader,
    demand: &PageDemand<'_>,
    supports_streaming: bool,
    has_sel_mask: bool,
    cfg: PlainEvalConfig<'_>,
) -> PlainEvalPlan {
    let k = demand.span;
    let select = cfg.mode == PlainEvalMode::Select;
    let uncompressed = header.body.uncompressed_size();
    let page_is_streamable = uncompressed >= (64 << 10) && supports_streaming;
    let avg_row_bytes = uncompressed / header.rows.max(1);

    let sparse_narrowed_direct_pack = page_is_streamable
        && select
        && cfg.dense_survival
        && cfg.want_empty != Some(true)
        && (cfg.want_empty.is_none() || demand.is_page_tail)
        && has_sel_mask
        && demand.view_pack_mode(
            true,
            header.rows,
            false,
            uncompressed,
            ViewRetentionBudget::default(),
        ) == ViewPackMode::DirectPack;

    let use_plain_stream = page_is_streamable
        && (!select
            || !cfg.dense_survival
            || cfg.want_empty == Some(true)
            || sparse_narrowed_direct_pack
            || (cfg.want_empty == Some(false) && !has_sel_mask && avg_row_bytes < 20));
    if use_plain_stream {
        return PlainEvalPlan::StreamDirectPack;
    }

    if select
        && !has_sel_mask
        && cfg.want_empty.is_some()
        && uncompressed >= (128 << 10)
        && supports_streaming
        && u32::try_from(uncompressed).is_ok()
        && k.saturating_mul(3) >= header.rows
    {
        return PlainEvalPlan::StreamZeroCopyEmpty;
    }

    PlainEvalPlan::LoadFullPage
}
