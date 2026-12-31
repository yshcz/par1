//! Page-wide raw-buffer byte-array predicate offload on `PLAIN` pages.
//!
//! Matches [`BytesPredicate`] directly over materialized or streamed `PLAIN` page
//! bytes via [`PlainSource`](crate::value::bytes::plain_source::PlainSource)
//! without constructing views or offset arrays for rejected rows:
//! - `= ''` / `<> ''` on dense windows uses a 16-byte all-zero fast path and
//!   L1-hot `validate_run` (128B/iter ASCII fast path on x86_64).
//! - `Contains`, `NotContains`, and anchored `Like` on contiguous spans use
//!   256-row L1-hot chunks with a single-load fused UTF-8 and anchor-pair SIMD
//!   scan, verifying only candidate hits within exact row boundaries.
//! - Narrowed [`WindowSelection::Mask`] windows skip zero-selected pages
//!   without decompression, skip unselected gaps without UTF-8 or predicate
//!   work, stage scattered UTF-8 checks across gaps via `StagedUtf8`,
//!   truncate dead page tails via [`PageExtent`](crate::value::extent::PageExtent), and defer trailing skips.
//! - In [`FilterMode::Select`], dense surviving pages stay zero-copy via
//!   [`Views::page_writer`], while sparse passing chunks direct-pack long
//!   (`> 12B`) surviving strings into a pooled arena.

mod empty_scan;
mod plan;
pub(super) mod pred;
pub(super) mod scan;
mod sink;
#[cfg(test)]
mod tests;

use par1_format::errors::Result;
use par1_ir::bitmap::BitBuilder;

use super::{FilterMode, PageFilterOutcome, filter_plain_rows};
use crate::filter::predicate::BytesPredicate;
use crate::leaf::LeafCore;
use crate::leaf::slot::{
    ActiveDemand, ActiveMask, DataPage, LevelScratch, PageByteWindow, PageSlot, PageStage,
    StreamPage,
};
use crate::selection::WindowSelection;
use crate::value::bytes::plain_source::{ByteCursor, SliceSource};
use crate::value::bytes::{ViewRetentionBudget, Views};
use crate::value::{Batch, BufMode, DynValueDecoder, PageCtl, rest};
use plan::{PlainPagePlan, plan_plain_page};
use pred::{is_dense_survival_pred, keep_not_empty_zero_copy};
use scan::{
    filter_plain_chunked, filter_plain_chunked_adaptive, filter_plain_selected_mask,
    walk_plain_empty,
};
use sink::{AdaptiveSink, ChunkViewSink};

/// Immutable per-call predicate control block passed across page matchers.
#[derive(Clone, Copy)]
pub(super) struct PlainFilterCtl<'a> {
    pub(super) pred: &'a BytesPredicate,
    pub(super) null_allowed: bool,
    pub(super) utf8: bool,
    pub(super) mode: FilterMode,
    pub(super) want_empty: Option<bool>,
    pub(super) dense_survival: bool,
}

impl<'a> PlainFilterCtl<'a> {
    #[inline]
    fn new(pred: &'a BytesPredicate, null_allowed: bool, utf8: bool, mode: FilterMode) -> Self {
        let want_empty = pred.empty_comparison();
        let dense_survival = is_dense_survival_pred(pred, want_empty);
        Self {
            pred,
            null_allowed,
            utf8,
            mode,
            want_empty,
            dense_survival,
        }
    }

    #[inline]
    fn select(self) -> bool {
        self.mode == FilterMode::Select
    }

    #[inline]
    fn pack_est(self, window: PageByteWindow, demand: ActiveDemand<'_>) -> usize {
        let empty_full = demand.is_full() && self.want_empty.is_some();
        let supply = window.supply(demand.selected_rows());
        if empty_full {
            if self.want_empty == Some(true) {
                0
            } else {
                supply.min(16 << 10)
            }
        } else if self.dense_survival {
            supply
        } else {
            supply.min(4096)
        }
    }

    fn direct_pack_sink<'v>(
        self,
        views: Option<&'v mut Views>,
        window: PageByteWindow,
        demand: ActiveDemand<'_>,
    ) -> Result<ChunkViewSink<'v>> {
        let Some(views) = views.filter(|_| self.select()) else {
            return Ok(ChunkViewSink::None);
        };
        let est = self.pack_est(window, demand);
        if !demand.is_full() {
            let rows = demand.selected_rows();
            let n = if self.dense_survival {
                rows
            } else {
                rows.min(64)
            };
            views.reserve_views(n)?;
        }
        Ok(ChunkViewSink::DirectPack { views, est })
    }
}

struct PlainScanner<'a> {
    cfg: PlainFilterCtl<'a>,
    batch: &'a mut Batch,
    out: &'a mut BitBuilder,
    hits: &'a mut Vec<usize>,
}

impl PlainScanner<'_> {
    fn scan(
        &mut self,
        cursor: &mut ByteCursor<'_>,
        demand: ActiveDemand<'_>,
        valid: Option<&[u8]>,
        sink: &mut ChunkViewSink<'_>,
    ) -> Result<()> {
        let cfg = self.cfg;
        let pos = cursor.pos();
        let (end, deferred) = match demand.mask {
            ActiveMask::Full => {
                let end = match cfg.want_empty {
                    Some(want_empty) => walk_plain_empty(
                        cursor.source,
                        pos,
                        demand.len,
                        valid,
                        want_empty,
                        cfg.null_allowed,
                        cfg.utf8,
                        sink,
                        self.batch,
                        self.out,
                    )?,
                    None => filter_plain_chunked(
                        cursor.source,
                        pos,
                        demand.len,
                        valid,
                        cfg.pred,
                        cfg.null_allowed,
                        cfg.utf8,
                        sink,
                        self.batch,
                        self.out,
                        self.hits,
                    )?,
                };
                (end, 0)
            }
            ActiveMask::Masked { active, dead_tail } => {
                let (end, deferred) = filter_plain_selected_mask(
                    cursor.source,
                    pos,
                    active.len(),
                    active,
                    valid,
                    cfg.pred,
                    cfg.null_allowed,
                    cfg.utf8,
                    sink,
                    self.batch,
                    self.out,
                    self.hits,
                )?;
                if dead_tail > 0 {
                    self.out.append_n(dead_tail, false);
                }
                (end, if demand.is_page_tail { 0 } else { deferred })
            }
        };
        cursor.advance(end, deferred);
        Ok(())
    }

    fn scan_adaptive(
        &mut self,
        cursor: &mut ByteCursor<'_>,
        rows: usize,
        valid: Option<&[u8]>,
        sink: &mut AdaptiveSink<'_>,
    ) -> Result<()> {
        let cfg = self.cfg;
        let pos = cursor.pos();
        let end = filter_plain_chunked_adaptive(
            cursor.source,
            pos,
            rows,
            valid,
            cfg.pred,
            cfg.null_allowed,
            cfg.utf8,
            sink,
            self.batch,
            self.out,
            self.hits,
        )?;
        cursor.advance(end, 0);
        Ok(())
    }
}

fn run_zero_copy(
    views: &mut Views,
    ctx: &PageCtl<'_>,
    reserve_len: usize,
    scan: impl FnOnce(&mut ChunkViewSink<'_>) -> Result<()>,
) -> Result<bool> {
    views.reserve_views(reserve_len)?;
    let writer = views.page_writer(ctx)?;
    let mut sink = ChunkViewSink::ZeroCopy(writer);
    scan(&mut sink)?;
    let ChunkViewSink::ZeroCopy(writer) = sink else {
        unreachable!()
    };
    Ok(writer.any_long())
}

/// Evaluates one active slice of an open [`PageStage::Decompressing`] page
/// using [`StreamSource`](crate::value::bytes::plain_source::StreamSource).
#[inline(never)]
fn filter_stream_page(
    stream: &mut StreamPage,
    rows_left: usize,
    views: Option<&mut Views>,
    levels: &mut LevelScratch,
    scanner: &mut PlainScanner<'_>,
    demand: ActiveDemand<'_>,
) -> Result<()> {
    let tile_step = stream.filter_tile_step();
    stream.flush_skips(0, levels, tile_step)?;
    let valid = stream.decode_validity(demand.active_rows(), levels)?;
    let window = stream.window(rows_left);
    let mut sink = scanner.cfg.direct_pack_sink(views, window, demand)?;
    let mut cursor = stream.cursor(tile_step);
    scanner.scan(&mut cursor.as_byte_cursor(), demand, valid, &mut sink)
}

/// Evaluates one active slice of an open [`PageStage::Materialized`] page
/// using [`SliceSource`]. Returns `Ok(false)` without advancing levels if
/// the page is not `PLAIN` or exceeds `u32` view offsets.
#[inline(never)]
fn filter_loaded_page(
    data_page: &mut DataPage,
    total_rows: usize,
    rows_left: usize,
    values: &mut dyn DynValueDecoder,
    levels: &mut LevelScratch,
    scanner: &mut PlainScanner<'_>,
    demand: ActiveDemand<'_>,
) -> Result<bool> {
    data_page.flush_skips(values)?;
    let cfg = scanner.cfg;
    let Some((data_len, start_pos)) = data_page.plain_len_and_pos(values) else {
        return Ok(false);
    };
    let fits_u32 = data_page.values_fit_view_offset(data_len);
    // Guard byte-view `i32` offsets BEFORE advancing definition levels.
    if demand.is_full()
        && cfg.want_empty.is_some()
        && cfg.select()
        && values.as_views().is_some()
        && !fits_u32
    {
        return Ok(false);
    }

    let valid = levels.decode_data_page(data_page, demand.active_rows())?;
    let (values_start, page_id) = (data_page.values_start(), data_page.id());
    let mut pos = start_pos;
    let mut deferred = data_page.deferred_value_skips();
    let result: Result<()> = {
        let buffer = data_page.buffer();
        let data = &rest(buffer.as_slice(), values_start)[..data_len];
        let page_bytes = buffer.len();
        let window = PageByteWindow {
            remaining: data.len().saturating_sub(start_pos),
            rows_left,
        };
        let page_ctl = |buf_mode| PageCtl::new(buffer, values_start, page_id, rows_left, buf_mode);
        let mut slice = SliceSource::new(data);
        let mut cursor = ByteCursor::new(&mut slice, &mut pos, &mut deferred);
        match (demand.mask, cfg.want_empty) {
            (ActiveMask::Full, Some(want_empty)) => {
                if let Some(views) = values.as_views().filter(|_| cfg.select()) {
                    let ctx = page_ctl(BufMode::Auto);
                    run_zero_copy(views, &ctx, demand.len, |sink| {
                        scanner.scan(&mut cursor, demand, valid, sink)
                    })?;
                    let consumed = cursor.pos() - start_pos;
                    views.try_keep_not_empty_page(page_id, |shared| {
                        keep_not_empty_zero_copy(
                            want_empty, consumed, demand.len, total_rows, page_bytes, shared,
                        )
                    });
                    Ok(())
                } else {
                    let mut sink = ChunkViewSink::None;
                    scanner.scan(&mut cursor, demand, valid, &mut sink)
                }
            }
            (ActiveMask::Full, None) => {
                let ctx = page_ctl(BufMode::Auto);
                let batch_start = scanner.batch.len();
                if let Some(views) = values.as_views().filter(|_| cfg.select()) {
                    let mut sink = AdaptiveSink {
                        views,
                        ctx: &ctx,
                        est: cfg.pack_est(window, demand),
                    };
                    scanner.scan_adaptive(&mut cursor, demand.len, valid, &mut sink)?;
                    let passed = scanner.batch.len() - batch_start;
                    views.try_keep_filtered_page(
                        page_id, passed, demand.len, total_rows, page_bytes,
                    );
                    Ok(())
                } else {
                    let mut sink = ChunkViewSink::None;
                    scanner.scan(&mut cursor, demand, valid, &mut sink)
                }
            }
            (ActiveMask::Masked { active, .. }, _) => {
                let selected = active.selected();
                let views = values.as_views().filter(|_| cfg.select());
                let pin_zero_copy = fits_u32
                    && cfg.dense_survival
                    && views.as_ref().is_some_and(|v| {
                        v.page_buf_mode(
                            Some(page_id),
                            true,
                            selected,
                            demand.len,
                            total_rows,
                            page_bytes,
                        ) == BufMode::Pin
                    });
                if pin_zero_copy {
                    let views = views.expect("checked above");
                    let ctx = page_ctl(BufMode::Pin);
                    let any_long = run_zero_copy(views, &ctx, selected, |sink| {
                        scanner.scan(&mut cursor, demand, valid, sink)
                    })?;
                    if any_long {
                        views.record_page_pin(page_id, page_bytes, selected, total_rows);
                    }
                    Ok(())
                } else {
                    let mut sink = cfg.direct_pack_sink(views, window, demand)?;
                    scanner.scan(&mut cursor, demand, valid, &mut sink)
                }
            }
        }
    };
    data_page.set_plain_pos(values, pos);
    data_page.set_deferred_value_skips(deferred);
    result?;

    Ok(true)
}

/// Matches a byte-array predicate `pred` on active rows of `sel` while their
/// pages are `PLAIN`, consuming the matched prefix.
///
/// Returns [`PageFilterOutcome::Fallback`] (consuming zero rows) when the next page is
/// not `PLAIN` (or, for [`FilterMode::Select`], the column is not read as
/// views).
pub(crate) fn filter_bytes_rows(
    core: &mut LeafCore,
    sel: &WindowSelection,
    pred: &BytesPredicate,
    null_allowed: bool,
    utf8: bool,
    mode: FilterMode,
) -> Result<PageFilterOutcome> {
    let cfg = PlainFilterCtl::new(pred, null_allowed, utf8, mode);
    if let Some(views) = core.values.as_views() {
        assert_eq!(
            views.is_utf8(),
            utf8,
            "filter_bytes_rows UTF-8 mode disagrees with Views policy"
        );
    } else if cfg.select() {
        return Ok(PageFilterOutcome::Fallback);
    }
    debug_assert_eq!(core.batch.len(), 0, "no read in progress");
    let has_sel_mask = sel.as_mask_slice().is_some();
    let mut hits: Vec<usize> = Vec::new();
    let Some((mask, empty_sel)) = filter_plain_rows(core, sel, |leaf, demand, out| {
        if let Some((header, rows_consumed)) = leaf.page.as_ref().and_then(|p| {
            let header = match &p.stage {
                PageStage::Parsed(parsed) => &parsed.header,
                PageStage::LevelsOpened(levels) => &levels.header,
                _ => return None,
            };
            Some((header.clone(), p.rows_consumed))
        }) {
            let budget = leaf
                .values
                .as_views()
                .map_or_else(ViewRetentionBudget::default, |v| v.retention_budget());
            let plan = plan_plain_page(
                &header,
                demand,
                leaf.stream.pages.supports_streaming(&header.body),
                has_sel_mask,
                cfg,
                budget,
            );
            if plan == PlainPagePlan::StreamDirectPack {
                let _ = leaf.open_plain_stream_at(header, rows_consumed)?;
            }
        }
        if !matches!(
            leaf.page,
            Some(PageSlot {
                stage: PageStage::Decompressing(_),
                ..
            })
        ) {
            leaf.materialize_page()?;
        }
        let page = leaf
            .page
            .as_mut()
            .expect("promoted to Decompressing or Materialized above");
        let total_rows = page.total_rows;
        let rows_left = page.rows_left();
        let mut scanner = PlainScanner {
            cfg,
            batch: &mut leaf.batch,
            out,
            hits: &mut hits,
        };
        match &mut page.stage {
            PageStage::Decompressing(stream) => {
                filter_stream_page(
                    stream,
                    rows_left,
                    leaf.values.as_views(),
                    &mut leaf.levels,
                    &mut scanner,
                    demand,
                )?;
                Ok(true)
            }
            PageStage::Materialized(data) => filter_loaded_page(
                data,
                total_rows,
                rows_left,
                leaf.values.as_mut(),
                &mut leaf.levels,
                &mut scanner,
                demand,
            ),
            _ => unreachable!("promoted to Decompressing or Materialized above"),
        }
    })?
    else {
        return Ok(PageFilterOutcome::Fallback);
    };
    if !cfg.select() {
        return Ok(PageFilterOutcome::Consumed(mask));
    }
    let values = if empty_sel {
        core.values.finish_ir(None)?
    } else {
        let (len, nulls) = core.batch.take_ir();
        debug_assert_eq!(len, mask.count_set());
        let col = core.values.finish_selected_ir(nulls)?;
        debug_assert_eq!(col.len(), len);
        col
    };
    Ok(PageFilterOutcome::Selected {
        mask,
        values: Box::new(values),
    })
}
