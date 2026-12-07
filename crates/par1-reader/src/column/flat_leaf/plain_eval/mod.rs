//! Page-wide raw-buffer byte-array predicate evaluation on `PLAIN` pages.
//!
//! Evaluates [`BytesPred`] directly over materialized or streamed `PLAIN` page
//! bytes via [`PlainSource`](super::super::bytes::plain_source::PlainSource)
//! without constructing views or offset arrays for rejected rows:
//! - `= ''` / `<> ''` on dense windows uses a 16-byte all-zero fast path and
//!   L1-hot `validate_run` (128B/iter ASCII fast path on x86_64).
//! - `Contains`, `NotContains`, and anchored `Like` on contiguous spans use
//!   256-row L1-hot chunks with a single-load fused UTF-8 and anchor-pair SIMD
//!   scan, verifying only candidate hits within exact row boundaries.
//! - Narrowed [`WindowSelection::Mask`] windows skip zero-selected pages
//!   without decompression, skip unselected gaps without UTF-8 or predicate
//!   work, batch UTF-8 across adjacent selected values via `Utf8Run`,
//!   truncate dead page tails via [`PageDemand`], and defer trailing skips.
//! - In [`PlainEvalMode::Select`], dense surviving pages stay zero-copy via
//!   `Views::page_views` or `PendingViewBuffer`, while sparse passing chunks
//!   direct-pack long (`> 12B`) surviving strings into a pooled arena.

mod plan;
mod pred;
mod scan;
mod sink;
#[cfg(test)]
mod tests;

use par1_format::errors::Result;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::{Bitmap, IrColumn};

use super::super::bytes::plain_source::{SliceSource, StreamSource};
use super::super::bytes::{page_supply, skip_plain_bytes_streamed};
use super::super::page::DataHeader;
use super::super::value::{PageCtx, ViewPackMode, reserve};
use super::demand::{PageDemand, PageMask};
use super::page_decoder::{PageDecoder, PageStage, prepare_stream_levels};
use super::{FlatLeaf, decide_view_pack_mode};
use crate::filter::compile::BytesPred;
use crate::selection::WindowSelection;
use plan::{PlainEvalPlan, plan_plain_eval};
use pred::{empty_comparison, is_dense_survival_pred, is_plain, keep_not_empty_zero_copy};
use scan::{eval_plain_chunked, eval_plain_selected_mask, walk_plain};
use sink::{ChunkViewSink, plain_view};

/// What [`FlatLeaf::eval_plain_bytes_rows`] makes of the rows it evaluates,
/// which it consumes either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlainEvalMode {
    /// Only the mask, as for a column only filtered.
    Consume,
    /// The mask and the views of the rows that pass, for a column read as
    /// views that is also output.
    Select,
}

/// Immutable per-call predicate configuration passed across page evaluators.
#[derive(Clone, Copy)]
pub(super) struct PlainEvalConfig<'a> {
    pub(super) pred: &'a BytesPred,
    pub(super) null_allowed: bool,
    pub(super) utf8: bool,
    pub(super) mode: PlainEvalMode,
    pub(super) want_empty: Option<bool>,
    pub(super) dense_survival: bool,
}

impl<'a> PlainEvalConfig<'a> {
    #[inline]
    fn new(pred: &'a BytesPred, null_allowed: bool, utf8: bool, mode: PlainEvalMode) -> Self {
        let want_empty = empty_comparison(pred);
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
        self.mode == PlainEvalMode::Select
    }
}

impl FlatLeaf {
    /// Evaluates one page slice of an open [`PageStage::Decompressing`] page
    /// using [`StreamSource`] and [`PageDemand`].
    fn eval_stream_page(
        &mut self,
        demand: PageDemand<'_>,
        cfg: PlainEvalConfig<'_>,
        out: &mut BitBufferBuilder,
        hits: &mut Vec<usize>,
    ) -> Result<()> {
        let k = demand.span;
        let select = cfg.select();
        {
            let Self {
                pages,
                page,
                values: decoder,
                scratch,
                batch,
                nullable,
                ..
            } = self;
            let page = page.as_mut().expect("caller guarantees Decompressing");
            let rows_left = page.rows_left();
            let PageStage::Decompressing {
                stream,
                levels,
                val_pos,
                deferred_value_skips,
                ..
            } = &mut page.stage
            else {
                unreachable!()
            };
            let tile_step = (stream.preferred_tile_bytes() * 2).clamp(64 << 10, 128 << 10);
            if *deferred_value_skips > 0 {
                let skip = std::mem::take(deferred_value_skips);
                skip_plain_bytes_streamed(pages, stream, val_pos, skip, tile_step)?;
            }

            match demand.mask {
                PageMask::All => {
                    let valid = if *nullable {
                        scratch.truncate(0);
                        let nulls = levels.decoder_mut().decode_validity(k, scratch)?;
                        (nulls > 0).then(|| scratch.as_slice())
                    } else {
                        None
                    };
                    let supply = page_supply(
                        stream.uncompressed_size().saturating_sub(*val_pos),
                        k,
                        rows_left,
                    );
                    let mut source = StreamSource::new(pages, stream, tile_step);
                    if let Some(want_empty) = cfg.want_empty {
                        *val_pos = if let Some(views) = decoder.as_views().filter(|_| select) {
                            let est = if want_empty { 0 } else { supply.min(16 << 10) };
                            walk_plain(
                                &mut source,
                                *val_pos,
                                k,
                                valid,
                                cfg.utf8,
                                out,
                                |avail, value| {
                                    let Some((start, len)) = value else {
                                        if cfg.null_allowed {
                                            views.push_null_view()?;
                                            batch.null(1);
                                        }
                                        return Ok(cfg.null_allowed);
                                    };
                                    let ok = (len == 0) == want_empty;
                                    if ok {
                                        views.push_direct_pack_bytes(
                                            &avail[start..start + len],
                                            est.max(len),
                                        )?;
                                        batch.valid(1);
                                    }
                                    Ok(ok)
                                },
                            )?
                        } else {
                            walk_plain(
                                &mut source,
                                *val_pos,
                                k,
                                valid,
                                cfg.utf8,
                                out,
                                |_, value| {
                                    Ok(value.map_or(cfg.null_allowed, |(_, len)| {
                                        (len == 0) == want_empty
                                    }))
                                },
                            )?
                        };
                    } else {
                        let mut sink = match decoder.as_views().filter(|_| select) {
                            Some(views) => {
                                let est = if cfg.dense_survival {
                                    supply
                                } else {
                                    supply.min(4096)
                                };
                                ChunkViewSink::DirectPack { views, est }
                            }
                            None => ChunkViewSink::None,
                        };
                        *val_pos = eval_plain_chunked(
                            &mut source,
                            *val_pos,
                            k,
                            valid,
                            cfg.pred,
                            cfg.null_allowed,
                            cfg.utf8,
                            &mut sink,
                            batch,
                            out,
                            hits,
                        )?;
                    }
                }
                PageMask::Narrowed {
                    active: active_sel,
                    dead_tail,
                } => {
                    let eval_rows = demand.active_rows();
                    debug_assert_eq!(eval_rows, active_sel.len());
                    let valid = if *nullable {
                        scratch.truncate(0);
                        let nulls = levels.decoder_mut().decode_validity(eval_rows, scratch)?;
                        (nulls > 0).then(|| scratch.as_slice())
                    } else {
                        None
                    };
                    let selected = active_sel.selected();
                    let mut sink = match decoder.as_views().filter(|_| select) {
                        Some(views) => {
                            let supply = page_supply(
                                stream.uncompressed_size().saturating_sub(*val_pos),
                                selected,
                                rows_left,
                            );
                            let (est, reserve_n) = if cfg.dense_survival {
                                (supply, selected)
                            } else {
                                (supply.min(4096), selected.min(64))
                            };
                            views.reserve_views(reserve_n)?;
                            ChunkViewSink::DirectPack { views, est }
                        }
                        None => ChunkViewSink::None,
                    };
                    let mut source = StreamSource::new(pages, stream, tile_step);
                    let (new_pos, deferred) = eval_plain_selected_mask(
                        &mut source,
                        *val_pos,
                        eval_rows,
                        active_sel,
                        valid,
                        cfg.pred,
                        cfg.null_allowed,
                        cfg.utf8,
                        &mut sink,
                        batch,
                        out,
                        hits,
                    )?;
                    if dead_tail > 0 {
                        out.append_n(dead_tail, false);
                    }
                    *val_pos = new_pos;
                    if !demand.is_page_tail {
                        *deferred_value_skips += deferred;
                    }
                }
                PageMask::Empty | PageMask::Clustered { .. } => unreachable!(),
            }
            page.advance(k);
        }

        self.retire_page_if_empty()?;
        Ok(())
    }

    /// Streams a large dense `= ''` / `<> ''` page in 64-128 KiB tiles directly
    /// into zero-copy views via `PendingViewBuffer`, sealing the page buffer
    /// once via [`Self::finish_tiled_zero_copy_page`].
    fn eval_tiled_empty_zero_copy(
        &mut self,
        header: &DataHeader,
        k: usize,
        want_empty: bool,
        cfg: PlainEvalConfig<'_>,
        out: &mut BitBufferBuilder,
    ) -> Result<bool> {
        let Some(mut stream) = self.pages.begin_decompress(&header.body)? else {
            return Ok(false);
        };
        let tile_step = (stream.preferred_tile_bytes() * 2).clamp(64 << 10, 128 << 10);
        let (mut levels, values_start) = prepare_stream_levels(
            &mut self.pages,
            &mut stream,
            header,
            self.nullable,
            &mut self.scratch_levels,
        )?;
        let mut pending = {
            let views = self.values.as_views().expect("checked above");
            views.reserve_views(k)?;
            views.begin_pending_page_buffer()?
        };
        let future_buf_idx = pending.index();
        let mut any_long = false;
        let end_pos = {
            let Self {
                pages,
                values: decoder,
                scratch,
                batch,
                nullable,
                ..
            } = self;
            let valid = if *nullable {
                scratch.truncate(0);
                let nulls = levels.decode_validity(k, scratch)?;
                (nulls > 0).then(|| scratch.as_slice())
            } else {
                None
            };
            let views = decoder.as_views().expect("checked above");
            let dst = views.views_mut();
            let mut source = StreamSource::new(pages, &mut stream, tile_step);
            walk_plain(
                &mut source,
                values_start,
                k,
                valid,
                cfg.utf8,
                out,
                |avail, value| {
                    let Some((start, len)) = value else {
                        if cfg.null_allowed {
                            dst.push(0);
                            batch.null(1);
                        }
                        return Ok(cfg.null_allowed);
                    };
                    let ok = (len == 0) == want_empty;
                    if ok {
                        any_long |= len > 12;
                        dst.push(plain_view(avail, start, len, future_buf_idx, start as u32));
                        batch.valid(1);
                    }
                    Ok(ok)
                },
            )?
        };
        pending.record_long(any_long);
        let keep = pending.any_long()
            && keep_not_empty_zero_copy(
                want_empty,
                end_pos - values_start,
                k,
                header.rows,
                stream.uncompressed_size(),
                false,
            );
        self.finish_tiled_zero_copy_page(
            header,
            stream,
            pending,
            values_start,
            end_pos,
            k,
            keep,
            keep,
        )?;
        Ok(true)
    }

    /// Evaluates one page slice of an open [`PageStage::Materialized`] page
    /// using [`SliceSource`] and [`PageDemand`]. Returns `Ok(false)` without
    /// advancing levels if the page is not `PLAIN` or exceeds `u32` view
    /// offsets.
    fn eval_loaded_page(
        &mut self,
        demand: PageDemand<'_>,
        cfg: PlainEvalConfig<'_>,
        out: &mut BitBufferBuilder,
        hits: &mut Vec<usize>,
    ) -> Result<bool> {
        let k = demand.span;
        let select = cfg.select();
        self.flush_deferred_value_skips()?;

        {
            let Self {
                page,
                values: decoder,
                scratch,
                batch,
                nullable,
                ..
            } = self;
            let page = page.as_mut().expect("materialized above");
            let page_total_rows = page.total_rows;
            let page_rows_left = page.rows_left();
            let data_page = page.as_materialized_mut().expect("materialized above");
            let (decoders, buffer) = data_page.pinned.split_mut();
            let Some((data, pos)) = decoder.plain_mut(decoders.values.as_mut()) else {
                return Ok(false);
            };
            // Guard `u32` view offsets BEFORE advancing `decoders.levels`.
            if matches!(demand.mask, PageMask::All)
                && cfg.want_empty.is_some()
                && select
                && decoder.as_views().is_some()
                && data_page
                    .values_start
                    .checked_add(data.len())
                    .is_none_or(|end| u32::try_from(end).is_err())
            {
                return Ok(false);
            }

            let eval_rows = demand.active_rows();
            let valid = if *nullable {
                scratch.truncate(0);
                let nulls = decoders.levels.decode_validity(eval_rows, scratch)?;
                (nulls > 0).then(|| scratch.as_slice())
            } else {
                None
            };

            let mut source = SliceSource::new(data);
            let (end, deferred) = match demand.mask {
                PageMask::All => {
                    if let Some(want_empty) = cfg.want_empty {
                        let end = if let Some(views) = decoder.as_views().filter(|_| select) {
                            let base = data_page.values_start;
                            debug_assert!(
                                base.checked_add(data.len())
                                    .is_some_and(|end| u32::try_from(end).is_ok())
                            );
                            let ctx = PageCtx {
                                buffer,
                                values_start: base,
                                id: data_page.id,
                                rows_left: page_rows_left,
                                pack_mode: ViewPackMode::Default,
                            };
                            let mut end = *pos;
                            views.page_views(&ctx, |dst, index| {
                                reserve(dst, k)?;
                                let mut long = false;
                                end = walk_plain(
                                    &mut source,
                                    *pos,
                                    k,
                                    valid,
                                    cfg.utf8,
                                    out,
                                    |avail, value| {
                                        let Some((start, len)) = value else {
                                            if cfg.null_allowed {
                                                dst.push(0);
                                                batch.null(1);
                                            }
                                            return Ok(cfg.null_allowed);
                                        };
                                        let ok = (len == 0) == want_empty;
                                        if ok {
                                            long |= len > 12;
                                            let at = (base + start) as u32;
                                            dst.push(plain_view(avail, start, len, index, at));
                                            batch.valid(1);
                                        }
                                        Ok(ok)
                                    },
                                )?;
                                Ok(Some(long))
                            })?;
                            if keep_not_empty_zero_copy(
                                want_empty,
                                end - *pos,
                                k,
                                page_total_rows,
                                buffer.bytes().len(),
                                data_page.shared_zero_copy,
                            ) && views.mark_page_kept(data_page.id)
                            {
                                data_page.shared_zero_copy = true;
                            }
                            end
                        } else {
                            walk_plain(&mut source, *pos, k, valid, cfg.utf8, out, |_, value| {
                                Ok(value
                                    .map_or(cfg.null_allowed, |(_, len)| (len == 0) == want_empty))
                            })?
                        };
                        (end, 0)
                    } else {
                        let ctx = PageCtx {
                            buffer,
                            values_start: data_page.values_start,
                            id: data_page.id,
                            rows_left: page_rows_left,
                            pack_mode: ViewPackMode::Default,
                        };
                        let supply =
                            page_supply(data.len().saturating_sub(*pos), k, page_rows_left);
                        let batch_start = batch.len();
                        let mut sink = match decoder.as_views().filter(|_| select) {
                            Some(views) => {
                                let est = if cfg.dense_survival {
                                    supply
                                } else {
                                    supply.min(4096)
                                };
                                ChunkViewSink::Adaptive {
                                    views,
                                    ctx: &ctx,
                                    est,
                                }
                            }
                            None => ChunkViewSink::None,
                        };
                        let end = eval_plain_chunked(
                            &mut source,
                            *pos,
                            k,
                            valid,
                            cfg.pred,
                            cfg.null_allowed,
                            cfg.utf8,
                            &mut sink,
                            batch,
                            out,
                            hits,
                        )?;
                        if select {
                            let passed = batch.len() - batch_start;
                            let budget = decoder
                                .as_views()
                                .map(|v| v.retention_budget())
                                .unwrap_or_default();
                            if decide_view_pack_mode(
                                true,
                                passed,
                                k,
                                page_total_rows,
                                data_page.shared_zero_copy,
                                buffer.len(),
                                budget,
                            ) == ViewPackMode::ZeroCopy
                                && decoder
                                    .as_views()
                                    .expect("checked above")
                                    .mark_page_kept(data_page.id)
                            {
                                data_page.shared_zero_copy = true;
                            }
                        }
                        (end, 0)
                    }
                }
                PageMask::Narrowed {
                    active: active_sel,
                    dead_tail,
                } => {
                    let selected = active_sel.selected();
                    let can_zero_copy = data_page
                        .values_start
                        .checked_add(data.len())
                        .is_some_and(|e| u32::try_from(e).is_ok());
                    let pack_mode = if select && can_zero_copy && cfg.dense_survival {
                        let budget = decoder
                            .as_views()
                            .map(|v| v.retention_budget())
                            .unwrap_or_default();
                        demand.view_pack_mode(
                            true,
                            page_total_rows,
                            data_page.shared_zero_copy,
                            buffer.len(),
                            budget,
                        )
                    } else {
                        ViewPackMode::DirectPack
                    };
                    let res = if select && pack_mode == ViewPackMode::ZeroCopy {
                        let base = data_page.values_start;
                        let ctx = PageCtx {
                            buffer,
                            values_start: base,
                            id: data_page.id,
                            rows_left: page_rows_left,
                            pack_mode: ViewPackMode::ZeroCopy,
                        };
                        let views = decoder.as_views().expect("views checked above");
                        let mut result = (*pos, 0usize);
                        let mut any_long = false;
                        views.page_views(&ctx, |dst, index| {
                            reserve(dst, selected)?;
                            let mut sink = ChunkViewSink::ZeroCopy {
                                dst,
                                base,
                                index,
                                long: false,
                            };
                            result = eval_plain_selected_mask(
                                &mut source,
                                *pos,
                                eval_rows,
                                active_sel,
                                valid,
                                cfg.pred,
                                cfg.null_allowed,
                                cfg.utf8,
                                &mut sink,
                                batch,
                                out,
                                hits,
                            )?;
                            let ChunkViewSink::ZeroCopy { long, .. } = sink else {
                                unreachable!();
                            };
                            any_long = long;
                            Ok(Some(long))
                        })?;
                        if any_long {
                            data_page.shared_zero_copy = true;
                        }
                        result
                    } else {
                        let mut sink = match decoder.as_views().filter(|_| select) {
                            Some(views) => {
                                let supply = page_supply(
                                    data.len().saturating_sub(*pos),
                                    selected,
                                    page_rows_left,
                                );
                                let (est, reserve_n) = if cfg.dense_survival {
                                    (supply, selected)
                                } else {
                                    (supply.min(4096), selected.min(64))
                                };
                                views.reserve_views(reserve_n)?;
                                ChunkViewSink::DirectPack { views, est }
                            }
                            None => ChunkViewSink::None,
                        };
                        eval_plain_selected_mask(
                            &mut source,
                            *pos,
                            eval_rows,
                            active_sel,
                            valid,
                            cfg.pred,
                            cfg.null_allowed,
                            cfg.utf8,
                            &mut sink,
                            batch,
                            out,
                            hits,
                        )?
                    };
                    if dead_tail > 0 {
                        out.append_n(dead_tail, false);
                    }
                    if demand.is_page_tail { (res.0, 0) } else { res }
                }
                PageMask::Empty | PageMask::Clustered { .. } => unreachable!(),
            };

            *pos = end;
            data_page.deferred_value_skips += deferred;
            page.advance(k);
        }

        self.retire_page_if_empty()?;
        Ok(true)
    }

    /// Evaluates a byte-array predicate `pred` on the active rows of `sel`
    /// while their pages are `PLAIN`, consuming the evaluated prefix.
    ///
    /// Returns `None`, having read no row, when the next page is not `PLAIN`
    /// (or, for [`PlainEvalMode::Select`], the column is not read as views);
    /// otherwise returns `(mask, array)` where `mask.len() <= sel.len()` is in
    /// full-window coordinates (with unselected rows cleared to `false`) and,
    /// in [`PlainEvalMode::Select`], `array` holds exactly the `mask.count_set()`
    /// passing rows.
    pub(super) fn eval_plain_bytes_rows(
        &mut self,
        sel: &WindowSelection,
        pred: &BytesPred,
        null_allowed: bool,
        utf8: bool,
        mode: PlainEvalMode,
    ) -> Result<Option<(Bitmap, Option<IrColumn>)>> {
        let cfg = PlainEvalConfig::new(pred, null_allowed, utf8, mode);
        if cfg.select() && self.values.as_views().is_none() {
            return Ok(None);
        }
        debug_assert_eq!(self.batch.len(), 0, "no read in progress");
        let n = sel
            .len()
            .min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        if n == 0 {
            return Ok(None);
        }
        if sel.is_empty() {
            let skipped = self.skip_rows(n)?;
            if skipped == 0 {
                return Ok(None);
            }
            let mut out = BitBufferBuilder::new(skipped);
            out.append_n(skipped, false);
            let mask = out.finish_bitmap();
            let array = if cfg.select() {
                Some(self.values.finish_ir(0, None)?)
            } else {
                None
            };
            return Ok(Some((mask, array)));
        }

        let sel_mask = sel.as_mask_slice().map(|m| m.subslice(0, n));
        let mut out = BitBufferBuilder::new(n);
        let mut hits: Vec<usize> = Vec::new();
        let mut done = 0usize;

        while done < n {
            if self.retire_page_if_empty()? {
                continue;
            }

            if let Some(page) = self.page.as_ref()
                && let Some(header) = page.unmaterialized_header()
            {
                if !is_plain(header) {
                    break;
                }
                let fp_left = page.rows_left();
                let span = fp_left.min(n - done);
                let is_decompressing = page.is_decompressing();
                let demand =
                    PageDemand::for_window(sel_mask, done, span, span == fp_left, false, true);
                if demand.is_empty() {
                    let s = self.skip_rows(span)?;
                    out.append_n(s, false);
                    done += s;
                    if s < span {
                        break;
                    }
                    continue;
                }
                if is_decompressing {
                    self.eval_stream_page(demand, cfg, &mut out, &mut hits)?;
                    done += span;
                    self.cursor_row += span as u64;
                    self.rows_left -= span as u64;
                    continue;
                }
                self.materialize_page()?;
                continue;
            }

            if self.page.is_none() {
                let Some(header) = self.next_data_page()? else {
                    break;
                };
                if header.rows == 0 {
                    continue;
                }
                // A page of another encoding, or a sparse page after a gap
                // of rows that were never read, is left to the reads that
                // know them.
                let gap = header
                    .location
                    .is_some_and(|loc| loc.first_row_index != self.cursor_row);
                if gap || !is_plain(&header) {
                    self.stashed = Some(header);
                    break;
                }

                let k = header.rows.min(n - done);
                let demand =
                    PageDemand::for_window(sel_mask, done, k, k == header.rows, false, true);
                if demand.is_empty() {
                    if demand.is_page_tail {
                        out.append_n(header.rows, false);
                        done += header.rows;
                        self.cursor_row += header.rows as u64;
                        self.rows_left -= header.rows as u64;
                        self.pages.record_page_skipped();
                        continue;
                    }
                    self.page = Some(PageDecoder::parsed(header, k, true));
                    out.append_n(k, false);
                    done += k;
                    self.cursor_row += k as u64;
                    self.rows_left -= k as u64;
                    break;
                }

                let plan = plan_plain_eval(
                    &header,
                    &demand,
                    self.pages.supports_streaming(&header.body),
                    sel_mask.is_some(),
                    cfg,
                );
                match plan {
                    PlainEvalPlan::StreamDirectPack => {
                        if self.open_plain_stream(header.clone())? {
                            continue;
                        }
                    }
                    PlainEvalPlan::StreamZeroCopyEmpty => {
                        let want_empty = cfg.want_empty.expect("StreamZeroCopyEmpty implies Some");
                        if self.eval_tiled_empty_zero_copy(&header, k, want_empty, cfg, &mut out)? {
                            done += k;
                            self.cursor_row += k as u64;
                            self.rows_left -= k as u64;
                            continue;
                        }
                    }
                    PlainEvalPlan::LoadFullPage => {}
                }
                self.load(&header)?;
                continue;
            }

            let page_rows = self.page.as_ref().expect("materialized above").rows_left();
            let k = (n - done).min(page_rows);
            let demand = PageDemand::for_window(sel_mask, done, k, k == page_rows, false, true);
            if demand.is_empty() {
                if demand.is_page_tail {
                    self.retire_page_now()?;
                    out.append_n(k, false);
                    done += k;
                    self.cursor_row += k as u64;
                    self.rows_left -= k as u64;
                    continue;
                }
                let s = self.skip_rows(k)?;
                out.append_n(s, false);
                done += s;
                if s < k {
                    break;
                }
                continue;
            }

            if !self.eval_loaded_page(demand, cfg, &mut out, &mut hits)? {
                break;
            }
            done += k;
            self.cursor_row += k as u64;
            self.rows_left -= k as u64;
        }

        if done == 0 {
            return Ok(None);
        }
        let mask = out.finish_bitmap();
        debug_assert_eq!(mask.len(), done);
        let array = if cfg.select() {
            let (len, nulls) = self.batch.take_ir();
            debug_assert_eq!(len, mask.count_set());
            Some(self.values.finish_selected_ir(len, nulls)?)
        } else {
            None
        };
        Ok(Some((mask, array)))
    }
}
