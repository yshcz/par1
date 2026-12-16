//! Bitmask-driven selective row decoding for [`RowAlignedLeaf`].
//!
//! Given a [`WindowSelection`] (all, none, or a narrowed `Mask`), inspects each
//! page's [`PageExtent`] first and chooses the cheapest path:
//!
//! 1. **Zero-selected page**: skip header/body entirely without decompression.
//! 2. **Deferred sparse dictionary resolution**: stage surviving dictionary
//!    index keys in `PendingSparseDict` without decoding the dictionary page.
//! 3. **Sparse `PLAIN` byte-array views (`DirectPack`)**: open a
//!    `DecompressingPage` (`StreamSource`) and stop decompressing as soon as
//!    the page's last selected row is read, skipping the dead tail.
//! 4. **Clustered runs (`avg_run >= 32`)**: skip unselected gaps and decode
//!    contiguous runs directly against the materialized [`PageSlot`].
//! 5. **Scattered masks**: delegate the whole page window to
//!    `DynValueDecoder::select_page` so encoding-specific kernels handle it in
//!    one pass.

use par1_format::errors::Result;
use par1_ir::IrColumn;
use par1_ir::bitmap::BitBuilder;
use par1_ir::schema::IrType;

use super::header::{GapOutcome, is_plain, no_row_read};
use super::row_aligned::{DefSink, RowAlignedLeaf, SkipMode, read_page_on};
use super::slot::{LevelsPage, PageSlot, PageStage, ParsedPage};
use super::sparse_dict::SparseDictHint;
use crate::col_ops::compact::compact_column_view;
use crate::selection::{MaskSlice, MaskSliceRuns, SelectionView, WindowSelection};
use crate::value::bytes::{page_supply, select_plain_views_direct_pack_from};
use crate::value::extent::{ExtentMask, PageExtent};
use crate::value::{Batch, BufMode, DynValueDecoder, MAX_RESERVE, MaskedStep, PageCtl, SelectCtl};

/// Minimum average selected run length before switching from masked value
/// decoding to per-run skip-and-decode across both flat and non-repeated nested
/// leaves (matches flat benchmark tuning).
pub(super) const CLUSTERED_RUN_MIN: usize = 32;

/// Decodes selected runs (`avg_run >= 32`) directly against a materialized
/// [`PageSlot`]. Returns `(consumed_in_page, short_read)`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal in-page clustered decode helper reusing caller scratch"
)]
fn read_page_clustered(
    page: &mut PageSlot,
    decoder: &mut dyn DynValueDecoder,
    scratch: &mut BitBuilder,
    batch: &mut Batch,
    nullable: bool,
    span: usize,
    runs: MaskSliceRuns<'_>,
    pack_mode: BufMode,
) -> Result<(usize, bool)> {
    let (all_valid, saved_levels) = if !nullable {
        (true, None)
    } else {
        let data = page
            .as_materialized_mut()
            .expect("caller guarantees Materialized stage");
        let levels = data.levels_mut();
        let saved = levels.clone();
        if levels.skip_max_runs(span)? == span {
            (true, Some(saved))
        } else {
            *levels = saved;
            (false, None)
        }
    };

    let mut pos = 0usize;
    let mut short_read = false;

    if all_valid {
        let total_rows = page.total_rows;
        let rows_consumed = &mut page.rows_consumed;
        let PageStage::Materialized(data) = &mut page.stage else {
            unreachable!("caller guarantees Materialized stage");
        };
        let (decoders, buffer) = data.pinned.split_mut();
        let mut ctx = PageCtl {
            buffer,
            values_start: data.values_start,
            id: data.id,
            rows_left: total_rows - *rows_consumed,
            buf_mode: pack_mode,
        };
        for run in runs {
            if run.start > pos {
                let gap = run.start - pos;
                decoder.skip(decoders.values.as_mut(), gap)?;
                *rows_consumed += gap;
                pos = run.start;
            }
            let run_len = run.end - run.start;
            ctx.rows_left = total_rows - *rows_consumed;
            let got = decoder.dense(decoders.values.as_mut(), &ctx, run_len)?;
            *rows_consumed += got;
            batch.valid(got);
            pos += got;
            if got < run_len {
                short_read = true;
                break;
            }
        }
        if !short_read && pos < span {
            let trail = span - pos;
            if trail < total_rows - *rows_consumed {
                decoder.skip(decoders.values.as_mut(), trail)?;
            }
            *rows_consumed += trail;
            pos = span;
        }
        if short_read && let Some(mut saved) = saved_levels {
            if pos > 0 {
                saved.skip(pos)?;
            }
            decoders.levels = saved;
        }
        debug_assert!(*rows_consumed <= total_rows);
        return Ok((pos, short_read));
    }

    for run in runs {
        if run.start > pos {
            let gap = run.start - pos;
            let decoders = page
                .as_materialized_mut()
                .expect("caller guarantees Materialized stage")
                .pinned
                .get_mut();
            let dense = decoders.levels.count_max(gap)?;
            if dense > 0 {
                decoder.skip(decoders.values.as_mut(), dense)?;
            }
            page.advance(gap);
            pos = run.start;
        }
        let run_len = run.end - run.start;
        let got = read_page_on(page, decoder, scratch, batch, true, run_len, pack_mode)?;
        pos += got;
        if got < run_len {
            short_read = true;
            break;
        }
    }
    if !short_read && pos < span {
        let trail = span - pos;
        if trail < page.rows_left() {
            let decoders = page
                .as_materialized_mut()
                .expect("caller guarantees Materialized stage")
                .pinned
                .get_mut();
            let dense = decoders.levels.count_max(trail)?;
            if dense > 0 {
                decoder.skip(decoders.values.as_mut(), dense)?;
            }
        }
        page.advance(trail);
        pos = span;
    }
    Ok((pos, short_read))
}

impl<S: DefSink> RowAlignedLeaf<S> {
    /// Selectively reads `sel` for a flat leaf (`Required` or `Bitmask`),
    /// returning `(selected_values, input_rows_consumed)`.
    pub(crate) fn read_selected_rows(
        &mut self,
        sel: &WindowSelection,
        data_type: &IrType,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)> {
        if self.core.is_null_only {
            let consumed = self.core.advance_null_only(sel.len(), sel.is_empty())?;
            let selected = sel.as_view().subslice(0, consumed).selected_count();
            return Ok((IrColumn::from_null(selected), consumed));
        }

        let full_mask = match sel.as_view() {
            SelectionView::All(n) => {
                let arr = self.read_rows_with(n, compact_views)?;
                let consumed = arr.len();
                return Ok((arr, consumed));
            }
            SelectionView::Empty(n) => {
                let skipped = self.core.skip_rows_deferred(n)?;
                let arr = self.core.values.finish_ir(None)?;
                debug_assert_eq!(arr.len(), 0);
                return Ok((arr, skipped));
            }
            SelectionView::Mask(mask) => mask,
        };

        let mut total = self.core.rows.clamp(full_mask.len());
        let mut full_mask = match SelectionView::from_mask_slice(full_mask.subslice(0, total)) {
            SelectionView::Empty(0) => return Ok((self.core.values.finish_ir(None)?, 0)),
            SelectionView::Empty(n) => {
                let skipped = self.core.skip_rows_deferred(n)?;
                return Ok((self.core.values.finish_ir(None)?, skipped));
            }
            SelectionView::All(n) => {
                let arr = self.read_rows_with(n, compact_views)?;
                let consumed = arr.len();
                return Ok((arr, consumed));
            }
            SelectionView::Mask(mask) => mask,
        };

        let max_rows = self.core.values.max_rows();
        if full_mask.selected() > max_rows {
            total = full_mask.prefix_for_selected(max_rows);
            full_mask = full_mask.subslice(0, total);
        }

        let reserve = full_mask.selected().min(MAX_RESERVE);
        self.core.values.reserve(reserve)?;
        self.core.batch.capacity = reserve;

        let clustered = sel.avg_run_len() >= CLUSTERED_RUN_MIN as f64;
        self.read_selected_mask(full_mask, total, data_type, compact_views, clustered)
    }

    fn read_selected_stream_page(
        &mut self,
        full_mask: MaskSlice<'_>,
        consumed: usize,
        span: usize,
        compact_views: bool,
        clustered: bool,
    ) -> Result<bool> {
        let page = self
            .core
            .page
            .as_mut()
            .expect("caller guarantees Decompressing");
        let page_rows_left = page.rows_left();
        let total_rows = page.total_rows;
        let PageStage::Decompressing(stream) = &mut page.stage else {
            return Ok(false);
        };
        if !is_plain(&stream.header) {
            return Ok(false);
        }
        let page_bytes = stream.uncompressed_size();

        let is_page_tail = span == page_rows_left;
        let demand = PageExtent::classify(
            SelectionView::from_mask_slice(full_mask),
            consumed,
            span,
            is_page_tail,
            clustered,
            true,
        );
        debug_assert!(!demand.is_hole());

        let Some(views) = self.core.values.as_views() else {
            return Ok(false);
        };
        if views.extent_buf_mode(&demand, None, compact_views, total_rows, page_bytes)
            != BufMode::Pack
        {
            return Ok(false);
        }

        let active = match demand.mask {
            ExtentMask::Masked { active, .. } => active,
            ExtentMask::Full => full_mask.subslice(consumed, span),
            ExtentMask::Hole | ExtentMask::Runs { .. } => {
                unreachable!("caller verifies any_in and classify sets need_selected_count = true")
            }
        };
        let bounds = active.selected_bounds().expect("caller verifies any_in");
        let selected = active.selected();
        let lead = bounds.start;
        let active_end = bounds.end;
        let trail_rows = span - active_end;
        let sub_active = if lead == 0 && active_end == active.len() {
            active
        } else {
            active.subslice(lead, active_end - lead)
        };

        let tile_step = stream.read_tile_step();
        stream.flush_skips(lead, &self.core.levels, tile_step)?;
        views.reserve_views(selected)?;
        let est = page_supply(
            page_bytes.saturating_sub(stream.values_start),
            selected,
            total_rows,
        );
        let (level_dec, mut source, val_pos) = stream.split_for_read(tile_step);
        select_plain_views_direct_pack_from(
            S::HAS_LEVELS,
            level_dec,
            &mut source,
            val_pos,
            &sub_active,
            self.core.levels.bits_mut(),
            &mut self.core.batch,
            views,
            est,
        )?;
        if trail_rows > 0 && !is_page_tail {
            stream.defer_trailing_rows(trail_rows, &self.core.levels)?;
        }
        self.core.advance_open_page(span)?;
        Ok(true)
    }

    fn collect_selected_dict_keys(
        &mut self,
        full_mask: MaskSlice<'_>,
        consumed: usize,
        span: usize,
        dict_len: usize,
    ) -> Result<bool> {
        let page_rows_left = self
            .core
            .page
            .as_ref()
            .expect("DictKeysOpened page present")
            .rows_left();
        let is_page_tail = span == page_rows_left;
        let page_mask = full_mask.subslice(consumed, span);
        let selected_in_span = page_mask.selected();
        if self
            .core
            .batch
            .len()
            .saturating_add(self.core.pending_dict.len())
            .saturating_add(selected_in_span)
            > self.core.values.max_rows()
        {
            return Ok(false);
        }
        let dead_tail = if is_page_tail {
            page_mask
                .last_selected_row()
                .map_or(span, |last| span - (last + 1))
        } else {
            0
        };
        let active_span = span - dead_tail;
        let bound = dict_len as u32;
        let mut pos = 0usize;
        for run in full_mask.runs_in(consumed, active_span) {
            if run.start > pos {
                skip_dict_gap(&mut self.core, run.start - pos, S::HAS_LEVELS)?;
            }
            self.sink
                .collect_dict_run(&mut self.core, run.end - run.start, bound)?;
            pos = run.end;
        }
        if pos < active_span {
            skip_dict_gap(&mut self.core, active_span - pos, S::HAS_LEVELS)?;
        }
        self.core.advance_open_page(span)?;
        Ok(true)
    }

    fn read_selected_mask(
        &mut self,
        full_mask: MaskSlice<'_>,
        total: usize,
        data_type: &IrType,
        compact_views: bool,
        clustered: bool,
    ) -> Result<(IrColumn, usize)> {
        let mut consumed = 0usize;
        let need_view_pack_count = compact_views && self.core.values.as_views().is_some();
        let sparse_hint = SparseDictHint {
            compact_views,
            selected_rows: full_mask.selected(),
            window_rows: total,
            initial_rows_left: self.core.rows.left,
        };
        let prefer_cached = !compact_views;
        self.core.pending_dict.clear();

        while consumed < total {
            if self.core.retire_page_if_empty()? {
                continue;
            }

            if self.core.page.is_none() {
                let Some(header) = self.core.stream.next_data_page()? else {
                    if self.core.stream.is_sparse() && !full_mask.any_in(consumed, total - consumed)
                    {
                        consumed += self
                            .core
                            .skip_rows_with(total - consumed, SkipMode::FLAT_EAGER)?;
                    }
                    break;
                };
                let header = match self.core.stream.step_gap(
                    header,
                    self.core.rows.cursor,
                    total - consumed,
                    false,
                    true,
                    |gap_in_win| !full_mask.any_in(consumed, gap_in_win),
                )? {
                    GapOutcome::Aligned(h) => h,
                    GapOutcome::Covered(adv) => {
                        self.core.rows.advance(adv);
                        consumed += adv;
                        break;
                    }
                    GapOutcome::Crossed { header, gap } => {
                        self.core.rows.advance(gap);
                        consumed += gap;
                        header
                    }
                };
                if header.rows == 0 {
                    continue;
                }
                self.core.page = Some(PageSlot::parsed(header, 0, true));
                continue;
            }

            if let Some(page) = self.core.page.as_ref()
                && !page.is_materialized()
            {
                let page_rows_left = page.rows_left();
                let span = page_rows_left.min(total - consumed);
                if !full_mask.any_in(consumed, span) {
                    let s = self.core.skip_rows_with(span, SkipMode::FLAT_EAGER)?;
                    consumed += s;
                    if s < span {
                        break;
                    }
                    continue;
                }
                let supports_sparse = self.core.values.supports_sparse_dict();
                match &page.stage {
                    PageStage::DictKeysOpened(_) => {
                        if let Some(dict_len) =
                            sparse_hint.dict_len(&self.core.stream.dictionary, supports_sparse)
                            && self
                                .collect_selected_dict_keys(full_mask, consumed, span, dict_len)?
                        {
                            consumed += span;
                            continue;
                        }
                        self.core.flush_pending_dict(prefer_cached, true)?;
                    }
                    PageStage::Parsed(ParsedPage { header, .. })
                    | PageStage::LevelsOpened(LevelsPage { header, .. }) => {
                        if let Some(dict_len) = sparse_hint.dict_len_for_header(
                            header,
                            &self.core.stream.dictionary,
                            supports_sparse,
                        ) {
                            let old = self.core.page.take().expect("checked");
                            let rows_consumed = old.rows_consumed;
                            let (PageStage::Parsed(ParsedPage { header, .. })
                            | PageStage::LevelsOpened(LevelsPage { header, .. })) = old.stage
                            else {
                                unreachable!()
                            };
                            self.core
                                .load_dict_keys_only(header, rows_consumed, dict_len)?;
                            continue;
                        }
                        let stream_candidate = compact_views
                            && is_plain(header)
                            && self.core.stream.pages.supports_streaming(&header.body)
                            && header.body.uncompressed_size() >= (16 << 10);
                        self.core.flush_pending_dict(prefer_cached, true)?;
                        if stream_candidate && let Some(views) = self.core.values.as_views() {
                            let page = self.core.page.as_ref().expect("checked");
                            let header = page.unmaterialized_header().expect("checked");
                            let demand = PageExtent::classify(
                                SelectionView::from_mask_slice(full_mask),
                                consumed,
                                span,
                                span == page_rows_left,
                                clustered,
                                true,
                            );
                            if views.extent_buf_mode(
                                &demand,
                                None,
                                true,
                                header.rows,
                                header.body.uncompressed_size(),
                            ) == BufMode::Pack
                            {
                                let header = header.clone();
                                let rows_consumed = page.rows_consumed;
                                if self.core.open_plain_stream_at(header, rows_consumed)? {
                                    continue;
                                }
                            }
                        }
                    }
                    PageStage::Decompressing(_) => {
                        self.core.flush_pending_dict(prefer_cached, true)?;
                        if need_view_pack_count
                            && self.read_selected_stream_page(
                                full_mask,
                                consumed,
                                span,
                                compact_views,
                                clustered,
                            )?
                        {
                            consumed += span;
                            continue;
                        }
                    }
                    PageStage::Materialized(_) => unreachable!("checked !is_materialized"),
                }
                self.core.materialize_page()?;
                continue;
            }

            self.core.flush_pending_dict(prefer_cached, true)?;
            let page_rows = self
                .core
                .page
                .as_ref()
                .expect("materialized above")
                .rows_left();
            let span = page_rows.min(total - consumed);
            let demand = PageExtent::classify(
                SelectionView::from_mask_slice(full_mask),
                consumed,
                span,
                span == page_rows,
                clustered,
                need_view_pack_count,
            );
            if demand.is_hole() {
                let s = self.core.skip_rows_with(span, SkipMode::FLAT_EAGER)?;
                consumed += s;
                if s < span {
                    break;
                }
                continue;
            }

            self.core.flush_deferred_value_skips()?;
            let (total_rows, page_id, page_bytes) = {
                let page = self.core.page.as_mut().expect("materialized above");
                let total_rows = page.total_rows;
                let data = page.as_materialized_mut().expect("materialized above");
                (total_rows, data.id, data.buffer().len())
            };
            let pack_mode = self.choose_extent_buf_mode(
                &demand,
                page_id,
                compact_views,
                total_rows,
                page_bytes,
            );

            if matches!(demand.mask, ExtentMask::Full) {
                let got = self.sink.read_page(&mut self.core, demand.len, pack_mode)?;
                consumed += got;
                self.core.rows.advance(got);
                self.core.retire_page_if_empty()?;
                if got < demand.len {
                    break;
                }
                continue;
            }

            if clustered {
                let tail_rows = demand.dead_tail();
                let active_span = demand.len - tail_rows;
                let runs = demand
                    .clustered_runs(active_span)
                    .expect("non-empty non-All clustered demand");
                let page = self.core.page.as_mut().expect("materialized above");
                let (got, short_read) = read_page_clustered(
                    page,
                    self.core.values.as_mut(),
                    self.core.levels.bits_mut(),
                    &mut self.core.batch,
                    S::HAS_LEVELS,
                    active_span,
                    runs,
                    pack_mode,
                )?;
                if got > 0 {
                    consumed += got;
                    self.core.rows.advance(got);
                    self.core.retire_page_if_empty()?;
                }
                if short_read {
                    break;
                }
                if tail_rows > 0 {
                    debug_assert!(demand.is_page_tail);
                    self.core.advance_open_page(tail_rows)?;
                    consumed += tail_rows;
                }
                continue;
            }

            let ExtentMask::Masked {
                active: page_mask,
                dead_tail,
            } = demand.mask
            else {
                unreachable!("scattered path computes Narrowed demand");
            };
            let active_span = demand.active_rows();
            debug_assert_eq!(active_span, page_mask.len());

            let outcome = {
                let core = &mut self.core;
                let page = core.page.as_mut().expect("materialized above");
                let page_rows_left = page.rows_left();
                let data = page.as_materialized_mut().expect("materialized above");
                let (decoders, buffer) = data.pinned.split_mut();
                let page_ctx = PageCtl {
                    buffer,
                    values_start: data.values_start,
                    id: data.id,
                    rows_left: page_rows_left,
                    buf_mode: pack_mode,
                };
                let mut select_ctx = SelectCtl {
                    nullable: S::HAS_LEVELS,
                    levels: &mut decoders.levels,
                    page: &page_ctx,
                    sel: &page_mask,
                    scratch: core.levels.bits_mut(),
                    scratch_keys: &mut core.scratch_keys,
                    batch: &mut core.batch,
                };
                core.values
                    .select_page(decoders.values.as_mut(), &mut select_ctx)?
            };

            match outcome {
                MaskedStep::Done(consumed_rows) => {
                    if consumed_rows > 0 {
                        self.core.advance_open_page(consumed_rows)?;
                        consumed += consumed_rows;
                    }
                    if consumed_rows < active_span {
                        break;
                    }
                    if dead_tail > 0 {
                        debug_assert!(demand.is_page_tail);
                        self.core.advance_open_page(dead_tail)?;
                        consumed += dead_tail;
                    }
                }
                MaskedStep::Fallback => {
                    if self.core.batch.len() > 0 {
                        break;
                    }
                    let bounds = page_mask.selected_bounds().expect("non-empty page_mask");
                    if bounds.start > 0 {
                        let s = self
                            .core
                            .skip_rows_with(bounds.start, SkipMode::FLAT_EAGER)?;
                        consumed += s;
                        if s < bounds.start {
                            break;
                        }
                    }
                    let active_len = bounds.end - bounds.start;
                    let got = self
                        .sink
                        .read_page(&mut self.core, active_len, BufMode::Auto)?;
                    consumed += got;
                    self.core.rows.advance(got);
                    self.core.retire_page_if_empty()?;
                    let raw = self.core.finish_batch(false, true)?;
                    let active_sel =
                        SelectionView::from_mask_slice(page_mask.subslice(bounds.start, got));
                    let compacted = compact_column_view(raw, data_type, active_sel)?;
                    if got == active_len {
                        let trail = demand.len - bounds.end;
                        if trail > 0 {
                            if demand.is_page_tail {
                                self.core.advance_open_page(trail)?;
                                consumed += trail;
                            } else {
                                consumed +=
                                    self.core.skip_rows_with(trail, SkipMode::FLAT_EAGER)?;
                            }
                        }
                    }
                    return Ok((compacted, consumed));
                }
            }
        }

        let retain_cursor = self.core.rows.left > 0;
        self.core.flush_pending_dict(prefer_cached, retain_cursor)?;
        if consumed == 0 && total > 0 {
            return Err(no_row_read(self.core.rows.left));
        }
        let arr = self.core.finish_batch(compact_views, true)?;
        Ok((arr, consumed))
    }
}

#[inline]
fn skip_dict_gap(
    core: &mut super::row_aligned::LeafCore,
    gap: usize,
    nullable: bool,
) -> Result<()> {
    let PageStage::DictKeysOpened(dk) = &mut core.page.as_mut().expect("open page").stage else {
        unreachable!("caller verified DictKeysOpened");
    };
    let dense = if nullable {
        dk.pinned.get_mut().levels.count_max(gap)?
    } else {
        gap
    };
    if dense > 0 {
        dk.skip_values(dense)?;
    }
    Ok(())
}
