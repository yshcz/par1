//! Bitmask-driven selective row decoding for [`FlatLeaf`].
//!
//! Given a [`WindowSelection`] (all, none, or a narrowed `Mask`), inspects each
//! page's [`PageExtent`] first and chooses the cheapest path:
//!
//! 1. **Zero-selected page**: skip header/body entirely without decompression.
//! 2. **Sparse `PLAIN` byte-array views (`DirectPack`)**: open a
//!    `DecompressingPage` (`StreamSource`) and stop decompressing as soon as
//!    the page's last selected row is read, skipping the dead tail.
//! 3. **Clustered runs (`avg_run >= 32`)**: skip unselected gaps and decode
//!    contiguous runs directly against the materialized [`PageDecoder`].
//! 4. **Scattered masks**: delegate the whole page window to
//!    [`ValueDecoder::select_page`] so encoding-specific kernels (dictionary
//!    select, `BYTE_STREAM_SPLIT` plane gather, `PLAIN` run scan) handle it in
//!    one pass.

use par1_format::errors::{ParquetError, Result};
use par1_ir::IrColumn;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::schema::IrType;

use super::page::{LevelsPage, PageDecoder, PageStage, ParsedPage, is_plain, sparse_page_mismatch};
use super::{FlatLeaf, read_page_on};
use crate::compact::compact_column_view;
use crate::selection::{MaskSlice, MaskSliceRuns, SelectionView, WindowSelection};
use crate::value::bytes::{page_supply, select_plain_views_direct_pack_from};
use crate::value::dict_filter::is_dict_encoding;
use crate::value::extent::{ExtentMask, PageExtent};
use crate::value::{
    Batch, BufMode, DynValueDecoder, MAX_RESERVE, MaskedStep, PageCtl, PendingSparseDict, SelectCtl,
};

/// Decodes selected runs (`avg_run >= 32`) directly against the materialized
/// [`PageDecoder`], avoiding per-run [`FlatLeaf`] skip/read round-trips.
///
/// Returns `(consumed_in_page, short_read)`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal in-page clustered decode helper reusing caller scratch"
)]
fn read_page_clustered(
    page: &mut PageDecoder,
    decoder: &mut dyn DynValueDecoder,
    scratch: &mut BitBufferBuilder,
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

impl FlatLeaf {
    pub(super) fn read_selected_rows(
        &mut self,
        sel: &WindowSelection,
        data_type: &IrType,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)> {
        let full_mask = match sel.as_view() {
            SelectionView::All(n) => {
                let arr = self.read_rows_with(n, compact_views)?;
                let consumed = arr.len();
                return Ok((arr, consumed));
            }
            SelectionView::Empty(n) => {
                let skipped = self.skip_rows_deferred(n)?;
                let arr = self.values.finish_ir(None)?;
                debug_assert_eq!(arr.len(), 0);
                return Ok((arr, skipped));
            }
            SelectionView::Mask(mask) => mask,
        };

        let mut total = self.rows.clamp(full_mask.len());
        let mut full_mask = match SelectionView::from_mask_slice(full_mask.subslice(0, total)) {
            SelectionView::Empty(0) => return Ok((self.values.finish_ir(None)?, 0)),
            SelectionView::Empty(n) => {
                let skipped = self.skip_rows_deferred(n)?;
                return Ok((self.values.finish_ir(None)?, skipped));
            }
            SelectionView::All(n) => {
                let arr = self.read_rows_with(n, compact_views)?;
                let consumed = arr.len();
                return Ok((arr, consumed));
            }
            SelectionView::Mask(mask) => mask,
        };

        let max_rows = self.values.max_rows();
        if full_mask.selected() > max_rows {
            total = full_mask.prefix_for_selected(max_rows);
            full_mask = full_mask.subslice(0, total);
        }

        let reserve = full_mask.selected().min(MAX_RESERVE);
        self.values.reserve(reserve)?;
        self.batch.capacity = reserve;

        let clustered = sel.avg_run_len() >= 32.0;
        self.read_selected_mask(full_mask, total, data_type, compact_views, clustered)
    }

    /// Finishes a selective read, compacting sparse view buffers only with
    /// `compact_views`. Without it the array keeps the buffers a dense
    /// [`Self::read_rows`] of the same rows would.
    fn finish_selected(
        &mut self,
        len: usize,
        nulls: Option<par1_ir::Validity>,
        compact_views: bool,
    ) -> Result<IrColumn> {
        let col = if compact_views {
            self.values.finish_selected_ir(nulls)?
        } else {
            self.values.finish_ir(nulls)?
        };
        debug_assert_eq!(col.len(), len);
        Ok(col)
    }

    fn flush_pending_dict(
        &mut self,
        pending_dict: &mut PendingSparseDict,
        compact_views: bool,
        retain_cursor: bool,
    ) -> Result<()> {
        pending_dict.flush(
            self.values.as_mut(),
            &mut self.pages,
            &mut self.dictionary,
            &mut self.batch,
            !compact_views,
            retain_cursor,
        )
    }

    /// Decodes a selected window directly from an open
    /// [`PageStage::Decompressing`] `PLAIN` byte-array page in `DirectPack`
    /// mode, flushing only up to the last selected row in this window and
    /// deferring trailing unselected rows without decompressing the dead tail.
    fn read_selected_stream_page(
        &mut self,
        full_mask: MaskSlice<'_>,
        consumed: usize,
        span: usize,
        compact_views: bool,
        clustered: bool,
    ) -> Result<bool> {
        let page = self.page.as_mut().expect("caller guarantees Decompressing");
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

        let Some(views) = self.values.as_views() else {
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
        stream.flush_skips(lead, &self.levels, tile_step)?;
        views.reserve_views(selected)?;
        let est = page_supply(
            page_bytes.saturating_sub(stream.values_start),
            selected,
            total_rows,
        );
        let nullable = self.levels.is_nullable();
        let (level_dec, mut source, val_pos) = stream.split_for_read(tile_step);
        select_plain_views_direct_pack_from(
            nullable,
            level_dec,
            &mut source,
            val_pos,
            &sub_active,
            self.levels.bits_mut(),
            &mut self.batch,
            views,
            est,
        )?;
        if trail_rows > 0 && !is_page_tail {
            stream.defer_trailing_rows(trail_rows, &self.levels)?;
        }
        self.advance_open_page(span)?;
        Ok(true)
    }

    /// Returns the dictionary entry count if this chunk qualifies for deferred
    /// sparse dictionary resolution for a selective window with
    /// `window_selected` surviving rows out of `window_rows` (with
    /// `initial_rows_left` rows remaining in the chunk at window start).
    fn sparse_dict_len(
        &self,
        compact_views: bool,
        window_selected: usize,
        window_rows: usize,
        initial_rows_left: u64,
    ) -> Option<usize> {
        if !compact_views || !self.values.supports_sparse_dict() {
            return None;
        }
        self.dictionary
            .sparse_dict_len(window_selected, window_rows, initial_rows_left)
    }

    /// Collects surviving dictionary keys and validity for `span` rows of a
    /// [`PageStage::DictKeysOpened`] page into `pending` without decoding the
    /// dictionary page. Returns `Ok(false)` when `max_rows` would be exceeded.
    fn collect_selected_dict_keys(
        &mut self,
        full_mask: MaskSlice<'_>,
        consumed: usize,
        span: usize,
        dict_len: usize,
        pending: &mut PendingSparseDict,
    ) -> Result<bool> {
        let page_rows_left = self
            .page
            .as_ref()
            .expect("DictKeysOpened page present")
            .rows_left();
        let is_page_tail = span == page_rows_left;
        let page_mask = full_mask.subslice(consumed, span);
        let selected_in_span = page_mask.selected();
        if self
            .batch
            .len()
            .saturating_add(pending.len())
            .saturating_add(selected_in_span)
            > self.values.max_rows()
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
        let nullable = self.levels.is_nullable();
        let page = self.page.as_mut().expect("DictKeysOpened page present");
        let PageStage::DictKeysOpened(dk) = &mut page.stage else {
            unreachable!("caller verified DictKeysOpened");
        };
        let mut pos = 0usize;
        for run in full_mask.runs_in(consumed, active_span) {
            if run.start > pos {
                let gap = run.start - pos;
                let dense = self
                    .levels
                    .count_valid(&mut dk.pinned.get_mut().levels, gap)?;
                if dense > 0 {
                    dk.skip_values(dense)?;
                }
            }
            let (levels, indices, values_consumed) = dk.split_mut();
            let run_len = run.end - run.start;
            if !nullable {
                indices.decode_checked(run_len, bound, &mut pending.keys)?;
                *values_consumed += run_len;
                pending.push_valid(run_len);
            } else {
                let k = levels.skip_max_runs(run_len)?;
                if k == run_len {
                    indices.decode_checked(run_len, bound, &mut pending.keys)?;
                    *values_consumed += run_len;
                    pending.push_valid(run_len);
                } else {
                    if k > 0 {
                        indices.decode_checked(k, bound, &mut pending.keys)?;
                        *values_consumed += k;
                        pending.push_valid(k);
                    }
                    let rem = run_len - k;
                    let scratch = self.levels.bits_mut();
                    scratch.truncate(0);
                    let nulls = levels.decode_validity(rem, scratch)?;
                    let valid = rem - nulls;
                    if valid > 0 {
                        indices.decode_checked(valid, bound, &mut pending.keys)?;
                        *values_consumed += valid;
                    }
                    if nulls == 0 {
                        pending.push_valid(rem);
                    } else if valid == 0 {
                        pending.push_nulls(rem);
                    } else {
                        pending.push_bits(scratch.as_slice(), rem);
                    }
                }
            }
            pos = run.end;
        }
        if pos < active_span {
            let trail = active_span - pos;
            let dense = self
                .levels
                .count_valid(&mut dk.pinned.get_mut().levels, trail)?;
            if dense > 0 {
                dk.skip_values(dense)?;
            }
        }
        self.advance_open_page(span)?;
        Ok(true)
    }

    /// Page-level selective decode for both clustered (`avg_run >= 32`,
    /// in-page run loop) and scattered (`avg_run < 32`, `select_page`) masks:
    /// skips whole unselected pages without decompression, chooses
    /// `ZeroCopy` vs `DirectPack` view ownership once per page slice, and
    /// stops immediately on any short read.
    fn read_selected_mask(
        &mut self,
        full_mask: MaskSlice<'_>,
        total: usize,
        data_type: &IrType,
        compact_views: bool,
        clustered: bool,
    ) -> Result<(IrColumn, usize)> {
        let mut consumed = 0usize;
        let need_view_pack_count = compact_views && self.values.as_views().is_some();
        let window_selected = full_mask.selected();
        let initial_rows_left = self.rows.left;
        let mut pending_dict = PendingSparseDict::default();

        while consumed < total {
            if self.retire_page_if_empty()? {
                continue;
            }

            if self.page.is_none() {
                let Some(header) = self.next_data_page()? else {
                    if self.pages.is_sparse() && !full_mask.any_in(consumed, total - consumed) {
                        consumed += self.skip_rows(total - consumed)?;
                    }
                    break;
                };
                if let Some(loc) = header.location {
                    if loc.first_row_index > self.rows.cursor {
                        let gap = usize::try_from(loc.first_row_index - self.rows.cursor)
                            .unwrap_or(usize::MAX);
                        let gap_in_win = gap.min(total - consumed);
                        if full_mask.any_in(consumed, gap_in_win) {
                            return Err(sparse_page_mismatch(loc, self.rows.cursor));
                        }
                        self.stashed = Some(header);
                        let s = self.skip_rows(gap_in_win)?;
                        consumed += s;
                        if s < gap_in_win {
                            break;
                        }
                        continue;
                    } else if loc.first_row_index < self.rows.cursor {
                        return Err(sparse_page_mismatch(loc, self.rows.cursor));
                    }
                }
                if header.rows == 0 {
                    continue;
                }
                self.page = Some(PageDecoder::parsed(header, 0, true));
                continue;
            }

            if let Some(page) = self.page.as_ref()
                && !page.is_materialized()
            {
                let page_rows_left = page.rows_left();
                let span = page_rows_left.min(total - consumed);
                if !full_mask.any_in(consumed, span) {
                    let s = self.skip_rows(span)?;
                    consumed += s;
                    if s < span {
                        break;
                    }
                    continue;
                }
                match &page.stage {
                    PageStage::DictKeysOpened(_) => {
                        if let Some(dict_len) = self.sparse_dict_len(
                            compact_views,
                            window_selected,
                            total,
                            initial_rows_left,
                        ) && self.collect_selected_dict_keys(
                            full_mask,
                            consumed,
                            span,
                            dict_len,
                            &mut pending_dict,
                        )? {
                            consumed += span;
                            continue;
                        }
                        self.flush_pending_dict(&mut pending_dict, compact_views, true)?;
                    }
                    PageStage::Parsed(ParsedPage { header, .. })
                    | PageStage::LevelsOpened(LevelsPage { header, .. }) => {
                        if is_dict_encoding(header.encoding)
                            && self
                                .sparse_dict_len(
                                    compact_views,
                                    window_selected,
                                    total,
                                    initial_rows_left,
                                )
                                .is_some()
                        {
                            let old = self.page.take().expect("checked");
                            let rows_consumed = old.rows_consumed;
                            let (PageStage::Parsed(ParsedPage { header, .. })
                            | PageStage::LevelsOpened(LevelsPage { header, .. })) = old.stage
                            else {
                                unreachable!()
                            };
                            self.load_dict_keys_only(header, rows_consumed)?;
                            continue;
                        }
                        let stream_candidate = compact_views
                            && is_plain(header)
                            && self.pages.supports_streaming(&header.body)
                            && header.body.uncompressed_size() >= (16 << 10);
                        self.flush_pending_dict(&mut pending_dict, compact_views, true)?;
                        if stream_candidate && let Some(views) = self.values.as_views() {
                            let page = self.page.as_ref().expect("checked");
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
                                if self.open_plain_stream_at(header, rows_consumed)? {
                                    continue;
                                }
                            }
                        }
                    }
                    PageStage::Decompressing(_) => {
                        self.flush_pending_dict(&mut pending_dict, compact_views, true)?;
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
                self.materialize_page()?;
                continue;
            }

            self.flush_pending_dict(&mut pending_dict, compact_views, true)?;
            let page_rows = self.page.as_ref().expect("materialized above").rows_left();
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
                let s = self.skip_rows(span)?;
                consumed += s;
                if s < span {
                    break;
                }
                continue;
            }

            self.flush_deferred_value_skips()?;
            let pack_mode = {
                let page = self.page.as_mut().expect("materialized above");
                let total_rows = page.total_rows;
                let data = page.as_materialized_mut().expect("materialized above");
                let (page_id, page_bytes) = (data.id, data.buffer().len());
                match self.values.as_views() {
                    Some(views) if compact_views => {
                        views.acquire_extent_buf_mode(&demand, page_id, total_rows, page_bytes)
                    }
                    Some(views) => {
                        views.mark_page_shared(page_id);
                        BufMode::Auto
                    }
                    None => {
                        if !compact_views {
                            self.shared_page = Some(page_id);
                        }
                        BufMode::Auto
                    }
                }
            };

            // Fast path when every row in the page slice is selected.
            if matches!(demand.mask, ExtentMask::Full) {
                let got = self.read_page(demand.len, pack_mode)?;
                consumed += got;
                self.rows.advance(got);
                self.retire_page_if_empty()?;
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
                let nullable = self.levels.is_nullable();
                let page = self.page.as_mut().expect("materialized above");
                let (got, short_read) = read_page_clustered(
                    page,
                    self.values.as_mut(),
                    self.levels.bits_mut(),
                    &mut self.batch,
                    nullable,
                    active_span,
                    runs,
                    pack_mode,
                )?;
                if got > 0 {
                    consumed += got;
                    self.rows.advance(got);
                    self.retire_page_if_empty()?;
                }
                if short_read {
                    break;
                }
                if tail_rows > 0 {
                    debug_assert!(demand.is_page_tail);
                    self.advance_open_page(tail_rows)?;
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
                let nullable = self.levels.is_nullable();
                let page = self.page.as_mut().expect("materialized above");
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
                    nullable,
                    levels: &mut decoders.levels,
                    page: &page_ctx,
                    sel: &page_mask,
                    scratch: self.levels.bits_mut(),
                    scratch_keys: &mut self.scratch_keys,
                    batch: &mut self.batch,
                };
                self.values
                    .select_page(decoders.values.as_mut(), &mut select_ctx)?
            };

            match outcome {
                MaskedStep::Done(consumed_rows) => {
                    if consumed_rows > 0 {
                        self.advance_open_page(consumed_rows)?;
                        consumed += consumed_rows;
                    }
                    if consumed_rows < active_span {
                        break;
                    }
                    if dead_tail > 0 {
                        debug_assert!(demand.is_page_tail);
                        self.advance_open_page(dead_tail)?;
                        consumed += dead_tail;
                    }
                }
                MaskedStep::Fallback => {
                    // If earlier pages already populated `self.batch`, end the
                    // batch at this page boundary as a short read.
                    if self.batch.len() > 0 {
                        break;
                    }
                    let bounds = page_mask.selected_bounds().expect("non-empty page_mask");
                    if bounds.start > 0 {
                        let s = self.skip_rows(bounds.start)?;
                        consumed += s;
                        if s < bounds.start {
                            break;
                        }
                    }
                    let active_len = bounds.end - bounds.start;
                    let got = self.read_page(active_len, BufMode::Auto)?;
                    consumed += got;
                    self.rows.advance(got);
                    self.retire_page_if_empty()?;
                    let (raw_len, nulls) = self.batch.take_ir();
                    debug_assert_eq!(raw_len, got);
                    let raw = self.values.finish_ir(nulls)?;
                    debug_assert_eq!(raw.len(), raw_len);
                    let active_sel =
                        SelectionView::from_mask_slice(page_mask.subslice(bounds.start, got));
                    let compacted = compact_column_view(raw, data_type, active_sel)?;
                    if got == active_len {
                        let trail = demand.len - bounds.end;
                        if trail > 0 {
                            if demand.is_page_tail {
                                self.advance_open_page(trail)?;
                                consumed += trail;
                            } else {
                                let s = self.skip_rows(trail)?;
                                consumed += s;
                            }
                        }
                    }
                    return Ok((compacted, consumed));
                }
            }
        }

        let retain_cursor = self.rows.left > 0;
        self.flush_pending_dict(&mut pending_dict, compact_views, retain_cursor)?;
        if consumed == 0 && total > 0 {
            return Err(ParquetError::general_fmt(format_args!(
                "column chunk read no row of the {} it has left",
                self.rows.left
            )));
        }
        let (len, nulls) = self.batch.take_ir();
        let arr = self.finish_selected(len, nulls, compact_views)?;
        Ok((arr, consumed))
    }
}
