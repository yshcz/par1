//! Bitmask-driven selective row decoding for [`FlatLeaf`].
//!
//! Given a [`WindowSelection`] (all, none, or a narrowed `Mask`), inspects each
//! page's [`PageDemand`] first and chooses the cheapest path:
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
use par1_format::types::Encoding;
use par1_ir::IrColumn;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::schema::DataType;

use super::super::bytes::plain_source::StreamSource;
use super::super::bytes::{
    ViewRetentionBudget, page_supply, select_plain_views_direct_pack_from,
    skip_plain_bytes_streamed,
};
use super::super::page::DataHeader;
use super::super::value::{
    Batch, DynValueDecoder, MAX_RESERVE, PageCtx, PendingSparseDict, SPARSE_DICT_MIN_ENTRIES,
    SelectCtx, SelectPage, ViewPackMode, known,
};
use super::demand::{PageDemand, PageMask};
use super::page_decoder::{PageDecoder, PageStage, sparse_page_mismatch};
use super::{FlatLeaf, estimate_pinned_bytes, read_page_on};
use crate::compact::compact_column;
use crate::selection::{MaskSlice, MaskSliceRuns, WindowSelection};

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
    pack_mode: ViewPackMode,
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
        let mut ctx = PageCtx {
            buffer,
            values_start: data.values_start,
            id: data.id,
            rows_left: total_rows - *rows_consumed,
            pack_mode,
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
        data_type: &DataType,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)> {
        match sel {
            WindowSelection::All(n) => {
                let arr = self.read_rows_with(*n, compact_views)?;
                let consumed = arr.len();
                return Ok((arr, consumed));
            }
            WindowSelection::None(n) => {
                let skipped = self.skip_rows_deferred(*n)?;
                let arr = self.values.finish_ir(0, None)?;
                return Ok((arr, skipped));
            }
            WindowSelection::Mask { .. } => {}
        }

        let avail = usize::try_from(self.rows_left).unwrap_or(usize::MAX);
        let mut total = sel.len().min(avail);
        if total == 0 {
            return Ok((self.values.finish_ir(0, None)?, 0));
        }

        let mut full_mask = sel
            .as_mask_slice()
            .expect("Mask variant")
            .subslice(0, total);
        if full_mask.is_empty() {
            let skipped = self.skip_rows_deferred(total)?;
            return Ok((self.values.finish_ir(0, None)?, skipped));
        }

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
        nulls: Option<par1_ir::IrNulls>,
        compact_views: bool,
    ) -> Result<IrColumn> {
        if compact_views {
            self.values.finish_selected_ir(len, nulls)
        } else {
            self.values.finish_ir(len, nulls)
        }
    }

    /// Whether `header` should open [`PageStage::Decompressing`] for tiled
    /// `DirectPack` selective view decoding (skipping dead tails without
    /// decompressing them).
    fn can_stream_plain_direct_pack(
        &mut self,
        header: &DataHeader,
        demand: &PageDemand<'_>,
        compact_views: bool,
    ) -> bool {
        if !compact_views
            || header.encoding.known() != Some(Encoding::PLAIN)
            || !self.pages.supports_streaming(&header.body)
        {
            return false;
        }
        let page_bytes = header.body.uncompressed_size();
        if page_bytes < (16 << 10) {
            return false;
        }
        let Some(views) = self.values.as_views() else {
            return false;
        };
        let budget = views.retention_budget();
        demand.view_pack_mode(true, header.rows, false, page_bytes, budget)
            == ViewPackMode::DirectPack
    }

    /// Promotes a deferred [`PageStage::Parsed`] or [`PageStage::LevelsOpened`]
    /// page into [`PageStage::Decompressing`] when the current selective window
    /// targets `DirectPack` views, avoiding eager whole-page materialization.
    fn try_open_plain_stream_from_deferred(
        &mut self,
        full_mask: MaskSlice<'_>,
        consumed: usize,
        span: usize,
        clustered: bool,
    ) -> Result<bool> {
        let Some((header, rows_consumed, page_rows_left)) =
            self.page.as_ref().and_then(|page| match &page.stage {
                PageStage::Parsed { header, .. } | PageStage::LevelsOpened { header, .. } => {
                    Some((header.clone(), page.rows_consumed, page.rows_left()))
                }
                _ => None,
            })
        else {
            return Ok(false);
        };
        let demand = PageDemand::for_window(
            Some(full_mask),
            consumed,
            span,
            span == page_rows_left,
            clustered,
            true,
        );
        if !self.can_stream_plain_direct_pack(&header, &demand, true) {
            return Ok(false);
        }
        self.open_plain_stream_at(header, rows_consumed)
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
        need_view_pack_count: bool,
    ) -> Result<bool> {
        if !need_view_pack_count {
            return Ok(false);
        }
        let (page_rows_left, total_rows, page_bytes, is_plain) = {
            let page = self.page.as_ref().expect("caller guarantees Decompressing");
            let PageStage::Decompressing { header, stream, .. } = &page.stage else {
                return Ok(false);
            };
            (
                page.rows_left(),
                page.total_rows,
                stream.uncompressed_size(),
                header.encoding.known() == Some(Encoding::PLAIN),
            )
        };
        if !is_plain {
            return Ok(false);
        }

        let is_page_tail = span == page_rows_left;
        let demand = PageDemand::for_window(
            Some(full_mask),
            consumed,
            span,
            is_page_tail,
            clustered,
            true,
        );
        debug_assert!(!demand.is_empty());

        let Some(views) = self.values.as_views() else {
            return Ok(false);
        };
        let budget = views.retention_budget();
        let pack_mode = demand.view_pack_mode(compact_views, total_rows, false, page_bytes, budget);
        if pack_mode != ViewPackMode::DirectPack {
            return Ok(false);
        }

        let active = match demand.mask {
            PageMask::Narrowed { active, .. } => active,
            PageMask::Clustered { full, offset } => full.subslice(offset, span),
            PageMask::All => full_mask.subslice(consumed, span),
            PageMask::Empty => unreachable!("caller verifies any_in"),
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

        {
            let Self {
                pages,
                page,
                values: decoder,
                scratch,
                batch,
                max_def,
                ..
            } = self;
            let nullable = *max_def > 0;
            let page = page.as_mut().expect("caller guarantees Decompressing");
            let PageStage::Decompressing {
                stream,
                levels,
                values_start,
                val_pos,
                deferred_value_skips,
                ..
            } = &mut page.stage
            else {
                unreachable!()
            };
            let tile_step = stream.preferred_tile_bytes().max(32 << 10);
            let lead_vals = if lead == 0 {
                0
            } else if nullable {
                levels.decoder_mut().count_max(lead)?
            } else {
                lead
            };
            let pre_skip = std::mem::take(deferred_value_skips) + lead_vals;
            if pre_skip > 0 {
                skip_plain_bytes_streamed(pages, stream, val_pos, pre_skip, tile_step)?;
            }
            let views = decoder.as_views().expect("checked above");
            views.reserve_views(selected)?;
            let est = page_supply(
                page_bytes.saturating_sub(*values_start),
                selected,
                total_rows,
            );
            let mut source = StreamSource::new(pages, stream, tile_step);
            select_plain_views_direct_pack_from(
                nullable,
                levels.decoder_mut(),
                &mut source,
                val_pos,
                &sub_active,
                scratch,
                batch,
                views,
                est,
            )?;
            if trail_rows > 0 && !is_page_tail {
                let trail_vals = if nullable {
                    levels.decoder_mut().count_max(trail_rows)?
                } else {
                    trail_rows
                };
                *deferred_value_skips += trail_vals;
            }
            page.advance(span);
        }
        self.retire_page_if_empty()?;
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
        if !compact_views
            || !self.values.supports_sparse_dict()
            || self.dictionary.decoded.is_some()
            || self.dictionary.eval.is_some()
        {
            return None;
        }
        let dict_hdr = self.dictionary.pending.as_ref()?;
        if !matches!(
            known(dict_hdr.encoding).ok()?,
            Encoding::PLAIN | Encoding::PLAIN_DICTIONARY
        ) {
            return None;
        }
        let dict_len = dict_hdr.num_values as usize;
        if dict_len < SPARSE_DICT_MIN_ENTRIES {
            return None;
        }
        if window_selected == 0 {
            return Some(dict_len);
        }
        if self.dictionary.sparse_resolved {
            return None;
        }
        let rows_left = usize::try_from(initial_rows_left).unwrap_or(usize::MAX);
        let est_rg_selected = if window_rows > 0 && rows_left > window_rows {
            window_selected.saturating_mul(rows_left.div_ceil(window_rows))
        } else {
            window_selected
        };
        (est_rg_selected.saturating_mul(8) <= dict_len).then_some(dict_len)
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
            .saturating_add(pending.slots)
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
        let max_def = self.max_def;
        {
            let Self { page, scratch, .. } = self;
            let page = page.as_mut().expect("DictKeysOpened page present");
            let PageStage::DictKeysOpened {
                pinned,
                values_consumed,
                ..
            } = &mut page.stage
            else {
                unreachable!("caller verified DictKeysOpened");
            };
            let dk = pinned.get_mut();
            let mut pos = 0usize;
            for run in full_mask.runs_in(consumed, active_span) {
                if run.start > pos {
                    let gap = run.start - pos;
                    let dense = if max_def > 0 {
                        dk.levels.count_max(gap)?
                    } else {
                        gap
                    };
                    if dense > 0 {
                        dk.indices.skip(dense)?;
                        *values_consumed += dense;
                    }
                }
                let run_len = run.end - run.start;
                if max_def == 0 {
                    dk.indices
                        .decode_checked(run_len, bound, &mut pending.keys)?;
                    *values_consumed += run_len;
                    pending.push_valid(run_len);
                } else {
                    let k = dk.levels.skip_max_runs(run_len)?;
                    if k == run_len {
                        dk.indices
                            .decode_checked(run_len, bound, &mut pending.keys)?;
                        *values_consumed += run_len;
                        pending.push_valid(run_len);
                    } else {
                        if k > 0 {
                            dk.indices.decode_checked(k, bound, &mut pending.keys)?;
                            *values_consumed += k;
                            pending.push_valid(k);
                        }
                        let rem = run_len - k;
                        scratch.truncate(0);
                        let nulls = dk.levels.decode_validity(rem, scratch)?;
                        let valid = rem - nulls;
                        if valid > 0 {
                            dk.indices.decode_checked(valid, bound, &mut pending.keys)?;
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
                let dense = if max_def > 0 {
                    dk.levels.count_max(trail)?
                } else {
                    trail
                };
                if dense > 0 {
                    dk.indices.skip(dense)?;
                    *values_consumed += dense;
                }
            }
        }
        if dead_tail > 0 {
            self.retire_page_now()?;
        } else {
            self.page
                .as_mut()
                .expect("DictKeysOpened page present")
                .advance(span);
            self.retire_page_if_empty()?;
        }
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
        data_type: &DataType,
        compact_views: bool,
        clustered: bool,
    ) -> Result<(IrColumn, usize)> {
        let mut consumed = 0usize;
        let need_view_pack_count = compact_views && self.values.as_views().is_some();
        let window_selected = full_mask.selected();
        let initial_rows_left = self.rows_left;
        let mut pending_dict = PendingSparseDict::default();

        while consumed < total {
            if self.retire_page_if_empty()? {
                continue;
            }

            if let Some(page) = self.page.as_ref()
                && !page.is_materialized()
            {
                let span = page.rows_left().min(total - consumed);
                let is_dict_keys = matches!(page.stage, PageStage::DictKeysOpened { .. });
                let is_deferred_dict = matches!(
                    page.stage,
                    PageStage::Parsed { .. } | PageStage::LevelsOpened { .. }
                ) && page.unmaterialized_header().is_some_and(|h| {
                    matches!(
                        known(h.encoding).ok(),
                        Some(Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY)
                    )
                });
                let is_decompressing = page.is_decompressing();
                if !full_mask.any_in(consumed, span) {
                    let s = self.skip_rows(span)?;
                    consumed += s;
                    if s < span {
                        break;
                    }
                    continue;
                }
                if let Some(dict_len) =
                    self.sparse_dict_len(compact_views, window_selected, total, initial_rows_left)
                {
                    if is_dict_keys {
                        if self.collect_selected_dict_keys(
                            full_mask,
                            consumed,
                            span,
                            dict_len,
                            &mut pending_dict,
                        )? {
                            consumed += span;
                            self.cursor_row += span as u64;
                            self.rows_left -= span as u64;
                            continue;
                        }
                    } else if is_deferred_dict {
                        let old = self.page.take().expect("checked");
                        let rows_consumed = old.rows_consumed;
                        let (PageStage::Parsed { header, .. }
                        | PageStage::LevelsOpened { header, .. }) = old.stage
                        else {
                            unreachable!()
                        };
                        self.load_dict_keys_only(header, rows_consumed)?;
                        continue;
                    }
                }
                pending_dict.flush(
                    self.values.as_mut(),
                    &mut self.pages,
                    &mut self.dictionary,
                    &mut self.batch,
                    !compact_views,
                    true,
                )?;
                if is_decompressing
                    && self.read_selected_stream_page(
                        full_mask,
                        consumed,
                        span,
                        compact_views,
                        clustered,
                        need_view_pack_count,
                    )?
                {
                    consumed += span;
                    self.cursor_row += span as u64;
                    self.rows_left -= span as u64;
                    continue;
                }
                if need_view_pack_count
                    && self
                        .try_open_plain_stream_from_deferred(full_mask, consumed, span, clustered)?
                {
                    continue;
                }
                self.materialize_page()?;
                continue;
            }

            let demand = if self.page.is_none() {
                let Some(header) = self.next_data_page()? else {
                    if self.pages.is_sparse() && !full_mask.any_in(consumed, total - consumed) {
                        let s = self.skip_rows(total - consumed)?;
                        consumed += s;
                    }
                    break;
                };
                if let Some(loc) = header.location {
                    if loc.first_row_index > self.cursor_row {
                        let gap = usize::try_from(loc.first_row_index - self.cursor_row)
                            .unwrap_or(usize::MAX);
                        let gap_in_win = gap.min(total - consumed);
                        if full_mask.any_in(consumed, gap_in_win) {
                            return Err(sparse_page_mismatch(loc, self.cursor_row));
                        }
                        self.stashed = Some(header);
                        let s = self.skip_rows(gap_in_win)?;
                        consumed += s;
                        if s < gap_in_win {
                            break;
                        }
                        continue;
                    } else if loc.first_row_index < self.cursor_row {
                        return Err(sparse_page_mismatch(loc, self.cursor_row));
                    }
                }
                if header.rows == 0 {
                    continue;
                }

                let span = header.rows.min(total - consumed);
                let demand = PageDemand::for_window(
                    Some(full_mask),
                    consumed,
                    span,
                    span == header.rows,
                    clustered,
                    need_view_pack_count,
                );
                if demand.is_empty() {
                    if demand.is_page_tail {
                        consumed += header.rows;
                        self.cursor_row += header.rows as u64;
                        self.rows_left -= header.rows as u64;
                        self.pages.record_page_skipped();
                        continue;
                    }
                    self.page = Some(PageDecoder::parsed(header, span, true));
                    consumed += span;
                    self.cursor_row += span as u64;
                    self.rows_left -= span as u64;
                    break;
                }

                if matches!(
                    known(header.encoding)?,
                    Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
                ) && self
                    .sparse_dict_len(compact_views, window_selected, total, initial_rows_left)
                    .is_some()
                {
                    self.load_dict_keys_only(header, 0)?;
                    continue;
                }

                pending_dict.flush(
                    self.values.as_mut(),
                    &mut self.pages,
                    &mut self.dictionary,
                    &mut self.batch,
                    !compact_views,
                    true,
                )?;
                if self.can_stream_plain_direct_pack(&header, &demand, compact_views)
                    && self.open_plain_stream(header.clone())?
                {
                    continue;
                }
                self.load(&header)?;
                demand
            } else {
                pending_dict.flush(
                    self.values.as_mut(),
                    &mut self.pages,
                    &mut self.dictionary,
                    &mut self.batch,
                    !compact_views,
                    true,
                )?;
                let page_rows = self.page.as_ref().expect("materialized above").rows_left();
                let span = page_rows.min(total - consumed);
                let demand = PageDemand::for_window(
                    Some(full_mask),
                    consumed,
                    span,
                    span == page_rows,
                    clustered,
                    need_view_pack_count,
                );
                if demand.is_empty() {
                    let s = self.skip_rows(span)?;
                    consumed += s;
                    if s < span {
                        break;
                    }
                    continue;
                }
                demand
            };

            self.flush_deferred_value_skips()?;
            let pack_mode = if need_view_pack_count {
                let budget = self
                    .values
                    .as_views()
                    .map_or_else(ViewRetentionBudget::default, |v| v.retention_budget());
                let page = self.page.as_mut().expect("materialized above");
                let total_rows = page.total_rows;
                let data = page.as_materialized_mut().expect("materialized above");
                let page_bytes = data.buffer().len();
                let was_shared = data.shared_zero_copy;
                let mode = demand.view_pack_mode(
                    compact_views,
                    total_rows,
                    was_shared,
                    page_bytes,
                    budget,
                );
                if mode == ViewPackMode::ZeroCopy {
                    data.shared_zero_copy = true;
                    let selected = demand.selected_count().unwrap_or(demand.span);
                    let (live, waste) =
                        estimate_pinned_bytes(page_bytes, selected, total_rows, was_shared);
                    if let Some(views) = self.values.as_views() {
                        views.record_pinned_bytes(live, waste);
                    }
                }
                mode
            } else {
                if !compact_views {
                    self.page
                        .as_mut()
                        .and_then(PageDecoder::as_materialized_mut)
                        .expect("materialized above")
                        .shared_zero_copy = true;
                }
                ViewPackMode::Default
            };

            // Fast path when every row in the page slice is selected.
            if matches!(demand.mask, PageMask::All) {
                let got = self.read_page(demand.span, pack_mode)?;
                consumed += got;
                self.cursor_row += got as u64;
                self.rows_left -= got as u64;
                self.retire_page_if_empty()?;
                if got < demand.span {
                    break;
                }
                continue;
            }

            if clustered {
                let tail_rows = demand.dead_tail();
                let active_span = demand.span - tail_rows;
                let runs = demand
                    .clustered_runs(active_span)
                    .expect("non-empty non-All clustered demand");
                let (got, short_read) = {
                    let Self {
                        page,
                        values: decoder,
                        scratch,
                        batch,
                        max_def,
                        ..
                    } = self;
                    let page = page.as_mut().expect("materialized above");
                    read_page_clustered(
                        page,
                        decoder.as_mut(),
                        scratch,
                        batch,
                        *max_def > 0,
                        active_span,
                        runs,
                        pack_mode,
                    )?
                };
                if got > 0 {
                    consumed += got;
                    self.cursor_row += got as u64;
                    self.rows_left -= got as u64;
                    self.retire_page_if_empty()?;
                }
                if short_read {
                    break;
                }
                if tail_rows > 0 {
                    debug_assert!(demand.is_page_tail);
                    self.retire_page_now()?;
                    consumed += tail_rows;
                    self.cursor_row += tail_rows as u64;
                    self.rows_left -= tail_rows as u64;
                }
                continue;
            }

            let PageMask::Narrowed {
                active: page_mask,
                dead_tail,
            } = demand.mask
            else {
                unreachable!("scattered path computes Narrowed demand");
            };
            let active_span = demand.active_rows();
            debug_assert_eq!(active_span, page_mask.len());

            let outcome = {
                let Self {
                    page,
                    values: decoder,
                    scratch,
                    scratch_keys,
                    batch,
                    max_def,
                    ..
                } = self;
                let page = page.as_mut().expect("materialized above");
                let page_rows_left = page.rows_left();
                let data = page.as_materialized_mut().expect("materialized above");
                let (decoders, buffer) = data.pinned.split_mut();
                let page_ctx = PageCtx {
                    buffer,
                    values_start: data.values_start,
                    id: data.id,
                    rows_left: page_rows_left,
                    pack_mode,
                };
                let mut select_ctx = SelectCtx {
                    nullable: *max_def > 0,
                    levels: &mut decoders.levels,
                    page: &page_ctx,
                    sel: &page_mask,
                    scratch,
                    scratch_keys,
                    batch,
                };
                decoder.select_page(decoders.values.as_mut(), &mut select_ctx)?
            };

            match outcome {
                SelectPage::Handled { consumed_rows } => {
                    if consumed_rows > 0 {
                        self.page
                            .as_mut()
                            .expect("materialized above")
                            .advance(consumed_rows);
                        consumed += consumed_rows;
                        self.cursor_row += consumed_rows as u64;
                        self.rows_left -= consumed_rows as u64;
                        self.retire_page_if_empty()?;
                    }
                    if consumed_rows < active_span {
                        break;
                    }
                    if dead_tail > 0 {
                        debug_assert!(demand.is_page_tail);
                        self.retire_page_now()?;
                        consumed += dead_tail;
                        self.cursor_row += dead_tail as u64;
                        self.rows_left -= dead_tail as u64;
                    }
                }
                SelectPage::Fallback => {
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
                    let got = self.read_page(active_len, ViewPackMode::Default)?;
                    consumed += got;
                    self.cursor_row += got as u64;
                    self.rows_left -= got as u64;
                    self.retire_page_if_empty()?;
                    let (raw_len, nulls) = self.batch.take_ir();
                    debug_assert_eq!(raw_len, got);
                    let raw = self.values.finish_ir(raw_len, nulls)?;
                    let active_sel = page_mask.subslice(bounds.start, got).to_window_selection();
                    let compacted = compact_column(raw, data_type, &active_sel)?;
                    if got == active_len {
                        let trail = demand.span - bounds.end;
                        if trail > 0 {
                            if demand.is_page_tail {
                                self.retire_page_now()?;
                                consumed += trail;
                                self.cursor_row += trail as u64;
                                self.rows_left -= trail as u64;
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

        let retain_cursor = self.rows_left > 0;
        pending_dict.flush(
            self.values.as_mut(),
            &mut self.pages,
            &mut self.dictionary,
            &mut self.batch,
            !compact_views,
            retain_cursor,
        )?;
        if consumed == 0 && total > 0 {
            return Err(ParquetError::General(format!(
                "column chunk read no row of the {} it has left",
                self.rows_left
            )));
        }
        let (len, nulls) = self.batch.take_ir();
        let arr = self.finish_selected(len, nulls, compact_views)?;
        Ok((arr, consumed))
    }
}
