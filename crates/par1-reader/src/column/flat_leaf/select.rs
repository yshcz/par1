//! Selective row decoding for [`FlatLeaf`]: clustered run skipping/reading
//! and scattered page-level selection via [`ValueDecoder::select_page`].

use par1_format::errors::{ParquetError, Result};
use par1_ir::IrColumn;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::schema::DataType;

use super::super::value::{
    Batch, MAX_RESERVE, PageCtx, SelectCtx, SelectPage, ValueDecoder, ViewPackMode,
};
use super::demand::{PageDemand, PageMask};
use super::page_decoder::{PageDecoder, PageStage, sparse_page_mismatch};
use super::{FlatLeaf, read_page_on};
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
fn read_page_clustered<F: ValueDecoder>(
    page: &mut PageDecoder<F>,
    decoder: &mut F,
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
                decoder.skip(&mut decoders.values, gap)?;
                *rows_consumed += gap;
                pos = run.start;
            }
            let run_len = run.end - run.start;
            ctx.rows_left = total_rows - *rows_consumed;
            let got = decoder.dense(&mut decoders.values, &ctx, run_len)?;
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
                decoder.skip(&mut decoders.values, trail)?;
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
                decoder.skip(&mut decoders.values, dense)?;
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
                decoder.skip(&mut decoders.values, dense)?;
            }
        }
        page.advance(trail);
        pos = span;
    }
    Ok((pos, short_read))
}

impl<F: ValueDecoder> FlatLeaf<F> {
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
                let skipped = self.skip_rows(*n)?;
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
            let skipped = self.skip_rows(total)?;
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

        while consumed < total {
            if self.retire_page_if_empty()? {
                continue;
            }

            if let Some(page) = self.page.as_ref()
                && !page.is_materialized()
            {
                let span = page.rows_left().min(total - consumed);
                if !full_mask.any_in(consumed, span) {
                    let s = self.skip_rows(span)?;
                    consumed += s;
                    if s < span {
                        break;
                    }
                    continue;
                }
                self.materialize_page()?;
                continue;
            }

            let (demand, prefix_dead_tail) = if self.page.is_none() {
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

                self.load(&header)?;
                (demand, 0)
            } else {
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
                (demand, 0)
            };

            self.flush_deferred_value_skips()?;
            let pack_mode = if need_view_pack_count {
                let page = self.page.as_mut().expect("materialized above");
                let total_rows = page.total_rows;
                let data = page.as_materialized_mut().expect("materialized above");
                let mode = demand.view_pack_mode(compact_views, total_rows, data.shared_zero_copy);
                if mode == ViewPackMode::ZeroCopy {
                    data.shared_zero_copy = true;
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
                debug_assert_eq!(prefix_dead_tail, 0);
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
                let tail_rows = if prefix_dead_tail > 0 {
                    prefix_dead_tail
                } else {
                    demand.dead_tail()
                };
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
                        nullable,
                        ..
                    } = self;
                    let page = page.as_mut().expect("materialized above");
                    read_page_clustered(
                        page,
                        decoder,
                        scratch,
                        batch,
                        *nullable,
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
                    debug_assert_eq!(prefix_dead_tail, 0);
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
            debug_assert!(prefix_dead_tail == 0 || prefix_dead_tail == dead_tail);

            let outcome = {
                let Self {
                    page,
                    values: decoder,
                    scratch,
                    scratch_keys,
                    batch,
                    nullable,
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
                    nullable: *nullable,
                    levels: &mut decoders.levels,
                    page: &page_ctx,
                    sel: &page_mask,
                    scratch,
                    scratch_keys,
                    batch,
                };
                decoder.select_page(&mut decoders.values, &mut select_ctx)?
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
                        debug_assert_eq!(prefix_dead_tail, 0);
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
                    debug_assert_eq!(prefix_dead_tail, 0);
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
