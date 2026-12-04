//! Selective row decoding for [`FlatLeaf`]: clustered run skipping/reading
//! and scattered page-level selection via [`ValueDecoder::select_page`].

use par1_format::errors::{ParquetError, Result};
use par1_ir::IrColumn;
use par1_ir::schema::DataType;

use super::super::value::{
    MAX_RESERVE, PageCtx, SelectCtx, SelectPage, ValueDecoder, ViewPackMode,
};
use super::{FastPage, FlatLeaf};
use crate::compact::compact_column;
use crate::selection::{MaskSlice, WindowSelection};

impl<F: ValueDecoder> FlatLeaf<F> {
    pub(super) fn read_selected_rows(
        &mut self,
        sel: &WindowSelection,
        data_type: &DataType,
    ) -> Result<(IrColumn, usize)> {
        match sel {
            WindowSelection::All(n) => {
                let arr = self.read_rows_with(*n, true)?;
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

        if sel.avg_run_len() >= 32.0 {
            return self.read_selected_clustered(sel, total);
        }
        self.read_selected_scattered(full_mask, total, data_type)
    }

    /// Clustered selective decode (`avg_run >= 32`): skips unselected gaps via
    /// [`Self::skip_rows`] and decodes selected runs directly via
    /// [`Self::read_page`], stopping immediately on any short read.
    fn read_selected_clustered(
        &mut self,
        sel: &WindowSelection,
        total: usize,
    ) -> Result<(IrColumn, usize)> {
        let mut consumed = 0usize;
        let mut short_read = false;

        'runs: for run in sel.iter_runs() {
            let run_start = run.start.min(total);
            let run_end = run.end.min(total);
            if run_start >= run_end {
                break;
            }
            if run_start > consumed {
                let gap = run_start - consumed;
                let skipped = self.skip_rows(gap)?;
                consumed += skipped;
                if skipped < gap {
                    short_read = true;
                    break;
                }
            }
            let mut run_done = 0usize;
            let run_len = run_end - run_start;
            while run_done < run_len {
                if self.fast_page.is_some() {
                    self.materialize_fast_page()?;
                }
                self.flush_deferred_value_skips()?;
                let page_rows = self.page.as_ref().map_or(0, |p| p.rows_left);
                if page_rows == 0 {
                    self.page = None;
                    match self.next_data_page()? {
                        Some(header) => {
                            if let Some(loc) = header.location
                                && loc.first_row_index != self.cursor_row
                            {
                                return Err(ParquetError::General(format!(
                                    "sparse page {} starts at row {}, expected row {}",
                                    loc.page_ordinal, loc.first_row_index, self.cursor_row
                                )));
                            }
                            if header.rows == 0 {
                                continue;
                            }
                            self.load(&header)?;
                        }
                        None => {
                            short_read = true;
                            break 'runs;
                        }
                    }
                    continue;
                }
                let want = (run_len - run_done).min(page_rows);
                let got = self.read_page(want)?;
                run_done += got;
                consumed += got;
                self.cursor_row += got as u64;
                self.rows_left -= got as u64;
                if self.page.as_ref().is_some_and(|p| p.rows_left == 0) {
                    self.page = None;
                }
                if got < want {
                    short_read = true;
                    break 'runs;
                }
            }
        }

        if !short_read && consumed < total {
            let trail = total - consumed;
            let skipped = self.skip_rows(trail)?;
            consumed += skipped;
        }

        if consumed == 0 && total > 0 {
            return Err(ParquetError::General(format!(
                "column chunk read no row of the {} it has left",
                self.rows_left
            )));
        }
        let (len, nulls) = self.batch.take_ir();
        let arr = self.values.finish_selected_ir(len, nulls)?;
        Ok((arr, consumed))
    }

    /// Scattered selective decode (`avg_run < 32`): skips whole unselected
    /// pages without decompression, invokes encoding-specialized
    /// [`ValueDecoder::select_page`] fast paths, and falls back per-page to
    /// trimmed [`Self::read_page`] + [`compact_column`] for other encodings.
    fn read_selected_scattered(
        &mut self,
        full_mask: MaskSlice<'_>,
        total: usize,
        data_type: &DataType,
    ) -> Result<(IrColumn, usize)> {
        let mut consumed = 0usize;

        while consumed < total {
            if let Some(fp) = &self.fast_page {
                let fp_left = fp.rows_left();
                if fp_left == 0 {
                    if let Some(FastPage::Header {
                        count_as_skipped: true,
                        ..
                    }) = self.fast_page.take()
                    {
                        self.pages.record_page_skipped();
                    }
                    continue;
                }
                let span = fp_left.min(total - consumed);
                if full_mask.subslice(consumed, span).is_empty() {
                    let s = self.skip_rows(span)?;
                    consumed += s;
                    if s < span {
                        break;
                    }
                    continue;
                }
                self.materialize_fast_page()?;
            }

            let page_rows = self.page.as_ref().map_or(0, |p| p.rows_left);
            if page_rows == 0 {
                self.page = None;
                let Some(header) = self.next_data_page()? else {
                    if self.pages.is_sparse()
                        && full_mask.subslice(consumed, total - consumed).is_empty()
                    {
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
                        if !full_mask.subslice(consumed, gap_in_win).is_empty() {
                            return Err(ParquetError::General(format!(
                                "sparse page {} starts at row {}, expected row {}",
                                loc.page_ordinal, loc.first_row_index, self.cursor_row
                            )));
                        }
                        self.stashed = Some(header);
                        let s = self.skip_rows(gap_in_win)?;
                        consumed += s;
                        if s < gap_in_win {
                            break;
                        }
                        continue;
                    } else if loc.first_row_index < self.cursor_row {
                        return Err(ParquetError::General(format!(
                            "sparse page {} starts at row {}, expected row {}",
                            loc.page_ordinal, loc.first_row_index, self.cursor_row
                        )));
                    }
                }
                if header.rows == 0 {
                    continue;
                }
                let span = header.rows.min(total - consumed);
                let page_mask = full_mask.subslice(consumed, span);
                if page_mask.is_empty() && header.rows <= total - consumed {
                    consumed += header.rows;
                    self.cursor_row += header.rows as u64;
                    self.rows_left -= header.rows as u64;
                    self.pages.record_page_skipped();
                    continue;
                }
                if page_mask.is_empty() {
                    self.stashed = Some(header);
                    let s = self.skip_rows(span)?;
                    consumed += s;
                    break;
                }
                self.load(&header)?;
                continue;
            }

            let span = page_rows.min(total - consumed);
            let page_mask = full_mask.subslice(consumed, span);
            if page_mask.is_empty() {
                let s = self.skip_rows(span)?;
                consumed += s;
                if s < span {
                    break;
                }
                continue;
            }

            self.flush_deferred_value_skips()?;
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
                let page = page.as_mut().expect("loaded above");
                let pack_mode = if page_mask.selected() * 2 >= page.rows_left {
                    ViewPackMode::ZeroCopy
                } else {
                    ViewPackMode::DirectPack
                };
                let page_ctx = PageCtx {
                    buffer: &page.buffer,
                    values_start: page.values_start,
                    id: page.id,
                    rows_left: page.rows_left,
                    pack_mode,
                };
                let mut select_ctx = SelectCtx {
                    nullable: *nullable,
                    levels: &mut page.levels,
                    page: &page_ctx,
                    sel: &page_mask,
                    scratch,
                    scratch_keys,
                    batch,
                };
                decoder.select_page(&mut page.values, &mut select_ctx)?
            };

            match outcome {
                SelectPage::Handled { consumed_rows } => {
                    if consumed_rows > 0 {
                        let page = self.page.as_mut().expect("loaded above");
                        page.rows_left -= consumed_rows;
                        consumed += consumed_rows;
                        self.cursor_row += consumed_rows as u64;
                        self.rows_left -= consumed_rows as u64;
                        if page.rows_left == 0 {
                            self.page = None;
                        }
                    }
                    if consumed_rows < span {
                        break;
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
                    let got = self.read_page(active_len)?;
                    consumed += got;
                    self.cursor_row += got as u64;
                    self.rows_left -= got as u64;
                    if self.page.as_ref().is_some_and(|p| p.rows_left == 0) {
                        self.page = None;
                    }
                    let (raw_len, nulls) = self.batch.take_ir();
                    debug_assert_eq!(raw_len, got);
                    let raw = self.values.finish_ir(raw_len, nulls)?;
                    let active_sel = page_mask.subslice(bounds.start, got).to_window_selection();
                    let compacted = compact_column(raw, data_type, &active_sel)?;
                    if got == active_len {
                        let trail = span - bounds.end;
                        if trail > 0 {
                            let s = self.skip_rows(trail)?;
                            consumed += s;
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
        let arr = self.values.finish_selected_ir(len, nulls)?;
        Ok((arr, consumed))
    }
}
