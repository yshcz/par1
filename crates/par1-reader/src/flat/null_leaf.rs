//! Top-level flat leaf reader for `Null`-typed columns ([`NullFlatLeaf`]).

use par1_format::errors::Result;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::ColumnData;
use par1_ir::schema::DataType;
use par1_ir::{Bitmap, IrColumn};

use super::FlatLeafDecode;
use super::dict_eval::{DictEvalMode, DictFilterOutcome, RawDictBytesMode};
use super::page_decoder::sparse_page_mismatch;
use super::plain_eval::PlainEvalMode;
use super::plain_fixed_eval::PlainFixedKind;
use crate::filter::compile::{BytesPred, TypedPredicate};
use crate::page::{DataHeader, Page, PageMetrics, Pages, SparsePage};
use crate::selection::WindowSelection;
use crate::value::dict_filter::DictCacheKey;

/// The reader of a top-level flat leaf read as `Null`: it counts rows, and
/// decompresses and decodes nothing.
pub(in super::super) struct NullFlatLeaf {
    pages: Pages,
    page_rows: usize,
    rows_left: u64,
    cursor_row: u64,
    stashed: Option<DataHeader>,
}

impl NullFlatLeaf {
    pub(in super::super) fn new(pages: Pages, rows: u64) -> Self {
        Self {
            pages,
            page_rows: 0,
            rows_left: rows,
            cursor_row: 0,
            stashed: None,
        }
    }

    fn next_data_page(&mut self) -> Result<Option<DataHeader>> {
        if let Some(header) = self.stashed.take() {
            return Ok(Some(header));
        }
        while let Some(page) = self.pages.next()? {
            if let Page::Data(header) = page {
                return Ok(Some(header));
            }
        }
        Ok(None)
    }

    /// Advances by at most `n` rows. When `skipping` is true, data pages
    /// skipped whole without reading any of their rows are recorded in
    /// `pages_skipped`; normal reads and partial skips are not.
    fn advance(&mut self, n: usize, skipping: bool) -> Result<usize> {
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let mut done = 0;
        while done < n {
            if self.page_rows == 0 {
                match self.next_data_page()? {
                    Some(header) => {
                        if let Some(loc) = header.location
                            && loc.first_row_index > self.cursor_row
                        {
                            if !skipping {
                                return Err(sparse_page_mismatch(loc, self.cursor_row));
                            }
                            let gap = usize::try_from(loc.first_row_index - self.cursor_row)
                                .unwrap_or(usize::MAX);
                            let rem = n - done;
                            if gap >= rem {
                                self.stashed = Some(header);
                                done += rem;
                                self.cursor_row += rem as u64;
                                break;
                            }
                            done += gap;
                            self.cursor_row = loc.first_row_index;
                        }
                        if skipping && header.rows <= n - done {
                            done += header.rows;
                            self.cursor_row += header.rows as u64;
                            self.pages.record_page_skipped();
                        } else {
                            self.page_rows = header.rows;
                        }
                    }
                    None => {
                        if skipping && self.pages.is_sparse() {
                            let rem = n - done;
                            done += rem;
                            self.cursor_row += rem as u64;
                        }
                        break;
                    }
                }
                continue;
            }
            let k = (n - done).min(self.page_rows);
            self.page_rows -= k;
            done += k;
            self.cursor_row += k as u64;
        }
        self.rows_left -= done as u64;
        Ok(done)
    }
}

impl FlatLeafDecode for NullFlatLeaf {
    fn read(&mut self, n: usize) -> Result<IrColumn> {
        let rows = self.advance(n, false)?;
        Ok(IrColumn::new(ColumnData::Null, 0, rows, None)?)
    }

    fn read_selected(
        &mut self,
        sel: &WindowSelection,
        _: &DataType,
        _: bool,
    ) -> Result<(IrColumn, usize)> {
        let consumed = self.advance(sel.len(), sel.is_empty())?;
        let selected = if consumed == sel.len() {
            sel.selected_count()
        } else {
            sel.slice(0, consumed).selected_count()
        };
        Ok((
            IrColumn::new(ColumnData::Null, 0, selected, None)?,
            consumed,
        ))
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        self.advance(n, true)
    }

    fn eval_plain_bytes(
        &mut self,
        _: &WindowSelection,
        _: &BytesPred,
        _: bool,
        _: bool,
        _: PlainEvalMode,
    ) -> Result<Option<(Bitmap, Option<IrColumn>)>> {
        Ok(None)
    }

    fn eval_plain_fixed(
        &mut self,
        _: &WindowSelection,
        _: PlainFixedKind,
        _: &TypedPredicate,
        _: bool,
        _: PlainEvalMode,
    ) -> Result<Option<(Bitmap, Option<IrColumn>)>> {
        Ok(None)
    }

    fn eval_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap> {
        let rows = self.advance(n, true)?;
        let mut out = BitBufferBuilder::new(rows);
        out.append_n(rows, keep_nulls);
        Ok(out.finish_bitmap())
    }

    fn eval_dict_filter(
        &mut self,
        _sel: &WindowSelection,
        _mode: DictEvalMode,
        _key: &DictCacheKey,
        _null_matches: bool,
        _dict_budget_bytes: usize,
        _raw_bytes: Option<(&BytesPred, RawDictBytesMode)>,
        _eval: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<DictFilterOutcome> {
        Ok(DictFilterOutcome::Fallback)
    }

    fn rows_left(&self) -> u64 {
        self.rows_left
    }

    fn take_page_metrics(&mut self) -> PageMetrics {
        self.pages.take_metrics()
    }

    fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.pages.extend_pages(pages);
    }

    fn record_pages_skipped(&mut self, count: u64) {
        self.pages.record_pages_skipped(count);
    }

    #[cfg(test)]
    fn page_address(&self) -> Option<usize> {
        None
    }
}
