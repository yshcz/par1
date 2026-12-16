//! Top-level flat leaf reader for `Null`-typed columns ([`NullFlatLeaf`]).

use par1_format::errors::Result;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::schema::IrType;
use par1_ir::{Bitmap, IrColumn};

use super::page::sparse_page_mismatch;
use crate::page::{DataHeader, Page, PageMetrics, Pages, SparsePage};
use crate::selection::WindowSelection;

/// The reader of a top-level flat leaf read as `Null`: it counts rows, and
/// decompresses and decodes nothing.
pub(super) struct NullFlatLeaf {
    pages: Pages,
    page_rows: usize,
    rows_left: u64,
    cursor_row: u64,
    stashed: Option<DataHeader>,
}

impl NullFlatLeaf {
    pub(super) fn new(pages: Pages, rows: u64) -> Self {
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
    pub(super) fn read(&mut self, n: usize) -> Result<IrColumn> {
        let rows = self.advance(n, false)?;
        Ok(IrColumn::from_null(rows))
    }

    pub(super) fn read_selected(
        &mut self,
        sel: &WindowSelection,
        _: &IrType,
        _: bool,
    ) -> Result<(IrColumn, usize)> {
        let consumed = self.advance(sel.len(), sel.is_empty())?;
        let selected = sel.as_view().subslice(0, consumed).selected_count();
        Ok((IrColumn::from_null(selected), consumed))
    }

    pub(super) fn skip(&mut self, n: usize) -> Result<usize> {
        self.advance(n, true)
    }

    pub(super) fn filter_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap> {
        let rows = self.advance(n, true)?;
        let mut out = BitBufferBuilder::new(rows);
        out.append_n(rows, keep_nulls);
        Ok(out.finish_bitmap())
    }

    pub(super) fn rows_left(&self) -> u64 {
        self.rows_left
    }

    pub(super) fn take_page_metrics(&mut self) -> PageMetrics {
        self.pages.take_metrics()
    }

    pub(super) fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.pages.extend_pages(pages);
    }

    pub(super) fn record_pages_skipped(&mut self, count: u64) {
        self.pages.record_pages_skipped(count);
    }
}
