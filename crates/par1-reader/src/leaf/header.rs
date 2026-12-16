//! Shared data-page header stream, chunk row cursor, and sparse-gap stepping
//! used by both row-aligned and repeated leaf column readers.

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;

use crate::page::{DataHeader, PageLocationMeta, PageMetrics, Pages, SparsePage};
use crate::value::{Dictionary, next_data_page};

/// Row-group-local cursor paired with remaining unread chunk rows so both
/// advance together.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChunkRows {
    pub(crate) cursor: u64,
    pub(crate) left: u64,
}

impl ChunkRows {
    #[inline]
    pub(crate) fn new(total: u64) -> Self {
        Self {
            cursor: 0,
            left: total,
        }
    }

    #[inline]
    pub(crate) fn advance(&mut self, rows: usize) {
        let delta = rows as u64;
        self.cursor += delta;
        self.left -= delta;
    }

    #[inline]
    pub(crate) fn clamp(&self, requested: usize) -> usize {
        requested.min(usize::try_from(self.left).unwrap_or(usize::MAX))
    }
}

/// Outcome of classifying a peeked sparse data page header relative to the
/// reader's current row cursor.
pub(crate) enum GapOutcome {
    /// No leading sparse gap precedes `header`.
    Aligned(DataHeader),
    /// A sparse gap spans all `advance` remaining rows in the caller's request;
    /// the peeked header has been stashed back onto [`PageHeaderStream`].
    Covered(usize),
    /// A sparse gap of `gap` rows (`< rem`) precedes `header`.
    Crossed { header: DataHeader, gap: usize },
}

/// Stateless classifier for gaps introduced by `OffsetIndex`-pruned sparse page
/// streams.
pub(crate) struct SparseGapStepper;

impl SparseGapStepper {
    /// Checks `header.location` against `current_row` for a request spanning
    /// `rem` rows, consulting `allow_gap(gap_in_window)` before crossing a
    /// forward gap.
    #[inline]
    pub(crate) fn step(
        header: DataHeader,
        current_row: u64,
        rem: usize,
        check_location: bool,
        reject_behind: bool,
        allow_gap: impl FnOnce(usize) -> bool,
    ) -> Result<GapOutcome> {
        if check_location && let Some(loc) = header.location {
            if loc.first_row_index > current_row {
                let gap = usize::try_from(loc.first_row_index - current_row).unwrap_or(usize::MAX);
                let gap_in_win = gap.min(rem);
                if !allow_gap(gap_in_win) {
                    return Err(sparse_page_mismatch(loc, current_row));
                }
                return Ok(GapOutcome::Crossed { header, gap });
            }
            if reject_behind && loc.first_row_index < current_row {
                return Err(sparse_page_mismatch(loc, current_row));
            }
        }
        Ok(GapOutcome::Aligned(header))
    }
}

/// Buffered stream of Parquet data-page headers paired with the chunk's
/// lazily decoded [`Dictionary`] and a single stashed lookahead header.
pub(crate) struct PageHeaderStream {
    pub(crate) pages: Pages,
    pub(crate) dictionary: Dictionary,
    stashed: Option<DataHeader>,
}

impl PageHeaderStream {
    #[inline]
    pub(crate) fn new(pages: Pages) -> Self {
        Self {
            pages,
            dictionary: Dictionary::new(),
            stashed: None,
        }
    }

    /// Returns the stashed header if present, otherwise advances `pages` past
    /// any dictionary page header (recording it in `dictionary`).
    #[inline]
    pub(crate) fn next_data_page(&mut self) -> Result<Option<DataHeader>> {
        if let Some(header) = self.stashed.take() {
            return Ok(Some(header));
        }
        next_data_page(&mut self.pages, &mut self.dictionary)
    }

    /// Pops the next non-empty data-page header and validates its sparse
    /// `first_row_index` against `expected_row`.
    pub(crate) fn next_non_empty(
        &mut self,
        expected_row: u64,
        only_if_sparse: bool,
    ) -> Result<Option<DataHeader>> {
        loop {
            let Some(header) = self.next_data_page()? else {
                return Ok(None);
            };
            if header.rows == 0 {
                continue;
            }
            if !only_if_sparse || self.pages.is_sparse() {
                validate_sparse_location(&header, expected_row)?;
            }
            return Ok(Some(header));
        }
    }

    /// Saves `header` so the next [`Self::next_data_page`] call yields it.
    #[inline]
    pub(crate) fn stash(&mut self, header: DataHeader) {
        self.stashed = Some(header);
    }

    /// Classifies a sparse gap before `header` and automatically re-stashes
    /// `header` when the gap covers all `rem` remaining rows.
    #[inline]
    pub(crate) fn step_gap(
        &mut self,
        header: DataHeader,
        current_row: u64,
        rem: usize,
        only_if_sparse: bool,
        reject_behind: bool,
        allow_gap: impl FnOnce(usize) -> bool,
    ) -> Result<GapOutcome> {
        let check = !only_if_sparse || self.pages.is_sparse();
        match SparseGapStepper::step(header, current_row, rem, check, reject_behind, allow_gap)? {
            GapOutcome::Crossed { header, gap } if gap >= rem => {
                self.stashed = Some(header);
                Ok(GapOutcome::Covered(rem))
            }
            other => Ok(other),
        }
    }

    #[inline]
    pub(crate) fn is_sparse(&self) -> bool {
        self.pages.is_sparse()
    }

    #[inline]
    pub(crate) fn take_metrics(&mut self) -> PageMetrics {
        self.pages.take_metrics()
    }

    #[inline]
    pub(crate) fn extend_pages(&mut self, pages: Vec<SparsePage>) {
        self.pages.extend_pages(pages);
    }

    #[inline]
    pub(crate) fn record_page_skipped(&mut self) {
        self.pages.record_page_skipped();
    }
}

/// Whether a data page header declares `PLAIN` value encoding.
#[inline]
pub(crate) fn is_plain(header: &DataHeader) -> bool {
    header.encoding.known() == Some(Encoding::PLAIN)
}

/// Builds the standard error for a misaligned sparse data page.
#[cold]
pub(crate) fn sparse_page_mismatch(loc: PageLocationMeta, cursor_row: u64) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "sparse page {} starts at row {}, expected row {cursor_row}",
        loc.page_ordinal, loc.first_row_index
    ))
}

/// Verifies that a sparse data page's `first_row_index` matches `cursor_row`.
#[inline]
pub(crate) fn validate_sparse_location(header: &DataHeader, cursor_row: u64) -> Result<()> {
    if let Some(loc) = header.location
        && loc.first_row_index != cursor_row
    {
        return Err(sparse_page_mismatch(loc, cursor_row));
    }
    Ok(())
}

/// Builds the standard error when a flat column chunk ends before supplying any
/// row of a non-empty request.
#[cold]
pub(crate) fn no_row_read(rows_left: u64) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "column chunk read no row of the {rows_left} it has left"
    ))
}
