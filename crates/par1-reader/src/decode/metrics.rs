//! Scan-level and row-group decode counters ([`ScanMetrics`],
//! [`RowGroupMetrics`]).

/// Counters of a scan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ScanMetrics {
    /// Row groups decoded.
    pub row_groups_read: u64,
    /// Row groups skipped without decoding any page.
    pub row_groups_pruned: u64,
    /// Pages decompressed.
    pub pages_decompressed: u64,
    /// Pages skipped without decompressing them.
    pub pages_skipped: u64,
    /// Pages eliminated by Parquet `ColumnIndex`/`OffsetIndex` page-index pruning.
    pub page_index_pages_pruned: u64,
    /// Pages retained after Parquet `ColumnIndex`/`OffsetIndex` page-index evaluation.
    pub page_index_pages_matched: u64,
    /// Rows decoded, before filters.
    pub rows_decoded: u64,
    /// Rows in the batches returned.
    pub rows_emitted: u64,
    /// Compressed bytes the reader consumed.
    pub compressed_bytes_consumed: u64,
}

impl ScanMetrics {
    /// Adds `other` to these counters.
    ///
    /// The counters saturate: row counts come from the footer, and an empty
    /// projection emits a row group's claimed rows without decoding them.
    pub(crate) fn add(&mut self, other: &Self) {
        let add = |a: &mut u64, b: u64| *a = a.saturating_add(b);
        add(&mut self.row_groups_read, other.row_groups_read);
        add(&mut self.row_groups_pruned, other.row_groups_pruned);
        add(&mut self.pages_decompressed, other.pages_decompressed);
        add(&mut self.pages_skipped, other.pages_skipped);
        add(
            &mut self.page_index_pages_pruned,
            other.page_index_pages_pruned,
        );
        add(
            &mut self.page_index_pages_matched,
            other.page_index_pages_matched,
        );
        add(&mut self.rows_decoded, other.rows_decoded);
        add(&mut self.rows_emitted, other.rows_emitted);
        add(
            &mut self.compressed_bytes_consumed,
            other.compressed_bytes_consumed,
        );
    }
}

/// Counters owned by one [`RowGroupDecoder`](super::RowGroupDecoder).
#[derive(Debug, Default)]
pub(super) struct RowGroupMetrics {
    /// Total rows emitted across this row group (used to distinguish 0-row
    /// filtered row groups).
    pub(super) rows_emitted: usize,
    /// Total post-filter surviving rows seen across this row group (used to
    /// distinguish `FilteredOut` from `OffsetSkipped` and as fallback numerator
    /// for `pages_survival_ratio`).
    pub(super) surviving_rows: usize,
    /// Post-filter survivors consumed by global `offset` (restored if an
    /// unemitted row group is cancelled before returning a batch).
    pub(super) offset_consumed: usize,
    pub(super) decode: ScanMetrics,
}

impl RowGroupMetrics {
    pub(super) fn record_emitted(&mut self, rows: usize) {
        self.rows_emitted += rows;
        self.decode.rows_emitted += rows as u64;
    }
}
