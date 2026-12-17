//! Public decode counters and per-row-group reports shared across decoder
//! submodules.

/// Counters of a read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodeMetrics {
    /// Row groups decoded.
    pub row_groups_read: u64,
    /// Row groups skipped without decoding any page.
    pub row_groups_pruned: u64,
    /// Pages decompressed.
    pub pages_decompressed: u64,
    /// Pages skipped without decompressing them.
    pub pages_skipped: u64,
    /// Rows decoded, before filters.
    pub rows_decoded: u64,
    /// Rows in the batches returned.
    pub rows_emitted: u64,
    /// Compressed bytes the decoder consumed.
    pub compressed_bytes_consumed: u64,
}

impl DecodeMetrics {
    /// Adds `other` to these counters.
    ///
    /// The counters saturate: row counts come from the footer, and an empty
    /// projection emits a row group's claimed rows without decoding them.
    pub(super) fn add(&mut self, other: &Self) {
        let add = |a: &mut u64, b: u64| *a = a.saturating_add(b);
        add(&mut self.row_groups_read, other.row_groups_read);
        add(&mut self.row_groups_pruned, other.row_groups_pruned);
        add(&mut self.pages_decompressed, other.pages_decompressed);
        add(&mut self.pages_skipped, other.pages_skipped);
        add(&mut self.rows_decoded, other.rows_decoded);
        add(&mut self.rows_emitted, other.rows_emitted);
        add(
            &mut self.compressed_bytes_consumed,
            other.compressed_bytes_consumed,
        );
    }
}

/// Runtime counters for one filter over a row group.
///
/// Run time excludes one-time column initialization (opening the column
/// decoder, decoding its dictionary page, and reading column chunks or pages)
/// so [`FilterOrder::Adaptive`](crate::FilterOrder::Adaptive) compares
/// steady-state filter cost per row dropped.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FilterMetrics {
    /// Selected rows entering this filter before it runs.
    pub rows_in: u64,
    /// Selected rows still surviving after this filter ran.
    pub rows_out: u64,
    /// Accumulated filter execution time in nanoseconds, excluding one-time
    /// column initialization overhead.
    pub run_nanos: u64,
}

impl FilterMetrics {
    /// Rows eliminated by this filter (`rows_in.saturating_sub(rows_out)`).
    #[inline]
    pub fn rows_dropped(&self) -> u64 {
        self.rows_in.saturating_sub(self.rows_out)
    }
}

/// What a finished [`RowGroupDecoder`](super::RowGroupDecoder) tells its
/// [`FileDecoder`](super::FileDecoder)
/// ([`FileDecoder::report_row_group`](super::FileDecoder::report_row_group)):
/// counters, per-filter evaluation metrics, and observed page survival ratio
/// for adaptive scheduling.
///
/// Reporting is optional and strictly advisory for metrics and adaptive
/// feedback; dropping, duplicating, or reordering reports never affects
/// global `offset` or `limit` accounting.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RowGroupReport {
    /// The row group index.
    pub row_group: usize,
    /// Rows in the batches the row group decoder returned (since it was handed
    /// out: not those [`FileDecoder::poll_batch`](super::FileDecoder::poll_batch)
    /// returned of its row group before).
    pub rows_emitted: usize,
    /// The row group decoder's counters.
    pub metrics: DecodeMetrics,
    /// Per-filter evaluation counters in caller registration order
    /// (`0..num_filters`), or empty when no filters ran on this row group.
    pub filter_metrics: Vec<FilterMetrics>,
    /// Observed fraction of candidate payload pages (or decoded rows when no
    /// payload offset index is available) that survived filtering (`0.0..=1.0`),
    /// or `None` when no filtered rows were decoded.
    pub pages_survival_ratio: Option<f64>,
    /// Compressed-byte-weighted fraction of candidate indexed payload pages
    /// that survived filtering (`0.0..=1.0`), or `None` when no indexed payload
    /// pages were candidates. Used internally for adaptive fetch scheduling.
    pub(crate) payload_bytes_survival_ratio: Option<f64>,
    /// Whether a complete filtered row group had any survivors before offset and limit.
    pub(crate) predicate_hit: Option<bool>,
    /// Internal per-filter scanned row counts aligned with `filter_metrics`
    /// for unbiased per-row cost estimation across row groups.
    pub(crate) filter_input_rows: Vec<u64>,
}
