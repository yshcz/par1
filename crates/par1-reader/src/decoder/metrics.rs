//! Public decode counters and internal per-filter metrics shared across
//! decoder submodules.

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
pub(crate) struct FilterMetrics {
    /// Selected rows entering this filter before it runs.
    pub(crate) rows_in: u64,
    /// Selected rows still surviving after this filter ran.
    pub(crate) rows_out: u64,
    /// Accumulated filter execution time in nanoseconds, excluding one-time
    /// column initialization overhead.
    pub(crate) run_nanos: u64,
}

impl FilterMetrics {
    /// Rows eliminated by this filter (`rows_in.saturating_sub(rows_out)`).
    #[inline]
    pub(crate) fn rows_dropped(&self) -> u64 {
        self.rows_in.saturating_sub(self.rows_out)
    }
}
