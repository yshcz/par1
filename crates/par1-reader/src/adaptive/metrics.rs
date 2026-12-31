//! Per-filter runtime measurement counters consumed by adaptive ranking and
//! cross-row-group feedback.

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
