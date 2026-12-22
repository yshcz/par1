//! Public scan counters ([`ScanMetrics`]), row-group skip reasons
//! ([`SkipReason`]), and memory snapshots ([`MemoryUsage`]).

pub use crate::decode::ScanMetrics;

/// Why a row group produced no rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SkipReason {
    /// It has zero rows, or its explicit row-group entry in
    /// [`Rows::builder`](crate::Rows::builder) selects none.
    Empty,
    /// The caller skipped it via [`ParquetScan::skip_row_group`](super::ParquetScan::skip_row_group).
    CallerSkipped,
    /// Static column-chunk statistics
    /// ([`PruningOptions::row_group_stats`](crate::PruningOptions::row_group_stats)),
    /// static contradictions, or zero-I/O static virtual-column predicates
    /// (active regardless of `row_group_stats`) prove that no row passes the
    /// filters.
    StatsPruned,
    /// Its Split Block Bloom Filters ([`PruningOptions::bloom_filters`](crate::PruningOptions::bloom_filters))
    /// prove that no row passes the filters.
    BloomPruned,
    /// Its page index ([`PruningOptions::page_index`](crate::PruningOptions::page_index))
    /// proves that no row passes the filters.
    PageIndexPruned,
    /// A [`DynamicFilter`](crate::DynamicFilter), at its current snapshot,
    /// rules every row out (via physical metadata pruning or zero-I/O
    /// virtual-column pruning, which runs regardless of
    /// [`PruningOptions::row_group_stats`](crate::PruningOptions::row_group_stats)).
    DynamicFilterPruned,
    /// It was decoded and no row passed the registered [`Filter`](crate::Filter)s.
    FilteredOut,
    /// The row limit ([`ScanOptions::with_limit`](super::ScanOptions::with_limit) or
    /// [`ParquetScan::tighten_limit`](super::ParquetScan::tighten_limit)) was reached before it.
    LimitReached,
    /// The row offset ([`ScanOptions::with_offset`](super::ScanOptions::with_offset))
    /// skips every row of it.
    OffsetSkipped,
}

/// The memory a reader holds, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryUsage {
    /// Completed request bytes not yet decoded.
    pub buffered_compressed_bytes: u64,
    /// The bytes of requests handed out and not yet answered.
    pub in_flight_request_bytes: u64,
    /// Decoded state: dictionaries, partial batches, scratch buffers.
    pub decode_state_bytes: u64,
}
