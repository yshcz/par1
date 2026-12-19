//! Logical byte-range request protocol ([`IoRequest`], [`RequestId`],
//! [`IoIntent`], [`RangeKind`]) shared by metadata, page-index, and
//! bloom-filter loaders, [`ParquetScan`](crate::ParquetScan), and
//! [`IoScheduler`](super::IoScheduler).

use std::io;
use std::ops::Range;

use bytes::Bytes;
use par1_format::errors::Result;

/// The identifier of one logical I/O request.
///
/// An id is unique for the life of the process, across every decoder and
/// loader, so that one [`IoScheduler`](super::IoScheduler) can serve several
/// of them; it carries no meaning (not an order, not a count).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(pub(crate) u64);

impl RequestId {
    /// A new id, never handed out before in this process: for a caller that
    /// sends requests of its own through a scheduler.
    pub fn fresh() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        // Ids are I/O-scale events: a `u64` does not wrap in practice.
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// How much a decoder needs a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IoIntent {
    /// The decoder cannot make progress without it. It cannot be declined.
    Required,
    /// A read ahead. The driver may decline it
    /// ([`ParquetScan::decline`](crate::ParquetScan::decline)); the scan
    /// then asks for it again as required when it needs it.
    Prefetch,
}

/// What a requested byte range holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RangeKind {
    /// The tail of the file, of a guessed length, that holds the footer.
    FooterTail,
    /// The footer's Thrift `FileMetaData`, once its length is known.
    Footer,
    /// The column index of one column chunk.
    ColumnIndex,
    /// The offset index of one column chunk.
    OffsetIndex,
    /// The header of one bloom filter (of a guessed length, when the column
    /// chunk does not record the filter's length).
    BloomFilterHeader,
    /// The bitset of one bloom filter.
    BloomFilterBitset,
    /// The dictionary page of one column chunk.
    DictionaryPage,
    /// One or more data pages of one column chunk.
    DataPage,
    /// A whole column chunk.
    ColumnChunk,
}

/// One logical byte range a decoder needs, as named before any coalescing.
///
/// `kind`, `row_group`, `column` and `page` describe this range, not a read
/// that holds it, so that they can serve as a cache key.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IoRequest {
    /// The id to answer with.
    pub id: RequestId,
    /// The bytes needed.
    pub range: Range<u64>,
    /// Whether the request can be declined.
    pub intent: IoIntent,
    /// Lower is needed sooner.
    pub priority: u64,
    /// What the range holds.
    pub kind: RangeKind,
    /// The row group of the range, if it belongs to one.
    pub row_group: Option<u32>,
    /// The leaf column of the range, if it belongs to one.
    pub column: Option<u32>,
    /// The first page of the range in its column chunk, if it is pages.
    pub page: Option<u32>,
}

/// Internal request-driven interface implemented by state machines that emit
/// [`IoRequest`]s and receive their outcomes ([`MetadataLoader`](crate::MetadataLoader),
/// [`PageIndexLoader`](crate::PageIndexLoader),
/// [`BloomFilterLoader`](crate::BloomFilterLoader), and
/// [`ParquetScan`](crate::ParquetScan)).
///
/// Dispatchers drain newly emitted requests with [`Self::drain_requests`] and
/// answer each [`RequestId`] once via [`Self::complete`], [`Self::decline`],
/// or [`Self::fail`].
pub(crate) trait Requester {
    /// Appends the requests made since the last call.
    fn drain_requests(&mut self, out: &mut Vec<IoRequest>);
    /// Answers a request with its bytes.
    fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()>;
    /// Declines a prefetch.
    fn decline(&mut self, id: RequestId) -> Result<()>;
    /// Reports that a request failed.
    fn fail(&mut self, id: RequestId, error: io::Error);
    /// The completed bytes it holds, for the prefetch budget.
    fn buffered_bytes(&self) -> u64;
}
