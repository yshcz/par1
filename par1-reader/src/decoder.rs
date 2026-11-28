//! The decoder that does no I/O ([`FileDecoder`]), the decode tasks it hands
//! out ([`DecodeTask`]), and the request protocol between it and whoever
//! does its I/O ([`IoRequest`]).
//!
//! The protocol: the decoder names the byte ranges it needs as requests with
//! an id ([`FileDecoder::drain_requests`]); its driver reads them in any
//! grouping and order (typically through an [`IoPlanner`](crate::IoPlanner))
//! and answers by id ([`FileDecoder::complete`], [`FileDecoder::decline`],
//! [`FileDecoder::fail`]). The decoder's polls do CPU work only and never
//! block.

use std::io;
use std::ops::Range;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use par1_format::errors::Result;

use crate::metadata::ReaderMetadata;
use crate::settings::{ReadBuilder, ReadSettings};
use crate::{nyi, nyi_value};

/// The identifier of one logical I/O request.
///
/// An id is unique for the life of the process, across every decoder and
/// loader, so that one [`IoPlanner`](crate::IoPlanner) can serve several of
/// them; it carries no meaning (not an order, not a count).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(pub(crate) u64);

impl RequestId {
    /// A new id, never handed out before in this process: for a caller that
    /// sends requests of its own through a planner.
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
    /// A read ahead. The driver may decline it ([`FileDecoder::decline`]);
    /// the decoder then asks for it again as required when it needs it.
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

/// Why a row group produced no rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SkipReason {
    /// It has no rows, or its selection selects none.
    Empty,
    /// The caller skipped it ([`FileDecoder::skip_row_group`]).
    CallerSkipped,
    /// Its statistics prove that no row passes the filters.
    StatsPruned,
    /// Its bloom filters prove that no row passes the filters.
    BloomPruned,
    /// Its dictionaries prove that no row passes the filters.
    DictionaryPruned,
    /// Its page index proves that no row passes the filters.
    PageIndexPruned,
    /// A dynamic filter, as it is now, rules every row out.
    DynamicFilterPruned,
    /// It was decoded and no row passed the filters.
    FilteredOut,
    /// The limit was reached before it.
    LimitReached,
}

/// The outcome of one CPU-only step of a [`FileDecoder`].
#[derive(Debug)]
pub enum PollDecode<T> {
    /// The next task or batch.
    Ready(T),
    /// A row group of the plan produces nothing. Every such row group is
    /// reported, in plan order, so that a caller tracking row groups stays
    /// in step.
    RowGroupSkipped {
        /// The row group.
        row_group: usize,
        /// Why.
        reason: SkipReason,
    },
    /// The decoder waits for required requests from
    /// [`FileDecoder::drain_requests`].
    NeedIo,
    /// The read is complete.
    Finished,
}

/// The memory a decoder holds, in bytes.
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

/// What a finished [`DecodeTask`] tells its decoder
/// ([`FileDecoder::report_task`]): rows emitted for the limit, counters, and
/// the filter measurements for adaptive ordering.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TaskReport {
    /// The row group of the task.
    pub row_group: usize,
    /// Rows in the batches the task returned.
    pub rows_emitted: usize,
    /// The task's counters.
    pub metrics: DecodeMetrics,
}

/// A decode job that owns every byte it needs: CPU work only, no I/O.
///
/// It is `Send + 'static`, so it can run on any thread. It decodes one
/// window of rows at a time and yields the batches of a row-group-local row
/// range. Once done (or dropped early), [`Self::into_report`] gives the
/// report for [`FileDecoder::report_task`].
#[derive(Debug)]
pub struct DecodeTask {
    row_group: usize,
    row_range: Range<usize>,
    schema: SchemaRef,
    estimated_memory_bytes: usize,
    rows_emitted: usize,
    metrics: DecodeMetrics,
    finished: bool,
}

impl DecodeTask {
    /// The row group the task decodes.
    pub fn row_group(&self) -> usize {
        self.row_group
    }

    /// The rows of the row group the task covers, in row-group-local
    /// coordinates.
    pub fn row_range(&self) -> Range<usize> {
        self.row_range.clone()
    }

    /// The schema of the batches the task yields.
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// An estimate of the task's peak working memory in bytes.
    pub fn estimated_memory_bytes(&self) -> usize {
        self.estimated_memory_bytes
    }

    /// Consumes the task, finished or not, and returns its report.
    pub fn into_report(self) -> TaskReport {
        TaskReport {
            row_group: self.row_group,
            rows_emitted: self.rows_emitted,
            metrics: self.metrics,
        }
    }
}

/// Yields the task's batches, in row order. After an error it yields
/// nothing more.
impl Iterator for DecodeTask {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        self.finished = true;
        Some(nyi("DecodeTask::next"))
    }
}

/// The state machine that executes one read: it does no I/O, owns no thread
/// and never blocks.
///
/// Built by [`ReadBuilder::build_decoder`]. It asks for bytes through
/// [`Self::drain_requests`] and is answered by id. It runs either by
/// [`Self::poll_batch`] (decode in place) or by [`Self::poll_task`] (hand
/// the decoding to the caller's threads); calling `poll_task` while a
/// `poll_batch` row group is partly decoded hands out the rest of it.
/// The plan can change mid-read without rebuilding the decoder.
#[derive(Debug)]
pub struct FileDecoder {
    metadata: ReaderMetadata,
    schema: SchemaRef,
    settings: ReadSettings,
    metrics: DecodeMetrics,
    memory: MemoryUsage,
}

impl FileDecoder {
    /// A builder of a read over `metadata`; the same as [`ReadBuilder::new`].
    pub fn builder(metadata: ReaderMetadata) -> ReadBuilder {
        ReadBuilder::new(metadata)
    }

    /// The schema of the batches the read returns.
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// The metadata of the file read.
    pub fn metadata(&self) -> &ReaderMetadata {
        &self.metadata
    }

    /// The settings the decoder was built with.
    pub(crate) fn settings(&self) -> &ReadSettings {
        &self.settings
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        nyi_value("FileDecoder::drain_requests", ());
        let _ = out;
    }

    /// Answers request `id` with its bytes.
    ///
    /// Fails if `data` is not as long as the request's range, or if `id` is
    /// not a request awaiting an answer. Bytes for a request the decoder no
    /// longer needs (its row group was skipped) are dropped.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        let _ = (id, data);
        nyi("FileDecoder::complete")
    }

    /// Declines prefetch `id`; the decoder asks for its range again, as
    /// required, if it comes to need it. Fails if `id` is required or not a
    /// request awaiting an answer.
    pub fn decline(&mut self, id: RequestId) -> Result<()> {
        let _ = id;
        nyi("FileDecoder::decline")
    }

    /// Reports that request `id` failed. A failed prefetch counts as
    /// declined; a failed required request fails the read, and the next poll
    /// returns the error as [`ParquetError::Io`](crate::ParquetError::Io).
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        nyi_value("FileDecoder::fail", ());
        let _ = (id, error);
    }

    /// Advances the read and returns the next decode task, a skipped row
    /// group, [`PollDecode::NeedIo`], or [`PollDecode::Finished`].
    pub fn poll_task(&mut self) -> Result<PollDecode<DecodeTask>> {
        nyi("FileDecoder::poll_task")
    }

    /// Advances the read and decodes the next batch in place.
    pub fn poll_batch(&mut self) -> Result<PollDecode<RecordBatch>> {
        nyi("FileDecoder::poll_batch")
    }

    /// Takes the report of a task from [`Self::poll_task`]: rows emitted
    /// (for the limit), counters, filter measurements.
    pub fn report_task(&mut self, report: TaskReport) {
        nyi_value("FileDecoder::report_task", ());
        let _ = report;
    }

    /// The next row group of the plan not yet handed out, if any.
    pub fn next_row_group(&self) -> Option<usize> {
        nyi_value("FileDecoder::next_row_group", None)
    }

    /// Whether no row group is partly handed out, so that a plan change
    /// applies from the next row group on.
    pub fn is_at_row_group_boundary(&self) -> bool {
        nyi_value("FileDecoder::is_at_row_group_boundary", true)
    }

    /// Skips `row_group` if it is still to come: its buffered bytes are
    /// released, and it is reported as [`SkipReason::CallerSkipped`].
    /// Returns whether it was skipped.
    pub fn skip_row_group(&mut self, row_group: usize) -> bool {
        let _ = row_group;
        nyi_value("FileDecoder::skip_row_group", false)
    }

    /// Turns the row filters on or off for `row_group` if it is still to
    /// come. Returns whether the change applies.
    pub fn set_row_group_filter_enabled(&mut self, row_group: usize, enabled: bool) -> bool {
        let _ = (row_group, enabled);
        nyi_value("FileDecoder::set_row_group_filter_enabled", false)
    }

    /// Limits the rows still to be returned to `remaining_rows`; a limit
    /// never grows.
    pub fn tighten_limit(&mut self, remaining_rows: usize) {
        nyi_value("FileDecoder::tighten_limit", ());
        let _ = remaining_rows;
    }

    /// The memory the decoder holds now.
    pub fn memory_usage(&self) -> MemoryUsage {
        self.memory
    }

    /// The counters of the read so far.
    pub fn metrics(&self) -> DecodeMetrics {
        self.metrics
    }
}
