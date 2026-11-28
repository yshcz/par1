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

mod ranges;
mod task;

use std::collections::{HashMap, VecDeque};
use std::io;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};

use crate::column::{ChunkMeta, ChunkOptions};
use crate::metadata::ReaderMetadata;
use crate::settings::{ReadBuilder, ReadSettings};
use ranges::{chunk_range, needs_parquet_816_padding};
pub(crate) use task::DecodeColumn;
pub use task::DecodeTask;
use task::TaskChunk;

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
    /// The offset ([`ReadBuilder::with_offset`]) skips every row of it.
    OffsetSkipped,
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

impl DecodeMetrics {
    /// Adds `other` to these counters.
    fn add(&mut self, other: &Self) {
        self.row_groups_read += other.row_groups_read;
        self.row_groups_pruned += other.row_groups_pruned;
        self.pages_decompressed += other.pages_decompressed;
        self.pages_skipped += other.pages_skipped;
        self.rows_decoded += other.rows_decoded;
        self.rows_emitted += other.rows_emitted;
        self.compressed_bytes_consumed += other.compressed_bytes_consumed;
    }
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

/// One row group of the plan of a read, not handed out or reported yet.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlanEntry {
    pub(crate) row_group: usize,
    /// Why it produces nothing, if that is known already.
    pub(crate) skip: Option<SkipReason>,
}

/// A request awaiting its answer.
#[derive(Debug, Clone, Copy)]
struct Outstanding {
    /// The column of the request, in the projection.
    slot: usize,
    len: u64,
    /// Whether [`FileDecoder::drain_requests`] handed it out.
    drained: bool,
}

/// The row group at the front of the plan, once its rows are reserved and
/// its chunks requested.
#[derive(Debug)]
struct Fetch {
    /// Its rows to return, row-group-local.
    rows: Range<usize>,
    /// The rows of the offset it took (the first ones).
    offset_taken: usize,
    /// What the footer says about each chunk, and its uncompressed size.
    metas: Vec<(ChunkMeta, u64)>,
    /// The bytes of each chunk, once completed.
    data: Vec<Option<Bytes>>,
    missing: usize,
    /// The bytes completed.
    buffered: u64,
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
///
/// # The plan
///
/// The row groups are read in the order of the plan
/// ([`ReadBuilder::with_row_groups`]), one decode task per row group. The
/// offset and the limit are applied from the row counts of the footer as
/// each row group comes up: a row group that the offset skips entirely, or
/// that the limit does not reach, is not requested, and is reported as
/// [`PollDecode::RowGroupSkipped`]. A task's rows are therefore fixed when
/// it is handed out, and the tasks of a read can run in any order, or at
/// the same time.
///
/// The decoder requests one row group at a time, when it needs it: one
/// required [`RangeKind::ColumnChunk`] request per projected column chunk,
/// with priorities in read order. Each chunk's range is computed from its
/// page offsets and compressed size (never from `file_offset`) and checked
/// against the file's size, if the metadata knows it
/// ([`ReaderMetadata::file_size`]); for an old parquet-mr file, whose sizes
/// leave out the dictionary page header (PARQUET-816), the range is padded
/// by 100 bytes, within the file. A flat chunk must hold as many values as
/// its row group has rows.
///
/// # Errors
///
/// An error of a poll (a corrupt row group, a failed required request,
/// a declined required request) ends the read: every later poll fails.
#[derive(Debug)]
pub struct FileDecoder {
    metadata: ReaderMetadata,
    schema: SchemaRef,
    settings: ReadSettings,
    columns: Arc<[DecodeColumn]>,
    chunk_options: ChunkOptions,
    /// Whether chunk ranges get the PARQUET-816 padding.
    pad_chunks: bool,
    /// The row groups not handed out or reported yet, in order.
    plan: VecDeque<PlanEntry>,
    /// The fetch of the front of `plan`, once it is planned.
    head: Option<Fetch>,
    /// The rows the offset still skips, and the rows the limit still
    /// allows, beyond the row groups handed out and the head.
    offset_left: usize,
    limit_left: usize,
    /// The task [`Self::poll_batch`] decodes.
    current: Option<DecodeTask>,
    /// The requests made and not drained yet.
    requests: Vec<IoRequest>,
    outstanding: HashMap<RequestId, Outstanding>,
    /// Requests handed out that the decoder no longer needs, with their
    /// lengths: their answers are dropped.
    abandoned: HashMap<RequestId, u64>,
    in_flight_bytes: u64,
    next_priority: u64,
    /// The error that ended the read, until a poll returns it.
    error: Option<ParquetError>,
    failed: bool,
    /// The counters of finished and reported tasks, and of skips.
    metrics: DecodeMetrics,
}

impl FileDecoder {
    /// The decoder of a read of `columns` (the leaves of the fields of
    /// `schema`, in order) over the row groups of `plan`.
    pub(crate) fn new(
        metadata: ReaderMetadata,
        schema: SchemaRef,
        settings: ReadSettings,
        columns: Arc<[DecodeColumn]>,
        plan: Vec<PlanEntry>,
    ) -> Self {
        let chunk_options = ChunkOptions {
            verify_checksums: settings.verify_checksums,
            utf8: metadata.schema_options().utf8_mode,
            ..ChunkOptions::default()
        };
        let pad_chunks = needs_parquet_816_padding(
            metadata
                .parquet_metadata()
                .file_metadata
                .created_by
                .as_deref(),
        );
        Self {
            offset_left: settings.offset,
            limit_left: settings.limit.unwrap_or(usize::MAX),
            metadata,
            schema,
            settings,
            columns,
            chunk_options,
            pad_chunks,
            plan: plan.into(),
            head: None,
            current: None,
            requests: Vec::new(),
            outstanding: HashMap::new(),
            abandoned: HashMap::new(),
            in_flight_bytes: 0,
            next_priority: 0,
            error: None,
            failed: false,
            metrics: DecodeMetrics::default(),
        }
    }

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
        for request in self.requests.drain(..) {
            if let Some(o) = self.outstanding.get_mut(&request.id) {
                o.drained = true;
                self.in_flight_bytes += o.len;
            }
            out.push(request);
        }
    }

    /// Answers request `id` with its bytes.
    ///
    /// Fails if `data` is not as long as the request's range, or if `id` is
    /// not a request awaiting an answer. Bytes for a request the decoder no
    /// longer needs (its row group was skipped, or the read failed) are
    /// dropped.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        if let Some(len) = self.abandoned.remove(&id) {
            self.in_flight_bytes -= len;
            return Ok(());
        }
        let Some(&request) = self.outstanding.get(&id) else {
            return Err(unknown_request(id));
        };
        if data.len() as u64 != request.len {
            return Err(ParquetError::InvalidInput(format!(
                "I/O request {id:?} of {} bytes answered with {} bytes",
                request.len,
                data.len()
            )));
        }
        self.answered(id);
        let Some(fetch) = &mut self.head else {
            return Err(ParquetError::General(format!(
                "I/O request {id:?} has no row group to go to"
            )));
        };
        if let Some(slot) = fetch.data.get_mut(request.slot) {
            if slot.is_none() {
                fetch.missing -= 1;
                fetch.buffered += request.len;
            }
            *slot = Some(data);
        }
        Ok(())
    }

    /// Declines prefetch `id`; the decoder asks for its range again, as
    /// required, if it comes to need it. Fails if `id` is required (which
    /// also fails the read: the next poll returns the error) or not a
    /// request awaiting an answer.
    ///
    /// The decoder makes no prefetches yet: every request it makes is
    /// required.
    pub fn decline(&mut self, id: RequestId) -> Result<()> {
        if let Some(len) = self.abandoned.remove(&id) {
            self.in_flight_bytes -= len;
            return Ok(());
        }
        if !self.outstanding.contains_key(&id) {
            return Err(unknown_request(id));
        }
        self.answered(id);
        let message = format!("I/O request {id:?} is required and cannot be declined");
        self.set_error(ParquetError::InvalidInput(message.clone()));
        Err(ParquetError::InvalidInput(message))
    }

    /// Reports that request `id` failed. A failed prefetch counts as
    /// declined; a failed required request fails the read, and the next poll
    /// returns the error as [`ParquetError::Io`].
    /// An `id` not awaiting an answer is ignored.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        if let Some(len) = self.abandoned.remove(&id) {
            self.in_flight_bytes -= len;
        } else if self.outstanding.contains_key(&id) {
            self.answered(id);
            self.set_error(ParquetError::Io(error));
        }
    }

    /// Advances the read and returns the next decode task, a skipped row
    /// group, [`PollDecode::NeedIo`], or [`PollDecode::Finished`].
    ///
    /// Rows of the tasks handed out are the tasks': the decoder does not
    /// count them again (see [`Self::tighten_limit`]).
    pub fn poll_task(&mut self) -> Result<PollDecode<DecodeTask>> {
        self.check_failed()?;
        if let Some(task) = self.current.take() {
            if !task.is_done() {
                return Ok(PollDecode::Ready(task));
            }
            self.metrics.add(&task.metrics());
        }
        let step = self.advance();
        self.guard(step)
    }

    /// Advances the read and decodes the next batch in place.
    pub fn poll_batch(&mut self) -> Result<PollDecode<RecordBatch>> {
        loop {
            self.check_failed()?;
            if let Some(task) = &mut self.current {
                match task.next() {
                    Some(Ok(batch)) => return Ok(PollDecode::Ready(batch)),
                    Some(Err(e)) => {
                        self.finish_current();
                        return self.guard(Err(e));
                    }
                    None => self.finish_current(),
                }
            }
            let step = self.advance();
            match self.guard(step)? {
                PollDecode::Ready(task) => self.current = Some(task),
                PollDecode::RowGroupSkipped { row_group, reason } => {
                    return Ok(PollDecode::RowGroupSkipped { row_group, reason });
                }
                PollDecode::NeedIo => return Ok(PollDecode::NeedIo),
                PollDecode::Finished => return Ok(PollDecode::Finished),
            }
        }
    }

    /// Takes the report of a task from [`Self::poll_task`]: its counters
    /// join the decoder's [`Self::metrics`]. The rows of a task are fixed
    /// when it is handed out, so the report does not change the plan.
    pub fn report_task(&mut self, report: TaskReport) {
        self.metrics.add(&report.metrics);
    }

    /// The next row group of the plan not yet handed out or reported, if
    /// any; it may still turn out to be skipped (by the offset or the
    /// limit).
    pub fn next_row_group(&self) -> Option<usize> {
        self.plan.front().map(|entry| entry.row_group)
    }

    /// Whether no row group is partly handed out, so that a plan change
    /// applies from the next row group on: [`Self::poll_batch`] has not
    /// returned some, but not all, of the batches of a row group.
    pub fn is_at_row_group_boundary(&self) -> bool {
        self.current.as_ref().is_none_or(DecodeTask::is_done)
    }

    /// Skips `row_group` if it is still to come (every time the plan has
    /// it): its requests are dropped, its buffered bytes released, and it is
    /// reported as [`SkipReason::CallerSkipped`]. Its rows no longer count
    /// for the offset and the limit, which go on to the next row groups.
    /// Returns whether it was skipped.
    pub fn skip_row_group(&mut self, row_group: usize) -> bool {
        let mut skipped = false;
        for at in 0..self.plan.len() {
            let Some(entry) = self.plan.get_mut(at) else {
                break;
            };
            if entry.row_group != row_group || entry.skip.is_some() {
                continue;
            }
            entry.skip = Some(SkipReason::CallerSkipped);
            skipped = true;
            if at == 0
                && let Some(fetch) = self.head.take()
            {
                self.offset_left += fetch.offset_taken;
                self.limit_left = self.limit_left.saturating_add(fetch.rows.len());
                self.abandon_requests();
            }
        }
        skipped
    }

    /// Turns the row filters on or off for `row_group` if it is still to
    /// come. Returns whether the change applies: never yet, as the reads
    /// built so far have no filters.
    pub fn set_row_group_filter_enabled(&mut self, row_group: usize, enabled: bool) -> bool {
        let _ = (row_group, enabled);
        false
    }

    /// Limits the rows still to be returned to `remaining_rows`; a limit
    /// never grows.
    ///
    /// The rows count from the next one [`Self::poll_batch`] returns, the
    /// rest of a row group it decodes included; the rows of tasks
    /// [`Self::poll_task`] handed out already are not counted (each such
    /// task returns the rows it was handed out with). Row groups the new
    /// limit does not reach are reported as [`SkipReason::LimitReached`].
    pub fn tighten_limit(&mut self, remaining_rows: usize) {
        let mut budget = remaining_rows;
        if let Some(task) = &mut self.current {
            let keep = task.rows_left().min(budget);
            task.tighten(keep);
            budget -= keep;
        }
        if let Some(fetch) = &mut self.head {
            let keep = fetch.rows.len().min(budget);
            fetch.rows.end = fetch.rows.start + keep;
            budget -= keep;
            if keep == 0 {
                self.head = None;
                self.abandon_requests();
                if let Some(entry) = self.plan.front_mut() {
                    entry.skip = Some(SkipReason::LimitReached);
                }
            }
        }
        self.limit_left = self.limit_left.min(budget);
    }

    /// The memory the decoder holds now: the decode state is an estimate,
    /// of a batch of the row group [`Self::poll_batch`] decodes.
    pub fn memory_usage(&self) -> MemoryUsage {
        let head = self.head.as_ref().map_or(0, |fetch| fetch.buffered);
        let current = self.current.as_ref();
        MemoryUsage {
            buffered_compressed_bytes: head + current.map_or(0, DecodeTask::buffered_bytes),
            in_flight_request_bytes: self.in_flight_bytes,
            decode_state_bytes: current.filter(|task| !task.is_done()).map_or(0, |task| {
                let chunks = usize::try_from(task.buffered_bytes()).unwrap_or(usize::MAX);
                task.estimated_memory_bytes().saturating_sub(chunks) as u64
            }),
        }
    }

    /// The counters of the read so far: those of the row groups decoded in
    /// place and of the reported tasks, and the skips. Pages are not
    /// counted yet.
    pub fn metrics(&self) -> DecodeMetrics {
        let mut metrics = self.metrics;
        if let Some(task) = &self.current {
            metrics.add(&task.metrics());
        }
        metrics
    }

    /// Fails if the read failed: the error first, then a generic one.
    fn check_failed(&mut self) -> Result<()> {
        if !self.failed {
            return Ok(());
        }
        Err(self
            .error
            .take()
            .unwrap_or_else(|| ParquetError::General("The read failed already".to_string())))
    }

    /// Ends the read with the error of `result`, if it is one.
    fn guard<T>(&mut self, result: Result<T>) -> Result<T> {
        result.map_err(|e| {
            self.set_error(e);
            self.error
                .take()
                .unwrap_or_else(|| ParquetError::General("The read failed already".to_string()))
        })
    }

    /// Ends the read with `error` (unless it ended already): the next poll
    /// returns it. The answers to requests in flight are dropped.
    fn set_error(&mut self, error: ParquetError) {
        if self.failed {
            return;
        }
        self.failed = true;
        self.error = Some(error);
        self.head = None;
        self.current = None;
        self.abandon_requests();
    }

    /// Drops the answered request `id` from those awaiting an answer.
    fn answered(&mut self, id: RequestId) {
        if let Some(request) = self.outstanding.remove(&id)
            && request.drained
        {
            self.in_flight_bytes -= request.len;
        }
    }

    /// Drops every request awaiting an answer: those not drained are
    /// forgotten, those in flight are answered into the void.
    fn abandon_requests(&mut self) {
        self.requests.clear();
        for (id, request) in self.outstanding.drain() {
            if request.drained {
                self.abandoned.insert(id, request.len);
            }
        }
    }

    /// Adds the counters of the in-place task to the decoder's, and drops it.
    fn finish_current(&mut self) {
        if let Some(task) = self.current.take() {
            self.metrics.add(&task.metrics());
        }
    }

    /// Reports `row_group` as skipped.
    fn skipped<T>(&mut self, row_group: usize, reason: SkipReason) -> PollDecode<T> {
        self.metrics.row_groups_pruned += 1;
        PollDecode::RowGroupSkipped { row_group, reason }
    }

    /// The next step of the plan: a task, a skip, a wait or the end.
    fn advance(&mut self) -> Result<PollDecode<DecodeTask>> {
        if let Some(fetch) = &self.head {
            if fetch.missing > 0 {
                return Ok(PollDecode::NeedIo);
            }
            let (Some(fetch), Some(entry)) = (self.head.take(), self.plan.pop_front()) else {
                return Err(ParquetError::General(
                    "The decoder fetched a row group not in its plan".to_string(),
                ));
            };
            let chunks = fetch
                .metas
                .into_iter()
                .zip(fetch.data)
                .map(|((meta, uncompressed_size), data)| TaskChunk {
                    data: data.unwrap_or_default(),
                    meta,
                    uncompressed_size,
                })
                .collect();
            return Ok(PollDecode::Ready(self.task(
                entry.row_group,
                fetch.rows,
                chunks,
            )));
        }

        let Some(&entry) = self.plan.front() else {
            return Ok(PollDecode::Finished);
        };
        let row_group = entry.row_group;
        if let Some(reason) = entry.skip {
            self.plan.pop_front();
            return Ok(self.skipped(row_group, reason));
        }
        let (rows, offset_taken) = match self.reserve(row_group)? {
            Ok(reserved) => reserved,
            Err(reason) => {
                self.plan.pop_front();
                return Ok(self.skipped(row_group, reason));
            }
        };
        if self.columns.is_empty() {
            self.plan.pop_front();
            return Ok(PollDecode::Ready(self.task(row_group, rows, Vec::new())));
        }
        self.request(row_group, rows, offset_taken)?;
        Ok(PollDecode::NeedIo)
    }

    /// A task of `rows` of `row_group`.
    fn task(&self, row_group: usize, rows: Range<usize>, chunks: Vec<TaskChunk>) -> DecodeTask {
        DecodeTask::new(
            row_group,
            rows,
            Arc::clone(&self.schema),
            Arc::clone(&self.columns),
            chunks,
            self.settings.batch_size,
            self.chunk_options,
        )
    }

    /// The number of rows of `row_group`, per the footer.
    fn row_count(&self, row_group: usize) -> Result<usize> {
        let rows = self
            .metadata
            .parquet_metadata()
            .row_groups
            .get(row_group)
            .map(|rg| rg.num_rows)
            .ok_or_else(|| {
                ParquetError::General(format!("The file has no row group {row_group}"))
            })?;
        usize::try_from(rows)
            .map_err(|_| ParquetError::General(format!("Row group {row_group} has {rows} rows")))
    }

    /// Takes the rows of `row_group` from the offset and the limit: the rows
    /// to return and the offset's share, or why there are none.
    fn reserve(
        &mut self,
        row_group: usize,
    ) -> Result<std::result::Result<(Range<usize>, usize), SkipReason>> {
        let rows = self.row_count(row_group)?;
        if rows == 0 {
            return Ok(Err(SkipReason::Empty));
        }
        if self.limit_left == 0 {
            return Ok(Err(SkipReason::LimitReached));
        }
        let taken = self.offset_left.min(rows);
        self.offset_left -= taken;
        if taken == rows {
            return Ok(Err(SkipReason::OffsetSkipped));
        }
        let len = (rows - taken).min(self.limit_left);
        self.limit_left -= len;
        Ok(Ok((taken..taken + len, taken)))
    }

    /// Requests the chunks of the projected columns of `row_group`, of which
    /// `rows` are to be returned, and makes it the head.
    fn request(&mut self, row_group: usize, rows: Range<usize>, offset_taken: usize) -> Result<()> {
        let parquet = self.metadata.parquet_metadata();
        let Some(rg) = parquet.row_groups.get(row_group) else {
            return Err(ParquetError::General(format!(
                "The file has no row group {row_group}"
            )));
        };
        let file_size = self.metadata.file_size();
        let mut metas = Vec::with_capacity(self.columns.len());
        let mut ranges = Vec::with_capacity(self.columns.len());
        for column in self.columns.iter() {
            let Some(chunk) = rg.columns.get(column.leaf) else {
                return Err(ParquetError::General(format!(
                    "Row group {row_group} has {} column chunks, the schema {} leaves",
                    rg.columns.len(),
                    self.metadata.parquet_schema().num_columns()
                )));
            };
            let name = || column.descriptor.path().parts().join(".");
            if chunk.num_values != rg.num_rows {
                return Err(ParquetError::General(format!(
                    "The column chunk of {} in row group {row_group} has {} values, its row group \
                     {} rows",
                    name(),
                    chunk.num_values,
                    rg.num_rows
                )));
            }
            let range = chunk_range(chunk, file_size, self.pad_chunks).map_err(|e| match e {
                ParquetError::General(m) => ParquetError::General(format!(
                    "The column chunk of {} in row group {row_group}: {m}",
                    name()
                )),
                e => e,
            })?;
            if range.is_empty() {
                return Err(ParquetError::General(format!(
                    "The column chunk of {} in row group {row_group} has no bytes and {} values",
                    name(),
                    chunk.num_values
                )));
            }
            let uncompressed = u64::try_from(chunk.total_uncompressed_size).unwrap_or(0);
            metas.push((ChunkMeta::from_metadata(chunk, range.start)?, uncompressed));
            ranges.push(range);
        }

        let row_group_id = u32::try_from(row_group).ok();
        for (slot, (range, column)) in ranges.into_iter().zip(self.columns.iter()).enumerate() {
            let id = RequestId::fresh();
            self.outstanding.insert(
                id,
                Outstanding {
                    slot,
                    len: range.end - range.start,
                    drained: false,
                },
            );
            self.requests.push(IoRequest {
                id,
                range,
                intent: IoIntent::Required,
                priority: self.next_priority,
                kind: RangeKind::ColumnChunk,
                row_group: row_group_id,
                column: u32::try_from(column.leaf).ok(),
                page: None,
            });
            self.next_priority += 1;
        }
        self.head = Some(Fetch {
            rows,
            offset_taken,
            missing: metas.len(),
            data: vec![None; metas.len()],
            metas,
            buffered: 0,
        });
        Ok(())
    }
}

/// The error of an answer to a request the decoder did not make or no
/// longer awaits.
fn unknown_request(id: RequestId) -> ParquetError {
    ParquetError::InvalidInput(format!(
        "I/O request {id:?} does not await an answer from the decoder"
    ))
}

#[cfg(test)]
mod tests;
