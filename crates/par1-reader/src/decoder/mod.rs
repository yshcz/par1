//! Core read execution engine: [`FileDecoder`] orchestrates row-group plans
//! and emits logical byte-range requests ([`IoRequest`]), while
//! [`RowGroupDecoder`] decodes one row group from owned column-chunk bytes into
//! Arrow [`RecordBatch`]es.
//!
//! # Execution model
//!
//! 1. Call [`FileDecoder::poll_batch`] to decode batches directly, or
//!    [`FileDecoder::poll_row_group`] to take each [`RowGroupDecoder`] as its
//!    row group's bytes become ready.
//! 2. When [`PollDecode::NeedIo`] is returned, drain pending requests with
//!    [`FileDecoder::drain_requests`] and schedule them through an
//!    [`IoScheduler`](crate::IoScheduler) or custom I/O driver.
//! 3. Deliver results back by [`RequestId`] via [`FileDecoder::complete`],
//!    [`FileDecoder::decline`], or [`FileDecoder::fail`].

mod compact;
mod ranges;
mod row_group;

use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};

use crate::column::{ChunkMeta, ChunkOptions};
use crate::filter::compile::CompiledFilters;
use crate::filter::{Filter, FilterOrder};
use crate::io::{IoHints, IoIntent, IoRequest, RangeKind, RequestId};
use crate::metadata::ReaderMetadata;
use crate::pruning::StatisticsTrustPolicy;
use crate::pruning::stats::{RowGroupStatsOutcome, eval_row_group_stats};
use crate::selection::RowSelection;
use crate::settings::{FetchPolicy, Projection, PruningOptions, RowGroupSpec, VirtualColumn};
use ranges::{chunk_range, pad_range};
pub use row_group::RowGroupDecoder;
use row_group::{ActiveFilters, RowGroupChunk, RowGroupPlan};
pub(crate) use row_group::{ColumnRole, DecodeColumn, DecodeLeaf, FilterBinding};

/// The settings a [`FileDecoderBuilder`](crate::FileDecoderBuilder) gathers, read by the
/// [`FileDecoder`].
#[derive(Debug, Clone)]
pub(crate) struct ReadSettings {
    pub(crate) projection: Projection,
    pub(crate) virtual_columns: Vec<VirtualColumn>,
    /// `None` reads every row group in file order.
    pub(crate) row_groups: Option<Vec<RowGroupSpec>>,
    pub(crate) filters: Vec<Filter>,
    pub(crate) filter_order: FilterOrder,
    pub(crate) pruning: PruningOptions,
    pub(crate) limit: Option<usize>,
    pub(crate) offset: usize,
    pub(crate) batch_size: usize,
    pub(crate) batch_bytes: usize,
    pub(crate) window_bytes: usize,
    pub(crate) fetch_policy: FetchPolicy,
    pub(crate) prefetch_bytes: u64,
    pub(crate) io_hints: Option<IoHints>,
    pub(crate) verify_checksums: bool,
    /// [`ChunkOptions::max_row_bytes`]; not on the builder yet.
    pub(crate) max_row_bytes: usize,
}

impl Default for ReadSettings {
    fn default() -> Self {
        Self {
            projection: Projection::All,
            virtual_columns: Vec::new(),
            row_groups: None,
            filters: Vec::new(),
            filter_order: FilterOrder::default(),
            pruning: PruningOptions::default(),
            limit: None,
            offset: 0,
            batch_size: 8192,
            batch_bytes: 16 * 1024 * 1024,
            window_bytes: 16 * 1024 * 1024,
            fetch_policy: FetchPolicy::default(),
            prefetch_bytes: 64 * 1024 * 1024,
            io_hints: None,
            verify_checksums: false,
            max_row_bytes: crate::column::DEFAULT_MAX_ROW_BYTES,
        }
    }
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
    /// The offset ([`FileDecoderBuilder::with_offset`](crate::FileDecoderBuilder::with_offset)) skips every row of it.
    OffsetSkipped,
}

/// The outcome of one CPU-only step of a [`FileDecoder`].
#[derive(Debug)]
pub enum PollDecode<T> {
    /// The next row group decoder or record batch.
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
    ///
    /// The counters saturate: row counts come from the footer, and an empty
    /// projection emits a row group's claimed rows without decoding them.
    fn add(&mut self, other: &Self) {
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

/// What a finished [`RowGroupDecoder`] tells its [`FileDecoder`]
/// ([`FileDecoder::report_row_group`]): rows emitted for the limit, counters, and
/// the filter measurements for adaptive ordering.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RowGroupReport {
    /// The row group index.
    pub row_group: usize,
    /// Rows in the batches the row group decoder returned (since it was handed
    /// out: not those [`FileDecoder::poll_batch`] returned of its row group
    /// before).
    pub rows_emitted: usize,
    /// The row group decoder's counters.
    pub metrics: DecodeMetrics,
}

/// One row group occurrence of the plan of a read, not handed out or reported
/// yet. Each occurrence gets a stable [`plan_idx`](Self::plan_idx) so
/// duplicate or reordered plans (such as `[1, 1, 2, 1, 0]`) identify
/// ownership unambiguously.
#[derive(Debug, Clone)]
pub(crate) struct PlanEntry {
    /// Stable occurrence index in the original plan.
    pub(crate) plan_idx: usize,
    /// File row group index.
    pub(crate) row_group: usize,
    /// Optional RG-local row selection from [`RowGroupSpec::selection`].
    pub(crate) selection: Option<RowSelection>,
    /// Whether the read's row filters apply to this occurrence.
    pub(crate) apply_filters: bool,
    /// Why it produces nothing, if that is known already.
    pub(crate) skip: Option<SkipReason>,
}

/// Which pipeline stage owns an in-flight [`IoRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestStage {
    /// Full column chunk fetch (`RangeKind::ColumnChunk`).
    Chunk,
}

/// A request awaiting its answer, owned by one plan occurrence (`plan_idx`).
#[derive(Debug, Clone, Copy)]
struct Outstanding {
    /// Stable occurrence index of the owning [`PlanEntry`].
    plan_idx: usize,
    /// Pipeline stage that issued this request.
    stage: RequestStage,
    /// Whether this request is required or a declinable prefetch.
    intent: IoIntent,
    /// The column slot of the request within its stage.
    slot: usize,
    len: u64,
    /// Whether [`FileDecoder::drain_requests`] handed it out.
    drained: bool,
}

/// Lifecycle state of one projected leaf chunk slot within a [`Fetch`].
#[derive(Debug)]
enum SlotState {
    /// Request issued and awaiting an answer.
    InFlight { id: RequestId, intent: IoIntent },
    /// A prefetch was declined or failed; upgraded once to a fresh
    /// [`IoIntent::Required`] request when this fetch needs it to make progress.
    Declined,
    /// Chunk bytes received.
    Ready(Bytes),
}

/// One unique leaf chunk tracked by a [`Fetch`].
#[derive(Debug)]
struct ChunkSlot {
    /// Leaf index in the Parquet schema (for [`IoRequest::column`]).
    leaf: usize,
    /// Byte range of the chunk in the file (padded if PARQUET-816 applies).
    range: Range<u64>,
    /// Footer chunk metadata and uncompressed size estimate.
    meta: ChunkMeta,
    uncompressed_size: u64,
    /// Current fetch state.
    state: SlotState,
}

/// The row group at the front of the plan, once its chunks are requested.
#[derive(Debug)]
struct Fetch {
    /// Stable occurrence index of the owning [`PlanEntry`].
    plan_idx: usize,
    /// File row group index.
    row_group: usize,
    /// Initial RG-local selection (already offset/limit-sliced for static RGs).
    selection: RowSelection,
    /// Whether filters run dynamically on this row group.
    dynamic: bool,
    /// Active filters attached to the row group decoder once ready.
    active_filters: Option<ActiveFilters>,
    /// Rows reserved from `offset_left` (static RGs only; 0 for dynamic).
    offset_taken: usize,
    /// Rows reserved from `limit_left` (static RGs only; 0 for dynamic).
    limit_taken: usize,
    /// One slot per unique leaf fetched for this row group.
    slots: Vec<ChunkSlot>,
    /// Slots not yet in [`SlotState::Ready`].
    missing: usize,
    /// The bytes completed.
    buffered: u64,
}

/// File-level read state machine: coordinates row-group plans, row filters,
/// `offset` and `limit`, and logical byte-range requests.
///
/// Built by [`FileDecoderBuilder::build`](crate::FileDecoderBuilder::build).
/// It emits byte-range requests through [`Self::drain_requests`] and receives
/// answers by [`RequestId`]. It runs either via [`Self::poll_batch`] (decoding
/// batches in place) or via [`Self::poll_row_group`] (handing out a
/// self-contained [`RowGroupDecoder`] per row group); calling `poll_row_group`
/// while a `poll_batch` row group is partly decoded hands out the rest of it.
/// The plan can change mid-read without rebuilding the decoder.
///
/// # The plan
///
/// The row groups are read in the order of the plan
/// ([`FileDecoderBuilder::with_row_groups`](crate::FileDecoderBuilder::with_row_groups)),
/// one [`RowGroupDecoder`] per row group. For unfiltered or statically proven
/// row groups, offset and limit are applied directly from footer counts and
/// selections without I/O; for dynamically filtered row groups, surviving rows
/// are counted after filtering and global offset/limit advance strictly in plan
/// order. Each handed-out [`RowGroupDecoder`] is independent of later plan
/// changes.
///
/// The decoder requests one row group at a time, when it needs it: one
/// required [`RangeKind::ColumnChunk`] request per needed leaf column chunk,
/// with priorities in read order. Each chunk's range is computed from its
/// page offsets and compressed size (never from `file_offset`) and checked
/// against the file's size ([`ReaderMetadata::file_size`]): it must be
/// non-empty and end within the file, and the fetched chunks of a row group
/// must not claim more bytes together than the file has (chunks are disjoint),
/// so that the bytes requested and held for a row group are bounded by the
/// file's size. For an old parquet-mr file, whose sizes leave out the
/// dictionary page header (PARQUET-816), each range is then padded by 100
/// bytes, within the file. A chunk must hold as many values as its row group
/// has rows, or more for a column with repetition.
///
/// A read that projects no column ([`Projection::None`]) yields one batch of
/// no columns per surviving row group (decoding only filter-referenced columns
/// when filters are active): the batch size does not apply, as such a batch
/// costs the same whatever its row count.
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
    /// Unified column table: `0..output_columns` are output columns;
    /// `output_columns..` are `FilterOnly` columns.
    columns: Arc<[DecodeColumn]>,
    output_columns: usize,
    compiled_filters: Option<Arc<CompiledFilters>>,
    filter_bindings: Arc<[FilterBinding]>,
    chunk_options: ChunkOptions,
    /// Whether chunk ranges get the PARQUET-816 padding.
    pad_chunks: bool,
    /// The row groups not handed out or reported yet, in order.
    plan: VecDeque<PlanEntry>,
    /// Per row group of the file, the entries of `plan` of it without a
    /// skip reason, and whether the caller skipped it
    /// ([`Self::skip_row_group`]): a skip is O(1), whatever the plan.
    to_come: Vec<usize>,
    caller_skipped: Vec<bool>,
    /// The fetch of the front of `plan`, once it is planned.
    head: Option<Fetch>,
    /// The rows the offset still skips, and the rows the limit still
    /// allows (`None` without a limit), beyond the static row groups handed
    /// out and static `head`.
    offset_left: usize,
    limit_left: Option<usize>,
    /// The row group decoder [`Self::poll_batch`] decodes in place.
    current: Option<RowGroupDecoder>,
    /// The requests made and not drained yet.
    requests: Vec<IoRequest>,
    outstanding: HashMap<RequestId, Outstanding>,
    /// Requests handed out that the decoder no longer needs, with their
    /// lengths: their answers are dropped. Cleared when the read finishes.
    abandoned: HashMap<RequestId, u64>,
    in_flight_bytes: u64,
    next_priority: u64,
    /// The error that ended the read, until a poll returns it.
    error: Option<ParquetError>,
    failed: bool,
    /// The counters of finished and reported row group decoders, and of skips.
    metrics: DecodeMetrics,
}

impl FileDecoder {
    /// The decoder of a read of `columns` (`0..output_columns` output,
    /// `output_columns..` filter-only) over the row groups of `plan`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor receiving builder-resolved plan and filter bindings"
    )]
    pub(crate) fn new(
        metadata: ReaderMetadata,
        schema: SchemaRef,
        settings: ReadSettings,
        columns: Arc<[DecodeColumn]>,
        output_columns: usize,
        compiled_filters: Option<Arc<CompiledFilters>>,
        filter_bindings: Arc<[FilterBinding]>,
        plan: Vec<PlanEntry>,
    ) -> Self {
        let writer = metadata.parquet_metadata().file_metadata.writer_version();
        let chunk_options = ChunkOptions {
            verify_checksums: settings.verify_checksums,
            utf8: metadata.schema_options().utf8_mode,
            max_row_bytes: settings.max_row_bytes,
            v2_always_compressed: writer.marks_compressed_v2_pages_uncompressed(),
            ..ChunkOptions::default()
        };
        let pad_chunks = writer.omits_dictionary_header_from_chunk_size();
        let num_row_groups = metadata.parquet_metadata().row_groups.len();
        let mut to_come = vec![0usize; num_row_groups];
        for entry in plan.iter().filter(|entry| entry.skip.is_none()) {
            if let Some(count) = to_come.get_mut(entry.row_group) {
                *count += 1;
            }
        }
        Self {
            to_come,
            caller_skipped: vec![false; num_row_groups],
            offset_left: settings.offset,
            limit_left: settings.limit,
            metadata,
            schema,
            settings,
            columns,
            output_columns,
            compiled_filters,
            filter_bindings,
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
    /// longer needs (its row group was skipped or cut by the limit, or the
    /// read failed) are dropped.
    ///
    /// Such an abandoned request needs no answer: a driver may answer it
    /// (with [`Self::complete`], [`Self::decline`] or [`Self::fail`], each
    /// accepted and dropped), cancel its read, or forget it. Until it is
    /// answered, [`MemoryUsage::in_flight_request_bytes`] counts it; once a
    /// poll returns [`PollDecode::Finished`], the decoder forgets every
    /// abandoned request, and an answer to one is then an unknown id.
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
        match request.stage {
            RequestStage::Chunk => {
                let Some(fetch) = self.fetch_for_mut(request.plan_idx) else {
                    return Err(ParquetError::General(format!(
                        "I/O request {id:?} has no row group to go to"
                    )));
                };
                if let Some(slot) = fetch.slots.get_mut(request.slot)
                    && matches!(slot.state, SlotState::InFlight { id: active, .. } if active == id)
                {
                    fetch.missing -= 1;
                    fetch.buffered += request.len;
                    slot.state = SlotState::Ready(data);
                }
            }
        }
        Ok(())
    }

    /// Declines prefetch `id`; the decoder does not immediately re-issue it as
    /// a prefetch, and instead asks for its range once as [`IoIntent::Required`]
    /// if it comes to need it. Fails if `id` is required (which also fails the
    /// read: the next poll returns the error) or not a request awaiting an
    /// answer.
    pub fn decline(&mut self, id: RequestId) -> Result<()> {
        if let Some(len) = self.abandoned.remove(&id) {
            self.in_flight_bytes -= len;
            return Ok(());
        }
        let Some(&request) = self.outstanding.get(&id) else {
            return Err(unknown_request(id));
        };
        self.answered(id);
        match request.intent {
            IoIntent::Prefetch => {
                self.mark_prefetch_declined(request, id);
                Ok(())
            }
            IoIntent::Required => {
                let message = format!("I/O request {id:?} is required and cannot be declined");
                self.set_error(ParquetError::InvalidInput(message.clone()));
                Err(ParquetError::InvalidInput(message))
            }
        }
    }

    /// Reports that request `id` failed. A failed prefetch counts as
    /// declined; a failed required request fails the read, and the next poll
    /// returns the error as [`ParquetError::Io`].
    ///
    /// Unlike [`Self::complete`] and [`Self::decline`], an `id` not awaiting
    /// an answer is ignored, not an error: a failure carries no bytes that
    /// could go to the wrong request, and a driver whose physical read
    /// failed reports the failure to every request that read covered, some
    /// of which this decoder may no longer know (abandoned ones, after the
    /// read finished). Answering an unknown id with bytes, or declining
    /// one, is a driver's bug, and is reported as one.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        if let Some(len) = self.abandoned.remove(&id) {
            self.in_flight_bytes -= len;
        } else if let Some(&request) = self.outstanding.get(&id) {
            self.answered(id);
            match request.intent {
                IoIntent::Prefetch => self.mark_prefetch_declined(request, id),
                IoIntent::Required => self.set_error(ParquetError::Io(error)),
            }
        }
    }

    /// Advances the read and returns the next [`RowGroupDecoder`], a skipped row
    /// group, [`PollDecode::NeedIo`], or [`PollDecode::Finished`].
    ///
    /// Rows of the row group decoders handed out belong to those decoders: the
    /// file decoder does not count them again (see [`Self::tighten_limit`]).
    ///
    /// Called while [`Self::poll_batch`] has returned some of the batches of
    /// a row group, it returns a decoder for the rest: its
    /// [`RowGroupDecoder::row_range`] and its report cover only the rows it
    /// yields itself; the file decoder keeps the counters of the rows
    /// `poll_batch` returned.
    pub fn poll_row_group(&mut self) -> Result<PollDecode<RowGroupDecoder>> {
        loop {
            self.check_failed()?;
            if let Some(mut rg) = self.current.take() {
                if !rg.is_done() {
                    let done = rg.hand_off();
                    self.metrics.add(&done);
                    if rg.is_dynamic() && (self.offset_left > 0 || self.limit_left.is_some()) {
                        rg.sync_budget(self.offset_left, self.limit_left);
                        if let Err(e) = rg.resolve_remaining_for_handoff() {
                            return self.guard(Err(e));
                        }
                        self.offset_left = rg.offset_remaining();
                        self.limit_left = rg.limit_remaining();
                        if rg.is_done() {
                            self.metrics.add(&rg.metrics());
                            continue;
                        }
                    }
                    return Ok(PollDecode::Ready(rg));
                }
                self.metrics.add(&rg.metrics());
            }
            let step = self.advance();
            match self.guard(step)? {
                PollDecode::Ready(mut rg) => {
                    if rg.is_dynamic() && (self.offset_left > 0 || self.limit_left.is_some()) {
                        rg.sync_budget(self.offset_left, self.limit_left);
                        if let Err(e) = rg.resolve_remaining_for_handoff() {
                            return self.guard(Err(e));
                        }
                        self.offset_left = rg.offset_remaining();
                        self.limit_left = rg.limit_remaining();
                        if rg.is_done() {
                            let row_group = rg.row_group();
                            let reason = if rg.total_survivors() > 0 {
                                SkipReason::OffsetSkipped
                            } else {
                                SkipReason::FilteredOut
                            };
                            self.metrics.add(&rg.metrics());
                            return Ok(PollDecode::RowGroupSkipped { row_group, reason });
                        }
                    }
                    return Ok(PollDecode::Ready(rg));
                }
                other => return Ok(other),
            }
        }
    }

    /// Advances the read and decodes the next batch in place.
    pub fn poll_batch(&mut self) -> Result<PollDecode<RecordBatch>> {
        loop {
            self.check_failed()?;
            if let Some(rg) = &mut self.current {
                if rg.is_dynamic() {
                    rg.sync_budget(self.offset_left, self.limit_left);
                }
                let next = rg.next();
                if rg.is_dynamic() {
                    self.offset_left = rg.offset_remaining();
                    self.limit_left = rg.limit_remaining();
                }
                match next {
                    Some(Ok(batch)) => return Ok(PollDecode::Ready(batch)),
                    Some(Err(e)) => {
                        self.finish_current();
                        return self.guard(Err(e));
                    }
                    None => {
                        let finished = self.current.take().expect("current is Some");
                        let dynamic = finished.is_dynamic();
                        let emitted_ever = finished.total_emitted_ever();
                        let survivors = finished.total_survivors();
                        let row_group = finished.row_group();
                        self.metrics.add(&finished.metrics());
                        if dynamic && emitted_ever == 0 {
                            let reason = if survivors > 0 {
                                SkipReason::OffsetSkipped
                            } else {
                                SkipReason::FilteredOut
                            };
                            return Ok(PollDecode::RowGroupSkipped { row_group, reason });
                        }
                    }
                }
            }
            let step = self.advance();
            match self.guard(step)? {
                PollDecode::Ready(rg) => self.current = Some(rg),
                PollDecode::RowGroupSkipped { row_group, reason } => {
                    return Ok(PollDecode::RowGroupSkipped { row_group, reason });
                }
                PollDecode::NeedIo => return Ok(PollDecode::NeedIo),
                PollDecode::Finished => return Ok(PollDecode::Finished),
            }
        }
    }

    /// Takes the report of a [`RowGroupDecoder`] from [`Self::poll_row_group`]:
    /// its counters join the decoder's [`Self::metrics`]. The rows of a
    /// [`RowGroupDecoder`] are fixed when it is handed out, so the report does
    /// not change the plan.
    pub fn report_row_group(&mut self, report: RowGroupReport) {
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
        self.current.as_ref().is_none_or(RowGroupDecoder::is_done)
    }

    /// Skips `row_group` if it is still to come (every time the plan has
    /// it, without another reason to skip it already): its requests are
    /// dropped, its buffered bytes released, and it is reported as
    /// [`SkipReason::CallerSkipped`]. Its rows no longer count for the
    /// offset and the limit, which go on to the next row groups. Returns
    /// whether it was skipped. Constant time.
    ///
    /// Row group decoders handed out already, and the rest of the row group
    /// [`Self::poll_batch`] decodes, are not affected.
    pub fn skip_row_group(&mut self, row_group: usize) -> bool {
        let (Some(skipped), Some(&to_come)) = (
            self.caller_skipped.get_mut(row_group),
            self.to_come.get(row_group),
        ) else {
            return false;
        };
        if *skipped || to_come == 0 {
            return false;
        }
        *skipped = true;
        if self
            .plan
            .front()
            .is_some_and(|entry| entry.row_group == row_group && entry.skip.is_none())
            && let Some(fetch) = self.head.take()
        {
            self.restore_head_reservation(&fetch);
            self.abandon_plan_requests(fetch.plan_idx);
        }
        true
    }

    /// Turns the row filters on or off for upcoming unhanded-off occurrences
    /// of `row_group` in the plan. Leaves any in-progress row group in
    /// [`Self::poll_batch`] untouched. Returns whether at least one upcoming
    /// occurrence changed.
    pub fn set_row_group_filter_enabled(&mut self, row_group: usize, enabled: bool) -> bool {
        if self.compiled_filters.is_none() {
            return false;
        }
        if self.caller_skipped.get(row_group).copied().unwrap_or(true) {
            return false;
        }
        // If `head` is fetching the front occurrence of `row_group` and its
        // filter switch changes, drop `head` and restore its reservation so it
        // is re-evaluated on the next `advance()`.
        if self.plan.front().is_some_and(|entry| {
            entry.row_group == row_group && entry.skip.is_none() && entry.apply_filters != enabled
        }) && let Some(fetch) = self.head.take()
        {
            self.restore_head_reservation(&fetch);
            self.abandon_plan_requests(fetch.plan_idx);
        }

        let mut changed = false;
        for entry in &mut self.plan {
            if entry.row_group == row_group
                && entry.skip.is_none()
                && entry.apply_filters != enabled
            {
                entry.apply_filters = enabled;
                changed = true;
            }
        }
        changed
    }

    /// Limits the rows still to be returned to `remaining_rows`; a limit
    /// never grows.
    ///
    /// The rows count from the next one [`Self::poll_batch`] returns, the
    /// rest of a row group it decodes included; the rows of row group decoders
    /// [`Self::poll_row_group`] handed out already are not counted (each such
    /// decoder returns the rows it was handed out with). Row groups the new
    /// limit does not reach are reported as [`SkipReason::LimitReached`].
    pub fn tighten_limit(&mut self, remaining_rows: usize) {
        let mut budget = remaining_rows;
        if let Some(rg) = &mut self.current {
            if rg.is_dynamic() {
                let ready = rg.ready_rows();
                let total_cap = self.limit_left.map_or(remaining_rows, |limit| {
                    ready.saturating_add(limit).min(remaining_rows)
                });
                rg.tighten(total_cap);
                self.limit_left = rg.limit_remaining();
                if self.limit_left == Some(0) {
                    self.abandon_head_limit_reached();
                }
                return;
            }
            let keep = rg.rows_left().min(budget);
            rg.tighten(keep);
            budget -= keep;
        }
        if let Some(fetch) = &mut self.head {
            if fetch.dynamic {
                if budget == 0 {
                    self.abandon_head_limit_reached();
                }
            } else {
                let keep = fetch.limit_taken.min(budget);
                if keep < fetch.limit_taken {
                    fetch.selection = fetch.selection.slice_selected(0, keep);
                    fetch.limit_taken = keep;
                }
                budget -= keep;
                if keep == 0 {
                    self.abandon_head_limit_reached();
                }
            }
        }
        self.limit_left = Some(self.limit_left.map_or(budget, |limit| limit.min(budget)));
    }

    /// The memory the decoder holds now: the decode state is an estimate,
    /// of a batch of the row group [`Self::poll_batch`] decodes.
    pub fn memory_usage(&self) -> MemoryUsage {
        let head = self.head.as_ref().map_or(0, |fetch| fetch.buffered);
        let current = self.current.as_ref();
        MemoryUsage {
            buffered_compressed_bytes: head + current.map_or(0, RowGroupDecoder::buffered_bytes),
            in_flight_request_bytes: self.in_flight_bytes,
            decode_state_bytes: current.filter(|task| !task.is_done()).map_or(0, |task| {
                let chunks = usize::try_from(task.buffered_bytes()).unwrap_or(usize::MAX);
                task.estimated_memory_bytes().saturating_sub(chunks) as u64
            }),
        }
    }

    /// The counters of the read so far: those of the row groups decoded in
    /// place and of the reported row group decoders, and the skips.
    pub fn metrics(&self) -> DecodeMetrics {
        let mut metrics = self.metrics;
        if let Some(rg) = &self.current {
            metrics.add(&rg.metrics());
        }
        metrics
    }

    /// Restores any statically reserved offset/limit held by `fetch`.
    fn restore_head_reservation(&mut self, fetch: &Fetch) {
        if !fetch.dynamic {
            self.offset_left += fetch.offset_taken;
            if let Some(limit) = &mut self.limit_left {
                *limit = limit.saturating_add(fetch.limit_taken);
            }
        }
    }

    /// Abandons `self.head` (if present) and marks the front plan entry as
    /// [`SkipReason::LimitReached`].
    fn abandon_head_limit_reached(&mut self) {
        if let Some(fetch) = self.head.take() {
            let plan_idx = fetch.plan_idx;
            self.abandon_plan_requests(plan_idx);
            if let Some(entry) = self.plan.front_mut()
                && entry.skip.is_none()
            {
                entry.skip = Some(SkipReason::LimitReached);
                if let Some(count) = self.to_come.get_mut(entry.row_group) {
                    *count = count.saturating_sub(1);
                }
            }
        }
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
        self.abandon_all_requests();
    }

    /// Returns the active [`Fetch`] owned by `plan_idx`, if any.
    fn fetch_for_mut(&mut self, plan_idx: usize) -> Option<&mut Fetch> {
        self.head.as_mut().filter(|f| f.plan_idx == plan_idx)
    }

    /// Marks the slot owned by a declined or failed prefetch as
    /// [`SlotState::Declined`] without re-issuing a replacement prefetch.
    fn mark_prefetch_declined(&mut self, request: Outstanding, id: RequestId) {
        match request.stage {
            RequestStage::Chunk => {
                if let Some(fetch) = self.fetch_for_mut(request.plan_idx)
                    && let Some(slot) = fetch.slots.get_mut(request.slot)
                    && matches!(
                        slot.state,
                        SlotState::InFlight {
                            id: active,
                            intent: IoIntent::Prefetch,
                        } if active == id
                    )
                {
                    slot.state = SlotState::Declined;
                }
            }
        }
    }

    /// Upgrades any [`SlotState::Declined`] slots of the current `head` fetch
    /// to fresh [`IoIntent::Required`] requests so the decoder can make
    /// progress without spinning on declined prefetches.
    fn upgrade_declined_head_slots(&mut self) {
        let Some(fetch) = &mut self.head else {
            return;
        };
        let (plan_idx, row_group) = (fetch.plan_idx, fetch.row_group);
        let mut to_upgrade = Vec::new();
        for (slot_idx, slot) in fetch.slots.iter().enumerate() {
            if matches!(slot.state, SlotState::Declined) {
                to_upgrade.push((slot_idx, slot.leaf, slot.range.clone()));
            }
        }
        for (slot_idx, leaf, range) in to_upgrade {
            let id = self.issue_chunk_request(
                plan_idx,
                row_group,
                slot_idx,
                leaf,
                range,
                IoIntent::Required,
            );
            if let Some(fetch) = self.fetch_for_mut(plan_idx)
                && let Some(slot) = fetch.slots.get_mut(slot_idx)
            {
                slot.state = SlotState::InFlight {
                    id,
                    intent: IoIntent::Required,
                };
            }
        }
    }

    /// Drops the answered request `id` from those awaiting an answer.
    fn answered(&mut self, id: RequestId) {
        if let Some(request) = self.outstanding.remove(&id) {
            if request.drained {
                self.in_flight_bytes -= request.len;
            } else {
                self.requests.retain(|r| r.id != id);
            }
        }
    }

    /// Abandons every request owned by `plan_idx`: undrained ones are
    /// forgotten, drained in-flight ones are moved to `abandoned` so
    /// [`MemoryUsage::in_flight_request_bytes`] stays exact until answered.
    fn abandon_plan_requests(&mut self, plan_idx: usize) {
        self.requests.retain(|r| {
            self.outstanding
                .get(&r.id)
                .is_none_or(|o| o.plan_idx != plan_idx)
        });
        let mut drained_ids = Vec::new();
        self.outstanding.retain(|&id, request| {
            if request.plan_idx == plan_idx {
                if request.drained {
                    drained_ids.push((id, request.len));
                }
                false
            } else {
                true
            }
        });
        for (id, len) in drained_ids {
            self.abandoned.insert(id, len);
        }
    }

    /// Drops every request awaiting an answer: those not drained are
    /// forgotten, those in flight are answered into the void.
    fn abandon_all_requests(&mut self) {
        self.requests.clear();
        for (id, request) in self.outstanding.drain() {
            if request.drained {
                self.abandoned.insert(id, request.len);
            }
        }
    }

    /// Pops the front of the plan.
    fn pop_entry(&mut self) -> Option<PlanEntry> {
        let entry = self.plan.pop_front()?;
        if entry.skip.is_none()
            && let Some(count) = self.to_come.get_mut(entry.row_group)
        {
            *count = count.saturating_sub(1);
        }
        Some(entry)
    }

    /// Why `entry` produces nothing, if that is known already.
    fn skip_of(&self, entry: &PlanEntry) -> Option<SkipReason> {
        entry.skip.or_else(|| {
            let skipped = self.caller_skipped.get(entry.row_group).copied();
            skipped
                .unwrap_or(false)
                .then_some(SkipReason::CallerSkipped)
        })
    }

    /// Adds the counters of the in-place row group decoder to the file decoder's, and drops it.
    fn finish_current(&mut self) {
        if let Some(rg) = self.current.take() {
            self.metrics.add(&rg.metrics());
        }
    }

    /// Reports `row_group` as skipped (without decoding any page).
    fn skipped<T>(&mut self, row_group: usize, reason: SkipReason) -> PollDecode<T> {
        self.metrics.row_groups_pruned += 1;
        PollDecode::RowGroupSkipped { row_group, reason }
    }

    /// The next step of the plan: a row group decoder, a skip, a wait or the end.
    fn advance(&mut self) -> Result<PollDecode<RowGroupDecoder>> {
        if let Some(fetch) = &self.head {
            if fetch.missing > 0 {
                self.upgrade_declined_head_slots();
                return Ok(PollDecode::NeedIo);
            }
            let (Some(fetch), Some(entry)) = (self.head.take(), self.pop_entry()) else {
                return Err(ParquetError::General(
                    "The decoder fetched a row group not in its plan".to_string(),
                ));
            };
            debug_assert_eq!(fetch.plan_idx, entry.plan_idx);
            let mut chunks = HashMap::with_capacity(fetch.slots.len());
            for slot in fetch.slots {
                let data = match slot.state {
                    SlotState::Ready(bytes) => bytes,
                    _ => Bytes::new(),
                };
                chunks.insert(
                    slot.leaf,
                    RowGroupChunk {
                        data,
                        meta: slot.meta,
                        uncompressed_size: slot.uncompressed_size,
                    },
                );
            }
            return Ok(PollDecode::Ready(self.row_group_decoder(
                entry.row_group,
                fetch.selection,
                chunks,
                fetch.active_filters,
            )));
        }

        let Some(entry) = self.plan.front().cloned() else {
            // Every request still unanswered is abandoned: forget them.
            self.abandoned.clear();
            self.in_flight_bytes = 0;
            return Ok(PollDecode::Finished);
        };
        let row_group = entry.row_group;
        if let Some(reason) = self.skip_of(&entry) {
            self.pop_entry();
            return Ok(self.skipped(row_group, reason));
        }

        let rg_rows = self.row_count(row_group)?;
        if rg_rows == 0 {
            self.pop_entry();
            return Ok(self.skipped(row_group, SkipReason::Empty));
        }
        if let Some(sel) = &entry.selection
            && sel.selected_rows() == 0
        {
            self.pop_entry();
            return Ok(self.skipped(row_group, SkipReason::Empty));
        }
        if self.limit_left == Some(0) {
            self.pop_entry();
            return Ok(self.skipped(row_group, SkipReason::LimitReached));
        }

        // Evaluate row-group statistics pruning when filters are active on this
        // occurrence.
        let active_filters = match self.evaluate_rg_filters(&entry) {
            Ok(af) => af,
            Err(reason) => {
                self.pop_entry();
                return Ok(self.skipped(row_group, reason));
            }
        };

        let base_selection = entry
            .selection
            .unwrap_or_else(|| RowSelection::all(rg_rows));

        if active_filters.is_none() {
            // Static path: unfiltered, `!apply_filters`, or statically proven
            // `AllMatched` (`fully_matched`). Reserve offset & limit in O(1).
            let (sliced, offset_taken, limit_taken) = match self.reserve_static(base_selection) {
                Ok(reserved) => reserved,
                Err(reason) => {
                    self.pop_entry();
                    return Ok(self.skipped(row_group, reason));
                }
            };
            if self.output_columns == 0 {
                self.pop_entry();
                return Ok(PollDecode::Ready(self.row_group_decoder(
                    row_group,
                    sliced,
                    HashMap::new(),
                    None,
                )));
            }
            self.request(
                entry.plan_idx,
                row_group,
                sliced,
                false,
                None,
                offset_taken,
                limit_taken,
            )?;
        } else {
            // Dynamic path: do NOT touch `offset_left`/`limit_left` here; they
            // are updated only as surviving rows are resolved in plan order.
            let needed_cols = &self.columns[..];
            let has_any_leaf = needed_cols.iter().any(|c| !c.leaves.is_empty());
            if !has_any_leaf {
                self.pop_entry();
                return Ok(PollDecode::Ready(self.row_group_decoder(
                    row_group,
                    base_selection,
                    HashMap::new(),
                    active_filters,
                )));
            }
            self.request(
                entry.plan_idx,
                row_group,
                base_selection,
                true,
                active_filters,
                0,
                0,
            )?;
        }
        Ok(PollDecode::NeedIo)
    }

    /// Evaluates row-group statistics pruning for `entry`: returns
    /// `Ok(None)` when no filters run (unfiltered, `!apply_filters`, or
    /// statically proven `AllMatched`), `Ok(Some(ActiveFilters))` when residual
    /// filtering is needed, or `Err(SkipReason)` when the row group is pruned.
    fn evaluate_rg_filters(
        &self,
        entry: &PlanEntry,
    ) -> std::result::Result<Option<ActiveFilters>, SkipReason> {
        if !entry.apply_filters {
            return Ok(None);
        }
        let Some(compiled) = &self.compiled_filters else {
            return Ok(None);
        };
        if compiled.is_statically_false() {
            return Err(SkipReason::StatsPruned);
        }
        if !self.settings.pruning.row_group_stats {
            return Ok(Some(ActiveFilters::new(
                Arc::clone(compiled),
                vec![false; compiled.filters().len()],
                Arc::clone(&self.filter_bindings),
            )));
        }
        let parquet = self.metadata.parquet_metadata();
        let rg_meta = &parquet.row_groups[entry.row_group];
        let eval = eval_row_group_stats(
            &parquet.file_metadata,
            rg_meta,
            compiled,
            StatisticsTrustPolicy::SpecCompliant,
        );
        match eval.outcome {
            RowGroupStatsOutcome::Excluded => Err(SkipReason::StatsPruned),
            RowGroupStatsOutcome::DynamicExcluded => Err(SkipReason::DynamicFilterPruned),
            RowGroupStatsOutcome::AllMatched => Ok(None),
            RowGroupStatsOutcome::Partial => Ok(Some(ActiveFilters::new(
                Arc::clone(compiled),
                eval.matched_filters,
                Arc::clone(&self.filter_bindings),
            ))),
        }
    }

    /// A [`RowGroupDecoder`] for `selection` of `row_group`.
    fn row_group_decoder(
        &self,
        row_group: usize,
        selection: RowSelection,
        chunks: HashMap<usize, RowGroupChunk>,
        active_filters: Option<ActiveFilters>,
    ) -> RowGroupDecoder {
        let batch_size = match self.output_columns == 0 {
            true => usize::MAX,
            false => self.settings.batch_size,
        };
        let (offset_remaining, limit_remaining) = if active_filters.is_some() {
            (self.offset_left, self.limit_left)
        } else {
            (0, None)
        };
        RowGroupDecoder::new_plan(RowGroupPlan {
            row_group,
            selection,
            schema: Arc::clone(&self.schema),
            columns: Arc::clone(&self.columns),
            output_columns: self.output_columns,
            chunks,
            batch_size,
            options: self.chunk_options,
            active_filters,
            offset_remaining,
            limit_remaining,
        })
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

    /// Applies static `offset_left` and `limit_left` to `selection`, returning
    /// `(sliced_selection, offset_taken, limit_taken)` or a [`SkipReason`].
    fn reserve_static(
        &mut self,
        selection: RowSelection,
    ) -> std::result::Result<(RowSelection, usize, usize), SkipReason> {
        let available = selection.selected_rows();
        if available == 0 {
            return Err(SkipReason::Empty);
        }
        if self.limit_left == Some(0) {
            return Err(SkipReason::LimitReached);
        }
        let taken = self.offset_left.min(available);
        self.offset_left -= taken;
        if taken == available {
            return Err(SkipReason::OffsetSkipped);
        }
        let len = match &mut self.limit_left {
            Some(limit) => {
                let len = (available - taken).min(*limit);
                *limit -= len;
                len
            }
            None => available - taken,
        };
        let sliced = if taken == 0 && len == available {
            selection
        } else {
            selection.slice_selected(taken, len)
        };
        Ok((sliced, taken, len))
    }

    /// Emits one [`RangeKind::ColumnChunk`] request and registers its
    /// [`Outstanding`] ownership under `plan_idx`.
    fn issue_chunk_request(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        slot: usize,
        leaf: usize,
        range: Range<u64>,
        intent: IoIntent,
    ) -> RequestId {
        let id = RequestId::fresh();
        let len = range.end - range.start;
        self.outstanding.insert(
            id,
            Outstanding {
                plan_idx,
                stage: RequestStage::Chunk,
                intent,
                slot,
                len,
                drained: false,
            },
        );
        self.requests.push(IoRequest {
            id,
            range,
            intent,
            priority: self.next_priority,
            kind: RangeKind::ColumnChunk,
            row_group: u32::try_from(row_group).ok(),
            column: u32::try_from(leaf).ok(),
            page: None,
        });
        self.next_priority += 1;
        id
    }

    /// Requests unique chunks of the needed columns of `row_group`, making it
    /// `self.head`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper populating Fetch state for a row group"
    )]
    fn request(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        selection: RowSelection,
        dynamic: bool,
        active_filters: Option<ActiveFilters>,
        offset_taken: usize,
        limit_taken: usize,
    ) -> Result<()> {
        self.request_with_intent(
            plan_idx,
            row_group,
            selection,
            dynamic,
            active_filters,
            offset_taken,
            limit_taken,
            |_| IoIntent::Required,
        )
    }

    /// Same as [`Self::request`], choosing each slot's [`IoIntent`] via
    /// `intent_for_slot`. Deduplicates leaf fetches across columns.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper populating Fetch state with custom slot intents"
    )]
    fn request_with_intent(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        selection: RowSelection,
        dynamic: bool,
        active_filters: Option<ActiveFilters>,
        offset_taken: usize,
        limit_taken: usize,
        intent_for_slot: impl Fn(usize) -> IoIntent,
    ) -> Result<()> {
        let parquet = self.metadata.parquet_metadata();
        let Some(rg) = parquet.row_groups.get(row_group) else {
            return Err(ParquetError::General(format!(
                "The file has no row group {row_group}"
            )));
        };
        let file_size = self.metadata.file_size();
        let active_cols = if dynamic {
            &self.columns[..]
        } else {
            &self.columns[..self.output_columns]
        };
        let mut seen_leaves = HashSet::new();
        let mut prepared = Vec::with_capacity(active_cols.len());
        // The chunks of a row group are disjoint: together they fit in the
        // file. Each unique leaf range is checked on its own below; their sum
        // bounds the bytes requested and held for the row group by the file's
        // size.
        let mut total: u64 = 0;
        for column in active_cols.iter().flat_map(|c| &c.leaves) {
            if !seen_leaves.insert(column.leaf) {
                continue;
            }
            let Some(chunk) = rg.columns.get(column.leaf) else {
                return Err(ParquetError::General(format!(
                    "Row group {row_group} has {} column chunks, the schema {} leaves",
                    rg.columns.len(),
                    self.metadata.parquet_schema().num_columns()
                )));
            };
            let name = || column.descriptor.path().parts().join(".");
            // A column with repetition has at least one value per row.
            let repeated = column.descriptor.max_rep_level() > 0;
            if chunk.num_values != rg.num_rows && !(repeated && chunk.num_values > rg.num_rows) {
                return Err(ParquetError::General(format!(
                    "The column chunk of {} in row group {row_group} has {} values, its row group \
                     {} rows",
                    name(),
                    chunk.num_values,
                    rg.num_rows
                )));
            }
            let range = chunk_range(chunk, file_size).map_err(|e| match e {
                ParquetError::General(m) => ParquetError::General(format!(
                    "The column chunk of {} in row group {row_group}: {m}",
                    name()
                )),
                e => e,
            })?;
            total = total
                .checked_add(range.end - range.start)
                .filter(|&total| total <= file_size)
                .ok_or_else(|| {
                    ParquetError::General(format!(
                        "The projected column chunks of row group {row_group} claim more bytes \
                         than the {file_size}-byte file holds"
                    ))
                })?;
            let uncompressed = u64::try_from(chunk.total_uncompressed_size).unwrap_or(0);
            let meta = ChunkMeta::from_metadata(chunk, range.start)?.with_rows(rg.num_rows)?;
            let range = match self.pad_chunks {
                true => pad_range(range, file_size),
                false => range,
            };
            prepared.push((column.leaf, range, meta, uncompressed));
        }

        let mut slots = Vec::with_capacity(prepared.len());
        for (slot_idx, (leaf, range, meta, uncompressed_size)) in prepared.into_iter().enumerate() {
            let intent = intent_for_slot(slot_idx);
            let id = self.issue_chunk_request(
                plan_idx,
                row_group,
                slot_idx,
                leaf,
                range.clone(),
                intent,
            );
            slots.push(ChunkSlot {
                leaf,
                range,
                meta,
                uncompressed_size,
                state: SlotState::InFlight { id, intent },
            });
        }
        self.head = Some(Fetch {
            plan_idx,
            row_group,
            selection,
            dynamic,
            active_filters,
            offset_taken,
            limit_taken,
            missing: slots.len(),
            slots,
            buffered: 0,
        });
        Ok(())
    }

    /// Test helper: reserves the front plan entry and issues its chunk slots
    /// with [`IoIntent::Prefetch`] for indices in `prefetch_slots` and
    /// [`IoIntent::Required`] for the remaining slots.
    #[cfg(test)]
    fn start_head_with_prefetch(&mut self, prefetch_slots: &[usize]) -> Result<()> {
        let entry = self
            .plan
            .front()
            .cloned()
            .ok_or_else(|| ParquetError::General("empty plan".to_string()))?;
        let rg_rows = self.row_count(entry.row_group)?;
        let base_sel = entry
            .selection
            .unwrap_or_else(|| RowSelection::all(rg_rows));
        let (sliced, offset_taken, limit_taken) = self
            .reserve_static(base_sel)
            .map_err(|reason| ParquetError::General(format!("row group skipped: {reason:?}")))?;
        self.request_with_intent(
            entry.plan_idx,
            entry.row_group,
            sliced,
            false,
            None,
            offset_taken,
            limit_taken,
            |s| {
                if prefetch_slots.contains(&s) {
                    IoIntent::Prefetch
                } else {
                    IoIntent::Required
                }
            },
        )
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
