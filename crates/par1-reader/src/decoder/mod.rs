//! Core read execution engine: [`FileDecoder`] orchestrates row-group plans,
//! pruning stages (statistics, bloom filters, page index), and logical
//! byte-range requests ([`IoRequest`]), while [`RowGroupDecoder`] decodes one
//! row group from owned column-chunk or sparse-page bytes into Arrow
//! [`RecordBatch`]es.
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

mod adaptive;
mod compact;
mod plan;
mod ranges;
mod row_group;

use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use par1_arrow::convert::ArrowBatchConverter;
use par1_format::errors::{ParquetError, Result};
use par1_ir::IrBatch;
use par1_ir::schema::Schema as IrSchema;

use crate::column::ChunkOptions;
use crate::filter::compile::CompiledFilters;
use crate::filter::{Filter, FilterOrder};
use crate::io::{IoHints, IoIntent, IoRequest, RangeKind, RequestId};
use crate::metadata::validate::validate_offset_index;
use crate::metadata::{BloomFilterLoader, PageIndexLoader, PageIndexProvider, ReaderMetadata};
use crate::pruning::StatisticsTrustPolicy;
use crate::pruning::bloom::{BloomPruningResult, bloom_probe_targets, eval_bloom_filters};
use crate::pruning::page_index::{PageIndexPruning, eval_page_index_with_provider};
use crate::pruning::stats::{RowGroupStatsOutcome, eval_row_group_stats};
use crate::selection::RowSelection;
use crate::settings::{FetchPolicy, Projection, PruningOptions, RowGroupSpec, VirtualColumn};
use adaptive::AdaptiveFeedback;
use plan::{
    BloomStage, FetchAllStage, FetchSlot, FetchSlotKind, FilterFirstPhase, FilterFirstReqTarget,
    FilterFirstStage, HeadState, LeafTracker, PageIndexStage, RequestStage, SlotState,
    active_column_index_leaves, active_rg_leaves, compute_footer_batch_rows, compute_window_rows,
    plan_fetch_all_slots, prepare_leaf_plans, resolve_fetch_policy,
};
use ranges::{chunk_range, pad_range, page_byte_range, pages_for_row_range};
pub use row_group::RowGroupDecoder;
use row_group::{ActiveFilters, RowGroupPlan, WindowFilterStep};
pub(crate) use row_group::{ColumnRole, DecodeColumn, DecodeLeaf, FilterBinding};

/// Upper bound (16 MiB) on retained dictionary filter state per column.
/// Charge the evaluation array, any separate decompressed body it keeps for
/// ordinary decoding, and every logical cache entry and packed mask. Input
/// slices, ordinary decoder state, and spare hash table capacity are excluded.
const MAX_DICT_FILTER_BUDGET_BYTES: usize = 16 * 1024 * 1024;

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

/// Runtime evaluation counters for one filter over a row group.
///
/// Evaluation time excludes one-time column initialization (opening the column
/// decoder, decoding its dictionary page, and reading column chunks or pages)
/// so [`FilterOrder::Adaptive`] compares steady-state predicate cost per row
/// dropped.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FilterMetrics {
    /// Selected rows entering this filter before evaluation.
    pub rows_in: u64,
    /// Selected rows still surviving after this filter ran.
    pub rows_out: u64,
    /// Accumulated predicate evaluation time in nanoseconds, excluding
    /// one-time column initialization overhead.
    pub eval_nanos: u64,
}

impl FilterMetrics {
    /// Rows eliminated by this filter (`rows_in.saturating_sub(rows_out)`).
    #[inline]
    pub fn rows_dropped(&self) -> u64 {
        self.rows_in.saturating_sub(self.rows_out)
    }
}

/// What a finished [`RowGroupDecoder`] tells its [`FileDecoder`]
/// ([`FileDecoder::report_row_group`]): counters, per-filter evaluation
/// metrics, and observed page survival ratio for adaptive scheduling.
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
    /// out: not those [`FileDecoder::poll_batch`] returned of its row group
    /// before).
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
    /// Whether a complete filtered row group had survivors before offset and limit.
    pub(crate) predicate_hit: Option<bool>,
    /// Internal per-filter scanned row counts aligned with `filter_metrics`
    /// for unbiased per-row cost estimation across row groups.
    pub(crate) filter_eval_rows: Vec<u64>,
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

/// A request awaiting its answer, owned by one plan occurrence (`plan_idx`).
#[derive(Debug, Clone, Copy)]
struct Outstanding {
    /// Stable occurrence index of the owning [`PlanEntry`].
    plan_idx: usize,
    /// Pipeline stage that issued this request.
    stage: RequestStage,
    /// Whether this request is required or a declinable prefetch.
    intent: IoIntent,
    /// The slot index within [`FetchAllStage`], unused by other stages.
    slot: usize,
    len: u64,
    /// Whether [`FileDecoder::drain_requests`] handed it out.
    drained: bool,
}

/// Internal step result of advancing an active [`FilterFirstStage`] inside
/// [`FileDecoder::poll_batch`].
enum FilterFirstBatchStep {
    Ready(IrBatch),
    RowGroupSkipped {
        row_group: usize,
        reason: SkipReason,
    },
    NeedIo,
    Done,
}

/// File-level read state machine: coordinates row-group plans, pruning stages
/// (statistics, bloom filters, page index), late-materialization fetch
/// policies, `offset` and `limit`, and logical byte-range requests.
///
/// Built by [`FileDecoderBuilder::build`](crate::FileDecoderBuilder::build).
/// It emits byte-range requests through [`Self::drain_requests`] and receives
/// answers by [`RequestId`]. It runs either via [`Self::poll_batch`] (decoding
/// batches in place, including [`FetchPolicy::FilterFirst`] late
/// materialization) or via [`Self::poll_row_group`] (handing out a
/// self-contained [`RowGroupDecoder`] per row group); calling `poll_row_group`
/// while a `poll_batch` row group is partly decoded fetches any remaining
/// needed pages and hands out the rest of it. The plan can change mid-read
/// without rebuilding the decoder.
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
/// Chunk ranges are computed from page offsets and compressed sizes (never from
/// `file_offset`) and checked against [`ReaderMetadata::file_size`]. For old
/// parquet-mr files whose chunk sizes omit the dictionary page header
/// (PARQUET-816), chunk ranges are padded by 100 bytes within the file. When a
/// validated `OffsetIndex` is available and only a subset of pages is needed,
/// only the dictionary prefix (if any) and selected data pages are fetched.
///
/// A read that projects no column ([`Projection::None`]) yields one batch of
/// no columns per surviving row group (decoding only filter-referenced columns
/// when filters are active): the batch size does not apply, as such a batch
/// costs the same whatever its row count.
///
/// # Errors
///
/// An error of a poll (a corrupt row group, a failed required data request,
/// a declined required request) ends the read: every later poll fails.
#[derive(Debug)]
pub struct FileDecoder {
    metadata: ReaderMetadata,
    schema: SchemaRef,
    ir_schema: Arc<IrSchema>,
    arrow_converter: Option<ArrowBatchConverter>,
    settings: ReadSettings,
    /// Storage hints used when `settings.io_hints` is `None`.
    default_io_hints: IoHints,
    /// Runtime survival feedback for [`FetchPolicy::Adaptive`].
    adaptive: AdaptiveFeedback,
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
    /// Active fetch/pruning stage of the front of `plan`.
    head: Option<HeadState>,
    /// The rows the offset still skips, and the rows the limit still
    /// allows (`None` without a limit), beyond the static row groups handed
    /// out and static `head`.
    offset_left: usize,
    limit_left: Option<usize>,
    /// The row group decoder [`Self::poll_batch`] decodes in place (for
    /// `FetchAll` row groups).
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
        ir_schema: Arc<IrSchema>,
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
            default_io_hints: IoHints::LOCAL,
            adaptive: AdaptiveFeedback::default(),
            metadata,
            schema,
            ir_schema,
            arrow_converter: None,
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

    /// Supplies source storage hints used by [`FetchPolicy::Adaptive`] when
    /// [`FileDecoderBuilder::with_io_hints`](crate::FileDecoderBuilder::with_io_hints)
    /// was not explicitly configured.
    pub(crate) fn set_default_io_hints(&mut self, hints: IoHints) {
        self.default_io_hints = hints;
    }

    /// Effective storage hints for this read.
    fn effective_io_hints(&self) -> IoHints {
        self.settings.io_hints.unwrap_or(self.default_io_hints)
    }

    /// The schema of the batches the read returns.
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// The native schema of the batches returned by [`Self::poll_ir_batch`].
    pub fn ir_schema(&self) -> &Arc<IrSchema> {
        &self.ir_schema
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
            RequestStage::Bloom => {
                if let Some(HeadState::Bloom(stage)) = &mut self.head
                    && stage.plan_idx == request.plan_idx
                {
                    stage.in_flight = stage.in_flight.saturating_sub(1);
                    stage.loader.complete(id, data)?;
                    self.forward_bloom_requests();
                }
            }
            RequestStage::PageIndex => {
                if let Some(HeadState::PageIndex(stage)) = &mut self.head
                    && stage.plan_idx == request.plan_idx
                {
                    stage.in_flight = stage.in_flight.saturating_sub(1);
                    stage.loader.complete(id, data)?;
                }
            }
            RequestStage::FetchAll => {
                let Some(HeadState::FetchAll(fetch)) = &mut self.head else {
                    return Err(ParquetError::General(format!(
                        "I/O request {id:?} has no row group to go to"
                    )));
                };
                if fetch.plan_idx != request.plan_idx {
                    return Err(ParquetError::General(format!(
                        "I/O request {id:?} has no row group to go to"
                    )));
                }
                if let Some(slot) = fetch.slots.get_mut(request.slot)
                    && matches!(slot.state, SlotState::InFlight { id: active, .. } if active == id)
                {
                    fetch.missing -= 1;
                    fetch.buffered += request.len;
                    slot.state = SlotState::Ready(data);
                }
            }
            RequestStage::FilterFirst => {
                if let Some(HeadState::FilterFirst(ff)) = &mut self.head
                    && ff.plan_idx == request.plan_idx
                    && let Some(target) = ff.req_targets.remove(&id)
                {
                    match target {
                        FilterFirstReqTarget::DictPrefix { leaf_idx } => {
                            if let Some(tracker) = ff.leaves.get_mut(leaf_idx)
                                && matches!(
                                    tracker.dict_state,
                                    Some(SlotState::InFlight { id: active, .. }) if active == id
                                )
                            {
                                tracker.dict_state = Some(SlotState::Ready(data));
                                ff.buffered = ff.buffered.saturating_add(request.len);
                            }
                        }
                        FilterFirstReqTarget::Page { leaf_idx, ordinal } => {
                            if let Some(tracker) = ff.leaves.get_mut(leaf_idx)
                                && matches!(
                                    tracker.page_states.get(&ordinal),
                                    Some(SlotState::InFlight { id: active, .. }) if *active == id
                                )
                            {
                                tracker.page_states.insert(ordinal, SlotState::Ready(data));
                                ff.buffered = ff.buffered.saturating_add(request.len);
                            }
                        }
                        FilterFirstReqTarget::Contiguous { leaf_idx } => {
                            if let Some(tracker) = ff.leaves.get_mut(leaf_idx)
                                && matches!(
                                    tracker.contiguous_state,
                                    Some(SlotState::InFlight { id: active, .. }) if active == id
                                )
                            {
                                tracker.contiguous_state = Some(SlotState::Ready(data));
                                ff.buffered = ff.buffered.saturating_add(request.len);
                            }
                        }
                    }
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
    /// declined; a failed optional pruning request (bloom filter or page index)
    /// is omitted leniently; a failed required data request fails the read,
    /// and the next poll returns the error as [`ParquetError::Io`].
    ///
    /// Unlike [`Self::complete`] and [`Self::decline`], an `id` not awaiting
    /// an answer is ignored, not an error.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        if let Some(len) = self.abandoned.remove(&id) {
            self.in_flight_bytes -= len;
        } else if let Some(&request) = self.outstanding.get(&id) {
            self.answered(id);
            match request.stage {
                RequestStage::Bloom => {
                    if let Some(HeadState::Bloom(stage)) = &mut self.head
                        && stage.plan_idx == request.plan_idx
                    {
                        stage.in_flight = stage.in_flight.saturating_sub(1);
                        stage.loader.fail(id, error);
                    }
                }
                RequestStage::PageIndex => {
                    if let Some(HeadState::PageIndex(stage)) = &mut self.head
                        && stage.plan_idx == request.plan_idx
                    {
                        stage.in_flight = stage.in_flight.saturating_sub(1);
                        stage.loader.fail(id, error);
                    }
                }
                RequestStage::FetchAll | RequestStage::FilterFirst => match request.intent {
                    IoIntent::Prefetch => self.mark_prefetch_declined(request, id),
                    IoIntent::Required => self.set_error(ParquetError::Io(error)),
                },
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
                    if let Some(ratio) = done.pages_survival_ratio {
                        self.adaptive.record_survival_ratio(ratio);
                    }
                    if !done.filter_metrics.is_empty() {
                        self.adaptive
                            .record_filter_metrics(&done.filter_metrics, &done.filter_eval_rows);
                    }
                    self.metrics.add(&done.metrics);
                    if rg.is_dynamic() && (self.offset_left > 0 || self.limit_left.is_some()) {
                        rg.sync_budget(self.offset_left, self.limit_left);
                        if let Err(e) = rg.resolve_remaining_for_handoff() {
                            return self.guard(Err(e));
                        }
                        self.offset_left = rg.offset_remaining();
                        self.limit_left = rg.limit_remaining();
                        if rg.is_done() {
                            self.record_rg_feedback(&rg);
                            self.metrics.add(&rg.metrics());
                            continue;
                        }
                    }
                    return Ok(PollDecode::Ready(rg));
                }
                self.record_rg_feedback(&rg);
                self.metrics.add(&rg.metrics());
            }

            // Mid-RG hand-off from an active FilterFirst row group.
            if matches!(self.head, Some(HeadState::FilterFirst(_))) {
                let handoff = self.step_filter_first_handoff();
                match self.guard(handoff)? {
                    PollDecode::Ready(mut rg) => {
                        if rg.is_dynamic() && (self.offset_left > 0 || self.limit_left.is_some()) {
                            rg.sync_budget(self.offset_left, self.limit_left);
                            if let Err(e) = rg.resolve_remaining_for_handoff() {
                                return self.guard(Err(e));
                            }
                            self.offset_left = rg.offset_remaining();
                            self.limit_left = rg.limit_remaining();
                            if rg.is_done() {
                                let emitted_ever = rg.total_emitted_ever();
                                let row_group = rg.row_group();
                                let survivors = rg.total_survivors();
                                self.record_rg_feedback(&rg);
                                self.metrics.add(&rg.metrics());
                                if emitted_ever == 0 {
                                    let reason = if survivors > 0 {
                                        SkipReason::OffsetSkipped
                                    } else {
                                        SkipReason::FilteredOut
                                    };
                                    return Ok(PollDecode::RowGroupSkipped { row_group, reason });
                                }
                                continue;
                            }
                        }
                        return Ok(PollDecode::Ready(rg));
                    }
                    other => return Ok(other),
                }
            }

            let step = self.advance(false);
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
                            self.record_rg_feedback(&rg);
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
        match self.poll_ir_batch()? {
            PollDecode::Ready(batch) => {
                let result = self.arrow_batch(batch);
                self.guard(result).map(PollDecode::Ready)
            }
            PollDecode::RowGroupSkipped { row_group, reason } => {
                Ok(PollDecode::RowGroupSkipped { row_group, reason })
            }
            PollDecode::NeedIo => Ok(PollDecode::NeedIo),
            PollDecode::Finished => Ok(PollDecode::Finished),
        }
    }

    fn arrow_batch(&mut self, batch: IrBatch) -> Result<RecordBatch> {
        let converter = match &mut self.arrow_converter {
            Some(converter) => converter,
            slot @ None => slot.insert(ArrowBatchConverter::try_new(Arc::clone(&self.ir_schema))?),
        };
        // SAFETY: row-group assembly validates required fields and shape;
        // native decoding and compaction preserve validated value layouts.
        unsafe { converter.convert_trusted(batch) }
    }

    /// Advances the read and returns the next native batch. This drives the
    /// same requests, pruning, and row accounting as [`Self::poll_batch`].
    pub fn poll_ir_batch(&mut self) -> Result<PollDecode<IrBatch>> {
        loop {
            self.check_failed()?;
            if let Some(rg) = &mut self.current {
                if rg.is_dynamic() {
                    rg.sync_budget(self.offset_left, self.limit_left);
                }
                let next = rg.next_ir_batch();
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
                        let metrics = finished.metrics();
                        self.record_rg_feedback(&finished);
                        self.metrics.add(&metrics);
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

            if matches!(self.head, Some(HeadState::FilterFirst(_))) {
                let step = self.step_filter_first_batch();
                match self.guard(step)? {
                    FilterFirstBatchStep::Ready(batch) => return Ok(PollDecode::Ready(batch)),
                    FilterFirstBatchStep::RowGroupSkipped { row_group, reason } => {
                        return Ok(PollDecode::RowGroupSkipped { row_group, reason });
                    }
                    FilterFirstBatchStep::NeedIo => return Ok(PollDecode::NeedIo),
                    FilterFirstBatchStep::Done => continue,
                }
            }

            let step = self.advance(true);
            match self.guard(step)? {
                PollDecode::Ready(rg) => self.current = Some(rg),
                PollDecode::RowGroupSkipped { row_group, reason } => {
                    return Ok(PollDecode::RowGroupSkipped { row_group, reason });
                }
                PollDecode::NeedIo => {
                    // If `advance(true)` just initialized `HeadState::FilterFirst`,
                    // loop immediately so window 0 requests are issued before
                    // returning `NeedIo`.
                    if matches!(
                        self.head,
                        Some(HeadState::FilterFirst(ref ff))
                            if matches!(ff.phase, FilterFirstPhase::Idle)
                    ) {
                        continue;
                    }
                    return Ok(PollDecode::NeedIo);
                }
                PollDecode::Finished => return Ok(PollDecode::Finished),
            }
        }
    }

    /// Takes the report of a [`RowGroupDecoder`] from [`Self::poll_row_group`]:
    /// its counters join [`Self::metrics`] and its filter metrics and page
    /// survival ratio update adaptive feedback for subsequent row groups.
    ///
    /// Reporting is optional and strictly advisory; missing, duplicated, or
    /// out-of-order reports are safe and never affect `offset` or `limit`.
    pub fn report_row_group(&mut self, report: RowGroupReport) {
        if let Some(compiled) = &self.compiled_filters {
            if let Some(ratio) = report.pages_survival_ratio {
                self.adaptive.record_survival_ratio(ratio);
            }
            if let Some(hit) = report.predicate_hit {
                self.adaptive.record_row_group_hit(hit);
            }
            if report.filter_metrics.len() == compiled.filters().len() {
                self.adaptive
                    .record_filter_metrics(&report.filter_metrics, &report.filter_eval_rows);
            }
        }
        self.metrics.add(&report.metrics);
    }

    /// Merges a finished [`RowGroupDecoder`]'s survival ratio and per-filter
    /// measurements into `self.adaptive`.
    fn record_rg_feedback(&mut self, rg: &RowGroupDecoder) {
        if !rg.is_dynamic() {
            return;
        }
        if let Some(ratio) = rg.pages_survival_ratio() {
            self.adaptive.record_survival_ratio(ratio);
        }
        if let Some(hit) = rg.complete_predicate_hit() {
            self.adaptive.record_row_group_hit(hit);
        }
        self.adaptive
            .record_filter_metrics(rg.filter_metrics(), rg.filter_eval_rows());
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
            && !self
                .head
                .as_ref()
                .is_some_and(HeadState::has_emitted_batches)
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
            && !self
                .head
                .as_ref()
                .is_some_and(HeadState::has_emitted_batches)
            && let Some(head) = self.head.take()
        {
            self.restore_head_reservation(&head);
            self.abandon_plan_requests(head.plan_idx());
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
        if self.plan.front().is_some_and(|entry| {
            entry.row_group == row_group && entry.skip.is_none() && entry.apply_filters != enabled
        }) && !self
            .head
            .as_ref()
            .is_some_and(HeadState::has_emitted_batches)
            && let Some(head) = self.head.take()
        {
            self.restore_head_reservation(&head);
            self.abandon_plan_requests(head.plan_idx());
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
        match &mut self.head {
            Some(HeadState::FilterFirst(ff)) => {
                let ready = ff.rg.ready_rows().saturating_add(ff.proj_none_rows);
                let total_cap = self.limit_left.map_or(remaining_rows, |limit| {
                    ready.saturating_add(limit).min(remaining_rows)
                });
                if total_cap <= ff.proj_none_rows {
                    ff.proj_none_rows = total_cap;
                    ff.rg.tighten(0);
                } else {
                    ff.rg.tighten(total_cap - ff.proj_none_rows);
                }
                self.limit_left = ff.rg.limit_remaining();
                if self.limit_left == Some(0)
                    && ff.rg.ready_rows() == 0
                    && ff.proj_none_rows == 0
                    && ff.rg.total_emitted_ever() == 0
                {
                    self.abandon_head_limit_reached();
                }
                return;
            }
            Some(HeadState::FetchAll(fetch)) => {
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
            Some(HeadState::Bloom(_) | HeadState::PageIndex(_)) if budget == 0 => {
                self.abandon_head_limit_reached();
            }
            Some(HeadState::Bloom(_) | HeadState::PageIndex(_)) | None => {}
        }
        self.limit_left = Some(self.limit_left.map_or(budget, |limit| limit.min(budget)));
    }

    /// The memory the decoder holds now: the decode state is an estimate,
    /// of a batch of the row group [`Self::poll_batch`] decodes.
    pub fn memory_usage(&self) -> MemoryUsage {
        let head = self.head.as_ref().map_or(0, HeadState::buffered_bytes);
        let current = self.current.as_ref();
        let active_rg = current.or(match &self.head {
            Some(HeadState::FilterFirst(ff)) => Some(&ff.rg),
            _ => None,
        });
        MemoryUsage {
            buffered_compressed_bytes: head + current.map_or(0, RowGroupDecoder::buffered_bytes),
            in_flight_request_bytes: self.in_flight_bytes,
            decode_state_bytes: active_rg.filter(|task| !task.is_done()).map_or(0, |task| {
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
        } else if let Some(HeadState::FilterFirst(ff)) = &self.head {
            metrics.add(&ff.rg.metrics());
        }
        metrics
    }

    /// Restores any offset/limit deductions held by an unemitted `head` stage.
    fn restore_head_reservation(&mut self, head: &HeadState) {
        match head {
            HeadState::FetchAll(fetch) if !fetch.dynamic => {
                self.offset_left += fetch.offset_taken;
                if let Some(limit) = &mut self.limit_left {
                    *limit = limit.saturating_add(fetch.limit_taken);
                }
            }
            HeadState::FilterFirst(ff) => {
                self.offset_left += ff.rg.offset_consumed();
                if let Some(limit) = &mut self.limit_left {
                    *limit = limit.saturating_add(ff.proj_none_rows + ff.rg.ready_rows());
                }
            }
            _ => {}
        }
    }

    /// Abandons `self.head` (if present) and marks the front plan entry as
    /// [`SkipReason::LimitReached`].
    fn abandon_head_limit_reached(&mut self) {
        if let Some(head) = self.head.take() {
            let plan_idx = head.plan_idx();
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

    /// Marks the slot owned by a declined or failed prefetch as
    /// [`SlotState::Declined`] without re-issuing a replacement prefetch.
    fn mark_prefetch_declined(&mut self, request: Outstanding, id: RequestId) {
        match request.stage {
            RequestStage::FetchAll => {
                if let Some(HeadState::FetchAll(fetch)) = &mut self.head
                    && fetch.plan_idx == request.plan_idx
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
            RequestStage::FilterFirst => {
                if let Some(HeadState::FilterFirst(ff)) = &mut self.head
                    && ff.plan_idx == request.plan_idx
                    && let Some(target) = ff.req_targets.remove(&id)
                {
                    match target {
                        FilterFirstReqTarget::DictPrefix { leaf_idx } => {
                            if let Some(tracker) = ff.leaves.get_mut(leaf_idx)
                                && matches!(
                                    tracker.dict_state,
                                    Some(SlotState::InFlight {
                                        id: active,
                                        intent: IoIntent::Prefetch,
                                    }) if active == id
                                )
                            {
                                tracker.dict_state = Some(SlotState::Declined);
                            }
                        }
                        FilterFirstReqTarget::Page { leaf_idx, ordinal } => {
                            if let Some(tracker) = ff.leaves.get_mut(leaf_idx)
                                && matches!(
                                    tracker.page_states.get(&ordinal),
                                    Some(SlotState::InFlight {
                                        id: active,
                                        intent: IoIntent::Prefetch,
                                    }) if *active == id
                                )
                            {
                                tracker.page_states.insert(ordinal, SlotState::Declined);
                            }
                        }
                        FilterFirstReqTarget::Contiguous { leaf_idx } => {
                            if let Some(tracker) = ff.leaves.get_mut(leaf_idx)
                                && matches!(
                                    tracker.contiguous_state,
                                    Some(SlotState::InFlight {
                                        id: active,
                                        intent: IoIntent::Prefetch,
                                    }) if active == id
                                )
                            {
                                tracker.contiguous_state = Some(SlotState::Declined);
                            }
                        }
                    }
                }
            }
            RequestStage::Bloom | RequestStage::PageIndex => {}
        }
    }

    /// Upgrades any [`SlotState::Declined`] slots of [`HeadState::FetchAll`]
    /// to fresh [`IoIntent::Required`] requests.
    fn upgrade_declined_fetch_all_slots(&mut self) {
        let Some(HeadState::FetchAll(fetch)) = &self.head else {
            return;
        };
        let (plan_idx, row_group) = (fetch.plan_idx, fetch.row_group);
        let mut to_upgrade = Vec::new();
        for (slot_idx, slot) in fetch.slots.iter().enumerate() {
            if matches!(slot.state, SlotState::Declined) {
                to_upgrade.push((slot_idx, slot.leaf, slot.range.clone(), slot.kind));
            }
        }
        for (slot_idx, leaf, range, kind) in to_upgrade {
            let id = self.issue_fetch_all_request(
                plan_idx,
                row_group,
                slot_idx,
                leaf,
                range,
                kind,
                IoIntent::Required,
            );
            if let Some(HeadState::FetchAll(fetch)) = &mut self.head
                && fetch.plan_idx == plan_idx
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

    /// Abandons every request owned by `plan_idx`.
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

    /// Drops every request awaiting an answer.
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

    /// Forwards pending requests from the active [`HeadState::Bloom`] loader
    /// into `self.requests` / `self.outstanding`.
    fn forward_bloom_requests(&mut self) {
        let Some(HeadState::Bloom(stage)) = &mut self.head else {
            return;
        };
        let plan_idx = stage.plan_idx;
        let mut reqs = Vec::new();
        stage.loader.drain_requests(&mut reqs);
        stage.in_flight += reqs.len();
        for mut req in reqs {
            let len = req.range.end - req.range.start;
            req.priority = self.next_priority;
            self.next_priority += 1;
            self.outstanding.insert(
                req.id,
                Outstanding {
                    plan_idx,
                    stage: RequestStage::Bloom,
                    intent: IoIntent::Required,
                    slot: 0,
                    len,
                    drained: false,
                },
            );
            self.requests.push(req);
        }
    }

    /// Forwards pending requests from the active [`HeadState::PageIndex`]
    /// loader into `self.requests` / `self.outstanding`.
    fn forward_page_index_requests(&mut self) {
        let Some(HeadState::PageIndex(stage)) = &mut self.head else {
            return;
        };
        let plan_idx = stage.plan_idx;
        let mut reqs = Vec::new();
        stage.loader.drain_requests(&mut reqs);
        stage.in_flight += reqs.len();
        for mut req in reqs {
            let len = req.range.end - req.range.start;
            req.priority = self.next_priority;
            self.next_priority += 1;
            self.outstanding.insert(
                req.id,
                Outstanding {
                    plan_idx,
                    stage: RequestStage::PageIndex,
                    intent: IoIntent::Required,
                    slot: 0,
                    len,
                    drained: false,
                },
            );
            self.requests.push(req);
        }
    }

    /// Emits one [`FetchAllStage`] request and registers its [`Outstanding`] entry.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper issuing one FetchAll logical byte-range request"
    )]
    fn issue_fetch_all_request(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        slot: usize,
        leaf: usize,
        range: Range<u64>,
        kind: FetchSlotKind,
        intent: IoIntent,
    ) -> RequestId {
        let id = RequestId::fresh();
        let len = range.end - range.start;
        let (range_kind, page) = match kind {
            FetchSlotKind::Contiguous => (RangeKind::ColumnChunk, None),
            FetchSlotKind::DictPrefix => (RangeKind::DictionaryPage, None),
            FetchSlotKind::Page { ordinal, .. } => {
                (RangeKind::DataPage, u32::try_from(ordinal).ok())
            }
        };
        self.outstanding.insert(
            id,
            Outstanding {
                plan_idx,
                stage: RequestStage::FetchAll,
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
            kind: range_kind,
            row_group: u32::try_from(row_group).ok(),
            column: u32::try_from(leaf).ok(),
            page,
        });
        self.next_priority += 1;
        id
    }

    /// Emits one [`FilterFirstStage`] request and registers its ownership.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper issuing one FilterFirst logical byte-range request"
    )]
    fn issue_filter_first_request(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        leaf: usize,
        range: Range<u64>,
        range_kind: RangeKind,
        page: Option<u32>,
        intent: IoIntent,
    ) -> RequestId {
        let id = RequestId::fresh();
        let len = range.end - range.start;
        self.outstanding.insert(
            id,
            Outstanding {
                plan_idx,
                stage: RequestStage::FilterFirst,
                intent,
                slot: 0,
                len,
                drained: false,
            },
        );
        self.requests.push(IoRequest {
            id,
            range,
            intent,
            priority: self.next_priority,
            kind: range_kind,
            row_group: u32::try_from(row_group).ok(),
            column: u32::try_from(leaf).ok(),
            page,
        });
        self.next_priority += 1;
        id
    }

    /// Advances the front row group through `Bloom` -> `PageIndex` ->
    /// `FetchAll` / `FilterFirst`.
    fn advance(&mut self, for_batch: bool) -> Result<PollDecode<RowGroupDecoder>> {
        loop {
            match self.head.take() {
                Some(HeadState::Bloom(stage)) => {
                    if stage.in_flight > 0 {
                        self.head = Some(HeadState::Bloom(stage));
                        return Ok(PollDecode::NeedIo);
                    }
                    let BloomStage {
                        plan_idx,
                        row_group,
                        base_selection,
                        active_filters,
                        for_batch: stage_for_batch,
                        mut loader,
                        ..
                    } = stage;
                    let loaded = loader.poll_filters()?.unwrap_or_default();
                    let by_leaf: HashMap<usize, par1_format::bloom_filter::Sbbf> = loaded
                        .into_iter()
                        .filter(|((rg, _), _)| *rg == row_group)
                        .map(|((_, leaf), f)| (leaf, f))
                        .collect();
                    let parquet = self.metadata.parquet_metadata();
                    let rg_meta = &parquet.row_groups[row_group];
                    let res = eval_bloom_filters(
                        rg_meta,
                        &parquet.file_metadata.schema_descr,
                        &active_filters.compiled,
                        &active_filters.skip_filter,
                        &by_leaf,
                    );
                    match res {
                        BloomPruningResult::Excluded => {
                            self.pop_entry();
                            return Ok(self.skipped(row_group, SkipReason::BloomPruned));
                        }
                        BloomPruningResult::DynamicExcluded => {
                            self.pop_entry();
                            return Ok(self.skipped(row_group, SkipReason::DynamicFilterPruned));
                        }
                        BloomPruningResult::Keep => {
                            if let Some(poll) = self.enter_page_index_or_fetch(
                                plan_idx,
                                row_group,
                                base_selection,
                                Some(active_filters),
                                for_batch && stage_for_batch,
                            )? {
                                return Ok(poll);
                            }
                            continue;
                        }
                    }
                }
                Some(HeadState::PageIndex(stage)) => {
                    if stage.in_flight > 0 {
                        self.head = Some(HeadState::PageIndex(stage));
                        return Ok(PollDecode::NeedIo);
                    }
                    let PageIndexStage {
                        plan_idx,
                        row_group,
                        base_selection,
                        active_filters,
                        for_batch: stage_for_batch,
                        loader,
                        run_ci_pruning,
                        ..
                    } = stage;
                    let loaded_pi = loader.finish_lenient();
                    if let Some(poll) = self.apply_page_index_and_start_fetch(
                        plan_idx,
                        row_group,
                        base_selection,
                        active_filters,
                        for_batch && stage_for_batch,
                        Some(&loaded_pi),
                        run_ci_pruning,
                    )? {
                        return Ok(poll);
                    }
                    continue;
                }
                Some(HeadState::FetchAll(mut fetch)) => {
                    if fetch.missing > 0 {
                        self.head = Some(HeadState::FetchAll(fetch));
                        self.upgrade_declined_fetch_all_slots();
                        return Ok(PollDecode::NeedIo);
                    }
                    let Some(entry) = self.pop_entry() else {
                        return Err(ParquetError::General(
                            "The decoder fetched a row group not in its plan".to_string(),
                        ));
                    };
                    debug_assert_eq!(fetch.plan_idx, entry.plan_idx);
                    let selection = std::mem::take(&mut fetch.selection);
                    let active_filters = fetch.active_filters.take();
                    let eff_batch = fetch.effective_batch_rows;
                    let win_rows = fetch.window_rows;
                    let leaf_page_indexes: Vec<_> = fetch
                        .leaves
                        .iter()
                        .filter_map(|l| l.validated_oi.clone())
                        .collect();
                    let payload_page_indexes = payload_page_indexes_of(&fetch.leaves);
                    let chunks = fetch.into_chunks();
                    return Ok(PollDecode::Ready(self.row_group_decoder(
                        entry.row_group,
                        selection,
                        chunks,
                        active_filters,
                        eff_batch,
                        win_rows,
                        leaf_page_indexes,
                        payload_page_indexes,
                    )));
                }
                Some(HeadState::FilterFirst(ff)) => {
                    self.head = Some(HeadState::FilterFirst(ff));
                    return Ok(PollDecode::NeedIo);
                }
                None => {}
            }

            let Some(entry) = self.plan.front().cloned() else {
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

            if let Some(compiled) = &self.compiled_filters {
                self.adaptive.sync_dynamic_generations(compiled);
            }

            // Row-group statistics pruning (0 I/O).
            let mut active_filters = match self.evaluate_rg_filters(&entry) {
                Ok(af) => af,
                Err(reason) => {
                    self.pop_entry();
                    return Ok(self.skipped(row_group, reason));
                }
            };

            let mut base_selection = entry
                .selection
                .unwrap_or_else(|| RowSelection::all(rg_rows));

            // Whole-SBBF bloom filter pruning (when enabled and eligible).
            if self.settings.pruning.bloom_filters
                && let Some(af) = &active_filters
            {
                let rg_meta = &self.metadata.parquet_metadata().row_groups[row_group];
                let bloom_leaves = bloom_probe_targets(rg_meta, &af.compiled, &af.skip_filter);
                if !bloom_leaves.is_empty() {
                    let targets: Vec<(usize, usize)> =
                        bloom_leaves.into_iter().map(|c| (row_group, c)).collect();
                    let loader = BloomFilterLoader::new(&self.metadata, &targets)?;
                    let af = active_filters
                        .take()
                        .expect("bloom targets come from filters");
                    self.head = Some(HeadState::Bloom(BloomStage {
                        plan_idx: entry.plan_idx,
                        row_group,
                        base_selection,
                        active_filters: af,
                        for_batch,
                        loader,
                        in_flight: 0,
                    }));
                    self.forward_bloom_requests();
                    if let Some(HeadState::Bloom(stage)) = &self.head
                        && stage.in_flight > 0
                    {
                        return Ok(PollDecode::NeedIo);
                    }
                    // Loader skipped all targets (e.g. out-of-bounds offsets):
                    // drop stage and continue directly to page index.
                    let Some(HeadState::Bloom(stage)) = self.head.take() else {
                        unreachable!("the bloom stage was just installed");
                    };
                    base_selection = stage.base_selection;
                    active_filters = Some(stage.active_filters);
                }
            }

            // Page Index pruning followed by FetchAll or FilterFirst.
            if let Some(poll) = self.enter_page_index_or_fetch(
                entry.plan_idx,
                row_group,
                base_selection,
                active_filters,
                for_batch,
            )? {
                return Ok(poll);
            }
        }
    }

    /// Uses attached `ReaderMetadata::page_index()` (0 I/O), or lazily runs
    /// `PageIndexLoader` when beneficial, then transitions into data fetch.
    fn enter_page_index_or_fetch(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        base_selection: RowSelection,
        active_filters: Option<ActiveFilters>,
        for_batch: bool,
    ) -> Result<Option<PollDecode<RowGroupDecoder>>> {
        let run_ci_pruning = self.settings.pruning.page_index && active_filters.is_some();

        // Fast path: ReaderMetadata already carries a PageIndexProvider -> 0 I/O.
        if let Some(attached) = self.metadata.page_index().cloned() {
            return self.apply_page_index_and_start_fetch(
                plan_idx,
                row_group,
                base_selection,
                active_filters,
                for_batch,
                Some(attached.as_ref()),
                run_ci_pruning,
            );
        }

        // Decide whether lazy PageIndexLoader I/O is worthwhile.
        let dynamic = active_filters.is_some();
        let all_leaves = active_rg_leaves(&self.columns, self.output_columns, dynamic);
        let ci_leaves = if run_ci_pruning {
            active_filters
                .as_ref()
                .map_or_else(Vec::new, active_column_index_leaves)
        } else {
            Vec::new()
        };

        let hints = self.effective_io_hints();
        let partial_selection = !base_selection.selects_all();
        let wants_filter_first_oi = for_batch
            && dynamic
            && match self.settings.fetch_policy {
                FetchPolicy::FilterFirst => true,
                FetchPolicy::Adaptive => !hints.in_memory,
                FetchPolicy::RowGroup => false,
            };
        let need_oi = !ci_leaves.is_empty() || partial_selection || wants_filter_first_oi;

        if !ci_leaves.is_empty() || need_oi {
            let oi_leaves = if need_oi { all_leaves } else { Vec::new() };
            let loader =
                PageIndexLoader::for_rg_leaves(&self.metadata, row_group, &ci_leaves, &oi_leaves);
            if loader.has_pending() {
                self.head = Some(HeadState::PageIndex(PageIndexStage {
                    plan_idx,
                    row_group,
                    base_selection,
                    active_filters,
                    for_batch,
                    loader,
                    in_flight: 0,
                    run_ci_pruning,
                }));
                self.forward_page_index_requests();
                return Ok(Some(PollDecode::NeedIo));
            }
        }

        self.apply_page_index_and_start_fetch(
            plan_idx,
            row_group,
            base_selection,
            active_filters,
            for_batch,
            None,
            false,
        )
    }

    /// Runs `eval_page_index_with_provider` (if enabled), reserves static
    /// offset/limit when applicable, chooses `FetchAll` vs `FilterFirst`, and
    /// enters the data fetch stage.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal stage hand-off carrying RG selection, filters, and optional provider"
    )]
    fn apply_page_index_and_start_fetch(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        mut selection: RowSelection,
        active_filters: Option<ActiveFilters>,
        for_batch: bool,
        provider: Option<&dyn PageIndexProvider>,
        run_ci_pruning: bool,
    ) -> Result<Option<PollDecode<RowGroupDecoder>>> {
        if run_ci_pruning && let (Some(prov), Some(af)) = (provider, &active_filters) {
            match eval_page_index_with_provider(
                &self.metadata,
                prov,
                row_group,
                &af.compiled,
                &af.skip_filter,
                Some(&selection),
                self.pad_chunks,
            ) {
                PageIndexPruning::Unchanged => {}
                PageIndexPruning::AllExcluded { by_dynamic } => {
                    // Record validated filter pages skipped when the whole RG is pruned.
                    let rg_meta = &self.metadata.parquet_metadata().row_groups[row_group];
                    let file_size = self.metadata.file_size();
                    for leaf in active_column_index_leaves(af) {
                        if let (Some(col_meta), Some(oi)) = (
                            rg_meta.columns.get(leaf),
                            prov.offset_index(row_group, leaf),
                        ) && let Ok(range) = chunk_range(col_meta, file_size)
                        {
                            let padded = if self.pad_chunks {
                                pad_range(range, file_size)
                            } else {
                                range
                            };
                            if let Some(validated) =
                                validate_offset_index(&oi, padded, rg_meta.num_rows)
                            {
                                self.metrics.pages_skipped = self
                                    .metrics
                                    .pages_skipped
                                    .saturating_add(validated.pages.len() as u64);
                            }
                        }
                    }
                    self.pop_entry();
                    let reason = if by_dynamic {
                        SkipReason::DynamicFilterPruned
                    } else {
                        SkipReason::PageIndexPruned
                    };
                    return Ok(Some(self.skipped(row_group, reason)));
                }
                PageIndexPruning::Selection {
                    selection: pruned, ..
                } => {
                    selection = pruned;
                }
            }
        }

        let eff_batch = compute_footer_batch_rows(
            &self.metadata.parquet_metadata().row_groups[row_group],
            &self.columns,
            self.output_columns,
            self.settings.batch_size,
            self.settings.batch_bytes,
        );

        if active_filters.is_none() {
            // Static path: reserve global offset & limit in O(1).
            let (sliced, offset_taken, limit_taken) = match self.reserve_static(selection) {
                Ok(reserved) => reserved,
                Err(reason) => {
                    self.pop_entry();
                    return Ok(Some(self.skipped(row_group, reason)));
                }
            };
            if self.output_columns == 0 {
                self.pop_entry();
                return Ok(Some(PollDecode::Ready(self.row_group_decoder(
                    row_group,
                    sliced,
                    HashMap::new(),
                    None,
                    eff_batch,
                    eff_batch,
                    Vec::new(),
                    Vec::new(),
                ))));
            }
            let leaves = prepare_leaf_plans(
                &self.metadata,
                row_group,
                &self.columns,
                self.output_columns,
                false,
                self.pad_chunks,
                provider,
            )?;
            let win_rows = compute_window_rows(
                &self.metadata.parquet_metadata().row_groups[row_group],
                &self.columns,
                self.output_columns,
                false,
                self.settings.window_bytes,
                eff_batch,
            );
            self.start_fetch_all(
                plan_idx,
                row_group,
                sliced,
                false,
                None,
                offset_taken,
                limit_taken,
                leaves,
                eff_batch,
                win_rows,
                |_| IoIntent::Required,
            );
            return Ok(Some(PollDecode::NeedIo));
        }

        // Dynamic path: filters are active on this row group.
        let has_any_leaf = self.columns.iter().any(|c| !c.leaves.is_empty());
        if !has_any_leaf {
            self.pop_entry();
            return Ok(Some(PollDecode::Ready(self.row_group_decoder(
                row_group,
                selection,
                HashMap::new(),
                active_filters,
                eff_batch,
                eff_batch,
                Vec::new(),
                Vec::new(),
            ))));
        }

        let leaves = prepare_leaf_plans(
            &self.metadata,
            row_group,
            &self.columns,
            self.output_columns,
            true,
            self.pad_chunks,
            provider,
        )?;
        let chosen = resolve_fetch_policy(
            self.settings.fetch_policy,
            for_batch,
            true,
            self.effective_io_hints(),
            &leaves,
            &selection,
            &self.adaptive,
        );

        if chosen == FetchPolicy::FilterFirst {
            let rg_rows = self.row_count(row_group)?;
            let win_rows = compute_window_rows(
                &self.metadata.parquet_metadata().row_groups[row_group],
                &self.columns,
                self.output_columns,
                true,
                self.settings.window_bytes,
                eff_batch,
            );
            let leaf_page_indexes: Vec<_> = leaves
                .iter()
                .filter_map(|l| l.validated_oi.clone())
                .collect();
            let payload_page_indexes = payload_page_indexes_of(&leaves);
            let dict_filter_budget = usize::try_from(self.settings.prefetch_bytes / 4)
                .unwrap_or(MAX_DICT_FILTER_BUDGET_BYTES)
                .min(MAX_DICT_FILTER_BUDGET_BYTES);
            let rg = RowGroupDecoder::new_incremental(RowGroupPlan {
                row_group,
                selection,
                schema: Arc::clone(&self.schema),
                ir_schema: Arc::clone(&self.ir_schema),
                columns: Arc::clone(&self.columns),
                output_columns: self.output_columns,
                chunks: HashMap::new(),
                batch_size: eff_batch,
                batch_bytes: self.settings.batch_bytes,
                window_rows: win_rows,
                options: self.chunk_options,
                active_filters,
                offset_remaining: self.offset_left,
                limit_remaining: self.limit_left,
                leaf_page_indexes,
                payload_page_indexes,
                dictionary_pruning: self.settings.pruning.dictionary_pages,
                dict_filter_budget,
            });
            let trackers = leaves.into_iter().map(LeafTracker::new).collect();
            self.head = Some(HeadState::FilterFirst(Box::new(FilterFirstStage {
                plan_idx,
                row_group,
                rg_rows,
                rg,
                leaves: trackers,
                phase: FilterFirstPhase::Idle,
                req_targets: HashMap::new(),
                buffered: 0,
                proj_none_rows: 0,
                proj_none_rg_end: 0,
            })));
            return Ok(Some(PollDecode::NeedIo));
        }

        let win_rows = compute_window_rows(
            &self.metadata.parquet_metadata().row_groups[row_group],
            &self.columns,
            self.output_columns,
            false,
            self.settings.window_bytes,
            eff_batch,
        );
        self.start_fetch_all(
            plan_idx,
            row_group,
            selection,
            true,
            active_filters,
            0,
            0,
            leaves,
            eff_batch,
            win_rows,
            |_| IoIntent::Required,
        );
        Ok(Some(PollDecode::NeedIo))
    }

    /// Starts [`HeadState::FetchAll`] for `leaves` with per-slot intents.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper populating FetchAllStage"
    )]
    fn start_fetch_all(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        selection: RowSelection,
        dynamic: bool,
        active_filters: Option<ActiveFilters>,
        offset_taken: usize,
        limit_taken: usize,
        leaves: Vec<plan::LeafPlanInfo>,
        effective_batch_rows: usize,
        window_rows: usize,
        intent_for_slot: impl Fn(usize) -> IoIntent,
    ) {
        let (planned, leaf_skipped_pages) = plan_fetch_all_slots(&leaves, &selection);
        let mut slots = Vec::with_capacity(planned.len());
        for (slot_idx, p) in planned.into_iter().enumerate() {
            let intent = intent_for_slot(slot_idx);
            let id = self.issue_fetch_all_request(
                plan_idx,
                row_group,
                slot_idx,
                p.leaf,
                p.range.clone(),
                p.kind,
                intent,
            );
            slots.push(FetchSlot {
                leaf: p.leaf,
                range: p.range,
                kind: p.kind,
                state: SlotState::InFlight { id, intent },
            });
        }
        let missing = slots.len();
        self.head = Some(HeadState::FetchAll(FetchAllStage {
            plan_idx,
            row_group,
            selection,
            dynamic,
            active_filters,
            offset_taken,
            limit_taken,
            leaves,
            leaf_skipped_pages,
            slots,
            missing,
            buffered: 0,
            effective_batch_rows,
            window_rows,
        }));
    }

    /// Issues any missing or declined requests for leaves matching `select_leaf`
    /// covering `row_range` inside `HeadState::FilterFirst`. Returns whether
    /// any of the selected bytes are still missing, including in-flight reads.
    fn ensure_filter_first_requests(
        &mut self,
        row_range: Range<usize>,
        select_leaf: impl Fn(&LeafTracker) -> bool,
        intent: IoIntent,
    ) -> bool {
        let Some(HeadState::FilterFirst(ff)) = &self.head else {
            return false;
        };
        let (plan_idx, row_group) = (ff.plan_idx, ff.row_group);
        let prefetch_budget = self.settings.prefetch_bytes;
        let mut projected_bytes = self.in_flight_bytes.saturating_add(ff.buffered);
        let mut missing = false;

        struct PendingReq {
            leaf_idx: usize,
            leaf: usize,
            range: Range<u64>,
            range_kind: RangeKind,
            page: Option<u32>,
            target: FilterFirstReqTarget,
        }

        // Collect requests to emit first to avoid overlapping borrows of `self`.
        let mut to_issue: Vec<PendingReq> = Vec::new();

        for (leaf_idx, tracker) in ff.leaves.iter().enumerate() {
            if !select_leaf(tracker) {
                continue;
            }
            if let Some(oi) = &tracker.info.validated_oi {
                if let Some(dict_range) = &tracker.info.dict_prefix_range
                    && !tracker.dict_delivered
                {
                    let should_request = match &tracker.dict_state {
                        None => true,
                        Some(SlotState::Declined) => intent == IoIntent::Required,
                        Some(SlotState::InFlight { .. } | SlotState::Ready(_)) => false,
                    };
                    missing |= !matches!(tracker.dict_state, Some(SlotState::Ready(_)));
                    if should_request {
                        let len = dict_range.end - dict_range.start;
                        if intent == IoIntent::Required
                            || projected_bytes.saturating_add(len) <= prefetch_budget
                        {
                            projected_bytes = projected_bytes.saturating_add(len);
                            to_issue.push(PendingReq {
                                leaf_idx,
                                leaf: tracker.info.leaf,
                                range: dict_range.clone(),
                                range_kind: RangeKind::DictionaryPage,
                                page: None,
                                target: FilterFirstReqTarget::DictPrefix { leaf_idx },
                            });
                        }
                    }
                }
                for ord in pages_for_row_range(oi, row_range.clone()) {
                    if tracker
                        .highest_delivered_ordinal
                        .is_some_and(|delivered| ord <= delivered)
                    {
                        continue;
                    }
                    let state = tracker.page_states.get(&ord);
                    missing |= !matches!(state, Some(SlotState::Ready(_)));
                    let should_request = match state {
                        None => true,
                        Some(SlotState::Declined) => intent == IoIntent::Required,
                        Some(SlotState::InFlight { .. } | SlotState::Ready(_)) => false,
                    };
                    if should_request {
                        let pr = page_byte_range(&oi.pages[ord]);
                        let len = pr.end - pr.start;
                        if intent == IoIntent::Required
                            || projected_bytes.saturating_add(len) <= prefetch_budget
                        {
                            projected_bytes = projected_bytes.saturating_add(len);
                            to_issue.push(PendingReq {
                                leaf_idx,
                                leaf: tracker.info.leaf,
                                range: pr,
                                range_kind: RangeKind::DataPage,
                                page: u32::try_from(ord).ok(),
                                target: FilterFirstReqTarget::Page {
                                    leaf_idx,
                                    ordinal: ord,
                                },
                            });
                        }
                    }
                }
            } else if !tracker.contiguous_delivered {
                missing |= !matches!(tracker.contiguous_state, Some(SlotState::Ready(_)));
                let should_request = match &tracker.contiguous_state {
                    None => true,
                    Some(SlotState::Declined) => intent == IoIntent::Required,
                    Some(SlotState::InFlight { .. } | SlotState::Ready(_)) => false,
                };
                if should_request {
                    let cr = tracker.info.padded_range.clone();
                    let len = cr.end - cr.start;
                    if intent == IoIntent::Required
                        || projected_bytes.saturating_add(len) <= prefetch_budget
                    {
                        projected_bytes = projected_bytes.saturating_add(len);
                        to_issue.push(PendingReq {
                            leaf_idx,
                            leaf: tracker.info.leaf,
                            range: cr,
                            range_kind: RangeKind::ColumnChunk,
                            page: None,
                            target: FilterFirstReqTarget::Contiguous { leaf_idx },
                        });
                    }
                }
            }
        }

        for req in to_issue {
            let id = self.issue_filter_first_request(
                plan_idx,
                row_group,
                req.leaf,
                req.range,
                req.range_kind,
                req.page,
                intent,
            );
            if let Some(HeadState::FilterFirst(ff)) = &mut self.head
                && ff.plan_idx == plan_idx
            {
                ff.req_targets.insert(id, req.target);
                let tracker = &mut ff.leaves[req.leaf_idx];
                match req.target {
                    FilterFirstReqTarget::DictPrefix { .. } => {
                        tracker.dict_state = Some(SlotState::InFlight { id, intent });
                    }
                    FilterFirstReqTarget::Page { ordinal, .. } => {
                        tracker
                            .page_states
                            .insert(ordinal, SlotState::InFlight { id, intent });
                    }
                    FilterFirstReqTarget::Contiguous { .. } => {
                        tracker.contiguous_state = Some(SlotState::InFlight { id, intent });
                    }
                }
            }
        }
        missing
    }

    /// Adds declinable payload requests for survivors in the current window's
    /// evaluated tail. Do not deliver ahead of the required head.
    fn prefetch_filtered_payload_tail(&mut self) {
        // Bound bitmap scanning separately from leaf/page visits: a single
        // bitmap run can cross many rejected rows before finding a candidate.
        const SCAN_ROWS: usize = 64 * 1024;
        const WORK: usize = 512;
        if self.effective_io_hints().in_memory
            || self.settings.prefetch_bytes == 0
            || self.requests.len() > WORK
        {
            return;
        }
        let Some(HeadState::FilterFirst(ff)) = &self.head else {
            return;
        };
        let FilterFirstPhase::WaitingPayload { win, .. } = &ff.phase else {
            return;
        };
        let mut room = self
            .settings
            .prefetch_bytes
            .saturating_sub(self.in_flight_bytes)
            .saturating_sub(ff.buffered)
            .saturating_sub(ff.rg.buffered_bytes());
        for req in &self.requests {
            room = room.saturating_sub(req.range.end - req.range.start);
        }
        if room == 0 {
            return;
        }

        let mut work = WORK;
        let mut staged = Vec::new();
        let mut seen = HashSet::new();
        ff.rg.visit_filtered_payload_tail(win, SCAN_ROWS, |rows| {
            for (leaf_idx, tracker) in ff.leaves.iter().enumerate() {
                if work == 0 {
                    return false;
                }
                work -= 1;
                if !tracker.info.is_output || tracker.info.is_filter {
                    continue;
                }
                let Some(oi) = &tracker.info.validated_oi else {
                    continue;
                };
                // The head asks every payload leaf for its dictionary prefix
                // first. A declined prefix is never retried by lookahead.
                if tracker.info.dict_prefix_range.is_some()
                    && !tracker.dict_delivered
                    && !matches!(
                        tracker.dict_state,
                        Some(SlotState::Ready(_) | SlotState::InFlight { .. })
                    )
                {
                    continue;
                }
                let start = oi.pages.partition_point(|p| {
                    p.first_row_index.saturating_add(p.row_count) <= rows.start
                });
                for (ordinal, page) in oi.pages.iter().enumerate().skip(start) {
                    if work == 0 {
                        return false;
                    }
                    work -= 1;
                    if page.first_row_index >= rows.end {
                        break;
                    }
                    if tracker
                        .highest_delivered_ordinal
                        .is_some_and(|n| ordinal <= n)
                        || tracker.page_states.contains_key(&ordinal)
                        || !seen.insert((leaf_idx, ordinal))
                    {
                        continue;
                    }
                    let range = page_byte_range(page);
                    let len = range.end - range.start;
                    if len <= room {
                        room -= len;
                        staged.push((leaf_idx, tracker.info.leaf, ordinal, range));
                        if room == 0 {
                            return false;
                        }
                    }
                }
            }
            true
        });

        let (plan_idx, row_group) = (ff.plan_idx, ff.row_group);
        for (leaf_idx, leaf, ordinal, range) in staged {
            let intent = IoIntent::Prefetch;
            let id = self.issue_filter_first_request(
                plan_idx,
                row_group,
                leaf,
                range,
                RangeKind::DataPage,
                u32::try_from(ordinal).ok(),
                intent,
            );
            if let Some(HeadState::FilterFirst(ff)) = &mut self.head {
                ff.req_targets
                    .insert(id, FilterFirstReqTarget::Page { leaf_idx, ordinal });
                ff.leaves[leaf_idx]
                    .page_states
                    .insert(ordinal, SlotState::InFlight { id, intent });
            }
        }
    }

    /// Advances an active [`HeadState::FilterFirst`] stage inside [`Self::poll_batch`].
    fn step_filter_first_batch(&mut self) -> Result<FilterFirstBatchStep> {
        loop {
            let Some(HeadState::FilterFirst(ff)) = &mut self.head else {
                return Ok(FilterFirstBatchStep::Done);
            };
            ff.rg.sync_budget(self.offset_left, self.limit_left);

            if let Some(batch) = ff.rg.pop_ready_batch() {
                self.offset_left = ff.rg.offset_remaining();
                self.limit_left = ff.rg.limit_remaining();
                return Ok(FilterFirstBatchStep::Ready(batch));
            }

            let phase = std::mem::replace(&mut ff.phase, FilterFirstPhase::Idle);
            match phase {
                FilterFirstPhase::Idle => {
                    let next_win = ff.rg.take_next_filter_window();
                    let Some(win) = next_win else {
                        // Row group finished (or limit reached).
                        if ff.proj_none_rows > 0 {
                            let rows = ff.proj_none_rows;
                            let rg_end = ff.proj_none_rg_end;
                            ff.proj_none_rows = 0;
                            if let Some(batch) = ff.rg.finalize_projection_none(rows, rg_end)? {
                                self.offset_left = ff.rg.offset_remaining();
                                self.limit_left = ff.rg.limit_remaining();
                                self.finalize_filter_first_stage();
                                return Ok(FilterFirstBatchStep::Ready(batch));
                            }
                        }
                        let (row_group, emitted_ever, survivors) = (
                            ff.row_group,
                            ff.rg.total_emitted_ever(),
                            ff.rg.total_survivors(),
                        );
                        self.offset_left = ff.rg.offset_remaining();
                        self.limit_left = ff.rg.limit_remaining();
                        self.finalize_filter_first_stage();
                        if emitted_ever == 0 {
                            let reason = if survivors > 0 {
                                SkipReason::OffsetSkipped
                            } else {
                                SkipReason::FilteredOut
                            };
                            return Ok(FilterFirstBatchStep::RowGroupSkipped { row_group, reason });
                        }
                        return Ok(FilterFirstBatchStep::Done);
                    };

                    let win_range = win.rg_start..win.rg_start + win.sel.len();
                    let next_prefetch_range = ff.rg.peek_next_filter_window_range();
                    let filters_already_done = self
                        .compiled_filters
                        .as_ref()
                        .is_none_or(|cf| win.next_filter_pos >= cf.filters().len());

                    if filters_already_done {
                        self.finish_filter_first_step(win)?;
                    } else {
                        ff.phase = FilterFirstPhase::WaitingFilter { win };
                        self.ensure_filter_first_requests(
                            win_range,
                            |t| t.info.is_filter,
                            IoIntent::Required,
                        );
                        // Pipeline the next selected filter window as declinable prefetches,
                        // skipping Page Index / RowSelection gaps.
                        let hints = self.effective_io_hints();
                        if !hints.in_memory
                            && self.settings.prefetch_bytes > 0
                            && let Some(next_range) = next_prefetch_range
                            && !next_range.is_empty()
                        {
                            self.ensure_filter_first_requests(
                                next_range,
                                |t| t.info.is_filter,
                                IoIntent::Prefetch,
                            );
                        }
                    }
                }
                FilterFirstPhase::WaitingFilter { win } => {
                    let win_range = win.rg_start..win.rg_start + win.sel.len();
                    let ready = ff
                        .leaves
                        .iter()
                        .filter(|t| t.info.is_filter)
                        .all(|t| t.is_range_ready(win_range.clone()));
                    if !ready {
                        ff.phase = FilterFirstPhase::WaitingFilter { win };
                        // Upgrade any declined prefetches for this window.
                        self.ensure_filter_first_requests(
                            win_range,
                            |t| t.info.is_filter,
                            IoIntent::Required,
                        );
                        return Ok(FilterFirstBatchStep::NeedIo);
                    }
                    // Flush ready filter-leaf bytes into persistent decoders.
                    let mut released: u64 = 0;
                    for tracker in &mut ff.leaves {
                        if tracker.info.is_filter {
                            released = released.saturating_add(
                                tracker.flush_range_into(win_range.clone(), &mut ff.rg),
                            );
                        }
                    }
                    ff.buffered = ff.buffered.saturating_sub(released);
                    self.finish_filter_first_step(win)?;
                }
                FilterFirstPhase::WaitingPayload { win, row_range } => {
                    let ready = ff
                        .leaves
                        .iter()
                        .filter(|t| t.info.is_output && !t.info.is_filter)
                        .all(|t| t.is_range_ready(row_range.clone()));
                    if !ready {
                        ff.phase = FilterFirstPhase::WaitingPayload {
                            win,
                            row_range: row_range.clone(),
                        };
                        self.ensure_filter_first_requests(
                            row_range,
                            |t| t.info.is_output && !t.info.is_filter,
                            IoIntent::Required,
                        );
                        return Ok(FilterFirstBatchStep::NeedIo);
                    }
                    let mut released: u64 = 0;
                    for tracker in &mut ff.leaves {
                        if tracker.info.is_output && !tracker.info.is_filter {
                            released = released.saturating_add(
                                tracker.flush_range_into(row_range.clone(), &mut ff.rg),
                            );
                        }
                    }
                    ff.buffered = ff.buffered.saturating_sub(released);

                    let batch = ff.rg.materialize_window_payload(win)?;
                    self.offset_left = ff.rg.offset_remaining();
                    self.limit_left = ff.rg.limit_remaining();
                    ff.phase = FilterFirstPhase::Idle;
                    if let Some(batch) = batch {
                        return Ok(FilterFirstBatchStep::Ready(batch));
                    }
                }
                FilterFirstPhase::WaitingHandoff { row_range } => {
                    let ready = ff
                        .leaves
                        .iter()
                        .all(|t| t.is_range_ready(row_range.clone()));
                    if !ready {
                        ff.phase = FilterFirstPhase::WaitingHandoff {
                            row_range: row_range.clone(),
                        };
                        self.ensure_filter_first_requests(row_range, |_| true, IoIntent::Required);
                        return Ok(FilterFirstBatchStep::NeedIo);
                    }
                    let mut released: u64 = 0;
                    for tracker in &mut ff.leaves {
                        released = released.saturating_add(
                            tracker.flush_range_into(row_range.clone(), &mut ff.rg),
                        );
                    }
                    ff.buffered = ff.buffered.saturating_sub(released);
                    ff.phase = FilterFirstPhase::Idle;
                }
            }
        }
    }

    /// Runs [`RowGroupDecoder::run_filter_step`] on `win` (either evaluating
    /// remaining filters or trimming/splitting an already-filtered tail) and
    /// transitions `ff.phase`, issuing any needed payload I/O requests.
    fn finish_filter_first_step(&mut self, mut win: row_group::PendingWindow) -> Result<()> {
        let Some(HeadState::FilterFirst(ff)) = &mut self.head else {
            return Ok(());
        };
        let leaves = &ff.leaves;
        let step = ff.rg.run_filter_step(&mut win, |gap| {
            leaves
                .iter()
                .filter(|t| t.info.is_output && !t.info.is_filter)
                .filter_map(|t| t.info.validated_oi.as_ref())
                .any(|oi| oi.has_page_within(&gap))
        })?;
        self.offset_left = ff.rg.offset_remaining();
        self.limit_left = ff.rg.limit_remaining();

        match step {
            WindowFilterStep::Eliminated => {
                ff.phase = FilterFirstPhase::Idle;
            }
            WindowFilterStep::ProjectionNone { rows, rg_end } => {
                ff.proj_none_rows += rows;
                ff.proj_none_rg_end = ff.proj_none_rg_end.max(rg_end);
                ff.phase = FilterFirstPhase::Idle;
            }
            WindowFilterStep::NeedsPayload { row_range } => {
                ff.phase = FilterFirstPhase::WaitingPayload {
                    win,
                    row_range: row_range.clone(),
                };
                if self.ensure_filter_first_requests(
                    row_range,
                    |t| t.info.is_output && !t.info.is_filter,
                    IoIntent::Required,
                ) {
                    self.prefetch_filtered_payload_tail();
                }
            }
        }
        Ok(())
    }

    /// Finalizes a finished [`HeadState::FilterFirst`] stage: records omitted
    /// sparse pages, updates adaptive feedback, merges metrics, abandons any
    /// leftover prefetches, and pops the front plan entry.
    fn finalize_filter_first_stage(&mut self) {
        if let Some(HeadState::FilterFirst(mut ff)) = self.head.take() {
            let omitted = ff.total_omitted_pages();
            ff.rg.record_sparse_skipped_pages(omitted);
            let metrics = ff.rg.metrics();
            self.record_rg_feedback(&ff.rg);
            self.metrics.add(&metrics);
            self.abandon_plan_requests(ff.plan_idx);
            self.pop_entry();
        }
    }

    /// Transitions an active [`HeadState::FilterFirst`] stage to a
    /// self-contained [`RowGroupDecoder`] for [`Self::poll_row_group`] by
    /// fetching any remaining bytes for `[rg.orig_rg_cursor(), rg_rows)`.
    fn step_filter_first_handoff(&mut self) -> Result<PollDecode<RowGroupDecoder>> {
        let row_range = {
            let Some(HeadState::FilterFirst(ff)) = &mut self.head else {
                return Err(ParquetError::General(
                    "Missing FilterFirst stage for handoff".to_string(),
                ));
            };
            match std::mem::replace(&mut ff.phase, FilterFirstPhase::Idle) {
                FilterFirstPhase::WaitingHandoff { row_range } => row_range,
                FilterFirstPhase::WaitingFilter { win }
                | FilterFirstPhase::WaitingPayload { win, .. } => {
                    ff.rg.push_front_pending_window(win);
                    ff.rg.orig_rg_cursor()..ff.rg_rows
                }
                FilterFirstPhase::Idle => ff.rg.orig_rg_cursor()..ff.rg_rows,
            }
        };

        let ready = {
            let Some(HeadState::FilterFirst(ff)) = &self.head else {
                return Err(ParquetError::General(
                    "Missing FilterFirst stage for handoff".to_string(),
                ));
            };
            ff.leaves
                .iter()
                .all(|t| t.is_range_ready(row_range.clone()))
        };

        if !ready {
            if let Some(HeadState::FilterFirst(ff)) = &mut self.head {
                ff.phase = FilterFirstPhase::WaitingHandoff {
                    row_range: row_range.clone(),
                };
            }
            self.ensure_filter_first_requests(row_range, |_| true, IoIntent::Required);
            return Ok(PollDecode::NeedIo);
        }

        let Some(HeadState::FilterFirst(mut ff)) = self.head.take() else {
            return Err(ParquetError::General(
                "Missing FilterFirst stage for handoff".to_string(),
            ));
        };
        for tracker in &mut ff.leaves {
            let _ = tracker.flush_range_into(row_range.clone(), &mut ff.rg);
        }
        let omitted = ff.total_omitted_pages();
        ff.rg.record_sparse_skipped_pages(omitted);
        if ff.proj_none_rows > 0 {
            ff.rg
                .carry_projection_none(ff.proj_none_rows, ff.proj_none_rg_end);
            ff.proj_none_rows = 0;
        }
        let done = ff.rg.hand_off();
        if let Some(ratio) = done.pages_survival_ratio {
            self.adaptive.record_survival_ratio(ratio);
        }
        if !done.filter_metrics.is_empty() {
            self.adaptive
                .record_filter_metrics(&done.filter_metrics, &done.filter_eval_rows);
        }
        self.metrics.add(&done.metrics);
        self.abandon_plan_requests(ff.plan_idx);
        self.pop_entry();
        Ok(PollDecode::Ready(ff.rg))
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
        let parquet = self.metadata.parquet_metadata();
        let rg_meta = &parquet.row_groups[entry.row_group];
        let schema_descr = &parquet.file_metadata.schema_descr;
        if !self.settings.pruning.row_group_stats {
            return Ok(Some(ActiveFilters::new(
                Arc::clone(compiled),
                vec![false; compiled.filters().len()],
                Arc::clone(&self.filter_bindings),
                rg_meta,
                schema_descr,
                &self.adaptive,
            )));
        }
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
                rg_meta,
                schema_descr,
                &self.adaptive,
            ))),
        }
    }

    /// A [`RowGroupDecoder`] for `selection` of `row_group`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor forwarding resolved row-group decode inputs"
    )]
    fn row_group_decoder(
        &self,
        row_group: usize,
        selection: RowSelection,
        chunks: HashMap<usize, row_group::RowGroupChunk>,
        active_filters: Option<ActiveFilters>,
        effective_batch_rows: usize,
        window_rows: usize,
        leaf_page_indexes: Vec<crate::metadata::validate::ValidatedOffsetIndex>,
        payload_page_indexes: Vec<(usize, crate::metadata::validate::ValidatedOffsetIndex)>,
    ) -> RowGroupDecoder {
        let batch_size = match self.output_columns == 0 {
            true => usize::MAX,
            false => effective_batch_rows,
        };
        let (offset_remaining, limit_remaining) = if active_filters.is_some() {
            (self.offset_left, self.limit_left)
        } else {
            (0, None)
        };
        let dict_filter_budget = usize::try_from(self.settings.prefetch_bytes / 4)
            .unwrap_or(MAX_DICT_FILTER_BUDGET_BYTES)
            .min(MAX_DICT_FILTER_BUDGET_BYTES);
        RowGroupDecoder::new_plan(RowGroupPlan {
            row_group,
            selection,
            schema: Arc::clone(&self.schema),
            ir_schema: Arc::clone(&self.ir_schema),
            columns: Arc::clone(&self.columns),
            output_columns: self.output_columns,
            chunks,
            batch_size,
            batch_bytes: self.settings.batch_bytes,
            window_rows,
            options: self.chunk_options,
            active_filters,
            offset_remaining,
            limit_remaining,
            leaf_page_indexes,
            payload_page_indexes,
            dictionary_pruning: self.settings.pruning.dictionary_pages,
            dict_filter_budget,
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
        let leaves = prepare_leaf_plans(
            &self.metadata,
            entry.row_group,
            &self.columns,
            self.output_columns,
            false,
            self.pad_chunks,
            None,
        )?;
        self.start_fetch_all(
            entry.plan_idx,
            entry.row_group,
            sliced,
            false,
            None,
            offset_taken,
            limit_taken,
            leaves,
            self.settings.batch_size,
            self.settings.batch_size,
            |s| {
                if prefetch_slots.contains(&s) {
                    IoIntent::Prefetch
                } else {
                    IoIntent::Required
                }
            },
        );
        Ok(())
    }
}

/// Selects validated `OffsetIndex`es of `OutputOnly` payload leaves (falling
/// back to any output leaf when all outputs are also filter columns) for
/// [`RowGroupReport::pages_survival_ratio`].
fn payload_page_indexes_of(
    leaves: &[plan::LeafPlanInfo],
) -> Vec<(usize, crate::metadata::validate::ValidatedOffsetIndex)> {
    let output_only: Vec<_> = leaves
        .iter()
        .filter(|l| l.is_output && !l.is_filter)
        .filter_map(|l| l.validated_oi.clone().map(|oi| (l.leaf, oi)))
        .collect();
    if !output_only.is_empty() {
        return output_only;
    }
    leaves
        .iter()
        .filter(|l| l.is_output)
        .filter_map(|l| l.validated_oi.clone().map(|oi| (l.leaf, oi)))
        .collect()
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
