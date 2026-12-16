//! Core read execution engine: [`FileDecoder`] orchestrates row-group plans,
//! pruning stages (statistics, bloom filters, page index), and logical
//! byte-range requests ([`IoRequest`]), while [`RowGroupDecoder`] decodes one
//! row group from owned column-chunk or sparse-page bytes into [`IrBatch`]es.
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
mod coalesce;
mod filter_first;
mod plan;
mod ranges;
mod row_group;

use std::collections::{HashMap, VecDeque};
use std::io;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_ir::IrBatch;
use par1_ir::buffer::BufPool;
use par1_ir::schema::IrSchema;

use crate::filter::compile::FilterPlan;
use crate::filter::{Filter, FilterOrder};
use crate::io::{IoHints, IoIntent, IoRequest, RangeKind, RequestId};
use crate::metadata::validate::validate_offset_index;
use crate::metadata::{BloomFilterLoader, PageIndexLoader, PageIndexProvider, PreparedMetadata};
use crate::page::PagePool;
use crate::pruning::StatisticsTrustPolicy;
use crate::pruning::bloom::{BloomPruningResult, bloom_probe_targets, probe_bloom};
use crate::pruning::page_index::{PageIndexPruning, prune_pages};
use crate::pruning::stats::{RowGroupStatsOutcome, prune_row_group};
use crate::selection::RowSelection;
use crate::settings::{FetchPolicy, Projection, PruningOptions, RowGroupSpec, VirtualColumn};
use crate::value::ChunkOptions;
use adaptive::AdaptiveFeedback;
use filter_first::FilterFirstBatchStep;
use plan::{
    BloomStage, ExtentKind, FetchAllStage, FetchExtent, FetchingLeaf, FilterFirstPhase,
    FilterFirstReqTarget, FilterFirstStage, IoState, LoadingRowGroup, PageIndexStage, RequestStage,
    active_column_index_leaves, active_rg_leaves, compute_footer_batch_rows, compute_window_rows,
    plan_fetch_all_extents, prepare_leaf_plans, resolve_fetch_policy,
};
use ranges::{chunk_range, pad_range};
pub use row_group::RowGroupDecoder;
pub(crate) use row_group::{BoundColumn, BoundLeaf, ColumnUsage, FilterBinding};
use row_group::{FilterChain, HandoffStats, RowGroupInit};

/// Upper bound (16 MiB) on retained dictionary filter state per column.
/// Charge the evaluation array, any separate decompressed body it keeps for
/// ordinary decoding, and every logical cache entry and packed mask. Input
/// slices, ordinary decoder state, and spare hash table capacity are excluded.
const MAX_DICT_FILTER_BUDGET_BYTES: usize = 16 * 1024 * 1024;

/// The settings [`ReadOptions`](crate::ReadOptions) gathers, read by the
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
            prefetch_bytes: 192 * 1024 * 1024,
            io_hints: None,
            verify_checksums: false,
            max_row_bytes: crate::value::DEFAULT_MAX_ROW_BYTES,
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
    /// Its page index proves that no row passes the filters.
    PageIndexPruned,
    /// A dynamic filter, as it is now, rules every row out.
    DynamicFilterPruned,
    /// It was decoded and no row passed the filters.
    FilteredOut,
    /// The limit was reached before it.
    LimitReached,
    /// The offset ([`ReadOptions::with_offset`](crate::ReadOptions::with_offset)) skips every row of it.
    OffsetSkipped,
}

/// The outcome of one CPU-only step of a [`FileDecoder`].
#[derive(Debug)]
pub enum PollDecode<T> {
    /// The next row group decoder or native batch.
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

/// Runtime counters for one filter over a row group.
///
/// Run time excludes one-time column initialization (opening the column
/// decoder, decoding its dictionary page, and reading column chunks or pages)
/// so [`FilterOrder::Adaptive`] compares steady-state filter cost per row
/// dropped.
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

/// One row group occurrence scheduled in a read plan, not handed out or
/// reported yet. Each occurrence gets a stable [`plan_idx`](Self::plan_idx) so
/// duplicate or reordered plans (such as `[1, 1, 2, 1, 0]`) identify ownership
/// unambiguously.
#[derive(Debug, Clone)]
pub(crate) struct PlannedRowGroup {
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

/// A request awaiting its answer, owned by one planned row group (`plan_idx`).
#[derive(Debug, Clone, Copy)]
struct Outstanding {
    /// Stable occurrence index of the owning [`PlannedRowGroup`].
    plan_idx: usize,
    /// Pipeline stage that issued this request.
    stage: RequestStage,
    /// Whether this request is required or a declinable prefetch.
    intent: IoIntent,
    /// The extent index within [`FetchAllStage`], unused by other stages.
    extent: usize,
    len: u64,
    /// Whether [`FileDecoder::drain_requests`] handed it out.
    drained: bool,
}

/// File-level read state machine: coordinates row-group plans, pruning stages
/// (statistics, bloom filters, page index), late-materialization fetch
/// policies, `offset` and `limit`, and logical byte-range requests.
///
/// Built by [`FileDecoder::try_new`].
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
/// ([`ReadOptions::with_row_groups`](crate::ReadOptions::with_row_groups)),
/// one [`RowGroupDecoder`] per row group. For unfiltered or statically proven
/// row groups, offset and limit are applied directly from footer counts and
/// selections without I/O; for dynamically filtered row groups, surviving rows
/// are counted after filtering and global offset/limit advance strictly in plan
/// order. Each handed-out [`RowGroupDecoder`] is independent of later plan
/// changes.
///
/// Chunk ranges are computed from page offsets and compressed sizes (never from
/// `file_offset`) and checked against [`PreparedMetadata::file_size`]. For old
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
    metadata: PreparedMetadata,
    schema: Arc<IrSchema>,
    settings: ReadSettings,
    /// Storage hints used when `settings.io_hints` is `None`.
    default_io_hints: IoHints,
    /// Runtime survival feedback for [`FetchPolicy::Adaptive`].
    adaptive: AdaptiveFeedback,
    /// Unified column table: `0..output_columns` are output columns;
    /// `output_columns..` are filter-only columns.
    columns: Arc<[BoundColumn]>,
    output_columns: usize,
    filter_plan: Option<Arc<FilterPlan>>,
    filter_bindings: Arc<[FilterBinding]>,
    chunk_options: ChunkOptions,
    /// Whether chunk ranges get the PARQUET-816 padding.
    pad_chunks: bool,
    /// The row groups not handed out or reported yet, in order.
    plan: VecDeque<PlannedRowGroup>,
    /// Per row group of the file, the planned occurrences without a skip
    /// reason, and whether the caller skipped it ([`Self::skip_row_group`]):
    /// a skip is O(1), whatever the plan.
    to_come: Vec<usize>,
    caller_skipped: Vec<bool>,
    /// Active loading pipeline of the front of `plan`.
    head: Option<LoadingRowGroup>,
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
    /// Reusable payload and validity buffer pool retained across row groups
    /// for [`Self::poll_batch_into`].
    pub(super) pool: BufPool,
}

impl FileDecoder {
    /// The decoder of a read of `columns` (`0..output_columns` output,
    /// `output_columns..` filter-only) over the row groups of `plan`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor receiving builder-resolved plan and filter bindings"
    )]
    pub(crate) fn new(
        metadata: PreparedMetadata,
        schema: Arc<IrSchema>,
        settings: ReadSettings,
        columns: Arc<[BoundColumn]>,
        output_columns: usize,
        filter_plan: Option<Arc<FilterPlan>>,
        filter_bindings: Arc<[FilterBinding]>,
        plan: Vec<PlannedRowGroup>,
    ) -> Self {
        let writer = metadata.parquet_metadata().file_metadata().writer_version();
        let active_leaves: usize = columns.iter().map(|c| c.leaves.len().max(1)).sum();
        let chunk_options = ChunkOptions {
            verify_checksums: settings.verify_checksums,
            utf8: metadata.schema_options().utf8_mode(),
            max_row_bytes: settings.max_row_bytes,
            v2_always_compressed: writer.marks_compressed_v2_pages_uncompressed(),
            page_pool: Some(PagePool::for_columns(active_leaves)),
            ..ChunkOptions::default()
        };
        let pad_chunks = writer.omits_dictionary_header_from_chunk_size();
        let num_row_groups = metadata.parquet_metadata().num_row_groups();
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
            settings,
            columns,
            output_columns,
            filter_plan,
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
            pool: BufPool::new(),
        }
    }

    /// Supplies source storage hints used by [`FetchPolicy::Adaptive`] when
    /// [`ReadOptions::with_io_hints`](crate::ReadOptions::with_io_hints)
    /// was not explicitly configured.
    pub(crate) fn set_default_io_hints(&mut self, hints: IoHints) {
        self.default_io_hints = hints;
    }

    /// Effective storage hints for this read.
    fn effective_io_hints(&self) -> IoHints {
        self.settings.io_hints.unwrap_or(self.default_io_hints)
    }

    /// The schema of the batches returned by [`Self::poll_batch`].
    pub fn schema(&self) -> &Arc<IrSchema> {
        &self.schema
    }

    /// The metadata of the file read.
    pub fn metadata(&self) -> &PreparedMetadata {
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
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "I/O request {id:?} of {} bytes answered with {} bytes",
                request.len,
                data.len()
            )));
        }
        self.answered(id);
        match request.stage {
            RequestStage::Bloom => {
                if let Some(LoadingRowGroup::Bloom(stage)) = &mut self.head
                    && stage.plan_idx == request.plan_idx
                {
                    stage.in_flight = stage.in_flight.saturating_sub(1);
                    stage.loader.complete(id, data)?;
                    self.forward_bloom_requests();
                }
            }
            RequestStage::PageIndex => {
                if let Some(LoadingRowGroup::PageIndex(stage)) = &mut self.head
                    && stage.plan_idx == request.plan_idx
                {
                    stage.in_flight = stage.in_flight.saturating_sub(1);
                    stage.loader.complete(id, data)?;
                }
            }
            RequestStage::FetchAll => {
                let Some(LoadingRowGroup::FetchAll(fetch)) = &mut self.head else {
                    return Err(ParquetError::general_fmt(format_args!(
                        "I/O request {id:?} has no row group to go to"
                    )));
                };
                if fetch.plan_idx != request.plan_idx {
                    return Err(ParquetError::general_fmt(format_args!(
                        "I/O request {id:?} has no row group to go to"
                    )));
                }
                if let Some(extent) = fetch.extents.get_mut(request.extent)
                    && matches!(extent.io, IoState::InFlight { id: active, .. } if active == id)
                {
                    fetch.missing -= 1;
                    fetch.buffered += request.len;
                    extent.io = IoState::Ready(data);
                }
            }
            RequestStage::FilterFirst => {
                if let Some(LoadingRowGroup::FilterFirst(ff)) = &mut self.head
                    && ff.plan_idx == request.plan_idx
                    && let Some(target) = ff.req_targets.remove(&id)
                {
                    match target {
                        FilterFirstReqTarget::DictPrefix { leaf_idx } => {
                            if let Some(leaf) = ff.leaves.get_mut(leaf_idx)
                                && matches!(
                                    leaf.dict_io,
                                    Some(IoState::InFlight { id: active, .. }) if active == id
                                )
                            {
                                leaf.dict_io = Some(IoState::Ready(data));
                                ff.buffered = ff.buffered.saturating_add(request.len);
                            }
                        }
                        FilterFirstReqTarget::Page { leaf_idx, ordinal } => {
                            if let Some(leaf) = ff.leaves.get_mut(leaf_idx)
                                && matches!(
                                    leaf.page_io.get(&ordinal),
                                    Some(IoState::InFlight { id: active, .. }) if *active == id
                                )
                            {
                                leaf.page_io.insert(ordinal, IoState::Ready(data));
                                ff.buffered = ff.buffered.saturating_add(request.len);
                            }
                        }
                        FilterFirstReqTarget::Contiguous { leaf_idx } => {
                            if let Some(leaf) = ff.leaves.get_mut(leaf_idx)
                                && matches!(
                                    leaf.contiguous_io,
                                    Some(IoState::InFlight { id: active, .. }) if active == id
                                )
                            {
                                leaf.contiguous_io = Some(IoState::Ready(data));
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
                self.set_error(ParquetError::invalid_input(message.clone()));
                Err(ParquetError::invalid_input(message))
            }
        }
    }

    /// Reports that request `id` failed. A failed prefetch counts as
    /// declined; a failed optional pruning request (bloom filter or page index)
    /// is omitted leniently; a failed required data request fails the read,
    /// and the next poll returns the error as [`ParquetErrorKind::Io`](par1_format::errors::ParquetErrorKind::Io).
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
                    if let Some(LoadingRowGroup::Bloom(stage)) = &mut self.head
                        && stage.plan_idx == request.plan_idx
                    {
                        stage.in_flight = stage.in_flight.saturating_sub(1);
                        stage.loader.fail(id, error);
                    }
                }
                RequestStage::PageIndex => {
                    if let Some(LoadingRowGroup::PageIndex(stage)) = &mut self.head
                        && stage.plan_idx == request.plan_idx
                    {
                        stage.in_flight = stage.in_flight.saturating_sub(1);
                        stage.loader.fail(id, error);
                    }
                }
                RequestStage::FetchAll | RequestStage::FilterFirst => match request.intent {
                    IoIntent::Prefetch => self.mark_prefetch_declined(request, id),
                    IoIntent::Required => self.set_error(ParquetError::io(error)),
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
                    self.record_handoff_stats(done);
                    if let Some(res) = self.finish_poll_row_group_handoff(rg, false)? {
                        return Ok(res);
                    }
                    continue;
                }
                self.record_rg_feedback(&rg);
                self.metrics.add(&rg.metrics());
            }

            // Mid-RG hand-off from an active FilterFirst row group.
            if matches!(self.head, Some(LoadingRowGroup::FilterFirst(_))) {
                let handoff = self.step_filter_first_handoff();
                match self.guard(handoff)? {
                    PollDecode::Ready(rg) => {
                        if let Some(res) = self.finish_poll_row_group_handoff(rg, true)? {
                            return Ok(res);
                        }
                        continue;
                    }
                    other => return Ok(other),
                }
            }

            let step = self.advance(false);
            match self.guard(step)? {
                PollDecode::Ready(rg) => {
                    if let Some(res) = self.finish_poll_row_group_handoff(rg, true)? {
                        return Ok(res);
                    }
                }
                other => return Ok(other),
            }
        }
    }

    /// Merges already-completed row-group handoff stats into adaptive feedback
    /// and cumulative file metrics.
    fn record_handoff_stats(&mut self, done: HandoffStats) {
        if let Some(ratio) = done.pages_survival_ratio {
            self.adaptive.record_survival_ratio(ratio);
        }
        if !done.filter_metrics.is_empty() {
            self.adaptive
                .record_filter_metrics(&done.filter_metrics, &done.filter_eval_rows);
        }
        self.metrics.add(&done.metrics);
    }

    /// Synchronizes global `offset`/`limit` into a handed-off dynamic
    /// [`RowGroupDecoder`], returning `Ok(Some(poll))` when the caller should
    /// return `poll` or `Ok(None)` when the exhausted row group should be
    /// skipped silently and polling should continue to the next row group.
    fn finish_poll_row_group_handoff(
        &mut self,
        mut rg: RowGroupDecoder,
        report_skip_if_unemitted: bool,
    ) -> Result<Option<PollDecode<RowGroupDecoder>>> {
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
                if report_skip_if_unemitted && emitted_ever == 0 {
                    let reason = if survivors > 0 {
                        SkipReason::OffsetSkipped
                    } else {
                        SkipReason::FilteredOut
                    };
                    return Ok(Some(PollDecode::RowGroupSkipped { row_group, reason }));
                }
                return Ok(None);
            }
        }
        Ok(Some(PollDecode::Ready(rg)))
    }

    /// Advances the read and decodes the next batch in place.
    pub fn poll_batch(&mut self) -> Result<PollDecode<IrBatch>> {
        self.poll_batch_inner(false)
    }

    /// Returns uniquely owned allocations in `batch` to this decoder's pool
    /// immediately unless the decoder has already failed.
    pub(crate) fn recycle_batch(&mut self, batch: IrBatch) {
        if !self.failed {
            batch.recycle_into(&mut self.pool);
        }
    }

    /// Recycles any uniquely owned allocations held by `*slot` into this
    /// decoder's pool (kept warm across row groups) and advances the read,
    /// writing the next ready batch into `*slot`.
    pub fn poll_batch_into(&mut self, slot: &mut Option<IrBatch>) -> Result<PollDecode<()>> {
        if let Some(prev) = slot.take() {
            self.recycle_batch(prev);
        }
        match self.poll_batch_inner(true) {
            Ok(PollDecode::Ready(batch)) => {
                *slot = Some(batch);
                Ok(PollDecode::Ready(()))
            }
            Ok(PollDecode::RowGroupSkipped { row_group, reason }) => {
                Ok(PollDecode::RowGroupSkipped { row_group, reason })
            }
            Ok(PollDecode::NeedIo) => Ok(PollDecode::NeedIo),
            Ok(PollDecode::Finished) => {
                self.pool.clear();
                Ok(PollDecode::Finished)
            }
            Err(err) => {
                self.pool.clear();
                Err(err)
            }
        }
    }

    pub(crate) fn clear_pool(&mut self) {
        self.pool.clear();
    }

    fn poll_batch_inner(&mut self, pooled: bool) -> Result<PollDecode<IrBatch>> {
        loop {
            self.check_failed()?;
            if let Some(rg) = &mut self.current {
                if rg.is_dynamic() {
                    rg.sync_budget(self.offset_left, self.limit_left);
                }
                let next = rg.with_pool(
                    pooled.then_some(&mut self.pool),
                    RowGroupDecoder::next_batch,
                );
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

            if matches!(self.head, Some(LoadingRowGroup::FilterFirst(_))) {
                let step = self.step_filter_first_batch(pooled);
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
                    // If `advance(true)` just initialized
                    // `LoadingRowGroup::FilterFirst`, loop immediately so
                    // window 0 requests are issued before returning `NeedIo`.
                    if matches!(
                        self.head,
                        Some(LoadingRowGroup::FilterFirst(ref ff))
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
        if let Some(plan) = &self.filter_plan {
            if let Some(ratio) = report.pages_survival_ratio {
                self.adaptive.record_survival_ratio(ratio);
            }
            if let Some(hit) = report.predicate_hit {
                self.adaptive.record_row_group_hit(hit);
            }
            if report.filter_metrics.len() == plan.filters().len() {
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
                .is_some_and(LoadingRowGroup::has_emitted_batches)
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
                .is_some_and(LoadingRowGroup::has_emitted_batches)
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
        if self.filter_plan.is_none() {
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
            .is_some_and(LoadingRowGroup::has_emitted_batches)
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
            Some(LoadingRowGroup::FilterFirst(ff)) => {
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
            Some(LoadingRowGroup::FetchAll(fetch)) => {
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
            Some(LoadingRowGroup::Bloom(_) | LoadingRowGroup::PageIndex(_)) if budget == 0 => {
                self.abandon_head_limit_reached();
            }
            Some(LoadingRowGroup::Bloom(_) | LoadingRowGroup::PageIndex(_)) | None => {}
        }
        self.limit_left = Some(self.limit_left.map_or(budget, |limit| limit.min(budget)));
    }

    /// The memory the decoder holds now: the decode state is an estimate,
    /// of a batch of the row group [`Self::poll_batch`] decodes.
    pub fn memory_usage(&self) -> MemoryUsage {
        let head = self
            .head
            .as_ref()
            .map_or(0, LoadingRowGroup::buffered_bytes);
        let current = self.current.as_ref();
        let active_rg = current.or(match &self.head {
            Some(LoadingRowGroup::FilterFirst(ff)) => Some(&ff.rg),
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
        } else if let Some(LoadingRowGroup::FilterFirst(ff)) = &self.head {
            metrics.add(&ff.rg.metrics());
        }
        metrics
    }

    /// Restores any offset/limit deductions held by an unemitted `head` stage.
    fn restore_head_reservation(&mut self, head: &LoadingRowGroup) {
        match head {
            LoadingRowGroup::FetchAll(fetch) if !fetch.dynamic => {
                self.offset_left += fetch.offset_taken;
                if let Some(limit) = &mut self.limit_left {
                    *limit = limit.saturating_add(fetch.limit_taken);
                }
            }
            LoadingRowGroup::FilterFirst(ff) => {
                self.offset_left += ff.rg.offset_consumed();
                if let Some(limit) = &mut self.limit_left {
                    *limit = limit.saturating_add(ff.proj_none_rows + ff.rg.ready_rows());
                }
            }
            _ => {}
        }
    }

    /// Abandons `self.head` (if present) and marks the front planned row group
    /// as [`SkipReason::LimitReached`].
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
            .unwrap_or_else(|| ParquetError::general("The read failed already")))
    }

    /// Ends the read with the error of `result`, if it is one.
    fn guard<T>(&mut self, result: Result<T>) -> Result<T> {
        result.map_err(|e| {
            self.set_error(e);
            self.error
                .take()
                .unwrap_or_else(|| ParquetError::general("The read failed already"))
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

    /// Marks the extent owned by a declined or failed prefetch as
    /// [`IoState::Declined`] without re-issuing a replacement prefetch.
    fn mark_prefetch_declined(&mut self, request: Outstanding, id: RequestId) {
        match request.stage {
            RequestStage::FetchAll => {
                if let Some(LoadingRowGroup::FetchAll(fetch)) = &mut self.head
                    && fetch.plan_idx == request.plan_idx
                    && let Some(extent) = fetch.extents.get_mut(request.extent)
                    && matches!(
                        extent.io,
                        IoState::InFlight {
                            id: active,
                            intent: IoIntent::Prefetch,
                        } if active == id
                    )
                {
                    extent.io = IoState::Declined;
                }
            }
            RequestStage::FilterFirst => {
                if let Some(LoadingRowGroup::FilterFirst(ff)) = &mut self.head
                    && ff.plan_idx == request.plan_idx
                    && let Some(target) = ff.req_targets.remove(&id)
                {
                    match target {
                        FilterFirstReqTarget::DictPrefix { leaf_idx } => {
                            if let Some(leaf) = ff.leaves.get_mut(leaf_idx)
                                && matches!(
                                    leaf.dict_io,
                                    Some(IoState::InFlight {
                                        id: active,
                                        intent: IoIntent::Prefetch,
                                    }) if active == id
                                )
                            {
                                leaf.dict_io = Some(IoState::Declined);
                            }
                        }
                        FilterFirstReqTarget::Page { leaf_idx, ordinal } => {
                            if let Some(leaf) = ff.leaves.get_mut(leaf_idx)
                                && matches!(
                                    leaf.page_io.get(&ordinal),
                                    Some(IoState::InFlight {
                                        id: active,
                                        intent: IoIntent::Prefetch,
                                    }) if *active == id
                                )
                            {
                                leaf.page_io.insert(ordinal, IoState::Declined);
                            }
                        }
                        FilterFirstReqTarget::Contiguous { leaf_idx } => {
                            if let Some(leaf) = ff.leaves.get_mut(leaf_idx)
                                && matches!(
                                    leaf.contiguous_io,
                                    Some(IoState::InFlight {
                                        id: active,
                                        intent: IoIntent::Prefetch,
                                    }) if active == id
                                )
                            {
                                leaf.contiguous_io = Some(IoState::Declined);
                            }
                        }
                    }
                }
            }
            RequestStage::Bloom | RequestStage::PageIndex => {}
        }
    }

    /// Upgrades any [`IoState::Declined`] extents of
    /// [`LoadingRowGroup::FetchAll`] to fresh [`IoIntent::Required`] requests.
    fn upgrade_declined_fetch_all_extents(&mut self) {
        let Some(LoadingRowGroup::FetchAll(fetch)) = &self.head else {
            return;
        };
        let (plan_idx, row_group) = (fetch.plan_idx, fetch.row_group);
        let mut to_upgrade = Vec::new();
        for (extent_idx, extent) in fetch.extents.iter().enumerate() {
            if matches!(extent.io, IoState::Declined) {
                to_upgrade.push((extent_idx, extent.leaf, extent.range.clone(), extent.kind));
            }
        }
        for (extent_idx, leaf, range, kind) in to_upgrade {
            let id = self.issue_fetch_all_request(
                plan_idx,
                row_group,
                extent_idx,
                leaf,
                range,
                kind,
                IoIntent::Required,
            );
            if let Some(LoadingRowGroup::FetchAll(fetch)) = &mut self.head
                && fetch.plan_idx == plan_idx
                && let Some(extent) = fetch.extents.get_mut(extent_idx)
            {
                extent.io = IoState::InFlight {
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

    /// Pops the front planned row group.
    pub(super) fn pop_planned_row_group(&mut self) -> Option<PlannedRowGroup> {
        let planned = self.plan.pop_front()?;
        if planned.skip.is_none()
            && let Some(count) = self.to_come.get_mut(planned.row_group)
        {
            *count = count.saturating_sub(1);
        }
        Some(planned)
    }

    /// Why `planned` produces nothing, if that is known already.
    fn skip_of(&self, planned: &PlannedRowGroup) -> Option<SkipReason> {
        planned.skip.or_else(|| {
            let skipped = self.caller_skipped.get(planned.row_group).copied();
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

    /// Forwards pending requests from the active [`LoadingRowGroup::Bloom`]
    /// loader into `self.requests` / `self.outstanding`.
    fn forward_bloom_requests(&mut self) {
        let Some(LoadingRowGroup::Bloom(stage)) = &mut self.head else {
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
                    extent: 0,
                    len,
                    drained: false,
                },
            );
            self.requests.push(req);
        }
    }

    /// Forwards pending requests from the active [`LoadingRowGroup::PageIndex`]
    /// loader into `self.requests` / `self.outstanding`.
    fn forward_page_index_requests(&mut self) {
        let Some(LoadingRowGroup::PageIndex(stage)) = &mut self.head else {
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
                    extent: 0,
                    len,
                    drained: false,
                },
            );
            self.requests.push(req);
        }
    }

    /// Emits one [`FetchAllStage`] request and registers its [`Outstanding`]
    /// record.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper issuing one FetchAll logical byte-range request"
    )]
    fn issue_fetch_all_request(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        extent: usize,
        leaf: usize,
        range: Range<u64>,
        kind: ExtentKind,
        intent: IoIntent,
    ) -> RequestId {
        let id = RequestId::fresh();
        let len = range.end - range.start;
        let (range_kind, page) = match kind {
            ExtentKind::Contiguous => (RangeKind::ColumnChunk, None),
            ExtentKind::DictPrefix => (RangeKind::DictionaryPage, None),
            ExtentKind::Page { ordinal, .. } => (RangeKind::DataPage, u32::try_from(ordinal).ok()),
        };
        self.outstanding.insert(
            id,
            Outstanding {
                plan_idx,
                stage: RequestStage::FetchAll,
                intent,
                extent,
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
                Some(LoadingRowGroup::Bloom(stage)) => {
                    if stage.in_flight > 0 {
                        self.head = Some(LoadingRowGroup::Bloom(stage));
                        return Ok(PollDecode::NeedIo);
                    }
                    let BloomStage {
                        plan_idx,
                        row_group,
                        base_selection,
                        filter_chain,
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
                    let rg_meta = parquet.row_group(row_group);
                    let res = probe_bloom(
                        parquet.file_metadata(),
                        rg_meta,
                        &filter_chain.plan,
                        &filter_chain.skip_filter,
                        &by_leaf,
                        StatisticsTrustPolicy::SpecCompliant,
                    );
                    match res {
                        BloomPruningResult::Excluded => {
                            self.pop_planned_row_group();
                            return Ok(self.skipped(row_group, SkipReason::BloomPruned));
                        }
                        BloomPruningResult::DynamicExcluded => {
                            self.pop_planned_row_group();
                            return Ok(self.skipped(row_group, SkipReason::DynamicFilterPruned));
                        }
                        BloomPruningResult::Keep => {
                            if let Some(poll) = self.enter_page_index_or_fetch(
                                plan_idx,
                                row_group,
                                base_selection,
                                Some(filter_chain),
                                for_batch && stage_for_batch,
                            )? {
                                return Ok(poll);
                            }
                            continue;
                        }
                    }
                }
                Some(LoadingRowGroup::PageIndex(stage)) => {
                    if stage.in_flight > 0 {
                        self.head = Some(LoadingRowGroup::PageIndex(stage));
                        return Ok(PollDecode::NeedIo);
                    }
                    let PageIndexStage {
                        plan_idx,
                        row_group,
                        base_selection,
                        filter_chain,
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
                        filter_chain,
                        for_batch && stage_for_batch,
                        Some(&loaded_pi),
                        run_ci_pruning,
                    )? {
                        return Ok(poll);
                    }
                    continue;
                }
                Some(LoadingRowGroup::FetchAll(mut fetch)) => {
                    if fetch.missing > 0 {
                        self.head = Some(LoadingRowGroup::FetchAll(fetch));
                        self.upgrade_declined_fetch_all_extents();
                        return Ok(PollDecode::NeedIo);
                    }
                    let Some(planned) = self.pop_planned_row_group() else {
                        return Err(ParquetError::general(
                            "The decoder fetched a row group not in its plan",
                        ));
                    };
                    debug_assert_eq!(fetch.plan_idx, planned.plan_idx);
                    let selection = std::mem::take(&mut fetch.selection);
                    let filter_chain = fetch.filter_chain.take();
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
                        planned.row_group,
                        selection,
                        chunks,
                        filter_chain,
                        eff_batch,
                        win_rows,
                        leaf_page_indexes,
                        payload_page_indexes,
                    )));
                }
                Some(LoadingRowGroup::FilterFirst(ff)) => {
                    self.head = Some(LoadingRowGroup::FilterFirst(ff));
                    return Ok(PollDecode::NeedIo);
                }
                None => {}
            }

            let Some(planned) = self.plan.front().cloned() else {
                self.abandoned.clear();
                self.in_flight_bytes = 0;
                return Ok(PollDecode::Finished);
            };
            let row_group = planned.row_group;
            if let Some(reason) = self.skip_of(&planned) {
                self.pop_planned_row_group();
                return Ok(self.skipped(row_group, reason));
            }

            let rg_rows = self.row_count(row_group)?;
            if rg_rows == 0 {
                self.pop_planned_row_group();
                return Ok(self.skipped(row_group, SkipReason::Empty));
            }
            if let Some(sel) = &planned.selection
                && sel.selected_rows() == 0
            {
                self.pop_planned_row_group();
                return Ok(self.skipped(row_group, SkipReason::Empty));
            }
            if self.limit_left == Some(0) {
                self.pop_planned_row_group();
                return Ok(self.skipped(row_group, SkipReason::LimitReached));
            }

            if let Some(plan) = &self.filter_plan {
                self.adaptive.sync_dynamic_generations(plan);
            }

            // Row-group statistics pruning (0 I/O).
            let mut filter_chain = match self.prune_rg_filters(&planned) {
                Ok(chain) => chain,
                Err(reason) => {
                    self.pop_planned_row_group();
                    return Ok(self.skipped(row_group, reason));
                }
            };

            let mut base_selection = planned
                .selection
                .unwrap_or_else(|| RowSelection::all(rg_rows));

            // Whole-SBBF bloom filter pruning (when enabled and eligible).
            if self.settings.pruning.bloom_filters
                && let Some(chain) = &filter_chain
            {
                let parquet = self.metadata.parquet_metadata();
                let rg_meta = parquet.row_group(row_group);
                let bloom_leaves = bloom_probe_targets(
                    parquet.file_metadata(),
                    rg_meta,
                    &chain.plan,
                    &chain.skip_filter,
                    StatisticsTrustPolicy::SpecCompliant,
                );
                if !bloom_leaves.is_empty() {
                    let targets: Vec<(usize, usize)> =
                        bloom_leaves.into_iter().map(|c| (row_group, c)).collect();
                    let loader = BloomFilterLoader::new(&self.metadata, &targets)?;
                    let chain = filter_chain
                        .take()
                        .expect("bloom targets come from filters");
                    self.head = Some(LoadingRowGroup::Bloom(BloomStage {
                        plan_idx: planned.plan_idx,
                        row_group,
                        base_selection,
                        filter_chain: chain,
                        for_batch,
                        loader,
                        in_flight: 0,
                    }));
                    self.forward_bloom_requests();
                    if let Some(LoadingRowGroup::Bloom(stage)) = &self.head
                        && stage.in_flight > 0
                    {
                        return Ok(PollDecode::NeedIo);
                    }
                    // Loader skipped all targets (e.g. out-of-bounds offsets):
                    // drop stage and continue directly to page index.
                    let Some(LoadingRowGroup::Bloom(stage)) = self.head.take() else {
                        unreachable!("the bloom stage was just installed");
                    };
                    base_selection = stage.base_selection;
                    filter_chain = Some(stage.filter_chain);
                }
            }

            // Page Index pruning followed by FetchAll or FilterFirst.
            if let Some(poll) = self.enter_page_index_or_fetch(
                planned.plan_idx,
                row_group,
                base_selection,
                filter_chain,
                for_batch,
            )? {
                return Ok(poll);
            }
        }
    }

    /// Uses attached `PreparedMetadata::page_index()` (0 I/O), or lazily runs
    /// `PageIndexLoader` when beneficial, then transitions into data fetch.
    fn enter_page_index_or_fetch(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        base_selection: RowSelection,
        filter_chain: Option<FilterChain>,
        for_batch: bool,
    ) -> Result<Option<PollDecode<RowGroupDecoder>>> {
        let run_ci_pruning = self.settings.pruning.page_index && filter_chain.is_some();

        // Fast path: PreparedMetadata already carries a PageIndexProvider -> 0 I/O.
        if let Some(attached) = self.metadata.page_index().cloned() {
            return self.apply_page_index_and_start_fetch(
                plan_idx,
                row_group,
                base_selection,
                filter_chain,
                for_batch,
                Some(attached.as_ref()),
                run_ci_pruning,
            );
        }

        // Decide whether lazy PageIndexLoader I/O is worthwhile.
        let dynamic = filter_chain.is_some();
        let all_leaves = active_rg_leaves(&self.columns, self.output_columns, dynamic);
        let ci_leaves = if run_ci_pruning {
            filter_chain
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
                FetchPolicy::Adaptive => !hints.in_memory(),
                FetchPolicy::RowGroup => false,
            };
        let need_oi = !ci_leaves.is_empty() || partial_selection || wants_filter_first_oi;

        if !ci_leaves.is_empty() || need_oi {
            let oi_leaves = if need_oi { all_leaves } else { Vec::new() };
            let loader =
                PageIndexLoader::for_rg_leaves(&self.metadata, row_group, &ci_leaves, &oi_leaves);
            if loader.has_pending() {
                self.head = Some(LoadingRowGroup::PageIndex(PageIndexStage {
                    plan_idx,
                    row_group,
                    base_selection,
                    filter_chain,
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
            filter_chain,
            for_batch,
            None,
            false,
        )
    }

    /// Runs [`prune_pages`] (if enabled), reserves static offset/limit when
    /// applicable, chooses `FetchAll` vs `FilterFirst`, and enters the data
    /// fetch stage.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal stage hand-off carrying RG selection, filters, and optional provider"
    )]
    fn apply_page_index_and_start_fetch(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        mut selection: RowSelection,
        filter_chain: Option<FilterChain>,
        for_batch: bool,
        provider: Option<&dyn PageIndexProvider>,
        run_ci_pruning: bool,
    ) -> Result<Option<PollDecode<RowGroupDecoder>>> {
        if run_ci_pruning && let (Some(prov), Some(chain)) = (provider, &filter_chain) {
            match prune_pages(
                &self.metadata,
                prov,
                row_group,
                &chain.plan,
                &chain.skip_filter,
                Some(&selection),
                self.pad_chunks,
            ) {
                PageIndexPruning::Unchanged => {}
                PageIndexPruning::AllExcluded { by_dynamic } => {
                    // Record validated filter pages skipped when the whole RG is pruned.
                    let rg_meta = self.metadata.parquet_metadata().row_group(row_group);
                    let file_size = self.metadata.file_size();
                    for leaf in active_column_index_leaves(chain) {
                        if let (Some(col_meta), Some(oi)) =
                            (rg_meta.get_column(leaf), prov.offset_index(row_group, leaf))
                            && let Ok(range) = chunk_range(col_meta, file_size)
                        {
                            let padded = if self.pad_chunks {
                                pad_range(range, file_size)
                            } else {
                                range
                            };
                            if let Some(validated) =
                                validate_offset_index(&oi, padded, rg_meta.num_rows())
                            {
                                self.metrics.pages_skipped = self
                                    .metrics
                                    .pages_skipped
                                    .saturating_add(validated.pages.len() as u64);
                            }
                        }
                    }
                    self.pop_planned_row_group();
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
            self.metadata.parquet_metadata().row_group(row_group),
            &self.columns,
            self.output_columns,
            self.settings.batch_size,
            self.settings.batch_bytes,
        );

        if filter_chain.is_none() {
            // Static path: reserve global offset & limit in O(1).
            let (sliced, offset_taken, limit_taken) = match self.reserve_static(selection) {
                Ok(reserved) => reserved,
                Err(reason) => {
                    self.pop_planned_row_group();
                    return Ok(Some(self.skipped(row_group, reason)));
                }
            };
            if self.output_columns == 0 {
                self.pop_planned_row_group();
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
                self.metadata.parquet_metadata().row_group(row_group),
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
            self.pop_planned_row_group();
            return Ok(Some(PollDecode::Ready(self.row_group_decoder(
                row_group,
                selection,
                HashMap::new(),
                filter_chain,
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
                self.metadata.parquet_metadata().row_group(row_group),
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
            let rg = RowGroupDecoder::new_incremental(RowGroupInit {
                row_group,
                selection,
                schema: Arc::clone(&self.schema),
                columns: Arc::clone(&self.columns),
                output_columns: self.output_columns,
                chunks: HashMap::new(),
                batch_size: eff_batch,
                batch_bytes: self.settings.batch_bytes,
                window_rows: win_rows,
                options: self.chunk_options.clone(),
                filter_chain,
                offset_remaining: self.offset_left,
                limit_remaining: self.limit_left,
                leaf_page_indexes,
                payload_page_indexes,
                dictionary_pruning: self.settings.pruning.dictionary_pages,
                dict_filter_budget,
            });
            let fetching_leaves = leaves.into_iter().map(FetchingLeaf::new).collect();
            self.head = Some(LoadingRowGroup::FilterFirst(Box::new(FilterFirstStage {
                plan_idx,
                row_group,
                rg_rows,
                rg,
                leaves: fetching_leaves,
                phase: FilterFirstPhase::Idle,
                req_targets: HashMap::new(),
                buffered: 0,
                proj_none_rows: 0,
                proj_none_rg_end: 0,
            })));
            return Ok(Some(PollDecode::NeedIo));
        }

        let win_rows = compute_window_rows(
            self.metadata.parquet_metadata().row_group(row_group),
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
            filter_chain,
            0,
            0,
            leaves,
            eff_batch,
            win_rows,
            |_| IoIntent::Required,
        );
        Ok(Some(PollDecode::NeedIo))
    }

    /// Starts [`LoadingRowGroup::FetchAll`] for `leaves` with per-extent
    /// intents.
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
        filter_chain: Option<FilterChain>,
        offset_taken: usize,
        limit_taken: usize,
        leaves: Vec<plan::LeafFetchPlan>,
        effective_batch_rows: usize,
        window_rows: usize,
        intent_for_extent: impl Fn(usize) -> IoIntent,
    ) {
        let (planned, leaf_skipped_pages) = plan_fetch_all_extents(&leaves, &selection);
        let mut extents = Vec::with_capacity(planned.len());
        for (extent_idx, p) in planned.into_iter().enumerate() {
            let intent = intent_for_extent(extent_idx);
            let id = self.issue_fetch_all_request(
                plan_idx,
                row_group,
                extent_idx,
                p.leaf,
                p.range.clone(),
                p.kind,
                intent,
            );
            extents.push(FetchExtent {
                leaf: p.leaf,
                range: p.range,
                kind: p.kind,
                io: IoState::InFlight { id, intent },
            });
        }
        let missing = extents.len();
        self.head = Some(LoadingRowGroup::FetchAll(FetchAllStage {
            plan_idx,
            row_group,
            selection,
            dynamic,
            filter_chain,
            offset_taken,
            limit_taken,
            leaves,
            leaf_skipped_pages,
            extents,
            missing,
            buffered: 0,
            effective_batch_rows,
            window_rows,
        }));
    }

    /// Runs row-group statistics pruning for `planned`: returns `Ok(None)` when
    /// no filters run (unfiltered, `!apply_filters`, or statically proven
    /// `AllMatched`), `Ok(Some(FilterChain))` when residual filtering is
    /// needed, or `Err(SkipReason)` when the row group is pruned.
    fn prune_rg_filters(
        &self,
        planned: &PlannedRowGroup,
    ) -> std::result::Result<Option<FilterChain>, SkipReason> {
        if !planned.apply_filters {
            return Ok(None);
        }
        let Some(plan) = &self.filter_plan else {
            return Ok(None);
        };
        if plan.is_statically_false() {
            return Err(SkipReason::StatsPruned);
        }
        let parquet = self.metadata.parquet_metadata();
        let rg_meta = parquet.row_group(planned.row_group);
        let schema_descr = parquet.file_metadata().schema_descr();
        if !self.settings.pruning.row_group_stats {
            return Ok(Some(FilterChain::new(
                Arc::clone(plan),
                vec![false; plan.filters().len()],
                Arc::clone(&self.filter_bindings),
                rg_meta,
                schema_descr,
                &self.adaptive,
            )));
        }
        let pruned = prune_row_group(
            parquet.file_metadata(),
            rg_meta,
            plan,
            StatisticsTrustPolicy::SpecCompliant,
        );
        match pruned.outcome {
            RowGroupStatsOutcome::Excluded => Err(SkipReason::StatsPruned),
            RowGroupStatsOutcome::DynamicExcluded => Err(SkipReason::DynamicFilterPruned),
            RowGroupStatsOutcome::AllMatched => Ok(None),
            RowGroupStatsOutcome::Partial => Ok(Some(FilterChain::new(
                Arc::clone(plan),
                pruned.matched_filters,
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
        chunks: HashMap<usize, row_group::LeafChunk>,
        filter_chain: Option<FilterChain>,
        effective_batch_rows: usize,
        window_rows: usize,
        leaf_page_indexes: Vec<crate::metadata::validate::ValidatedOffsetIndex>,
        payload_page_indexes: Vec<(usize, crate::metadata::validate::ValidatedOffsetIndex)>,
    ) -> RowGroupDecoder {
        let batch_size = match self.output_columns == 0 {
            true => usize::MAX,
            false => effective_batch_rows,
        };
        let (offset_remaining, limit_remaining) = if filter_chain.is_some() {
            (self.offset_left, self.limit_left)
        } else {
            (0, None)
        };
        let dict_filter_budget = usize::try_from(self.settings.prefetch_bytes / 4)
            .unwrap_or(MAX_DICT_FILTER_BUDGET_BYTES)
            .min(MAX_DICT_FILTER_BUDGET_BYTES);
        RowGroupDecoder::new(RowGroupInit {
            row_group,
            selection,
            schema: Arc::clone(&self.schema),
            columns: Arc::clone(&self.columns),
            output_columns: self.output_columns,
            chunks,
            batch_size,
            batch_bytes: self.settings.batch_bytes,
            window_rows,
            options: self.chunk_options.clone(),
            filter_chain,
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
            .row_groups()
            .get(row_group)
            .map(|rg| rg.num_rows())
            .ok_or_else(|| {
                ParquetError::general_fmt(format_args!("The file has no row group {row_group}"))
            })?;
        usize::try_from(rows).map_err(|_| {
            ParquetError::general_fmt(format_args!("Row group {row_group} has {rows} rows"))
        })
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

    /// Test helper: reserves the front planned row group and issues its chunk
    /// extents with [`IoIntent::Prefetch`] for indices in `prefetch_extents`
    /// and [`IoIntent::Required`] for the remaining extents.
    #[cfg(test)]
    fn start_head_with_prefetch(&mut self, prefetch_extents: &[usize]) -> Result<()> {
        let planned = self
            .plan
            .front()
            .cloned()
            .ok_or_else(|| ParquetError::general("empty plan"))?;
        let rg_rows = self.row_count(planned.row_group)?;
        let base_sel = planned
            .selection
            .unwrap_or_else(|| RowSelection::all(rg_rows));
        let (sliced, offset_taken, limit_taken) =
            self.reserve_static(base_sel).map_err(|reason| {
                ParquetError::general_fmt(format_args!("row group skipped: {reason:?}"))
            })?;
        let leaves = prepare_leaf_plans(
            &self.metadata,
            planned.row_group,
            &self.columns,
            self.output_columns,
            false,
            self.pad_chunks,
            None,
        )?;
        self.start_fetch_all(
            planned.plan_idx,
            planned.row_group,
            sliced,
            false,
            None,
            offset_taken,
            limit_taken,
            leaves,
            self.settings.batch_size,
            self.settings.batch_size,
            |s| {
                if prefetch_extents.contains(&s) {
                    IoIntent::Prefetch
                } else {
                    IoIntent::Required
                }
            },
        );
        Ok(())
    }
}

/// Selects validated `OffsetIndex`es of output-only payload leaves (falling
/// back to any output leaf when all outputs are also filter columns) for
/// [`RowGroupReport::pages_survival_ratio`].
fn payload_page_indexes_of(
    leaves: &[plan::LeafFetchPlan],
) -> Vec<(usize, crate::metadata::validate::ValidatedOffsetIndex)> {
    let output_only: Vec<_> = leaves
        .iter()
        .filter(|l| l.usage.is_output_only())
        .filter_map(|l| l.validated_oi.clone().map(|oi| (l.leaf, oi)))
        .collect();
    if !output_only.is_empty() {
        return output_only;
    }
    leaves
        .iter()
        .filter(|l| l.usage.has_output())
        .filter_map(|l| l.validated_oi.clone().map(|oi| (l.leaf, oi)))
        .collect()
}

/// The error of an answer to a request the decoder did not make or no
/// longer awaits.
fn unknown_request(id: RequestId) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "I/O request {id:?} does not await an answer from the decoder"
    ))
}

#[cfg(test)]
mod tests;
