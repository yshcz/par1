//! Decode Parquet batches with caller-managed I/O.
//!
//! [`FileDecoder`] uses [`ReadOptions`] to plan row groups, apply pruning,
//! track the global offset and limit, and request byte ranges. Polling returns
//! [`PollDecode`]. Inspect [`SkipReason`] for skipped row groups and
//! [`MemoryUsage`], [`DecodeMetrics`], and [`FilterMetrics`] for scan metrics.
//!
//! # Choosing where to decode
//!
//! - Call [`FileDecoder::poll_batch`] to decode on the current thread. Use
//!   [`FileDecoder::poll_batch_into`] to reuse batch buffers. With
//!   [`FetchPolicy::FilterFirst`], the decoder can skip requests for payload
//!   pages ruled out by filters.
//! - Call [`FileDecoder::poll_row_group`] to fetch the required bytes up front
//!   and pass a self-contained [`RowGroupDecoder`] (`Send + 'static`) to a
//!   worker. Return its [`RowGroupReport`] via [`FileDecoder::report_row_group`]
//!   to update metrics and adaptive feedback.
//!
//! # Driving I/O
//!
//! 1. Poll [`FileDecoder::poll_batch`] (or [`FileDecoder::poll_row_group`]).
//! 2. When [`PollDecode::NeedIo`] is returned, drain pending requests with
//!    [`FileDecoder::drain_requests`] and dispatch them through
//!    [`IoScheduler`](crate::IoScheduler) or a custom storage driver.
//! 3. Deliver answers back by [`RequestId`] via [`FileDecoder::complete`],
//!    [`FileDecoder::decline`], or [`FileDecoder::fail`].

mod adaptive;
mod builder;
mod metrics;
mod plan;
mod ranges;
mod row_group;

use std::collections::{HashMap, VecDeque};
use std::io;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_ir::IrBatch;
use par1_ir::buffer::BufPool;
use par1_ir::schema::IrSchema;

use crate::filter::compile::FilterPlan;
use crate::filter::{Filter, FilterOrder};
use crate::io::{IoHints, IoIntent, IoRequest, RequestId};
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
pub use builder::ReadOptions;
pub use metrics::{DecodeMetrics, FilterMetrics, RowGroupReport};
use plan::{
    ActiveRowGroup, ActiveRowGroupDecode, BloomStage, DecodePhase, FetchStrategy, LeafFetchPlan,
    LeafFetchStore, PageIndexStage, ReqKey, RequestLedger, active_column_index_leaves,
    active_rg_leaves, compute_footer_batch_rows, compute_window_rows, prepare_leaf_plans,
    resident_row_range, resolve_fetch_strategy, step_on_demand,
};
pub use row_group::RowGroupDecoder;
pub(crate) use row_group::{BoundColumn, BoundLeaf, ColumnUsage, FilterBinding};
use row_group::{
    FilterRuntime, HandoffStats, Resident, RowBudget, RowGroupInit, RowGroupStep, RowGroupStepper,
};

/// Upper bound (16 MiB) on retained dictionary filter state per column.
/// Charge the evaluation array, any separate decompressed body it keeps for
/// ordinary decoding, and every logical cache entry and packed mask. Input
/// slices, ordinary decoder state, and spare hash table capacity are excluded.
const MAX_DICT_FILTER_BUDGET_BYTES: usize = 16 * 1024 * 1024;

/// Maximum `(row_group, leaf)` bloom-filter targets loaded together in one
/// remote round when prefetching ahead of the front row group.
const MAX_BATCHED_BLOOM_TARGETS: usize = 64;

/// Maximum aggregate compressed bloom-filter bytes batched across upcoming row
/// groups in one remote round (further capped by `ReadSettings::prefetch_bytes`).
const MAX_BATCHED_BLOOM_BYTES: u64 = 4 * 1024 * 1024;

/// Returns `IoIntent::Required` for bloom requests belonging to `front_rg` and
/// `IoIntent::Prefetch` for lookahead bloom requests belonging to later row groups.
#[inline]
fn bloom_request_intent(front_rg: usize, req: &IoRequest) -> IoIntent {
    if req.row_group == u32::try_from(front_rg).ok() {
        IoIntent::Required
    } else {
        IoIntent::Prefetch
    }
}

/// The settings [`ReadOptions`] gathers, read by the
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
    /// It has zero rows, or its [`RowGroupSpec::selection`] selects none.
    Empty,
    /// The caller skipped it via [`FileDecoder::skip_row_group`].
    CallerSkipped,
    /// Its column-chunk statistics ([`PruningOptions::row_group_stats`]) prove
    /// that no row passes the filters.
    StatsPruned,
    /// Its Split Block Bloom Filters ([`PruningOptions::bloom_filters`]) prove
    /// that no row passes the filters.
    BloomPruned,
    /// Its page index ([`PruningOptions::page_index`]) proves that no row
    /// passes the filters.
    PageIndexPruned,
    /// A [`DynamicFilter`](crate::DynamicFilter), at its current snapshot,
    /// rules every row out.
    DynamicFilterPruned,
    /// It was decoded and no row passed the registered [`Filter`]s.
    FilteredOut,
    /// The row limit ([`ReadOptions::with_limit`] or
    /// [`FileDecoder::tighten_limit`]) was reached before it.
    LimitReached,
    /// The row offset ([`ReadOptions::with_offset`]) skips every row of it.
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

/// Internal step result of [`FileDecoder::advance`].
enum AdvanceStep {
    EnteredRowGroup,
    RowGroupSkipped {
        row_group: usize,
        reason: SkipReason,
    },
    NeedIo,
    Finished,
}

fn committed_bytes(
    active: &ActiveRowGroupDecode,
    ledger: &RequestLedger<ReqKey>,
    budget: RowBudget,
) -> u64 {
    ledger
        .total_committed_bytes()
        .saturating_add(active.store.buffered_bytes())
        .saturating_add(
            active
                .stepper
                .buffered_bytes_with(active.effective_budget(budget)),
        )
}

/// File-level read state machine: coordinates row-group plans, pruning stages
/// (statistics, bloom filters, page index), late-materialization fetch
/// policies, `offset` and `limit`, and logical byte-range requests.
///
/// Built by [`FileDecoder::try_new`]. It emits [`IoRequest`]s through
/// [`Self::drain_requests`] and receives answers by [`RequestId`] through
/// [`Self::complete`], [`Self::decline`], and [`Self::fail`]. Drive it either
/// via [`Self::poll_batch`] / [`Self::poll_batch_into`] (decoding [`IrBatch`]es
/// in place, including [`FetchPolicy::FilterFirst`] late materialization) or
/// via [`Self::poll_row_group`] (handing out a self-contained
/// [`RowGroupDecoder`] per row group). Calling [`Self::poll_row_group`] while
/// [`Self::poll_batch`] has partly decoded a row group fetches any remaining
/// needed pages and hands out a decoder for the rest. The plan can change
/// mid-read through [`Self::skip_row_group`],
/// [`Self::set_row_group_filter_enabled`], and [`Self::tighten_limit`] without
/// rebuilding the decoder.
///
/// # Example
///
/// ```no_run
/// # fn example(
/// #     source: Box<dyn par1_reader::ReadAt>,
/// #     metadata: par1_reader::PreparedMetadata,
/// # ) -> par1_reader::Result<()> {
/// use par1_reader::{FileDecoder, PollDecode, ReadOptions};
///
/// let mut decoder = FileDecoder::try_new(metadata, ReadOptions::new())?;
/// let mut requests = Vec::new();
/// loop {
///     match decoder.poll_batch()? {
///         PollDecode::Ready(batch) => {
///             let _rows = batch.num_rows();
///         }
///         PollDecode::RowGroupSkipped { .. } => {}
///         PollDecode::NeedIo => {
///             decoder.drain_requests(&mut requests);
///             for req in requests.drain(..) {
///                 match source.read_at(req.range) {
///                     Ok(bytes) => decoder.complete(req.id, bytes)?,
///                     Err(err) => decoder.fail(req.id, err),
///                 }
///             }
///         }
///         PollDecode::Finished => break,
///     }
/// }
/// # Ok(())
/// # }
/// # let _ = example;
/// ```
///
/// # The plan
///
/// Row groups are processed in plan order
/// ([`ReadOptions::with_row_groups`] or [`ReadOptions::with_row_group_specs`]),
/// producing one [`RowGroupDecoder`] or one stream of batches per surviving
/// row group. For unfiltered or statically proven row groups,
/// [`ReadOptions::with_offset`] and [`ReadOptions::with_limit`] are applied
/// directly from footer counts and selections without I/O; for dynamically
/// filtered row groups, surviving rows are counted after filtering and global
/// offset/limit advance strictly in plan order. Each handed-out
/// [`RowGroupDecoder`] is independent of later plan changes.
///
/// Chunk ranges are computed from page offsets and compressed sizes (never from
/// `file_offset`) and checked against [`PreparedMetadata::file_size`]. For old
/// `parquet-mr` files whose chunk sizes omit the dictionary page header
/// (PARQUET-816), chunk ranges are padded by 100 bytes within the file. When a
/// validated `OffsetIndex` is available and only a subset of pages is needed,
/// only the dictionary prefix (if any) and selected data pages are fetched.
///
/// A read that projects no column ([`Projection::None`]) yields one batch of
/// no columns per surviving row group (decoding only filter-referenced columns
/// when filters are active): [`ReadOptions::with_batch_size`] does not split
/// zero-column batches.
///
/// # Errors
///
/// An error returned by a poll (a corrupt row group, a failed required data
/// request, or a declined required request) ends the read: every later poll
/// fails.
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
    /// Active row-group lifecycle state (mutually exclusive across pruning,
    /// loading, streaming, and terminal failure).
    active: ActiveRowGroup,
    /// Remaining global `OFFSET` and `LIMIT` beyond statically reserved row
    /// groups, threaded explicitly into dynamic row-group operations.
    budget: RowBudget,
    /// Queued, drained in-flight, and abandoned byte-range requests.
    ledger: RequestLedger<ReqKey>,
    /// The counters of finished and reported row group decoders, and of skips.
    metrics: DecodeMetrics,
    /// Cached whole-SBBF bloom filters prefetched for upcoming row groups so
    /// remote reads probe consecutive row groups in batched rounds.
    bloom_cache: HashMap<(usize, usize), par1_format::bloom_filter::Sbbf>,
    /// Reusable payload and validity buffer pool retained across row groups
    /// for [`Self::poll_batch_into`].
    pool: BufPool,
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
            budget: RowBudget {
                offset: settings.offset,
                limit: settings.limit,
            },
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
            active: ActiveRowGroup::Idle,
            ledger: RequestLedger::new(),
            metrics: DecodeMetrics::default(),
            bloom_cache: HashMap::new(),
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
        self.ledger.drain(out);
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
        if self.ledger.take_abandoned(id) {
            return Ok(());
        }
        let Some(&entry) = self.ledger.get(id) else {
            return Err(unknown_request(id));
        };
        if data.len() as u64 != entry.len {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "I/O request {id:?} of {} bytes answered with {} bytes",
                entry.len,
                data.len()
            )));
        }
        self.ledger.complete(id);
        match entry.key {
            ReqKey::Bloom { plan_idx } => {
                if let ActiveRowGroup::Bloom(stage) = &mut self.active
                    && stage.plan_idx == plan_idx
                {
                    let front_rg = stage.row_group;
                    stage.loader.complete(id, data)?;
                    let mut reqs = Vec::new();
                    stage.loader.drain_requests(&mut reqs);
                    self.ledger.push_forwarded_with_intent(
                        ReqKey::Bloom { plan_idx },
                        reqs,
                        |req| bloom_request_intent(front_rg, req),
                    );
                }
            }
            ReqKey::PageIndex { plan_idx } => {
                if let ActiveRowGroup::PageIndex(stage) = &mut self.active
                    && stage.plan_idx == plan_idx
                {
                    stage.loader.complete(id, data)?;
                }
            }
            ReqKey::Leaf { plan_idx, slot } => {
                if let ActiveRowGroup::RowGroup(active) = &mut self.active
                    && active.plan_idx == plan_idx
                {
                    active.store.complete(slot, id, data);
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
        if self.ledger.take_abandoned(id) {
            return Ok(());
        }
        let Some(entry) = self.ledger.complete(id) else {
            return Err(unknown_request(id));
        };
        match entry.intent {
            IoIntent::Prefetch => {
                self.mark_prefetch_declined(entry.key, id);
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
        if self.ledger.take_abandoned(id) {
            return;
        }
        let Some(entry) = self.ledger.complete(id) else {
            return;
        };
        match entry.key {
            ReqKey::Bloom { plan_idx } => {
                if let ActiveRowGroup::Bloom(stage) = &mut self.active
                    && stage.plan_idx == plan_idx
                {
                    stage.loader.fail(id, error);
                }
            }
            ReqKey::PageIndex { plan_idx } => {
                if let ActiveRowGroup::PageIndex(stage) = &mut self.active
                    && stage.plan_idx == plan_idx
                {
                    stage.loader.fail(id, error);
                }
            }
            ReqKey::Leaf { .. } => match entry.intent {
                IoIntent::Prefetch => self.mark_prefetch_declined(entry.key, id),
                IoIntent::Required => self.set_error(ParquetError::io(error)),
            },
        }
    }

    /// Advances the read and returns the next self-contained
    /// [`RowGroupDecoder`], a skipped row group, [`PollDecode::NeedIo`], or
    /// [`PollDecode::Finished`].
    ///
    /// Unlike [`Self::poll_batch`], this method does not use
    /// [`FetchPolicy::FilterFirst`] late materialization: it loads all
    /// remaining needed bytes for the row group so the returned
    /// [`RowGroupDecoder`] is resident and `Send + 'static`. When active row
    /// filters are combined with a global `offset` or `limit`, the remaining
    /// rows of that row group are resolved before handoff so global offset and
    /// limit stay exact in plan order.
    ///
    /// Rows belonging to a handed-out [`RowGroupDecoder`] are already deducted
    /// from the file decoder's remaining row budget; the file decoder does not
    /// count them again and later [`Self::tighten_limit`] calls apply only to
    /// rows not yet handed out.
    ///
    /// When called after [`Self::poll_batch`] has already emitted some batches
    /// from the current row group, this method fetches any remaining pages and
    /// returns a decoder for the rest: its [`RowGroupDecoder::row_range`] and
    /// [`RowGroupDecoder::into_report`] cover only the rows it yields itself,
    /// while the file decoder retains the counters for the batches
    /// [`Self::poll_batch`] emitted.
    pub fn poll_row_group(&mut self) -> Result<PollDecode<RowGroupDecoder>> {
        loop {
            match std::mem::replace(&mut self.active, ActiveRowGroup::Idle) {
                state @ ActiveRowGroup::Failed(_) => {
                    self.active = state;
                    self.check_failed()?;
                }
                ActiveRowGroup::RowGroup(mut active) => {
                    if active.try_promote_resident().is_none() {
                        if matches!(active.phase, DecodePhase::OnDemand { .. }) {
                            let row_range = resident_row_range(&active.stepper, active.rg_rows);
                            let mut projected = committed_bytes(&active, &self.ledger, self.budget);
                            active.store.request_range(
                                &mut self.ledger,
                                active.plan_idx,
                                active.row_group,
                                ColumnUsage::ALL,
                                row_range,
                                IoIntent::Required,
                                self.settings.prefetch_bytes,
                                &mut projected,
                            );
                            if let DecodePhase::OnDemand {
                                handoff_requested, ..
                            } = &mut active.phase
                            {
                                *handoff_requested = true;
                            }
                        }
                        self.active = ActiveRowGroup::RowGroup(active);
                        return Ok(PollDecode::NeedIo);
                    }
                    let DecodePhase::Resident {
                        resident,
                        static_budget,
                        had_batch_poll,
                        from_on_demand,
                    } = &active.phase
                    else {
                        unreachable!("try_promote_resident transitions phase to Resident");
                    };
                    let (resident, static_budget, had_batch_poll, from_on_demand) =
                        (*resident, *static_budget, *had_batch_poll, *from_on_demand);
                    let rg_budget = static_budget.unwrap_or(self.budget);
                    self.abandon_plan_requests(active.plan_idx);
                    if !active.plan_popped {
                        self.pop_planned_row_group();
                    }
                    if had_batch_poll && active.stepper.is_done_with(rg_budget) {
                        self.record_rg_feedback(&active.stepper);
                        self.metrics.add(&active.stepper.metrics());
                        continue;
                    }
                    if had_batch_poll || from_on_demand {
                        let done = active.stepper.hand_off();
                        self.record_handoff_stats(done);
                    }
                    let rg = active
                        .stepper
                        .into_decoder(resident, static_budget.unwrap_or_default());
                    if let Some(poll) = self.finish_poll_row_group_handoff(rg)? {
                        return Ok(poll);
                    }
                }
                state @ (ActiveRowGroup::Idle
                | ActiveRowGroup::Bloom(_)
                | ActiveRowGroup::PageIndex(_)) => {
                    self.active = state;
                    let step = self.advance(false);
                    match self.guard(step)? {
                        AdvanceStep::EnteredRowGroup => {}
                        AdvanceStep::RowGroupSkipped { row_group, reason } => {
                            return Ok(PollDecode::RowGroupSkipped { row_group, reason });
                        }
                        AdvanceStep::NeedIo => return Ok(PollDecode::NeedIo),
                        AdvanceStep::Finished => return Ok(PollDecode::Finished),
                    }
                }
            }
        }
    }

    /// Merges already-completed row-group handoff stats into adaptive feedback
    /// and cumulative file metrics.
    fn record_handoff_stats(&mut self, done: HandoffStats) {
        if let Some(ratio) = done
            .payload_bytes_survival_ratio
            .or(done.pages_survival_ratio)
        {
            self.adaptive.record_survival_ratio(ratio);
        }
        if !done.filter_metrics.is_empty() {
            self.adaptive
                .record_filter_metrics(&done.filter_metrics, &done.filter_input_rows);
        }
        self.metrics.add(&done.metrics);
    }

    /// Records adaptive feedback and cumulative metrics for an exhausted
    /// row-group stepper, yielding its terminal skip reason when a dynamic row
    /// group produced zero rows across its lifetime.
    fn finalize_exhausted_stepper(
        &mut self,
        stepper: &RowGroupStepper,
    ) -> Option<(usize, SkipReason)> {
        let dynamic = stepper.is_dynamic();
        self.record_rg_feedback(stepper);
        self.metrics.add(&stepper.metrics());
        if dynamic && stepper.total_emitted_ever() == 0 {
            let reason = if stepper.total_survivors() > 0 {
                SkipReason::OffsetSkipped
            } else {
                SkipReason::FilteredOut
            };
            return Some((stepper.row_group(), reason));
        }
        None
    }

    /// Finalizes a finished [`ActiveRowGroupDecode`], flushing omitted sparse
    /// page metrics, abandoning leftover prefetches, popping an unemitted plan
    /// entry, and returning any dynamic zero-row skip notification.
    fn finish_active_row_group(
        &mut self,
        mut active: ActiveRowGroupDecode,
    ) -> Option<(usize, SkipReason)> {
        if !active.is_resident() {
            active
                .stepper
                .record_sparse_skipped_pages(active.store.total_omitted_pages());
            self.abandon_plan_requests(active.plan_idx);
        }
        if !active.plan_popped {
            self.pop_planned_row_group();
        }
        self.finalize_exhausted_stepper(&active.stepper)
    }

    /// Resolves remaining rows of a dynamic [`RowGroupDecoder`] against global
    /// `offset`/`limit`, returning `Ok(Some(poll))` to return or `Ok(None)`
    /// when the exhausted row group should be skipped silently.
    fn finish_poll_row_group_handoff(
        &mut self,
        mut rg: RowGroupDecoder,
    ) -> Result<Option<PollDecode<RowGroupDecoder>>> {
        if rg.stepper().is_dynamic() && (self.budget.offset > 0 || self.budget.limit.is_some()) {
            if let Err(e) = rg.resolve_remaining_for_handoff(&mut self.budget) {
                self.metrics.add(&rg.stepper().metrics());
                return self.guard(Err(e));
            }
            if rg.stepper().is_done_with(self.budget) {
                return Ok(self
                    .finalize_exhausted_stepper(rg.stepper())
                    .map(|(row_group, reason)| PollDecode::RowGroupSkipped { row_group, reason }));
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
        if !matches!(self.active, ActiveRowGroup::Failed(_)) {
            self.pool.recycle_batch(batch);
        }
    }

    /// Recycles any uniquely owned allocations held by `*slot` into this
    /// decoder's internal buffer pool (kept warm across row groups) and
    /// advances the read.
    ///
    /// `*slot` is always taken and recycled before polling. On
    /// [`PollDecode::Ready`], the next batch is written into `*slot`. On
    /// [`PollDecode::RowGroupSkipped`] or [`PollDecode::NeedIo`], `*slot` is
    /// left as `None` while the pool stays warm for the next poll. On
    /// [`PollDecode::Finished`] or an error, `*slot` is left as `None` and the
    /// pool is cleared.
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

    fn step_active_batch(
        &mut self,
        mut active: Box<ActiveRowGroupDecode>,
        pooled: bool,
    ) -> Result<Option<PollDecode<IrBatch>>> {
        let prefetch_budget = self.settings.prefetch_bytes;
        let in_memory = self.effective_io_hints().in_memory();
        match &active.phase {
            DecodePhase::LoadingStatic { .. } | DecodePhase::LoadingDynamic => {
                if active.try_promote_resident().is_none() {
                    self.active = ActiveRowGroup::RowGroup(active);
                    return Ok(Some(PollDecode::NeedIo));
                }
                if !active.plan_popped {
                    active.plan_popped = true;
                    self.pop_planned_row_group();
                }
            }
            DecodePhase::OnDemand {
                handoff_requested: true,
                ..
            } => {
                if active.try_promote_resident().is_none() {
                    let row_range = resident_row_range(&active.stepper, active.rg_rows);
                    let mut projected = committed_bytes(&active, &self.ledger, self.budget);
                    active.store.request_range(
                        &mut self.ledger,
                        active.plan_idx,
                        active.row_group,
                        ColumnUsage::ALL,
                        row_range,
                        IoIntent::Required,
                        prefetch_budget,
                        &mut projected,
                    );
                    self.active = ActiveRowGroup::RowGroup(active);
                    return Ok(Some(PollDecode::NeedIo));
                }
                self.abandon_plan_requests(active.plan_idx);
            }
            DecodePhase::OnDemand {
                handoff_requested: false,
                ..
            }
            | DecodePhase::Resident { .. } => {}
        }

        let pool = pooled.then_some(&mut self.pool);
        match &mut active.phase {
            DecodePhase::Resident {
                resident,
                static_budget,
                had_batch_poll,
                ..
            } => {
                *had_batch_poll = true;
                let resident = *resident;
                let budget = static_budget.as_mut().unwrap_or(&mut self.budget);
                match active.stepper.step_resident(resident, budget, pool) {
                    Some(Ok(batch)) => {
                        if !active.plan_popped && batch.num_rows() > 0 {
                            active.plan_popped = true;
                            self.pop_planned_row_group();
                        }
                        self.active = ActiveRowGroup::RowGroup(active);
                        Ok(Some(PollDecode::Ready(batch)))
                    }
                    Some(Err(err)) => {
                        self.metrics.add(&active.stepper.metrics());
                        Err(err)
                    }
                    None => Ok(self
                        .finish_active_row_group(*active)
                        .map(|(row_group, reason)| PollDecode::RowGroupSkipped {
                            row_group,
                            reason,
                        })),
                }
            }
            DecodePhase::OnDemand { had_batch_poll, .. } => {
                *had_batch_poll = true;
                match step_on_demand(
                    &mut active.stepper,
                    &mut active.store,
                    &mut self.budget,
                    pool,
                ) {
                    Ok(RowGroupStep::Batch(batch)) => {
                        if !active.plan_popped && batch.num_rows() > 0 {
                            active.plan_popped = true;
                            self.pop_planned_row_group();
                        }
                        self.active = ActiveRowGroup::RowGroup(active);
                        Ok(Some(PollDecode::Ready(batch)))
                    }
                    Ok(RowGroupStep::NeedLeaves { usage, rows }) => {
                        let mut projected = committed_bytes(&active, &self.ledger, self.budget);
                        let missing = active.store.request_range(
                            &mut self.ledger,
                            active.plan_idx,
                            active.row_group,
                            usage,
                            rows,
                            IoIntent::Required,
                            prefetch_budget,
                            &mut projected,
                        );
                        if usage == ColumnUsage::FILTER
                            && !in_memory
                            && prefetch_budget > 0
                            && let Some(next_range) =
                                active.stepper.peek_next_filter_window_range(self.budget)
                            && !next_range.is_empty()
                        {
                            active.store.request_range(
                                &mut self.ledger,
                                active.plan_idx,
                                active.row_group,
                                ColumnUsage::FILTER,
                                next_range,
                                IoIntent::Prefetch,
                                prefetch_budget,
                                &mut projected,
                            );
                        } else if usage == ColumnUsage::OUTPUT && missing {
                            active.store.prefetch_payload_tail(
                                &active.stepper,
                                &mut self.ledger,
                                active.plan_idx,
                                active.row_group,
                                self.budget,
                                prefetch_budget,
                                &mut projected,
                                in_memory,
                            );
                        }
                        self.active = ActiveRowGroup::RowGroup(active);
                        Ok(Some(PollDecode::NeedIo))
                    }
                    Ok(RowGroupStep::Done) => {
                        Ok(self
                            .finish_active_row_group(*active)
                            .map(|(row_group, reason)| PollDecode::RowGroupSkipped {
                                row_group,
                                reason,
                            }))
                    }
                    Err(err) => {
                        self.metrics.add(&active.stepper.metrics());
                        Err(err)
                    }
                }
            }
            DecodePhase::LoadingStatic { .. } | DecodePhase::LoadingDynamic => {
                unreachable!("loading phases either promote to Resident or return NeedIo above")
            }
        }
    }

    fn poll_batch_inner(&mut self, pooled: bool) -> Result<PollDecode<IrBatch>> {
        loop {
            match std::mem::replace(&mut self.active, ActiveRowGroup::Idle) {
                state @ ActiveRowGroup::Failed(_) => {
                    self.active = state;
                    self.check_failed()?;
                }
                ActiveRowGroup::RowGroup(active) => {
                    let step = self.step_active_batch(active, pooled);
                    if let Some(poll) = self.guard(step)? {
                        return Ok(poll);
                    }
                }
                state @ (ActiveRowGroup::Idle
                | ActiveRowGroup::Bloom(_)
                | ActiveRowGroup::PageIndex(_)) => {
                    self.active = state;
                    let step = self.advance(true);
                    match self.guard(step)? {
                        AdvanceStep::EnteredRowGroup => {}
                        AdvanceStep::RowGroupSkipped { row_group, reason } => {
                            return Ok(PollDecode::RowGroupSkipped { row_group, reason });
                        }
                        AdvanceStep::NeedIo => return Ok(PollDecode::NeedIo),
                        AdvanceStep::Finished => return Ok(PollDecode::Finished),
                    }
                }
            }
        }
    }

    /// Merges the [`RowGroupReport`] produced by
    /// [`RowGroupDecoder::into_report`] for a decoder obtained from
    /// [`Self::poll_row_group`]: its counters join [`Self::metrics`] and its
    /// filter metrics and page survival ratio update [`FilterOrder::Adaptive`]
    /// and [`FetchPolicy::Adaptive`] feedback for subsequent row groups.
    ///
    /// Reporting is optional and strictly advisory; missing, duplicated, or
    /// out-of-order reports are safe and never affect `offset` or `limit`.
    pub fn report_row_group(&mut self, report: RowGroupReport) {
        if let Some(plan) = &self.filter_plan {
            if let Some(ratio) = report
                .payload_bytes_survival_ratio
                .or(report.pages_survival_ratio)
            {
                self.adaptive.record_survival_ratio(ratio);
            }
            if let Some(hit) = report.predicate_hit {
                self.adaptive.record_row_group_hit(hit);
            }
            if report.filter_metrics.len() == plan.filters().len() {
                self.adaptive
                    .record_filter_metrics(&report.filter_metrics, &report.filter_input_rows);
            }
        }
        self.metrics.add(&report.metrics);
    }

    /// Merges a finished [`RowGroupStepper`]'s survival ratio and per-filter
    /// measurements into `self.adaptive`.
    fn record_rg_feedback(&mut self, stepper: &RowGroupStepper) {
        if !stepper.is_dynamic() {
            return;
        }
        if let Some(ratio) = stepper
            .payload_bytes_survival_ratio()
            .or_else(|| stepper.pages_survival_ratio())
        {
            self.adaptive.record_survival_ratio(ratio);
        }
        if let Some(hit) = stepper.complete_predicate_hit_with(self.budget) {
            self.adaptive.record_row_group_hit(hit);
        }
        self.adaptive
            .record_filter_metrics(stepper.filter_metrics(), stepper.filter_input_rows());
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
        match &self.active {
            ActiveRowGroup::RowGroup(active) if active.is_resident() => {
                !active.plan_popped
                    || active
                        .stepper
                        .is_done_with(active.effective_budget(self.budget))
            }
            ActiveRowGroup::RowGroup(active) => !active.plan_popped,
            ActiveRowGroup::Idle
            | ActiveRowGroup::Bloom(_)
            | ActiveRowGroup::PageIndex(_)
            | ActiveRowGroup::Failed(_) => true,
        }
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
        if let Some(plan_idx) = self
            .plan
            .front()
            .filter(|entry| entry.row_group == row_group && entry.skip.is_none())
            .map(|entry| entry.plan_idx)
        {
            self.cancel_unemitted_plan_front(plan_idx);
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
        if let Some(plan_idx) = self
            .plan
            .front()
            .filter(|entry| {
                entry.row_group == row_group
                    && entry.skip.is_none()
                    && entry.apply_filters != enabled
            })
            .map(|entry| entry.plan_idx)
        {
            self.cancel_unemitted_plan_front(plan_idx);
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

    /// Limits the remaining rows still to be returned by this decoder to at
    /// most `remaining_rows`; an existing limit never grows.
    ///
    /// Applies to the active row group decoded via [`Self::poll_batch`] and to
    /// upcoming row groups in the plan. Rows in [`RowGroupDecoder`]s already
    /// handed out by [`Self::poll_row_group`] are already accounted for and are
    /// not affected.
    pub fn tighten_limit(&mut self, remaining_rows: usize) {
        let mut budget = remaining_rows;
        match &mut self.active {
            ActiveRowGroup::RowGroup(active) => match &mut active.phase {
                DecodePhase::Resident {
                    static_budget: None,
                    ..
                } => {
                    active.stepper.tighten(remaining_rows, &mut self.budget);
                    return;
                }
                DecodePhase::Resident {
                    static_budget: Some(static_budget),
                    ..
                } => {
                    let keep = active.stepper.rows_left_with(*static_budget).min(budget);
                    active.stepper.tighten(keep, static_budget);
                    budget -= keep;
                }
                DecodePhase::OnDemand { .. } => {
                    active.stepper.tighten(remaining_rows, &mut self.budget);
                    if self.budget.limit == Some(0)
                        && active.stepper.ready_rows() == 0
                        && !active.plan_popped
                    {
                        self.abandon_head_limit_reached();
                    }
                    return;
                }
                DecodePhase::LoadingDynamic => {
                    if budget == 0 {
                        self.abandon_head_limit_reached();
                    }
                }
                DecodePhase::LoadingStatic {
                    limit_taken,
                    pending_selection,
                    ..
                } => {
                    let keep = (*limit_taken).min(budget);
                    if keep < *limit_taken {
                        let sliced = pending_selection.slice_selected(0, keep);
                        active.stepper.replace_unstarted_selection(&sliced);
                        *pending_selection = sliced;
                        *limit_taken = keep;
                    }
                    budget -= keep;
                    if keep == 0 {
                        self.abandon_head_limit_reached();
                    }
                }
            },
            ActiveRowGroup::Bloom(_) | ActiveRowGroup::PageIndex(_) if budget == 0 => {
                self.abandon_head_limit_reached();
            }
            ActiveRowGroup::Bloom(_)
            | ActiveRowGroup::PageIndex(_)
            | ActiveRowGroup::Idle
            | ActiveRowGroup::Failed(_) => {}
        }
        self.budget.limit = Some(self.budget.limit.map_or(budget, |limit| limit.min(budget)));
    }

    /// The memory the decoder holds now: the decode state is an estimate,
    /// of a batch of the row group [`Self::poll_batch`] decodes.
    pub fn memory_usage(&self) -> MemoryUsage {
        let buffered_compressed_bytes = match &self.active {
            ActiveRowGroup::RowGroup(active) => {
                let stepper_bytes = if active.has_live_stepper() {
                    active
                        .stepper
                        .buffered_bytes_with(active.effective_budget(self.budget))
                } else {
                    0
                };
                active.store.buffered_bytes().saturating_add(stepper_bytes)
            }
            ActiveRowGroup::Idle
            | ActiveRowGroup::Bloom(_)
            | ActiveRowGroup::PageIndex(_)
            | ActiveRowGroup::Failed(_) => 0,
        };
        let decode_state_bytes = match &self.active {
            ActiveRowGroup::RowGroup(active)
                if active.has_live_stepper()
                    && !active
                        .stepper
                        .is_done_with(active.effective_budget(self.budget)) =>
            {
                active.stepper.estimated_decode_state_bytes() as u64
            }
            _ => 0,
        };
        MemoryUsage {
            buffered_compressed_bytes,
            in_flight_request_bytes: self.ledger.in_flight_bytes(),
            decode_state_bytes,
        }
    }

    /// The counters of the read so far: those of the row groups decoded in
    /// place and of the reported row group decoders, and the skips.
    pub fn metrics(&self) -> DecodeMetrics {
        let mut metrics = self.metrics;
        if let Some(stepper) = self.active.active_stepper() {
            metrics.add(&stepper.metrics());
        }
        metrics
    }

    /// Drops an active unemitted stage matching `plan_idx`, restoring any
    /// reserved offset/limit deductions and abandoning its requests.
    fn cancel_unemitted_plan_front(&mut self, plan_idx: usize) {
        if !self.active.is_unemitted_plan_entry(plan_idx) {
            return;
        }
        let prev = std::mem::replace(&mut self.active, ActiveRowGroup::Idle);
        if let ActiveRowGroup::RowGroup(active) = &prev {
            match &active.phase {
                DecodePhase::LoadingStatic {
                    offset_taken,
                    limit_taken,
                    ..
                } => {
                    self.budget.offset += *offset_taken;
                    if let Some(limit) = &mut self.budget.limit {
                        *limit = limit.saturating_add(*limit_taken);
                    }
                }
                DecodePhase::Resident {
                    static_budget: Some(_),
                    ..
                } => {
                    debug_assert!(
                        active.plan_popped,
                        "static resident row group has already been popped from the plan"
                    );
                }
                DecodePhase::LoadingDynamic
                | DecodePhase::OnDemand { .. }
                | DecodePhase::Resident {
                    static_budget: None,
                    ..
                } => {
                    self.budget.offset += active.stepper.offset_consumed();
                    if let Some(limit) = &mut self.budget.limit {
                        *limit = limit.saturating_add(active.stepper.ready_rows());
                    }
                }
            }
        }
        self.abandon_plan_requests(plan_idx);
    }

    /// Abandons the active loading stage (if any) and marks the front planned
    /// row group as [`SkipReason::LimitReached`].
    fn abandon_head_limit_reached(&mut self) {
        let prev = std::mem::replace(&mut self.active, ActiveRowGroup::Idle);
        if let Some(plan_idx) = prev.plan_idx() {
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
        if let ActiveRowGroup::Failed(error) = &mut self.active {
            return Err(error
                .take()
                .unwrap_or_else(|| ParquetError::general("The read failed already")));
        }
        Ok(())
    }

    /// Ends the read with the error of `result`, if it is one.
    fn guard<T>(&mut self, result: Result<T>) -> Result<T> {
        result.map_err(|e| {
            self.set_error(e);
            self.check_failed().unwrap_err()
        })
    }

    /// Ends the read with `error` (unless it ended already): the next poll
    /// returns it. The answers to requests in flight are dropped.
    fn set_error(&mut self, error: ParquetError) {
        if matches!(self.active, ActiveRowGroup::Failed(_)) {
            return;
        }
        self.active = ActiveRowGroup::Failed(Some(error));
        self.bloom_cache.clear();
        self.ledger.abandon_all();
    }

    /// Marks the leaf slot (or prefetched lookahead bloom entry) owned by a
    /// declined or failed prefetch so the front row group can request it as
    /// [`IoIntent::Required`] if reached.
    fn mark_prefetch_declined(&mut self, key: ReqKey, id: RequestId) {
        match key {
            ReqKey::Leaf { plan_idx, slot } => {
                if let ActiveRowGroup::RowGroup(active) = &mut self.active
                    && active.plan_idx == plan_idx
                {
                    active.store.mark_prefetch_declined(slot, id);
                }
            }
            ReqKey::Bloom { plan_idx } => {
                if let ActiveRowGroup::Bloom(stage) = &mut self.active
                    && stage.plan_idx == plan_idx
                {
                    stage.loader.fail(
                        id,
                        io::Error::new(io::ErrorKind::WouldBlock, "bloom prefetch declined"),
                    );
                }
            }
            ReqKey::PageIndex { .. } => {}
        }
    }

    /// Abandons every request owned by `plan_idx`.
    fn abandon_plan_requests(&mut self, plan_idx: usize) {
        self.ledger.abandon_where(|key| key.plan_idx() == plan_idx);
    }

    /// Pops the front planned row group.
    fn pop_planned_row_group(&mut self) -> Option<PlannedRowGroup> {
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

    /// Reports `row_group` as skipped (without decoding any page).
    fn skipped(&mut self, row_group: usize, reason: SkipReason) -> AdvanceStep {
        self.metrics.row_groups_pruned += 1;
        AdvanceStep::RowGroupSkipped { row_group, reason }
    }

    /// Advances the front row group through `Bloom` -> `PageIndex` -> `RowGroup`.
    fn advance(&mut self, for_batch: bool) -> Result<AdvanceStep> {
        match &self.active {
            ActiveRowGroup::Bloom(stage)
                if self
                    .ledger
                    .has_matching(|key| key.plan_idx() == stage.plan_idx) =>
            {
                return Ok(AdvanceStep::NeedIo);
            }
            ActiveRowGroup::PageIndex(stage)
                if self
                    .ledger
                    .has_matching(|key| key.plan_idx() == stage.plan_idx) =>
            {
                return Ok(AdvanceStep::NeedIo);
            }
            _ => {}
        }
        match std::mem::replace(&mut self.active, ActiveRowGroup::Idle) {
            ActiveRowGroup::Bloom(stage) => {
                let BloomStage {
                    plan_idx,
                    row_group,
                    base_selection,
                    filters,
                    for_batch: stage_for_batch,
                    mut loader,
                } = stage;
                let loaded = loader.poll_filters()?.unwrap_or_default();
                let mut by_leaf = HashMap::new();
                for ((rg, leaf), sbbf) in loaded {
                    if rg == row_group {
                        by_leaf.insert(leaf, sbbf);
                    } else {
                        self.bloom_cache.insert((rg, leaf), sbbf);
                    }
                }
                self.take_cached_blooms_for_rg(row_group, &mut by_leaf);
                return self.finish_bloom_probe(
                    (plan_idx, row_group),
                    base_selection,
                    filters,
                    for_batch && stage_for_batch,
                    &by_leaf,
                );
            }
            ActiveRowGroup::PageIndex(stage) => {
                let PageIndexStage {
                    plan_idx,
                    row_group,
                    base_selection,
                    filters,
                    for_batch: stage_for_batch,
                    loader,
                    run_ci_pruning,
                } = stage;
                let loaded_pi = loader.finish_lenient();
                return self.apply_page_index_and_start_fetch(
                    plan_idx,
                    row_group,
                    base_selection,
                    filters,
                    for_batch && stage_for_batch,
                    Some(&loaded_pi),
                    run_ci_pruning,
                );
            }
            ActiveRowGroup::RowGroup(active) => {
                self.active = ActiveRowGroup::RowGroup(active);
                return Ok(AdvanceStep::EnteredRowGroup);
            }
            ActiveRowGroup::Failed(err) => {
                self.active = ActiveRowGroup::Failed(err);
                self.check_failed()?;
            }
            ActiveRowGroup::Idle => {}
        }

        let Some(planned) = self.plan.front().cloned() else {
            self.bloom_cache.clear();
            self.ledger.clear_abandoned();
            return Ok(AdvanceStep::Finished);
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
        if self.budget.limit == Some(0) {
            self.pop_planned_row_group();
            return Ok(self.skipped(row_group, SkipReason::LimitReached));
        }

        if let Some(plan) = &self.filter_plan {
            self.adaptive.sync_dynamic_generations(plan);
        }

        // Row-group statistics pruning (0 I/O).
        let mut filters = match self.prune_rg_filters(&planned) {
            Ok(filters) => filters,
            Err(reason) => {
                self.pop_planned_row_group();
                return Ok(self.skipped(row_group, reason));
            }
        };

        let base_selection = planned
            .selection
            .unwrap_or_else(|| RowSelection::all(rg_rows));

        // Whole-SBBF bloom filter pruning (when enabled and eligible).
        if self.settings.pruning.bloom_filters
            && let Some(rt) = &filters
        {
            let parquet = self.metadata.parquet_metadata();
            let rg_meta = parquet.row_group(row_group);
            let bloom_leaves = bloom_probe_targets(
                parquet.file_metadata(),
                rg_meta,
                &rt.chain.plan,
                &rt.chain.skip_filter,
                StatisticsTrustPolicy::SpecCompliant,
            );
            if !bloom_leaves.is_empty() {
                let mut targets: Vec<(usize, usize)> = bloom_leaves
                    .into_iter()
                    .filter(|leaf| !self.bloom_cache.contains_key(&(row_group, *leaf)))
                    .map(|leaf| (row_group, leaf))
                    .collect();
                if targets.is_empty() {
                    let filters = filters.take().expect("bloom targets come from filters");
                    let mut by_leaf = HashMap::new();
                    self.take_cached_blooms_for_rg(row_group, &mut by_leaf);
                    return self.finish_bloom_probe(
                        (planned.plan_idx, row_group),
                        base_selection,
                        filters,
                        for_batch,
                        &by_leaf,
                    );
                }
                self.append_future_bloom_targets(row_group, &rt.chain.plan, &mut targets);
                let mut loader = BloomFilterLoader::new(&self.metadata, &targets)?;
                let mut reqs = Vec::new();
                loader.drain_requests(&mut reqs);
                if !reqs.is_empty() {
                    let filters = filters.take().expect("bloom targets come from filters");
                    self.ledger.push_forwarded_with_intent(
                        ReqKey::Bloom {
                            plan_idx: planned.plan_idx,
                        },
                        reqs,
                        |req| bloom_request_intent(row_group, req),
                    );
                    self.active = ActiveRowGroup::Bloom(BloomStage {
                        plan_idx: planned.plan_idx,
                        row_group,
                        base_selection,
                        filters,
                        for_batch,
                        loader,
                    });
                    return Ok(AdvanceStep::NeedIo);
                }
            }
        }

        self.enter_page_index_or_fetch(
            planned.plan_idx,
            row_group,
            base_selection,
            filters,
            for_batch,
        )
    }

    /// Moves any previously prefetched bloom filters for `row_group` out of
    /// `self.bloom_cache` into `by_leaf` without overwriting freshly read ones.
    fn take_cached_blooms_for_rg(
        &mut self,
        row_group: usize,
        by_leaf: &mut HashMap<usize, par1_format::bloom_filter::Sbbf>,
    ) {
        if self.bloom_cache.is_empty() {
            return;
        }
        let cached_leaves: Vec<usize> = self
            .bloom_cache
            .keys()
            .filter_map(|&(rg, leaf)| (rg == row_group).then_some(leaf))
            .collect();
        for leaf in cached_leaves {
            if let Some(sbbf) = self.bloom_cache.remove(&(row_group, leaf)) {
                by_leaf.entry(leaf).or_insert(sbbf);
            }
        }
    }

    /// Appends single-round (`bloom_filter_length > 0`) bloom targets from
    /// upcoming stats-surviving row groups when reading remotely without an
    /// active row limit, bounded by target count and prefetch memory budget.
    fn append_future_bloom_targets(
        &self,
        front_rg: usize,
        plan: &FilterPlan,
        targets: &mut Vec<(usize, usize)>,
    ) {
        let hints = self.effective_io_hints();
        let target_limit = hints.concurrency().min(MAX_BATCHED_BLOOM_TARGETS);
        if hints.in_memory()
            || target_limit <= 1
            || self.budget.limit.is_some()
            || self.settings.prefetch_bytes == 0
            || plan.is_statically_false()
        {
            return;
        }
        let parquet = self.metadata.parquet_metadata();
        let file_meta = parquet.file_metadata();
        let bloom_budget = self.settings.prefetch_bytes.min(MAX_BATCHED_BLOOM_BYTES);
        let mut est_bytes: u64 = targets
            .iter()
            .filter_map(|&(rg, leaf)| {
                parquet
                    .row_group(rg)
                    .get_column(leaf)?
                    .bloom_filter_length()
            })
            .filter_map(|len| u64::try_from(len).ok())
            .fold(0, u64::saturating_add);
        let no_skips = vec![false; plan.filters().len()];
        for future in self.plan.iter().skip(1) {
            if targets.len() >= target_limit {
                break;
            }
            let rg = future.row_group;
            if rg == front_rg
                || !future.apply_filters
                || self.skip_of(future).is_some()
                || future
                    .selection
                    .as_ref()
                    .is_some_and(RowSelection::selects_none)
            {
                continue;
            }
            let Some(rg_meta) = parquet.row_groups().get(rg) else {
                continue;
            };
            if rg_meta.num_rows() <= 0 {
                continue;
            }
            let matched_storage;
            let skip_filter: &[bool] = if self.settings.pruning.row_group_stats {
                let pruned = prune_row_group(
                    file_meta,
                    rg_meta,
                    plan,
                    StatisticsTrustPolicy::SpecCompliant,
                );
                if pruned.outcome != RowGroupStatsOutcome::Partial {
                    continue;
                }
                matched_storage = pruned.matched_filters;
                &matched_storage
            } else {
                &no_skips
            };
            let leaves = bloom_probe_targets(
                file_meta,
                rg_meta,
                plan,
                skip_filter,
                StatisticsTrustPolicy::SpecCompliant,
            );
            for leaf in leaves {
                if self.bloom_cache.contains_key(&(rg, leaf)) || targets.contains(&(rg, leaf)) {
                    continue;
                }
                // Only batch future bloom filters with an explicit length so
                // two-round legacy probes cannot delay advancing `front_rg`.
                let Some(len) = rg_meta
                    .get_column(leaf)
                    .and_then(|c| c.bloom_filter_length())
                    .and_then(|l| u64::try_from(l).ok())
                    .filter(|&l| l > 0)
                else {
                    continue;
                };
                if targets.len() >= target_limit || est_bytes.saturating_add(len) > bloom_budget {
                    return;
                }
                est_bytes = est_bytes.saturating_add(len);
                targets.push((rg, leaf));
            }
        }
    }

    /// Evaluates loaded bloom filters for `row_group`, pruning it or entering
    /// page-index pruning and data fetch.
    fn finish_bloom_probe(
        &mut self,
        (plan_idx, row_group): (usize, usize),
        base_selection: RowSelection,
        filters: FilterRuntime,
        for_batch: bool,
        by_leaf: &HashMap<usize, par1_format::bloom_filter::Sbbf>,
    ) -> Result<AdvanceStep> {
        let parquet = self.metadata.parquet_metadata();
        let rg_meta = parquet.row_group(row_group);
        match probe_bloom(
            parquet.file_metadata(),
            rg_meta,
            &filters.chain.plan,
            &filters.chain.skip_filter,
            by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        ) {
            BloomPruningResult::Excluded => {
                self.pop_planned_row_group();
                Ok(self.skipped(row_group, SkipReason::BloomPruned))
            }
            BloomPruningResult::DynamicExcluded => {
                self.pop_planned_row_group();
                Ok(self.skipped(row_group, SkipReason::DynamicFilterPruned))
            }
            BloomPruningResult::Keep => self.enter_page_index_or_fetch(
                plan_idx,
                row_group,
                base_selection,
                Some(filters),
                for_batch,
            ),
        }
    }

    /// Uses attached `PreparedMetadata::page_index()` (0 I/O), or lazily runs
    /// `PageIndexLoader` when beneficial, then transitions into data fetch.
    fn enter_page_index_or_fetch(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        base_selection: RowSelection,
        filters: Option<FilterRuntime>,
        for_batch: bool,
    ) -> Result<AdvanceStep> {
        let run_ci_pruning = self.settings.pruning.page_index && filters.is_some();

        // Fast path: PreparedMetadata already carries a PageIndexProvider -> 0 I/O.
        if let Some(attached) = self.metadata.page_index().cloned() {
            return self.apply_page_index_and_start_fetch(
                plan_idx,
                row_group,
                base_selection,
                filters,
                for_batch,
                Some(attached.as_ref()),
                run_ci_pruning,
            );
        }

        // Decide whether lazy PageIndexLoader I/O is worthwhile.
        let dynamic = filters.is_some();
        let all_leaves = active_rg_leaves(&self.columns, self.output_columns, dynamic);
        let ci_leaves = if run_ci_pruning {
            filters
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

        if need_oi {
            let mut loader =
                PageIndexLoader::for_rg_leaves(&self.metadata, row_group, &ci_leaves, &all_leaves);
            if loader.has_pending() {
                let mut reqs = Vec::new();
                loader.drain_requests(&mut reqs);
                if !reqs.is_empty() {
                    self.ledger
                        .push_forwarded(ReqKey::PageIndex { plan_idx }, reqs);
                    self.active = ActiveRowGroup::PageIndex(PageIndexStage {
                        plan_idx,
                        row_group,
                        base_selection,
                        filters,
                        for_batch,
                        loader,
                        run_ci_pruning,
                    });
                    return Ok(AdvanceStep::NeedIo);
                }
            }
        }

        self.apply_page_index_and_start_fetch(
            plan_idx,
            row_group,
            base_selection,
            filters,
            for_batch,
            None,
            false,
        )
    }

    /// Runs [`prune_pages`] (if enabled), reserves static offset/limit when
    /// applicable, chooses [`FetchStrategy::RowGroup`] vs
    /// [`FetchStrategy::FilterFirst`], and enters the row-group stage.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal stage hand-off carrying RG selection, filters, and optional provider"
    )]
    fn apply_page_index_and_start_fetch(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        mut selection: RowSelection,
        mut filters: Option<FilterRuntime>,
        for_batch: bool,
        provider: Option<&dyn PageIndexProvider>,
        run_ci_pruning: bool,
    ) -> Result<AdvanceStep> {
        let (prevalidated_offset_indexes, partial_selection) =
            if run_ci_pruning && let (Some(prov), Some(rt)) = (provider, &filters) {
                let pruned = prune_pages(
                    &self.metadata,
                    prov,
                    row_group,
                    &rt.chain.plan,
                    &rt.chain.skip_filter,
                    Some(&selection),
                    self.pad_chunks,
                );
                match pruned.outcome {
                    PageIndexPruning::Unchanged => {}
                    PageIndexPruning::AllExcluded { by_dynamic } => {
                        self.metrics.pages_skipped = self
                            .metrics
                            .pages_skipped
                            .saturating_add(pruned.validated_page_count());
                        self.pop_planned_row_group();
                        let reason = if by_dynamic {
                            SkipReason::DynamicFilterPruned
                        } else {
                            SkipReason::PageIndexPruned
                        };
                        return Ok(self.skipped(row_group, reason));
                    }
                    PageIndexPruning::Selection {
                        selection: pruned_sel,
                        ..
                    } => {
                        selection = pruned_sel;
                        if pruned
                            .partial_selection
                            .as_ref()
                            .is_some_and(RowSelection::selects_none)
                        {
                            filters = None;
                        }
                    }
                }
                (pruned.validated_offset_indexes, pruned.partial_selection)
            } else {
                (Vec::new(), None)
            };

        let eff_batch = compute_footer_batch_rows(
            self.metadata.parquet_metadata().row_group(row_group),
            &self.columns,
            self.output_columns,
            self.settings.batch_size,
            self.settings.batch_bytes,
        );

        let dynamic = filters.is_some();
        let (selection, offset_taken, limit_taken) = if dynamic {
            (selection, 0, 0)
        } else {
            // Static path: reserve global offset & limit in O(1).
            match self.reserve_static(selection) {
                Ok(reserved) => reserved,
                Err(reason) => {
                    self.pop_planned_row_group();
                    return Ok(self.skipped(row_group, reason));
                }
            }
        };

        let active_cols = if dynamic {
            &self.columns[..]
        } else {
            &self.columns[..self.output_columns]
        };
        let no_leaves = if dynamic {
            !active_cols.iter().any(|c| !c.leaves.is_empty())
        } else {
            self.output_columns == 0
        };
        let rg_rows = self.row_count(row_group)?;
        if no_leaves {
            self.pop_planned_row_group();
            let stepper = RowGroupStepper::new(self.build_row_group_init(
                row_group,
                selection,
                filters,
                eff_batch,
                eff_batch,
                Vec::new(),
                Vec::new(),
            ));
            self.active = ActiveRowGroup::RowGroup(Box::new(ActiveRowGroupDecode::from_resident(
                plan_idx,
                row_group,
                rg_rows,
                stepper,
                Resident::no_leaves(),
            )));
            return Ok(AdvanceStep::EnteredRowGroup);
        }

        let leaves = prepare_leaf_plans(
            &self.metadata,
            row_group,
            &self.columns,
            self.output_columns,
            dynamic,
            self.pad_chunks,
            provider,
            prevalidated_offset_indexes,
        )?;
        let strategy = resolve_fetch_strategy(
            self.settings.fetch_policy,
            for_batch,
            dynamic,
            self.effective_io_hints(),
            &leaves,
            &selection,
            partial_selection.as_ref(),
            &self.adaptive,
        );
        let win_rows = compute_window_rows(
            self.metadata.parquet_metadata().row_group(row_group),
            &self.columns,
            self.output_columns,
            strategy == FetchStrategy::FilterFirst,
            self.settings.window_bytes,
            eff_batch,
        );
        let leaf_page_indexes: Vec<_> = leaves
            .iter()
            .filter_map(|l| l.validated_oi.clone())
            .collect();
        let payload_page_indexes = payload_page_indexes_of(leaves.iter());
        let mut store = LeafFetchStore::for_strategy(strategy, leaves, &selection);
        let phase = match strategy {
            FetchStrategy::RowGroup if !dynamic => DecodePhase::LoadingStatic {
                offset_taken,
                limit_taken,
                pending_selection: selection.clone(),
            },
            FetchStrategy::RowGroup => DecodePhase::LoadingDynamic,
            FetchStrategy::FilterFirst => DecodePhase::OnDemand {
                handoff_requested: false,
                had_batch_poll: false,
            },
        };
        let stepper = RowGroupStepper::new(self.build_row_group_init(
            row_group,
            selection,
            filters,
            eff_batch,
            win_rows,
            leaf_page_indexes,
            payload_page_indexes,
        ));
        let missing = if matches!(
            phase,
            DecodePhase::LoadingStatic { .. } | DecodePhase::LoadingDynamic
        ) {
            let mut projected = self.ledger.total_committed_bytes();
            store.request_range(
                &mut self.ledger,
                plan_idx,
                row_group,
                ColumnUsage::ALL,
                0..rg_rows,
                IoIntent::Required,
                u64::MAX,
                &mut projected,
            )
        } else {
            false
        };
        self.active = ActiveRowGroup::RowGroup(Box::new(ActiveRowGroupDecode {
            plan_idx,
            row_group,
            rg_rows,
            plan_popped: false,
            phase,
            stepper,
            store,
        }));
        Ok(if missing {
            AdvanceStep::NeedIo
        } else {
            AdvanceStep::EnteredRowGroup
        })
    }

    /// Runs row-group statistics pruning for `planned`: returns `Ok(None)` when
    /// no filters run (unfiltered, `!apply_filters`, or statically proven
    /// `AllMatched`), `Ok(Some(FilterRuntime))` when residual filtering is
    /// needed, or `Err(SkipReason)` when the row group is pruned.
    fn prune_rg_filters(
        &self,
        planned: &PlannedRowGroup,
    ) -> std::result::Result<Option<FilterRuntime>, SkipReason> {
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
            return Ok(Some(FilterRuntime::new(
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
            RowGroupStatsOutcome::Partial => Ok(Some(FilterRuntime::new(
                Arc::clone(plan),
                pruned.matched_filters,
                Arc::clone(&self.filter_bindings),
                rg_meta,
                schema_descr,
                &self.adaptive,
            ))),
        }
    }

    /// Assembles a [`RowGroupInit`] for [`RowGroupStepper::new`].
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper assembling resolved row-group initialization inputs"
    )]
    fn build_row_group_init(
        &self,
        row_group: usize,
        selection: RowSelection,
        filters: Option<FilterRuntime>,
        effective_batch_rows: usize,
        window_rows: usize,
        leaf_page_indexes: Vec<crate::metadata::validate::ValidatedOffsetIndex>,
        payload_page_indexes: Vec<(usize, crate::metadata::validate::ValidatedOffsetIndex)>,
    ) -> RowGroupInit {
        let batch_size = if self.output_columns == 0 {
            usize::MAX
        } else {
            effective_batch_rows
        };
        let dict_filter_budget = usize::try_from(self.settings.prefetch_bytes / 4)
            .unwrap_or(MAX_DICT_FILTER_BUDGET_BYTES)
            .min(MAX_DICT_FILTER_BUDGET_BYTES);
        RowGroupInit {
            row_group,
            selection,
            schema: Arc::clone(&self.schema),
            columns: Arc::clone(&self.columns),
            output_columns: self.output_columns,
            batch_size,
            batch_bytes: self.settings.batch_bytes,
            window_rows,
            options: self.chunk_options.clone(),
            filters,
            leaf_page_indexes,
            payload_page_indexes,
            dictionary_pruning: self.settings.pruning.dictionary_pages,
            dict_filter_budget,
        }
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
        if self.budget.limit == Some(0) {
            return Err(SkipReason::LimitReached);
        }
        let taken = self.budget.offset.min(available);
        self.budget.offset -= taken;
        if taken == available {
            return Err(SkipReason::OffsetSkipped);
        }
        let len = match &mut self.budget.limit {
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
}

/// Selects validated `OffsetIndex`es of output-only payload leaves (falling
/// back to any output leaf when all outputs are also filter columns) for
/// [`RowGroupReport::pages_survival_ratio`].
fn payload_page_indexes_of<'a>(
    leaves: impl Iterator<Item = &'a LeafFetchPlan> + Clone,
) -> Vec<(usize, crate::metadata::validate::ValidatedOffsetIndex)> {
    let output_only: Vec<_> = leaves
        .clone()
        .filter(|l| l.usage.is_output_only())
        .filter_map(|l| l.validated_oi.clone().map(|oi| (l.leaf, oi)))
        .collect();
    if !output_only.is_empty() {
        return output_only;
    }
    leaves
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
