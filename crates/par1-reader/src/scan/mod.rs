//! Pull-driven Parquet scan state machine ([`ParquetScan`]), configuration
//! ([`ScanOptions`]), polling outcomes ([`ScanPoll`]), and metrics
//! ([`ScanMetrics`], [`MemoryUsage`], [`SkipReason`]).
//!
//! [`ParquetScan`] coordinates row-group plans, pruning stages (statistics,
//! bloom filters, page indexes), global `OFFSET`/`LIMIT`, late-materialization
//! fetch policies, and logical byte-range [`IoRequest`]s without owning a
//! storage handle or async runtime. Polling returns [`ScanPoll`]. Attach a
//! storage driver via
//! [`ParquetScan::into_reader`](crate::ParquetScan::into_reader) or
//! [`ParquetScan::into_async_reader`](crate::ParquetScan::into_async_reader),
//! or drive the [`IoRequest`] protocol directly.
//!
//! # Streaming and parallel scans
//!
//! - Call [`ParquetScan::poll_batch`] to decode on the current thread, or
//!   [`ParquetScan::poll_batch_into`] to reuse batch buffers. With
//!   [`FetchPolicy::FilterFirst`](crate::FetchPolicy::FilterFirst) or
//!   [`FetchPolicy::Adaptive`](crate::FetchPolicy::Adaptive), the scan can skip
//!   requests for payload pages ruled out by filters.
//! - To decode row groups in parallel across threads or async tasks, clone the
//!   [`PreparedMetadata`] and create independent [`ParquetScan`]s with disjoint
//!   [`ScanOptions::with_row_groups`] or [`ScanOptions::with_row_group_specs`]
//!   plans.
//!
//! # Driving I/O
//!
//! 1. Poll [`ParquetScan::poll_batch`] (or [`ParquetScan::poll_batch_into`]).
//! 2. When [`ScanPoll::NeedIo`] is returned, drain pending requests with
//!    [`ParquetScan::drain_requests`] and dispatch them through
//!    [`IoScheduler`](crate::IoScheduler) or a custom storage driver.
//! 3. Deliver answers back by [`RequestId`] via [`ParquetScan::complete`],
//!    [`ParquetScan::decline`], or [`ParquetScan::fail`].

mod adaptive;
mod advance;
mod builder;
mod fetch;
mod input;
mod metrics;
mod plan;
mod prefetch;
mod pruning;
mod ranges;
mod requests;
mod row_group;
mod state;

use std::collections::HashMap;
use std::io;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_ir::IrBatch;
use par1_ir::buffer::BufPool;
use par1_ir::schema::IrSchema;

use adaptive::AdaptiveFeedback;
pub use builder::ScanOptions;
use builder::{BuiltScan, build_scan};
pub use metrics::{MemoryUsage, ScanMetrics, SkipReason};
use requests::{ReqKey, RequestTracker};
use row_group::{FetchPhase, ScanPhase};
pub(crate) use state::ExecSettings;
use state::ScanPlan;

use crate::decode::{BoundColumn, FilterBinding, OutputPlan};
use crate::filter::compile::FilterPlan;
use crate::io::{IoHints, IoIntent, IoRequest, RequestId, Requester};
use crate::metadata::PreparedMetadata;
use crate::page::PagePool;
use crate::value::ChunkOptions;

/// Returns `IoIntent::Required` for bloom requests belonging to `front_rg` and
/// `IoIntent::Prefetch` for lookahead bloom requests belonging to later row groups.
#[inline]
pub(super) fn bloom_request_intent(front_rg: usize, req: &IoRequest) -> IoIntent {
    if req.row_group == u32::try_from(front_rg).ok() {
        IoIntent::Required
    } else {
        IoIntent::Prefetch
    }
}

/// The outcome of one CPU-only step of a [`ParquetScan`].
#[derive(Debug)]
pub enum ScanPoll<T> {
    /// The next native batch.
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
    /// The scan waits for required requests from
    /// [`ParquetScan::drain_requests`].
    NeedIo,
    /// The scan is complete.
    Finished,
}

/// Pull-driven file-level Parquet scan state machine: coordinates row-group
/// plans, pruning stages (statistics, bloom filters, page indexes),
/// late-materialization fetch policies, `OFFSET` and `LIMIT`, and logical
/// byte-range requests.
///
/// Construct one via [`ParquetScan::try_new`]. It emits [`IoRequest`]s through
/// [`Self::drain_requests`] and receives answers by [`RequestId`] through
/// [`Self::complete`], [`Self::decline`], and [`Self::fail`]. Drive it
/// directly via [`Self::poll_batch`] / [`Self::poll_batch_into`] (decoding
/// [`IrBatch`]es in place, including
/// [`FetchPolicy::FilterFirst`](crate::FetchPolicy::FilterFirst) late
/// materialization), or hand I/O execution to a built-in driver with
/// [`Self::into_reader`] or [`Self::into_async_reader`]. To scan row groups in
/// parallel across threads or tasks, create independent [`ParquetScan`]s from
/// the same cloned [`PreparedMetadata`] with disjoint
/// [`ScanOptions::with_row_groups`] or [`ScanOptions::with_row_group_specs`]
/// plans. The plan can change mid-scan through [`Self::skip_row_group`],
/// [`Self::set_row_group_filter_enabled`], and [`Self::tighten_limit`] without
/// rebuilding the scan.
///
/// # Example
///
/// ```no_run
/// # fn example(
/// #     source: Box<dyn par1_reader::ReadAt>,
/// #     metadata: par1_reader::PreparedMetadata,
/// # ) -> par1_reader::Result<()> {
/// use par1_reader::{ParquetScan, ScanOptions, ScanPoll};
///
/// let mut scan = ParquetScan::try_new(metadata, ScanOptions::new())?;
/// let mut requests = Vec::new();
/// loop {
///     match scan.poll_batch()? {
///         ScanPoll::Ready(batch) => {
///             let _rows = batch.num_rows();
///         }
///         ScanPoll::RowGroupSkipped { .. } => {}
///         ScanPoll::NeedIo => {
///             scan.drain_requests(&mut requests);
///             for req in requests.drain(..) {
///                 match source.read_at(req.range) {
///                     Ok(bytes) => scan.complete(req.id, bytes)?,
///                     Err(err) => scan.fail(req.id, err),
///                 }
///             }
///         }
///         ScanPoll::Finished => break,
///     }
/// }
/// # Ok(())
/// # }
/// # let _ = example;
/// ```
#[derive(Debug)]
pub struct ParquetScan {
    metadata: PreparedMetadata,
    output_plan: OutputPlan,
    exec: ExecSettings,
    /// Storage hints used when `exec.io_hints` is `None`.
    default_io_hints: IoHints,
    /// Runtime survival feedback for
    /// [`FetchPolicy::Adaptive`](crate::FetchPolicy::Adaptive).
    adaptive: AdaptiveFeedback,
    /// Unified column table: `0..output_plan.physical_columns()` are output
    /// columns; the remainder are filter-only columns.
    columns: Arc<[BoundColumn]>,
    filter_plan: Option<Arc<FilterPlan>>,
    filter_bindings: Arc<[FilterBinding]>,
    chunk_options: ChunkOptions,
    /// Whether chunk ranges get the PARQUET-816 padding.
    pad_chunks: bool,
    /// Planned row-group queue, caller-skip flags, and global `OFFSET`/`LIMIT`.
    plan: ScanPlan,
    /// Active row-group lifecycle state (mutually exclusive across pruning,
    /// loading, streaming, and terminal failure).
    active: ScanPhase,
    /// Queued, drained in-flight, and abandoned byte-range requests.
    tracker: RequestTracker<ReqKey>,
    /// Cumulative counters of finished row groups and skips.
    metrics: ScanMetrics,
    /// Cached whole-SBBF bloom filters prefetched for upcoming row groups so
    /// remote scans probe consecutive row groups in batched rounds.
    bloom_cache: HashMap<(usize, usize), par1_format::bloom_filter::Sbbf>,
    /// Reusable payload and validity buffer pool retained across row groups
    /// for [`Self::poll_batch_into`].
    pool: BufPool,
    #[cfg(test)]
    total_bitmap_verifications: usize,
}

impl ParquetScan {
    /// Builds a pull-driven [`ParquetScan`] for `metadata`
    /// ([`PreparedMetadata`]) with `options` ([`ScanOptions`]).
    ///
    /// Fails with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// when `options` does not fit the file: a [`Projection`](crate::Projection)
    /// column or [`RowGroupSpec`](crate::RowGroupSpec) row group that does not
    /// exist, a [`RowSelection`](crate::RowSelection) whose length disagrees
    /// with its row group, an invalid [`Filter`](crate::Filter) target or
    /// scalar, or a zero [`ScanOptions::with_batch_size`],
    /// [`ScanOptions::with_batch_bytes`], or [`ScanOptions::with_window_bytes`].
    ///
    /// Returns
    /// [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI),
    /// naming it, for unimplemented features: a projected or filter column with
    /// definition or repetition levels deeper than 255, or
    /// [`ScanOptions::with_virtual_columns`].
    pub fn try_new(metadata: PreparedMetadata, options: ScanOptions) -> Result<Self> {
        let BuiltScan {
            metadata,
            output_plan,
            exec,
            columns,
            filter_plan,
            filter_bindings,
            plan,
        } = build_scan(metadata, options)?;

        let writer = metadata.parquet_metadata().file_metadata().writer_version();
        let active_leaves: usize = columns.iter().map(|c| c.leaves.len().max(1)).sum();
        let chunk_options = ChunkOptions {
            verify_checksums: exec.verify_checksums,
            utf8: metadata.schema_options().utf8_mode(),
            max_row_bytes: exec.max_row_bytes,
            v2_always_compressed: writer.marks_compressed_v2_pages_uncompressed(),
            page_pool: Some(PagePool::for_columns(active_leaves)),
            ..ChunkOptions::default()
        };
        let pad_chunks = writer.omits_dictionary_header_from_chunk_size();

        Ok(Self {
            metadata,
            output_plan,
            exec,
            default_io_hints: IoHints::LOCAL,
            adaptive: AdaptiveFeedback::default(),
            columns,
            filter_plan,
            filter_bindings,
            chunk_options,
            pad_chunks,
            plan,
            active: ScanPhase::Idle,
            tracker: RequestTracker::new(),
            metrics: ScanMetrics::default(),
            bloom_cache: HashMap::new(),
            pool: BufPool::new(),
            #[cfg(test)]
            total_bitmap_verifications: 0,
        })
    }

    /// Supplies source storage hints used by
    /// [`FetchPolicy::Adaptive`](crate::FetchPolicy::Adaptive) when
    /// [`ScanOptions::with_io_hints`] was not explicitly configured.
    pub(crate) fn set_default_io_hints(&mut self, hints: IoHints) {
        self.default_io_hints = hints;
    }

    /// Effective storage hints for this scan.
    pub(super) fn effective_io_hints(&self) -> IoHints {
        self.exec.io_hints.unwrap_or(self.default_io_hints)
    }

    /// The scalar execution settings this scan was built with.
    #[inline]
    pub(crate) fn settings(&self) -> ExecSettings {
        self.exec
    }

    /// Whether any active request has already been drained externally and has
    /// not yet been answered.
    #[inline]
    pub(crate) fn has_external_in_flight_requests(&self) -> bool {
        self.tracker.has_external_in_flight()
    }

    /// The schema of the batches returned by [`Self::poll_batch`].
    pub fn schema(&self) -> &Arc<IrSchema> {
        self.output_plan.schema()
    }

    /// The metadata of the file.
    pub fn metadata(&self) -> &PreparedMetadata {
        &self.metadata
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        self.tracker.drain(out);
    }

    /// Answers request `id` with its bytes.
    ///
    /// Fails if `data` is not as long as the request's range, or if `id` is
    /// not a request awaiting an answer. Bytes for a request the scan no
    /// longer needs (its row group was skipped or cut by the limit, or the
    /// scan failed) are dropped.
    ///
    /// Such an abandoned request needs no answer: a driver may answer it
    /// (with [`Self::complete`], [`Self::decline`] or [`Self::fail`], each
    /// accepted and dropped), cancel its read, or forget it. Until it is
    /// answered, [`MemoryUsage::in_flight_request_bytes`] counts it; once a
    /// poll returns [`ScanPoll::Finished`], the scan forgets every abandoned
    /// request, and an answer to one is then an unknown id.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        if self.tracker.take_abandoned(id) {
            return Ok(());
        }
        let Some(&entry) = self.tracker.get(id) else {
            return Err(unknown_request(id));
        };
        if data.len() as u64 != entry.len {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "I/O request {id:?} of {} bytes answered with {} bytes",
                entry.len,
                data.len()
            )));
        }
        self.tracker.complete(id);
        match entry.key {
            ReqKey::Bloom { plan_idx } => {
                if let ScanPhase::Bloom(stage) = &mut self.active
                    && stage.plan_idx == plan_idx
                {
                    let front_rg = stage.row_group;
                    stage.loader.complete(id, data)?;
                    let mut reqs = Vec::new();
                    stage.loader.drain_requests(&mut reqs);
                    self.tracker.push_forwarded_with_intent(
                        ReqKey::Bloom { plan_idx },
                        reqs,
                        |req| bloom_request_intent(front_rg, req),
                    );
                }
            }
            ReqKey::PageIndex { plan_idx } => {
                if let ScanPhase::PageIndex(stage) = &mut self.active
                    && stage.plan_idx == plan_idx
                {
                    stage.loader.complete(id, data)?;
                    let mut reqs = Vec::new();
                    stage.loader.drain_requests(&mut reqs);
                    self.tracker
                        .push_forwarded(ReqKey::PageIndex { plan_idx }, reqs);
                }
            }
            ReqKey::Leaf { plan_idx, slot } => {
                if let ScanPhase::Reading(active) = &mut self.active
                    && active.plan_idx == plan_idx
                {
                    active.input.complete(slot, id, data);
                }
            }
        }
        Ok(())
    }

    /// Declines prefetch `id`; the scan does not immediately re-issue it as a
    /// prefetch, and instead asks for its range once as [`IoIntent::Required`]
    /// if it comes to need it. Fails if `id` is required (which also fails the
    /// scan: the next poll returns the error) or not a request awaiting an
    /// answer.
    pub fn decline(&mut self, id: RequestId) -> Result<()> {
        if self.tracker.take_abandoned(id) {
            return Ok(());
        }
        let Some(entry) = self.tracker.complete(id) else {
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

    /// Reports that request `id` failed. A failed prefetch counts as declined;
    /// a failed optional pruning request (bloom filter or page index) is
    /// omitted leniently; a failed required data request fails the scan, and
    /// the next poll returns the error as
    /// [`ParquetErrorKind::Io`](par1_format::errors::ParquetErrorKind::Io).
    ///
    /// Unlike [`Self::complete`] and [`Self::decline`], an `id` not awaiting
    /// an answer is ignored, not an error.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        if self.tracker.take_abandoned(id) {
            return;
        }
        let Some(entry) = self.tracker.complete(id) else {
            return;
        };
        match entry.key {
            ReqKey::Bloom { plan_idx } => {
                if let ScanPhase::Bloom(stage) = &mut self.active
                    && stage.plan_idx == plan_idx
                {
                    stage.loader.fail(id, error);
                }
            }
            ReqKey::PageIndex { plan_idx } => {
                if let ScanPhase::PageIndex(stage) = &mut self.active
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

    /// Returns uniquely owned allocations in `batch` to this scan's pool
    /// immediately unless the scan has already failed.
    pub(crate) fn recycle_batch(&mut self, batch: IrBatch) {
        if !matches!(self.active, ScanPhase::Failed(_)) {
            self.pool.recycle_batch(batch);
        }
    }

    pub(crate) fn clear_pool(&mut self) {
        self.pool.clear();
    }

    /// The next row group index in the plan not yet started or reported, if
    /// any; it may still turn out to be skipped (by the offset or the limit).
    pub fn next_row_group(&self) -> Option<usize> {
        self.plan.peek_row_group_index()
    }

    /// Whether no row group is partly decoded, so that a plan change applies
    /// from the next row group on: [`Self::poll_batch`] has not returned some,
    /// but not all, of the batches of a row group.
    pub fn is_at_row_group_boundary(&self) -> bool {
        match &self.active {
            ScanPhase::Reading(active) if active.has_live_decoder() => {
                !active.plan_popped
                    || active
                        .decoder
                        .is_done_with(active.effective_budget(self.plan.budget))
            }
            ScanPhase::Reading(active) => !active.plan_popped,
            ScanPhase::Idle
            | ScanPhase::Bloom(_)
            | ScanPhase::PageIndex(_)
            | ScanPhase::Failed(_) => true,
        }
    }

    /// Skips `row_group` if it is still to come (every time the plan has
    /// it, without another reason to skip it already): its requests are
    /// dropped, its buffered bytes released, and it is reported as
    /// [`SkipReason::CallerSkipped`]. Its rows no longer count for the
    /// offset and the limit, which go on to the next row groups. Returns
    /// whether it was skipped. Constant time.
    ///
    /// The rest of a row group [`Self::poll_batch`] has already started
    /// decoding is not affected.
    pub fn skip_row_group(&mut self, row_group: usize) -> bool {
        let (changed, cancel_plan_idx) = self.plan.mark_caller_skipped(row_group);
        if let Some(plan_idx) = cancel_plan_idx {
            self.cancel_unemitted_plan_front(plan_idx);
        }
        changed
    }

    /// Turns the row filters on or off for upcoming unstarted occurrences of
    /// `row_group` in the plan. Leaves any in-progress row group in
    /// [`Self::poll_batch`] untouched. Returns whether at least one upcoming
    /// occurrence changed.
    pub fn set_row_group_filter_enabled(&mut self, row_group: usize, enabled: bool) -> bool {
        if self.filter_plan.is_none() {
            return false;
        }
        let (changed, cancel_plan_idx) = self.plan.set_filter_enabled(row_group, enabled);
        if let Some(plan_idx) = cancel_plan_idx {
            self.cancel_unemitted_plan_front(plan_idx);
        }
        changed
    }

    /// Limits the remaining rows still to be returned by this scan to at most
    /// `remaining_rows`; an existing limit never grows.
    ///
    /// Applies to the active row group decoded via [`Self::poll_batch`] and to
    /// upcoming row groups in the plan.
    pub fn tighten_limit(&mut self, remaining_rows: usize) {
        let mut budget = remaining_rows;
        match &mut self.active {
            ScanPhase::Reading(active) => match &mut active.phase {
                FetchPhase::Resident {
                    static_budget: None,
                    ..
                } => {
                    active
                        .decoder
                        .tighten(remaining_rows, &mut self.plan.budget);
                    return;
                }
                FetchPhase::Resident {
                    static_budget: Some(static_budget),
                    ..
                } => {
                    let keep = active.decoder.rows_left_with(*static_budget).min(budget);
                    active.decoder.tighten(keep, static_budget);
                    budget -= keep;
                }
                FetchPhase::OnDemand => {
                    active
                        .decoder
                        .tighten(remaining_rows, &mut self.plan.budget);
                    if self.plan.budget.limit == Some(0)
                        && active.decoder.ready_rows() == 0
                        && !active.plan_popped
                    {
                        self.abandon_head_limit_reached();
                    }
                    return;
                }
                FetchPhase::LoadingFiltered => {
                    if budget == 0 {
                        self.abandon_head_limit_reached();
                    }
                }
                FetchPhase::LoadingStatic {
                    limit_taken,
                    pending_selection,
                    ..
                } => {
                    let keep = (*limit_taken).min(budget);
                    if keep < *limit_taken {
                        let sliced = pending_selection.slice_selected(0, keep);
                        active.decoder.replace_unstarted_selection(&sliced);
                        *pending_selection = sliced;
                        *limit_taken = keep;
                    }
                    budget -= keep;
                    if keep == 0 {
                        self.abandon_head_limit_reached();
                    }
                }
            },
            ScanPhase::Bloom(_) | ScanPhase::PageIndex(_) if budget == 0 => {
                self.abandon_head_limit_reached();
            }
            ScanPhase::Bloom(_)
            | ScanPhase::PageIndex(_)
            | ScanPhase::Idle
            | ScanPhase::Failed(_) => {}
        }
        self.plan.budget.limit = Some(
            self.plan
                .budget
                .limit
                .map_or(budget, |limit| limit.min(budget)),
        );
    }

    /// The memory the scan holds now: the decode state is an estimate, of a
    /// batch of the row group [`Self::poll_batch`] decodes.
    pub fn memory_usage(&self) -> MemoryUsage {
        let buffered_compressed_bytes = match &self.active {
            ScanPhase::Reading(active) => {
                let decoder_bytes = if active.has_live_decoder() {
                    active
                        .decoder
                        .buffered_bytes_with(active.effective_budget(self.plan.budget))
                } else {
                    0
                };
                active.input.buffered_bytes().saturating_add(decoder_bytes)
            }
            ScanPhase::Idle
            | ScanPhase::Bloom(_)
            | ScanPhase::PageIndex(_)
            | ScanPhase::Failed(_) => 0,
        };
        let decode_state_bytes = match &self.active {
            ScanPhase::Reading(active)
                if active.has_live_decoder()
                    && !active
                        .decoder
                        .is_done_with(active.effective_budget(self.plan.budget)) =>
            {
                active.decoder.estimated_decode_state_bytes() as u64
            }
            _ => 0,
        };
        MemoryUsage {
            buffered_compressed_bytes,
            in_flight_request_bytes: self.tracker.in_flight_bytes(),
            decode_state_bytes,
        }
    }

    /// The counters of the scan so far, including the active row group and
    /// skips.
    pub fn metrics(&self) -> ScanMetrics {
        let mut metrics = self.metrics;
        if let Some(decoder) = self.active.active_decoder() {
            metrics.add(&decoder.metrics());
        }
        metrics
    }

    /// Drops an active unemitted stage matching `plan_idx`, restoring any
    /// reserved offset/limit deductions and abandoning its requests.
    fn cancel_unemitted_plan_front(&mut self, plan_idx: usize) {
        if !self.active.is_unemitted_plan_entry(plan_idx) {
            return;
        }
        let prev = std::mem::replace(&mut self.active, ScanPhase::Idle);
        if let ScanPhase::Reading(active) = &prev {
            match &active.phase {
                FetchPhase::LoadingStatic {
                    offset_taken,
                    limit_taken,
                    ..
                } => {
                    self.plan.budget.offset += *offset_taken;
                    if let Some(limit) = &mut self.plan.budget.limit {
                        *limit = limit.saturating_add(*limit_taken);
                    }
                }
                FetchPhase::Resident {
                    static_budget: Some(_),
                    ..
                } => {
                    debug_assert!(
                        active.plan_popped,
                        "static resident row group has already been popped from the plan"
                    );
                }
                FetchPhase::LoadingFiltered
                | FetchPhase::OnDemand
                | FetchPhase::Resident {
                    static_budget: None,
                    ..
                } => {
                    self.plan.budget.offset += active.decoder.offset_consumed();
                    if let Some(limit) = &mut self.plan.budget.limit {
                        *limit = limit.saturating_add(active.decoder.ready_rows());
                    }
                }
            }
        }
        self.abandon_plan_requests(plan_idx);
    }

    /// Abandons the active loading stage (if any) and marks the front planned
    /// row group as [`SkipReason::LimitReached`].
    fn abandon_head_limit_reached(&mut self) {
        let prev = std::mem::replace(&mut self.active, ScanPhase::Idle);
        if let Some(plan_idx) = prev.plan_idx() {
            self.abandon_plan_requests(plan_idx);
            self.plan.mark_front_limit_reached();
        }
    }

    /// Fails if the scan failed: the error first, then a generic one.
    pub(super) fn check_failed(&mut self) -> Result<()> {
        if let ScanPhase::Failed(error) = &mut self.active {
            return Err(error
                .take()
                .unwrap_or_else(|| ParquetError::general("The scan failed already")));
        }
        Ok(())
    }

    /// Ends the scan with the error of `result`, if it is one.
    pub(super) fn guard<T>(&mut self, result: Result<T>) -> Result<T> {
        result.map_err(|e| {
            self.set_error(e);
            self.check_failed().unwrap_err()
        })
    }

    /// Ends the scan with `error` (unless it ended already): the next poll
    /// returns it. The answers to requests in flight are dropped.
    fn set_error(&mut self, error: ParquetError) {
        if matches!(self.active, ScanPhase::Failed(_)) {
            return;
        }
        self.active = ScanPhase::Failed(Some(error));
        self.bloom_cache.clear();
        self.tracker.abandon_all();
    }

    /// Marks the leaf slot (or prefetched lookahead bloom entry) owned by a
    /// declined or failed prefetch so the front row group can request it as
    /// [`IoIntent::Required`] if reached.
    fn mark_prefetch_declined(&mut self, key: ReqKey, id: RequestId) {
        match key {
            ReqKey::Leaf { plan_idx, slot } => {
                if let ScanPhase::Reading(active) = &mut self.active
                    && active.plan_idx == plan_idx
                {
                    active.input.mark_prefetch_declined(slot, id);
                }
            }
            ReqKey::Bloom { plan_idx } => {
                if let ScanPhase::Bloom(stage) = &mut self.active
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
    pub(super) fn abandon_plan_requests(&mut self, plan_idx: usize) {
        self.tracker.abandon_where(|key| key.plan_idx() == plan_idx);
    }

    /// The number of rows of `row_group`, per the footer.
    pub(super) fn row_count(&self, row_group: usize) -> Result<usize> {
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
}

impl Requester for ParquetScan {
    fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        ParquetScan::drain_requests(self, out);
    }

    fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        ParquetScan::complete(self, id, data)
    }

    fn decline(&mut self, id: RequestId) -> Result<()> {
        ParquetScan::decline(self, id)
    }

    fn fail(&mut self, id: RequestId, error: io::Error) {
        ParquetScan::fail(self, id, error);
    }

    fn buffered_bytes(&self) -> u64 {
        self.memory_usage().buffered_compressed_bytes
    }
}

/// The error of an answer to a request the scan did not make or no longer
/// awaits.
fn unknown_request(id: RequestId) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "I/O request {id:?} does not await an answer from the scan"
    ))
}

#[cfg(test)]
mod tests;
