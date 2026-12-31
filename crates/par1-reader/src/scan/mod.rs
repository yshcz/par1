//! Reads a Parquet file one batch at a time through [`ParquetScan`].
//!
//! A scan uses file metadata and filters to decide which bytes to request.
//! It holds no storage handle. Attach a reader with [`ParquetScan::into_reader`]
//! or [`ParquetScan::into_async_reader`], or handle the requests yourself.
//!
//! # Streaming and parallel reads
//!
//! - Call [`ParquetScan::poll_batch`] to decode on the current thread, or
//!   [`ParquetScan::poll_batch_into`] to reuse batch buffers. With
//!   [`FetchPolicy::FilterFirst`](crate::FetchPolicy::FilterFirst) or
//!   [`FetchPolicy::Adaptive`](crate::FetchPolicy::Adaptive), the reader can
//!   skip requests for payload pages ruled out by filters.
//! - To decode row groups in parallel across threads or async tasks, clone the
//!   [`ParquetFile`] (sharing its footer, schema mapping, and attached page
//!   indexes) and create independent [`ParquetScan`]s with disjoint
//!   [`ScanOptions::with_rows`] plans.
//!
//! # Driving I/O
//!
//! 1. Poll [`ParquetScan::poll_batch`] (or [`ParquetScan::poll_batch_into`]).
//! 2. When [`ScanPoll::NeedIo`] is returned, drain pending requests with
//!    [`ParquetScan::drain_requests`] and dispatch them through
//!    [`IoScheduler`](crate::IoScheduler) or a custom storage driver.
//! 3. Deliver answers back by [`RequestId`] via [`ParquetScan::complete`],
//!    [`ParquetScan::decline`], or [`ParquetScan::fail`].

mod advance;
mod builder;
mod fetch;
mod input;
mod metrics;
mod page_index;
mod plan;
mod prefetch;
mod pruning;
mod ranges;
mod requests;
mod row_group;
mod state;
mod strategy;

use std::collections::HashMap;
use std::io;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_ir::IrBatch;
use par1_ir::buffer::BufPool;
use par1_ir::schema::IrSchema;

pub use crate::adaptive::AdaptiveFeedback;
pub use builder::ScanOptions;
use builder::{BuiltScan, build_scan};
pub use metrics::{MemoryUsage, ScanMetrics, SkipReason};
use page_index::LazyPageIndexCache;
use requests::{ReqKey, RequestTracker};
use row_group::{FetchPhase, ScanPhase};
pub(crate) use state::ExecSettings;
use state::ScanPlan;

use crate::decode::{BoundColumn, FilterBinding, OutputPlan};
use crate::file::footer::{
    RowGroupChunkCache, checked_row_group_index_i64, checked_row_number_max_bound,
};
use crate::file::{PageIndexProvider, ParquetFile};
use crate::filter::compile::ScanFilterPlan;
use crate::io::{IoHints, IoIntent, IoRequest, RequestId, Requester};
use crate::page::PagePool;
use crate::selection::RowSelection;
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
    /// The reader waits for required requests from
    /// [`ParquetScan::drain_requests`].
    NeedIo,
    /// The read is complete.
    Finished,
}

impl ParquetFile {
    /// Creates an independent [`ParquetScan`] without reading from storage.
    /// The scan shares this file's footer, schema mapping, and page indexes.
    ///
    /// Attach a source with [`ParquetScan::into_reader`] or
    /// [`ParquetScan::into_async_reader`]. To handle I/O yourself, call
    /// [`ParquetScan::poll_batch`].
    ///
    /// # Errors
    ///
    /// The scan returns [`InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// for invalid options, including
    ///
    /// - An unknown column, row group, or row index, or a mask of the wrong length.
    /// - A virtual column with the wrong type.
    /// - An invalid filter target or comparison value.
    /// - A zero batch size, batch byte limit, or window byte limit.
    ///
    /// Unsupported features, such as definition or repetition levels above
    /// 255 in a selected or filtered column, return
    /// [`NYI`](par1_format::errors::ParquetErrorKind::NYI).
    pub fn scan(&self, options: ScanOptions) -> Result<ParquetScan> {
        ParquetScan::try_new(self.clone(), options)
    }
}

/// A scan that requests bytes as it needs them and returns [`IrBatch`] values.
///
/// Create a scan with [`ParquetFile::scan`]. Use [`Self::planned_row_range`]
/// before polling to inspect which file rows the plan covers.
///
/// - For synchronous or asynchronous I/O, attach a source with
///   [`Self::into_reader`] or [`Self::into_async_reader`].
/// - For a custom I/O loop, call [`Self::poll_batch`] or [`Self::poll_batch_into`].
///   When the scan needs bytes, call [`Self::drain_requests`] and answer
///   each request by ID with [`Self::complete`], [`Self::decline`], or [`Self::fail`].
///
/// During a scan, [`Self::skip_row_group`] and [`Self::set_row_group_filter_enabled`]
/// change the groups still in the plan. [`Self::tighten_limit`] can also
/// reduce the rows left to return from the current group.
///
/// # Example
///
/// ```no_run
/// # fn example(
/// #     source: Box<dyn par1_reader::ReadAt>,
/// #     file: par1_reader::ParquetFile,
/// # ) -> par1_reader::Result<()> {
/// use par1_reader::{ScanOptions, ScanPoll};
///
/// let mut scan = file.scan(ScanOptions::new())?;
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
///
/// # How the scan counts rows
///
/// Groups contribute rows in the order set by [`ScanOptions::with_rows`].
/// The offset and limit apply across groups. If the scan can tell which
/// rows qualify from the footer and selection alone, it can apply both
/// without fetching data. Otherwise it counts rows as they pass the
/// remaining filters.
///
/// For a count, use [`Columns::None`](crate::Columns::None) without virtual
/// columns. Each surviving group produces one zero-column batch, regardless
/// of batch size. If you add virtual columns, the usual row and byte limits
/// apply. Either way, filters may still require reading file columns.
///
/// # How the scan locates pages
///
/// The scan computes chunk ranges from page offsets and compressed sizes
/// and checks them against [`ParquetFile::file_size`]. A validated `OffsetIndex`
/// lets the scan fetch just the selected pages and any dictionary prefix.
///
/// Some older `parquet-mr` files omit the dictionary page header from the
/// chunk size (PARQUET-816). For these files the scan adds up to 100 bytes
/// to the requested range without going past the end of the file.
///
/// # Errors
///
/// A polling error ends the scan. For example, if a required data request
/// fails or is declined, subsequent polls also fail.
#[derive(Debug)]
pub struct ParquetScan {
    file: ParquetFile,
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
    filter_plan: Option<Arc<ScanFilterPlan>>,
    filter_bindings: Arc<[FilterBinding]>,
    /// Fallback 0-based file row offsets `0..=max_planned_rg` populated ONLY
    /// when virtual row-number filters are active AND whole-file caching on
    /// `ParquetFooter::row_index_offsets()` fails (e.g. corrupt unplanned
    /// trailing row group); empty on all normal paths.
    filter_row_offsets: Box<[i64]>,
    chunk_options: ChunkOptions,
    /// Whether chunk ranges get the PARQUET-816 padding.
    pad_chunks: bool,
    /// Planned row-group queue, caller-skip flags, and global `OFFSET`/`LIMIT`.
    plan: ScanPlan,
    /// Active row-group lifecycle state (mutually exclusive across pruning,
    /// loading, streaming, and terminal failure).
    active: ScanPhase,
    /// Pre-`VirtualDynamic` selection for the active front row group while in
    /// `Bloom` or `PageIndex` pruning stages (populated only when a dynamic
    /// virtual filter narrowed the row group), so page-index pruning can
    /// distinguish [`SkipReason::DynamicFilterPruned`] from
    /// [`SkipReason::PageIndexPruned`].
    active_static_selection: Option<RowSelection>,
    /// Queued, drained in-flight, and abandoned byte-range requests.
    tracker: RequestTracker<ReqKey>,
    /// Cumulative counters of finished row groups and skips.
    metrics: ScanMetrics,
    /// Cached whole-SBBF bloom filters prefetched for upcoming row groups so
    /// remote reads probe consecutive row groups in batched rounds.
    bloom_cache: HashMap<usize, HashMap<usize, par1_format::bloom_filter::Sbbf>>,
    /// Per-reader lazily loaded page indexes and settled attempt markers
    /// grouped by physical row group, complementing `file.page_index()`.
    lazy_page_index: LazyPageIndexCache,
    /// Reusable payload and validity buffer pool retained across row groups
    /// for [`Self::poll_batch_into`].
    pool: BufPool,
    /// Per-row-group cache of lazily decoded column chunks, populated during
    /// pruning and setup for the active front row group and cleared once setup
    /// finishes or the row group is skipped/aborted. Always empty in
    /// [`FooterMode::Eager`](crate::FooterMode::Eager).
    rg_chunks: RowGroupChunkCache,
    /// Test-only counters for bloom lookahead, lazy page-index location scans,
    /// and eager bitmap verification.
    #[cfg(test)]
    last_bloom_lookahead_inspected: usize,
    #[cfg(test)]
    total_bloom_lookahead_inspected: usize,
    #[cfg(test)]
    total_page_index_location_scans: usize,
    #[cfg(test)]
    total_bitmap_verifications: usize,
}

impl ParquetScan {
    /// Builds a pull-driven [`ParquetScan`] by moving `file` and `options`.
    pub(crate) fn try_new(file: ParquetFile, options: ScanOptions) -> Result<Self> {
        let BuiltScan {
            file,
            output_plan,
            exec,
            adaptive_feedback: mut adaptive,
            columns,
            filter_plan,
            filter_bindings,
            filter_row_offsets,
            plan,
        } = build_scan(file, options)?;

        adaptive.prepare_for_plan(filter_plan.as_deref());

        let writer = file.footer().properties().writer_version();
        let active_leaves: usize = columns.iter().map(|c| c.leaves.len().max(1)).sum();
        let chunk_options = ChunkOptions {
            verify_checksums: exec.verify_checksums,
            utf8: file.schema_options().utf8_mode(),
            max_row_bytes: exec.max_row_bytes,
            v2_always_compressed: writer.marks_compressed_v2_pages_uncompressed(),
            page_pool: Some(PagePool::for_columns(active_leaves)),
            ..ChunkOptions::default()
        };
        let pad_chunks = writer.omits_dictionary_header_from_chunk_size();

        Ok(Self {
            file,
            output_plan,
            exec,
            default_io_hints: IoHints::LOCAL,
            adaptive,
            columns,
            filter_plan,
            filter_bindings,
            filter_row_offsets,
            chunk_options,
            pad_chunks,
            plan,
            active: ScanPhase::Idle,
            active_static_selection: None,
            tracker: RequestTracker::new(),
            metrics: ScanMetrics::default(),
            bloom_cache: HashMap::new(),
            lazy_page_index: LazyPageIndexCache::default(),
            pool: BufPool::new(),
            rg_chunks: RowGroupChunkCache::new(),
            #[cfg(test)]
            last_bloom_lookahead_inspected: 0,
            #[cfg(test)]
            total_bloom_lookahead_inspected: 0,
            #[cfg(test)]
            total_page_index_location_scans: 0,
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

    /// Effective storage hints for this read.
    pub(super) fn effective_io_hints(&self) -> IoHints {
        self.exec.io_hints.unwrap_or(self.default_io_hints)
    }

    /// The scalar execution settings this reader was built with.
    #[inline]
    pub(crate) fn exec_settings(&self) -> ExecSettings {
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

    /// The opened Parquet file being read.
    pub fn file(&self) -> &ParquetFile {
        &self.file
    }

    /// Runtime adaptive feedback gathered so far across completed row groups.
    ///
    /// Pass a clone to
    /// [`ScanOptions::with_adaptive_feedback`](crate::ScanOptions::with_adaptive_feedback)
    /// when opening subsequent files of the same query, or combine snapshots
    /// from concurrent file scans with [`AdaptiveFeedback::merge`].
    pub fn adaptive_feedback(&self) -> &AdaptiveFeedback {
        &self.adaptive
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        self.tracker.drain(out);
    }

    /// Answers request `id` with its bytes.
    ///
    /// Fails if `data` is not as long as the request's range, or if `id` is
    /// not a request awaiting an answer. Bytes for a request the reader no
    /// longer needs (its row group was skipped or cut by the limit, or the
    /// read failed) are dropped.
    ///
    /// Such an abandoned request needs no answer: a driver may answer it
    /// (with [`Self::complete`], [`Self::decline`] or [`Self::fail`], each
    /// accepted and dropped), cancel its read, or forget it. Until it is
    /// answered, [`MemoryUsage::in_flight_request_bytes`] counts it; once a
    /// poll returns [`ScanPoll::Finished`], the reader forgets every abandoned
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

    /// Declines prefetch `id`; the reader does not immediately re-issue it as
    /// a prefetch, and instead asks for its range once as [`IoIntent::Required`]
    /// if it comes to need it. Fails if `id` is required (which also fails the
    /// read: the next poll returns the error) or not a request awaiting an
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

    /// Reports that request `id` failed. A failed prefetch counts as
    /// declined; a failed optional pruning request (bloom filter or page index)
    /// is omitted leniently; a failed required data request fails the read,
    /// and the next poll returns the error as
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

    /// Returns uniquely owned allocations in `batch` to this reader's pool
    /// immediately unless the reader has already failed.
    pub(crate) fn recycle_batch(&mut self, batch: IrBatch) {
        if !matches!(self.active, ScanPhase::Failed(_)) {
            self.pool.recycle_batch(batch);
        }
    }

    pub(crate) fn clear_pool(&mut self) {
        self.pool.clear();
    }

    /// Returns the index of the first row group still in the plan.
    /// It may already be waiting for I/O and may still be skipped.
    pub fn peek_row_group_index(&self) -> Option<usize> {
        self.plan.peek_row_group_index()
    }

    /// Returns `false` while a group that has left the plan still has
    /// batches to produce. Pending I/O alone can leave the scan at a
    /// boundary, where [`Self::skip_row_group`] can still affect that group.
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

    /// Skips every remaining occurrence of `row_group` in the plan.
    ///
    /// The scan cancels pending work for that group and carries its unused
    /// offset and limit forward. Skipped occurrences report
    /// [`SkipReason::CallerSkipped`]. If a group has
    /// already returned a batch, the rest of that occurrence is unaffected.
    ///
    /// Returns `true` if this call marked the group for skipping.
    pub fn skip_row_group(&mut self, row_group: usize) -> bool {
        let (changed, cancel_plan_idx) = self.plan.mark_caller_skipped(row_group);
        if let Some(plan_idx) = cancel_plan_idx {
            self.cancel_unemitted_plan_front(plan_idx);
        }
        changed
    }

    /// Enables or disables all filters for each remaining occurrence of
    /// `row_group` in the plan. The row selection, offset, and limit still
    /// apply when filters are disabled.
    ///
    /// If the group is waiting for I/O and still in the plan, the scan can
    /// cancel pending work and restart it with the new setting. Once the
    /// scan returns a batch, the rest of that occurrence is unaffected.
    ///
    /// Returns `true` if at least one occurrence changed.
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

    /// Limits the remaining rows still to be returned by this reader to at
    /// most `remaining_rows`; an existing limit never grows.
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

    /// The memory the reader holds now: the decode state is an estimate, of a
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
            ScanPhase::PageIndex(stage) => stage.loader.decoded_memory_size() as u64,
            _ => 0,
        }
        .saturating_add(self.rg_chunks.memory_size() as u64)
        .saturating_add(self.lazy_page_index.memory_size() as u64);
        MemoryUsage {
            buffered_compressed_bytes,
            in_flight_request_bytes: self.tracker.in_flight_bytes(),
            decode_state_bytes,
        }
    }

    /// The counters of the read so far, including the active row group and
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
        self.active_static_selection = None;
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
        self.rg_chunks.clear();
    }

    /// Abandons the active loading stage (if any) and marks the front planned
    /// row group as [`SkipReason::LimitReached`].
    fn abandon_head_limit_reached(&mut self) {
        let prev = std::mem::replace(&mut self.active, ScanPhase::Idle);
        self.active_static_selection = None;
        self.rg_chunks.clear();
        if let Some(plan_idx) = prev.plan_idx() {
            self.abandon_plan_requests(plan_idx);
            self.plan.mark_front_limit_reached();
        }
    }

    /// Fails if the read failed: the error first, then a generic one.
    pub(super) fn check_failed(&mut self) -> Result<()> {
        if let ScanPhase::Failed(error) = &mut self.active {
            return Err(error
                .take()
                .unwrap_or_else(|| ParquetError::general("The read failed already")));
        }
        Ok(())
    }

    /// Ends the read with the error of `result`, if it is one.
    pub(super) fn guard<T>(&mut self, result: Result<T>) -> Result<T> {
        result.map_err(|e| {
            self.set_error(e);
            self.check_failed().unwrap_err()
        })
    }

    /// Ends the read with `error` (unless it ended already): the next poll
    /// returns it. The answers to requests in flight are dropped.
    fn set_error(&mut self, error: ParquetError) {
        if matches!(self.active, ScanPhase::Failed(_)) {
            return;
        }
        self.active = ScanPhase::Failed(Some(error));
        self.plan.clear();
        self.clear_transient_caches();
        self.pool.clear();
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

    /// Releases per-row-group chunk cache and evicts parent-owned page-index
    /// and bloom caches for `row_group` once no remaining planned occurrence
    /// references it.
    pub(super) fn release_finished_row_group_caches(&mut self, row_group: usize) {
        self.maybe_evict_row_group_caches(row_group);
        self.rg_chunks.clear();
    }

    /// Releases per-reader lazily loaded page indexes, attempted keys, and
    /// cached bloom filters for `row_group` once no remaining planned
    /// occurrence references it.
    fn maybe_evict_row_group_caches(&mut self, row_group: usize) {
        if self.plan.has_no_remaining_occurrences(row_group) {
            self.lazy_page_index.evict_row_group(row_group);
            self.bloom_cache.remove(&row_group);
            if self.bloom_cache.is_empty() && self.bloom_cache.capacity() > 0 {
                self.bloom_cache = HashMap::new();
            }
        }
    }

    /// Releases all parent-owned transient caches and their backing storage on
    /// terminal completion or failure.
    pub(super) fn clear_transient_caches(&mut self) {
        if !self.bloom_cache.is_empty() || self.bloom_cache.capacity() > 0 {
            self.bloom_cache = HashMap::new();
        }
        self.active_static_selection = None;
        self.rg_chunks.clear();
        self.lazy_page_index.clear();
    }

    /// Resolves and validates virtual filter row coordinates for `row_group`
    /// under `selection`, returning the 0-based file-global starting row index
    /// of `row_group` when `RowNumber` filters are active or `0` otherwise.
    ///
    /// Propagates footer row-offset resolution errors and `i64` coordinate
    /// overflow errors instead of falling back to `0`.
    pub(super) fn validated_filter_row_coordinates(
        &self,
        row_group: usize,
        selection: &RowSelection,
    ) -> Result<i64> {
        let Some(plan) = &self.filter_plan else {
            return Ok(0);
        };
        if plan.has_row_group_index_filters() {
            checked_row_group_index_i64(row_group, "virtual RowGroupIndex filter")?;
        }
        let Some(max_offset) = plan.max_virtual_row_number_offset() else {
            return Ok(0);
        };
        let file_row_offset = if let Some(&offset) = self.filter_row_offsets.get(row_group) {
            offset
        } else if let Some(offset) = self
            .output_plan
            .virtual_columns()
            .and_then(|vc| vc.cached_file_row_offset(row_group))
        {
            offset
        } else {
            self.file
                .footer()
                .row_group(row_group)?
                .row_index_offset()?
        };
        if let Some(bounds) = selection.selected_bounds() {
            checked_row_number_max_bound(
                row_group,
                file_row_offset,
                max_offset,
                bounds.end - 1,
                "virtual RowNumber filter",
            )?;
        }
        Ok(file_row_offset)
    }

    /// The number of rows of `row_group`, per the footer.
    pub(super) fn row_count(&self, row_group: usize) -> Result<usize> {
        let rows = self
            .file
            .footer_view()
            .get_row_group(row_group)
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

/// The error of an answer to a request the reader did not make or no longer
/// awaits.
fn unknown_request(id: RequestId) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "I/O request {id:?} does not await an answer from the reader"
    ))
}

#[cfg(test)]
mod tests;
