//! Pull-driven Parquet scan ([`ParquetScan`]).
//!
//! [`ParquetScan`] coordinates row-group plans, pruning stages (statistics,
//! bloom filters, page indexes), global `OFFSET`/`LIMIT`, late-materialization
//! fetch policies, and logical byte-range [`IoRequest`]s without owning a
//! storage handle or async runtime. Polling returns [`ScanPoll`]. Attach a
//! storage driver via
//! [`ParquetScan::into_reader`](crate::ParquetScan::into_reader) or
//! [`ParquetScan::into_async_reader`](crate::ParquetScan::into_async_reader), or drive
//! the [`IoRequest`] protocol directly.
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

mod adaptive;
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
use crate::filter::compile::FilterPlan;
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
    /// Creates an independent pull-driven [`ParquetScan`] bound to this file
    /// with `options`, sharing the file's footer, schema mapping, and attached
    /// page indexes without performing storage I/O.
    ///
    /// Drive the returned reader directly via [`ParquetScan::poll_batch`] /
    /// [`ParquetScan::poll_batch_into`], or attach a storage source via
    /// [`ParquetScan::into_reader`] or [`ParquetScan::into_async_reader`].
    ///
    /// Fails with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// when `options` does not fit the file: a [`Columns`](crate::Columns)
    /// selection or [`Rows`](crate::Rows) row group that does not exist, an
    /// out-of-bounds row index or mismatched mask length, a
    /// [`VirtualColumn`](crate::VirtualColumn) field with a mismatched type,
    /// an invalid [`Filter`](crate::Filter) target or scalar, or a zero
    /// [`ScanOptions::with_batch_size`], [`ScanOptions::with_batch_bytes`], or
    /// [`ScanOptions::with_window_bytes`].
    ///
    /// Returns
    /// [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI),
    /// naming it, for unimplemented features such as a projected or filter
    /// column with definition or repetition levels deeper than 255.
    pub fn scan(&self, options: ScanOptions) -> Result<ParquetScan> {
        ParquetScan::try_new(self.clone(), options)
    }
}

/// Pull-driven file-level Parquet reader: coordinates row-group plans, pruning
/// stages (statistics, bloom filters, page indexes), late-materialization fetch
/// policies, `OFFSET` and `LIMIT`, and logical byte-range requests.
///
/// Construct one via [`ParquetFile::scan`]. It emits [`IoRequest`]s through
/// [`Self::drain_requests`] and receives answers by [`RequestId`] through
/// [`Self::complete`], [`Self::decline`], and [`Self::fail`]. Drive it
/// directly via [`Self::poll_batch`] / [`Self::poll_batch_into`] (decoding
/// [`IrBatch`]es in place, including
/// [`FetchPolicy::FilterFirst`](crate::FetchPolicy::FilterFirst) late
/// materialization), or hand I/O execution to a built-in driver with
/// [`Self::into_reader`] or [`Self::into_async_reader`]. To read row groups in
/// parallel across threads or tasks, create independent [`ParquetScan`]s
/// from the same cloned [`ParquetFile`] with disjoint
/// [`ScanOptions::with_rows`] plans. The plan can change mid-read through [`Self::skip_row_group`],
/// [`Self::set_row_group_filter_enabled`], and [`Self::tighten_limit`] without
/// rebuilding the reader.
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
/// # The plan
///
/// Row groups are processed in plan order ([`ScanOptions::with_rows`]),
/// producing a stream of batches per surviving row group. For unfiltered or
/// statically proven row groups, [`ScanOptions::with_offset`] and
/// [`ScanOptions::with_limit`] are applied directly from footer counts and
/// selections without I/O; for row groups with residual filters, surviving
/// rows are counted after filtering and global offset/limit advance strictly
/// in plan order.
///
/// Chunk ranges are computed from page offsets and compressed sizes (never from
/// `file_offset`) and checked against [`ParquetFile::file_size`]. For old
/// `parquet-mr` files whose chunk sizes omit the dictionary page header
/// (PARQUET-816), chunk ranges are padded by 100 bytes within the file. When a
/// validated `OffsetIndex` is available and only a subset of pages is needed,
/// only the dictionary prefix (if any) and selected data pages are fetched.
///
/// A read that projects no column ([`Columns::None`](crate::Columns::None))
/// without virtual columns yields one batch of no columns per surviving row
/// group (decoding only filter-referenced columns when filters are active):
/// [`ScanOptions::with_batch_size`] does not split zero-column batches. When
/// virtual columns are configured alongside [`Columns::None`](crate::Columns::None),
/// [`ScanOptions::with_batch_size`] and [`ScanOptions::with_batch_bytes`] split
/// synthesized batches as usual while performing zero physical output column I/O.
///
/// # Errors
///
/// An error returned by a poll (a corrupt row group, a failed required data
/// request, or a declined required request) ends the read: every later poll
/// fails.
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
    filter_plan: Option<Arc<FilterPlan>>,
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
            columns,
            filter_plan,
            filter_bindings,
            filter_row_offsets,
            plan,
        } = build_scan(file, options)?;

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
            adaptive: AdaptiveFeedback::default(),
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

    /// The next row group index in the plan not yet started or reported, if
    /// any; it may still turn out to be skipped (by the offset or the limit).
    pub fn peek_row_group_index(&self) -> Option<usize> {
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
    /// `row_group` in the plan.
    ///
    /// Setting `enabled` to `false` bypasses **all** registered
    /// [`Filter`](crate::Filter)s on that row group — including static
    /// predicates, [`Filter::Dynamic`](crate::Filter::Dynamic), virtual-column
    /// filters, and callback hooks — while keeping the row group's
    /// [`Rows`](crate::Rows) selection intact. Leaves any in-progress row group
    /// in [`Self::poll_batch`] untouched. Returns whether at least one upcoming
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
