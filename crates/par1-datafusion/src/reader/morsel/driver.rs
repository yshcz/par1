//! Asynchronous [`Par1Morsel`] decode driver, coalesced `object_store` I/O,
//! and mid-scan dynamic row-group pruning.

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::future::poll_fn;
use std::io;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use datafusion_common::{DataFusionError, Result};
use datafusion_datasource::morsel::Morsel;
use datafusion_physical_expr::expressions::DynamicFilterTracker;
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use futures::StreamExt;
use futures::stream::BoxStream;
use object_store::{ObjectMeta, ObjectStore};
use par1_arrow::reader::{
    AdaptiveFeedback, AsyncReadAt, FetchId, IoBudget, IoFetch, IoFuture, IoIntent, IoRequest,
    IoScheduler, ParquetFile, ParquetScan, RequestId, Rows, ScanMetrics, ScanOptions, ScanPoll,
    SkipReason, StatisticsTrustPolicy,
};
use par1_object_store::ObjectStoreReader;

use crate::error::par1_to_df_error;
use crate::options::object_store_io_hints;
use crate::reader::metadata::read_object_ranges_io;
use crate::reader::metrics::{ByteProgress, Par1FileMetrics};
use crate::reader::pruning::{Par1PruningStatistics, build_pruning_predicate};
use crate::reader::schema::ProjectedBatchAdapter;

/// Decisions for one file range, in the order the decoder should visit its
/// row groups. The driver owns all mutable state for executing this plan.
pub(super) struct ScanPlan {
    pub(super) store: Arc<dyn ObjectStore>,
    pub(super) object: ObjectMeta,
    pub(super) metadata: ParquetFile,
    pub(super) read_options: ScanOptions,
    pub(super) row_groups: Vec<usize>,
    pub(super) batch_adapter: ProjectedBatchAdapter,
    pub(super) dynamic_rg_pruner: Option<DynamicRgPruner>,
    pub(super) adaptive_feedback: Arc<Mutex<AdaptiveFeedback>>,
    pub(super) file_metrics: Par1FileMetrics,
    pub(super) byte_progress: ByteProgress,
    pub(super) has_row_filters: bool,
    pub(super) has_stats_pruning: bool,
    pub(super) has_limit: bool,
    pub(super) enable_page_index: bool,
}

/// Identifies row groups the scan can skip as DataFusion filters tighten.
///
/// At each row group boundary, the driver checks for changes to dynamic
/// filters. If any changed, the pruner uses [`Par1PruningStatistics`] to
/// rule out remaining groups that cannot match the updated predicate.
/// This works even when row filter pushdown is disabled.
pub(super) struct DynamicRgPruner {
    pub(super) predicate: Arc<dyn PhysicalExpr>,
    pub(super) physical_schema: SchemaRef,
    pub(super) max_in_list_size: usize,
    pub(super) trust_policy: StatisticsTrustPolicy,
    pub(super) tracker: DynamicFilterTracker,
}

impl DynamicRgPruner {
    fn check_and_prune(
        &mut self,
        metadata: &ParquetFile,
        remaining: &VecDeque<usize>,
    ) -> Option<Vec<usize>> {
        if remaining.is_empty() || !self.tracker.changed() {
            return None;
        }

        let rgs: Vec<usize> = remaining.iter().copied().collect();
        let pred = build_pruning_predicate(
            Arc::clone(&self.predicate),
            Arc::clone(&self.physical_schema),
            self.max_in_list_size,
        )
        .ok()?;

        let stats = Par1PruningStatistics::for_row_groups(metadata, rgs.clone())
            .with_trust_policy(self.trust_policy);

        let keep_mask = pred.prune(&stats).ok()?;
        let pruned: Vec<usize> = rgs
            .into_iter()
            .zip(keep_mask)
            .filter_map(|(rg, keep)| (!keep).then_some(rg))
            .collect();

        (!pruned.is_empty()).then_some(pruned)
    }
}

/// Ready-to-stream [`Morsel`] owning a configured [`Par1DecodeDriver`].
pub(crate) struct Par1Morsel {
    driver: Par1DecodeDriver,
}

impl Par1Morsel {
    pub(super) fn try_new(plan: ScanPlan) -> Result<Self> {
        Ok(Self {
            driver: Par1DecodeDriver::try_new(plan)?,
        })
    }
}

impl fmt::Debug for Par1Morsel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Par1Morsel")
            .field("remaining_rgs", &self.driver.remaining_rgs.len())
            .finish_non_exhaustive()
    }
}

impl Morsel for Par1Morsel {
    fn into_stream(self: Box<Self>) -> BoxStream<'static, Result<RecordBatch>> {
        let driver = self.driver;
        futures::stream::try_unfold(driver, |mut driver| async move {
            loop {
                if driver.decoder.is_at_row_group_boundary() {
                    driver.retire_finished_current_rg();
                    driver.prune_dynamic_remaining_rgs();
                }

                let candidate_rg = driver
                    .current_rg
                    .or_else(|| driver.decoder.peek_row_group_index());

                match driver.decoder.poll_batch().map_err(par1_to_df_error)? {
                    ScanPoll::Ready(physical_batch) => {
                        driver.idle_rounds = 0;
                        driver.on_batch_decoded(candidate_rg);
                        tokio::task::coop::consume_budget().await;
                        if physical_batch.num_rows() == 0 {
                            continue;
                        }

                        let out = driver.batch_adapter.adapt_batch(physical_batch)?;
                        return Ok(Some((out, driver)));
                    }
                    ScanPoll::RowGroupSkipped { row_group, reason } => {
                        driver.idle_rounds = 0;
                        driver.retire_finished_current_rg();
                        driver.on_row_group_skipped(row_group, reason);
                        tokio::task::coop::consume_budget().await;
                    }
                    ScanPoll::NeedIo => {
                        driver.drive_io_round().await?;
                    }
                    ScanPoll::Finished => {
                        driver.retire_finished_current_rg();
                        driver.finish();
                        return Ok(None);
                    }
                }
            }
        })
        .boxed()
    }
}

enum InFlightFetch {
    Single(FetchId, IoFuture<Bytes>),
    Batch(Vec<FetchId>, IoFuture<Vec<Bytes>>),
}

fn fetch_ranges_batch(
    store: Arc<dyn ObjectStore>,
    object_meta: ObjectMeta,
    ranges: Vec<Range<u64>>,
) -> IoFuture<Vec<Bytes>> {
    Box::pin(async move { read_object_ranges_io(&store, &object_meta, &ranges).await })
}

/// Cancellation-safe pull-based execution driver coupling `ParquetScan`,
/// `IoScheduler`, and `ObjectStore`.
struct Par1DecodeDriver {
    decoder: ParquetScan,
    object_store: Arc<dyn ObjectStore>,
    object_meta: ObjectMeta,
    source: ObjectStoreReader,
    scheduler: IoScheduler,
    /// In-flight storage fetches held directly on the driver so dropping an
    /// awaited poll future preserves scheduler state cleanly.
    in_flight: Vec<InFlightFetch>,
    /// Priorities of enqueued [`IoIntent::Required`] requests so batched
    /// `get_ranges` calls keep required reads isolated from lookahead prefetches.
    required_priorities: HashSet<u64>,
    requests_buf: Vec<IoRequest>,
    fetches_buf: Vec<IoFetch>,
    completed_buf: Vec<(RequestId, Bytes)>,
    failed_buf: Vec<(RequestId, IoIntent)>,
    declined_buf: Vec<RequestId>,
    idle_rounds: u32,
    batch_adapter: ProjectedBatchAdapter,
    metadata: ParquetFile,
    file_metrics: Par1FileMetrics,
    byte_progress: ByteProgress,
    adaptive_feedback: Arc<Mutex<AdaptiveFeedback>>,
    feedback_merged: bool,
    efficiency_recorded: bool,
    has_row_filters: bool,
    has_stats_pruning: bool,
    has_limit: bool,
    enable_page_index: bool,
    remaining_rgs: VecDeque<usize>,
    current_rg: Option<usize>,
    dynamically_skipped: HashSet<usize>,
    dynamic_rg_pruner: Option<DynamicRgPruner>,
    synced_metrics: ScanMetrics,
}

impl Par1DecodeDriver {
    fn try_new(plan: ScanPlan) -> Result<Self> {
        // Plan storage requests and decode the same row groups in the same
        // order, including when a TopK scan reverses their physical order.
        let hints = object_store_io_hints();
        let options = plan
            .read_options
            .with_rows(Rows::row_groups(plan.row_groups.iter().copied()))
            .with_io_hints(hints);

        let decoder = plan.metadata.scan(options).map_err(par1_to_df_error)?;

        let source =
            ObjectStoreReader::from_meta(Arc::clone(&plan.store), &plan.object).with_hints(hints);

        Ok(Self {
            decoder,
            object_store: plan.store,
            object_meta: plan.object,
            source,
            scheduler: IoScheduler::new(hints, IoBudget::new()),
            in_flight: Vec::new(),
            required_priorities: HashSet::new(),
            requests_buf: Vec::new(),
            fetches_buf: Vec::new(),
            completed_buf: Vec::new(),
            failed_buf: Vec::new(),
            declined_buf: Vec::new(),
            idle_rounds: 0,
            batch_adapter: plan.batch_adapter,
            metadata: plan.metadata,
            file_metrics: plan.file_metrics,
            byte_progress: plan.byte_progress,
            adaptive_feedback: plan.adaptive_feedback,
            feedback_merged: false,
            efficiency_recorded: false,
            has_row_filters: plan.has_row_filters,
            has_stats_pruning: plan.has_stats_pruning,
            has_limit: plan.has_limit,
            enable_page_index: plan.enable_page_index,
            remaining_rgs: plan.row_groups.into(),
            current_rg: None,
            dynamically_skipped: HashSet::new(),
            dynamic_rg_pruner: plan.dynamic_rg_pruner,
            synced_metrics: ScanMetrics::default(),
        })
    }

    fn prune_dynamic_remaining_rgs(&mut self) {
        let Some(pruner) = &mut self.dynamic_rg_pruner else {
            return;
        };

        if let Some(pruned) = pruner.check_and_prune(&self.metadata, &self.remaining_rgs) {
            for rg in pruned {
                if self.decoder.skip_row_group(rg) {
                    self.dynamically_skipped.insert(rg);
                }
            }
        }
    }

    fn on_batch_decoded(&mut self, candidate_rg: Option<usize>) {
        self.sync_decode_metrics();
        if self.decoder.is_at_row_group_boundary() {
            let rg = self.current_rg.take().or(candidate_rg);
            if let Some(rg) = rg {
                self.retire_decoded_rg(rg);
            }
        } else if self.current_rg.is_none() {
            self.current_rg = candidate_rg;
        }
    }

    fn retire_finished_current_rg(&mut self) {
        if self.decoder.is_at_row_group_boundary()
            && let Some(rg) = self.current_rg.take()
        {
            self.retire_decoded_rg(rg);
        }
    }

    fn retire_decoded_rg(&mut self, rg: usize) {
        if self.remove_remaining_rg(rg) {
            self.byte_progress
                .credit(rg_compressed_bytes(&self.metadata, rg));
            self.record_stats_matched();
            self.record_limit_matched();
        }
    }

    /// Counts one row group that statistics pruning, when active, kept.
    fn record_stats_matched(&self) {
        if self.has_stats_pruning {
            self.file_metrics
                .row_groups_pruned_statistics
                .add_matched(1);
        }
    }

    /// Counts one row group that the limit, when set, did not cut.
    fn record_limit_matched(&self) {
        if self.has_limit {
            self.file_metrics.limit_pruned_row_groups.add_matched(1);
        }
    }

    fn on_row_group_skipped(&mut self, row_group: usize, reason: SkipReason) {
        self.sync_decode_metrics();
        let was_remaining = self.remove_remaining_rg(row_group);
        if was_remaining {
            self.byte_progress
                .credit(rg_compressed_bytes(&self.metadata, row_group));
        }

        match reason {
            SkipReason::StatsPruned => {
                self.file_metrics.row_groups_pruned_statistics.add_pruned(1);
            }
            SkipReason::BloomPruned => {
                self.file_metrics
                    .row_groups_pruned_bloom_filter
                    .add_pruned(1);
                self.record_stats_matched();
            }
            SkipReason::PageIndexPruned => self.record_stats_matched(),
            SkipReason::DynamicFilterPruned => {
                self.file_metrics.row_groups_pruned_dynamic_filter.add(1);
                self.record_stats_matched();
            }
            SkipReason::LimitReached => {
                self.file_metrics.limit_pruned_row_groups.add_pruned(1);
            }
            SkipReason::CallerSkipped if self.dynamically_skipped.remove(&row_group) => {
                self.file_metrics.row_groups_pruned_dynamic_filter.add(1);
                self.record_stats_matched();
            }
            SkipReason::FilteredOut if was_remaining => {
                self.record_stats_matched();
                self.record_limit_matched();
            }
            _ => {}
        }
    }

    fn remove_remaining_rg(&mut self, rg: usize) -> bool {
        if self.remaining_rgs.front() == Some(&rg) {
            self.remaining_rgs.pop_front();
            return true;
        }

        if let Some(pos) = self.remaining_rgs.iter().position(|&x| x == rg) {
            self.remaining_rgs.remove(pos);
            return true;
        }

        false
    }

    fn sync_decode_metrics(&mut self) {
        let current = self.decoder.metrics();
        if self.has_row_filters {
            let decoded_delta = current
                .rows_decoded
                .saturating_sub(self.synced_metrics.rows_decoded);

            let emitted_delta = current
                .rows_emitted
                .saturating_sub(self.synced_metrics.rows_emitted);

            let pruned_delta = decoded_delta.saturating_sub(emitted_delta);
            if emitted_delta > 0 {
                self.file_metrics
                    .pushdown_rows_matched
                    .add(usize::try_from(emitted_delta).unwrap_or(usize::MAX));
            }

            if pruned_delta > 0 {
                self.file_metrics
                    .pushdown_rows_pruned
                    .add(usize::try_from(pruned_delta).unwrap_or(usize::MAX));
            }
        }

        if self.enable_page_index {
            let pruned_delta = current
                .page_index_pages_pruned
                .saturating_sub(self.synced_metrics.page_index_pages_pruned);

            let matched_delta = current
                .page_index_pages_matched
                .saturating_sub(self.synced_metrics.page_index_pages_matched);

            if pruned_delta > 0 {
                self.file_metrics
                    .page_index_pages_pruned
                    .add_pruned(usize::try_from(pruned_delta).unwrap_or(usize::MAX));
            }

            if matched_delta > 0 {
                self.file_metrics
                    .page_index_pages_pruned
                    .add_matched(usize::try_from(matched_delta).unwrap_or(usize::MAX));
            }
        }

        self.synced_metrics = current;
    }

    fn finish(&mut self) {
        self.sync_decode_metrics();
        if !self.feedback_merged {
            self.feedback_merged = true;
            if self.has_row_filters {
                let fb = self.decoder.adaptive_feedback();
                if !fb.is_empty()
                    && let Ok(mut shared) = self.adaptive_feedback.lock()
                {
                    shared.merge(fb);
                }
            }
        }

        if !self.efficiency_recorded {
            self.efficiency_recorded = true;
            self.file_metrics
                .scan_efficiency_ratio
                .add_part(self.file_metrics.bytes_scanned.value());
            self.file_metrics
                .scan_efficiency_ratio
                .set_total(usize::try_from(self.object_meta.size).unwrap_or(usize::MAX));
        }
    }

    async fn drive_io_round(&mut self) -> Result<()> {
        poll_fn(|cx| self.poll_io_round(cx)).await
    }

    fn poll_io_round(&mut self, cx: &mut Context<'_>) -> Poll<Result<()>> {
        let mut settled = false;
        let mut answered = false;
        let mut launched = false;
        let mut declined = false;

        let (s, a) = match self.poll_in_flight(cx, 0) {
            Ok(outcome) => outcome,
            Err(err) => return Poll::Ready(Err(err)),
        };

        settled |= s;
        answered |= a;

        self.requests_buf.clear();

        self.decoder.drain_requests(&mut self.requests_buf);
        for req in &self.requests_buf {
            if req.intent == IoIntent::Required {
                self.required_priorities.insert(req.priority);
            }
        }

        if let Err(err) = self.scheduler.enqueue(self.requests_buf.drain(..)) {
            return Poll::Ready(Err(par1_to_df_error(err)));
        }

        loop {
            match self.plan_fetches() {
                Ok(d) => declined |= d,
                Err(err) => return Poll::Ready(Err(err)),
            }

            if self.fetches_buf.is_empty() {
                break;
            }

            let new_start = self.in_flight.len();
            self.launch_fetches();
            launched = true;

            let (s, a) = match self.poll_in_flight(cx, new_start) {
                Ok(outcome) => outcome,
                Err(err) => return Poll::Ready(Err(err)),
            };

            settled |= s;
            answered |= a;
            if !s {
                break;
            }
        }

        if self.in_flight.is_empty() {
            self.required_priorities.clear();
        }

        if settled || launched {
            self.idle_rounds = 0;
        }

        if answered || declined {
            if !settled
                && !launched
                && let Err(err) = self.record_idle()
            {
                return Poll::Ready(Err(err));
            }

            return Poll::Ready(Ok(()));
        }

        if self.in_flight.is_empty() {
            return Poll::Ready(self.record_idle());
        }

        self.idle_rounds = 0;
        Poll::Pending
    }

    fn plan_fetches(&mut self) -> Result<bool> {
        let buffered = self.decoder.memory_usage().buffered_compressed_bytes;
        self.scheduler.next_fetches(buffered, &mut self.fetches_buf);
        self.scheduler.drain_declined(&mut self.declined_buf);

        let any_declined = !self.declined_buf.is_empty();
        let mut decline_err = None;
        for id in self.declined_buf.drain(..) {
            if let Err(err) = self.decoder.decline(id) {
                decline_err = Some(err);
                break;
            }
        }

        if let Some(err) = decline_err {
            self.abort_unlaunched_fetches();
            return Err(par1_to_df_error(err));
        }

        Ok(any_declined)
    }

    fn launch_fetches(&mut self) {
        let mut req_ids = Vec::new();
        let mut req_ranges = Vec::new();
        let mut pre_ids = Vec::new();
        let mut pre_ranges = Vec::new();

        for fetch in self.fetches_buf.drain(..) {
            if self.required_priorities.contains(&fetch.priority) {
                req_ids.push(fetch.id);
                req_ranges.push(fetch.range);
            } else {
                pre_ids.push(fetch.id);
                pre_ranges.push(fetch.range);
            }
        }

        self.push_fetch_batch(req_ids, req_ranges);
        self.push_fetch_batch(pre_ids, pre_ranges);
    }

    fn push_fetch_batch(&mut self, mut ids: Vec<FetchId>, mut ranges: Vec<Range<u64>>) {
        match ids.len() {
            0 => {}
            1 => {
                let id = ids.pop().expect("single fetch id");
                let range = ranges.pop().expect("single fetch range");
                let fut = self.source.read_at(range);
                self.in_flight.push(InFlightFetch::Single(id, fut));
            }
            _ => {
                let fut = fetch_ranges_batch(
                    Arc::clone(&self.object_store),
                    self.object_meta.clone(),
                    ranges,
                );

                self.in_flight.push(InFlightFetch::Batch(ids, fut));
            }
        }
    }

    fn poll_in_flight(&mut self, cx: &mut Context<'_>, start: usize) -> Result<(bool, bool)> {
        let mut settled = false;
        let mut answered = false;
        let mut i = start;

        while i < self.in_flight.len() {
            let ready = match &mut self.in_flight[i] {
                InFlightFetch::Single(_, fut) => match fut.as_mut().poll(cx) {
                    Poll::Pending => None,
                    Poll::Ready(res) => Some(Ok(res)),
                },
                InFlightFetch::Batch(_, fut) => match fut.as_mut().poll(cx) {
                    Poll::Pending => None,
                    Poll::Ready(res) => Some(Err(res)),
                },
            };

            let Some(ready) = ready else {
                i += 1;
                continue;
            };

            settled = true;
            match (self.in_flight.swap_remove(i), ready) {
                (InFlightFetch::Single(id, fut), Ok(bytes)) => {
                    drop(fut);
                    answered |= self.settle_fetch(id, bytes)?;
                    answered |= self.deliver_completed()?;
                }
                (InFlightFetch::Batch(ids, fut), Err(batch_res)) => {
                    drop(fut);
                    match batch_res {
                        Ok(buffers) => {
                            for (id, data) in ids.into_iter().zip(buffers) {
                                answered |= self.settle_fetch(id, Ok(data))?;
                            }
                        }
                        Err(io_err) => {
                            let kind = io_err.kind();
                            let msg = io_err.to_string();
                            let mut first = Some(io_err);
                            for id in ids {
                                let err = first
                                    .take()
                                    .unwrap_or_else(|| io::Error::new(kind, msg.clone()));

                                answered |= self.settle_fetch(id, Err(err))?;
                            }
                        }
                    }
                    answered |= self.deliver_completed()?;
                }
                _ => unreachable!("poll result matches in-flight variant"),
            }
        }

        Ok((settled, answered))
    }

    fn settle_fetch(&mut self, id: FetchId, bytes: io::Result<Bytes>) -> Result<bool> {
        let mut first_io_err: Option<io::Error> = None;
        let outcome = match bytes {
            Ok(data) => {
                self.file_metrics.bytes_scanned.add(data.len());
                self.scheduler.complete(id, data, &mut self.completed_buf)
            }
            Err(io_err) => {
                let kind = io_err.kind();
                let msg = io_err.to_string();
                first_io_err = Some(io_err);
                Err(par1_arrow::reader::ParquetError::io(io::Error::new(
                    kind, msg,
                )))
            }
        };

        if let Err(err) = outcome {
            self.scheduler
                .fail(id, &mut self.failed_buf)
                .map_err(par1_to_df_error)?;
            let any_failed = !self.failed_buf.is_empty();
            let fallback_kind = first_io_err
                .as_ref()
                .map_or(io::ErrorKind::Other, io::Error::kind);

            let fallback_msg = err.to_string();
            for (req_id, _intent) in self.failed_buf.drain(..) {
                let req_err = first_io_err
                    .take()
                    .unwrap_or_else(|| io::Error::new(fallback_kind, fallback_msg.clone()));

                self.decoder.fail(req_id, req_err);
            }
            return Ok(any_failed);
        }

        Ok(false)
    }

    fn deliver_completed(&mut self) -> Result<bool> {
        let any = !self.completed_buf.is_empty();
        for (id, data) in self.completed_buf.drain(..) {
            self.decoder.complete(id, data).map_err(par1_to_df_error)?;
        }
        Ok(any)
    }

    fn abort_unlaunched_fetches(&mut self) {
        for fetch in self.fetches_buf.drain(..) {
            let _ = self.scheduler.fail(fetch.id, &mut self.failed_buf);
            self.failed_buf.clear();
        }
    }

    fn record_idle(&mut self) -> Result<()> {
        self.idle_rounds += 1;
        if self.idle_rounds >= 2 {
            return Err(DataFusionError::Execution(
                "par1 ParquetScan waited for I/O without making progress across two rounds"
                    .to_string(),
            ));
        }

        Ok(())
    }
}

impl Drop for Par1DecodeDriver {
    fn drop(&mut self) {
        self.finish();
    }
}

#[inline]
pub(super) fn rg_compressed_bytes(metadata: &ParquetFile, row_group: usize) -> u64 {
    let Ok(rg) = metadata.row_group(row_group) else {
        return 0;
    };
    let raw = rg.total_compressed_size().unwrap_or_else(|| {
        rg.chunks()
            .filter_map(|c| c.ok().map(|c| c.total_compressed_size()))
            .fold(0i64, i64::wrapping_add)
    });

    u64::try_from(raw).unwrap_or(0)
}

pub(super) fn footer_has_page_index(metadata: &ParquetFile) -> bool {
    metadata.row_groups().any(|rg| {
        rg.chunks().any(|col| {
            col.is_ok_and(|c| {
                c.column_index_offset().is_some() || c.offset_index_offset().is_some()
            })
        })
    })
}
