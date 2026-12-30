//! Per-file execution metrics and byte-progress accounting for `par1` scans.
//!
//! Metric names, types, categories, and labels match DataFusion's built-in
//! Parquet scan metrics so `EXPLAIN ANALYZE` output and downstream dashboards
//! stay compatible when swapping to [`Par1Source`](crate::Par1Source).

use std::sync::Arc;

use datafusion_physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, Label, MetricBuilder, MetricCategory, MetricType,
    PruningMetrics, RatioMergeStrategy, RatioMetrics, Time,
};

/// Scan metrics for one file or byte range, reported by `EXPLAIN ANALYZE`.
///
/// [`Self::bytes_scanned`] counts data fetched from storage. The separate
/// `bytes_processed` counter tracks progress through the assigned range,
/// including bytes skipped by pruning or left unread after cancellation.
/// Compare the row group counters with [`Self::pushdown_rows_pruned`] to
/// distinguish skipping whole groups from filtering rows during decoding.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Par1FileMetrics {
    /// Number of file ranges pruned or matched by file-level statistics or
    /// partition values before opening the footer.
    pub files_ranges_pruned_statistics: PruningMetrics,
    /// Number of times a pruning predicate failed to evaluate and fell back
    /// conservatively to retaining the row group.
    pub predicate_evaluation_errors: Count,
    /// Number of row groups pruned or matched by Bloom filters.
    pub row_groups_pruned_bloom_filter: PruningMetrics,
    /// Number of row groups skipped because a pushed-down `LIMIT` was already
    /// satisfied.
    pub limit_pruned_row_groups: PruningMetrics,
    /// Number of row groups pruned or matched by row-group min/max/null
    /// statistics.
    pub row_groups_pruned_statistics: PruningMetrics,
    /// Number of row groups pruned at runtime after a dynamic filter (such as
    /// a TopK threshold or hash-join key set) tightened.
    pub row_groups_pruned_dynamic_filter: Count,
    /// Total compressed data bytes fetched from the object store.
    pub bytes_scanned: Count,
    /// Total rows eliminated by pushdown row filters.
    pub pushdown_rows_pruned: Count,
    /// Total rows passing pushdown row filters.
    pub pushdown_rows_matched: Count,
    /// Time spent evaluating row-group statistics predicates.
    pub statistics_eval_time: Time,
    /// Data pages pruned or matched by Parquet page-index filtering.
    pub page_index_pages_pruned: PruningMetrics,
    /// Time spent loading and decoding Parquet footer metadata.
    pub metadata_load_time: Time,
    /// Ratio of `bytes_scanned` to total file size (`AddPartSetTotal` merge).
    pub scan_efficiency_ratio: RatioMetrics,
}

impl Par1FileMetrics {
    /// Creates and registers per-file metrics on `metrics` for `partition` and
    /// `filename`.
    #[must_use]
    pub fn new(partition: usize, filename: &str, metrics: &ExecutionPlanMetricsSet) -> Self {
        let filename_label = Label::new("filename", Arc::<str>::from(filename));
        let builder = MetricBuilder::new(metrics).with_label(filename_label);
        let summary = builder.clone().with_type(MetricType::Summary);
        let rows = builder.clone().with_category(MetricCategory::Rows);

        // Summary-level metrics surfaced by default in `EXPLAIN ANALYZE`.
        let row_groups_pruned_bloom_filter = summary
            .clone()
            .pruning_metrics("row_groups_pruned_bloom_filter", partition);

        let limit_pruned_row_groups = summary
            .clone()
            .pruning_metrics("limit_pruned_row_groups", partition);

        let row_groups_pruned_statistics = summary
            .clone()
            .pruning_metrics("row_groups_pruned_statistics", partition);

        let page_index_pages_pruned = summary
            .clone()
            .pruning_metrics("page_index_pages_pruned", partition);

        let bytes_scanned = summary.clone().bytes_counter("bytes_scanned", partition);

        let metadata_load_time = summary.clone().subset_time("metadata_load_time", partition);

        // Intentionally unlabelled by filename so range counts aggregate
        // cleanly across files in the partition.
        let files_ranges_pruned_statistics = MetricBuilder::new(metrics)
            .with_type(MetricType::Summary)
            .pruning_metrics("files_ranges_pruned_statistics", partition);

        let scan_efficiency_ratio = summary.clone().ratio_metrics_with_strategy(
            "scan_efficiency_ratio",
            partition,
            RatioMergeStrategy::AddPartSetTotal,
        );

        let row_groups_pruned_dynamic_filter =
            summary.counter("row_groups_pruned_dynamic_filter", partition);

        // Dev-level metrics surfaced in verbose `EXPLAIN ANALYZE`.
        let predicate_evaluation_errors = rows
            .clone()
            .counter("predicate_evaluation_errors", partition);

        let pushdown_rows_pruned = rows.clone().counter("pushdown_rows_pruned", partition);

        let pushdown_rows_matched = rows.clone().counter("pushdown_rows_matched", partition);

        // Register DataFusion-compatible dev-level metric slots even when not
        // updated per batch so `EXPLAIN ANALYZE` schemas stay consistent.
        let _ = builder
            .clone()
            .subset_time("row_pushdown_eval_time", partition);

        let statistics_eval_time = builder
            .clone()
            .subset_time("statistics_eval_time", partition);

        let _ = builder
            .clone()
            .subset_time("bloom_filter_eval_time", partition);

        let _ = builder
            .clone()
            .subset_time("page_index_eval_time", partition);

        let _ = builder.pruning_metrics("page_index_rows_pruned", partition);

        let _ = rows
            .clone()
            .gauge("predicate_cache_inner_records", partition);

        let _ = rows.gauge("predicate_cache_records", partition);

        Self {
            files_ranges_pruned_statistics,
            predicate_evaluation_errors,
            row_groups_pruned_bloom_filter,
            limit_pruned_row_groups,
            row_groups_pruned_statistics,
            row_groups_pruned_dynamic_filter,
            bytes_scanned,
            pushdown_rows_pruned,
            pushdown_rows_matched,
            statistics_eval_time,
            page_index_pages_pruned,
            metadata_load_time,
            scan_efficiency_ratio,
        }
    }

    /// Registers the per-file `bytes_processed` completion counter for use by
    /// [`ByteProgress`].
    pub(crate) fn bytes_processed_counter(
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
        filename: &str,
    ) -> Count {
        MetricBuilder::new(metrics)
            .with_new_label("filename", filename.to_string())
            .with_type(MetricType::Summary)
            .bytes_counter("bytes_processed", partition)
    }
}

/// Drop guard tracking how many bytes of one file (or byte range) have been
/// resolved, crediting `bytes_processed` incrementally and topping up any
/// remaining bytes on drop.
///
/// Created before fallible open stages so normal completion, pruning, limit
/// truncation, cancellation, and open errors all leave `bytes_processed`
/// equal to the range's effective size.
#[derive(Debug)]
pub(crate) struct ByteProgress {
    remaining: usize,
    bytes_processed: Count,
}

impl ByteProgress {
    /// Starts tracking a file range of `total` bytes against `bytes_processed`.
    pub(crate) fn new(total: u64, bytes_processed: Count) -> Self {
        Self {
            remaining: saturating_usize(total),
            bytes_processed,
        }
    }

    /// Credits up to `bytes` of completed or pruned work, clamping to the
    /// remaining budget so the counter never exceeds `total`.
    pub(crate) fn credit(&mut self, bytes: u64) {
        let credited = saturating_usize(bytes).min(self.remaining);
        self.remaining -= credited;
        self.bytes_processed.add(credited);
    }

    /// Remaining uncredited bytes in this range.
    #[cfg(test)]
    pub(crate) fn remaining(&self) -> usize {
        self.remaining
    }
}

impl Drop for ByteProgress {
    fn drop(&mut self) {
        let remaining = self.remaining;
        self.remaining = 0;
        self.bytes_processed.add(remaining);
    }
}

#[inline]
fn saturating_usize(bytes: u64) -> usize {
    usize::try_from(bytes).unwrap_or(usize::MAX)
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    const fn assert_send<T: Send + 'static>() {}

    assert_send_sync::<Par1FileMetrics>();
    assert_send::<ByteProgress>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_register_expected_names_and_labels() {
        let set = ExecutionPlanMetricsSet::new();
        let file_metrics = Par1FileMetrics::new(0, "dir/part-0.parquet", &set);
        file_metrics.bytes_scanned.add(128);
        file_metrics.row_groups_pruned_statistics.add_pruned(2);
        file_metrics.row_groups_pruned_statistics.add_matched(1);
        file_metrics.row_groups_pruned_dynamic_filter.add(1);
        file_metrics.files_ranges_pruned_statistics.add_matched(1);
        file_metrics.scan_efficiency_ratio.add_part(128);
        file_metrics.scan_efficiency_ratio.set_total(512);

        let snapshot = set.clone_inner();
        assert_eq!(
            snapshot.sum_by_name("bytes_scanned").map(|v| v.as_usize()),
            Some(128)
        );
        assert_eq!(
            snapshot
                .sum_by_name("row_groups_pruned_dynamic_filter")
                .map(|v| v.as_usize()),
            Some(1)
        );

        let has_unlabelled_file_pruning = snapshot.iter().any(|m| {
            m.value().name() == "files_ranges_pruned_statistics"
                && !m.labels().iter().any(|l| l.name() == "filename")
        });

        assert!(
            has_unlabelled_file_pruning,
            "files_ranges_pruned_statistics must not carry a filename label"
        );

        let has_labelled_bytes_scanned = snapshot.iter().any(|m| {
            m.value().name() == "bytes_scanned"
                && m.labels()
                    .iter()
                    .any(|l| l.name() == "filename" && l.value() == "dir/part-0.parquet")
        });

        assert!(
            has_labelled_bytes_scanned,
            "bytes_scanned must carry the filename label"
        );
    }

    #[test]
    fn byte_progress_clamps_credits_and_tops_up_on_drop() {
        let set = ExecutionPlanMetricsSet::new();
        let counter = Par1FileMetrics::bytes_processed_counter(&set, 0, "file.parquet");
        {
            let mut progress = ByteProgress::new(1000, counter.clone());
            progress.credit(350);
            assert_eq!(counter.value(), 350);
            assert_eq!(progress.remaining(), 650);

            progress.credit(200);
            assert_eq!(counter.value(), 550);
            assert_eq!(progress.remaining(), 450);
        }
        assert_eq!(counter.value(), 1000);
    }

    #[test]
    fn byte_progress_never_overshoots_total() {
        let set = ExecutionPlanMetricsSet::new();
        let counter = Par1FileMetrics::bytes_processed_counter(&set, 1, "overshoot.parquet");
        {
            let mut progress = ByteProgress::new(500, counter.clone());
            progress.credit(800);
            assert_eq!(counter.value(), 500);
            assert_eq!(progress.remaining(), 0);
            progress.credit(100);
            assert_eq!(counter.value(), 500);
        }
        assert_eq!(counter.value(), 500);
    }

    #[test]
    fn byte_progress_credits_full_budget_on_early_drop() {
        let set = ExecutionPlanMetricsSet::new();
        let counter = Par1FileMetrics::bytes_processed_counter(&set, 0, "pruned.parquet");
        let progress = ByteProgress::new(4096, counter.clone());
        drop(progress);
        assert_eq!(counter.value(), 4096);
    }
}
