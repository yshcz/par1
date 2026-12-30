//! Per-file scan planning, row-group byte-range ownership, and statistics-based
//! row-group pruning and reordering.

use std::fmt;
use std::sync::Arc;

use arrow_ord::sort::{SortColumn, SortOptions, lexsort_to_indices};
use datafusion_common::Result;
use datafusion_common::parquet_config::RowGroupRangeAssignment;
use datafusion_datasource::morsel::{MorselPlan, MorselPlanner};
use datafusion_datasource::{FileRange, PartitionedFile};
use datafusion_physical_expr::expressions::{Column, DynamicFilterTracking};
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr_common::sort_expr::LexOrdering;
use datafusion_physical_plan::metrics::Count;
use datafusion_pruning::FilePruner;
use log::debug;
use par1_arrow::reader::{
    ColumnSelector, ParquetFile, RowGroup, StatisticsConverter, StatisticsTrustPolicy,
};

use crate::options::Par1Options;
use crate::reader::filter::lower_filters;
use crate::reader::metadata::{Par1FileMetadata, get_cached_metadata, put_cached_metadata};
use crate::reader::metrics::{ByteProgress, Par1FileMetrics};
use crate::reader::pruning::{Par1PruningStatistics, build_pruning_predicate};
use crate::reader::schema::FileSchemaAdapter;

use super::driver::{
    DynamicRgPruner, Par1Morsel, ScanPlan, footer_has_page_index, rg_compressed_bytes,
};
use super::{ScanConfig, ScanSharedState};

/// Returns `true` if `assignment` assigns `row_group` to `range`.
///
/// Matches DataFusion `56.0.0`'s partition ownership rules:
/// - [`RowGroupRangeAssignment::StartOffset`]: first column chunk's
///   `dictionary_page_offset.unwrap_or(data_page_offset)`.
/// - [`RowGroupRangeAssignment::Midpoint`]: ignores a dictionary page placed
///   after the first data page (`min(dict, data)`) plus `compressed_size / 2`.
pub(crate) fn row_group_in_range(
    row_group: &RowGroup<'_>,
    range: &FileRange,
    assignment: RowGroupRangeAssignment,
) -> bool {
    let offset = match row_group.column(ColumnSelector::Leaf(0)) {
        Ok(col) => {
            let data_page_offset = col.data_page_offset();
            match assignment {
                RowGroupRangeAssignment::StartOffset => col.start_offset(),
                RowGroupRangeAssignment::Midpoint => {
                    let compressed_size = row_group.total_compressed_size().unwrap_or_else(|| {
                        row_group
                            .chunks()
                            .filter_map(|c| c.ok().map(|c| c.total_compressed_size()))
                            .fold(0i64, i64::wrapping_add)
                    });
                    col.dictionary_page_offset()
                        .map_or(data_page_offset, |dict| dict.min(data_page_offset))
                        .saturating_add(compressed_size / 2)
                }
            }
        }
        Err(_) => row_group.file_offset().unwrap_or(0),
    };

    range.contains(offset)
}

/// Reorders `rg_indices` by per-column `min` statistics over the longest
/// plain-`Column` prefix of `sort_order`, mirroring DataFusion's
/// `PreparedAccessPlan::reorder_by_statistics`.
///
/// The leading column is always sorted ASC by `min` because a subsequent
/// `reverse()` handles `DESC` requests; secondary keys sort relative to the
/// leading direction with pre-flipped null placement when reversing.
pub(crate) fn reorder_row_groups_by_statistics(
    rg_indices: Vec<usize>,
    sort_order: &LexOrdering,
    metadata: &ParquetFile,
    trust_policy: StatisticsTrustPolicy,
) -> Vec<usize> {
    if rg_indices.len() <= 1 {
        return rg_indices;
    }

    let leading_descending = sort_order.first().options.descending;
    let arrow_schema = metadata.arrow_schema();
    let mut sort_columns: Vec<SortColumn> = Vec::with_capacity(sort_order.len());

    for (i, sort_expr) in sort_order.iter().enumerate() {
        let Some(col) = sort_expr.expr.downcast_ref::<Column>() else {
            if i == 0 {
                debug!("Skipping RG reorder: leading sort expr is not a plain column");
            }

            break;
        };

        if arrow_schema.field_with_name(col.name()).is_err() {
            if i == 0 {
                debug!(
                    "Skipping RG reorder: column `{}` not in file schema",
                    col.name()
                );
            }

            break;
        }

        let Ok(converter) = StatisticsConverter::for_name(metadata, col.name()) else {
            break;
        };

        let Ok(mins) = converter
            .with_trust_policy(trust_policy)
            .row_group_mins(&rg_indices)
        else {
            break;
        };

        let options = SortOptions {
            descending: sort_expr.options.descending != leading_descending,
            nulls_first: sort_expr.options.nulls_first != leading_descending,
        };

        sort_columns.push(SortColumn {
            values: mins,
            options: Some(options),
        });
    }

    if sort_columns.is_empty() {
        return rg_indices;
    }

    let Ok(sorted) = lexsort_to_indices(&sort_columns, None) else {
        return rg_indices;
    };

    sorted
        .values()
        .iter()
        .map(|&idx| rg_indices[idx as usize])
        .collect()
}

pub(super) struct PreparedFileOpen {
    pub(super) config: Arc<ScanConfig>,
    pub(super) shared: Arc<ScanSharedState>,
    pub(super) partitioned_file: PartitionedFile,
    pub(super) projection: ProjectionExprs,
    pub(super) options_override: Option<Par1Options>,
    pub(super) file_metrics: Par1FileMetrics,
    pub(super) byte_progress: ByteProgress,
    pub(super) file_pruner: Option<FilePruner>,
    pub(super) predicate_creation_errors: Count,
}

impl PreparedFileOpen {
    #[inline]
    fn options(&self) -> &Par1Options {
        self.options_override
            .as_ref()
            .unwrap_or(&self.config.options)
    }
}

pub(super) enum PlanState {
    PruneFile(Box<PreparedFileOpen>),
    PrepareScan {
        prepared: Box<PreparedFileOpen>,
        metadata: ParquetFile,
    },
}

impl fmt::Debug for PlanState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PruneFile(_) => f.write_str("PruneFile"),
            Self::PrepareScan { .. } => f.write_str("PrepareScan"),
        }
    }
}

/// Per-file [`MorselPlanner`] separating synchronous pruning/planning from
/// asynchronous metadata I/O.
#[derive(Debug)]
pub(crate) struct Par1MorselPlanner {
    pub(super) state: PlanState,
}

impl MorselPlanner for Par1MorselPlanner {
    fn plan(self: Box<Self>) -> Result<Option<MorselPlan>> {
        match self.state {
            PlanState::PruneFile(mut prepared) => {
                if let Some(pruner) = &mut prepared.file_pruner
                    && pruner.should_prune()?
                {
                    prepared
                        .file_metrics
                        .files_ranges_pruned_statistics
                        .add_pruned(1);
                    return Ok(None);
                }

                prepared
                    .file_metrics
                    .files_ranges_pruned_statistics
                    .add_matched(1);

                let global = &prepared.options().table_options().global;
                let load_page_index =
                    global.enable_page_index && prepared.config.predicate.is_some();

                // Fast path: synchronous cache hit avoids an async I/O hop.
                // Files whose footer records no page-index offsets, or whose
                // cached entry retains the tail page-index bytes from initial
                // metadata inspection, complete with zero additional storage I/O.
                if let Some(cache) = &prepared.shared.file_metadata_cache
                    && let Some(cached) =
                        get_cached_metadata(cache.as_ref(), &prepared.partitioned_file.object_meta)
                {
                    let needs_page_index = load_page_index
                        && cached.prepared().page_index().is_none()
                        && footer_has_page_index(cached.prepared());

                    if !needs_page_index || cached.has_tail_page_index() {
                        let schema_opts = prepared.options().to_schema_options()?;
                        let mut metadata = cached.for_schema_options(&schema_opts)?;
                        if needs_page_index
                            && let Some(page_index) = cached.materialize_tail_page_index()?
                        {
                            metadata = metadata.with_page_index(page_index);
                            put_cached_metadata(
                                cache.as_ref(),
                                &prepared.partitioned_file.object_meta,
                                Par1FileMetadata::new(metadata.clone(), schema_opts),
                            );
                        }

                        return Ok(Some(MorselPlan::new().with_planners(vec![Box::new(
                            Self {
                                state: PlanState::PrepareScan { prepared, metadata },
                            },
                        )])));
                    }
                }

                // Cache miss or out-of-tail page-index upgrade: schedule a
                // deduplicated async metadata fetch shared across partitions.
                let io_future = async move {
                    let timer = prepared.file_metrics.metadata_load_time.timer();
                    let metadata = prepared
                        .shared
                        .inflight_metadata
                        .load_deduped(
                            Arc::clone(&prepared.shared.object_store),
                            &prepared.partitioned_file.object_meta,
                            prepared.options(),
                            prepared.shared.file_metadata_cache.as_ref(),
                            load_page_index,
                        )
                        .await?;

                    timer.done();

                    Ok(Box::new(Self {
                        state: PlanState::PrepareScan { prepared, metadata },
                    }) as Box<dyn MorselPlanner>)
                };

                Ok(Some(MorselPlan::new().with_pending_planner(io_future)))
            }
            PlanState::PrepareScan { prepared, metadata } => Ok(build_morsel(*prepared, metadata)?
                .map(|morsel| MorselPlan::new().with_morsels(vec![Box::new(morsel)]))),
        }
    }
}

/// Select row groups and adapt the table's expressions to this file.
fn build_morsel(
    mut prepared: PreparedFileOpen,
    metadata: ParquetFile,
) -> Result<Option<Par1Morsel>> {
    let global = &prepared.options().table_options().global;
    let pushdown_filters = global.pushdown_filters;
    let enable_stats_pruning = global.pruning;
    let enable_page_index = global.enable_page_index;
    let max_in_list_size = global.max_in_list_size;
    let range_assignment = global.row_group_range_assignment;
    let trust_policy = prepared.options().statistics_trust_policy();

    let num_rgs = metadata.num_row_groups();
    if num_rgs == 0 {
        return Ok(None);
    }

    let mut rg_indices: Vec<usize> = match &prepared.partitioned_file.range {
        Some(range) => (0..num_rgs)
            .filter(|&rg| {
                metadata
                    .row_group(rg)
                    .is_ok_and(|rg_meta| row_group_in_range(&rg_meta, range, range_assignment))
            })
            .collect(),
        None => (0..num_rgs).collect(),
    };

    if rg_indices.is_empty() {
        return Ok(None);
    }

    let physical_schema = Arc::clone(metadata.arrow_schema());
    let adapter = FileSchemaAdapter::try_new(
        &prepared.config.table_schema,
        &prepared.partitioned_file.partition_values,
        &physical_schema,
        prepared.config.expr_adapter_factory.as_ref(),
    )?;

    let batch_adapter = adapter.projection(&prepared.projection)?;
    let adapted_predicate = prepared
        .config
        .predicate
        .as_ref()
        .map(|pred| adapter.predicate(pred))
        .transpose()?;

    // Multi-column / complex expression row-group pruning via DataFusion's
    // PruningPredicate before planning any column-chunk I/O.
    if enable_stats_pruning && let Some(pred) = &adapted_predicate {
        let timer = prepared.file_metrics.statistics_eval_time.timer();
        match build_pruning_predicate(
            Arc::clone(pred),
            Arc::clone(&physical_schema),
            max_in_list_size,
        ) {
            Ok(pruning_pred) => {
                let stats = Par1PruningStatistics::for_row_groups(&metadata, rg_indices.clone())
                    .with_trust_policy(trust_policy);

                match pruning_pred.prune(&stats) {
                    Ok(keep_mask) => {
                        let mut kept = Vec::with_capacity(rg_indices.len());
                        let mut pruned_count = 0usize;
                        for (rg, keep) in rg_indices.into_iter().zip(keep_mask) {
                            if keep {
                                kept.push(rg);
                            } else {
                                pruned_count += 1;
                                prepared
                                    .byte_progress
                                    .credit(rg_compressed_bytes(&metadata, rg));
                            }
                        }

                        if pruned_count > 0 {
                            prepared
                                .file_metrics
                                .row_groups_pruned_statistics
                                .add_pruned(pruned_count);
                        }

                        rg_indices = kept;
                    }
                    Err(err) => {
                        debug!("Row-group pruning predicate evaluation failed: {err}");
                        prepared.file_metrics.predicate_evaluation_errors.add(1);
                    }
                }
            }
            Err(err) => {
                debug!("Building row-group pruning predicate failed: {err}");
                prepared.predicate_creation_errors.add(1);
            }
        }
        timer.done();

        if rg_indices.is_empty() {
            return Ok(None);
        }
    }

    // Reorder row groups by column min statistics for TopK / sort pushdown,
    // then reverse when requested.
    if let Some(sort_order) = &prepared.config.sort_order_for_reorder {
        rg_indices =
            reorder_row_groups_by_statistics(rg_indices, sort_order, &metadata, trust_policy);
    }

    if prepared.config.reverse_row_groups {
        rg_indices.reverse();
    }

    // Lower pushdown row filters when enabled. When `pushdown_filters` is
    // disabled, `ParquetScan` runs without row filters so upstream `FilterExec`
    // retains full control while stats and dynamic RG pruning still apply.
    let mut read_opts = prepared
        .options()
        .to_read_options(Some(prepared.config.batch_size))?;

    read_opts = read_opts.with_columns(batch_adapter.reader_projection());

    if let Some(limit) = prepared.config.limit {
        read_opts = read_opts.with_limit(limit);
    }

    let mut has_row_filters = false;
    if pushdown_filters && let Some(pred) = &adapted_predicate {
        let lowered = lower_filters(pred, &metadata)?;
        if lowered.statically_false {
            for &rg in &rg_indices {
                prepared
                    .byte_progress
                    .credit(rg_compressed_bytes(&metadata, rg));
            }
            prepared
                .file_metrics
                .row_groups_pruned_statistics
                .add_pruned(rg_indices.len());
            return Ok(None);
        }

        if !lowered.filters.is_empty() {
            has_row_filters = true;
            read_opts = read_opts.with_filters(lowered.filters);
        }
    }

    // Seed cross-file adaptive feedback without holding the lock across I/O.
    if has_row_filters {
        let seed = prepared
            .shared
            .adaptive_feedback
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default();

        if !seed.is_empty() {
            read_opts = read_opts.with_adaptive_feedback(seed);
        }
    }

    // Build a boundary dynamic RG pruner whenever statistics pruning is
    // enabled and the predicate watches an active dynamic filter. This covers
    // pushdown-disabled scans as well as mixed queries combining native
    // `ScanFilter::Dynamic` conjuncts with multi-column dynamic expressions;
    // `dynamically_skipped` prevents double-counting with `DynamicFilterPruned`.
    let dynamic_rg_pruner = adapted_predicate.as_ref().and_then(|pred| {
        if !enable_stats_pruning {
            return None;
        }

        match DynamicFilterTracking::classify(pred) {
            DynamicFilterTracking::Watching(tracker) => Some(DynamicRgPruner {
                predicate: Arc::clone(pred),
                physical_schema: Arc::clone(&physical_schema),
                max_in_list_size,
                trust_policy,
                tracker,
            }),
            _ => None,
        }
    });

    let plan = ScanPlan {
        store: Arc::clone(&prepared.shared.object_store),
        object: prepared.partitioned_file.object_meta,
        metadata,
        read_options: read_opts,
        row_groups: rg_indices,
        batch_adapter,
        dynamic_rg_pruner,
        adaptive_feedback: Arc::clone(&prepared.shared.adaptive_feedback),
        file_metrics: prepared.file_metrics,
        byte_progress: prepared.byte_progress,
        has_row_filters,
        has_stats_pruning: enable_stats_pruning && adapted_predicate.is_some(),
        has_limit: prepared.config.limit.is_some(),
        enable_page_index,
    };

    Par1Morsel::try_new(plan).map(Some)
}
