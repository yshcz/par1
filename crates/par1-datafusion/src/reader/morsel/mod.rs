//! Morsel-driven Parquet scan planner and async `ParquetScan` execution loop.

mod driver;
mod planner;
#[cfg(all(test, feature = "writer"))]
mod tests;

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use datafusion_common::{Result, ScalarValue};
use datafusion_datasource::morsel::{MorselPlanner, Morselizer};
use datafusion_datasource::{PartitionedFile, TableSchema};
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr_adapter::rewrite::rewrite_input_file_name_in_projection;
use datafusion_physical_expr_adapter::{
    PhysicalExprAdapterFactory, replace_columns_with_literals_keeping_metadata,
};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use datafusion_physical_expr_common::sort_expr::LexOrdering;
use datafusion_physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricCategory};
use datafusion_pruning::FilePruner;
use object_store::ObjectStore;
use par1_arrow::reader::AdaptiveFeedback;

use crate::options::Par1Options;
use crate::reader::metadata::InFlightMetadataLoads;
use crate::reader::metrics::{ByteProgress, Par1FileMetrics};
use crate::reader::pruning::sanitize_expr_for_pruning;

use driver::Par1Morsel;
#[cfg(all(test, feature = "writer"))]
use planner::row_group_in_range;
use planner::{Par1MorselPlanner, PlanState, PreparedFileOpen};

/// Immutable query-wide scan settings shared across all files in a partition.
#[derive(Clone)]
pub(crate) struct ScanConfig {
    pub(crate) table_schema: TableSchema,
    pub(crate) projection: ProjectionExprs,
    pub(crate) predicate: Option<Arc<dyn PhysicalExpr>>,
    pub(crate) batch_size: usize,
    pub(crate) limit: Option<usize>,
    pub(crate) options: Par1Options,
    pub(crate) metadata_size_hint: Option<usize>,
    pub(crate) expr_adapter_factory: Arc<dyn PhysicalExprAdapterFactory>,
    pub(crate) reverse_row_groups: bool,
    pub(crate) sort_order_for_reorder: Option<LexOrdering>,
}

/// Cross-file shared caches, feedback, and I/O resources for a scan.
#[derive(Clone)]
pub(crate) struct ScanSharedState {
    pub(crate) object_store: Arc<dyn ObjectStore>,
    pub(crate) file_metadata_cache: Option<Arc<FileMetadataCache>>,
    pub(crate) inflight_metadata: Arc<InFlightMetadataLoads>,
    pub(crate) adaptive_feedback: Arc<Mutex<AdaptiveFeedback>>,
}

pub(crate) struct Par1Morselizer {
    pub(crate) partition_index: usize,
    pub(crate) config: Arc<ScanConfig>,
    pub(crate) shared: Arc<ScanSharedState>,
    pub(crate) metrics: ExecutionPlanMetricsSet,
}

impl fmt::Debug for Par1Morselizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Par1Morselizer")
            .field("partition_index", &self.partition_index)
            .field("batch_size", &self.config.batch_size)
            .field("limit", &self.config.limit)
            .field("reverse_row_groups", &self.config.reverse_row_groups)
            .finish_non_exhaustive()
    }
}

impl Morselizer for Par1Morselizer {
    fn plan_file(&self, file: PartitionedFile) -> Result<Box<dyn MorselPlanner>> {
        let prepared = self.prepare_file(file)?;
        Ok(Box::new(Par1MorselPlanner {
            state: PlanState::PruneFile(Box::new(prepared)),
        }))
    }
}

impl Par1Morselizer {
    fn prepare_file(&self, file: PartitionedFile) -> Result<PreparedFileOpen> {
        let config = &self.config;
        let file_name = file.object_meta.location.to_string();
        let file_metrics = Par1FileMetrics::new(self.partition_index, &file_name, &self.metrics);

        // Create ByteProgress before fallible open stages so errors and early
        // pruning credit the range's effective size on drop.
        let byte_progress = ByteProgress::new(
            file.effective_size(),
            Par1FileMetrics::bytes_processed_counter(
                &self.metrics,
                self.partition_index,
                &file_name,
            ),
        );

        let options_override = file
            .metadata_size_hint
            .or(config.metadata_size_hint)
            .filter(|&hint| config.options.metadata_size_hint() != Some(hint))
            .map(|hint| config.options.clone().with_metadata_size_hint(Some(hint)));

        let projection =
            rewrite_input_file_name_in_projection(config.projection.clone(), &file_name)?;

        let predicate_creation_errors = MetricBuilder::new(&self.metrics)
            .with_category(MetricCategory::Rows)
            .global_counter("num_predicate_creation_errors");

        // Fold partition columns into a temporary copy of the predicate so
        // `FilePruner` can prune partition-only expressions before footer I/O.
        let file_pruner_predicate = config
            .predicate
            .as_ref()
            .map(|pred| {
                let partition_map: HashMap<String, ScalarValue> = config
                    .table_schema
                    .table_partition_cols()
                    .iter()
                    .zip(file.partition_values.iter())
                    .map(|(field, val)| (field.name().clone(), val.clone()))
                    .collect();

                if partition_map.is_empty() {
                    Ok(Arc::clone(pred))
                } else {
                    replace_columns_with_literals_keeping_metadata(
                        Arc::clone(pred),
                        &partition_map,
                        config.table_schema.table_schema(),
                    )
                }
            })
            .transpose()?;

        let file_pruner = match file_pruner_predicate {
            Some(pred) if config.options.pruning() => {
                let sanitized =
                    sanitize_expr_for_pruning(pred, config.table_schema.file_schema().as_ref())?;

                FilePruner::try_new(
                    sanitized,
                    config.table_schema.file_schema(),
                    &file,
                    predicate_creation_errors.clone(),
                )
            }
            _ => None,
        };

        Ok(PreparedFileOpen {
            config: Arc::clone(&self.config),
            shared: Arc::clone(&self.shared),
            partitioned_file: file,
            projection,
            options_override,
            file_metrics,
            byte_progress,
            file_pruner,
            predicate_creation_errors,
        })
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    const fn assert_send<T: Send + 'static>() {}

    assert_send_sync::<ScanConfig>();
    assert_send_sync::<ScanSharedState>();
    assert_send_sync::<Par1Morselizer>();
    assert_send::<Par1MorselPlanner>();
    assert_send::<Par1Morsel>();
};
