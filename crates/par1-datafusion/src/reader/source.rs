//! DataFusion [`FileSource`] implementation backed by `par1`.

use std::cmp::Ordering;
use std::fmt::{self, Formatter};
use std::sync::{Arc, Mutex};

use arrow_schema::Schema;
use datafusion_common::config::{ConfigOptions, TableParquetOptions};
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{Result, ScalarValue, internal_err};
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_stream::FileOpener;
use datafusion_datasource::morsel::Morselizer;
use datafusion_datasource::{PartitionedFile, TableSchema, as_file_source};
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use datafusion_physical_expr::expressions::{Column, DynamicFilterTracking};
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::utils::split_conjunction;
use datafusion_physical_expr::{EquivalenceProperties, ScalarFunctionExpr, conjunction};
use datafusion_physical_expr_adapter::DefaultPhysicalExprAdapterFactory;
use datafusion_physical_expr_common::physical_expr::{PhysicalExpr, fmt_sql};
use datafusion_physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
use datafusion_physical_plan::filter_pushdown::{
    FilterPushdownPropagation, PushedDown, PushedDownPredicate,
};
use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_physical_plan::{DisplayFormatType, SortOrderPushdownResult};
use log::debug;
use object_store::ObjectStore;
use par1_arrow::reader::AdaptiveFeedback;

use crate::options::{Par1Options, reject_table_virtual_columns, validate_options};
use crate::reader::filter::can_pushdown_filter;
use crate::reader::metadata::InFlightMetadataLoads;
use crate::reader::morsel::{Par1Morselizer, ScanConfig, ScanSharedState};
use crate::reader::pruning::build_pruning_predicate;

/// Default rows per batch when [`FileSource::with_batch_size`] was not invoked
/// before [`FileSource::create_morselizer`].
const DEFAULT_BATCH_SIZE: usize = 8192;

/// Reads Parquet files as a stream of Arrow record batches for DataFusion.
///
/// [`Par1Format`](crate::Par1Format) supplies this [`FileSource`] for a table.
/// Build one directly when you already have a table schema and a list of
/// files. The source describes how to read them. [`FileScanConfig`] supplies
/// the files, their partition values, and any byte ranges.
///
/// # How a scan runs
///
/// 1. DataFusion assigns files or file ranges to execution partitions. Each
///    range owns whole row groups so a split file contributes each row once.
/// 2. For each range, the source checks whether partition values and known
///    statistics can rule it out before opening the file. It then loads or
///    reuses [file metadata](crate::Par1FileMetadata) and selects row groups.
/// 3. As the consumer requests batches, par1 requests byte ranges from the
///    object store. It can read filter columns first and defer decoding the
///    other columns until it knows which rows to keep.
/// 4. The source returns batches in the requested projection. Scans sharing
///    this source can reuse measured filter selectivity to order later filters.
///
/// # What a predicate guarantees
///
/// **Pruning** uses statistics, Bloom filters, or page indexes to skip data
/// that cannot match. A retained row group can still contain nonmatching rows.
/// With row filter pushdown disabled, DataFusion keeps the row filter above
/// the scan. A caller building a plan by hand must supply that filter.
///
/// **Row filtering** evaluates each accepted condition during the scan.
/// For `WHERE id > 10 AND a + b < 50`, par1 can evaluate the range on
/// `id` directly and use DataFusion to evaluate `a + b` on a batch.
/// A TopK sort or hash join may tighten a bound while the scan runs. The
/// source keeps the full expression to check rows that pass that bound.
/// Only [`FileSource::exact_filter`] describes conditions every output row
/// satisfies. See [`Par1Options`] for the session and scan settings.
///
/// # Table, file, and output schemas
///
/// Predicates and projections refer to the unprojected table schema, which
/// includes partition columns. Each file can store a different subset or
/// order of columns. With the default expression adapter, the source fills
/// missing columns with nulls, casts compatible types, and substitutes
/// partition values. For example, `SELECT region, id FROM events WHERE id > 10` can
/// read only `id` from a file in the `region=west` partition and return
/// both columns in the requested order.
///
/// # Building a physical plan
///
/// ```
/// use std::sync::Arc;
/// use arrow_schema::{DataType, Field, Schema};
/// use datafusion_datasource::PartitionedFile;
/// use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
/// use datafusion_datasource::source::DataSourceExec;
/// use datafusion_execution::object_store::ObjectStoreUrl;
/// use par1_datafusion::{Par1Options, Par1Source};
///
/// let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
/// let source = Par1Source::new(schema, Par1Options::new());
/// let config = FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
///     .with_file(PartitionedFile::new("events.parquet", 4096))
///     .build();
/// let plan = DataSourceExec::from_data_source(config);
/// ```
#[derive(Clone)]
pub struct Par1Source {
    options: Par1Options,
    metrics: ExecutionPlanMetricsSet,
    table_schema: TableSchema,
    predicate: Option<Arc<dyn PhysicalExpr>>,
    batch_size: Option<usize>,
    metadata_size_hint: Option<usize>,
    projection: ProjectionExprs,
    file_metadata_cache: Option<Arc<FileMetadataCache>>,
    inflight_metadata: Arc<InFlightMetadataLoads>,
    adaptive_feedback: Arc<Mutex<AdaptiveFeedback>>,
    reverse_row_groups: bool,
    sort_order_for_reorder: Option<LexOrdering>,
}

impl fmt::Debug for Par1Source {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("Par1Source")
            .field("table_schema", &self.table_schema)
            .field("predicate", &self.predicate)
            .field("batch_size", &self.batch_size)
            .field("metadata_size_hint", &self.metadata_size_hint)
            .field("reverse_row_groups", &self.reverse_row_groups)
            .field("sort_order_for_reorder", &self.sort_order_for_reorder)
            .finish_non_exhaustive()
    }
}

impl Par1Source {
    /// Creates a new `Par1Source` for `table_schema` configured with `options`.
    #[must_use]
    pub fn new(table_schema: impl Into<TableSchema>, options: Par1Options) -> Self {
        let table_schema = table_schema.into();
        let full_schema = table_schema.table_schema();
        let indices: Vec<usize> = (0..full_schema.fields().len()).collect();
        Self {
            projection: ProjectionExprs::from_indices(&indices, full_schema),
            table_schema,
            options,
            metrics: ExecutionPlanMetricsSet::new(),
            predicate: None,
            batch_size: None,
            metadata_size_hint: None,
            file_metadata_cache: None,
            inflight_metadata: Arc::new(InFlightMetadataLoads::new()),
            adaptive_feedback: Arc::new(Mutex::new(AdaptiveFeedback::new())),
            reverse_row_groups: false,
            sort_order_for_reorder: None,
        }
    }

    /// Returns the [`Par1Options`] governing this scan.
    pub fn options(&self) -> &Par1Options {
        &self.options
    }

    /// Returns the underlying DataFusion [`TableParquetOptions`].
    pub fn table_parquet_options(&self) -> &TableParquetOptions {
        self.options.table_options()
    }

    /// Replaces the underlying [`TableParquetOptions`] after validating them.
    pub fn with_table_parquet_options(
        mut self,
        table_parquet_options: TableParquetOptions,
    ) -> Result<Self> {
        self.options = self.options.with_table_options(table_parquet_options)?;
        self.inflight_metadata = Arc::new(InFlightMetadataLoads::new());
        Ok(self)
    }

    /// Sets the initial tail-read byte hint for footer loading.
    #[must_use]
    pub fn with_metadata_size_hint(mut self, metadata_size_hint: usize) -> Self {
        self.metadata_size_hint = Some(metadata_size_hint);
        self
    }

    /// Replaces the predicate and clears the previous filter feedback.
    ///
    /// Use the unprojected table schema. If row filtering is off, the
    /// predicate only guides pruning and the caller must filter the rows.
    #[must_use]
    pub fn with_predicate(&self, predicate: Arc<dyn PhysicalExpr>) -> Self {
        let mut conf = self.clone();
        conf.predicate = Some(predicate);
        conf.adaptive_feedback = Arc::new(Mutex::new(AdaptiveFeedback::new()));
        conf
    }

    /// Sets the scan's row filter flag. The optimizer also checks the
    /// session flag as described in [`Par1Options`].
    #[must_use]
    pub fn with_pushdown_filters(mut self, pushdown_filters: bool) -> Self {
        self.options = self.options.with_pushdown_filters(pushdown_filters);
        self
    }

    /// Enables or disables adaptive pushdown filter reordering.
    #[must_use]
    pub fn with_reorder_filters(mut self, reorder_filters: bool) -> Self {
        self.options = self.options.with_reorder_filters(reorder_filters);
        self
    }

    /// Enables or disables Parquet page-index loading and pruning.
    #[must_use]
    pub fn with_enable_page_index(mut self, enable_page_index: bool) -> Self {
        self.options = self.options.with_enable_page_index(enable_page_index);
        self
    }

    /// Enables or disables Parquet Bloom-filter row-group pruning on read.
    #[must_use]
    pub fn with_bloom_filter_on_read(mut self, bloom_filter_on_read: bool) -> Self {
        self.options = self.options.with_bloom_filter_on_read(bloom_filter_on_read);
        self
    }

    /// Attaches a DataFusion [`FileMetadataCache`] for reusing decoded Parquet
    /// footers and page indexes across files and splits.
    #[must_use]
    pub fn with_file_metadata_cache(mut self, cache: Arc<FileMetadataCache>) -> Self {
        self.file_metadata_cache = Some(cache);
        self
    }

    /// Returns the configured [`FileMetadataCache`], if any.
    pub fn file_metadata_cache(&self) -> Option<&Arc<FileMetadataCache>> {
        self.file_metadata_cache.as_ref()
    }

    /// Seeds the shared cross-file [`AdaptiveFeedback`] pool for this scan.
    #[must_use]
    pub fn with_adaptive_feedback(mut self, feedback: AdaptiveFeedback) -> Self {
        self.adaptive_feedback = Arc::new(Mutex::new(feedback));
        self
    }

    /// Snapshots the current cross-file [`AdaptiveFeedback`] accumulated by
    /// this scan.
    pub fn adaptive_feedback(&self) -> AdaptiveFeedback {
        self.adaptive_feedback
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Returns the maximum `IN (...)` list size eligible for statistics
    /// pruning.
    pub fn max_in_list_size(&self) -> usize {
        self.options.max_in_list_size()
    }

    pub(crate) fn pushdown_filters(&self) -> bool {
        self.options.pushdown_filters()
    }
}

impl From<Par1Source> for Arc<dyn FileSource> {
    fn from(source: Par1Source) -> Self {
        as_file_source(source)
    }
}

impl FileSource for Par1Source {
    fn create_file_opener(
        &self,
        _object_store: Arc<dyn ObjectStore>,
        _base_config: &FileScanConfig,
        _partition: usize,
    ) -> Result<Arc<dyn FileOpener>> {
        internal_err!(
            "Par1Source::create_file_opener called; Par1Source uses the Morselizer API via create_morselizer"
        )
    }

    fn create_morselizer(
        &self,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        partition: usize,
    ) -> Result<Box<dyn Morselizer>> {
        validate_options(self.options.table_options())?;
        reject_table_virtual_columns(&self.table_schema)?;

        let expr_adapter_factory = base_config
            .expr_adapter_factory
            .clone()
            .unwrap_or_else(|| Arc::new(DefaultPhysicalExprAdapterFactory));

        let config = Arc::new(ScanConfig {
            table_schema: self.table_schema.clone(),
            projection: self.projection.clone(),
            predicate: self.predicate.clone(),
            batch_size: self.batch_size.unwrap_or(DEFAULT_BATCH_SIZE),
            limit: base_config.limit,
            options: self.options.clone(),
            metadata_size_hint: self.metadata_size_hint,
            expr_adapter_factory,
            reverse_row_groups: self.reverse_row_groups,
            sort_order_for_reorder: self.sort_order_for_reorder.clone(),
        });

        let shared = Arc::new(ScanSharedState {
            object_store,
            file_metadata_cache: self.file_metadata_cache.clone(),
            inflight_metadata: Arc::clone(&self.inflight_metadata),
            adaptive_feedback: Arc::clone(&self.adaptive_feedback),
        });

        Ok(Box::new(Par1Morselizer {
            partition_index: partition,
            config,
            shared,
            metrics: self.metrics.clone(),
        }))
    }

    fn reorder_files(&self, files: Vec<PartitionedFile>) -> Vec<PartitionedFile> {
        reorder_files_by_min_statistics(
            files,
            self.sort_order_for_reorder.as_ref(),
            self.reverse_row_groups,
            self.table_schema.table_schema(),
        )
    }

    fn table_schema(&self) -> &TableSchema {
        &self.table_schema
    }

    fn with_batch_size(&self, batch_size: usize) -> Arc<dyn FileSource> {
        let mut conf = self.clone();
        conf.batch_size = Some(batch_size);
        Arc::new(conf)
    }

    fn filter(&self) -> Option<Arc<dyn PhysicalExpr>> {
        self.predicate.clone()
    }

    /// Returns only the conjuncts guaranteed to be enforced on every emitted
    /// row. When `pushdown_filters` is disabled, returns `None` because the
    /// predicate is used only for pruning.
    fn exact_filter(&self) -> Option<Arc<dyn PhysicalExpr>> {
        if !self.pushdown_filters() {
            return None;
        }

        let predicate = self.predicate.as_ref()?;
        let pushable_schema = self.table_schema.schema_without_virtual_columns();
        let exact: Vec<Arc<dyn PhysicalExpr>> = split_conjunction(predicate)
            .into_iter()
            .filter(|expr| can_pushdown_filter(expr, pushable_schema))
            .cloned()
            .collect();

        (!exact.is_empty()).then(|| conjunction(exact))
    }

    fn projection(&self) -> Option<&ProjectionExprs> {
        Some(&self.projection)
    }

    fn metrics(&self) -> &ExecutionPlanMetricsSet {
        &self.metrics
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "FileSource::file_type trait signature ties lifetime to &self"
    )]
    fn file_type(&self) -> &str {
        "parquet"
    }

    fn fmt_extra(&self, t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                if let Some(predicate) = self.filter() {
                    write!(f, ", predicate={predicate}")?;
                }

                if let Some(sort_order) = &self.sort_order_for_reorder {
                    write!(f, ", sort_order_for_reorder=[{sort_order}]")?;
                }

                if self.reverse_row_groups {
                    write!(f, ", reverse_row_groups=true")?;
                }

                if let Some(predicate) = self.filter()
                    && DynamicFilterTracking::classify(&predicate).contains_dynamic_filter()
                {
                    write!(f, ", dynamic_rg_pruning=eligible")?;
                }

                if let Some(predicate) = &self.predicate
                    && let Ok(pruning_pred) = build_pruning_predicate(
                        Arc::clone(predicate),
                        Arc::clone(self.table_schema.table_schema()),
                        self.max_in_list_size(),
                    )
                {
                    let mut guarantees: Vec<String> = pruning_pred
                        .literal_guarantees()
                        .iter()
                        .map(ToString::to_string)
                        .collect();

                    guarantees.sort();
                    write!(
                        f,
                        ", pruning_predicate={}, required_guarantees=[{}]",
                        pruning_pred.predicate_expr(),
                        guarantees.join(", ")
                    )?;
                }
            }
            DisplayFormatType::TreeRender => {
                if let Some(predicate) = self.filter() {
                    writeln!(f, "predicate={}", fmt_sql(predicate.as_ref()))?;
                }
            }
        }
        Ok(())
    }

    fn try_pushdown_filters(
        &self,
        filters: Vec<Arc<dyn PhysicalExpr>>,
        config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn FileSource>>> {
        let pushable_schema = self.table_schema.schema_without_virtual_columns();
        let pushdown_filters = self.pushdown_filters() || config.execution.parquet.pushdown_filters;

        let classified: Vec<PushedDownPredicate> = filters
            .into_iter()
            .map(|filter| {
                if can_pushdown_filter(&filter, pushable_schema) {
                    PushedDownPredicate::supported(filter)
                } else {
                    PushedDownPredicate::unsupported(filter)
                }
            })
            .collect();

        if classified
            .iter()
            .all(|entry| matches!(entry.discriminant, PushedDown::No))
        {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                vec![PushedDown::No; classified.len()],
            ));
        }

        let allowed: Vec<Arc<dyn PhysicalExpr>> = classified
            .iter()
            .filter_map(|entry| match entry.discriminant {
                PushedDown::Yes => Some(Arc::clone(&entry.predicate)),
                PushedDown::No => None,
            })
            .collect();

        let mut source = self.clone();
        source.predicate = Some(conjunction(
            source.predicate.take().into_iter().chain(allowed),
        ));
        source = source.with_pushdown_filters(pushdown_filters);
        source.adaptive_feedback = Arc::new(Mutex::new(AdaptiveFeedback::new()));
        let updated: Arc<dyn FileSource> = Arc::new(source);

        // With pushdown disabled the filters are kept only for pruning.
        let results = if pushdown_filters {
            classified.iter().map(|entry| entry.discriminant).collect()
        } else {
            vec![PushedDown::No; classified.len()]
        };

        Ok(
            FilterPushdownPropagation::with_parent_pushdown_result(results)
                .with_updated_node(updated),
        )
    }

    fn try_pushdown_sort(
        &self,
        order: &[PhysicalSortExpr],
        eq_properties: &EquivalenceProperties,
    ) -> Result<SortOrderPushdownResult<Arc<dyn FileSource>>> {
        if order.is_empty() {
            return Ok(SortOrderPushdownResult::Unsupported);
        }

        if eq_properties.ordering_satisfy(order.iter().cloned())? {
            return Ok(SortOrderPushdownResult::Exact {
                inner: Arc::new(self.clone()) as Arc<dyn FileSource>,
            });
        }

        // Preserve outer `SortExec`'s `sort_prefix` optimization when the
        // source already satisfies a non-empty proper prefix of `order`.
        for prefix_len in 1..order.len() {
            if eq_properties.ordering_satisfy(order[..prefix_len].iter().cloned())? {
                return Ok(SortOrderPushdownResult::Unsupported);
            }
        }

        let reversed_eq_properties = {
            let mut reversed = eq_properties.clone();
            reversed.clear_orderings();
            let reversed_orderings: Vec<Vec<PhysicalSortExpr>> = eq_properties
                .oeq_class()
                .iter()
                .map(|ordering| ordering.iter().map(PhysicalSortExpr::reverse).collect())
                .collect();

            reversed.add_orderings(reversed_orderings);
            reversed
        };

        let reversed_satisfies = reversed_eq_properties.ordering_satisfy(order.iter().cloned())?;

        let sort_order = LexOrdering::new(order.iter().cloned());
        let column_in_file_schema = sort_order.as_ref().is_some_and(|lex| {
            lex.first()
                .expr
                .downcast_ref::<Column>()
                .is_some_and(|col| {
                    self.table_schema
                        .file_schema()
                        .field_with_name(col.name())
                        .is_ok()
                })
        });

        if !column_in_file_schema && !reversed_satisfies {
            return Ok(SortOrderPushdownResult::Unsupported);
        }

        let mut new_source = self.clone();
        new_source.reverse_row_groups = !column_in_file_schema
            || sort_order
                .as_ref()
                .is_some_and(|lex| lex.first().options.descending);
        new_source.sort_order_for_reorder = sort_order;
        Ok(SortOrderPushdownResult::Inexact {
            inner: Arc::new(new_source) as Arc<dyn FileSource>,
        })
    }

    fn try_pushdown_projection(
        &self,
        projection: &ProjectionExprs,
    ) -> Result<Option<Arc<dyn FileSource>>> {
        if !self.table_schema.virtual_columns().is_empty() {
            return Ok(None);
        }

        for proj_expr in projection.iter() {
            if references_virtual_file_row_index(&proj_expr.expr)? {
                return Ok(None);
            }
        }
        let mut source = self.clone();
        source.projection = self.projection.try_merge(projection)?;
        Ok(Some(Arc::new(source)))
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        datafusion_physical_plan::apply_expression_roots(
            self.predicate
                .iter()
                .chain(self.projection.iter().map(|proj_expr| &proj_expr.expr)),
            f,
        )
    }
}

/// Returns `true` if `expr` references the `file_row_index` virtual scalar
/// function.
fn references_virtual_file_row_index(expr: &Arc<dyn PhysicalExpr>) -> Result<bool> {
    expr.exists(|node| {
        Ok(node
            .downcast_ref::<ScalarFunctionExpr>()
            .is_some_and(|func| func.name() == "file_row_index"))
    })
}

/// Reorders files lexicographically by per-column `min` statistics over the
/// longest plain-`Column` prefix of `sort_order`, mirroring DataFusion's
/// `reorder_files_by_min_statistics`.
fn reorder_files_by_min_statistics(
    mut files: Vec<PartitionedFile>,
    sort_order: Option<&LexOrdering>,
    reverse_row_groups: bool,
    table_schema: &Schema,
) -> Vec<PartitionedFile> {
    let sort_keys = extract_topk_sort_keys(sort_order, reverse_row_groups);
    if sort_keys.is_empty() {
        return files;
    }

    let mut keys: Vec<(usize, bool)> = Vec::with_capacity(sort_keys.len());
    for (col_name, descending) in &sort_keys {
        match table_schema.index_of(col_name) {
            Ok(idx) => keys.push((idx, *descending)),
            Err(_) if keys.is_empty() => return files,
            Err(_) => break,
        }
    }

    files.sort_by(|a, b| {
        keys.iter()
            .map(|&(col_idx, descending)| {
                match (file_min_value(a, col_idx), file_min_value(b, col_idx)) {
                    (Some(va), Some(vb)) => {
                        let cmp = va.partial_cmp(vb).unwrap_or(Ordering::Equal);
                        if descending { cmp.reverse() } else { cmp }
                    }
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => Ordering::Equal,
                }
            })
            .find(|ord| ord.is_ne())
            .unwrap_or(Ordering::Equal)
    });

    debug!(
        "Reordered {} files by lexicographic min of {sort_keys:?}",
        files.len()
    );
    files
}

fn extract_topk_sort_keys(
    sort_order: Option<&LexOrdering>,
    reverse_row_groups: bool,
) -> Vec<(String, bool)> {
    let Some(sort_order) = sort_order else {
        return Vec::new();
    };

    let leading_descending = sort_order.first().options.descending;
    let mut keys = Vec::with_capacity(sort_order.len());
    for sort_expr in sort_order {
        let Some(col) = sort_expr.expr.downcast_ref::<Column>() else {
            break;
        };

        let relative_desc = sort_expr.options.descending != leading_descending;
        keys.push((col.name().to_string(), reverse_row_groups != relative_desc));
    }
    keys
}

fn file_min_value(file: &PartitionedFile, col_idx: usize) -> Option<&ScalarValue> {
    file.statistics
        .as_ref()?
        .column_statistics
        .get(col_idx)?
        .min_value
        .get_value()
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<Par1Source>();
};

#[cfg(all(test, feature = "writer"))]
mod tests {
    use arrow_array::{Array, Int32Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef, SortOptions};
    use bytes::Bytes;
    use datafusion_common::Statistics;
    use datafusion_common::stats::Precision;
    use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
    use datafusion_datasource::source::DataSourceExec;
    use datafusion_execution::TaskContext;
    use datafusion_execution::object_store::ObjectStoreUrl;
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{BinaryExpr, DynamicFilterPhysicalExpr, col, lit};
    use datafusion_physical_plan::ExecutionPlan;
    use futures::StreamExt;
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use object_store::{ObjectStore, ObjectStoreExt};
    use par1_arrow::writer::{ParquetWriter, WriteOptions};

    use super::*;

    fn schema_ab() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]))
    }

    fn sort_expr(schema: &SchemaRef, name: &str, descending: bool) -> PhysicalSortExpr {
        PhysicalSortExpr {
            expr: col(name, schema).unwrap(),
            options: SortOptions {
                descending,
                nulls_first: false,
            },
        }
    }

    #[test]
    fn exact_filter_respects_pushdown_flag_and_excludes_virtual_columns() {
        let file_schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let virt: FieldRef = Arc::new(Field::new("row_number", DataType::Int64, false));
        let table_schema = TableSchema::builder(Arc::clone(&file_schema))
            .with_virtual_columns(vec![virt])
            .build();

        let full = table_schema.table_schema();

        let f_file: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("a", full).unwrap(),
            Operator::Eq,
            lit(7i32),
        ));

        let f_virt: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("row_number", full).unwrap(),
            Operator::Eq,
            lit(2i64),
        ));

        let combined = conjunction([Arc::clone(&f_file), Arc::clone(&f_virt)]);

        // When pushdown_filters is false, exact_filter must return None.
        let src_off = Par1Source::new(table_schema.clone(), Par1Options::new())
            .with_pushdown_filters(false)
            .with_predicate(Arc::clone(&combined));

        assert!(src_off.exact_filter().is_none());

        // When pushdown_filters is true, exact_filter keeps only non-virtual conjuncts.
        let src_on = Par1Source::new(table_schema, Par1Options::new())
            .with_pushdown_filters(true)
            .with_predicate(combined);

        let exact = src_on
            .exact_filter()
            .expect("file-column conjunct must remain");

        assert_eq!(exact.to_string(), f_file.to_string());
    }

    #[test]
    fn try_pushdown_filters_rejects_virtual_columns_and_honors_toggle() {
        let file_schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let virt: FieldRef = Arc::new(Field::new("row_number", DataType::Int64, false));
        let table_schema = TableSchema::builder(file_schema)
            .with_virtual_columns(vec![virt])
            .build();

        let full = table_schema.table_schema();

        let pushable: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("a", full).unwrap(),
            Operator::Gt,
            lit(10i32),
        ));

        let virtual_only: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("row_number", full).unwrap(),
            Operator::Eq,
            lit(1i64),
        ));

        let mixed: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::clone(&pushable),
            Operator::Or,
            Arc::clone(&virtual_only),
        ));

        let config = ConfigOptions::default();

        // Pushdown enabled (Par1Options::new default): pushable=Yes, virtual/mixed=No.
        let src_on = Par1Source::new(table_schema.clone(), Par1Options::new());
        let prop_on = src_on
            .try_pushdown_filters(
                vec![
                    Arc::clone(&pushable),
                    Arc::clone(&virtual_only),
                    Arc::clone(&mixed),
                ],
                &config,
            )
            .unwrap();

        assert!(matches!(prop_on.filters[0], PushedDown::Yes));
        assert!(matches!(prop_on.filters[1], PushedDown::No));
        assert!(matches!(prop_on.filters[2], PushedDown::No));
        assert!(prop_on.updated_node.is_some());

        // Pushdown disabled: reports No for all filters but updates predicate for pruning.
        let src_off =
            Par1Source::new(table_schema, Par1Options::new()).with_pushdown_filters(false);

        let prop_off = src_off
            .try_pushdown_filters(vec![Arc::clone(&pushable)], &config)
            .unwrap();

        assert!(matches!(prop_off.filters[0], PushedDown::No));
        let updated = prop_off.updated_node.expect("predicate stored for pruning");
        assert!(updated.filter().is_some());
        assert!(updated.exact_filter().is_none());

        // A session can still request exact pushdown on this same source.
        let mut session = config;
        session.execution.parquet.pushdown_filters = true;
        let result = src_off
            .try_pushdown_filters(vec![pushable], &session)
            .unwrap();

        assert!(matches!(result.filters[0], PushedDown::Yes));
        assert!(result.updated_node.unwrap().exact_filter().is_some());
    }

    #[test]
    fn try_pushdown_sort_covers_exact_prefix_unsupported_and_inexact() {
        let schema = schema_ab();
        let src = Par1Source::new(Arc::clone(&schema), Par1Options::new());

        // 1. Exact: natural ordering already satisfies [a ASC].
        let mut eq = EquivalenceProperties::new(Arc::clone(&schema));
        eq.add_ordering([sort_expr(&schema, "a", false)]);
        let res_exact = src
            .try_pushdown_sort(&[sort_expr(&schema, "a", false)], &eq)
            .unwrap();

        assert!(matches!(res_exact, SortOrderPushdownResult::Exact { .. }));

        // 2. Proper prefix: natural ordering [a ASC] is a proper prefix of [a ASC, b DESC] -> Unsupported.
        let res_prefix = src
            .try_pushdown_sort(
                &[
                    sort_expr(&schema, "a", false),
                    sort_expr(&schema, "b", true),
                ],
                &eq,
            )
            .unwrap();

        assert!(matches!(res_prefix, SortOrderPushdownResult::Unsupported));

        // 3. Inexact DESC: column in file schema -> sort_order_for_reorder set, reverse_row_groups = true.
        let empty_eq = EquivalenceProperties::new(Arc::clone(&schema));
        let res_desc = src
            .try_pushdown_sort(&[sort_expr(&schema, "a", true)], &empty_eq)
            .unwrap();

        let SortOrderPushdownResult::Inexact { inner } = res_desc else {
            panic!("expected Inexact for DESC column sort");
        };

        let downcast = inner.downcast_ref::<Par1Source>().unwrap();
        assert!(downcast.reverse_row_groups);
        assert!(downcast.sort_order_for_reorder.is_some());

        // 4. Inexact ASC: column in file schema -> sort_order_for_reorder set, reverse_row_groups = false.
        let res_asc = src
            .try_pushdown_sort(&[sort_expr(&schema, "a", false)], &empty_eq)
            .unwrap();

        let SortOrderPushdownResult::Inexact { inner } = res_asc else {
            panic!("expected Inexact for ASC column sort");
        };

        let downcast = inner.downcast_ref::<Par1Source>().unwrap();
        assert!(!downcast.reverse_row_groups);
        assert!(downcast.sort_order_for_reorder.is_some());
    }

    #[test]
    fn apply_expressions_visits_predicate_and_projection() {
        let schema = schema_ab();
        let dyn_pred = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));

        let dyn_id = dyn_pred.expression_id();

        let src = Par1Source::new(Arc::clone(&schema), Par1Options::new())
            .with_predicate(Arc::clone(&dyn_pred) as Arc<dyn PhysicalExpr>);

        let mut seen_predicate = false;
        let mut seen_projection_count = 0usize;
        src.apply_expressions(&mut |expr| {
            if expr.expression_id() == dyn_id {
                seen_predicate = true;
            } else {
                seen_projection_count += 1;
            }

            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();

        assert!(seen_predicate, "predicate dynamic filter must be visited");
        assert_eq!(
            seen_projection_count, 2,
            "both projection exprs must be visited"
        );
    }

    #[test]
    fn reorder_files_and_fmt_extra_surface_sort_and_dynamic_markers() {
        let schema = schema_ab();
        let make_file = |name: &str, min_a: Option<i32>| {
            let mut file = PartitionedFile::new(name.to_string(), 100);
            if let Some(v) = min_a {
                let mut stats = Statistics::new_unknown(&schema);
                stats.column_statistics[0].min_value =
                    Precision::Exact(ScalarValue::Int32(Some(v)));
                file.statistics = Some(Arc::new(stats));
            }

            file
        };

        let dyn_pred = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema).unwrap()],
            lit(true),
        ));

        let src = Par1Source::new(Arc::clone(&schema), Par1Options::new()).with_predicate(dyn_pred);
        let empty_eq = EquivalenceProperties::new(Arc::clone(&schema));
        let SortOrderPushdownResult::Inexact { inner } = src
            .try_pushdown_sort(&[sort_expr(&schema, "a", true)], &empty_eq)
            .unwrap()
        else {
            panic!("expected Inexact");
        };

        // DESC reorder: highest min first, missing stats last.
        let reordered = inner.reorder_files(vec![
            make_file("no_stats.parquet", None),
            make_file("mid.parquet", Some(20)),
            make_file("high.parquet", Some(50)),
            make_file("low.parquet", Some(5)),
        ]);

        let names: Vec<String> = reordered
            .iter()
            .map(|f| f.object_meta.location.to_string())
            .collect();

        assert_eq!(
            names,
            vec![
                "high.parquet",
                "mid.parquet",
                "low.parquet",
                "no_stats.parquet"
            ]
        );

        struct DisplayWrapper<'a>(&'a dyn FileSource);
        impl fmt::Display for DisplayWrapper<'_> {
            fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
                self.0.fmt_extra(DisplayFormatType::Default, f)
            }
        }
        let rendered = format!("{}", DisplayWrapper(inner.as_ref()));
        assert!(
            rendered.contains("sort_order_for_reorder=[a@0 DESC"),
            "unexpected fmt_extra output: {rendered}"
        );
        assert!(rendered.contains("reverse_row_groups=true"));
        assert!(rendered.contains("dynamic_rg_pruning=eligible"));
    }

    #[test]
    fn try_pushdown_projection_and_error_guards() {
        let schema = schema_ab();
        let src = Par1Source::new(Arc::clone(&schema), Par1Options::new());

        // Merge projection down to column `b`.
        let proj = ProjectionExprs::from_indices(&[1], &schema);
        let pushed = src
            .try_pushdown_projection(&proj)
            .unwrap()
            .expect("projection pushdown must succeed");

        let projected_schema = pushed
            .projection()
            .unwrap()
            .project_schema(&schema)
            .unwrap();

        assert_eq!(projected_schema.fields().len(), 1);
        assert_eq!(projected_schema.field(0).name(), "b");

        // Virtual column schema declines projection pushdown and rejects morselizer creation.
        let virt: FieldRef = Arc::new(Field::new("row_number", DataType::Int64, false));
        let virt_schema = TableSchema::builder(Arc::clone(&schema))
            .with_virtual_columns(vec![virt])
            .build();

        let virt_src = Par1Source::new(virt_schema, Par1Options::new());
        assert!(virt_src.try_pushdown_projection(&proj).unwrap().is_none());

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let url = ObjectStoreUrl::parse("memory://").unwrap();
        let base_cfg = FileScanConfigBuilder::new(url, Arc::new(virt_src.clone())).build();
        assert!(
            virt_src
                .create_file_opener(Arc::clone(&store), &base_cfg, 0)
                .is_err()
        );
        assert!(
            virt_src.create_morselizer(store, &base_cfg, 0).is_err(),
            "virtual columns must be rejected by create_morselizer"
        );
    }

    #[tokio::test]
    async fn datasource_exec_end_to_end_with_par1_source() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("label", DataType::Utf8, false),
        ]));

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(StringArray::from(vec!["a", "b", "c", "d", "e"])),
            ],
        )
        .unwrap();

        let mut buf = Vec::new();
        let mut writer =
            ParquetWriter::try_new_with(&mut buf, Arc::clone(&schema), WriteOptions::new())
                .unwrap();

        writer.write(&batch).unwrap();
        writer.finish().unwrap();

        let bytes = Bytes::from(buf);

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("sample.parquet");
        let size = bytes.len() as u64;
        store.put(&path, bytes.into()).await.unwrap();

        let pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("id", &schema).unwrap(),
            Operator::GtEq,
            lit(3i32),
        ));

        let source = Par1Source::new(Arc::clone(&schema), Par1Options::new()).with_predicate(pred);
        assert_eq!(source.file_type(), "parquet");

        let url = ObjectStoreUrl::parse("memory://").unwrap();
        let config = FileScanConfigBuilder::new(url.clone(), Arc::new(source))
            .with_file(PartitionedFile::new("sample.parquet", size))
            .with_projection_indices(Some(vec![1]))
            .unwrap()
            .build();

        let exec = DataSourceExec::from_data_source(config);

        let task_ctx = Arc::new(TaskContext::default());
        task_ctx
            .runtime_env()
            .register_object_store(url.as_ref(), store);

        let mut stream = exec.execute(0, task_ctx).unwrap();
        let mut labels = Vec::new();
        while let Some(batch) = stream.next().await {
            let batch = batch.unwrap();
            assert_eq!(batch.num_columns(), 1);
            let arr = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();

            for i in 0..arr.len() {
                labels.push(arr.value(i).to_string());
            }
        }
        assert_eq!(labels, vec!["c", "d", "e"]);
    }
}
