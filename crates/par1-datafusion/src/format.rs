//! DataFusion [`FileFormat`] and [`FileFormatFactory`] backed by `par1`.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion_common::config::TableParquetOptions;
use datafusion_common::parsers::CompressionTypeVariant;
use datafusion_common::{DEFAULT_PARQUET_EXTENSION, DataFusionError, GetExt, Result, Statistics};
use datafusion_datasource::TableSchema;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_compression_type::FileCompressionType;
use datafusion_datasource::file_format::{FileFormat, FileFormatFactory, FileMeta};
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_sink_config::FileSinkConfig;
use datafusion_datasource::source::DataSourceExec;
use datafusion_physical_expr_common::sort_expr::{LexOrdering, LexRequirement};
use datafusion_physical_plan::ExecutionPlan;
use datafusion_session::Session;
use object_store::{ObjectMeta, ObjectStore};

use crate::options::{Par1Options, reject_table_virtual_columns, validate_options};

/// Creates a [`Par1Format`] when DataFusion resolves the `parquet` format.
///
/// Use [`Self::new`] to read the current session defaults each time DataFusion
/// creates a format. Use [`Self::with_options`] for a fixed base configuration.
/// In both cases the factory applies the statement's format options last.
/// Changing the session later leaves previously created formats intact.
#[derive(Debug, Clone, Default)]
pub struct Par1FormatFactory {
    options: Option<Par1Options>,
}

impl Par1FormatFactory {
    /// Creates a factory that inherits each session's `TableParquetOptions`
    /// when [`FileFormatFactory::create`] is called.
    #[must_use]
    pub fn new() -> Self {
        Self { options: None }
    }

    /// Creates a factory with explicit base [`Par1Options`].
    #[must_use]
    pub fn with_options(options: Par1Options) -> Self {
        Self {
            options: Some(options),
        }
    }

    /// Creates a factory from explicit DataFusion [`TableParquetOptions`],
    /// validating that no unsupported options are enabled.
    pub fn try_with_table_options(options: TableParquetOptions) -> Result<Self> {
        Ok(Self::with_options(Par1Options::try_from_table_options(
            options,
        )?))
    }

    /// Returns the explicit base [`Par1Options`], if configured.
    #[must_use]
    pub fn options(&self) -> Option<&Par1Options> {
        self.options.as_ref()
    }
}

impl GetExt for Par1FormatFactory {
    fn get_ext(&self) -> String {
        // Strip the leading dot: ".parquet" -> "parquet".
        DEFAULT_PARQUET_EXTENSION[1..].to_string()
    }
}

impl FileFormatFactory for Par1FormatFactory {
    fn create(
        &self,
        state: &dyn Session,
        format_options: &HashMap<String, String>,
    ) -> Result<Arc<dyn FileFormat>> {
        let mut options = match &self.options {
            Some(explicit) => explicit.clone(),
            None => Par1Options::try_from_table_options(state.default_table_options().parquet)?,
        };

        options.apply_format_options(format_options)?;
        Ok(Arc::new(Par1Format::with_options(options)))
    }

    fn default(&self) -> Arc<dyn FileFormat> {
        let options = self.options.clone().unwrap_or_default();
        Arc::new(Par1Format::with_options(options))
    }
}

/// Parquet settings and planning for a table or write operation.
///
/// A [`Par1FormatFactory`] creates this [`FileFormat`] for SQL. You can also
/// pass one to a `ListingTable` to configure a single table independently.
///
/// For reads, the format merges file schemas and reports statistics and
/// ordering when available. DataFusion uses these to plan a scan with a
/// `Par1Source`. For writes, the format validates the output settings and
/// builds a plan with a `Par1Sink`.
///
/// [`Self::new`] uses [`Par1Options::new`]. To preserve the values in an
/// existing [`TableParquetOptions`], use [`Self::try_with_table_options`].
///
/// ```
/// use datafusion_common::config::TableParquetOptions;
/// use par1_datafusion::Par1Format;
///
/// let mut table = TableParquetOptions::default();
/// table.global.reorder_filters = false;
/// let format = Par1Format::try_with_table_options(table)?;
/// assert!(!format.options().reorder_filters());
/// # Ok::<(), datafusion_common::DataFusionError>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct Par1Format {
    options: Par1Options,
}

impl Par1Format {
    /// Creates a format with [`Par1Options::new`] (`pushdown_filters = true`,
    /// `reorder_filters = true`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a format from explicit [`Par1Options`].
    #[must_use]
    pub fn with_options(options: Par1Options) -> Self {
        Self { options }
    }

    /// Creates a format from explicit DataFusion [`TableParquetOptions`],
    /// preserving all caller overrides and rejecting unsupported options.
    pub fn try_with_table_options(options: TableParquetOptions) -> Result<Self> {
        Ok(Self::with_options(Par1Options::try_from_table_options(
            options,
        )?))
    }

    /// Returns the configured [`Par1Options`].
    #[must_use]
    pub fn options(&self) -> &Par1Options {
        &self.options
    }

    /// Returns the underlying [`TableParquetOptions`].
    #[must_use]
    pub fn table_options(&self) -> &TableParquetOptions {
        self.options.table_options()
    }

    /// Sets the local row filter flag. The optimizer also checks the
    /// session flag as described in [`Par1Options`].
    #[must_use]
    pub fn with_pushdown_filters(mut self, enable: bool) -> Self {
        self.options = self.options.with_pushdown_filters(enable);
        self
    }

    /// Enables or disables adaptive filter reordering.
    #[must_use]
    pub fn with_reorder_filters(mut self, enable: bool) -> Self {
        self.options = self.options.with_reorder_filters(enable);
        self
    }

    /// Enables or disables metadata-based pruning.
    #[must_use]
    pub fn with_enable_pruning(mut self, enable: bool) -> Self {
        self.options = self.options.with_pruning(enable);
        self
    }

    /// Sets whether non-extension metadata is stripped during schema inference.
    #[must_use]
    pub fn with_skip_metadata(mut self, skip: bool) -> Self {
        self.options = self.options.with_skip_metadata(skip);
        self
    }

    /// Sets the optimistic footer tail-read size hint in bytes.
    #[must_use]
    pub fn with_metadata_size_hint(mut self, hint: Option<usize>) -> Self {
        self.options = self.options.with_metadata_size_hint(hint);
        self
    }

    /// Sets whether strings and binaries are inferred as `Utf8View`/`BinaryView`.
    #[must_use]
    pub fn with_force_view_types(mut self, force_views: bool) -> Self {
        self.options = self.options.with_schema_force_view_types(force_views);
        self
    }

    /// Sets whether unannotated `BYTE_ARRAY` columns are read as UTF-8 strings.
    #[must_use]
    pub fn with_binary_as_string(mut self, binary_as_string: bool) -> Self {
        self.options = self.options.with_binary_as_string(binary_as_string);
        self
    }
}

#[async_trait]
impl FileFormat for Par1Format {
    fn get_ext(&self) -> String {
        Par1FormatFactory::new().get_ext()
    }

    fn get_ext_with_compression(
        &self,
        file_compression_type: &FileCompressionType,
    ) -> Result<String> {
        let ext = self.get_ext();
        match file_compression_type.get_variant() {
            CompressionTypeVariant::UNCOMPRESSED => Ok(ext),
            other => Err(DataFusionError::NotImplemented(format!(
                "Parquet does not support external file compression ({other}); \
                 configure Parquet page compression via format.compression instead"
            ))),
        }
    }

    fn compression_type(&self) -> Option<FileCompressionType> {
        None
    }

    async fn infer_schema(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        objects: &[ObjectMeta],
    ) -> Result<SchemaRef> {
        validate_options(self.options.table_options())?;
        reader_bridge::infer_schema(&self.options, state, store, objects).await
    }

    async fn infer_stats(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> Result<Statistics> {
        let meta = self
            .infer_stats_and_ordering(state, store, table_schema, object)
            .await?;

        Ok(meta.statistics)
    }

    async fn infer_ordering(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> Result<Option<LexOrdering>> {
        let meta = self
            .infer_stats_and_ordering(state, store, table_schema, object)
            .await?;

        Ok(meta.ordering)
    }

    async fn infer_stats_and_ordering(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> Result<FileMeta> {
        validate_options(self.options.table_options())?;
        reader_bridge::infer_stats_and_ordering(&self.options, state, store, table_schema, object)
            .await
    }

    async fn create_physical_plan(
        &self,
        state: &dyn Session,
        conf: FileScanConfig,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        validate_options(self.options.table_options())?;
        reject_table_virtual_columns(conf.file_source().table_schema())?;
        let conf = reader_bridge::attach_metadata_cache(state, conf);
        Ok(DataSourceExec::from_data_source(conf))
    }

    async fn create_writer_physical_plan(
        &self,
        input: Arc<dyn ExecutionPlan>,
        _state: &dyn Session,
        conf: FileSinkConfig,
        order_requirements: Option<LexRequirement>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        validate_options(self.options.table_options())?;
        writer_bridge::create_writer_plan(input, conf, &self.options, order_requirements)
    }

    fn file_source(&self, table_schema: TableSchema) -> Arc<dyn FileSource> {
        reader_bridge::default_file_source(table_schema, self.options.clone())
    }
}

#[cfg(feature = "reader")]
use crate::reader as reader_bridge;

#[cfg(not(feature = "reader"))]
mod reader_bridge {
    use std::fmt;
    use std::sync::Arc;

    use arrow_schema::SchemaRef;
    use datafusion_common::tree_node::TreeNodeRecursion;
    use datafusion_common::{Result, internal_err, not_impl_err};
    use datafusion_datasource::TableSchema;
    use datafusion_datasource::file::FileSource;
    use datafusion_datasource::file_format::FileMeta;
    use datafusion_datasource::file_scan_config::FileScanConfig;
    use datafusion_datasource::file_stream::FileOpener;
    use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
    use datafusion_physical_plan::DisplayFormatType;
    use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
    use datafusion_session::Session;
    use object_store::{ObjectMeta, ObjectStore};

    use crate::options::Par1Options;

    #[expect(
        clippy::unused_async,
        reason = "matches async signature of the reader feature implementation"
    )]
    pub(super) async fn infer_schema(
        _options: &Par1Options,
        _state: &dyn Session,
        _store: &Arc<dyn ObjectStore>,
        _objects: &[ObjectMeta],
    ) -> Result<SchemaRef> {
        not_impl_err!("par1-datafusion was compiled without the `reader` feature")
    }

    #[expect(
        clippy::unused_async,
        reason = "matches async signature of the reader feature implementation"
    )]
    pub(super) async fn infer_stats_and_ordering(
        _options: &Par1Options,
        _state: &dyn Session,
        _store: &Arc<dyn ObjectStore>,
        _table_schema: SchemaRef,
        _object: &ObjectMeta,
    ) -> Result<FileMeta> {
        not_impl_err!("par1-datafusion was compiled without the `reader` feature")
    }

    pub(super) fn attach_metadata_cache(
        _state: &dyn Session,
        conf: FileScanConfig,
    ) -> FileScanConfig {
        conf
    }

    pub(super) fn default_file_source(
        table_schema: TableSchema,
        options: Par1Options,
    ) -> Arc<dyn FileSource> {
        Arc::new(PlaceholderPar1Source::new(table_schema, options))
    }

    /// Minimal [`FileSource`] placeholder used when `par1-datafusion` is built
    /// without the `reader` feature.
    #[derive(Debug, Clone)]
    struct PlaceholderPar1Source {
        table_schema: TableSchema,
        options: Par1Options,
        batch_size: Option<usize>,
        metrics: ExecutionPlanMetricsSet,
    }

    impl PlaceholderPar1Source {
        fn new(table_schema: TableSchema, options: Par1Options) -> Self {
            Self {
                table_schema,
                options,
                batch_size: None,
                metrics: ExecutionPlanMetricsSet::new(),
            }
        }
    }

    impl FileSource for PlaceholderPar1Source {
        fn create_file_opener(
            &self,
            _object_store: Arc<dyn ObjectStore>,
            _base_config: &FileScanConfig,
            _partition: usize,
        ) -> Result<Arc<dyn FileOpener>> {
            internal_err!(
                "PlaceholderPar1Source cannot scan files; enable the `reader` feature on par1-datafusion"
            )
        }

        fn table_schema(&self) -> &TableSchema {
            &self.table_schema
        }

        fn with_batch_size(&self, batch_size: usize) -> Arc<dyn FileSource> {
            let mut copy = self.clone();
            copy.batch_size = Some(batch_size);
            Arc::new(copy)
        }

        fn metrics(&self) -> &ExecutionPlanMetricsSet {
            &self.metrics
        }

        #[expect(
            clippy::unnecessary_literal_bound,
            reason = "FileSource::file_type trait signature requires returning &str"
        )]
        fn file_type(&self) -> &str {
            "parquet"
        }

        fn fmt_extra(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                ", pushdown_filters={}, reorder_filters={}",
                self.options.pushdown_filters(),
                self.options.reorder_filters()
            )
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }
    }
}

#[cfg(feature = "writer")]
use crate::writer as writer_bridge;

#[cfg(not(feature = "writer"))]
mod writer_bridge {
    use std::sync::Arc;

    use datafusion_common::{Result, not_impl_err};
    use datafusion_datasource::file_sink_config::FileSinkConfig;
    use datafusion_physical_expr_common::sort_expr::LexRequirement;
    use datafusion_physical_plan::ExecutionPlan;

    use crate::options::Par1Options;

    pub(super) fn create_writer_plan(
        _input: Arc<dyn ExecutionPlan>,
        _conf: FileSinkConfig,
        _options: &Par1Options,
        _order_requirements: Option<LexRequirement>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        not_impl_err!("Par1Format writer requires the `writer` feature")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_defaults_and_extension_contract() {
        let factory = Par1FormatFactory::new();
        assert_eq!(factory.get_ext(), "parquet");

        let default_fmt = factory.default();
        let par1_fmt = default_fmt.downcast_ref::<Par1Format>().unwrap();
        assert!(par1_fmt.options().pushdown_filters());
        assert!(par1_fmt.options().reorder_filters());

        let uncompressed = par1_fmt
            .get_ext_with_compression(&FileCompressionType::UNCOMPRESSED)
            .unwrap();

        assert_eq!(uncompressed, "parquet");
        assert!(
            par1_fmt
                .get_ext_with_compression(&FileCompressionType::GZIP)
                .is_err()
        );
    }

    #[cfg(all(feature = "reader", feature = "writer", feature = "session"))]
    #[tokio::test]
    async fn infer_schema_merges_multiple_files_and_widens_partial_fields() {
        use arrow_array::{Int64Array, RecordBatch, StringArray};
        use arrow_schema::{DataType, Field, Schema};
        use datafusion_common::stats::Precision;
        use object_store::memory::InMemory;
        use object_store::path::Path;
        use object_store::{ObjectStoreExt, PutPayload};
        use par1_arrow::writer::{ParquetWriter, WriteOptions};

        let write_bytes = |batch: &RecordBatch| {
            let mut buf = Vec::new();
            let mut writer =
                ParquetWriter::try_new_with(&mut buf, batch.schema(), WriteOptions::new()).unwrap();

            writer.write(batch).unwrap();
            writer.finish().unwrap();

            buf
        };

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());

        let s1 = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let b1 = RecordBatch::try_new(Arc::clone(&s1), vec![Arc::new(Int64Array::from(vec![1]))])
            .unwrap();

        let p1 = Path::from("part1.parquet");
        store
            .put(&p1, PutPayload::from_bytes(write_bytes(&b1).into()))
            .await
            .unwrap();

        let s2 = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, false),
        ]));

        let b2 = RecordBatch::try_new(
            Arc::clone(&s2),
            vec![
                Arc::new(Int64Array::from(vec![2])),
                Arc::new(StringArray::from(vec!["hi"])),
            ],
        )
        .unwrap();

        let p2 = Path::from("part2.parquet");
        store
            .put(&p2, PutPayload::from_bytes(write_bytes(&b2).into()))
            .await
            .unwrap();

        let objects = vec![
            store.head(&p2).await.unwrap(),
            store.head(&p1).await.unwrap(),
        ];

        let ctx = datafusion::prelude::SessionContext::new();
        let state = ctx.state();
        let fmt = Par1Format::new();

        let inferred = fmt.infer_schema(&state, &store, &objects).await.unwrap();
        assert_eq!(inferred.fields().len(), 2);
        assert_eq!(inferred.field(0).name(), "a");
        assert!(!inferred.field(0).is_nullable());
        assert_eq!(inferred.field(1).name(), "b");
        assert!(inferred.field(1).is_nullable());
        assert_eq!(inferred.field(1).data_type(), &DataType::Utf8View);

        let file_meta = fmt
            .infer_stats_and_ordering(&state, &store, Arc::clone(&inferred), &objects[0])
            .await
            .unwrap();

        assert_eq!(file_meta.statistics.num_rows, Precision::Exact(1));

        let table_schema = TableSchema::from(Arc::clone(&inferred));
        let source = fmt.file_source(table_schema);
        assert_eq!(source.file_type(), "parquet");

        let scan_conf = datafusion_datasource::file_scan_config::FileScanConfigBuilder::new(
            datafusion_execution::object_store::ObjectStoreUrl::local_filesystem(),
            source,
        )
        .build();

        let plan = fmt.create_physical_plan(&state, scan_conf).await.unwrap();
        assert_eq!(plan.schema().fields().len(), 2);
    }
}
