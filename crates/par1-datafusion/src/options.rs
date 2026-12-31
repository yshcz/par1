//! Configuration and option mapping between DataFusion's
//! [`TableParquetOptions`] and `par1` reader settings.

use std::collections::HashMap;

use datafusion_common::config::{ConfigField, TableParquetOptions};
use datafusion_common::{DataFusionError, Result};
use datafusion_datasource::TableSchema;

#[cfg(feature = "reader")]
pub(crate) use reader_imp::{object_store_io_hints, strip_non_extension_metadata};

/// Parquet settings for one table or write operation.
///
/// Use these options for file contents, such as compression, and scan
/// behavior, such as filtering. For DataFrame writes, the separate
/// `Par1DataFrameWriteOptions` selects output files, partitions, and sorting.
///
/// # Choosing defaults
///
/// * [`Self::new`] starts from [`TableParquetOptions`] with row filter
///   pushdown and adaptive filter reordering enabled.
/// * [`Self::try_from_table_options`] preserves the supplied Parquet settings.
///   [`Self::with_table_options`] also retains par1-specific reader settings.
/// * For SQL, [`Par1FormatFactory`](crate::Par1FormatFactory) starts with
///   session defaults or its explicit base options and then applies the
///   statement's `OPTIONS`. Calling `register_par1()` turns on both filter
///   settings in the session. Registering an explicit factory leaves the
///   session configuration alone.
///
/// # Pruning and row filters
///
/// Pruning skips regions that cannot match. Row filters additionally test
/// individual rows during decoding. When DataFusion pushes a predicate into
/// a scan, it enables row filtering if **either** the session or the scan
/// enables `pushdown_filters`. This follows DataFusion's Parquet optimizer.
/// To keep filtering above the scan, disable it in both places. With SQL,
/// set `datafusion.execution.parquet.pushdown_filters` to `false` after
/// registration and before creating the table, and leave it off for the query.
///
/// ```
/// use par1_datafusion::Par1Options;
///
/// // Scan settings for a session with row filter pushdown disabled.
/// let options = Par1Options::new()
///     .with_pruning(true)
///     .with_pushdown_filters(false);
/// assert!(options.pruning());
/// assert!(!options.pushdown_filters());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Par1Options {
    table: TableParquetOptions,
    #[cfg(feature = "reader")]
    reader: reader_imp::ReaderConfig,
}

impl Default for Par1Options {
    fn default() -> Self {
        let mut table = TableParquetOptions::default();
        table.global.pushdown_filters = true;
        table.global.reorder_filters = true;
        Self::from_table(table)
    }
}

impl Par1Options {
    /// Wraps `table` with default `par1`-specific reader controls.
    fn from_table(table: TableParquetOptions) -> Self {
        Self {
            table,
            #[cfg(feature = "reader")]
            reader: reader_imp::ReaderConfig::default(),
        }
    }

    /// Creates default `par1-datafusion` options with `pushdown_filters = true`
    /// and `reorder_filters = true`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates options from an explicit [`TableParquetOptions`], validating
    /// that no unsupported Parquet options are configured.
    ///
    /// Unlike [`Self::new`], this preserves `options.global.pushdown_filters`
    /// and `options.global.reorder_filters` exactly as supplied.
    pub fn try_from_table_options(options: TableParquetOptions) -> Result<Self> {
        validate_options(&options)?;
        Ok(Self::from_table(options))
    }

    /// Replaces the underlying [`TableParquetOptions`] after validating that no
    /// unsupported options are enabled.
    pub fn with_table_options(mut self, options: TableParquetOptions) -> Result<Self> {
        validate_options(&options)?;
        self.table = options;
        Ok(self)
    }

    /// Applies string key/value format options (such as SQL `OPTIONS (...)`
    /// clauses) onto these options and validates the result.
    ///
    /// Keys prefixed with `format.` have that prefix stripped before delegating
    /// to [`TableParquetOptions::set`]; keys prefixed with `execution.` are
    /// ignored (matching DataFusion's `TableOptions::set`).
    pub(crate) fn apply_format_options(
        &mut self,
        format_options: &HashMap<String, String>,
    ) -> Result<()> {
        let mut updated = self.table.clone();
        for (raw_key, value) in format_options {
            let key = if let Some(stripped) = raw_key.strip_prefix("format.") {
                stripped
            } else if raw_key.starts_with("execution.") {
                continue;
            } else {
                raw_key.as_str()
            };

            updated.set(key, value)?;
        }
        validate_options(&updated)?;
        self.table = updated;
        Ok(())
    }

    /// Returns the underlying DataFusion [`TableParquetOptions`].
    #[must_use]
    pub fn table_options(&self) -> &TableParquetOptions {
        &self.table
    }

    /// Consumes `self` and returns the underlying [`TableParquetOptions`].
    #[must_use]
    pub fn into_table_options(self) -> TableParquetOptions {
        self.table
    }

    /// Sets the local row filter flag. The optimizer also checks the
    /// session flag as described in [`Par1Options`].
    #[must_use]
    pub fn with_pushdown_filters(mut self, enable: bool) -> Self {
        self.table.global.pushdown_filters = enable;
        self
    }

    /// Returns the local row filter flag before optimizer pushdown.
    #[must_use]
    pub fn pushdown_filters(&self) -> bool {
        self.table.global.pushdown_filters
    }

    /// Enables or disables adaptive filter reordering.
    #[must_use]
    pub fn with_reorder_filters(mut self, enable: bool) -> Self {
        self.table.global.reorder_filters = enable;
        self
    }

    /// Whether adaptive filter reordering is enabled.
    #[must_use]
    pub fn reorder_filters(&self) -> bool {
        self.table.global.reorder_filters
    }

    /// Enables or disables metadata-based row-group and page pruning.
    #[must_use]
    pub fn with_pruning(mut self, enable: bool) -> Self {
        self.table.global.pruning = enable;
        self
    }

    /// Whether metadata pruning is enabled.
    #[must_use]
    pub fn pruning(&self) -> bool {
        self.table.global.pruning
    }

    /// Enables or disables reading Parquet page indexes.
    #[must_use]
    pub fn with_enable_page_index(mut self, enable: bool) -> Self {
        self.table.global.enable_page_index = enable;
        self
    }

    /// Whether reading Parquet page indexes is enabled.
    #[must_use]
    pub fn enable_page_index(&self) -> bool {
        self.table.global.enable_page_index
    }

    /// Enables or disables Bloom-filter pruning on reads.
    #[must_use]
    pub fn with_bloom_filter_on_read(mut self, enable: bool) -> Self {
        self.table.global.bloom_filter_on_read = enable;
        self
    }

    /// Whether Bloom-filter pruning on reads is enabled.
    #[must_use]
    pub fn bloom_filter_on_read(&self) -> bool {
        self.table.global.bloom_filter_on_read
    }

    /// Sets whether non-extension file and field metadata is stripped during
    /// schema inference.
    #[must_use]
    pub fn with_skip_metadata(mut self, skip: bool) -> Self {
        self.table.global.skip_metadata = skip;
        self
    }

    /// Whether non-extension file and field metadata is stripped during schema
    /// inference.
    #[must_use]
    pub fn skip_metadata(&self) -> bool {
        self.table.global.skip_metadata
    }

    /// Sets the optimistic footer tail-read size hint in bytes.
    #[must_use]
    pub fn with_metadata_size_hint(mut self, hint: Option<usize>) -> Self {
        self.table.global.metadata_size_hint = hint;
        self
    }

    /// The optimistic footer tail-read size hint in bytes, if configured.
    #[must_use]
    pub fn metadata_size_hint(&self) -> Option<usize> {
        self.table.global.metadata_size_hint
    }

    /// Sets whether strings and binaries are read as `Utf8View` / `BinaryView`.
    #[must_use]
    pub fn with_schema_force_view_types(mut self, force_views: bool) -> Self {
        self.table.global.schema_force_view_types = force_views;
        self
    }

    /// Whether strings and binaries are read as `Utf8View` / `BinaryView`.
    #[must_use]
    pub fn schema_force_view_types(&self) -> bool {
        self.table.global.schema_force_view_types
    }

    /// Sets whether unannotated `BYTE_ARRAY` columns are read as UTF-8 strings.
    #[must_use]
    pub fn with_binary_as_string(mut self, binary_as_string: bool) -> Self {
        self.table.global.binary_as_string = binary_as_string;
        self
    }

    /// Whether unannotated `BYTE_ARRAY` columns are read as UTF-8 strings.
    #[must_use]
    pub fn binary_as_string(&self) -> bool {
        self.table.global.binary_as_string
    }
}

#[cfg(feature = "reader")]
mod reader_imp {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
    use arrow_schema::{DataType, Field, FieldRef, Fields, Schema, TimeUnit, UnionFields};
    use datafusion_common::parquet_config::DFTimeUnit;
    use datafusion_common::{DataFusionError, Result};
    use object_store::OBJECT_STORE_COALESCE_DEFAULT;
    use par1_arrow::reader::{
        FetchPolicy, FilterOrder, FloatComparison, IoHints, OpenOptions, PageIndexPolicy,
        PruningOptions, ScanOptions, SchemaOptions, StatisticsTrustPolicy, Utf8Mode,
    };

    use super::{Par1Options, validate_options};

    #[derive(Debug, Clone, PartialEq)]
    pub(super) struct ReaderConfig {
        pub(super) fetch_policy: FetchPolicy,
        pub(super) utf8_mode: Utf8Mode,
        pub(super) verify_checksums: bool,
        pub(super) statistics_trust_policy: StatisticsTrustPolicy,
    }

    impl Default for ReaderConfig {
        fn default() -> Self {
            Self {
                fetch_policy: FetchPolicy::Adaptive,
                utf8_mode: Utf8Mode::Strict,
                verify_checksums: false,
                statistics_trust_policy: StatisticsTrustPolicy::SpecCompliant,
            }
        }
    }

    impl Par1Options {
        /// Sets the `par1` row-group fetch strategy (default:
        /// [`FetchPolicy::Adaptive`]).
        #[must_use]
        pub fn with_fetch_policy(mut self, policy: FetchPolicy) -> Self {
            self.reader.fetch_policy = policy;
            self
        }

        /// The configured `par1` row-group fetch strategy.
        #[must_use]
        pub fn fetch_policy(&self) -> FetchPolicy {
            self.reader.fetch_policy
        }

        /// Sets how `par1` validates UTF-8 string columns (default:
        /// [`Utf8Mode::Strict`]).
        #[must_use]
        pub fn with_utf8_mode(mut self, mode: Utf8Mode) -> Self {
            self.reader.utf8_mode = mode;
            self
        }

        /// The configured UTF-8 validation mode.
        #[must_use]
        pub fn utf8_mode(&self) -> Utf8Mode {
            self.reader.utf8_mode
        }

        /// Enables or disables Parquet page CRC-32 verification (default: `false`).
        #[must_use]
        pub fn with_verify_checksums(mut self, verify: bool) -> Self {
            self.reader.verify_checksums = verify;
            self
        }

        /// Whether Parquet page CRC-32 verification is enabled.
        #[must_use]
        pub fn verify_checksums(&self) -> bool {
            self.reader.verify_checksums
        }

        /// Sets the statistics trust policy for pruning (default:
        /// [`StatisticsTrustPolicy::SpecCompliant`]).
        #[must_use]
        pub fn with_statistics_trust_policy(mut self, policy: StatisticsTrustPolicy) -> Self {
            self.reader.statistics_trust_policy = policy;
            self
        }

        /// The configured statistics trust policy.
        #[must_use]
        pub fn statistics_trust_policy(&self) -> StatisticsTrustPolicy {
            self.reader.statistics_trust_policy
        }

        /// Maximum `IN (...)` list cardinality eligible for `PruningPredicate`
        /// min/max rewrites.
        #[must_use]
        pub(crate) fn max_in_list_size(&self) -> usize {
            self.table.global.max_in_list_size
        }

        /// Translates reader schema settings into [`SchemaOptions`].
        ///
        /// Always keeps `use_embedded_arrow_schema = true` so Arrow type hints
        /// (view types, dictionary types, and `ARROW:extension:*` metadata) decode
        /// accurately. DataFusion's `skip_metadata` only controls stripping
        /// non-extension key/value metadata during schema inference via
        /// [`strip_non_extension_metadata`]. When loading metadata through
        /// [`crate::reader::metadata::load_metadata`] or
        /// [`crate::Par1FileMetadata::for_schema_options`],
        /// `schema_force_view_types` and `binary_as_string` are applied to
        /// top-level fields only to match DataFusion's schema coercion semantics.
        pub(crate) fn to_schema_options(&self) -> Result<SchemaOptions> {
            validate_options(&self.table)?;
            let global = &self.table.global;
            let mut schema = SchemaOptions::new()
                .with_use_embedded_arrow_schema(true)
                .with_force_view_types(global.schema_force_view_types)
                .with_binary_as_string(global.binary_as_string)
                .with_utf8_mode(self.reader.utf8_mode);

            // Per DataFusion `ParquetOptions::coerce_int96_tz`, the timezone only
            // takes effect when `coerce_int96` is set.
            if let Some(unit) = global.coerce_int96 {
                schema = schema.with_int96_time_unit(df_time_unit_to_arrow(unit));
                if let Some(ref tz) = global.coerce_int96_tz {
                    schema = schema.with_int96_timezone(tz.as_str());
                }
            }

            Ok(schema)
        }

        /// Translates metadata-opening settings into [`OpenOptions`].
        #[cfg(test)]
        pub(crate) fn to_open_options(&self, file_size: Option<u64>) -> Result<OpenOptions> {
            let page_index = if self.table.global.enable_page_index {
                PageIndexPolicy::Optional
            } else {
                PageIndexPolicy::Skip
            };

            self.build_open_options(file_size, page_index)
        }

        /// Translates metadata-opening settings for footer-only inspection (such as
        /// schema and file-statistics inference), always skipping the page index.
        pub(crate) fn to_footer_only_open_options(
            &self,
            file_size: Option<u64>,
        ) -> Result<OpenOptions> {
            self.build_open_options(file_size, PageIndexPolicy::Skip)
        }

        fn build_open_options(
            &self,
            file_size: Option<u64>,
            page_index: PageIndexPolicy,
        ) -> Result<OpenOptions> {
            let schema = self.to_schema_options()?;
            let mut open = OpenOptions::new()
                .with_schema(schema)
                .with_page_index(page_index);

            if let Some(size) = file_size {
                open = open.with_file_size(size);
            }

            if let Some(hint) = self.table.global.metadata_size_hint {
                let hint_u64 = u64::try_from(hint).map_err(|_| {
                    DataFusionError::Configuration(format!(
                        "metadata_size_hint ({hint}) exceeds u64::MAX"
                    ))
                })?;

                open = open.with_footer_size_hint(hint_u64);
            }

            Ok(open)
        }

        /// Translates pruning toggles into [`PruningOptions`].
        #[must_use]
        pub(crate) fn to_pruning_options(&self) -> PruningOptions {
            let global = &self.table.global;
            if !global.pruning {
                return PruningOptions::DECODE_ONLY;
            }

            let mut pruning = PruningOptions::ALL;
            pruning.row_group_stats = true;
            pruning.page_index = global.enable_page_index;
            pruning.bloom_filters = global.bloom_filter_on_read;
            pruning.dictionary_pages = true;
            pruning
        }

        /// Translates read execution settings into [`ScanOptions`].
        pub(crate) fn to_read_options(&self, batch_size: Option<usize>) -> Result<ScanOptions> {
            validate_options(&self.table)?;
            let global = &self.table.global;
            let filter_order = if global.reorder_filters {
                FilterOrder::Adaptive
            } else {
                FilterOrder::Fixed
            };

            let mut read = ScanOptions::new()
                .with_filter_order(filter_order)
                .with_float_comparison(FloatComparison::TotalOrder)
                .with_pruning(self.to_pruning_options())
                .with_fetch_policy(self.reader.fetch_policy)
                .with_verify_checksums(self.reader.verify_checksums);

            if let Some(rows) = batch_size {
                read = read.with_batch_size(rows);
            }

            Ok(read)
        }
    }

    fn df_time_unit_to_arrow(unit: DFTimeUnit) -> TimeUnit {
        match unit {
            DFTimeUnit::Second => TimeUnit::Second,
            DFTimeUnit::Millisecond => TimeUnit::Millisecond,
            DFTimeUnit::Microsecond => TimeUnit::Microsecond,
            DFTimeUnit::Nanosecond => TimeUnit::Nanosecond,
        }
    }

    /// Returns [`IoHints`] tuned for DataFusion `ObjectStore` scans.
    ///
    /// Matches `object_store::OBJECT_STORE_COALESCE_DEFAULT` (1 MiB coalesce gap
    /// without a percentage overread cap so small filter columns separated by
    /// sub-MiB gaps merge into one request) and disables artificial 8 MiB request
    /// splitting so contiguous row-group reads stay single-shot.
    #[must_use]
    pub(crate) fn object_store_io_hints() -> IoHints {
        IoHints::REMOTE
            .with_coalesce_gap(OBJECT_STORE_COALESCE_DEFAULT)
            .with_max_coalesce_overread_percent(None)
            .with_max_fetch(0)
    }

    /// Strips schema-level metadata and non-extension field metadata recursively,
    /// preserving `ARROW:extension:name` and `ARROW:extension:metadata`.
    ///
    /// Matches DataFusion's `ParquetOptions::skip_metadata = true` semantics during
    /// multi-file schema inference without disabling embedded `ARROW:schema` type
    /// decoding.
    #[must_use]
    pub(crate) fn strip_non_extension_metadata(schema: &Schema) -> Schema {
        let fields: Fields = schema.fields().iter().map(strip_field_metadata).collect();
        Schema::new(fields)
    }

    fn strip_field_metadata(field: &FieldRef) -> FieldRef {
        let metadata: HashMap<String, String> = field
            .metadata()
            .iter()
            .filter(|(k, _)| {
                k.as_str() == EXTENSION_TYPE_NAME_KEY || k.as_str() == EXTENSION_TYPE_METADATA_KEY
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        let data_type = strip_datatype_metadata(field.data_type());
        Arc::new(
            Field::new(field.name(), data_type, field.is_nullable())
                .with_metadata(metadata)
                .with_dict_is_ordered(field.dict_is_ordered().unwrap_or(false)),
        )
    }

    fn strip_datatype_metadata(dt: &DataType) -> DataType {
        match dt {
            DataType::Struct(fields) => {
                DataType::Struct(fields.iter().map(strip_field_metadata).collect())
            }
            DataType::List(child) => DataType::List(strip_field_metadata(child)),
            DataType::LargeList(child) => DataType::LargeList(strip_field_metadata(child)),
            DataType::FixedSizeList(child, len) => {
                DataType::FixedSizeList(strip_field_metadata(child), *len)
            }
            DataType::ListView(child) => DataType::ListView(strip_field_metadata(child)),
            DataType::LargeListView(child) => DataType::LargeListView(strip_field_metadata(child)),
            DataType::Map(entry, sorted) => DataType::Map(strip_field_metadata(entry), *sorted),
            DataType::Union(fields, mode) => {
                let stripped: UnionFields = fields
                    .iter()
                    .map(|(id, field)| (id, strip_field_metadata(field)))
                    .collect();

                DataType::Union(stripped, *mode)
            }
            DataType::RunEndEncoded(ends, values) => {
                DataType::RunEndEncoded(strip_field_metadata(ends), strip_field_metadata(values))
            }
            other => other.clone(),
        }
    }
}

/// Validates that `options` does not request features unsupported by
/// `par1-datafusion`.
///
/// Explicitly rejects:
/// - Parquet Modular Encryption (`crypto.file_encryption`,
///   `crypto.file_decryption`, or `crypto.factory_id`).
/// - Content-Defined Chunking (`global.content_defined_chunking.enabled`).
pub(crate) fn validate_options(options: &TableParquetOptions) -> Result<()> {
    if options.crypto.file_encryption.is_some()
        || options.crypto.file_decryption.is_some()
        || options.crypto.factory_id.is_some()
    {
        return Err(DataFusionError::NotImplemented(
            "Parquet modular encryption is not supported by par1-datafusion".to_string(),
        ));
    }

    if options.global.content_defined_chunking.enabled {
        return Err(DataFusionError::NotImplemented(
            "Parquet content-defined chunking (CDC) is not supported by par1-datafusion"
                .to_string(),
        ));
    }

    Ok(())
}

/// Rejects virtual column requests (such as `file_row_index`) with
/// [`DataFusionError::NotImplemented`].
pub(crate) fn reject_virtual_columns(virtual_column_names: &[&str]) -> Result<()> {
    if virtual_column_names.is_empty() {
        return Ok(());
    }

    Err(DataFusionError::NotImplemented(format!(
        "Parquet virtual columns ({}) are not supported by par1-datafusion",
        virtual_column_names.join(", ")
    )))
}

/// Applies [`reject_virtual_columns`] to the virtual columns of `table_schema`.
pub(crate) fn reject_table_virtual_columns(table_schema: &TableSchema) -> Result<()> {
    let virtual_columns = table_schema.virtual_columns();
    if virtual_columns.is_empty() {
        return Ok(());
    }

    let names: Vec<&str> = virtual_columns.iter().map(|f| f.name().as_str()).collect();
    reject_virtual_columns(&names)
}

#[cfg(test)]
mod tests {
    use datafusion_common::config::ConfigFileDecryptionProperties;

    use super::*;

    #[test]
    fn default_enables_pushdown_and_reorder() {
        let opts = Par1Options::new();
        assert!(opts.pushdown_filters());
        assert!(opts.reorder_filters());
        assert!(opts.pruning());
        assert!(opts.enable_page_index());
        assert!(opts.bloom_filter_on_read());
        assert!(opts.skip_metadata());
        assert!(opts.schema_force_view_types());
        assert!(!opts.binary_as_string());
    }

    #[test]
    fn explicit_table_options_override_defaults() {
        let table = TableParquetOptions::default();
        assert!(!table.global.pushdown_filters);
        assert!(!table.global.reorder_filters);

        let opts = Par1Options::try_from_table_options(table).unwrap();
        assert!(!opts.pushdown_filters());
        assert!(!opts.reorder_filters());
    }

    #[test]
    fn rejects_encryption_options() {
        let mut opts = TableParquetOptions::default();
        opts.crypto.factory_id = Some("kms".to_string());
        let err = Par1Options::try_from_table_options(opts).unwrap_err();
        assert!(matches!(err, DataFusionError::NotImplemented(_)));

        let mut opts = TableParquetOptions::default();
        opts.crypto.file_decryption = Some(ConfigFileDecryptionProperties::default());
        let err = Par1Options::try_from_table_options(opts).unwrap_err();
        assert!(matches!(err, DataFusionError::NotImplemented(_)));
    }

    #[test]
    fn rejects_content_defined_chunking() {
        let mut opts = TableParquetOptions::default();
        opts.global.content_defined_chunking.enabled = true;
        let err = Par1Options::try_from_table_options(opts).unwrap_err();
        assert!(matches!(err, DataFusionError::NotImplemented(_)));
    }

    #[test]
    fn rejects_virtual_columns() {
        assert!(reject_virtual_columns(&[]).is_ok());
        let err = reject_virtual_columns(&["file_row_index"]).unwrap_err();
        assert!(matches!(err, DataFusionError::NotImplemented(_)));
        assert!(err.to_string().contains("file_row_index"));
    }

    #[test]
    fn apply_format_options_strips_format_prefix_and_ignores_execution() {
        let mut opts = Par1Options::new();
        let mut map = HashMap::new();
        map.insert("format.pruning".to_string(), "false".to_string());
        map.insert("format.pushdown_filters".to_string(), "false".to_string());
        map.insert("execution.batch_size".to_string(), "4096".to_string());
        opts.apply_format_options(&map).unwrap();
        assert!(!opts.pruning());
        assert!(!opts.pushdown_filters());
    }

    #[cfg(feature = "reader")]
    mod reader_tests {
        use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
        use arrow_schema::{DataType, Field, Fields, Schema, TimeUnit};
        use datafusion_common::parquet_config::DFTimeUnit;
        use par1_arrow::reader::{FetchPolicy, PageIndexPolicy, Utf8Mode};

        use super::*;

        #[test]
        fn strip_non_extension_metadata_keeps_extension_keys_and_drops_custom_keys() {
            let mut field_meta = HashMap::new();
            field_meta.insert(
                EXTENSION_TYPE_NAME_KEY.to_string(),
                "arrow.uuid".to_string(),
            );
            field_meta.insert(EXTENSION_TYPE_METADATA_KEY.to_string(), "{}".to_string());
            field_meta.insert("custom_key".to_string(), "drop_me".to_string());

            let mut child_meta = HashMap::new();
            child_meta.insert("nested_custom".to_string(), "drop".to_string());
            child_meta.insert(
                EXTENSION_TYPE_NAME_KEY.to_string(),
                "arrow.json".to_string(),
            );

            let schema = Schema::new_with_metadata(
                vec![
                    Field::new("id", DataType::FixedSizeBinary(16), false)
                        .with_metadata(field_meta),
                    Field::new(
                        "s",
                        DataType::Struct(Fields::from(vec![
                            Field::new("j", DataType::Utf8, true).with_metadata(child_meta),
                        ])),
                        true,
                    ),
                ],
                HashMap::from([("file_meta".to_string(), "remove".to_string())]),
            );

            let stripped = strip_non_extension_metadata(&schema);
            assert!(stripped.metadata().is_empty());

            let id = stripped.field(0);
            assert_eq!(
                id.metadata()
                    .get(EXTENSION_TYPE_NAME_KEY)
                    .map(String::as_str),
                Some("arrow.uuid")
            );
            assert_eq!(
                id.metadata()
                    .get(EXTENSION_TYPE_METADATA_KEY)
                    .map(String::as_str),
                Some("{}")
            );
            assert!(!id.metadata().contains_key("custom_key"));

            let DataType::Struct(children) = stripped.field(1).data_type() else {
                panic!("expected struct");
            };

            assert_eq!(
                children[0]
                    .metadata()
                    .get(EXTENSION_TYPE_NAME_KEY)
                    .map(String::as_str),
                Some("arrow.json")
            );
            assert!(!children[0].metadata().contains_key("nested_custom"));
        }

        #[test]
        fn reader_options_mapping_covers_schema_open_pruning_and_read() {
            let mut table = TableParquetOptions::default();
            table.global.pushdown_filters = true;
            table.global.reorder_filters = false;
            table.global.enable_page_index = true;
            table.global.bloom_filter_on_read = false;
            table.global.skip_metadata = true;
            table.global.schema_force_view_types = true;
            table.global.binary_as_string = true;
            table.global.metadata_size_hint = Some(128 * 1024);
            table.global.coerce_int96 = Some(DFTimeUnit::Microsecond);
            table.global.coerce_int96_tz = Some("UTC".parse().unwrap());

            let opts = Par1Options::try_from_table_options(table)
                .unwrap()
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_utf8_mode(Utf8Mode::Replace)
                .with_verify_checksums(true);

            // `skip_metadata = true` MUST keep `use_embedded_arrow_schema = true`.
            let schema_opts = opts.to_schema_options().unwrap();
            assert!(schema_opts.use_embedded_arrow_schema());
            assert!(schema_opts.force_view_types());
            assert!(schema_opts.binary_as_string());
            assert_eq!(schema_opts.utf8_mode(), Utf8Mode::Replace);
            assert_eq!(schema_opts.int96_time_unit(), TimeUnit::Microsecond);
            assert_eq!(schema_opts.int96_timezone(), Some("UTC"));

            let open_opts = opts.to_open_options(Some(4096)).unwrap();
            assert_eq!(open_opts.file_size(), Some(4096));
            assert_eq!(open_opts.footer_size_hint(), Some(128 * 1024));
            assert_eq!(open_opts.page_index(), PageIndexPolicy::Optional);

            let footer_only = opts.to_footer_only_open_options(Some(4096)).unwrap();
            assert_eq!(footer_only.page_index(), PageIndexPolicy::Skip);

            let pruning = opts.to_pruning_options();
            assert!(pruning.row_group_stats);
            assert!(pruning.page_index);
            assert!(!pruning.bloom_filters);
            assert!(pruning.dictionary_pages);

            let _read = opts.to_read_options(Some(2048)).unwrap();

            // When pruning is disabled, stats/page-index/bloom pruning are turned off.
            let no_prune = opts.with_pruning(false);
            let pruning = no_prune.to_pruning_options();
            assert!(!pruning.row_group_stats);
            assert!(!pruning.page_index);
            assert!(!pruning.bloom_filters);
            assert!(pruning.dictionary_pages);
        }

        #[test]
        fn coerce_int96_tz_ignored_when_coerce_int96_unset() {
            let mut table = TableParquetOptions::default();
            table.global.coerce_int96 = None;
            table.global.coerce_int96_tz = Some("UTC".parse().unwrap());
            let opts = Par1Options::try_from_table_options(table).unwrap();
            let schema_opts = opts.to_schema_options().unwrap();
            assert_eq!(schema_opts.int96_time_unit(), TimeUnit::Nanosecond);
            assert_eq!(schema_opts.int96_timezone(), None);
        }
    }
}
