//! Configure Arrow schema embedding, file layout, and column encoding.
//!
//! Use [`WriteOptions::validate`] to check option values before opening a
//! writer. The writer also checks encoding compatibility with each column
//! and whether the requested codecs are enabled.

use arrow_schema::Schema;

use par1_ir::schema::{IrSchema, ir_to_parquet_schema};

use crate::schema::{DEFAULT_SCHEMA_ROOT, embed_arrow_schema};

pub use par1_writer::options::{
    BloomFilterOptions, BloomFilterPosition, ColumnOptions, DEFAULT_BLOOM_FILTER_FOR_DICTIONARY,
    DEFAULT_BLOOM_FILTER_FPP, DEFAULT_BLOOM_FILTER_NDV, DEFAULT_BLOOM_FILTER_POSITION,
    DEFAULT_COERCE_TYPES, DEFAULT_COLUMN_INDEX_TRUNCATE_LENGTH, DEFAULT_COMPRESSION,
    DEFAULT_CREATED_BY, DEFAULT_DATA_PAGE_ROWS, DEFAULT_DATA_PAGE_VERSION,
    DEFAULT_DELTA_BLOCK_SIZE, DEFAULT_DELTA_MINI_BLOCKS_PER_BLOCK, DEFAULT_DICTIONARY_ENABLED,
    DEFAULT_DICTIONARY_PAGE_BYTES, DEFAULT_MAX_ROW_GROUP_ROWS, DEFAULT_OFFSET_INDEX,
    DEFAULT_PAGE_BYTES, DEFAULT_PAGE_CHECKSUMS, DEFAULT_PAGE_HEADER_STATISTICS,
    DEFAULT_PAGE_V2_COMPRESSION_RATIO_THRESHOLD, DEFAULT_ROW_GROUP_DISTINCT_COUNTS,
    DEFAULT_STATISTICS_LEVEL, DEFAULT_STATISTICS_TRUNCATE_LENGTH, DEFAULT_WRITE_PATH_IN_SCHEMA,
    DataPageVersion, DeltaBinaryPackedOptions, StatisticsLevel,
};
use par1_writer::{
    ColumnDescriptor, ColumnPath, Compression, Encoding, GeoStatsAccumulator, KeyValue, Result,
    SchemaDescriptor, SortingColumn,
};

/// Options for [`ParquetWriter`](super::ParquetWriter),
/// [`AsyncParquetWriter`](super::AsyncParquetWriter), and
/// [`ColumnEncoder`](super::ColumnEncoder).
///
/// [`Self::with_column`] replaces the overrides for one leaf path.
/// Unset fields in [`ColumnOptions`] inherit file-wide defaults.
/// Repeated scalar settings keep the last value. [`Self::with_metadata`]
/// and [`Self::with_key_value_metadata`] append entries.
///
/// With the `ipc` feature, writers embed the Arrow schema by default under
/// `ARROW:schema`. Use [`Self::with_embed_arrow_schema`] to disable embedding.
///
/// # Example
///
/// ```
/// use par1_arrow::writer::{
///     BloomFilterOptions, ColumnOptions, DataPageVersion, Encoding, WriteOptions,
/// };
///
/// # fn main() -> par1_arrow::writer::Result<()> {
/// let options = WriteOptions::new()
///     .with_data_page_version(DataPageVersion::V2)
///     .with_max_row_group_rows(Some(256 * 1024))
///     .with_column(
///         "user_id",
///         ColumnOptions::new()
///             .with_dictionary(false)
///             .with_encoding(Encoding::DELTA_BINARY_PACKED)
///             .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.01))),
///     );
/// options.validate()?;
///
/// assert!(options.embed_arrow_schema());
/// assert_eq!(
///     options.column_encoding(&"user_id".into()),
///     Some(Encoding::DELTA_BINARY_PACKED)
/// );
/// assert!(!options.column_dictionary(&"user_id".into()));
/// assert!(options.column_bloom_filter(&"user_id".into()).is_some());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct WriteOptions {
    pub(super) native: par1_writer::WriteOptions,
    embed_arrow_schema: bool,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            native: par1_writer::WriteOptions::default(),
            embed_arrow_schema: true,
        }
    }
}

impl WriteOptions {
    /// Default writer options with embedded Arrow schema metadata enabled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates all file-level and per-column settings.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// for invalid options.
    pub fn validate(&self) -> Result<()> {
        self.native.validate()
    }

    /// Whether to embed the Arrow schema under the `ARROW:schema` key in file
    /// metadata (defaults to `true`).
    ///
    /// Requires the `ipc` feature; when `ipc` is disabled, this option is a
    /// no-op and no `ARROW:schema` metadata entry is written.
    pub fn with_embed_arrow_schema(mut self, embed: bool) -> Self {
        self.embed_arrow_schema = embed;
        self
    }

    /// Whether embedding the Arrow schema in file metadata is enabled.
    ///
    /// Embedding is a no-op when the `ipc` feature is disabled.
    pub fn embed_arrow_schema(&self) -> bool {
        self.embed_arrow_schema
    }

    /// Sets the default data page wire format version (defaults to
    /// [`DEFAULT_DATA_PAGE_VERSION`]).
    ///
    /// Controls only data page layout (`DATA_PAGE` vs `DATA_PAGE_V2`);
    /// `FileMetaData.version` is always written as `1` per the Parquet
    /// specification.
    pub fn with_data_page_version(mut self, version: DataPageVersion) -> Self {
        self.native = self.native.with_data_page_version(version);
        self
    }

    /// Sets the maximum rows per row group, or `None` for unlimited (defaults
    /// to `Some(DEFAULT_MAX_ROW_GROUP_ROWS)`).
    ///
    /// When [`Self::with_max_row_group_bytes`] is also set, sequential writers
    /// close a row group at whichever limit is reached first. Must be at least
    /// `1` when `Some`.
    pub fn with_max_row_group_rows(mut self, rows: Option<usize>) -> Self {
        self.native = self.native.with_max_row_group_rows(rows);
        self
    }

    /// Sets the maximum estimated encoded bytes per row group, or `None` for
    /// unlimited (the default).
    ///
    /// When [`Self::with_max_row_group_rows`] is also set, sequential writers
    /// close a row group at whichever limit is reached first. Must be at least
    /// `1` when `Some`.
    pub fn with_max_row_group_bytes(mut self, bytes: Option<usize>) -> Self {
        self.native = self.native.with_max_row_group_bytes(bytes);
        self
    }

    /// Sets whether per-page CRC-32 checksums are written (defaults to
    /// [`DEFAULT_PAGE_CHECKSUMS`]).
    pub fn with_page_checksums(mut self, enabled: bool) -> Self {
        self.native = self.native.with_page_checksums(enabled);
        self
    }

    /// Sets whether Offset Indexes are written (defaults to
    /// [`DEFAULT_OFFSET_INDEX`]).
    ///
    /// Even when set to `false`, Offset Indexes remain enabled automatically
    /// whenever [`StatisticsLevel::Page`] is explicitly configured file-wide
    /// or on any column, keeping Column Indexes paired with page locations.
    pub fn with_offset_index(mut self, enabled: bool) -> Self {
        self.native = self.native.with_offset_index(enabled);
        self
    }

    /// Sets where Bloom filters are placed in the file.
    pub fn with_bloom_filter_position(mut self, position: BloomFilterPosition) -> Self {
        self.native = self.native.with_bloom_filter_position(position);
        self
    }

    /// Sets whether dictionary-only column chunks also emit Bloom filters.
    pub fn with_bloom_filter_for_dictionary(mut self, enabled: bool) -> Self {
        self.native = self.native.with_bloom_filter_for_dictionary(enabled);
        self
    }

    /// Sets the byte truncation limit for chunk and page header statistics.
    pub fn with_statistics_truncate_length(mut self, len: Option<usize>) -> Self {
        self.native = self.native.with_statistics_truncate_length(len);
        self
    }

    /// Sets the byte truncation limit for Column Index min/max values.
    pub fn with_column_index_truncate_length(mut self, len: Option<usize>) -> Self {
        self.native = self.native.with_column_index_truncate_length(len);
        self
    }

    /// Sets whether per-row-group distinct value counts are written.
    pub fn with_row_group_distinct_counts(mut self, enabled: bool) -> Self {
        self.native = self.native.with_row_group_distinct_counts(enabled);
        self
    }

    /// Sets the `created_by` string stored in the file footer.
    pub fn with_created_by(mut self, created_by: impl Into<String>) -> Self {
        self.native = self.native.with_created_by(created_by);
        self
    }

    /// Appends a single key-value entry to the file footer metadata.
    ///
    /// For geospatial columns declaring `"projjson:<key>"` CRS references,
    /// initial metadata provided here (or via [`Self::with_key_value_metadata`])
    /// is the sole source used to resolve those keys during writing; incoming
    /// `RecordBatch` schema metadata is not consulted.
    pub fn with_metadata(mut self, key: impl Into<String>, value: Option<String>) -> Self {
        self.native = self.native.with_metadata(key, value);
        self
    }

    /// Appends multiple key-value entries to the file footer metadata.
    pub fn with_key_value_metadata(mut self, kvs: impl IntoIterator<Item = KeyValue>) -> Self {
        self.native = self.native.with_key_value_metadata(kvs);
        self
    }

    /// Sets the sorting columns recorded on every row group.
    pub fn with_sorting_columns(mut self, columns: Vec<SortingColumn>) -> Self {
        self.native = self.native.with_sorting_columns(columns);
        self
    }

    /// Sets whether Arrow types are coerced for wider reader compatibility.
    pub fn with_coerce_types(mut self, enabled: bool) -> Self {
        self.native = self.native.with_coerce_types(enabled);
        self
    }

    /// Sets whether `ColumnMetaData.path_in_schema` is written on column chunk
    /// metadata (defaults to `true`).
    ///
    /// # Compatibility
    ///
    /// `ColumnMetaData.path_in_schema` is declared `required` (field 3) in
    /// `parquet.thrift`. Setting this to `false` produces non-standard footers
    /// that strict Parquet readers — including DuckDB, `parquet-java` (Spark),
    /// and `arrow-cpp` (PyArrow) — reject; only readers that reconstruct leaf
    /// paths from the schema tree (such as `par1` and `arrow-rs`) accept them.
    /// Keep the default `true` for interoperable Parquet files.
    pub fn with_write_path_in_schema(mut self, enabled: bool) -> Self {
        self.native = self.native.with_write_path_in_schema(enabled);
        self
    }

    /// Sets the Parquet schema root name (defaults to `"arrow_schema"`).
    pub fn with_schema_root(mut self, root: impl Into<String>) -> Self {
        self.native = self.native.with_schema_root(root);
        self
    }

    /// Uses an explicit Parquet schema whose leaves match the Arrow schema in
    /// order.
    pub fn with_parquet_schema(mut self, schema: SchemaDescriptor) -> Self {
        self.native = self.native.with_parquet_schema(schema);
        self
    }

    /// Sets a custom constructor for per-column-chunk
    /// [`GeospatialStatistics`](super::GeospatialStatistics) on `GEOMETRY` and
    /// `GEOGRAPHY` columns.
    ///
    /// When unset, `par1` computes ISO WKB bounding boxes and geometry type
    /// codes for `GEOMETRY` columns using
    /// [`WkbGeometryBounder`](par1_ir::geospatial::WkbGeometryBounder) and
    /// omits geospatial statistics for `GEOGRAPHY` columns. Returning `None`
    /// from `builder` omits geospatial statistics for that column. Ignored for
    /// columns with [`StatisticsLevel::None`].
    pub fn with_geo_stats<F>(mut self, builder: F) -> Self
    where
        F: Fn(&ColumnDescriptor) -> Option<Box<dyn GeoStatsAccumulator>> + Send + Sync + 'static,
    {
        self.native = self.native.with_geo_stats(builder);
        self
    }

    /// Replaces the file-wide default [`ColumnOptions`].
    pub fn with_column_defaults(mut self, defaults: ColumnOptions) -> Self {
        self.native = self.native.with_column_defaults(defaults);
        self
    }

    /// Replaces the overrides for `path`. Unset fields inherit file-wide defaults.
    pub fn with_column(mut self, path: impl Into<ColumnPath>, options: ColumnOptions) -> Self {
        self.native = self.native.with_column(path, options);
        self
    }

    /// Sets the default page compression codec for all columns (defaults to
    /// [`DEFAULT_COMPRESSION`]).
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.native = self.native.with_compression(compression);
        self
    }

    /// Sets the default fallback encoding used when dictionary encoding is
    /// disabled or abandoned (defaults to `PLAIN`).
    ///
    /// Dictionary encodings (`PLAIN_DICTIONARY` and `RLE_DICTIONARY`) are
    /// rejected by [`Self::validate`]; control dictionary encoding with
    /// [`Self::with_dictionary`] instead.
    pub fn with_encoding(mut self, encoding: Encoding) -> Self {
        self.native = self.native.with_encoding(encoding);
        self
    }

    /// Sets whether dictionary encoding is attempted by default for all
    /// columns (defaults to [`DEFAULT_DICTIONARY_ENABLED`]).
    pub fn with_dictionary(mut self, enabled: bool) -> Self {
        self.native = self.native.with_dictionary(enabled);
        self
    }

    /// Sets the default dictionary page byte limit before falling back to
    /// [`Self::with_encoding`] (defaults to [`DEFAULT_DICTIONARY_PAGE_BYTES`]).
    pub fn with_dictionary_page_bytes(mut self, limit: usize) -> Self {
        self.native = self.native.with_dictionary_page_bytes(limit);
        self
    }

    /// Sets the default uncompressed data page byte target for all columns
    /// (defaults to [`DEFAULT_PAGE_BYTES`]).
    pub fn with_data_page_bytes(mut self, limit: usize) -> Self {
        self.native = self.native.with_data_page_bytes(limit);
        self
    }

    /// Sets the default maximum rows per data page for all columns (defaults
    /// to [`DEFAULT_DATA_PAGE_ROWS`]; must be at least `1`).
    pub fn with_data_page_rows(mut self, limit: usize) -> Self {
        self.native = self.native.with_data_page_rows(limit);
        self
    }

    /// Sets the default statistics level for all columns (defaults to
    /// [`DEFAULT_STATISTICS_LEVEL`]).
    pub fn with_statistics(mut self, level: StatisticsLevel) -> Self {
        self.native = self.native.with_statistics(level);
        self
    }

    /// Sets whether page statistics are written into page headers by default.
    pub fn with_page_header_statistics(mut self, enabled: bool) -> Self {
        self.native = self.native.with_page_header_statistics(enabled);
        self
    }

    /// Sets the default Bloom filter setting for all columns.
    ///
    /// `BOOLEAN` columns never emit Bloom filters because Parquet's Bloom
    /// filter specification is defined only over byte-encoded `PLAIN` values,
    /// not bit-packed booleans.
    pub fn with_bloom_filter(mut self, filter: Option<BloomFilterOptions>) -> Self {
        self.native = self.native.with_bloom_filter(filter);
        self
    }

    /// Sets the default Data Page v2 compression ratio threshold for all
    /// columns.
    pub fn with_page_v2_compression_ratio_threshold(mut self, ratio: f64) -> Self {
        self.native = self.native.with_page_v2_compression_ratio_threshold(ratio);
        self
    }

    /// Sets the default `DELTA_BINARY_PACKED` block layout for all columns.
    pub fn with_delta_binary_packed(mut self, options: DeltaBinaryPackedOptions) -> Self {
        self.native = self.native.with_delta_binary_packed(options);
        self
    }

    /// Default data page format version.
    pub fn data_page_version(&self) -> DataPageVersion {
        self.native.data_page_version()
    }

    /// Maximum rows per row group, or `None` when unlimited.
    pub fn max_row_group_rows(&self) -> Option<usize> {
        self.native.max_row_group_rows()
    }

    /// Maximum estimated encoded bytes per row group, or `None` when unlimited.
    pub fn max_row_group_bytes(&self) -> Option<usize> {
        self.native.max_row_group_bytes()
    }

    /// Whether per-page CRC-32 checksums are written.
    pub fn page_checksums(&self) -> bool {
        self.native.page_checksums()
    }

    /// Whether Offset Indexes will be written.
    pub fn offset_index(&self) -> bool {
        self.native.offset_index()
    }

    /// Where Bloom filters are placed in the file.
    pub fn bloom_filter_position(&self) -> BloomFilterPosition {
        self.native.bloom_filter_position()
    }

    /// Whether dictionary-only column chunks also emit Bloom filters.
    pub fn bloom_filter_for_dictionary(&self) -> bool {
        self.native.bloom_filter_for_dictionary()
    }

    /// Truncation limit for chunk and page header statistics.
    pub fn statistics_truncate_length(&self) -> Option<usize> {
        self.native.statistics_truncate_length()
    }

    /// Truncation limit for Column Index min/max values.
    pub fn column_index_truncate_length(&self) -> Option<usize> {
        self.native.column_index_truncate_length()
    }

    /// Whether per-row-group distinct counts are written.
    pub fn row_group_distinct_counts(&self) -> bool {
        self.native.row_group_distinct_counts()
    }

    /// `created_by` string written to the file metadata.
    pub fn created_by(&self) -> &str {
        self.native.created_by()
    }

    /// Accumulated footer key-value metadata entries.
    pub fn key_value_metadata(&self) -> &[KeyValue] {
        self.native.key_value_metadata()
    }

    /// Sorting columns recorded on every row group.
    pub fn sorting_columns(&self) -> &[SortingColumn] {
        self.native.sorting_columns()
    }

    /// Whether Arrow types are coerced for wider reader compatibility.
    pub fn coerce_types(&self) -> bool {
        self.native.coerce_types()
    }

    /// Whether `path_in_schema` is written on column chunk metadata.
    pub fn write_path_in_schema(&self) -> bool {
        self.native.write_path_in_schema()
    }

    /// Explicit Parquet schema root name, if configured.
    pub fn schema_root(&self) -> Option<&str> {
        self.native.schema_root()
    }

    /// Explicit Parquet schema override, if configured.
    pub fn parquet_schema(&self) -> Option<&SchemaDescriptor> {
        self.native.parquet_schema()
    }

    /// Whether a custom geospatial statistics accumulator constructor is
    /// configured via [`Self::with_geo_stats`].
    pub fn has_custom_geo_stats(&self) -> bool {
        self.native.has_custom_geo_stats()
    }

    /// File-wide default [`ColumnOptions`].
    pub fn column_defaults(&self) -> &ColumnOptions {
        self.native.column_defaults()
    }

    /// Per-column override registered for `path`, if any.
    pub fn column_override(&self, path: &ColumnPath) -> Option<&ColumnOptions> {
        self.native.column_override(path)
    }

    /// Iterates over all registered per-column overrides.
    pub fn column_overrides(&self) -> impl Iterator<Item = (&ColumnPath, &ColumnOptions)> {
        self.native.column_overrides()
    }

    /// Default uncompressed data page byte target.
    pub fn data_page_bytes(&self) -> usize {
        self.native.data_page_bytes()
    }

    /// Default dictionary page byte limit.
    pub fn dictionary_page_bytes(&self) -> usize {
        self.native.dictionary_page_bytes()
    }

    /// Default data page row count limit.
    pub fn data_page_rows(&self) -> usize {
        self.native.data_page_rows()
    }

    /// Default Data Page v2 compression ratio threshold.
    pub fn page_v2_compression_ratio_threshold(&self) -> f64 {
        self.native.page_v2_compression_ratio_threshold()
    }

    /// Resolved data page version for `col`.
    pub fn column_data_page_version(&self, col: &ColumnPath) -> DataPageVersion {
        self.native.column_data_page_version(col)
    }

    /// Resolved compression codec for `col`.
    pub fn column_compression(&self, col: &ColumnPath) -> Compression {
        self.native.column_compression(col)
    }

    /// Explicit fallback encoding for `col`, or `None` for the default.
    pub fn column_encoding(&self, col: &ColumnPath) -> Option<Encoding> {
        self.native.column_encoding(col)
    }

    /// Whether dictionary encoding is enabled for `col`.
    pub fn column_dictionary(&self, col: &ColumnPath) -> bool {
        self.native.column_dictionary(col)
    }

    /// Resolved dictionary page byte limit for `col`.
    pub fn column_dictionary_page_bytes(&self, col: &ColumnPath) -> usize {
        self.native.column_dictionary_page_bytes(col)
    }

    /// Resolved uncompressed data page byte target for `col`.
    pub fn column_data_page_bytes(&self, col: &ColumnPath) -> usize {
        self.native.column_data_page_bytes(col)
    }

    /// Resolved data page row count limit for `col`.
    pub fn column_data_page_rows(&self, col: &ColumnPath) -> usize {
        self.native.column_data_page_rows(col)
    }

    /// Resolved statistics level for `col`.
    pub fn column_statistics(&self, col: &ColumnPath) -> StatisticsLevel {
        self.native.column_statistics(col)
    }

    /// Whether page statistics are duplicated into page headers for `col`.
    pub fn column_page_header_statistics(&self, col: &ColumnPath) -> bool {
        self.native.column_page_header_statistics(col)
    }

    /// Resolved Bloom filter options for `col`, with an unset `ndv` derived
    /// from [`Self::max_row_group_rows`].
    pub fn column_bloom_filter(&self, col: &ColumnPath) -> Option<BloomFilterOptions> {
        self.native.column_bloom_filter(col)
    }

    /// Resolved Data Page v2 compression ratio threshold for `col`.
    pub fn column_page_v2_compression_ratio_threshold(&self, col: &ColumnPath) -> f64 {
        self.native.column_page_v2_compression_ratio_threshold(col)
    }

    /// Explicit `DELTA_BINARY_PACKED` block geometry for `col`, if configured.
    pub fn column_delta_binary_packed(&self, col: &ColumnPath) -> Option<DeltaBinaryPackedOptions> {
        self.native.column_delta_binary_packed(col)
    }

    /// Converts Arrow-level options into native [`par1_writer::WriteOptions`],
    /// resolving the Parquet schema from `ir` and embedding `ARROW:schema` when
    /// requested.
    pub(super) fn into_native_for_schema(
        self,
        schema: &Schema,
        ir: &IrSchema,
    ) -> Result<par1_writer::WriteOptions> {
        let mut native = self.native;
        let parquet = match native.parquet_schema() {
            Some(parquet) => parquet.clone(),
            None => ir_to_parquet_schema(
                ir,
                native.coerce_types(),
                Some(native.schema_root().unwrap_or(DEFAULT_SCHEMA_ROOT)),
            )?,
        };
        // Embedding is a no-op when the `ipc` feature is disabled.
        if self.embed_arrow_schema {
            let kvs = native.key_value_metadata();
            let mut metadata = (!kvs.is_empty()).then(|| kvs.to_vec());
            #[cfg(feature = "ipc")]
            if let Some(entries) = &mut metadata {
                entries.retain(|kv| kv.key() != crate::schema::ARROW_SCHEMA_META_KEY);
            }
            embed_arrow_schema(schema, &mut metadata);
            native = native.with_replaced_key_value_metadata(metadata.unwrap_or_default());
        }
        Ok(native.with_parquet_schema(parquet))
    }
}

impl From<par1_writer::WriteOptions> for WriteOptions {
    fn from(native: par1_writer::WriteOptions) -> Self {
        Self {
            native,
            embed_arrow_schema: true,
        }
    }
}
