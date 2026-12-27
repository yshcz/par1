//! Configure file layout and column encoding with [`WriteOptions`].
//!
//! # Column settings
//!
//! Set file-wide defaults with [`WriteOptions::with_column_defaults`] or
//! individual setters such as [`WriteOptions::with_compression`]. Use
//! [`WriteOptions::with_column`] to override settings for one leaf path.
//! Reusing a path replaces its previous [`ColumnOptions`]. Unset fields
//! inherit the file-wide defaults.
//!
//! [`WriteOptions::validate`] checks limits and option values. Constructors
//! also check the selected encodings against the schema and the requested
//! codecs against the enabled features.
//!
//! # Page layout and row groups
//!
//! - Dictionary encoding is enabled by default. If disabled or abandoned,
//!   the writer uses `PLAIN` for both page versions unless you choose another
//!   fallback with [`WriteOptions::with_encoding`]. Control dictionary use
//!   with [`WriteOptions::with_dictionary`].
//! - Offset indexes are enabled by default. Explicitly setting
//!   [`StatisticsLevel::Page`] for the file or any column keeps them enabled
//!   even if [`WriteOptions::with_offset_index`] is set to `false`.
//! - Sequential writers close a row group when it reaches the row limit or
//!   the estimated byte limit. [`WriteOptions::with_max_row_group_rows`]
//!   defaults to `Some(1_048_576)`. [`WriteOptions::with_max_row_group_bytes`]
//!   defaults to `None`.

use std::collections::HashMap;
use std::fmt;
use std::panic::AssertUnwindSafe;
use std::str::FromStr;
use std::sync::Arc;

pub use crate::file::BloomFilterPosition;
use crate::geospatial::{GeoStats, GeoStatsAccumulator};

type GeoStatsFn = dyn Fn(&par1_format::schema::ColumnDescriptor) -> Option<Box<dyn GeoStatsAccumulator>>
    + Send
    + Sync;

struct SharedGeoStatsBuilder(AssertUnwindSafe<Arc<GeoStatsFn>>);

impl Clone for SharedGeoStatsBuilder {
    fn clone(&self) -> Self {
        Self(AssertUnwindSafe(Arc::clone(&self.0.0)))
    }
}

impl fmt::Debug for SharedGeoStatsBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SharedGeoStatsBuilder(..)")
    }
}

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{KeyValue, SortingColumn};
use par1_format::schema::{ColumnPath, SchemaDescriptor};
use par1_format::types::{Compression, Encoding};

/// Default data page uncompressed byte limit (`1 MiB`).
pub const DEFAULT_PAGE_BYTES: usize = 1024 * 1024;
/// Default data page format version ([`DataPageVersion::V1`]).
pub const DEFAULT_DATA_PAGE_VERSION: DataPageVersion = DataPageVersion::V1;
/// Default page compression ([`Compression::UNCOMPRESSED`]).
pub const DEFAULT_COMPRESSION: Compression = Compression::UNCOMPRESSED;
/// Default dictionary encoding toggle (`true`).
pub const DEFAULT_DICTIONARY_ENABLED: bool = true;
/// Default dictionary page byte limit (`1 MiB`).
pub const DEFAULT_DICTIONARY_PAGE_BYTES: usize = DEFAULT_PAGE_BYTES;
/// Default data page row count limit (`20_000`).
pub const DEFAULT_DATA_PAGE_ROWS: usize = 20_000;
/// Default statistics level ([`StatisticsLevel::Page`]).
pub const DEFAULT_STATISTICS_LEVEL: StatisticsLevel = StatisticsLevel::Page;
/// Default toggle for duplicating statistics in page headers (`false`).
pub const DEFAULT_PAGE_HEADER_STATISTICS: bool = false;
/// Default maximum rows per row group (`1_048_576`).
pub const DEFAULT_MAX_ROW_GROUP_ROWS: usize = 1024 * 1024;
/// Default toggle for writing Bloom filters on dictionary-only chunks (`true`).
pub const DEFAULT_BLOOM_FILTER_FOR_DICTIONARY: bool = true;
/// Default location for Bloom filters ([`BloomFilterPosition::AfterRowGroup`]).
pub const DEFAULT_BLOOM_FILTER_POSITION: BloomFilterPosition = BloomFilterPosition::AfterRowGroup;
/// Default `created_by` string stored in the Parquet file metadata.
pub const DEFAULT_CREATED_BY: &str = concat!("par1 version ", env!("CARGO_PKG_VERSION"));
/// Default truncation length for min/max values in Column Indexes (`Some(64)`).
pub const DEFAULT_COLUMN_INDEX_TRUNCATE_LENGTH: Option<usize> = Some(64);
/// Default false-positive probability for [`BloomFilterOptions`] (`0.05`).
pub const DEFAULT_BLOOM_FILTER_FPP: f64 = 0.05;
/// Default NDV fallback when no row-group row limit is configured.
pub const DEFAULT_BLOOM_FILTER_NDV: u64 = DEFAULT_MAX_ROW_GROUP_ROWS as u64;
/// Default truncation length for min/max values in chunk/page statistics (`Some(64)`).
pub const DEFAULT_STATISTICS_TRUNCATE_LENGTH: Option<usize> = Some(64);
/// Default toggle for emitting Offset Indexes (`true`).
pub const DEFAULT_OFFSET_INDEX: bool = true;
/// Default toggle for coercing schema types for wider reader compatibility (`false`).
pub const DEFAULT_COERCE_TYPES: bool = false;
/// Default toggle for writing per-row-group distinct value counts (`false`).
pub const DEFAULT_ROW_GROUP_DISTINCT_COUNTS: bool = false;
/// Default compression ratio threshold for Data Page v2 (`1.0`).
pub const DEFAULT_PAGE_V2_COMPRESSION_RATIO_THRESHOLD: f64 = 1.0;
/// Default toggle for writing `path_in_schema` on column chunk metadata (`true`).
pub const DEFAULT_WRITE_PATH_IN_SCHEMA: bool = true;
/// Default toggle for emitting per-page CRC-32 checksums (`false`).
pub const DEFAULT_PAGE_CHECKSUMS: bool = false;
/// Default toggle for rejecting decimal values whose magnitude exceeds their
/// declared precision (`false`, matching `arrow-rs` truncation behavior).
pub const DEFAULT_VALIDATE_DECIMAL_PRECISION: bool = false;
/// Default `DELTA_BINARY_PACKED` block size (`128`).
pub const DEFAULT_DELTA_BLOCK_SIZE: usize = 128;
/// Default `DELTA_BINARY_PACKED` mini-blocks per block (`4`).
pub const DEFAULT_DELTA_MINI_BLOCKS_PER_BLOCK: usize = 4;

/// Selects the data page layout, including how levels and values are compressed.
///
/// Both versions use `PLAIN` as the default fallback encoding. Override it
/// with [`WriteOptions::with_encoding`] or [`ColumnOptions::with_encoding`].
/// The writer records `1` in `FileMetaData.version` for either layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DataPageVersion {
    /// Original `DATA_PAGE` (`DataPageHeader`), widest reader compatibility.
    #[default]
    V1,
    /// `DATA_PAGE_V2` (`DataPageHeaderV2`) with separate uncompressed level
    /// blocks and optional per-page compression skip.
    V2,
}

impl FromStr for DataPageVersion {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "v1" | "V1" | "1" => Ok(Self::V1),
            "v2" | "V2" | "2" => Ok(Self::V2),
            _ => Err(format!("invalid data page version: {s}")),
        }
    }
}

/// Which statistics the writer computes and stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StatisticsLevel {
    /// Do not write statistics.
    None,
    /// Column chunk statistics only (no Column Index).
    Chunk,
    /// Column chunk statistics and page-level Column Indexes.
    #[default]
    Page,
}

impl FromStr for StatisticsLevel {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "none" | "NONE" => Ok(Self::None),
            "chunk" | "CHUNK" => Ok(Self::Chunk),
            "page" | "PAGE" => Ok(Self::Page),
            _ => Err(format!("invalid statistics level: {s}")),
        }
    }
}

/// Sizing parameters for a column's Split Block Bloom Filter.
///
/// A filter is sized for `ndv` distinct values at false-positive probability
/// `fpp`, then folded down to the smallest power-of-two size that still meets
/// `fpp` once values are inserted. When `ndv` is unset (`None`), it resolves
/// to [`WriteOptions::max_row_group_rows`] (or [`DEFAULT_BLOOM_FILTER_NDV`]
/// when row groups have no row limit).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BloomFilterOptions {
    fpp: Option<f64>,
    ndv: Option<u64>,
}

impl BloomFilterOptions {
    /// Default options (`fpp = 0.05`, `ndv` derived from row group size).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the target false-positive probability, which must lie in
    /// `(0.0, 1.0)` (checked during [`WriteOptions::validate`]).
    pub fn with_fpp(mut self, fpp: f64) -> Self {
        self.fpp = Some(fpp);
        self
    }

    /// Sets the expected number of distinct values per row group.
    ///
    /// Overestimating increases peak writer memory while encoding, not the
    /// final size on disk after folding.
    pub fn with_ndv(mut self, ndv: u64) -> Self {
        self.ndv = Some(ndv);
        self
    }

    /// Target false-positive probability (defaults to
    /// [`DEFAULT_BLOOM_FILTER_FPP`]).
    pub fn fpp(&self) -> f64 {
        self.fpp.unwrap_or(DEFAULT_BLOOM_FILTER_FPP)
    }

    /// Explicitly configured distinct-value estimate, or `None` if derived
    /// from [`WriteOptions::max_row_group_rows`].
    pub fn ndv(&self) -> Option<u64> {
        self.ndv
    }

    /// Validates that `fpp` is strictly between `0.0` and `1.0`.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput) if `fpp` is not in `(0.0, 1.0)`.
    pub fn validate(&self) -> Result<()> {
        let fpp = self.fpp();
        if fpp > 0.0 && fpp < 1.0 {
            Ok(())
        } else {
            Err(ParquetError::invalid_input_fmt(format_args!(
                "bloom filter fpp must be between 0.0 and 1.0 exclusive, got {fpp}"
            )))
        }
    }
}

/// Block geometry for `DELTA_BINARY_PACKED` integer encoding.
///
/// The Parquet format requires `block_size` to be a positive multiple of `128`,
/// `mini_blocks_per_block` to be a positive divisor of `block_size`, and
/// `block_size / mini_blocks_per_block` to be a multiple of `32`. Validation
/// happens in [`Self::validate`] / [`WriteOptions::validate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaBinaryPackedOptions {
    block_size: usize,
    mini_blocks_per_block: usize,
}

impl Default for DeltaBinaryPackedOptions {
    fn default() -> Self {
        Self {
            block_size: DEFAULT_DELTA_BLOCK_SIZE,
            mini_blocks_per_block: DEFAULT_DELTA_MINI_BLOCKS_PER_BLOCK,
        }
    }
}

impl DeltaBinaryPackedOptions {
    /// Creates block geometry options without panicking; call
    /// [`Self::validate`] or pass via [`WriteOptions`] to check format rules.
    pub const fn new(block_size: usize, mini_blocks_per_block: usize) -> Self {
        Self {
            block_size,
            mini_blocks_per_block,
        }
    }

    /// Number of values per block.
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Number of mini-blocks per block.
    pub const fn mini_blocks_per_block(&self) -> usize {
        self.mini_blocks_per_block
    }

    /// Validates the block layout against the Parquet specification.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput) if the layout is not permitted.
    pub fn validate(&self) -> Result<()> {
        if self.block_size == 0 || !self.block_size.is_multiple_of(128) {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "delta binary packed block size must be a positive multiple of 128, got {}",
                self.block_size
            )));
        }
        if self.mini_blocks_per_block == 0
            || !self.block_size.is_multiple_of(self.mini_blocks_per_block)
        {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "delta binary packed mini block count must be a positive divisor of block size, got {} for block size {}",
                self.mini_blocks_per_block, self.block_size
            )));
        }
        let mini_block_size = self.block_size / self.mini_blocks_per_block;
        if !mini_block_size.is_multiple_of(32) {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "delta binary packed mini block size must be a multiple of 32, got {mini_block_size}"
            )));
        }
        Ok(())
    }
}

/// Per-column encoding, compression, paging, statistics, and Bloom filter
/// overrides.
///
/// Unset fields (`None`) inherit from [`WriteOptions`]'s file-wide defaults.
///
/// ```
/// use par1_writer::{BloomFilterOptions, ColumnOptions, Compression, Encoding, WriteOptions};
///
/// let options = WriteOptions::new()
///     .with_column(
///         "user_id",
///         ColumnOptions::new()
///             .with_encoding(Encoding::DELTA_BINARY_PACKED)
///             .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.01))),
///     );
/// assert_eq!(
///     options.column_encoding(&"user_id".into()),
///     Some(Encoding::DELTA_BINARY_PACKED)
/// );
/// assert_eq!(options.column_compression(&"user_id".into()), Compression::UNCOMPRESSED);
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ColumnOptions {
    data_page_version: Option<DataPageVersion>,
    compression: Option<Compression>,
    encoding: Option<Encoding>,
    dictionary: Option<bool>,
    dictionary_page_bytes: Option<usize>,
    data_page_bytes: Option<usize>,
    data_page_rows: Option<usize>,
    statistics: Option<StatisticsLevel>,
    page_header_statistics: Option<bool>,
    /// `None` = inherit default, `Some(None)` = explicitly disabled,
    /// `Some(Some(opts))` = explicitly enabled with `opts`.
    #[expect(
        clippy::option_option,
        reason = "tri-state override: None inherits, Some(None) disables, Some(Some(_)) enables"
    )]
    bloom_filter: Option<Option<BloomFilterOptions>>,
    page_v2_compression_ratio_threshold: Option<f64>,
    delta_binary_packed: Option<DeltaBinaryPackedOptions>,
}

impl ColumnOptions {
    /// Empty overrides (every field inherits from [`WriteOptions`] defaults).
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the data page format version for this column.
    pub fn with_data_page_version(mut self, version: DataPageVersion) -> Self {
        self.data_page_version = Some(version);
        self
    }

    /// Overrides the page compression codec for this column.
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = Some(compression);
        self
    }

    /// Overrides the fallback encoding used when dictionary encoding is
    /// disabled or abandoned. Dictionary encodings (`PLAIN_DICTIONARY` /
    /// `RLE_DICTIONARY`) are rejected by [`Self::validate`].
    pub fn with_encoding(mut self, encoding: Encoding) -> Self {
        self.encoding = Some(encoding);
        self
    }

    /// Overrides whether dictionary encoding is attempted for this column.
    pub fn with_dictionary(mut self, enabled: bool) -> Self {
        self.dictionary = Some(enabled);
        self
    }

    /// Overrides the dictionary page byte limit before falling back to
    /// [`Self::with_encoding`].
    pub fn with_dictionary_page_bytes(mut self, limit: usize) -> Self {
        self.dictionary_page_bytes = Some(limit);
        self
    }

    /// Overrides the uncompressed data page byte target.
    pub fn with_data_page_bytes(mut self, limit: usize) -> Self {
        self.data_page_bytes = Some(limit);
        self
    }

    /// Overrides the maximum rows per data page (must be `>= 1`).
    pub fn with_data_page_rows(mut self, limit: usize) -> Self {
        self.data_page_rows = Some(limit);
        self
    }

    /// Overrides the statistics level for this column.
    pub fn with_statistics(mut self, level: StatisticsLevel) -> Self {
        self.statistics = Some(level);
        self
    }

    /// Overrides whether page statistics are also written into each page header.
    pub fn with_page_header_statistics(mut self, enabled: bool) -> Self {
        self.page_header_statistics = Some(enabled);
        self
    }

    /// Explicitly enables (`Some(opts)`) or disables (`None`) Bloom filters for
    /// this column, overriding any file-wide default.
    ///
    /// `BOOLEAN` columns never emit Bloom filters because Parquet's Bloom
    /// filter specification is defined only over byte-encoded `PLAIN` values,
    /// not bit-packed booleans.
    pub fn with_bloom_filter(mut self, filter: Option<BloomFilterOptions>) -> Self {
        self.bloom_filter = Some(filter);
        self
    }

    /// Overrides the compression ratio threshold (`uncompressed / compressed`)
    /// below which Data Page v2 stores page values uncompressed. Must be a
    /// positive finite float.
    pub fn with_page_v2_compression_ratio_threshold(mut self, ratio: f64) -> Self {
        self.page_v2_compression_ratio_threshold = Some(ratio);
        self
    }

    /// Overrides the `DELTA_BINARY_PACKED` block layout for this column.
    pub fn with_delta_binary_packed(mut self, options: DeltaBinaryPackedOptions) -> Self {
        self.delta_binary_packed = Some(options);
        self
    }

    /// Overridden data page version, if set.
    pub fn data_page_version(&self) -> Option<DataPageVersion> {
        self.data_page_version
    }

    /// Overridden compression codec, if set.
    pub fn compression(&self) -> Option<Compression> {
        self.compression
    }

    /// Overridden fallback encoding, if set.
    pub fn encoding(&self) -> Option<Encoding> {
        self.encoding
    }

    /// Overridden dictionary toggle, if set.
    pub fn dictionary(&self) -> Option<bool> {
        self.dictionary
    }

    /// Overridden dictionary page byte limit, if set.
    pub fn dictionary_page_bytes(&self) -> Option<usize> {
        self.dictionary_page_bytes
    }

    /// Overridden data page byte target, if set.
    pub fn data_page_bytes(&self) -> Option<usize> {
        self.data_page_bytes
    }

    /// Overridden data page row limit, if set.
    pub fn data_page_rows(&self) -> Option<usize> {
        self.data_page_rows
    }

    /// Overridden statistics level, if set.
    pub fn statistics(&self) -> Option<StatisticsLevel> {
        self.statistics
    }

    /// Overridden page-header statistics toggle, if set.
    pub fn page_header_statistics(&self) -> Option<bool> {
        self.page_header_statistics
    }

    /// Overridden Bloom filter setting: `None` means unset (inherit),
    /// `Some(None)` means explicitly disabled, `Some(Some(opts))` means
    /// explicitly enabled.
    pub fn bloom_filter(&self) -> Option<Option<BloomFilterOptions>> {
        self.bloom_filter
    }

    /// Overridden Data Page v2 compression ratio threshold, if set.
    pub fn page_v2_compression_ratio_threshold(&self) -> Option<f64> {
        self.page_v2_compression_ratio_threshold
    }

    /// Overridden `DELTA_BINARY_PACKED` block geometry, if set.
    pub fn delta_binary_packed(&self) -> Option<DeltaBinaryPackedOptions> {
        self.delta_binary_packed
    }

    /// Validates all configured overrides.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput) for invalid encodings, zero row
    /// limits, invalid Bloom filter FPP, non-positive/non-finite v2 threshold,
    /// or invalid delta block geometry.
    pub fn validate(&self) -> Result<()> {
        if let Some(encoding) = self.encoding
            && matches!(
                encoding,
                Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY
            )
        {
            return Err(ParquetError::invalid_input(
                "dictionary encoding cannot be used as fallback encoding",
            ));
        }
        if self.data_page_rows == Some(0) {
            return Err(ParquetError::invalid_input(
                "data_page_rows must be at least 1",
            ));
        }
        if let Some(Some(bloom)) = self.bloom_filter {
            bloom.validate()?;
        }
        if let Some(ratio) = self.page_v2_compression_ratio_threshold
            && !(ratio.is_finite() && ratio > 0.0)
        {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "page_v2_compression_ratio_threshold must be a positive finite number, got {ratio}"
            )));
        }
        if let Some(delta) = self.delta_binary_packed {
            delta.validate()?;
        }
        Ok(())
    }
}

/// Declarative configuration for [`ParquetWriter`](crate::ParquetWriter),
/// [`AsyncParquetWriter`](crate::AsyncParquetWriter), and
/// [`ColumnEncoder`](crate::ColumnEncoder).
///
/// Setting a scalar field twice keeps the last value; metadata entries added
/// via [`Self::with_metadata`] or [`Self::with_key_value_metadata`] accumulate.
/// Per-column overrides added via [`Self::with_column`] take precedence over
/// file-wide column defaults.
///
/// ```
/// use par1_writer::{
///     BloomFilterOptions, ColumnOptions, Compression, DataPageVersion, Encoding, WriteOptions,
/// };
///
/// # fn main() -> par1_writer::Result<()> {
/// let options = WriteOptions::new()
///     .with_data_page_version(DataPageVersion::V2)
///     .with_max_row_group_rows(Some(256 * 1024))
///     .with_compression(Compression::UNCOMPRESSED)
///     .with_column(
///         "id",
///         ColumnOptions::new()
///             .with_dictionary(false)
///             .with_encoding(Encoding::DELTA_BINARY_PACKED)
///             .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.01))),
///     );
/// options.validate()?;
///
/// assert_eq!(options.data_page_version(), DataPageVersion::V2);
/// assert_eq!(options.max_row_group_rows(), Some(256 * 1024));
/// assert!(!options.column_dictionary(&"id".into()));
/// assert_eq!(
///     options.column_encoding(&"id".into()),
///     Some(Encoding::DELTA_BINARY_PACKED)
/// );
/// assert!(options.column_bloom_filter(&"id".into()).is_some());
/// assert!(options.column_dictionary(&"other".into()));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct WriteOptions {
    max_row_group_rows: Option<usize>,
    max_row_group_bytes: Option<usize>,
    bloom_filter_position: BloomFilterPosition,
    bloom_filter_for_dictionary: bool,
    created_by: String,
    offset_index: bool,
    key_value_metadata: Vec<KeyValue>,
    sorting_columns: Vec<SortingColumn>,
    column_index_truncate_length: Option<usize>,
    statistics_truncate_length: Option<usize>,
    coerce_types: bool,
    row_group_distinct_counts: bool,
    write_path_in_schema: bool,
    page_checksums: bool,
    validate_decimal_precision: bool,
    schema_root: Option<String>,
    parquet_schema: Option<SchemaDescriptor>,
    geo_stats: Option<SharedGeoStatsBuilder>,
    default_column: ColumnOptions,
    columns: HashMap<ColumnPath, ColumnOptions>,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            max_row_group_rows: Some(DEFAULT_MAX_ROW_GROUP_ROWS),
            max_row_group_bytes: None,
            bloom_filter_position: DEFAULT_BLOOM_FILTER_POSITION,
            bloom_filter_for_dictionary: DEFAULT_BLOOM_FILTER_FOR_DICTIONARY,
            created_by: DEFAULT_CREATED_BY.to_string(),
            offset_index: DEFAULT_OFFSET_INDEX,
            key_value_metadata: Vec::new(),
            sorting_columns: Vec::new(),
            column_index_truncate_length: DEFAULT_COLUMN_INDEX_TRUNCATE_LENGTH,
            statistics_truncate_length: DEFAULT_STATISTICS_TRUNCATE_LENGTH,
            coerce_types: DEFAULT_COERCE_TYPES,
            row_group_distinct_counts: DEFAULT_ROW_GROUP_DISTINCT_COUNTS,
            write_path_in_schema: DEFAULT_WRITE_PATH_IN_SCHEMA,
            page_checksums: DEFAULT_PAGE_CHECKSUMS,
            validate_decimal_precision: DEFAULT_VALIDATE_DECIMAL_PRECISION,
            schema_root: None,
            parquet_schema: None,
            geo_stats: None,
            default_column: ColumnOptions::default(),
            columns: HashMap::new(),
        }
    }
}

impl WriteOptions {
    /// Default writer options (`DataPageVersion::V1`, `UNCOMPRESSED`,
    /// dictionary enabled, page statistics enabled, `1 MiB` data pages,
    /// `1_048_576` max rows per row group).
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates all file-level and per-column settings.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput) if any configured limit or option
    /// violates Parquet or writer invariants.
    pub fn validate(&self) -> Result<()> {
        if self.max_row_group_rows == Some(0) {
            return Err(ParquetError::invalid_input(
                "max_row_group_rows must be at least 1 or None",
            ));
        }
        if self.max_row_group_bytes == Some(0) {
            return Err(ParquetError::invalid_input(
                "max_row_group_bytes must be at least 1 or None",
            ));
        }
        if self.column_index_truncate_length == Some(0) {
            return Err(ParquetError::invalid_input(
                "column_index_truncate_length must be at least 1 or None",
            ));
        }
        if self.statistics_truncate_length == Some(0) {
            return Err(ParquetError::invalid_input(
                "statistics_truncate_length must be at least 1 or None",
            ));
        }
        self.default_column.validate()?;
        for column in self.columns.values() {
            column.validate()?;
        }
        Ok(())
    }

    /// Sets the default data page wire format version (defaults to
    /// [`DEFAULT_DATA_PAGE_VERSION`]).
    pub fn with_data_page_version(mut self, version: DataPageVersion) -> Self {
        self.default_column = self.default_column.with_data_page_version(version);
        self
    }

    /// Sets the maximum rows per row group, or `None` for unlimited (defaults
    /// to `Some(DEFAULT_MAX_ROW_GROUP_ROWS)`). With
    /// [`Self::with_max_row_group_bytes`], a row group closes at whichever
    /// limit is reached first.
    pub fn with_max_row_group_rows(mut self, rows: Option<usize>) -> Self {
        self.max_row_group_rows = rows;
        self
    }

    /// Sets the maximum estimated encoded bytes per row group, or `None` for
    /// unlimited (the default).
    pub fn with_max_row_group_bytes(mut self, bytes: Option<usize>) -> Self {
        self.max_row_group_bytes = bytes;
        self
    }

    /// Sets whether per-page CRC-32 checksums are written (defaults to
    /// [`DEFAULT_PAGE_CHECKSUMS`]).
    pub fn with_page_checksums(mut self, enabled: bool) -> Self {
        self.page_checksums = enabled;
        self
    }

    /// Sets whether Offset Indexes are written (defaults to
    /// [`DEFAULT_OFFSET_INDEX`]).
    ///
    /// When [`StatisticsLevel::Page`] is explicitly configured file-wide or on
    /// any column, Offset Indexes are kept automatically so the Column Index
    /// remains paired with its page locations.
    pub fn with_offset_index(mut self, enabled: bool) -> Self {
        self.offset_index = enabled;
        self
    }

    /// Sets where Bloom filters are placed in the file (defaults to
    /// [`DEFAULT_BLOOM_FILTER_POSITION`]).
    pub fn with_bloom_filter_position(mut self, position: BloomFilterPosition) -> Self {
        self.bloom_filter_position = position;
        self
    }

    /// Sets whether chunks whose data pages are all dictionary-encoded still
    /// emit a Bloom filter (defaults to
    /// [`DEFAULT_BLOOM_FILTER_FOR_DICTIONARY`]).
    pub fn with_bloom_filter_for_dictionary(mut self, enabled: bool) -> Self {
        self.bloom_filter_for_dictionary = enabled;
        self
    }

    /// Sets the byte truncation limit for min/max values in chunk and page
    /// header statistics, or `None` for no truncation (defaults to
    /// [`DEFAULT_STATISTICS_TRUNCATE_LENGTH`]).
    pub fn with_statistics_truncate_length(mut self, len: Option<usize>) -> Self {
        self.statistics_truncate_length = len;
        self
    }

    /// Sets the byte truncation limit for min/max values in Column Indexes, or
    /// `None` for no truncation (defaults to
    /// [`DEFAULT_COLUMN_INDEX_TRUNCATE_LENGTH`]).
    pub fn with_column_index_truncate_length(mut self, len: Option<usize>) -> Self {
        self.column_index_truncate_length = len;
        self
    }

    /// Sets whether per-row-group distinct value counts are recorded in column
    /// chunk statistics (defaults to [`DEFAULT_ROW_GROUP_DISTINCT_COUNTS`]).
    pub fn with_row_group_distinct_counts(mut self, enabled: bool) -> Self {
        self.row_group_distinct_counts = enabled;
        self
    }

    /// Sets the `created_by` string in the file footer (defaults to
    /// [`DEFAULT_CREATED_BY`]).
    pub fn with_created_by(mut self, created_by: impl Into<String>) -> Self {
        self.created_by = created_by.into();
        self
    }

    /// Appends a single key-value entry to the file footer metadata.
    ///
    /// For geospatial columns declaring `"projjson:<key>"` CRS references,
    /// initial metadata provided here (or via [`Self::with_key_value_metadata`])
    /// is the sole source used to resolve those keys during writing; duplicate
    /// keys referenced by `"projjson:<key>"` are rejected, and incoming batch
    /// schema metadata is not consulted.
    pub fn with_metadata(mut self, key: impl Into<String>, value: Option<String>) -> Self {
        self.key_value_metadata
            .push(KeyValue::new(key.into(), value));
        self
    }

    /// Appends multiple key-value entries to the file footer metadata.
    pub fn with_key_value_metadata(mut self, kvs: impl IntoIterator<Item = KeyValue>) -> Self {
        self.key_value_metadata.extend(kvs);
        self
    }

    /// Sets the sorting columns recorded on every row group (empty clears).
    pub fn with_sorting_columns(mut self, columns: Vec<SortingColumn>) -> Self {
        self.sorting_columns = columns;
        self
    }

    /// Sets whether input types are coerced to the Parquet annotations widest
    /// readers expect (defaults to [`DEFAULT_COERCE_TYPES`]).
    pub fn with_coerce_types(mut self, enabled: bool) -> Self {
        self.coerce_types = enabled;
        self
    }

    /// Sets whether `ColumnMetaData.path_in_schema` is written in each column
    /// chunk metadata (defaults to [`DEFAULT_WRITE_PATH_IN_SCHEMA`], `true`).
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
        self.write_path_in_schema = enabled;
        self
    }

    /// Sets the Parquet schema root element name (defaults to `"par1_schema"`).
    pub fn with_schema_root(mut self, root: impl Into<String>) -> Self {
        self.schema_root = Some(root.into());
        self
    }

    /// Controls whether non-null decimal values are checked against
    /// `±(10^precision - 1)` before encoding.
    ///
    /// Defaults to `false` to match `arrow-rs` (`ArrowWriter`), which truncates
    /// out-of-precision values to the physical Parquet storage width. Enable
    /// this to reject overflowing `Decimal32`, `Decimal64`, `Decimal128`, and
    /// `Decimal256` inputs with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn with_validate_decimal_precision(mut self, enabled: bool) -> Self {
        self.validate_decimal_precision = enabled;
        self
    }

    /// Uses an explicit Parquet schema instead of deriving one from the input
    /// schema. Its leaf columns must match those of the input schema in order.
    pub fn with_parquet_schema(mut self, schema: SchemaDescriptor) -> Self {
        self.parquet_schema = Some(schema);
        self
    }

    /// Sets a custom builder closure for per-column-chunk
    /// [`GeospatialStatistics`](crate::GeospatialStatistics) accumulators on
    /// `GEOMETRY` and `GEOGRAPHY` columns.
    ///
    /// When unset, the writer computes ISO WKB bounding boxes and geometry type
    /// codes for `GEOMETRY` columns using
    /// [`WkbGeometryBounder`](crate::geospatial::WkbGeometryBounder) and omits
    /// geospatial statistics for `GEOGRAPHY` columns. Ignored for columns with
    /// [`StatisticsLevel::None`].
    pub fn with_geo_stats<F>(mut self, builder: F) -> Self
    where
        F: Fn(&par1_format::schema::ColumnDescriptor) -> Option<Box<dyn GeoStatsAccumulator>>
            + Send
            + Sync
            + 'static,
    {
        self.geo_stats = Some(SharedGeoStatsBuilder(AssertUnwindSafe(Arc::new(builder))));
        self
    }

    /// Replaces the file-wide default [`ColumnOptions`].
    pub fn with_column_defaults(mut self, defaults: ColumnOptions) -> Self {
        self.default_column = defaults;
        self
    }

    /// Sets per-column overrides for `path` (replacing any earlier override for
    /// the same path). Unset fields in `options` inherit file-wide defaults.
    pub fn with_column(mut self, path: impl Into<ColumnPath>, options: ColumnOptions) -> Self {
        self.columns.insert(path.into(), options);
        self
    }

    /// Sets the default page compression codec for all columns.
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.default_column = self.default_column.with_compression(compression);
        self
    }

    /// Sets the default fallback encoding for all columns.
    pub fn with_encoding(mut self, encoding: Encoding) -> Self {
        self.default_column = self.default_column.with_encoding(encoding);
        self
    }

    /// Sets whether dictionary encoding is enabled by default for all columns.
    pub fn with_dictionary(mut self, enabled: bool) -> Self {
        self.default_column = self.default_column.with_dictionary(enabled);
        self
    }

    /// Sets the default dictionary page byte limit for all columns.
    pub fn with_dictionary_page_bytes(mut self, limit: usize) -> Self {
        self.default_column = self.default_column.with_dictionary_page_bytes(limit);
        self
    }

    /// Sets the default uncompressed data page byte target for all columns.
    pub fn with_data_page_bytes(mut self, limit: usize) -> Self {
        self.default_column = self.default_column.with_data_page_bytes(limit);
        self
    }

    /// Sets the default maximum rows per data page for all columns.
    pub fn with_data_page_rows(mut self, limit: usize) -> Self {
        self.default_column = self.default_column.with_data_page_rows(limit);
        self
    }

    /// Sets the default statistics level for all columns.
    pub fn with_statistics(mut self, level: StatisticsLevel) -> Self {
        self.default_column = self.default_column.with_statistics(level);
        self
    }

    /// Sets whether page statistics are written into page headers by default.
    pub fn with_page_header_statistics(mut self, enabled: bool) -> Self {
        self.default_column = self.default_column.with_page_header_statistics(enabled);
        self
    }

    /// Sets the default Bloom filter setting for all columns.
    ///
    /// `BOOLEAN` columns never emit Bloom filters because Parquet's Bloom
    /// filter specification is defined only over byte-encoded `PLAIN` values,
    /// not bit-packed booleans.
    pub fn with_bloom_filter(mut self, filter: Option<BloomFilterOptions>) -> Self {
        self.default_column = self.default_column.with_bloom_filter(filter);
        self
    }

    /// Sets the default Data Page v2 compression ratio threshold for all
    /// columns.
    pub fn with_page_v2_compression_ratio_threshold(mut self, ratio: f64) -> Self {
        self.default_column = self
            .default_column
            .with_page_v2_compression_ratio_threshold(ratio);
        self
    }

    /// Sets the default `DELTA_BINARY_PACKED` block layout for all columns.
    pub fn with_delta_binary_packed(mut self, options: DeltaBinaryPackedOptions) -> Self {
        self.default_column = self.default_column.with_delta_binary_packed(options);
        self
    }

    /// Replaces the accumulated key-value metadata vector (used by `par1-arrow`
    /// when inserting or updating `ARROW:schema`).
    #[doc(hidden)]
    pub fn with_replaced_key_value_metadata(mut self, kvs: Vec<KeyValue>) -> Self {
        self.key_value_metadata = kvs;
        self
    }

    /// Default data page format version.
    pub fn data_page_version(&self) -> DataPageVersion {
        self.default_column
            .data_page_version
            .unwrap_or(DEFAULT_DATA_PAGE_VERSION)
    }

    /// Maximum rows per row group, or `None` when unlimited.
    pub fn max_row_group_rows(&self) -> Option<usize> {
        self.max_row_group_rows
    }

    /// Maximum estimated encoded bytes per row group, or `None` when unlimited.
    pub fn max_row_group_bytes(&self) -> Option<usize> {
        self.max_row_group_bytes
    }

    /// Whether per-page CRC-32 checksums are written.
    pub fn page_checksums(&self) -> bool {
        self.page_checksums
    }

    /// Whether non-null decimal values are validated against their declared
    /// precision before encoding.
    pub fn validate_decimal_precision(&self) -> bool {
        self.validate_decimal_precision
    }

    /// Whether Offset Indexes will be written.
    ///
    /// Returns `true` even if [`Self::with_offset_index`]`(false)` was called
    /// whenever [`StatisticsLevel::Page`] was explicitly requested file-wide or
    /// on any column.
    pub fn offset_index(&self) -> bool {
        if self.offset_index {
            return true;
        }
        let page = Some(StatisticsLevel::Page);
        self.default_column.statistics == page
            || self.columns.values().any(|c| c.statistics == page)
    }

    /// Where Bloom filters are placed in the file.
    pub fn bloom_filter_position(&self) -> BloomFilterPosition {
        self.bloom_filter_position
    }

    /// Whether dictionary-only column chunks also emit Bloom filters.
    pub fn bloom_filter_for_dictionary(&self) -> bool {
        self.bloom_filter_for_dictionary
    }

    /// Truncation limit for chunk and page header statistics.
    pub fn statistics_truncate_length(&self) -> Option<usize> {
        self.statistics_truncate_length
    }

    /// Truncation limit for Column Index min/max values.
    pub fn column_index_truncate_length(&self) -> Option<usize> {
        self.column_index_truncate_length
    }

    /// Whether per-row-group distinct counts are written.
    pub fn row_group_distinct_counts(&self) -> bool {
        self.row_group_distinct_counts
    }

    /// `created_by` string written to the file metadata.
    pub fn created_by(&self) -> &str {
        &self.created_by
    }

    /// Accumulated footer key-value metadata entries.
    pub fn key_value_metadata(&self) -> &[KeyValue] {
        &self.key_value_metadata
    }

    /// Sorting columns recorded on every row group.
    pub fn sorting_columns(&self) -> &[SortingColumn] {
        &self.sorting_columns
    }

    /// Whether input types are coerced for wider reader compatibility.
    pub fn coerce_types(&self) -> bool {
        self.coerce_types
    }

    /// Whether `path_in_schema` is written on column chunk metadata.
    pub fn write_path_in_schema(&self) -> bool {
        self.write_path_in_schema
    }

    /// Explicit Parquet schema root name, if configured.
    pub fn schema_root(&self) -> Option<&str> {
        self.schema_root.as_deref()
    }

    /// Explicit Parquet schema override, if configured.
    pub fn parquet_schema(&self) -> Option<&SchemaDescriptor> {
        self.parquet_schema.as_ref()
    }

    /// Whether a custom geospatial statistics accumulator builder was
    /// configured via [`Self::with_geo_stats`].
    pub fn has_custom_geo_stats(&self) -> bool {
        self.geo_stats.is_some()
    }

    pub(crate) fn create_geo_stats(
        &self,
        descr: &par1_format::schema::ColumnDescriptor,
    ) -> Option<GeoStats> {
        match &self.geo_stats {
            Some(builder) => (builder.0.0)(descr).map(GeoStats::Custom),
            None => GeoStats::default_for(descr),
        }
    }

    /// File-wide default [`ColumnOptions`].
    pub fn column_defaults(&self) -> &ColumnOptions {
        &self.default_column
    }

    /// Per-column override registered for `path`, if any.
    pub fn column_override(&self, path: &ColumnPath) -> Option<&ColumnOptions> {
        self.columns.get(path)
    }

    /// Iterates over all registered per-column overrides.
    pub fn column_overrides(&self) -> impl Iterator<Item = (&ColumnPath, &ColumnOptions)> {
        self.columns.iter()
    }

    /// Default uncompressed data page byte target.
    pub fn data_page_bytes(&self) -> usize {
        self.default_column
            .data_page_bytes
            .unwrap_or(DEFAULT_PAGE_BYTES)
    }

    /// Default dictionary page byte limit.
    pub fn dictionary_page_bytes(&self) -> usize {
        self.default_column
            .dictionary_page_bytes
            .unwrap_or(DEFAULT_DICTIONARY_PAGE_BYTES)
    }

    /// Default data page row count limit.
    pub fn data_page_rows(&self) -> usize {
        self.default_column
            .data_page_rows
            .unwrap_or(DEFAULT_DATA_PAGE_ROWS)
    }

    /// Default Data Page v2 compression ratio threshold.
    pub fn page_v2_compression_ratio_threshold(&self) -> f64 {
        self.default_column
            .page_v2_compression_ratio_threshold
            .unwrap_or(DEFAULT_PAGE_V2_COMPRESSION_RATIO_THRESHOLD)
    }

    fn resolve<T: Copy>(
        &self,
        col: &ColumnPath,
        f: impl Fn(&ColumnOptions) -> Option<T>,
    ) -> Option<T> {
        self.columns
            .get(col)
            .and_then(&f)
            .or_else(|| f(&self.default_column))
    }

    /// Resolved data page version for `col`.
    pub fn column_data_page_version(&self, col: &ColumnPath) -> DataPageVersion {
        self.resolve(col, |c| c.data_page_version)
            .unwrap_or(DEFAULT_DATA_PAGE_VERSION)
    }

    /// Resolved compression codec for `col`.
    pub fn column_compression(&self, col: &ColumnPath) -> Compression {
        self.resolve(col, |c| c.compression)
            .unwrap_or(DEFAULT_COMPRESSION)
    }

    /// Explicit fallback encoding for `col`, or `None` to use the default
    /// (`PLAIN`).
    pub fn column_encoding(&self, col: &ColumnPath) -> Option<Encoding> {
        self.resolve(col, |c| c.encoding)
    }

    /// Whether dictionary encoding is enabled for `col`.
    pub fn column_dictionary(&self, col: &ColumnPath) -> bool {
        self.resolve(col, |c| c.dictionary)
            .unwrap_or(DEFAULT_DICTIONARY_ENABLED)
    }

    /// Resolved dictionary page byte limit for `col`.
    pub fn column_dictionary_page_bytes(&self, col: &ColumnPath) -> usize {
        self.resolve(col, |c| c.dictionary_page_bytes)
            .unwrap_or(DEFAULT_DICTIONARY_PAGE_BYTES)
    }

    /// Resolved uncompressed data page byte target for `col`.
    pub fn column_data_page_bytes(&self, col: &ColumnPath) -> usize {
        self.resolve(col, |c| c.data_page_bytes)
            .unwrap_or(DEFAULT_PAGE_BYTES)
    }

    /// Resolved data page row count limit for `col`.
    pub fn column_data_page_rows(&self, col: &ColumnPath) -> usize {
        self.resolve(col, |c| c.data_page_rows)
            .unwrap_or(DEFAULT_DATA_PAGE_ROWS)
    }

    /// Resolved statistics level for `col`.
    pub fn column_statistics(&self, col: &ColumnPath) -> StatisticsLevel {
        self.resolve(col, |c| c.statistics)
            .unwrap_or(DEFAULT_STATISTICS_LEVEL)
    }

    /// Whether page statistics are duplicated into page headers for `col`.
    pub fn column_page_header_statistics(&self, col: &ColumnPath) -> bool {
        self.resolve(col, |c| c.page_header_statistics)
            .unwrap_or(DEFAULT_PAGE_HEADER_STATISTICS)
    }

    /// Resolved Bloom filter options for `col`, with an unset `ndv` filled from
    /// [`Self::max_row_group_rows`] (or [`DEFAULT_BLOOM_FILTER_NDV`]).
    pub fn column_bloom_filter(&self, col: &ColumnPath) -> Option<BloomFilterOptions> {
        let bloom = match self.columns.get(col).and_then(|c| c.bloom_filter) {
            Some(override_val) => override_val?,
            None => self.default_column.bloom_filter.flatten()?,
        };
        let ndv = bloom.ndv.unwrap_or_else(|| {
            self.max_row_group_rows
                .unwrap_or(DEFAULT_MAX_ROW_GROUP_ROWS) as u64
        });
        Some(BloomFilterOptions {
            fpp: Some(bloom.fpp()),
            ndv: Some(ndv),
        })
    }

    /// Resolved Data Page v2 compression ratio threshold for `col`.
    pub fn column_page_v2_compression_ratio_threshold(&self, col: &ColumnPath) -> f64 {
        self.resolve(col, |c| c.page_v2_compression_ratio_threshold)
            .unwrap_or(DEFAULT_PAGE_V2_COMPRESSION_RATIO_THRESHOLD)
    }

    /// Explicit `DELTA_BINARY_PACKED` block geometry for `col`, if configured.
    pub fn column_delta_binary_packed(&self, col: &ColumnPath) -> Option<DeltaBinaryPackedOptions> {
        self.resolve(col, |c| c.delta_binary_packed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_column_resolution() {
        let opts = WriteOptions::new()
            .with_max_row_group_rows(Some(50_000))
            .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.02)))
            .with_column(
                "skip_bf",
                ColumnOptions::new()
                    .with_bloom_filter(None)
                    .with_data_page_version(DataPageVersion::V2)
                    .with_encoding(Encoding::DELTA_BINARY_PACKED),
            );
        opts.validate().unwrap();

        assert_eq!(opts.data_page_version(), DataPageVersion::V1);
        assert_eq!(
            opts.column_data_page_version(&"skip_bf".into()),
            DataPageVersion::V2
        );
        assert_eq!(
            opts.column_encoding(&"skip_bf".into()),
            Some(Encoding::DELTA_BINARY_PACKED)
        );
        assert_eq!(opts.column_encoding(&"other".into()), None);
        assert_eq!(opts.column_bloom_filter(&"skip_bf".into()), None);
        let other_bf = opts.column_bloom_filter(&"other".into()).unwrap();
        assert_eq!(other_bf.fpp().to_bits(), 0.02_f64.to_bits());
        assert_eq!(other_bf.ndv(), Some(50_000));
    }

    #[test]
    fn offset_index_kept_when_page_stats_explicit() {
        let off = WriteOptions::new().with_offset_index(false);
        assert!(!off.offset_index());

        let file_page = WriteOptions::new()
            .with_offset_index(false)
            .with_statistics(StatisticsLevel::Page);
        assert!(file_page.offset_index());

        let col_page = WriteOptions::new().with_offset_index(false).with_column(
            "a",
            ColumnOptions::new().with_statistics(StatisticsLevel::Page),
        );
        assert!(col_page.offset_index());
    }

    #[test]
    fn validation_reports_invalid_inputs_without_panicking() {
        let bad_cases = [
            WriteOptions::new().with_max_row_group_rows(Some(0)),
            WriteOptions::new().with_max_row_group_bytes(Some(0)),
            WriteOptions::new().with_statistics_truncate_length(Some(0)),
            WriteOptions::new().with_column_index_truncate_length(Some(0)),
            WriteOptions::new().with_data_page_rows(0),
            WriteOptions::new().with_encoding(Encoding::RLE_DICTIONARY),
            WriteOptions::new().with_encoding(Encoding::PLAIN_DICTIONARY),
            WriteOptions::new().with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.0))),
            WriteOptions::new().with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(1.0))),
            WriteOptions::new()
                .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(f64::NAN))),
            WriteOptions::new().with_page_v2_compression_ratio_threshold(0.0),
            WriteOptions::new().with_page_v2_compression_ratio_threshold(f64::INFINITY),
            WriteOptions::new().with_delta_binary_packed(DeltaBinaryPackedOptions::new(64, 2)),
            WriteOptions::new().with_delta_binary_packed(DeltaBinaryPackedOptions::new(128, 3)),
            WriteOptions::new().with_delta_binary_packed(DeltaBinaryPackedOptions::new(128, 8)),
            WriteOptions::new().with_column("x", ColumnOptions::new().with_data_page_rows(0)),
        ];
        for opts in bad_cases {
            assert!(
                matches!(
                    (opts.validate()).as_ref().map_err(|e| e.kind()),
                    Err(par1_format::errors::ParquetErrorKind::InvalidInput(_))
                ),
                "expected InvalidInput for {opts:?}"
            );
        }
    }

    #[test]
    fn enum_from_str() {
        assert_eq!("v1".parse::<DataPageVersion>(), Ok(DataPageVersion::V1));
        assert_eq!("V2".parse::<DataPageVersion>(), Ok(DataPageVersion::V2));
        assert!("v3".parse::<DataPageVersion>().is_err());

        assert_eq!("none".parse::<StatisticsLevel>(), Ok(StatisticsLevel::None));
        assert_eq!(
            "CHUNK".parse::<StatisticsLevel>(),
            Ok(StatisticsLevel::Chunk)
        );
        assert_eq!("page".parse::<StatisticsLevel>(), Ok(StatisticsLevel::Page));
        assert!("bad".parse::<StatisticsLevel>().is_err());
    }

    #[test]
    fn geo_stats_option_clones_and_defaults_to_none() {
        let default_opts = WriteOptions::new();
        assert!(!default_opts.has_custom_geo_stats());

        let configured = default_opts
            .with_geo_stats(|_| Some(Box::new(crate::geospatial::WkbGeometryBounder::new())));
        assert!(configured.has_custom_geo_stats());
        let cloned = configured.clone();
        assert!(cloned.has_custom_geo_stats());
        assert_eq!(ColumnOptions::new(), ColumnOptions::default());
    }
}
