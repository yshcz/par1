//! Writer configuration: [`WriterProperties`], [`WriterPropertiesBuilder`],
//! [`WriterVersion`], [`EnabledStatistics`], [`BloomFilterProperties`], and
//! [`DeltaBinaryPackedEncoderOptions`].
//!
//! File-wide defaults and per-column overrides follow the naming, precedence,
//! and validation rules of `parquet::file::properties` (60.2.0), plus
//! [`WriterPropertiesBuilder::set_page_checksum_enabled`] for writing page
//! CRC-32 checksums.

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;

pub use par1_format::file::BloomFilterPosition;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{KeyValue, SortingColumn};
use par1_format::schema::ColumnPath;
use par1_format::types::{Compression, Encoding};

/// Default value for [`WriterProperties::data_page_size_limit`].
pub const DEFAULT_PAGE_SIZE: usize = 1024 * 1024;
/// Default value for [`WriterProperties::writer_version`].
pub const DEFAULT_WRITER_VERSION: WriterVersion = WriterVersion::PARQUET_1_0;
/// Default value for [`WriterProperties::compression`].
pub const DEFAULT_COMPRESSION: Compression = Compression::UNCOMPRESSED;
/// Default value for [`WriterProperties::dictionary_enabled`].
pub const DEFAULT_DICTIONARY_ENABLED: bool = true;
/// Default value for [`WriterProperties::dictionary_page_size_limit`].
pub const DEFAULT_DICTIONARY_PAGE_SIZE_LIMIT: usize = DEFAULT_PAGE_SIZE;
/// Default value for [`WriterProperties::data_page_row_count_limit`].
pub const DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT: usize = 20_000;
/// Default value for [`WriterProperties::statistics_enabled`].
pub const DEFAULT_STATISTICS_ENABLED: EnabledStatistics = EnabledStatistics::Page;
/// Default value for [`WriterProperties::write_page_header_statistics`].
pub const DEFAULT_WRITE_PAGE_HEADER_STATISTICS: bool = false;
/// Default value for [`WriterProperties::max_row_group_row_count`].
pub const DEFAULT_MAX_ROW_GROUP_ROW_COUNT: usize = 1024 * 1024;
/// Default value for [`WriterProperties::bloom_filter_for_dictionary_encoded_chunks`].
pub const DEFAULT_BLOOM_FILTER_FOR_DICTIONARY_ENCODED_CHUNKS: bool = true;
/// Default value for [`WriterProperties::bloom_filter_position`].
pub const DEFAULT_BLOOM_FILTER_POSITION: BloomFilterPosition = BloomFilterPosition::AfterRowGroup;
/// Default value for [`WriterProperties::created_by`].
pub const DEFAULT_CREATED_BY: &str = concat!("par1 version ", env!("CARGO_PKG_VERSION"));
/// Default value for [`WriterProperties::column_index_truncate_length`].
pub const DEFAULT_COLUMN_INDEX_TRUNCATE_LENGTH: Option<usize> = Some(64);
/// Default value for [`BloomFilterProperties::fpp`].
pub const DEFAULT_BLOOM_FILTER_FPP: f64 = 0.05;
/// Default value for [`BloomFilterProperties::ndv`].
///
/// Only the fallback of a [`BloomFilterProperties`] made directly: a column
/// whose bloom filter is enabled through [`WriterPropertiesBuilder`] without
/// an explicit NDV gets [`WriterProperties::max_row_group_row_count`] when
/// the properties are built.
pub const DEFAULT_BLOOM_FILTER_NDV: u64 = DEFAULT_MAX_ROW_GROUP_ROW_COUNT as u64;
/// Default value for [`WriterProperties::statistics_truncate_length`].
pub const DEFAULT_STATISTICS_TRUNCATE_LENGTH: Option<usize> = Some(64);
/// Default value for [`WriterProperties::offset_index_disabled`].
pub const DEFAULT_OFFSET_INDEX_DISABLED: bool = false;
/// Default value for [`WriterProperties::coerce_types`].
pub const DEFAULT_COERCE_TYPES: bool = false;
/// Default value for [`WriterProperties::write_row_group_number_distinct_values`].
pub const DEFAULT_WRITE_ROW_GROUP_NUMBER_DISTINCT_VALUES: bool = false;
/// Default value for [`WriterProperties::data_page_v2_compression_ratio_threshold`].
pub const DEFAULT_DATA_PAGE_V2_COMPRESSION_RATIO_THRESHOLD: f64 = 1.0;
/// Default value for [`WriterProperties::write_path_in_schema`].
pub const DEFAULT_WRITE_PATH_IN_SCHEMA: bool = true;
/// Default value for [`WriterProperties::page_checksum_enabled`].
pub const DEFAULT_PAGE_CHECKSUM_ENABLED: bool = false;

/// The version of the Parquet format the writer writes.
///
/// [`PARQUET_2_0`](Self::PARQUET_2_0) writes Data Page v2 and changes the
/// default encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(non_camel_case_types, reason = "names of the `parquet` crate")]
pub enum WriterVersion {
    /// Parquet format version 1.0.
    PARQUET_1_0,
    /// Parquet format version 2.0.
    PARQUET_2_0,
}

impl WriterVersion {
    /// The version as written in the file metadata.
    pub fn as_num(&self) -> i32 {
        match self {
            Self::PARQUET_1_0 => 1,
            Self::PARQUET_2_0 => 2,
        }
    }
}

impl FromStr for WriterVersion {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "PARQUET_1_0" | "parquet_1_0" => Ok(Self::PARQUET_1_0),
            "PARQUET_2_0" | "parquet_2_0" => Ok(Self::PARQUET_2_0),
            _ => Err(format!("Invalid writer version: {s}")),
        }
    }
}

/// Which statistics the writer computes and stores.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum EnabledStatistics {
    /// No statistics.
    None,
    /// Statistics of each column chunk, not of its pages.
    Chunk,
    /// Statistics of each column chunk and the column index of its pages.
    Page,
}

impl FromStr for EnabledStatistics {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "NONE" | "none" => Ok(Self::None),
            "CHUNK" | "chunk" => Ok(Self::Chunk),
            "PAGE" | "page" => Ok(Self::Page),
            _ => Err(format!("Invalid statistics arg: {s}")),
        }
    }
}

impl Default for EnabledStatistics {
    fn default() -> Self {
        DEFAULT_STATISTICS_ENABLED
    }
}

/// The block layout of `DELTA_BINARY_PACKED` values, also used for the
/// lengths of `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY`.
///
/// Without options, blocks hold 128 values (`INT32`) or 256 values (`INT64`)
/// in 4 mini blocks. The format requires block sizes that are multiples of
/// 128 and mini block sizes that are multiples of 32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaBinaryPackedEncoderOptions {
    block_size: usize,
    mini_blocks_per_block: usize,
}

impl DeltaBinaryPackedEncoderOptions {
    /// Creates options for blocks of `block_size` values in
    /// `mini_blocks_per_block` mini blocks, or an error for a layout the
    /// format does not allow.
    pub fn try_new(block_size: usize, mini_blocks_per_block: usize) -> Result<Self> {
        if block_size == 0 || !block_size.is_multiple_of(128) {
            return Err(ParquetError::General(format!(
                "delta binary packed block size must be a positive multiple of 128, got {block_size}"
            )));
        }

        if mini_blocks_per_block == 0 || !block_size.is_multiple_of(mini_blocks_per_block) {
            return Err(ParquetError::General(format!(
                "delta binary packed mini block count must be a positive divisor of the block size, got {mini_blocks_per_block} for block size {block_size}"
            )));
        }

        let mini_block_size = block_size / mini_blocks_per_block;
        if !mini_block_size.is_multiple_of(32) {
            return Err(ParquetError::General(format!(
                "delta binary packed mini block size must be a multiple of 32, got {mini_block_size}"
            )));
        }

        Ok(Self {
            block_size,
            mini_blocks_per_block,
        })
    }

    /// The number of values in each block.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// The number of mini blocks in each block.
    pub fn mini_blocks_per_block(&self) -> usize {
        self.mini_blocks_per_block
    }
}

/// The size of a column's bloom filters.
///
/// A filter is sized for `ndv` distinct values at the false positive
/// probability `fpp`, then folded down to the smallest size that still meets
/// `fpp` once its values are inserted.
#[derive(Debug, Clone, PartialEq)]
pub struct BloomFilterProperties {
    fpp: f64,
    ndv: u64,
}

impl Default for BloomFilterProperties {
    fn default() -> Self {
        Self {
            fpp: DEFAULT_BLOOM_FILTER_FPP,
            ndv: DEFAULT_BLOOM_FILTER_NDV,
        }
    }
}

impl BloomFilterProperties {
    /// A builder with no field set.
    pub fn builder() -> BloomFilterPropertiesBuilder {
        BloomFilterPropertiesBuilder::new()
    }

    /// The target false positive probability, in `(0.0, 1.0)`.
    pub fn fpp(&self) -> f64 {
        self.fpp
    }

    /// The most distinct values the filter is sized for before folding.
    ///
    /// Overestimating it costs memory while writing, not space in the file.
    pub fn ndv(&self) -> u64 {
        self.ndv
    }
}

/// Builder of [`BloomFilterProperties`].
#[derive(Debug, Clone, Default)]
pub struct BloomFilterPropertiesBuilder {
    fpp: Option<f64>,
    ndv: Option<u64>,
}

impl BloomFilterPropertiesBuilder {
    /// A builder with no field set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the target false positive probability (defaults to
    /// [`DEFAULT_BLOOM_FILTER_FPP`]). It must be in `(0.0, 1.0)`, which
    /// [`Self::build`] and [`Self::try_build`] check.
    pub fn with_fpp(mut self, fpp: f64) -> Self {
        self.fpp = Some(fpp);
        self
    }

    /// Sets the most distinct values the filter is sized for (defaults to
    /// [`DEFAULT_BLOOM_FILTER_NDV`]).
    pub fn with_max_ndv(mut self, ndv: u64) -> Self {
        self.ndv = Some(ndv);
        self
    }

    /// Builds the properties.
    ///
    /// # Panics
    ///
    /// If the `fpp` is not in `(0.0, 1.0)`; [`Self::try_build`] returns an
    /// error instead.
    pub fn build(self) -> BloomFilterProperties {
        self.try_build().unwrap_or_else(|e| panic!("{e}"))
    }

    /// Builds the properties, or returns an error if the `fpp` is not in
    /// `(0.0, 1.0)`.
    pub fn try_build(self) -> Result<BloomFilterProperties> {
        let fpp = self.fpp.unwrap_or(DEFAULT_BLOOM_FILTER_FPP);
        validate_bloom_filter_fpp(fpp).map_err(ParquetError::General)?;
        let ndv = self.ndv.unwrap_or(DEFAULT_BLOOM_FILTER_NDV);
        Ok(BloomFilterProperties { fpp, ndv })
    }
}

/// The range check of a bloom filter `fpp`.
fn validate_bloom_filter_fpp(fpp: f64) -> Result<(), String> {
    if fpp > 0.0 && fpp < 1.0 {
        Ok(())
    } else {
        Err(format!(
            "fpp must be between 0.0 and 1.0 exclusive, got {fpp}"
        ))
    }
}

/// Reference-counted writer properties.
pub type WriterPropertiesPtr = Arc<WriterProperties>;

/// What [`WriterPropertiesBuilder::set_offset_index_disabled`] resolved to.
///
/// Page statistics keep the offset index; the request is remembered so that
/// [`WriterProperties::into_builder`] does not lose it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OffsetIndexSetting {
    Enabled,
    Disabled,
    DisabledOverridden,
}

/// The settings of one column, or the file-wide defaults. `None` is not set.
#[derive(Debug, Clone, Default, PartialEq)]
struct ColumnProperties {
    encoding: Option<Encoding>,
    codec: Option<Compression>,
    data_page_size_limit: Option<usize>,
    data_page_row_count_limit: Option<usize>,
    dictionary_page_size_limit: Option<usize>,
    dictionary_enabled: Option<bool>,
    statistics_enabled: Option<EnabledStatistics>,
    write_page_header_statistics: Option<bool>,
    bloom_filter_properties: Option<BloomFilterProperties>,
    /// Whether the bloom filter NDV was set rather than left to the build.
    bloom_filter_ndv_is_set: bool,
    data_page_v2_compression_ratio_threshold: Option<f64>,
    delta_binary_packed_encoder_options: Option<DeltaBinaryPackedEncoderOptions>,
}

impl ColumnProperties {
    fn set_encoding(&mut self, value: Encoding) {
        if value == Encoding::PLAIN_DICTIONARY || value == Encoding::RLE_DICTIONARY {
            panic!("Dictionary encoding can not be used as fallback encoding");
        }
        self.encoding = Some(value);
    }

    fn set_data_page_row_count_limit(&mut self, value: usize) {
        assert_ne!(value, 0, "Cannot have a 0 data page row count limit");
        self.data_page_row_count_limit = Some(value);
    }

    /// `true` enables the filter with default sizes unless it is enabled
    /// already; `false` removes it.
    fn set_bloom_filter_enabled(&mut self, value: bool) {
        if !value {
            self.bloom_filter_properties = None;
        } else if self.bloom_filter_properties.is_none() {
            self.bloom_filter_properties = Some(BloomFilterProperties::default());
        }
    }

    fn set_bloom_filter_fpp(&mut self, value: f64) {
        if let Err(message) = validate_bloom_filter_fpp(value) {
            panic!("{message}");
        }
        self.bloom_filter_properties
            .get_or_insert_with(Default::default)
            .fpp = value;
    }

    fn set_bloom_filter_ndv(&mut self, value: u64) {
        self.bloom_filter_properties
            .get_or_insert_with(Default::default)
            .ndv = value;
        self.bloom_filter_ndv_is_set = true;
    }

    fn set_bloom_filter_properties(&mut self, value: BloomFilterProperties) {
        self.bloom_filter_properties = Some(value);
        self.bloom_filter_ndv_is_set = true;
    }

    fn set_data_page_v2_compression_ratio_threshold(&mut self, value: f64) {
        assert!(
            value.is_finite() && value > 0.0,
            "data_page_v2_compression_ratio_threshold must be a positive finite number, got {value}"
        );
        self.data_page_v2_compression_ratio_threshold = Some(value);
    }

    /// Sizes an enabled bloom filter whose NDV was not set for `ndv` values.
    fn resolve_bloom_filter_ndv(&mut self, ndv: u64) {
        if !self.bloom_filter_ndv_is_set
            && let Some(bloom) = &mut self.bloom_filter_properties
        {
            bloom.ndv = ndv;
        }
    }
}

/// Settings of the writer.
///
/// Made with [`Self::builder`]; per-column settings take precedence over the
/// file-wide ones. Read when the writer and its column encoders are created.
///
/// ```
/// use par1_writer::{ColumnPath, Compression, Encoding, WriterProperties, WriterVersion};
///
/// let props = WriterProperties::builder()
///     .set_writer_version(WriterVersion::PARQUET_1_0)
///     .set_encoding(Encoding::PLAIN)
///     .set_column_encoding(ColumnPath::from("col1"), Encoding::DELTA_BINARY_PACKED)
///     .set_compression(Compression::SNAPPY)
///     .build();
///
/// assert_eq!(
///     props.encoding(&ColumnPath::from("col1")),
///     Some(Encoding::DELTA_BINARY_PACKED)
/// );
/// assert_eq!(props.encoding(&ColumnPath::from("col2")), Some(Encoding::PLAIN));
/// ```
#[derive(Debug, Clone)]
pub struct WriterProperties {
    max_row_group_row_count: Option<usize>,
    max_row_group_bytes: Option<usize>,
    bloom_filter_position: BloomFilterPosition,
    bloom_filter_for_dictionary_encoded_chunks: bool,
    writer_version: WriterVersion,
    created_by: String,
    offset_index_setting: OffsetIndexSetting,
    /// Public to the crate so that the writer can add the Arrow schema.
    pub(crate) key_value_metadata: Option<Vec<KeyValue>>,
    default_column_properties: ColumnProperties,
    column_properties: HashMap<ColumnPath, ColumnProperties>,
    sorting_columns: Option<Vec<SortingColumn>>,
    column_index_truncate_length: Option<usize>,
    statistics_truncate_length: Option<usize>,
    coerce_types: bool,
    write_row_group_number_distinct_values: bool,
    write_path_in_schema: bool,
    page_checksum_enabled: bool,
}

impl Default for WriterProperties {
    fn default() -> Self {
        Self::builder().build()
    }
}

impl WriterProperties {
    /// The default properties.
    pub fn new() -> Self {
        Self::default()
    }

    /// A builder with the default settings.
    pub fn builder() -> WriterPropertiesBuilder {
        WriterPropertiesBuilder::default()
    }

    /// A builder with these settings, to change some of them.
    pub fn into_builder(self) -> WriterPropertiesBuilder {
        self.into()
    }

    /// The file-wide data page size limit.
    ///
    /// See [`WriterPropertiesBuilder::set_data_page_size_limit`].
    pub fn data_page_size_limit(&self) -> usize {
        self.default_column_properties
            .data_page_size_limit
            .unwrap_or(DEFAULT_PAGE_SIZE)
    }

    /// The data page size limit of the column `col`.
    pub fn column_data_page_size_limit(&self, col: &ColumnPath) -> usize {
        self.resolve(col, |c| c.data_page_size_limit)
            .unwrap_or(DEFAULT_PAGE_SIZE)
    }

    /// The file-wide dictionary page size limit.
    ///
    /// See [`WriterPropertiesBuilder::set_dictionary_page_size_limit`].
    pub fn dictionary_page_size_limit(&self) -> usize {
        self.default_column_properties
            .dictionary_page_size_limit
            .unwrap_or(DEFAULT_DICTIONARY_PAGE_SIZE_LIMIT)
    }

    /// The dictionary page size limit of the column `col`.
    pub fn column_dictionary_page_size_limit(&self, col: &ColumnPath) -> usize {
        self.resolve(col, |c| c.dictionary_page_size_limit)
            .unwrap_or(DEFAULT_DICTIONARY_PAGE_SIZE_LIMIT)
    }

    /// The file-wide most rows of a data page.
    ///
    /// See [`WriterPropertiesBuilder::set_data_page_row_count_limit`].
    pub fn data_page_row_count_limit(&self) -> usize {
        self.default_column_properties
            .data_page_row_count_limit
            .unwrap_or(DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT)
    }

    /// The most rows of a data page of the column `col`.
    pub fn column_data_page_row_count_limit(&self, col: &ColumnPath) -> usize {
        self.resolve(col, |c| c.data_page_row_count_limit)
            .unwrap_or(DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT)
    }

    /// The most rows of a row group, or `None` for no limit.
    pub fn max_row_group_row_count(&self) -> Option<usize> {
        self.max_row_group_row_count
    }

    /// The most estimated bytes of a row group, or `None` for no limit.
    pub fn max_row_group_bytes(&self) -> Option<usize> {
        self.max_row_group_bytes
    }

    /// Where bloom filters are written.
    pub fn bloom_filter_position(&self) -> BloomFilterPosition {
        self.bloom_filter_position
    }

    /// Whether a column chunk whose data pages are all dictionary encoded
    /// gets a bloom filter.
    pub fn bloom_filter_for_dictionary_encoded_chunks(&self) -> bool {
        self.bloom_filter_for_dictionary_encoded_chunks
    }

    /// The format version written.
    pub fn writer_version(&self) -> WriterVersion {
        self.writer_version
    }

    /// The `created_by` text of the file metadata.
    pub fn created_by(&self) -> &str {
        &self.created_by
    }

    /// Whether offset indexes are left out.
    ///
    /// `false` when they were disabled but a column has page statistics set
    /// explicitly; see [`WriterPropertiesBuilder::set_offset_index_disabled`].
    pub fn offset_index_disabled(&self) -> bool {
        self.offset_index_setting == OffsetIndexSetting::Disabled
    }

    /// The key-value metadata of the file.
    pub fn key_value_metadata(&self) -> Option<&Vec<KeyValue>> {
        self.key_value_metadata.as_ref()
    }

    /// Replaces the footer metadata without rebuilding other properties.
    #[must_use]
    pub fn with_key_value_metadata(mut self, metadata: Option<Vec<KeyValue>>) -> Self {
        self.key_value_metadata = metadata;
        self
    }

    /// The columns every row group is sorted by.
    pub fn sorting_columns(&self) -> Option<&Vec<SortingColumn>> {
        self.sorting_columns.as_ref()
    }

    /// The most bytes of a minimum or maximum in the column index, or `None`
    /// for no truncation.
    pub fn column_index_truncate_length(&self) -> Option<usize> {
        self.column_index_truncate_length
    }

    /// The most bytes of a minimum or maximum in the statistics of a chunk or
    /// page header, or `None` for no truncation.
    pub fn statistics_truncate_length(&self) -> Option<usize> {
        self.statistics_truncate_length
    }

    /// Whether Arrow types are coerced to the Parquet types most readers read.
    pub fn coerce_types(&self) -> bool {
        self.coerce_types
    }

    /// Whether the statistics of a column chunk hold its distinct value count.
    pub fn write_row_group_number_distinct_values(&self) -> bool {
        self.write_row_group_number_distinct_values
    }

    /// Whether `ColumnMetaData.path_in_schema` is written.
    pub fn write_path_in_schema(&self) -> bool {
        self.write_path_in_schema
    }

    /// Whether every page header holds the CRC-32 of its page.
    ///
    /// See [`WriterPropertiesBuilder::set_page_checksum_enabled`].
    pub fn page_checksum_enabled(&self) -> bool {
        self.page_checksum_enabled
    }

    /// The file-wide compression ratio at or above which a Data Page v2 is
    /// stored uncompressed.
    pub fn data_page_v2_compression_ratio_threshold(&self) -> f64 {
        self.default_column_properties
            .data_page_v2_compression_ratio_threshold
            .unwrap_or(DEFAULT_DATA_PAGE_V2_COMPRESSION_RATIO_THRESHOLD)
    }

    /// The compression ratio at or above which a Data Page v2 of the column
    /// `col` is stored uncompressed.
    pub fn column_data_page_v2_compression_ratio_threshold(&self, col: &ColumnPath) -> f64 {
        self.resolve(col, |c| c.data_page_v2_compression_ratio_threshold)
            .unwrap_or(DEFAULT_DATA_PAGE_V2_COMPRESSION_RATIO_THRESHOLD)
    }

    /// The `DELTA_BINARY_PACKED` layout of the column `col`, or `None` for
    /// the default of its type.
    pub fn delta_binary_packed_encoder_options(
        &self,
        col: &ColumnPath,
    ) -> Option<DeltaBinaryPackedEncoderOptions> {
        self.resolve(col, |c| c.delta_binary_packed_encoder_options)
    }

    /// The encoding of the column `col` if set: its only encoding without a
    /// dictionary, the fallback with one. With `None` the writer chooses by
    /// physical type and writer version.
    pub fn encoding(&self, col: &ColumnPath) -> Option<Encoding> {
        self.resolve(col, |c| c.encoding)
    }

    /// The compression of the column `col`.
    pub fn compression(&self, col: &ColumnPath) -> Compression {
        self.resolve(col, |c| c.codec)
            .unwrap_or(DEFAULT_COMPRESSION)
    }

    /// Whether the column `col` is dictionary encoded.
    pub fn dictionary_enabled(&self, col: &ColumnPath) -> bool {
        self.resolve(col, |c| c.dictionary_enabled)
            .unwrap_or(DEFAULT_DICTIONARY_ENABLED)
    }

    /// The statistics written for the column `col`.
    pub fn statistics_enabled(&self, col: &ColumnPath) -> EnabledStatistics {
        self.resolve(col, |c| c.statistics_enabled)
            .unwrap_or(DEFAULT_STATISTICS_ENABLED)
    }

    /// Whether the data page headers of the column `col` hold statistics.
    pub fn write_page_header_statistics(&self, col: &ColumnPath) -> bool {
        self.resolve(col, |c| c.write_page_header_statistics)
            .unwrap_or(DEFAULT_WRITE_PAGE_HEADER_STATISTICS)
    }

    /// The bloom filter of the column `col`, or `None` if it has none.
    ///
    /// A column's own filter takes precedence; a column without one takes the
    /// file-wide filter, even if its filter was disabled.
    pub fn bloom_filter_properties(&self, col: &ColumnPath) -> Option<&BloomFilterProperties> {
        self.column_properties
            .get(col)
            .and_then(|c| c.bloom_filter_properties.as_ref())
            .or(self
                .default_column_properties
                .bloom_filter_properties
                .as_ref())
    }

    /// The setting `get` of the column `col`, or else the file-wide one.
    fn resolve<T>(
        &self,
        col: &ColumnPath,
        get: impl Fn(&ColumnProperties) -> Option<T>,
    ) -> Option<T> {
        self.column_properties
            .get(col)
            .and_then(&get)
            .or_else(|| get(&self.default_column_properties))
    }
}

/// Builder of [`WriterProperties`].
#[derive(Debug, Clone)]
pub struct WriterPropertiesBuilder {
    max_row_group_row_count: Option<usize>,
    max_row_group_bytes: Option<usize>,
    bloom_filter_position: BloomFilterPosition,
    bloom_filter_for_dictionary_encoded_chunks: bool,
    writer_version: WriterVersion,
    created_by: String,
    offset_index_disabled: bool,
    key_value_metadata: Option<Vec<KeyValue>>,
    default_column_properties: ColumnProperties,
    column_properties: HashMap<ColumnPath, ColumnProperties>,
    sorting_columns: Option<Vec<SortingColumn>>,
    column_index_truncate_length: Option<usize>,
    statistics_truncate_length: Option<usize>,
    coerce_types: bool,
    write_row_group_number_distinct_values: bool,
    write_path_in_schema: bool,
    page_checksum_enabled: bool,
}

impl Default for WriterPropertiesBuilder {
    fn default() -> Self {
        Self {
            max_row_group_row_count: Some(DEFAULT_MAX_ROW_GROUP_ROW_COUNT),
            max_row_group_bytes: None,
            bloom_filter_position: DEFAULT_BLOOM_FILTER_POSITION,
            bloom_filter_for_dictionary_encoded_chunks:
                DEFAULT_BLOOM_FILTER_FOR_DICTIONARY_ENCODED_CHUNKS,
            writer_version: DEFAULT_WRITER_VERSION,
            created_by: DEFAULT_CREATED_BY.to_string(),
            offset_index_disabled: DEFAULT_OFFSET_INDEX_DISABLED,
            key_value_metadata: None,
            default_column_properties: ColumnProperties::default(),
            column_properties: HashMap::new(),
            sorting_columns: None,
            column_index_truncate_length: DEFAULT_COLUMN_INDEX_TRUNCATE_LENGTH,
            statistics_truncate_length: DEFAULT_STATISTICS_TRUNCATE_LENGTH,
            coerce_types: DEFAULT_COERCE_TYPES,
            write_row_group_number_distinct_values: DEFAULT_WRITE_ROW_GROUP_NUMBER_DISTINCT_VALUES,
            write_path_in_schema: DEFAULT_WRITE_PATH_IN_SCHEMA,
            page_checksum_enabled: DEFAULT_PAGE_CHECKSUM_ENABLED,
        }
    }
}

impl WriterPropertiesBuilder {
    /// Builds the properties.
    ///
    /// Bloom filters enabled without an explicit NDV are sized for
    /// [`Self::set_max_row_group_row_count`] values (or
    /// [`DEFAULT_MAX_ROW_GROUP_ROW_COUNT`] without a limit).
    pub fn build(self) -> WriterProperties {
        let offset_index_setting = if self.offset_index_disabled {
            let page = Some(EnabledStatistics::Page);
            if self.default_column_properties.statistics_enabled == page
                || self
                    .column_properties
                    .values()
                    .any(|c| c.statistics_enabled == page)
            {
                OffsetIndexSetting::DisabledOverridden
            } else {
                OffsetIndexSetting::Disabled
            }
        } else {
            OffsetIndexSetting::Enabled
        };

        let ndv = self
            .max_row_group_row_count
            .unwrap_or(DEFAULT_MAX_ROW_GROUP_ROW_COUNT) as u64;
        let mut default_column_properties = self.default_column_properties;
        default_column_properties.resolve_bloom_filter_ndv(ndv);
        let mut column_properties = self.column_properties;
        for column in column_properties.values_mut() {
            column.resolve_bloom_filter_ndv(ndv);
        }

        WriterProperties {
            max_row_group_row_count: self.max_row_group_row_count,
            max_row_group_bytes: self.max_row_group_bytes,
            bloom_filter_position: self.bloom_filter_position,
            bloom_filter_for_dictionary_encoded_chunks: self
                .bloom_filter_for_dictionary_encoded_chunks,
            writer_version: self.writer_version,
            created_by: self.created_by,
            offset_index_setting,
            key_value_metadata: self.key_value_metadata,
            default_column_properties,
            column_properties,
            sorting_columns: self.sorting_columns,
            column_index_truncate_length: self.column_index_truncate_length,
            statistics_truncate_length: self.statistics_truncate_length,
            coerce_types: self.coerce_types,
            write_row_group_number_distinct_values: self.write_row_group_number_distinct_values,
            write_path_in_schema: self.write_path_in_schema,
            page_checksum_enabled: self.page_checksum_enabled,
        }
    }
}

/// File-wide settings.
impl WriterPropertiesBuilder {
    /// Sets the format version written (defaults to
    /// [`DEFAULT_WRITER_VERSION`]).
    pub fn set_writer_version(mut self, value: WriterVersion) -> Self {
        self.writer_version = value;
        self
    }

    /// Sets the most rows of a data page (defaults to
    /// [`DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT`]).
    ///
    /// # Panics
    ///
    /// If `value` is 0.
    pub fn set_data_page_row_count_limit(mut self, value: usize) -> Self {
        self.default_column_properties
            .set_data_page_row_count_limit(value);
        self
    }

    /// Sets the most rows of a row group, or `None` for no limit (defaults to
    /// [`DEFAULT_MAX_ROW_GROUP_ROW_COUNT`]). With
    /// [`Self::set_max_row_group_bytes`] too, a row group ends at whichever
    /// limit it reaches first.
    ///
    /// # Panics
    ///
    /// If `value` is `Some(0)`.
    pub fn set_max_row_group_row_count(mut self, value: Option<usize>) -> Self {
        assert_ne!(value, Some(0), "Cannot have a 0 max row group row count");
        self.max_row_group_row_count = value;
        self
    }

    /// Sets the most estimated encoded bytes of a row group, or `None` for no
    /// limit (the default).
    ///
    /// # Panics
    ///
    /// If `value` is `Some(0)`.
    pub fn set_max_row_group_bytes(mut self, value: Option<usize>) -> Self {
        assert_ne!(value, Some(0), "Cannot have a 0 max row group bytes");
        self.max_row_group_bytes = value;
        self
    }

    /// Sets where bloom filters are written (defaults to
    /// [`DEFAULT_BLOOM_FILTER_POSITION`]).
    pub fn set_bloom_filter_position(mut self, value: BloomFilterPosition) -> Self {
        self.bloom_filter_position = value;
        self
    }

    /// Sets whether a column chunk whose data pages are all dictionary
    /// encoded gets a bloom filter (defaults to
    /// [`DEFAULT_BLOOM_FILTER_FOR_DICTIONARY_ENCODED_CHUNKS`]). Its
    /// dictionary already holds every distinct value.
    pub fn set_bloom_filter_for_dictionary_encoded_chunks(mut self, value: bool) -> Self {
        self.bloom_filter_for_dictionary_encoded_chunks = value;
        self
    }

    /// Sets the `created_by` text of the file metadata (defaults to
    /// [`DEFAULT_CREATED_BY`]).
    pub fn set_created_by(mut self, value: String) -> Self {
        self.created_by = value;
        self
    }

    /// Sets whether offset indexes are left out (defaults to
    /// [`DEFAULT_OFFSET_INDEX_DISABLED`]).
    ///
    /// Ignored, keeping the offset indexes, if [`EnabledStatistics::Page`] is
    /// set explicitly, file-wide or for any column, when the properties are
    /// built.
    pub fn set_offset_index_disabled(mut self, value: bool) -> Self {
        self.offset_index_disabled = value;
        self
    }

    /// Sets the key-value metadata of the file (defaults to `None`).
    pub fn set_key_value_metadata(mut self, value: Option<Vec<KeyValue>>) -> Self {
        self.key_value_metadata = value;
        self
    }

    /// Sets the columns every row group is sorted by (defaults to `None`).
    pub fn set_sorting_columns(mut self, value: Option<Vec<SortingColumn>>) -> Self {
        self.sorting_columns = value;
        self
    }

    /// Sets the most bytes of a minimum or maximum in the column index, or
    /// `None` for no truncation (defaults to
    /// [`DEFAULT_COLUMN_INDEX_TRUNCATE_LENGTH`]).
    ///
    /// # Panics
    ///
    /// If `max_length` is `Some(0)`.
    pub fn set_column_index_truncate_length(mut self, max_length: Option<usize>) -> Self {
        if let Some(value) = max_length {
            assert!(
                value > 0,
                "Cannot have a 0 column index truncate length. If you wish to disable min/max value truncation, set it to `None`."
            );
        }

        self.column_index_truncate_length = max_length;
        self
    }

    /// Sets the most bytes of a minimum or maximum in the statistics of a
    /// chunk or page header, or `None` for no truncation (defaults to
    /// [`DEFAULT_STATISTICS_TRUNCATE_LENGTH`]).
    ///
    /// # Panics
    ///
    /// If `max_length` is `Some(0)`.
    pub fn set_statistics_truncate_length(mut self, max_length: Option<usize>) -> Self {
        if let Some(value) = max_length {
            assert!(
                value > 0,
                "Cannot have a 0 statistics truncate length. If you wish to disable min/max value truncation, set it to `None`."
            );
        }

        self.statistics_truncate_length = max_length;
        self
    }

    /// Sets whether Arrow types are coerced to the Parquet types most readers
    /// read, possibly losing information such as the precision of `Date64`
    /// (defaults to [`DEFAULT_COERCE_TYPES`]).
    pub fn set_coerce_types(mut self, coerce_types: bool) -> Self {
        self.coerce_types = coerce_types;
        self
    }

    /// Sets whether the statistics of a column chunk hold its distinct value
    /// count (defaults to
    /// [`DEFAULT_WRITE_ROW_GROUP_NUMBER_DISTINCT_VALUES`]). Hashes every
    /// non-null value.
    pub fn set_write_row_group_number_distinct_values(mut self, value: bool) -> Self {
        self.write_row_group_number_distinct_values = value;
        self
    }

    /// Sets whether `ColumnMetaData.path_in_schema` is written (defaults to
    /// [`DEFAULT_WRITE_PATH_IN_SCHEMA`]). Most readers other than `parquet`'s
    /// require it.
    pub fn set_write_path_in_schema(mut self, write_path_in_schema: bool) -> Self {
        self.write_path_in_schema = write_path_in_schema;
        self
    }

    /// Sets whether every page header, of data pages v1 and v2 and of
    /// dictionary pages, holds the CRC-32 of its page (defaults to
    /// [`DEFAULT_PAGE_CHECKSUM_ENABLED`]). The checksum covers the page as
    /// stored after its header, compressed or not, as the format defines it.
    /// `parquet` has no such setting: its writer never writes a checksum,
    /// and its reader verifies them with its `crc` feature.
    pub fn set_page_checksum_enabled(mut self, value: bool) -> Self {
        self.page_checksum_enabled = value;
        self
    }

    /// Sets the file-wide compression ratio at or above which a Data Page v2
    /// is stored uncompressed (defaults to
    /// [`DEFAULT_DATA_PAGE_V2_COMPRESSION_RATIO_THRESHOLD`]): its values are
    /// written uncompressed when `compressed >= uncompressed * value`.
    ///
    /// # Panics
    ///
    /// If `value` is not finite or not positive.
    pub fn set_data_page_v2_compression_ratio_threshold(mut self, value: f64) -> Self {
        self.default_column_properties
            .set_data_page_v2_compression_ratio_threshold(value);
        self
    }

    /// Sets the file-wide `DELTA_BINARY_PACKED` layout.
    pub fn set_delta_binary_packed_encoder_options(
        mut self,
        value: DeltaBinaryPackedEncoderOptions,
    ) -> Self {
        self.default_column_properties
            .delta_binary_packed_encoder_options = Some(value);
        self
    }
}

/// File-wide defaults of the column settings, for the columns without their own.
impl WriterPropertiesBuilder {
    /// Sets the file-wide encoding: the only encoding of columns without a
    /// dictionary, the fallback of those with one.
    ///
    /// # Panics
    ///
    /// If `value` is a dictionary encoding; use
    /// [`Self::set_dictionary_enabled`].
    pub fn set_encoding(mut self, value: Encoding) -> Self {
        self.default_column_properties.set_encoding(value);
        self
    }

    /// Sets the file-wide compression (defaults to [`DEFAULT_COMPRESSION`]).
    pub fn set_compression(mut self, value: Compression) -> Self {
        self.default_column_properties.codec = Some(value);
        self
    }

    /// Sets whether columns are dictionary encoded (defaults to
    /// [`DEFAULT_DICTIONARY_ENABLED`]).
    pub fn set_dictionary_enabled(mut self, value: bool) -> Self {
        self.default_column_properties.dictionary_enabled = Some(value);
        self
    }

    /// Sets the file-wide dictionary page size limit in bytes (defaults to
    /// [`DEFAULT_DICTIONARY_PAGE_SIZE_LIMIT`]).
    pub fn set_dictionary_page_size_limit(mut self, value: usize) -> Self {
        self.default_column_properties.dictionary_page_size_limit = Some(value);
        self
    }

    /// Sets the file-wide data page size limit in bytes (defaults to
    /// [`DEFAULT_PAGE_SIZE`]).
    pub fn set_data_page_size_limit(mut self, value: usize) -> Self {
        self.default_column_properties.data_page_size_limit = Some(value);
        self
    }

    /// Sets the file-wide statistics level (defaults to
    /// [`DEFAULT_STATISTICS_ENABLED`]).
    pub fn set_statistics_enabled(mut self, value: EnabledStatistics) -> Self {
        self.default_column_properties.statistics_enabled = Some(value);
        self
    }

    /// Sets whether data page headers hold statistics (defaults to
    /// [`DEFAULT_WRITE_PAGE_HEADER_STATISTICS`]). Only with
    /// [`EnabledStatistics::Page`].
    pub fn set_write_page_header_statistics(mut self, value: bool) -> Self {
        self.default_column_properties.write_page_header_statistics = Some(value);
        self
    }

    /// Sets whether columns get bloom filters (defaults to `false`).
    ///
    /// `true` keeps an enabled filter as it is and enables a disabled one with
    /// [`DEFAULT_BLOOM_FILTER_FPP`] and, unless set, an NDV of the row group
    /// row count limit.
    pub fn set_bloom_filter_enabled(mut self, value: bool) -> Self {
        self.default_column_properties
            .set_bloom_filter_enabled(value);
        self
    }

    /// Sets the file-wide bloom filter false positive probability (defaults
    /// to [`DEFAULT_BLOOM_FILTER_FPP`]), enabling bloom filters.
    ///
    /// # Panics
    ///
    /// If `value` is not in `(0.0, 1.0)`.
    pub fn set_bloom_filter_fpp(mut self, value: f64) -> Self {
        self.default_column_properties.set_bloom_filter_fpp(value);
        self
    }

    /// Sets the file-wide most distinct values a bloom filter is sized for
    /// (defaults to the row group row count limit), enabling bloom filters.
    pub fn set_bloom_filter_max_ndv(mut self, value: u64) -> Self {
        self.default_column_properties.set_bloom_filter_ndv(value);
        self
    }

    /// Sets the file-wide bloom filter, enabling bloom filters. Its NDV is
    /// kept as it is, not replaced by the row group row count limit.
    pub fn set_bloom_filter_properties(mut self, value: BloomFilterProperties) -> Self {
        self.default_column_properties
            .set_bloom_filter_properties(value);
        self
    }
}

/// Settings of one column, which take precedence over the file-wide defaults.
impl WriterPropertiesBuilder {
    /// The settings of the column `col`, created empty if it has none.
    fn column(&mut self, col: ColumnPath) -> &mut ColumnProperties {
        self.column_properties.entry(col).or_default()
    }

    /// Sets the encoding of the column `col`; see [`Self::set_encoding`].
    ///
    /// # Panics
    ///
    /// If `value` is a dictionary encoding.
    pub fn set_column_encoding(mut self, col: ColumnPath, value: Encoding) -> Self {
        self.column(col).set_encoding(value);
        self
    }

    /// Sets the compression of the column `col`.
    pub fn set_column_compression(mut self, col: ColumnPath, value: Compression) -> Self {
        self.column(col).codec = Some(value);
        self
    }

    /// Sets whether the column `col` is dictionary encoded.
    pub fn set_column_dictionary_enabled(mut self, col: ColumnPath, value: bool) -> Self {
        self.column(col).dictionary_enabled = Some(value);
        self
    }

    /// Sets the dictionary page size limit of the column `col`.
    pub fn set_column_dictionary_page_size_limit(mut self, col: ColumnPath, value: usize) -> Self {
        self.column(col).dictionary_page_size_limit = Some(value);
        self
    }

    /// Sets the data page size limit of the column `col`.
    pub fn set_column_data_page_size_limit(mut self, col: ColumnPath, value: usize) -> Self {
        self.column(col).data_page_size_limit = Some(value);
        self
    }

    /// Sets the most rows of a data page of the column `col`.
    ///
    /// # Panics
    ///
    /// If `value` is 0.
    pub fn set_column_data_page_row_count_limit(mut self, col: ColumnPath, value: usize) -> Self {
        self.column(col).set_data_page_row_count_limit(value);
        self
    }

    /// Sets the statistics level of the column `col`.
    pub fn set_column_statistics_enabled(
        mut self,
        col: ColumnPath,
        value: EnabledStatistics,
    ) -> Self {
        self.column(col).statistics_enabled = Some(value);
        self
    }

    /// Sets whether the data page headers of the column `col` hold
    /// statistics.
    pub fn set_column_write_page_header_statistics(mut self, col: ColumnPath, value: bool) -> Self {
        self.column(col).write_page_header_statistics = Some(value);
        self
    }

    /// Sets whether the column `col` gets its own bloom filter; see
    /// [`Self::set_bloom_filter_enabled`].
    ///
    /// `false` removes the column's own filter, after which the column takes
    /// the file-wide one: it does not disable a file-wide filter for the
    /// column.
    pub fn set_column_bloom_filter_enabled(mut self, col: ColumnPath, value: bool) -> Self {
        self.column(col).set_bloom_filter_enabled(value);
        self
    }

    /// Sets the bloom filter false positive probability of the column `col`,
    /// enabling its own filter (with the default NDV, not the file-wide one).
    ///
    /// # Panics
    ///
    /// If `value` is not in `(0.0, 1.0)`.
    pub fn set_column_bloom_filter_fpp(mut self, col: ColumnPath, value: f64) -> Self {
        self.column(col).set_bloom_filter_fpp(value);
        self
    }

    /// Sets the most distinct values the bloom filter of the column `col` is
    /// sized for, enabling its own filter (with the default `fpp`, not the
    /// file-wide one).
    pub fn set_column_bloom_filter_max_ndv(mut self, col: ColumnPath, value: u64) -> Self {
        self.column(col).set_bloom_filter_ndv(value);
        self
    }

    /// Sets the bloom filter of the column `col`; see
    /// [`Self::set_bloom_filter_properties`].
    pub fn set_column_bloom_filter_properties(
        mut self,
        col: ColumnPath,
        value: BloomFilterProperties,
    ) -> Self {
        self.column(col).set_bloom_filter_properties(value);
        self
    }

    /// Sets the compression ratio at or above which a Data Page v2 of the
    /// column `col` is stored uncompressed.
    ///
    /// # Panics
    ///
    /// If `value` is not finite or not positive.
    pub fn set_column_data_page_v2_compression_ratio_threshold(
        mut self,
        col: ColumnPath,
        value: f64,
    ) -> Self {
        self.column(col)
            .set_data_page_v2_compression_ratio_threshold(value);
        self
    }

    /// Sets the `DELTA_BINARY_PACKED` layout of the column `col`.
    pub fn set_column_delta_binary_packed_encoder_options(
        mut self,
        col: ColumnPath,
        value: DeltaBinaryPackedEncoderOptions,
    ) -> Self {
        self.column(col).delta_binary_packed_encoder_options = Some(value);
        self
    }
}

impl From<WriterProperties> for WriterPropertiesBuilder {
    fn from(props: WriterProperties) -> Self {
        Self {
            max_row_group_row_count: props.max_row_group_row_count,
            max_row_group_bytes: props.max_row_group_bytes,
            bloom_filter_position: props.bloom_filter_position,
            bloom_filter_for_dictionary_encoded_chunks: props
                .bloom_filter_for_dictionary_encoded_chunks,
            writer_version: props.writer_version,
            created_by: props.created_by,
            offset_index_disabled: props.offset_index_setting != OffsetIndexSetting::Enabled,
            key_value_metadata: props.key_value_metadata,
            default_column_properties: props.default_column_properties,
            column_properties: props.column_properties,
            sorting_columns: props.sorting_columns,
            column_index_truncate_length: props.column_index_truncate_length,
            statistics_truncate_length: props.statistics_truncate_length,
            coerce_types: props.coerce_types,
            write_row_group_number_distinct_values: props.write_row_group_number_distinct_values,
            write_path_in_schema: props.write_path_in_schema,
            page_checksum_enabled: props.page_checksum_enabled,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use par1_format::types::{BrotliLevel, GzipLevel, ZstdLevel};
    use parquet::basic as pqb;
    use parquet::file::metadata as pqm;
    use parquet::file::properties as pq;
    use parquet::schema::types as pqs;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::*;

    /// The paths that settings target; the last one never gets its own.
    const PATHS: &[&[&str]] = &[&["a"], &["b"], &["a", "b"], &["c"]];
    const TARGETS: usize = 3;

    fn path(i: usize) -> ColumnPath {
        ColumnPath::new(PATHS[i].iter().map(ToString::to_string).collect())
    }

    fn pq_path(i: usize) -> pqs::ColumnPath {
        pqs::ColumnPath::new(PATHS[i].iter().map(ToString::to_string).collect())
    }

    fn pq_encoding(encoding: Encoding) -> pqb::Encoding {
        encoding.to_string().parse().unwrap()
    }

    fn pq_compression(compression: Compression) -> pqb::Compression {
        match compression {
            Compression::UNCOMPRESSED => pqb::Compression::UNCOMPRESSED,
            Compression::SNAPPY => pqb::Compression::SNAPPY,
            Compression::GZIP(level) => {
                pqb::Compression::GZIP(pqb::GzipLevel::try_new(level.compression_level()).unwrap())
            }
            Compression::LZO => pqb::Compression::LZO,
            Compression::BROTLI(level) => pqb::Compression::BROTLI(
                pqb::BrotliLevel::try_new(level.compression_level()).unwrap(),
            ),
            Compression::LZ4 => pqb::Compression::LZ4,
            Compression::ZSTD(level) => {
                pqb::Compression::ZSTD(pqb::ZstdLevel::try_new(level.compression_level()).unwrap())
            }
            Compression::LZ4_RAW => pqb::Compression::LZ4_RAW,
        }
    }

    fn pq_version(version: WriterVersion) -> pq::WriterVersion {
        match version {
            WriterVersion::PARQUET_1_0 => pq::WriterVersion::PARQUET_1_0,
            WriterVersion::PARQUET_2_0 => pq::WriterVersion::PARQUET_2_0,
        }
    }

    fn pq_statistics(statistics: EnabledStatistics) -> pq::EnabledStatistics {
        match statistics {
            EnabledStatistics::None => pq::EnabledStatistics::None,
            EnabledStatistics::Chunk => pq::EnabledStatistics::Chunk,
            EnabledStatistics::Page => pq::EnabledStatistics::Page,
        }
    }

    fn pq_position(position: BloomFilterPosition) -> pq::BloomFilterPosition {
        match position {
            BloomFilterPosition::AfterRowGroup => pq::BloomFilterPosition::AfterRowGroup,
            BloomFilterPosition::End => pq::BloomFilterPosition::End,
        }
    }

    fn pq_delta(o: DeltaBinaryPackedEncoderOptions) -> pq::DeltaBinaryPackedEncoderOptions {
        pq::DeltaBinaryPackedEncoderOptions::try_new(o.block_size(), o.mini_blocks_per_block())
            .unwrap()
    }

    fn bloom_sizes(bloom: &BloomFilterProperties) -> (f64, u64) {
        (bloom.fpp(), bloom.ndv())
    }

    fn pq_key_values(kv: &[KeyValue]) -> Vec<pqm::KeyValue> {
        kv.iter()
            .map(|kv| pqm::KeyValue::new(kv.key.clone(), kv.value.clone()))
            .collect()
    }

    fn pq_sorting(columns: &[SortingColumn]) -> Vec<pqm::SortingColumn> {
        columns
            .iter()
            .map(|c| pqm::SortingColumn {
                column_idx: c.column_idx,
                descending: c.descending,
                nulls_first: c.nulls_first,
            })
            .collect()
    }

    /// Asserts that every accessor of `ours` agrees with `theirs`, the
    /// `created_by` text only if it was set.
    fn assert_same(
        ours: &WriterProperties,
        theirs: &pq::WriterProperties,
        created_by_set: bool,
        context: &str,
    ) {
        assert_eq!(
            ours.data_page_size_limit(),
            theirs.data_page_size_limit(),
            "{context}"
        );
        assert_eq!(
            ours.dictionary_page_size_limit(),
            theirs.dictionary_page_size_limit(),
            "{context}"
        );
        assert_eq!(
            ours.data_page_row_count_limit(),
            theirs.data_page_row_count_limit(),
            "{context}"
        );
        assert_eq!(
            ours.data_page_v2_compression_ratio_threshold(),
            theirs.data_page_v2_compression_ratio_threshold(),
            "{context}"
        );
        assert_eq!(
            ours.max_row_group_row_count(),
            theirs.max_row_group_row_count(),
            "{context}"
        );
        assert_eq!(
            ours.max_row_group_bytes(),
            theirs.max_row_group_bytes(),
            "{context}"
        );
        assert_eq!(
            pq_position(ours.bloom_filter_position()),
            theirs.bloom_filter_position(),
            "{context}"
        );
        assert_eq!(
            ours.bloom_filter_for_dictionary_encoded_chunks(),
            theirs.bloom_filter_for_dictionary_encoded_chunks(),
            "{context}"
        );
        assert_eq!(
            pq_version(ours.writer_version()),
            theirs.writer_version(),
            "{context}"
        );
        assert_eq!(
            ours.writer_version().as_num(),
            theirs.writer_version().as_num(),
            "{context}"
        );
        if created_by_set {
            assert_eq!(ours.created_by(), theirs.created_by(), "{context}");
        } else {
            assert_eq!(ours.created_by(), DEFAULT_CREATED_BY, "{context}");
            assert_eq!(theirs.created_by(), pq::DEFAULT_CREATED_BY, "{context}");
        }
        assert_eq!(
            ours.offset_index_disabled(),
            theirs.offset_index_disabled(),
            "{context}"
        );
        assert_eq!(
            ours.key_value_metadata()
                .map(|kv| pq_key_values(kv))
                .as_ref(),
            theirs.key_value_metadata(),
            "{context}"
        );
        assert_eq!(
            ours.sorting_columns().map(|c| pq_sorting(c)).as_ref(),
            theirs.sorting_columns(),
            "{context}"
        );
        assert_eq!(
            ours.column_index_truncate_length(),
            theirs.column_index_truncate_length(),
            "{context}"
        );
        assert_eq!(
            ours.statistics_truncate_length(),
            theirs.statistics_truncate_length(),
            "{context}"
        );
        assert_eq!(ours.coerce_types(), theirs.coerce_types(), "{context}");
        assert_eq!(
            ours.write_row_group_number_distinct_values(),
            theirs.write_row_group_number_distinct_values(),
            "{context}"
        );
        assert_eq!(
            ours.write_path_in_schema(),
            theirs.write_path_in_schema(),
            "{context}"
        );

        for i in 0..PATHS.len() {
            let (o, t) = (&path(i), &pq_path(i));
            let context = format!("{context} at {o}");
            assert_eq!(
                ours.column_data_page_size_limit(o),
                theirs.column_data_page_size_limit(t),
                "{context}"
            );
            assert_eq!(
                ours.column_dictionary_page_size_limit(o),
                theirs.column_dictionary_page_size_limit(t),
                "{context}"
            );
            assert_eq!(
                ours.column_data_page_row_count_limit(o),
                theirs.column_data_page_row_count_limit(t),
                "{context}"
            );
            assert_eq!(
                ours.column_data_page_v2_compression_ratio_threshold(o),
                theirs.column_data_page_v2_compression_ratio_threshold(t),
                "{context}"
            );
            assert_eq!(
                ours.delta_binary_packed_encoder_options(o).map(pq_delta),
                theirs.delta_binary_packed_encoder_options(t),
                "{context}"
            );
            assert_eq!(
                ours.encoding(o).map(pq_encoding),
                theirs.encoding(t),
                "{context}"
            );
            assert_eq!(
                pq_compression(ours.compression(o)),
                theirs.compression(t),
                "{context}"
            );
            assert_eq!(
                ours.dictionary_enabled(o),
                theirs.dictionary_enabled(t),
                "{context}"
            );
            assert_eq!(
                pq_statistics(ours.statistics_enabled(o)),
                theirs.statistics_enabled(t),
                "{context}"
            );
            assert_eq!(
                ours.write_page_header_statistics(o),
                theirs.write_page_header_statistics(t),
                "{context}"
            );
            assert_eq!(
                ours.bloom_filter_properties(o).map(bloom_sizes),
                theirs
                    .bloom_filter_properties(t)
                    .map(|b| (b.fpp(), b.ndv())),
                "{context}"
            );
        }
    }

    /// A setter of both builders, file-wide or for the column `PATHS[col]`.
    #[derive(Clone, Debug)]
    enum Setting {
        WriterVersion(WriterVersion),
        MaxRowGroupRowCount(Option<usize>),
        MaxRowGroupBytes(Option<usize>),
        BloomFilterPosition(BloomFilterPosition),
        BloomForDictionary(bool),
        CreatedBy(&'static str),
        OffsetIndexDisabled(bool),
        KeyValueMetadata(Option<Vec<(&'static str, Option<&'static str>)>>),
        SortingColumns(Option<Vec<(i32, bool, bool)>>),
        ColumnIndexTruncateLength(Option<usize>),
        StatisticsTruncateLength(Option<usize>),
        CoerceTypes(bool),
        DistinctValues(bool),
        PathInSchema(bool),
        /// `build().into_builder()` on both.
        RoundTrip,
        // The settings below exist file-wide and per column.
        DataPageRowCountLimit(usize),
        V2Threshold(f64),
        Delta(usize, usize),
        Encoding(Encoding),
        Compression(Compression),
        DictionaryEnabled(bool),
        DictionaryPageSizeLimit(usize),
        DataPageSizeLimit(usize),
        StatisticsEnabled(EnabledStatistics),
        PageHeaderStatistics(bool),
        BloomEnabled(bool),
        BloomFpp(f64),
        BloomNdv(u64),
        BloomProperties(Option<f64>, Option<u64>),
    }

    type Builders = (WriterPropertiesBuilder, pq::WriterPropertiesBuilder);

    /// Applies `setting` to both builders, for the column `col` if given and
    /// the setting has a per-column setter.
    fn apply((o, t): Builders, col: Option<usize>, setting: &Setting) -> Builders {
        macro_rules! both {
            ($file:ident, $column:ident, $ours:expr, $theirs:expr) => {
                match col {
                    None => (o.$file($ours), t.$file($theirs)),
                    Some(i) => (o.$column(path(i), $ours), t.$column(pq_path(i), $theirs)),
                }
            };
        }

        match setting.clone() {
            Setting::WriterVersion(v) => {
                (o.set_writer_version(v), t.set_writer_version(pq_version(v)))
            }
            Setting::MaxRowGroupRowCount(v) => (
                o.set_max_row_group_row_count(v),
                t.set_max_row_group_row_count(v),
            ),
            Setting::MaxRowGroupBytes(v) => {
                (o.set_max_row_group_bytes(v), t.set_max_row_group_bytes(v))
            }
            Setting::BloomFilterPosition(v) => (
                o.set_bloom_filter_position(v),
                t.set_bloom_filter_position(pq_position(v)),
            ),
            Setting::BloomForDictionary(v) => (
                o.set_bloom_filter_for_dictionary_encoded_chunks(v),
                t.set_bloom_filter_for_dictionary_encoded_chunks(v),
            ),
            Setting::CreatedBy(v) => (
                o.set_created_by(v.to_string()),
                t.set_created_by(v.to_string()),
            ),
            Setting::OffsetIndexDisabled(v) => (
                o.set_offset_index_disabled(v),
                t.set_offset_index_disabled(v),
            ),
            Setting::KeyValueMetadata(v) => {
                let ours = v.as_ref().map(|kv| {
                    kv.iter()
                        .map(|(k, v)| KeyValue::new((*k).to_string(), v.map(str::to_string)))
                        .collect()
                });
                let theirs = v.as_ref().map(|kv| {
                    kv.iter()
                        .map(|(k, v)| pqm::KeyValue::new((*k).to_string(), v.map(str::to_string)))
                        .collect()
                });
                (
                    o.set_key_value_metadata(ours),
                    t.set_key_value_metadata(theirs),
                )
            }
            Setting::SortingColumns(v) => {
                let ours = v.as_ref().map(|columns| {
                    columns
                        .iter()
                        .map(|&(column_idx, descending, nulls_first)| SortingColumn {
                            column_idx,
                            descending,
                            nulls_first,
                        })
                        .collect::<Vec<_>>()
                });
                let theirs = ours.as_deref().map(pq_sorting);
                (o.set_sorting_columns(ours), t.set_sorting_columns(theirs))
            }
            Setting::ColumnIndexTruncateLength(v) => (
                o.set_column_index_truncate_length(v),
                t.set_column_index_truncate_length(v),
            ),
            Setting::StatisticsTruncateLength(v) => (
                o.set_statistics_truncate_length(v),
                t.set_statistics_truncate_length(v),
            ),
            Setting::CoerceTypes(v) => (o.set_coerce_types(v), t.set_coerce_types(v)),
            Setting::DistinctValues(v) => (
                o.set_write_row_group_number_distinct_values(v),
                t.set_write_row_group_number_distinct_values(v),
            ),
            Setting::PathInSchema(v) => {
                (o.set_write_path_in_schema(v), t.set_write_path_in_schema(v))
            }
            Setting::RoundTrip => (o.build().into_builder(), t.build().into_builder()),
            Setting::DataPageRowCountLimit(v) => both!(
                set_data_page_row_count_limit,
                set_column_data_page_row_count_limit,
                v,
                v
            ),
            Setting::V2Threshold(v) => both!(
                set_data_page_v2_compression_ratio_threshold,
                set_column_data_page_v2_compression_ratio_threshold,
                v,
                v
            ),
            Setting::Delta(block, mini) => {
                let ours = DeltaBinaryPackedEncoderOptions::try_new(block, mini).unwrap();
                let theirs = pq_delta(ours);
                both!(
                    set_delta_binary_packed_encoder_options,
                    set_column_delta_binary_packed_encoder_options,
                    ours,
                    theirs
                )
            }
            Setting::Encoding(v) => both!(set_encoding, set_column_encoding, v, pq_encoding(v)),
            Setting::Compression(v) => {
                both!(
                    set_compression,
                    set_column_compression,
                    v,
                    pq_compression(v)
                )
            }
            Setting::DictionaryEnabled(v) => {
                both!(set_dictionary_enabled, set_column_dictionary_enabled, v, v)
            }
            Setting::DictionaryPageSizeLimit(v) => both!(
                set_dictionary_page_size_limit,
                set_column_dictionary_page_size_limit,
                v,
                v
            ),
            Setting::DataPageSizeLimit(v) => {
                both!(
                    set_data_page_size_limit,
                    set_column_data_page_size_limit,
                    v,
                    v
                )
            }
            Setting::StatisticsEnabled(v) => both!(
                set_statistics_enabled,
                set_column_statistics_enabled,
                v,
                pq_statistics(v)
            ),
            Setting::PageHeaderStatistics(v) => both!(
                set_write_page_header_statistics,
                set_column_write_page_header_statistics,
                v,
                v
            ),
            Setting::BloomEnabled(v) => {
                both!(
                    set_bloom_filter_enabled,
                    set_column_bloom_filter_enabled,
                    v,
                    v
                )
            }
            Setting::BloomFpp(v) => both!(set_bloom_filter_fpp, set_column_bloom_filter_fpp, v, v),
            Setting::BloomNdv(v) => {
                both!(
                    set_bloom_filter_max_ndv,
                    set_column_bloom_filter_max_ndv,
                    v,
                    v
                )
            }
            Setting::BloomProperties(fpp, ndv) => {
                let mut ours = BloomFilterProperties::builder();
                let mut theirs = pq::BloomFilterProperties::builder();
                if let Some(fpp) = fpp {
                    ours = ours.with_fpp(fpp);
                    theirs = theirs.with_fpp(fpp);
                }
                if let Some(ndv) = ndv {
                    ours = ours.with_max_ndv(ndv);
                    theirs = theirs.with_max_ndv(ndv);
                }
                both!(
                    set_bloom_filter_properties,
                    set_column_bloom_filter_properties,
                    ours.build(),
                    theirs.build()
                )
            }
        }
    }

    /// Applies `steps` to both default builders and compares the built
    /// properties, and the properties built again from them.
    fn check(steps: &[(Option<usize>, Setting)], context: &str) {
        let mut builders = (WriterProperties::builder(), pq::WriterProperties::builder());
        for (col, setting) in steps {
            builders = apply(builders, *col, setting);
        }

        let created_by_set = steps
            .iter()
            .any(|(_, s)| matches!(s, Setting::CreatedBy(_)));
        let (ours, theirs) = (builders.0.build(), builders.1.build());
        assert_same(&ours, &theirs, created_by_set, context);

        let (ours, theirs) = (ours.into_builder().build(), theirs.into_builder().build());
        assert_same(
            &ours,
            &theirs,
            created_by_set,
            &format!("{context}, rebuilt"),
        );
    }

    fn pick<T: Clone>(rng: &mut StdRng, items: &[T]) -> T {
        items[rng.random_range(0..items.len())].clone()
    }

    fn encodings() -> Vec<Encoding> {
        #[expect(deprecated, reason = "BIT_PACKED is a valid fallback setting")]
        let bit_packed = Encoding::BIT_PACKED;
        vec![
            Encoding::PLAIN,
            Encoding::RLE,
            bit_packed,
            Encoding::DELTA_BINARY_PACKED,
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Encoding::DELTA_BYTE_ARRAY,
            Encoding::BYTE_STREAM_SPLIT,
            Encoding::ALP,
        ]
    }

    fn compressions() -> Vec<Compression> {
        vec![
            Compression::UNCOMPRESSED,
            Compression::SNAPPY,
            Compression::GZIP(GzipLevel::try_new(9).unwrap()),
            Compression::LZO,
            Compression::BROTLI(BrotliLevel::default()),
            Compression::LZ4,
            Compression::ZSTD(ZstdLevel::try_new(-5).unwrap()),
            Compression::LZ4_RAW,
        ]
    }

    /// A random valid setting; per-column ones get a column half of the time.
    fn random_setting(rng: &mut StdRng) -> (Option<usize>, Setting) {
        let statistics = [
            EnabledStatistics::None,
            EnabledStatistics::Chunk,
            EnabledStatistics::Page,
        ];
        let setting = match rng.random_range(0..29) {
            0 => Setting::WriterVersion(pick(
                rng,
                &[WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0],
            )),
            1 => Setting::MaxRowGroupRowCount(pick(
                rng,
                &[
                    None,
                    Some(1),
                    Some(3),
                    Some(1000),
                    Some(1 << 20),
                    Some(usize::MAX),
                ],
            )),
            2 => Setting::MaxRowGroupBytes(pick(rng, &[None, Some(1), Some(1 << 20)])),
            3 => Setting::BloomFilterPosition(pick(
                rng,
                &[BloomFilterPosition::AfterRowGroup, BloomFilterPosition::End],
            )),
            4 => Setting::BloomForDictionary(rng.random_bool(0.5)),
            5 => Setting::CreatedBy(pick(rng, &["", "me"])),
            6 => Setting::OffsetIndexDisabled(rng.random_bool(0.7)),
            7 => Setting::KeyValueMetadata(pick(
                rng,
                &[
                    None,
                    Some(vec![]),
                    Some(vec![("k", Some("v"))]),
                    Some(vec![("k", None), ("x", Some("y"))]),
                ],
            )),
            8 => Setting::SortingColumns(pick(
                rng,
                &[
                    None,
                    Some(vec![]),
                    Some(vec![(0, true, false), (2, false, true)]),
                ],
            )),
            9 => Setting::ColumnIndexTruncateLength(pick(
                rng,
                &[None, Some(1), Some(64), Some(usize::MAX)],
            )),
            10 => Setting::StatisticsTruncateLength(pick(
                rng,
                &[None, Some(1), Some(64), Some(usize::MAX)],
            )),
            11 => Setting::CoerceTypes(rng.random_bool(0.5)),
            12 => Setting::DistinctValues(rng.random_bool(0.5)),
            13 => Setting::PathInSchema(rng.random_bool(0.5)),
            14 => Setting::RoundTrip,
            15 => Setting::DataPageRowCountLimit(pick(rng, &[1, 5, 1000, 20_000, usize::MAX])),
            16 => Setting::V2Threshold(pick(
                rng,
                &[0.01, 0.5, 1.0, 1.5, 100.0, f64::MIN_POSITIVE, f64::MAX],
            )),
            17 => {
                let (block, mini) =
                    pick(rng, &[(128, 1), (128, 4), (256, 4), (256, 8), (1024, 32)]);
                Setting::Delta(block, mini)
            }
            18 => Setting::Encoding(pick(rng, &encodings())),
            19 => Setting::Compression(pick(rng, &compressions())),
            20 => Setting::DictionaryEnabled(rng.random_bool(0.5)),
            21 => Setting::DictionaryPageSizeLimit(pick(rng, &[0, 1, 100, 1 << 20, usize::MAX])),
            22 => Setting::DataPageSizeLimit(pick(rng, &[0, 1, 100, 1 << 20, usize::MAX])),
            23 => Setting::StatisticsEnabled(pick(rng, &statistics)),
            24 => Setting::PageHeaderStatistics(rng.random_bool(0.5)),
            25 => Setting::BloomEnabled(rng.random_bool(0.6)),
            26 => Setting::BloomFpp(pick(rng, &[1e-9, 0.01, 0.05, 0.5, 0.999])),
            27 => Setting::BloomNdv(pick(rng, &[0, 1, 100, 1 << 20, u64::MAX])),
            _ => Setting::BloomProperties(
                pick(rng, &[None, Some(0.01), Some(0.3)]),
                pick(rng, &[None, Some(0), Some(77)]),
            ),
        };

        let per_column = !matches!(
            setting,
            Setting::WriterVersion(_)
                | Setting::MaxRowGroupRowCount(_)
                | Setting::MaxRowGroupBytes(_)
                | Setting::BloomFilterPosition(_)
                | Setting::BloomForDictionary(_)
                | Setting::CreatedBy(_)
                | Setting::OffsetIndexDisabled(_)
                | Setting::KeyValueMetadata(_)
                | Setting::SortingColumns(_)
                | Setting::ColumnIndexTruncateLength(_)
                | Setting::StatisticsTruncateLength(_)
                | Setting::CoerceTypes(_)
                | Setting::DistinctValues(_)
                | Setting::PathInSchema(_)
                | Setting::RoundTrip
        );
        let col = (per_column && rng.random_bool(0.5)).then(|| rng.random_range(0..TARGETS));
        (col, setting)
    }

    #[test]
    fn defaults_match_parquet() {
        assert_eq!(DEFAULT_PAGE_SIZE, pq::DEFAULT_PAGE_SIZE);
        assert_eq!(
            pq_version(DEFAULT_WRITER_VERSION),
            pq::DEFAULT_WRITER_VERSION
        );
        assert_eq!(pq_compression(DEFAULT_COMPRESSION), pq::DEFAULT_COMPRESSION);
        assert_eq!(DEFAULT_DICTIONARY_ENABLED, pq::DEFAULT_DICTIONARY_ENABLED);
        assert_eq!(
            DEFAULT_DICTIONARY_PAGE_SIZE_LIMIT,
            pq::DEFAULT_DICTIONARY_PAGE_SIZE_LIMIT
        );
        assert_eq!(
            DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT,
            pq::DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT
        );
        assert_eq!(
            pq_statistics(DEFAULT_STATISTICS_ENABLED),
            pq::DEFAULT_STATISTICS_ENABLED
        );
        assert_eq!(
            DEFAULT_WRITE_PAGE_HEADER_STATISTICS,
            pq::DEFAULT_WRITE_PAGE_HEADER_STATISTICS
        );
        assert_eq!(
            DEFAULT_MAX_ROW_GROUP_ROW_COUNT,
            pq::DEFAULT_MAX_ROW_GROUP_ROW_COUNT
        );
        assert_eq!(
            DEFAULT_BLOOM_FILTER_FOR_DICTIONARY_ENCODED_CHUNKS,
            pq::DEFAULT_BLOOM_FILTER_FOR_DICTIONARY_ENCODED_CHUNKS
        );
        assert_eq!(
            pq_position(DEFAULT_BLOOM_FILTER_POSITION),
            pq::DEFAULT_BLOOM_FILTER_POSITION
        );
        assert_eq!(
            DEFAULT_CREATED_BY,
            format!("par1 version {}", env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(
            DEFAULT_COLUMN_INDEX_TRUNCATE_LENGTH,
            pq::DEFAULT_COLUMN_INDEX_TRUNCATE_LENGTH
        );
        assert_eq!(
            DEFAULT_BLOOM_FILTER_FPP.to_bits(),
            pq::DEFAULT_BLOOM_FILTER_FPP.to_bits()
        );
        assert_eq!(DEFAULT_BLOOM_FILTER_NDV, pq::DEFAULT_BLOOM_FILTER_NDV);
        assert_eq!(
            DEFAULT_STATISTICS_TRUNCATE_LENGTH,
            pq::DEFAULT_STATISTICS_TRUNCATE_LENGTH
        );
        assert_eq!(
            DEFAULT_OFFSET_INDEX_DISABLED,
            pq::DEFAULT_OFFSET_INDEX_DISABLED
        );
        assert_eq!(DEFAULT_COERCE_TYPES, pq::DEFAULT_COERCE_TYPES);
        assert_eq!(
            DEFAULT_WRITE_ROW_GROUP_NUMBER_DISTINCT_VALUES,
            pq::DEFAULT_WRITE_ROW_GROUP_NUMBER_DISTINCT_VALUES
        );
        assert_eq!(
            DEFAULT_DATA_PAGE_V2_COMPRESSION_RATIO_THRESHOLD.to_bits(),
            pq::DEFAULT_DATA_PAGE_V2_COMPRESSION_RATIO_THRESHOLD.to_bits()
        );
        assert_eq!(
            DEFAULT_WRITE_PATH_IN_SCHEMA,
            pq::DEFAULT_WRITE_PATH_IN_SCHEMA
        );

        assert_eq!(
            pq_statistics(EnabledStatistics::default()),
            pq::EnabledStatistics::default()
        );
        let bloom = BloomFilterProperties::default();
        let theirs = pq::BloomFilterProperties::default();
        assert_eq!((bloom.fpp(), bloom.ndv()), (theirs.fpp(), theirs.ndv()));

        let defaults = [
            WriterProperties::default(),
            WriterProperties::new(),
            WriterProperties::builder().build(),
            WriterPropertiesBuilder::default().build(),
        ];
        for ours in &defaults {
            assert_same(ours, &pq::WriterProperties::default(), false, "default");
        }
    }

    #[test]
    fn from_str_matches_parquet() {
        let texts = [
            "PARQUET_1_0",
            "parquet_1_0",
            "PARQUET_2_0",
            "parquet_2_0",
            "Parquet_2_0",
            "NONE",
            "none",
            "CHUNK",
            "chunk",
            "PAGE",
            "page",
            "Page",
            "",
        ];
        for text in texts {
            assert_eq!(
                text.parse::<WriterVersion>().map(pq_version),
                text.parse::<pq::WriterVersion>(),
                "{text}"
            );
            assert_eq!(
                text.parse::<EnabledStatistics>().map(pq_statistics),
                text.parse::<pq::EnabledStatistics>(),
                "{text}"
            );
        }
    }

    #[test]
    fn delta_options_match_parquet() {
        for block in [0, 32, 64, 96, 128, 256, 384, 512, 1024, 4096] {
            for mini in [0, 1, 2, 3, 4, 5, 8, 12, 16, 32, 64, 128] {
                let ours = DeltaBinaryPackedEncoderOptions::try_new(block, mini);
                let theirs = pq::DeltaBinaryPackedEncoderOptions::try_new(block, mini);
                match (ours, theirs) {
                    (Ok(o), Ok(t)) => {
                        assert_eq!(o.block_size(), t.block_size());
                        assert_eq!(o.mini_blocks_per_block(), t.mini_blocks_per_block());
                    }
                    (
                        Err(ParquetError::General(o)),
                        Err(parquet::errors::ParquetError::General(t)),
                    ) => {
                        assert_eq!(o, t);
                    }
                    (o, t) => panic!("{block}/{mini}: {o:?} and {t:?}"),
                }
            }
        }
    }

    #[test]
    fn bloom_filter_builder_matches_parquet() {
        let fpps = [
            None,
            Some(0.0),
            Some(-0.0),
            Some(-0.5),
            Some(1e-12),
            Some(0.5),
            Some(1.0),
            Some(1.5),
            Some(f64::NAN),
            Some(f64::INFINITY),
        ];
        for fpp in fpps {
            for ndv in [None, Some(0), Some(10), Some(u64::MAX)] {
                let mut ours = BloomFilterPropertiesBuilder::new();
                let mut theirs = pq::BloomFilterPropertiesBuilder::new();
                if let Some(fpp) = fpp {
                    ours = ours.with_fpp(fpp);
                    theirs = theirs.with_fpp(fpp);
                }
                if let Some(ndv) = ndv {
                    ours = ours.with_max_ndv(ndv);
                    theirs = theirs.with_max_ndv(ndv);
                }

                match (ours.clone().try_build(), theirs.clone().try_build()) {
                    (Ok(o), Ok(t)) => {
                        assert_eq!((o.fpp(), o.ndv()), (t.fpp(), t.ndv()));
                        assert_eq!(o, ours.build());
                    }
                    (
                        Err(ParquetError::General(o)),
                        Err(parquet::errors::ParquetError::General(t)),
                    ) => {
                        assert_eq!(o, t);
                        assert_eq!(
                            panic_message(|| ours.build()),
                            panic_message(|| theirs.build())
                        );
                    }
                    (o, t) => panic!("{fpp:?}/{ndv:?}: {o:?} and {t:?}"),
                }
            }
        }
    }

    /// The message of the panic of `f`, if it panics.
    fn panic_message<T>(f: impl FnOnce() -> T) -> Option<String> {
        let payload = catch_unwind(AssertUnwindSafe(f)).err()?;
        Some(
            payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(ToString::to_string))
                .unwrap_or_default(),
        )
    }

    #[test]
    fn panics_match_parquet() {
        let mut cases: Vec<(Option<usize>, Setting)> = Vec::new();
        for col in [None, Some(0)] {
            cases.extend([
                (col, Setting::Encoding(Encoding::PLAIN_DICTIONARY)),
                (col, Setting::Encoding(Encoding::RLE_DICTIONARY)),
                (col, Setting::DataPageRowCountLimit(0)),
                (col, Setting::V2Threshold(0.0)),
                (col, Setting::V2Threshold(-1.0)),
                (col, Setting::V2Threshold(f64::NAN)),
                (col, Setting::V2Threshold(f64::INFINITY)),
                (col, Setting::BloomFpp(0.0)),
                (col, Setting::BloomFpp(1.0)),
                (col, Setting::BloomFpp(-0.5)),
                (col, Setting::BloomFpp(f64::NAN)),
                (col, Setting::BloomProperties(Some(2.0), None)),
            ]);
        }
        cases.extend([
            (None, Setting::MaxRowGroupRowCount(Some(0))),
            (None, Setting::MaxRowGroupBytes(Some(0))),
            (None, Setting::ColumnIndexTruncateLength(Some(0))),
            (None, Setting::StatisticsTruncateLength(Some(0))),
        ]);

        for (col, setting) in cases {
            let ours = panic_message(|| {
                apply(
                    (WriterProperties::builder(), pq::WriterProperties::builder()),
                    col,
                    &setting,
                )
                .0
                .build()
            });
            // `apply` stops at our setter's panic, before parquet's
            let theirs = panic_message(|| {
                theirs_setter(pq::WriterProperties::builder(), col, &setting).build()
            });
            assert!(ours.is_some(), "{col:?} {setting:?} does not panic");
            assert_eq!(ours, theirs, "{col:?} {setting:?}");
        }
    }

    /// Applies `setting` to parquet's builder alone.
    fn theirs_setter(
        t: pq::WriterPropertiesBuilder,
        col: Option<usize>,
        setting: &Setting,
    ) -> pq::WriterPropertiesBuilder {
        match (col, setting.clone()) {
            (None, Setting::Encoding(v)) => t.set_encoding(pq_encoding(v)),
            (Some(i), Setting::Encoding(v)) => t.set_column_encoding(pq_path(i), pq_encoding(v)),
            (None, Setting::DataPageRowCountLimit(v)) => t.set_data_page_row_count_limit(v),
            (Some(i), Setting::DataPageRowCountLimit(v)) => {
                t.set_column_data_page_row_count_limit(pq_path(i), v)
            }
            (None, Setting::V2Threshold(v)) => t.set_data_page_v2_compression_ratio_threshold(v),
            (Some(i), Setting::V2Threshold(v)) => {
                t.set_column_data_page_v2_compression_ratio_threshold(pq_path(i), v)
            }
            (None, Setting::BloomFpp(v)) => t.set_bloom_filter_fpp(v),
            (Some(i), Setting::BloomFpp(v)) => t.set_column_bloom_filter_fpp(pq_path(i), v),
            (_, Setting::BloomProperties(Some(fpp), None)) => {
                let bloom = pq::BloomFilterProperties::builder().with_fpp(fpp).build();
                t.set_bloom_filter_properties(bloom)
            }
            (None, Setting::MaxRowGroupRowCount(v)) => t.set_max_row_group_row_count(v),
            (None, Setting::MaxRowGroupBytes(v)) => t.set_max_row_group_bytes(v),
            (None, Setting::ColumnIndexTruncateLength(v)) => t.set_column_index_truncate_length(v),
            (None, Setting::StatisticsTruncateLength(v)) => t.set_statistics_truncate_length(v),
            (col, setting) => panic!("no panic case: {col:?} {setting:?}"),
        }
    }

    #[test]
    fn interplay_matches_parquet() {
        use Setting::*;
        use par1_format::types::Encoding as Enc;

        let a = Some(0);
        let ab = Some(2);
        let cases: Vec<Vec<(Option<usize>, Setting)>> = vec![
            // A column's disabled filter falls back to the file-wide one
            vec![(None, BloomEnabled(true)), (a, BloomEnabled(false))],
            vec![(a, BloomEnabled(true)), (None, BloomEnabled(false))],
            // A column's filter does not inherit the file-wide fpp or NDV
            vec![
                (None, BloomFpp(0.01)),
                (None, BloomNdv(5)),
                (a, BloomFpp(0.2)),
            ],
            vec![(None, BloomNdv(5)), (a, BloomNdv(9))],
            // Unset NDVs follow the row group limit when built
            vec![
                (None, BloomEnabled(true)),
                (None, MaxRowGroupRowCount(Some(10))),
            ],
            vec![
                (None, BloomEnabled(true)),
                (None, MaxRowGroupRowCount(None)),
            ],
            vec![
                (a, BloomFpp(0.1)),
                (None, MaxRowGroupRowCount(Some(10))),
                RoundTrip.with(None),
                (None, MaxRowGroupRowCount(Some(20))),
            ],
            // An NDV set once stays set, even across disabling
            vec![
                (None, BloomNdv(5)),
                (None, BloomEnabled(false)),
                (None, BloomEnabled(true)),
                (None, MaxRowGroupRowCount(Some(10))),
            ],
            vec![
                (None, BloomProperties(Some(0.3), None)),
                (None, MaxRowGroupRowCount(Some(10))),
            ],
            vec![
                (ab, BloomProperties(None, None)),
                (None, MaxRowGroupRowCount(Some(7))),
            ],
            // Enabling an enabled filter keeps its sizes
            vec![(None, BloomFpp(0.3)), (None, BloomEnabled(true))],
            // Page statistics set explicitly keep the offset index
            vec![(None, OffsetIndexDisabled(true))],
            vec![
                (None, OffsetIndexDisabled(true)),
                (None, StatisticsEnabled(EnabledStatistics::Page)),
            ],
            vec![
                (None, OffsetIndexDisabled(true)),
                (ab, StatisticsEnabled(EnabledStatistics::Page)),
            ],
            vec![
                (None, OffsetIndexDisabled(true)),
                (None, StatisticsEnabled(EnabledStatistics::Chunk)),
                (a, StatisticsEnabled(EnabledStatistics::None)),
            ],
            vec![
                (None, OffsetIndexDisabled(true)),
                (a, StatisticsEnabled(EnabledStatistics::Page)),
                RoundTrip.with(None),
                (a, StatisticsEnabled(EnabledStatistics::Chunk)),
            ],
            // Encodings and the dictionary are independent settings
            vec![
                (None, Encoding(Enc::DELTA_BINARY_PACKED)),
                (a, DictionaryEnabled(false)),
            ],
            vec![(None, DictionaryEnabled(false)), (a, Encoding(Enc::PLAIN))],
            vec![(a, Encoding(Enc::RLE)), (None, Encoding(Enc::PLAIN))],
            // Truncation turned off and on again
            vec![
                (None, ColumnIndexTruncateLength(None)),
                (None, StatisticsTruncateLength(None)),
            ],
            vec![
                (None, StatisticsTruncateLength(None)),
                (None, StatisticsTruncateLength(Some(3))),
            ],
            // Row group limits
            vec![
                (None, MaxRowGroupRowCount(None)),
                (None, MaxRowGroupBytes(Some(100))),
            ],
            // `["a", "b"]` and `["a"]` are different columns
            vec![
                (ab, DataPageSizeLimit(7)),
                (a, DataPageSizeLimit(9)),
                (None, DataPageSizeLimit(11)),
            ],
        ];

        for (i, steps) in cases.iter().enumerate() {
            check(steps, &format!("case {i}: {steps:?}"));
        }

        let props = WriterProperties::builder()
            .set_bloom_filter_enabled(true)
            .set_column_bloom_filter_enabled(path(0), false)
            .set_max_row_group_row_count(Some(10))
            .build();
        assert_eq!(
            props.bloom_filter_properties(&path(0)).map(bloom_sizes),
            Some((0.05, 10))
        );
    }

    impl Setting {
        /// The step of this file-wide setting.
        fn with(self, col: Option<usize>) -> (Option<usize>, Setting) {
            (col, self)
        }
    }

    #[test]
    fn sweep_matches_parquet() {
        for seed in 0..3000 {
            let mut rng = StdRng::seed_from_u64(seed);
            let steps: Vec<_> = (0..rng.random_range(0..40))
                .map(|_| random_setting(&mut rng))
                .collect();
            check(&steps, &format!("seed {seed}: {steps:?}"));
        }
    }

    #[test]
    fn page_checksum_is_off_by_default_and_kept_by_the_builder() {
        assert_eq!(
            WriterProperties::default().page_checksum_enabled(),
            DEFAULT_PAGE_CHECKSUM_ENABLED
        );
        assert!(!WriterProperties::default().page_checksum_enabled());

        let props = WriterProperties::builder()
            .set_page_checksum_enabled(true)
            .build();
        assert!(props.page_checksum_enabled());
        let props = props.into_builder().set_coerce_types(true).build();
        assert!(props.page_checksum_enabled());
        let props = props
            .into_builder()
            .set_page_checksum_enabled(false)
            .build();
        assert!(!props.page_checksum_enabled());
    }

    #[test]
    fn shares_cheaply() {
        let props: WriterPropertiesPtr = Arc::new(
            WriterProperties::builder()
                .set_column_compression(path(0), Compression::SNAPPY)
                .build(),
        );
        let shared = WriterPropertiesPtr::clone(&props);
        assert_eq!(shared.compression(&path(0)), Compression::SNAPPY);
        assert!(!format!("{shared:?}").is_empty());
    }
}
