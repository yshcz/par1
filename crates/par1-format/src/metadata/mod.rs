//! The metadata of a Parquet file: file, row group and column chunk
//! metadata, the page index, and their Thrift encoders and decoders.
//!
//! # Wire layout
//!
//! Every Parquet file ends with a Thrift Compact Protocol `FileMetaData`
//! footer, its 4-byte little-endian length, and the 4-byte [`PARQUET_MAGIC`]
//! (`PAR1`):
//!
//! ```text
//! PAR1 | RowGroups (data & bloom filters) | Page Indexes | FileMetaData | len: u32 LE | PAR1
//! ```
//!
//! Metadata is encoded with [`crate::thrift`] across three top-level Thrift
//! structs:
//! - **`FileMetaData`** (in the footer): format version, flattened schema
//!   (`SchemaElement` list), row count, key-value metadata, `created_by`,
//!   column orders, and `RowGroup` entries. Each `RowGroup` holds one
//!   `ColumnChunk` per leaf column, carrying its `ColumnMetaData` (type,
//!   encodings, codec, byte offsets, statistics, size statistics) and optional
//!   file offsets/lengths to its page index structs.
//! - **`ColumnIndex`** (out-of-line, pointed to by `ColumnChunk`): per-page
//!   null flags, min/max values, boundary order, null/NaN counts, and level
//!   histograms for page-level pruning.
//! - **`OffsetIndex`** (out-of-line, pointed to by `ColumnChunk`): per-page
//!   file offset, compressed size, first row index, and optional unencoded
//!   byte array size for direct page seeking.
//!
//! # Design notes
//!
//! Three representation choices keep the native metadata compact:
//! - A column chunk does not hold its path, physical type, or descriptor (its
//!   position in the row group identifies its column, and the serializer takes
//!   both from the schema).
//! - Statistics keep min and max as PLAIN-encoded bytes ([`Statistics`]).
//! - The column index keeps the page minima and maxima of every physical type
//!   in one byte buffer each ([`ColumnIndex`]).
//!
//! The encoders ([`encode_file_metadata`], [`encode_column_index`],
//! [`encode_offset_index`]) append Thrift Compact Protocol bytes to a
//! `Vec<u8>`; the decoders ([`decode_footer`], [`decode_page_indexes`] and the
//! like) decode them back.

use std::sync::Arc;

use crate::errors::{ParquetError, Result};
use crate::schema::SchemaDescriptor;
use crate::statistics::Statistics;
use crate::types::{ColumnOrder, CompressionCodec, Encoding, EncodingMask, PageType};

mod decode;
mod encode;
mod page_index;
mod writer_version;

#[cfg(test)]
mod tests;

pub use decode::{
    FOOTER_TAIL_LEN, FileSummary, FooterLocation, MetadataOptions, column_index_range,
    decode_column_index, decode_file_metadata, decode_file_summary, decode_footer,
    decode_leaf_column_index, decode_offset_index, decode_page_indexes, locate_footer,
    offset_index_range,
};
pub use encode::{
    PARQUET_MAGIC, encode_column_index, encode_file_metadata, encode_footer, encode_offset_index,
    encode_statistics,
};
pub use page_index::{
    ColumnIndex, ColumnIndexBuilder, OffsetIndex, OffsetIndexBuilder, PageIndexes, PageLocation,
};
pub use writer_version::WriterVersion;

/// A key and an optional value of the file's key-value metadata.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KeyValue {
    key: String,
    value: Option<String>,
}

impl KeyValue {
    /// A pair of `key` and `value`.
    pub fn new<V: Into<Option<String>>>(key: String, value: V) -> Self {
        Self {
            key,
            value: value.into(),
        }
    }

    /// The key.
    #[inline]
    pub fn key(&self) -> &str {
        &self.key
    }

    /// The value, if any.
    #[inline]
    pub fn value(&self) -> Option<&str> {
        self.value.as_deref()
    }

    /// Sets the key.
    #[inline]
    pub fn set_key(&mut self, key: String) {
        self.key = key;
    }

    /// Sets the value.
    #[inline]
    pub fn set_value<V: Into<Option<String>>>(&mut self, value: V) {
        self.value = value.into();
    }

    /// Returns this entry with `value` replaced.
    #[inline]
    pub fn with_value<V: Into<Option<String>>>(mut self, value: V) -> Self {
        self.value = value.into();
        self
    }

    /// Consumes this entry and returns `(key, value)`.
    #[inline]
    pub fn into_parts(self) -> (String, Option<String>) {
        (self.key, self.value)
    }
}

/// A column that the rows of a row group are sorted by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SortingColumn {
    column_idx: i32,
    descending: bool,
    nulls_first: bool,
}

impl SortingColumn {
    /// A sorting column specification.
    #[inline]
    pub const fn new(column_idx: i32, descending: bool, nulls_first: bool) -> Self {
        Self {
            column_idx,
            descending,
            nulls_first,
        }
    }

    /// The index of the leaf column in the schema.
    #[inline]
    pub const fn column_idx(&self) -> i32 {
        self.column_idx
    }

    /// Whether the order is descending.
    #[inline]
    pub const fn descending(&self) -> bool {
        self.descending
    }

    /// Whether nulls sort before the other values.
    #[inline]
    pub const fn nulls_first(&self) -> bool {
        self.nulls_first
    }

    /// Sets the leaf column index.
    #[inline]
    pub fn set_column_idx(&mut self, column_idx: i32) {
        self.column_idx = column_idx;
    }

    /// Sets whether the order is descending.
    #[inline]
    pub fn set_descending(&mut self, descending: bool) {
        self.descending = descending;
    }

    /// Sets whether nulls sort before the other values.
    #[inline]
    pub fn set_nulls_first(&mut self, nulls_first: bool) {
        self.nulls_first = nulls_first;
    }
}

/// The number of pages of a column chunk with one page type and encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageEncodingStats {
    page_type: PageType,
    encoding: Encoding,
    count: i32,
}

impl PageEncodingStats {
    /// `count` pages of `page_type` with values in `encoding`.
    #[inline]
    pub const fn new(page_type: PageType, encoding: Encoding, count: i32) -> Self {
        Self {
            page_type,
            encoding,
            count,
        }
    }

    /// The page type.
    #[inline]
    pub const fn page_type(&self) -> PageType {
        self.page_type
    }

    /// The encoding of the values of the pages.
    #[inline]
    pub const fn encoding(&self) -> Encoding {
        self.encoding
    }

    /// The number of pages.
    #[inline]
    pub const fn count(&self) -> i32 {
        self.count
    }

    /// Sets the page type.
    #[inline]
    pub fn set_page_type(&mut self, page_type: PageType) {
        self.page_type = page_type;
    }

    /// Sets the encoding.
    #[inline]
    pub fn set_encoding(&mut self, encoding: Encoding) {
        self.encoding = encoding;
    }

    /// Sets the page count.
    #[inline]
    pub fn set_count(&mut self, count: i32) {
        self.count = count;
    }
}

/// A histogram of repetition or definition levels: entry `i` counts the
/// values at level `i`, up to the maximum level of the column.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct LevelHistogram {
    inner: Vec<i64>,
}

impl LevelHistogram {
    /// An empty histogram of levels `0..=max_level`, or `None` when
    /// `max_level` is 0: a column without levels has no histogram.
    pub fn try_new(max_level: i16) -> Option<Self> {
        (max_level > 0).then(|| Self {
            inner: vec![0; max_level as usize + 1],
        })
    }

    /// The counts, by level.
    #[inline]
    pub fn values(&self) -> &[i64] {
        &self.inner
    }

    /// Adds the counts of `other`. Errors, leaving `self` unchanged, if the
    /// histograms have different lengths.
    pub fn add(&mut self, other: &Self) -> Result<()> {
        if self.len() != other.len() {
            return Err(ParquetError::General(format!(
                "level histograms differ in length: {} != {}",
                self.len(),
                other.len()
            )));
        }
        for (dst, src) in self.inner.iter_mut().zip(&other.inner) {
            *dst += src;
        }
        Ok(())
    }

    /// The number of levels.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the histogram has no levels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

impl From<Vec<i64>> for LevelHistogram {
    fn from(inner: Vec<i64>) -> Self {
        Self { inner }
    }
}

impl From<LevelHistogram> for Vec<i64> {
    fn from(value: LevelHistogram) -> Self {
        value.inner
    }
}

/// The metadata of a column chunk (Thrift `ColumnChunk` with its
/// `ColumnMetaData`).
///
/// The chunk's position in its row group identifies the column; path and
/// physical type come from the schema when it is written. Use getters and
/// `set_*` / `with_*` methods to inspect or patch offsets and fields in place.
///
/// The page offsets (`data_page_offset`, `dictionary_page_offset`,
/// `index_page_offset`) are where the chunk's pages are;
/// [`Self::shift_page_offsets`] moves them. The bloom filter, column index
/// and offset index locations are file offsets set when those are written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnChunkMetaData {
    file_path: Option<String>,
    file_offset: i64,
    compression: CompressionCodec,
    encodings: EncodingMask,
    num_values: i64,
    total_uncompressed_size: i64,
    total_compressed_size: i64,
    data_page_offset: i64,
    index_page_offset: Option<i64>,
    dictionary_page_offset: Option<i64>,
    statistics: Option<Statistics>,
    encoding_stats: Option<Vec<PageEncodingStats>>,
    bloom_filter_offset: Option<i64>,
    bloom_filter_length: Option<i32>,
    unencoded_byte_array_data_bytes: Option<i64>,
    repetition_level_histogram: Option<LevelHistogram>,
    definition_level_histogram: Option<LevelHistogram>,
    offset_index_offset: Option<i64>,
    offset_index_length: Option<i32>,
    column_index_offset: Option<i64>,
    column_index_length: Option<i32>,
}

impl Default for ColumnChunkMetaData {
    /// The metadata of an uncompressed chunk without pages.
    #[inline]
    fn default() -> Self {
        Self {
            file_path: None,
            file_offset: 0,
            compression: CompressionCodec::UNCOMPRESSED,
            encodings: EncodingMask::default(),
            num_values: 0,
            total_uncompressed_size: 0,
            total_compressed_size: 0,
            data_page_offset: 0,
            index_page_offset: None,
            dictionary_page_offset: None,
            statistics: None,
            encoding_stats: None,
            bloom_filter_offset: None,
            bloom_filter_length: None,
            unencoded_byte_array_data_bytes: None,
            repetition_level_histogram: None,
            definition_level_histogram: None,
            offset_index_offset: None,
            offset_index_length: None,
            column_index_offset: None,
            column_index_length: None,
        }
    }
}

impl ColumnChunkMetaData {
    /// The metadata of an uncompressed chunk without pages.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// The file that holds the chunk, relative to this one; `None` for this
    /// file. Field 1 of `ColumnChunk`.
    #[inline]
    pub fn file_path(&self) -> Option<&str> {
        self.file_path.as_deref()
    }

    /// Deprecated; writers set 0. Field 2 of `ColumnChunk`.
    #[inline]
    pub const fn file_offset(&self) -> i64 {
        self.file_offset
    }

    /// The compression codec of the pages.
    #[inline]
    pub const fn compression(&self) -> CompressionCodec {
        self.compression
    }

    /// The bitmask of encodings of the pages, levels included.
    #[inline]
    pub const fn encodings_mask(&self) -> EncodingMask {
        self.encodings
    }

    /// The number of values, nulls included.
    #[inline]
    pub const fn num_values(&self) -> i64 {
        self.num_values
    }

    /// The size of the pages, headers included, before compression.
    #[inline]
    pub const fn total_uncompressed_size(&self) -> i64 {
        self.total_uncompressed_size
    }

    /// The size of the pages, headers included, as written.
    #[inline]
    pub const fn total_compressed_size(&self) -> i64 {
        self.total_compressed_size
    }

    /// The offset of the first data page.
    #[inline]
    pub const fn data_page_offset(&self) -> i64 {
        self.data_page_offset
    }

    /// The offset of the index page, if any.
    #[inline]
    pub const fn index_page_offset(&self) -> Option<i64> {
        self.index_page_offset
    }

    /// The offset of the dictionary page, if any.
    #[inline]
    pub const fn dictionary_page_offset(&self) -> Option<i64> {
        self.dictionary_page_offset
    }

    /// The statistics of the chunk.
    #[inline]
    pub fn statistics(&self) -> Option<&Statistics> {
        self.statistics.as_ref()
    }

    /// The number of pages of each page type and encoding.
    #[inline]
    pub fn encoding_stats(&self) -> Option<&[PageEncodingStats]> {
        self.encoding_stats.as_deref()
    }

    /// The file offset of the bloom filter.
    #[inline]
    pub const fn bloom_filter_offset(&self) -> Option<i64> {
        self.bloom_filter_offset
    }

    /// The length of the bloom filter, header included.
    #[inline]
    pub const fn bloom_filter_length(&self) -> Option<i32> {
        self.bloom_filter_length
    }

    /// The total length of the `BYTE_ARRAY` values, without their length
    /// prefixes (`SizeStatistics`).
    #[inline]
    pub const fn unencoded_byte_array_data_bytes(&self) -> Option<i64> {
        self.unencoded_byte_array_data_bytes
    }

    /// The repetition level histogram (`SizeStatistics`).
    #[inline]
    pub fn repetition_level_histogram(&self) -> Option<&LevelHistogram> {
        self.repetition_level_histogram.as_ref()
    }

    /// The definition level histogram (`SizeStatistics`).
    #[inline]
    pub fn definition_level_histogram(&self) -> Option<&LevelHistogram> {
        self.definition_level_histogram.as_ref()
    }

    /// The file offset of the offset index.
    #[inline]
    pub const fn offset_index_offset(&self) -> Option<i64> {
        self.offset_index_offset
    }

    /// The length of the offset index.
    #[inline]
    pub const fn offset_index_length(&self) -> Option<i32> {
        self.offset_index_length
    }

    /// The file offset of the column index.
    #[inline]
    pub const fn column_index_offset(&self) -> Option<i64> {
        self.column_index_offset
    }

    /// The length of the column index.
    #[inline]
    pub const fn column_index_length(&self) -> Option<i32> {
        self.column_index_length
    }

    /// Sets `file_path`.
    #[inline]
    pub fn set_file_path(&mut self, path: Option<String>) {
        self.file_path = path;
    }

    /// Sets `file_offset`.
    #[inline]
    pub fn set_file_offset(&mut self, offset: i64) {
        self.file_offset = offset;
    }

    /// Sets `compression`.
    #[inline]
    pub fn set_compression(&mut self, codec: CompressionCodec) {
        self.compression = codec;
    }

    /// Sets the `encodings` bitmask.
    #[inline]
    pub fn set_encodings(&mut self, mask: EncodingMask) {
        self.encodings = mask;
    }

    /// Sets `num_values`.
    #[inline]
    pub fn set_num_values(&mut self, n: i64) {
        self.num_values = n;
    }

    /// Sets `total_uncompressed_size`.
    #[inline]
    pub fn set_total_uncompressed_size(&mut self, size: i64) {
        self.total_uncompressed_size = size;
    }

    /// Sets `total_compressed_size`.
    #[inline]
    pub fn set_total_compressed_size(&mut self, size: i64) {
        self.total_compressed_size = size;
    }

    /// Sets `data_page_offset`.
    #[inline]
    pub fn set_data_page_offset(&mut self, offset: i64) {
        self.data_page_offset = offset;
    }

    /// Sets `index_page_offset`.
    #[inline]
    pub fn set_index_page_offset(&mut self, offset: Option<i64>) {
        self.index_page_offset = offset;
    }

    /// Sets `dictionary_page_offset`.
    #[inline]
    pub fn set_dictionary_page_offset(&mut self, offset: Option<i64>) {
        self.dictionary_page_offset = offset;
    }

    /// Sets `statistics`.
    #[inline]
    pub fn set_statistics(&mut self, stats: Option<Statistics>) {
        self.statistics = stats;
    }

    /// Sets `encoding_stats`.
    #[inline]
    pub fn set_encoding_stats(&mut self, stats: Option<Vec<PageEncodingStats>>) {
        self.encoding_stats = stats;
    }

    /// Sets `bloom_filter_offset`.
    #[inline]
    pub fn set_bloom_filter_offset(&mut self, offset: Option<i64>) {
        self.bloom_filter_offset = offset;
    }

    /// Sets `bloom_filter_length`.
    #[inline]
    pub fn set_bloom_filter_length(&mut self, len: Option<i32>) {
        self.bloom_filter_length = len;
    }

    /// Sets `unencoded_byte_array_data_bytes`.
    #[inline]
    pub fn set_unencoded_byte_array_data_bytes(&mut self, bytes: Option<i64>) {
        self.unencoded_byte_array_data_bytes = bytes;
    }

    /// Sets `repetition_level_histogram`.
    #[inline]
    pub fn set_repetition_level_histogram(&mut self, hist: Option<LevelHistogram>) {
        self.repetition_level_histogram = hist;
    }

    /// Sets `definition_level_histogram`.
    #[inline]
    pub fn set_definition_level_histogram(&mut self, hist: Option<LevelHistogram>) {
        self.definition_level_histogram = hist;
    }

    /// Sets `offset_index_offset`.
    #[inline]
    pub fn set_offset_index_offset(&mut self, offset: Option<i64>) {
        self.offset_index_offset = offset;
    }

    /// Sets `offset_index_length`.
    #[inline]
    pub fn set_offset_index_length(&mut self, len: Option<i32>) {
        self.offset_index_length = len;
    }

    /// Sets `column_index_offset`.
    #[inline]
    pub fn set_column_index_offset(&mut self, offset: Option<i64>) {
        self.column_index_offset = offset;
    }

    /// Sets `column_index_length`.
    #[inline]
    pub fn set_column_index_length(&mut self, len: Option<i32>) {
        self.column_index_length = len;
    }

    /// Returns this metadata with `file_path` set.
    #[inline]
    pub fn with_file_path(mut self, path: Option<String>) -> Self {
        self.file_path = path;
        self
    }

    /// Returns this metadata with `file_offset` set.
    #[inline]
    pub fn with_file_offset(mut self, offset: i64) -> Self {
        self.file_offset = offset;
        self
    }

    /// Returns this metadata with `compression` set.
    #[inline]
    pub fn with_compression(mut self, codec: CompressionCodec) -> Self {
        self.compression = codec;
        self
    }

    /// Returns this metadata with `encodings` set.
    #[inline]
    pub fn with_encodings(mut self, mask: EncodingMask) -> Self {
        self.encodings = mask;
        self
    }

    /// Returns this metadata with `num_values` set.
    #[inline]
    pub fn with_num_values(mut self, n: i64) -> Self {
        self.num_values = n;
        self
    }

    /// Returns this metadata with `total_uncompressed_size` set.
    #[inline]
    pub fn with_total_uncompressed_size(mut self, size: i64) -> Self {
        self.total_uncompressed_size = size;
        self
    }

    /// Returns this metadata with `total_compressed_size` set.
    #[inline]
    pub fn with_total_compressed_size(mut self, size: i64) -> Self {
        self.total_compressed_size = size;
        self
    }

    /// Returns this metadata with `data_page_offset` set.
    #[inline]
    pub fn with_data_page_offset(mut self, offset: i64) -> Self {
        self.data_page_offset = offset;
        self
    }

    /// Returns this metadata with `index_page_offset` set.
    #[inline]
    pub fn with_index_page_offset(mut self, offset: Option<i64>) -> Self {
        self.index_page_offset = offset;
        self
    }

    /// Returns this metadata with `dictionary_page_offset` set.
    #[inline]
    pub fn with_dictionary_page_offset(mut self, offset: Option<i64>) -> Self {
        self.dictionary_page_offset = offset;
        self
    }

    /// Returns this metadata with `statistics` set.
    #[inline]
    pub fn with_statistics(mut self, stats: Option<Statistics>) -> Self {
        self.statistics = stats;
        self
    }

    /// Returns this metadata with `encoding_stats` set.
    #[inline]
    pub fn with_encoding_stats(mut self, stats: Option<Vec<PageEncodingStats>>) -> Self {
        self.encoding_stats = stats;
        self
    }

    /// Returns this metadata with `bloom_filter_offset` set.
    #[inline]
    pub fn with_bloom_filter_offset(mut self, offset: Option<i64>) -> Self {
        self.bloom_filter_offset = offset;
        self
    }

    /// Returns this metadata with `bloom_filter_length` set.
    #[inline]
    pub fn with_bloom_filter_length(mut self, len: Option<i32>) -> Self {
        self.bloom_filter_length = len;
        self
    }

    /// Returns this metadata with `unencoded_byte_array_data_bytes` set.
    #[inline]
    pub fn with_unencoded_byte_array_data_bytes(mut self, bytes: Option<i64>) -> Self {
        self.unencoded_byte_array_data_bytes = bytes;
        self
    }

    /// Returns this metadata with `repetition_level_histogram` set.
    #[inline]
    pub fn with_repetition_level_histogram(mut self, hist: Option<LevelHistogram>) -> Self {
        self.repetition_level_histogram = hist;
        self
    }

    /// Returns this metadata with `definition_level_histogram` set.
    #[inline]
    pub fn with_definition_level_histogram(mut self, hist: Option<LevelHistogram>) -> Self {
        self.definition_level_histogram = hist;
        self
    }

    /// Returns this metadata with `offset_index_offset` set.
    #[inline]
    pub fn with_offset_index_offset(mut self, offset: Option<i64>) -> Self {
        self.offset_index_offset = offset;
        self
    }

    /// Returns this metadata with `offset_index_length` set.
    #[inline]
    pub fn with_offset_index_length(mut self, len: Option<i32>) -> Self {
        self.offset_index_length = len;
        self
    }

    /// Returns this metadata with `column_index_offset` set.
    #[inline]
    pub fn with_column_index_offset(mut self, offset: Option<i64>) -> Self {
        self.column_index_offset = offset;
        self
    }

    /// Returns this metadata with `column_index_length` set.
    #[inline]
    pub fn with_column_index_length(mut self, len: Option<i32>) -> Self {
        self.column_index_length = len;
        self
    }

    /// The offset of the first page: the dictionary page if there is one,
    /// else the first data page.
    #[inline]
    pub fn start_offset(&self) -> i64 {
        self.dictionary_page_offset.unwrap_or(self.data_page_offset)
    }

    /// Adds `shift` to the page offsets (data, dictionary and index page),
    /// such as to rebase them from a chunk buffer to the file. Errors,
    /// leaving them unchanged, if an offset would overflow.
    pub fn shift_page_offsets(&mut self, shift: i64) -> Result<()> {
        let add = |v: i64| {
            v.checked_add(shift).ok_or_else(|| {
                ParquetError::General(format!("page offset {v} + {shift} overflows"))
            })
        };
        let data = add(self.data_page_offset)?;
        let dictionary = self.dictionary_page_offset.map(add).transpose()?;
        let index = self.index_page_offset.map(add).transpose()?;
        self.data_page_offset = data;
        self.dictionary_page_offset = dictionary;
        self.index_page_offset = index;
        Ok(())
    }

    /// The encodings of the pages, in the order of their codes.
    pub fn encodings(&self) -> impl Iterator<Item = Encoding> + use<> {
        self.encodings.encodings()
    }
}

/// The metadata of a row group (Thrift `RowGroup`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RowGroupMetaData {
    columns: Vec<ColumnChunkMetaData>,
    total_byte_size: i64,
    num_rows: i64,
    sorting_columns: Option<Vec<SortingColumn>>,
    file_offset: Option<i64>,
    ordinal: Option<i16>,
}

impl RowGroupMetaData {
    /// Creates an empty row group reserving storage for `columns` chunks.
    pub fn with_capacity(columns: usize) -> Self {
        Self {
            columns: Vec::with_capacity(columns),
            ..Self::default()
        }
    }

    /// Builds a row group from an iterator of owned column chunks.
    pub fn from_columns(columns: impl IntoIterator<Item = ColumnChunkMetaData>) -> Self {
        Self {
            columns: columns.into_iter().collect(),
            ..Self::default()
        }
    }

    /// Number of column chunks in this row group.
    #[inline]
    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// Returns column chunk `index`, panicking if out of bounds.
    #[inline]
    pub fn column(&self, index: usize) -> &ColumnChunkMetaData {
        &self.columns[index]
    }

    /// Returns column chunk `index`, or `None` if out of bounds.
    #[inline]
    pub fn get_column(&self, index: usize) -> Option<&ColumnChunkMetaData> {
        self.columns.get(index)
    }

    /// Iterates over column chunks in schema leaf order.
    #[inline]
    pub fn columns(&self) -> std::slice::Iter<'_, ColumnChunkMetaData> {
        self.columns.iter()
    }

    /// Returns a mutable reference to column chunk `index`, panicking if out
    /// of bounds.
    #[inline]
    pub fn column_mut(&mut self, index: usize) -> &mut ColumnChunkMetaData {
        &mut self.columns[index]
    }

    /// Replaces all column chunks in this row group.
    pub fn set_columns(&mut self, columns: impl IntoIterator<Item = ColumnChunkMetaData>) {
        self.columns = columns.into_iter().collect();
    }

    /// Appends one owned column chunk.
    pub fn push_column(&mut self, chunk: ColumnChunkMetaData) {
        self.columns.push(chunk);
    }

    /// Total uncompressed size of the row group, in bytes.
    #[inline]
    pub fn total_byte_size(&self) -> i64 {
        self.total_byte_size
    }

    /// Sets the total uncompressed size of the row group, in bytes.
    #[inline]
    pub fn set_total_byte_size(&mut self, bytes: i64) {
        self.total_byte_size = bytes;
    }

    /// Returns this row group with `total_byte_size` set.
    #[inline]
    pub fn with_total_byte_size(mut self, bytes: i64) -> Self {
        self.total_byte_size = bytes;
        self
    }

    /// Number of rows in the row group.
    #[inline]
    pub fn num_rows(&self) -> i64 {
        self.num_rows
    }

    /// Sets the number of rows in the row group.
    #[inline]
    pub fn set_num_rows(&mut self, num_rows: i64) {
        self.num_rows = num_rows;
    }

    /// Returns this row group with `num_rows` set.
    #[inline]
    pub fn with_num_rows(mut self, num_rows: i64) -> Self {
        self.num_rows = num_rows;
        self
    }

    /// Optional sort order of rows within the row group.
    #[inline]
    pub fn sorting_columns(&self) -> Option<&[SortingColumn]> {
        self.sorting_columns.as_deref()
    }

    /// Sets the sort order of rows within the row group.
    #[inline]
    pub fn set_sorting_columns(&mut self, sorting: Option<Vec<SortingColumn>>) {
        self.sorting_columns = sorting;
    }

    /// Returns this row group with `sorting_columns` set.
    #[inline]
    pub fn with_sorting_columns(mut self, sorting: Option<Vec<SortingColumn>>) -> Self {
        self.sorting_columns = sorting;
        self
    }

    /// File offset of the beginning of the row group, if recorded.
    #[inline]
    pub fn file_offset(&self) -> Option<i64> {
        self.file_offset
    }

    /// Sets the file offset of the row group.
    #[inline]
    pub fn set_file_offset(&mut self, offset: Option<i64>) {
        self.file_offset = offset;
    }

    /// Returns this row group with `file_offset` set.
    #[inline]
    pub fn with_file_offset(mut self, offset: Option<i64>) -> Self {
        self.file_offset = offset;
        self
    }

    /// Zero-based ordinal of this row group in the file, if recorded.
    #[inline]
    pub fn ordinal(&self) -> Option<i16> {
        self.ordinal
    }

    /// Sets the zero-based ordinal of this row group in the file.
    #[inline]
    pub fn set_ordinal(&mut self, ordinal: Option<i16>) {
        self.ordinal = ordinal;
    }

    /// Returns this row group with `ordinal` set.
    #[inline]
    pub fn with_ordinal(mut self, ordinal: Option<i16>) -> Self {
        self.ordinal = ordinal;
        self
    }

    /// Clears [`ColumnChunkMetaData::statistics`] on every chunk.
    pub fn clear_statistics(&mut self) {
        for c in &mut self.columns {
            c.statistics = None;
        }
    }

    /// Clears [`ColumnChunkMetaData::encoding_stats`] on every chunk.
    pub fn clear_encoding_stats(&mut self) {
        for c in &mut self.columns {
            c.encoding_stats = None;
        }
    }

    /// Clears `SizeStatistics` fields on every chunk.
    pub fn clear_size_statistics(&mut self) {
        for c in &mut self.columns {
            c.unencoded_byte_array_data_bytes = None;
            c.repetition_level_histogram = None;
            c.definition_level_histogram = None;
        }
    }

    /// Clears page index locations (and bloom filter locations when
    /// `include_bloom_filters` is `true`) on every chunk.
    pub fn clear_tail_locations(&mut self, include_bloom_filters: bool) {
        for c in &mut self.columns {
            c.column_index_offset = None;
            c.column_index_length = None;
            c.offset_index_offset = None;
            c.offset_index_length = None;
            if include_bloom_filters {
                c.bloom_filter_offset = None;
                c.bloom_filter_length = None;
            }
        }
    }

    /// Approximate heap bytes occupied by this row group's column chunks.
    pub fn chunks_heap_size(&self) -> usize {
        self.columns
            .iter()
            .map(|c| {
                size_of::<ColumnChunkMetaData>()
                    + c.file_path.as_ref().map_or(0, String::len)
                    + c.encoding_stats.as_deref().map_or(0, size_of_val)
                    + c.repetition_level_histogram
                        .as_ref()
                        .map_or(0, |h| size_of_val(h.values()))
                    + c.definition_level_histogram
                        .as_ref()
                        .map_or(0, |h| size_of_val(h.values()))
                    + c.statistics.as_ref().map_or(0, |s| {
                        let min = s.min_bytes().map_or(0, <[u8]>::len);
                        let max = s.max_bytes().map_or(0, <[u8]>::len);
                        let inline = crate::statistics::INLINE_LEN;
                        (if min > inline { min } else { 0 }) + (if max > inline { max } else { 0 })
                    })
            })
            .sum()
    }

    /// Sum of [`ColumnChunkMetaData::total_compressed_size`] over all chunks.
    pub fn compressed_size(&self) -> i64 {
        self.columns.iter().map(|c| c.total_compressed_size).sum()
    }
}

/// The file-level fields of the footer (Thrift `FileMetaData` without its
/// row groups).
#[derive(Debug, Clone, PartialEq)]
pub struct FileMetaData {
    version: i32,
    num_rows: i64,
    created_by: Option<String>,
    key_value_metadata: Option<Vec<KeyValue>>,
    schema_descr: Arc<SchemaDescriptor>,
    column_orders: Option<Vec<ColumnOrder>>,
}

impl FileMetaData {
    /// File metadata of these fields.
    pub fn new(
        version: i32,
        num_rows: i64,
        created_by: Option<String>,
        key_value_metadata: Option<Vec<KeyValue>>,
        schema_descr: Arc<SchemaDescriptor>,
        column_orders: Option<Vec<ColumnOrder>>,
    ) -> Self {
        Self {
            version,
            num_rows,
            created_by,
            key_value_metadata,
            schema_descr,
            column_orders,
        }
    }

    /// The format version: 1 or 2.
    #[inline]
    pub const fn version(&self) -> i32 {
        self.version
    }

    /// The number of rows of the file.
    #[inline]
    pub const fn num_rows(&self) -> i64 {
        self.num_rows
    }

    /// The application that wrote the file.
    #[inline]
    pub fn created_by(&self) -> Option<&str> {
        self.created_by.as_deref()
    }

    /// The key-value metadata; `Some` of an empty slice is written as an empty
    /// list.
    #[inline]
    pub fn key_value_metadata(&self) -> Option<&[KeyValue]> {
        self.key_value_metadata.as_deref()
    }

    /// The schema.
    #[inline]
    pub fn schema_descr(&self) -> &SchemaDescriptor {
        &self.schema_descr
    }

    /// The shared handle to the schema.
    #[inline]
    pub fn schema_descr_ptr(&self) -> &Arc<SchemaDescriptor> {
        &self.schema_descr
    }

    /// One column order per leaf column. [`ColumnOrder::_Unknown`] cannot be
    /// written.
    #[inline]
    pub fn column_orders(&self) -> Option<&[ColumnOrder]> {
        self.column_orders.as_deref()
    }

    /// Sets the format version.
    #[inline]
    pub fn set_version(&mut self, version: i32) {
        self.version = version;
    }

    /// Sets the number of rows of the file.
    #[inline]
    pub fn set_num_rows(&mut self, num_rows: i64) {
        self.num_rows = num_rows;
    }

    /// Sets `created_by`.
    #[inline]
    pub fn set_created_by(&mut self, created_by: Option<String>) {
        self.created_by = created_by;
    }

    /// Sets `key_value_metadata`.
    #[inline]
    pub fn set_key_value_metadata(&mut self, key_value_metadata: Option<Vec<KeyValue>>) {
        self.key_value_metadata = key_value_metadata;
    }

    /// Sets `schema_descr`.
    #[inline]
    pub fn set_schema_descr(&mut self, schema_descr: Arc<SchemaDescriptor>) {
        self.schema_descr = schema_descr;
    }

    /// Sets `column_orders`.
    #[inline]
    pub fn set_column_orders(&mut self, column_orders: Option<Vec<ColumnOrder>>) {
        self.column_orders = column_orders;
    }

    /// Returns this metadata with `version` set.
    #[inline]
    pub fn with_version(mut self, version: i32) -> Self {
        self.version = version;
        self
    }

    /// Returns this metadata with `num_rows` set.
    #[inline]
    pub fn with_num_rows(mut self, num_rows: i64) -> Self {
        self.num_rows = num_rows;
        self
    }

    /// Returns this metadata with `created_by` set.
    #[inline]
    pub fn with_created_by(mut self, created_by: Option<String>) -> Self {
        self.created_by = created_by;
        self
    }

    /// Returns this metadata with `key_value_metadata` set.
    #[inline]
    pub fn with_key_value_metadata(mut self, key_value_metadata: Option<Vec<KeyValue>>) -> Self {
        self.key_value_metadata = key_value_metadata;
        self
    }

    /// Returns this metadata with `column_orders` set.
    #[inline]
    pub fn with_column_orders(mut self, column_orders: Option<Vec<ColumnOrder>>) -> Self {
        self.column_orders = column_orders;
        self
    }

    /// The default column orders for `schema`: one per leaf, from
    /// [`ColumnOrder::column_order_for_type`].
    pub fn column_orders_for(schema: &SchemaDescriptor) -> Vec<ColumnOrder> {
        schema
            .columns()
            .iter()
            .map(|c| {
                ColumnOrder::column_order_for_type(
                    c.logical_type(),
                    c.converted_type(),
                    c.physical_type(),
                )
            })
            .collect()
    }

    /// The column order of leaf `i`, or `None` when the file has no column
    /// orders (the order of `min_value` and `max_value` is then undefined).
    pub fn column_order(&self, i: usize) -> Option<ColumnOrder> {
        self.column_orders.as_deref()?.get(i).copied()
    }

    /// The writer [`Self::created_by`] names (see [`WriterVersion::of`]).
    pub fn writer_version(&self) -> WriterVersion {
        WriterVersion::of(self.created_by.as_deref())
    }
}

/// The metadata of a whole file: the footer and, if read or written, the
/// page index. Cloning shares the row groups and the page index.
#[derive(Debug, Clone)]
pub struct ParquetMetaData {
    file_metadata: FileMetaData,
    row_groups: Arc<[RowGroupMetaData]>,
    column_index: Option<Arc<PageIndexes<ColumnIndex>>>,
    offset_index: Option<Arc<PageIndexes<OffsetIndex>>>,
}

impl ParquetMetaData {
    /// The metadata of `file_metadata` and `row_groups`, without a page
    /// index.
    pub fn new(file_metadata: FileMetaData, row_groups: Arc<[RowGroupMetaData]>) -> Self {
        Self {
            file_metadata,
            row_groups,
            column_index: None,
            offset_index: None,
        }
    }

    /// The file-level fields.
    #[inline]
    pub fn file_metadata(&self) -> &FileMetaData {
        &self.file_metadata
    }

    /// Mutable access to the file-level fields.
    #[inline]
    pub fn file_metadata_mut(&mut self) -> &mut FileMetaData {
        &mut self.file_metadata
    }

    /// Sets the file-level fields.
    #[inline]
    pub fn set_file_metadata(&mut self, file_metadata: FileMetaData) {
        self.file_metadata = file_metadata;
    }

    /// The row groups.
    #[inline]
    pub fn row_groups(&self) -> &[RowGroupMetaData] {
        &self.row_groups
    }

    /// The shared handle to the row groups.
    #[inline]
    pub fn row_groups_ptr(&self) -> &Arc<[RowGroupMetaData]> {
        &self.row_groups
    }

    /// Replaces the row groups.
    #[inline]
    pub fn set_row_groups(&mut self, row_groups: Arc<[RowGroupMetaData]>) {
        self.row_groups = row_groups;
    }

    /// The column indexes of the file, if loaded.
    #[inline]
    pub fn column_indexes(&self) -> Option<&PageIndexes<ColumnIndex>> {
        self.column_index.as_deref()
    }

    /// The shared handle to the column indexes, if loaded.
    #[inline]
    pub fn column_indexes_ptr(&self) -> Option<&Arc<PageIndexes<ColumnIndex>>> {
        self.column_index.as_ref()
    }

    /// Sets the column indexes.
    #[inline]
    pub fn set_column_indexes(&mut self, column_index: Option<Arc<PageIndexes<ColumnIndex>>>) {
        self.column_index = column_index;
    }

    /// Returns this metadata with `column_index` set.
    #[inline]
    pub fn with_column_indexes(
        mut self,
        column_index: Option<Arc<PageIndexes<ColumnIndex>>>,
    ) -> Self {
        self.column_index = column_index;
        self
    }

    /// The offset indexes of the file, if loaded.
    #[inline]
    pub fn offset_indexes(&self) -> Option<&PageIndexes<OffsetIndex>> {
        self.offset_index.as_deref()
    }

    /// The shared handle to the offset indexes, if loaded.
    #[inline]
    pub fn offset_indexes_ptr(&self) -> Option<&Arc<PageIndexes<OffsetIndex>>> {
        self.offset_index.as_ref()
    }

    /// Sets the offset indexes.
    #[inline]
    pub fn set_offset_indexes(&mut self, offset_index: Option<Arc<PageIndexes<OffsetIndex>>>) {
        self.offset_index = offset_index;
    }

    /// Returns this metadata with `offset_index` set.
    #[inline]
    pub fn with_offset_indexes(
        mut self,
        offset_index: Option<Arc<PageIndexes<OffsetIndex>>>,
    ) -> Self {
        self.offset_index = offset_index;
        self
    }

    /// The number of row groups.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        self.row_groups.len()
    }

    /// Row group `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.num_row_groups()`.
    #[inline]
    pub fn row_group(&self, i: usize) -> &RowGroupMetaData {
        &self.row_groups[i]
    }

    /// The column index of `(row_group, column)`, if loaded and present.
    #[inline]
    pub fn column_index(&self, row_group: usize, column: usize) -> Option<&ColumnIndex> {
        self.column_index.as_deref()?.get(row_group, column)
    }

    /// The offset index of `(row_group, column)`, if loaded and present.
    #[inline]
    pub fn offset_index(&self, row_group: usize, column: usize) -> Option<&OffsetIndex> {
        self.offset_index.as_deref()?.get(row_group, column)
    }
}
