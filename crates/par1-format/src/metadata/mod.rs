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
    /// The key.
    pub key: String,
    /// The value, if any.
    pub value: Option<String>,
}

impl KeyValue {
    /// A pair of `key` and `value`.
    pub fn new<V: Into<Option<String>>>(key: String, value: V) -> Self {
        Self {
            key,
            value: value.into(),
        }
    }
}

/// A column that the rows of a row group are sorted by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SortingColumn {
    /// The index of the leaf column in the schema.
    pub column_idx: i32,
    /// Whether the order is descending.
    pub descending: bool,
    /// Whether nulls sort before the other values.
    pub nulls_first: bool,
}

/// The number of pages of a column chunk with one page type and encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct PageEncodingStats {
    /// The page type.
    pub page_type: PageType,
    /// The encoding of the values of the pages.
    pub encoding: Encoding,
    /// The number of pages.
    pub count: i32,
}

impl PageEncodingStats {
    /// `count` pages of `page_type` with values in `encoding`.
    pub fn new(page_type: PageType, encoding: Encoding, count: i32) -> Self {
        Self {
            page_type,
            encoding,
            count,
        }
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
/// physical type come from the schema when it is written. Every field is
/// public so that offsets can be patched in place.
///
/// The page offsets (`data_page_offset`, `dictionary_page_offset`,
/// `index_page_offset`) are where the chunk's pages are;
/// [`Self::shift_page_offsets`] moves them. The bloom filter, column index
/// and offset index locations are file offsets set when those are written.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ColumnChunkMetaData {
    /// The file that holds the chunk, relative to this one; `None` for this
    /// file. Field 1 of `ColumnChunk`.
    pub file_path: Option<String>,
    /// Deprecated; writers set 0. Field 2 of `ColumnChunk`.
    pub file_offset: i64,
    /// The compression codec of the pages.
    pub compression: CompressionCodec,
    /// The encodings of the pages, levels included.
    pub encodings: EncodingMask,
    /// The number of values, nulls included.
    pub num_values: i64,
    /// The size of the pages, headers included, before compression.
    pub total_uncompressed_size: i64,
    /// The size of the pages, headers included, as written.
    pub total_compressed_size: i64,
    /// The offset of the first data page.
    pub data_page_offset: i64,
    /// The offset of the index page, if any.
    pub index_page_offset: Option<i64>,
    /// The offset of the dictionary page, if any.
    pub dictionary_page_offset: Option<i64>,
    /// The statistics of the chunk.
    pub statistics: Option<Statistics>,
    /// The number of pages of each page type and encoding.
    pub encoding_stats: Option<Vec<PageEncodingStats>>,
    /// The file offset of the bloom filter.
    pub bloom_filter_offset: Option<i64>,
    /// The length of the bloom filter, header included.
    pub bloom_filter_length: Option<i32>,
    /// The total length of the `BYTE_ARRAY` values, without their length
    /// prefixes (`SizeStatistics`).
    pub unencoded_byte_array_data_bytes: Option<i64>,
    /// The repetition level histogram (`SizeStatistics`).
    pub repetition_level_histogram: Option<LevelHistogram>,
    /// The definition level histogram (`SizeStatistics`).
    pub definition_level_histogram: Option<LevelHistogram>,
    /// The file offset of the offset index.
    pub offset_index_offset: Option<i64>,
    /// The length of the offset index.
    pub offset_index_length: Option<i32>,
    /// The file offset of the column index.
    pub column_index_offset: Option<i64>,
    /// The length of the column index.
    pub column_index_length: Option<i32>,
}

impl Default for ColumnChunkMetaData {
    /// The metadata of an uncompressed chunk without pages.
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
///
/// `total_compressed_size` is not stored: it is the sum over the columns,
/// [`Self::compressed_size`], and always written.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct RowGroupMetaData {
    /// One chunk per leaf column, in schema order.
    pub columns: Vec<ColumnChunkMetaData>,
    /// The total uncompressed size of the chunks.
    pub total_byte_size: i64,
    /// The number of rows.
    pub num_rows: i64,
    /// The columns the rows are sorted by.
    pub sorting_columns: Option<Vec<SortingColumn>>,
    /// The offset of the first page of the row group.
    pub file_offset: Option<i64>,
    /// The position of the row group in the file. Written only when the
    /// number of row groups of the file fits an `i16`.
    pub ordinal: Option<i16>,
}

impl RowGroupMetaData {
    /// The number of column chunks.
    #[inline]
    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// The chunk of column `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.num_columns()`.
    #[inline]
    pub fn column(&self, i: usize) -> &ColumnChunkMetaData {
        &self.columns[i]
    }

    /// The sum of the chunks' compressed sizes, `total_compressed_size`.
    pub fn compressed_size(&self) -> i64 {
        self.columns
            .iter()
            .fold(0i64, |sum, c| sum.wrapping_add(c.total_compressed_size))
    }
}

/// The file-level fields of the footer (Thrift `FileMetaData` without its
/// row groups).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FileMetaData {
    /// The format version: 1 or 2.
    pub version: i32,
    /// The number of rows of the file.
    pub num_rows: i64,
    /// The application that wrote the file.
    pub created_by: Option<String>,
    /// The key-value metadata; `Some` of an empty list is written as an empty
    /// list.
    pub key_value_metadata: Option<Vec<KeyValue>>,
    /// The schema.
    pub schema_descr: Arc<SchemaDescriptor>,
    /// One column order per leaf column. [`ColumnOrder::_Unknown`] cannot be
    /// written.
    pub column_orders: Option<Vec<ColumnOrder>>,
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
#[non_exhaustive]
pub struct ParquetMetaData {
    /// The file-level fields.
    pub file_metadata: FileMetaData,
    /// The row groups, shared with the writer or reader that made them.
    pub row_groups: Arc<[RowGroupMetaData]>,
    /// The column indexes, if any.
    pub column_index: Option<Arc<PageIndexes<ColumnIndex>>>,
    /// The offset indexes, if any.
    pub offset_index: Option<Arc<PageIndexes<OffsetIndex>>>,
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
