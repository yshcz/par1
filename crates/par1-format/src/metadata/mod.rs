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
//! PAR1 │ RowGroups (data & bloom filters) │ Page Indexes │ FileMetaData │ len: u32 LE │ PAR1
//!                                                               │
//!      ┌────────────────────────────────────────────────────────┘
//!      ▼
//! FileMetaData
//!  ├── version, num_rows, key_value_metadata, created_by, column_orders
//!  ├── schema:     [SchemaElement; N]         (pre-order flattened tree)
//!  └── row_groups: [RowGroup; G]              (back-to-back, no offset table)
//!                   ├── columns: [ColumnChunk; C]
//!                   │             ├── file_path, file_offset
//!                   │             ├── meta_data: ColumnMetaData (stats, encodings, offsets)
//!                   │             └── offset_index / column_index file ranges
//!                   └── total_byte_size, num_rows, sorting_columns, ordinal
//! ```
//!
//! Because `row_groups` stores `G * C` variable-length `ColumnChunk` entries
//! back-to-back without an offset table, wide files spend most footer-read
//! time decoding or skipping `ColumnChunk` structs.
//!
//! Metadata is encoded with [`crate::thrift`] across three top-level Thrift
//! structs:
//! - `FileMetaData` (in the footer): file-level header, flattened schema,
//!   and `RowGroup` / `ColumnChunk` entries.
//! - `ColumnIndex` (out-of-line, pointed to by `ColumnChunk`): per-page
//!   null flags, min/max values, boundary order, null/NaN counts, and level
//!   histograms for page-level pruning.
//! - `OffsetIndex` (out-of-line, pointed to by `ColumnChunk`): per-page
//!   file offset, compressed size, first row index, and optional unencoded
//!   byte array size for direct page seeking.
//!
//! # Choosing a decoding entry point
//!
//! | Entry point | Input slice | Decodes | Skips / avoids |
//! | --- | --- | --- | --- |
//! | [`locate_footer`] | File tail (`>= 8B`) | Length & magic check | Entire `FileMetaData` |
//! | [`decode_footer`] | Buffer + 8B tail | Full [`ParquetMetaData`] | Fields per [`MetadataOptions`] |
//! | [`decode_file_metadata`] | Raw `FileMetaData` | Full [`ParquetMetaData`] | Fields per [`MetadataOptions`] |
//! | [`decode_file_summary`] | Raw `FileMetaData` | Version, row/row-group counts, `created_by`, key-value metadata | Schema, `row_groups`\*, `column_orders` |
//! | [`ColumnChunkSkipper`] | [`crate::thrift::Decoder`] | None (advances cursor) | Runs of `ColumnChunk` / `RowGroup` (template + straight-line, 0 alloc) |
//! | [`skip_column_chunk`] | [`crate::thrift::Decoder`] | None (advances cursor) | One `ColumnChunk` (stateless, 0 alloc) |
//! | [`decode_page_indexes`] | Index byte range | [`ColumnIndex`] & [`OffsetIndex`] matrices | Ranges absent from [`ParquetMetaData`] |
//!
//! \* [`decode_file_summary`] skips `row_groups` via [`ColumnChunkSkipper`]. Use
//! [`MetadataOptions`] to skip `statistics`, `size_statistics`, or
//! `encoding_stats` while keeping row groups.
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
//! The encoders ([`encode_file_metadata`], [`encode_footer`],
//! [`encode_column_index`], [`encode_offset_index`]) append Thrift Compact
//! Protocol bytes to a `Vec<u8>`; the decoders ([`locate_footer`],
//! [`decode_footer`], [`decode_file_metadata`], [`decode_page_indexes`]) read
//! them back.
//!
//! # Example
//!
//! ```
//! use std::sync::Arc;
//! use par1_format::metadata::{
//!     ColumnChunkMetaData, FileMetaData, MetadataOptions, PARQUET_MAGIC,
//!     RowGroupMetaData, decode_footer, encode_footer, locate_footer,
//! };
//! use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
//! use par1_format::types::{PhysicalType, Repetition};
//!
//! let id = PrimitiveType::builder("id", PhysicalType::INT64)
//!     .with_repetition(Repetition::REQUIRED)
//!     .build()?;
//! let root = GroupType::builder("schema")
//!     .with_fields(vec![id.into()])
//!     .build()?;
//! let schema = Arc::new(SchemaDescriptor::try_new(root)?);
//!
//! let mut rg = RowGroupMetaData::new()
//!     .with_num_rows(100)
//!     .with_total_byte_size(800);
//! rg.push_column(
//!     ColumnChunkMetaData::new()
//!         .with_num_values(100)
//!         .with_data_page_offset(4),
//! );
//!
//! let file_meta = FileMetaData::new(1, 100, Some("par1".into()), None, schema, None);
//! let mut file = PARQUET_MAGIC.to_vec();
//! encode_footer(&mut file, &file_meta, &[rg], false)?;
//!
//! let loc = locate_footer(&file, file.len() as u64)?;
//! assert!(loc.metadata_in(&file).is_some());
//! let decoded = decode_footer(&file, &MetadataOptions::default())?;
//! assert_eq!(decoded.file_metadata().num_rows(), 100);
//! assert_eq!(decoded.num_row_groups(), 1);
//! assert_eq!(decoded.row_group(0).column(0).num_values(), 100);
//! # Ok::<(), par1_format::errors::ParquetError>(())
//! ```

use std::sync::Arc;

use crate::errors::{ParquetError, Result};
use crate::schema::SchemaDescriptor;
use crate::statistics::Statistics;
use crate::types::{ColumnOrder, CompressionCodec, Encoding, EncodingMask, PageType};

mod decode;
mod encode;
mod fields;
mod page_index;
mod row_group;
mod writer_version;

#[cfg(test)]
mod tests;

pub use decode::{
    ColumnChunkSkipper, FOOTER_TAIL_LEN, FileSummary, FooterLocation, MetadataOptions,
    column_index_range, decode_column_index, decode_file_metadata, decode_file_summary,
    decode_footer, decode_leaf_column_index, decode_offset_index, decode_page_indexes,
    locate_footer, offset_index_range, skip_column_chunk,
};
pub use encode::{
    PARQUET_MAGIC, encode_column_index, encode_file_metadata, encode_footer, encode_offset_index,
    encode_statistics,
};
pub use page_index::{
    ColumnIndex, ColumnIndexBuilder, OffsetIndex, OffsetIndexBuilder, PageIndexes, PageLocation,
};
pub use row_group::{ColumnChunkMut, ColumnChunkRef, ColumnsIter, RowGroupMetaData};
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
            return Err(ParquetError::general_fmt(format_args!(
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

macro_rules! impl_field_accessors {
    () => {};
    ($(#[$doc:meta])* copy $get:ident, $set:ident, $with:ident => $field:ident: $ty:ty; $($rest:tt)*) => {
        $(#[$doc])*
        #[inline]
        pub const fn $get(&self) -> $ty {
            self.$field
        }
        impl_field_accessors!(@mut $set, $with => $field: $ty);
        impl_field_accessors!($($rest)*);
    };
    ($(#[$doc:meta])* ref $get:ident, $set:ident, $with:ident => $field:ident: $ty:ty => $ret:ty; $($rest:tt)*) => {
        $(#[$doc])*
        #[inline]
        pub fn $get(&self) -> $ret {
            self.$field.as_ref()
        }
        impl_field_accessors!(@mut $set, $with => $field: $ty);
        impl_field_accessors!($($rest)*);
    };
    ($(#[$doc:meta])* deref $get:ident, $set:ident, $with:ident => $field:ident: $ty:ty => $ret:ty; $($rest:tt)*) => {
        $(#[$doc])*
        #[inline]
        pub fn $get(&self) -> $ret {
            self.$field.as_deref()
        }
        impl_field_accessors!(@mut $set, $with => $field: $ty);
        impl_field_accessors!($($rest)*);
    };
    (@mut $set:ident, $with:ident => $field:ident: $ty:ty) => {
        #[doc = concat!("Sets `", stringify!($field), "`.")]
        #[inline]
        pub fn $set(&mut self, value: $ty) {
            self.$field = value;
        }

        #[doc = concat!("Returns this metadata with `", stringify!($field), "` set.")]
        #[inline]
        pub fn $with(mut self, value: $ty) -> Self {
            self.$field = value;
            self
        }
    };
}

impl ColumnChunkMetaData {
    /// The metadata of an uncompressed chunk without pages.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    impl_field_accessors! {
        /// The file that holds the chunk, relative to this one; `None` for this
        /// file. Field 1 of `ColumnChunk`.
        deref file_path, set_file_path, with_file_path => file_path: Option<String> => Option<&str>;
        /// Deprecated; writers set 0. Field 2 of `ColumnChunk`.
        copy file_offset, set_file_offset, with_file_offset => file_offset: i64;
        /// The compression codec of the pages.
        copy compression, set_compression, with_compression => compression: CompressionCodec;
        /// The bitmask of encodings of the pages, levels included.
        copy encodings_mask, set_encodings, with_encodings => encodings: EncodingMask;
        /// The number of values, nulls included.
        copy num_values, set_num_values, with_num_values => num_values: i64;
        /// The size of the pages, headers included, before compression.
        copy total_uncompressed_size, set_total_uncompressed_size, with_total_uncompressed_size => total_uncompressed_size: i64;
        /// The size of the pages, headers included, as written.
        copy total_compressed_size, set_total_compressed_size, with_total_compressed_size => total_compressed_size: i64;
        /// The offset of the first data page.
        copy data_page_offset, set_data_page_offset, with_data_page_offset => data_page_offset: i64;
        /// The offset of the index page, if any.
        copy index_page_offset, set_index_page_offset, with_index_page_offset => index_page_offset: Option<i64>;
        /// The offset of the dictionary page, if any.
        copy dictionary_page_offset, set_dictionary_page_offset, with_dictionary_page_offset => dictionary_page_offset: Option<i64>;
        /// The statistics of the chunk.
        ref statistics, set_statistics, with_statistics => statistics: Option<Statistics> => Option<&Statistics>;
        /// The number of pages of each page type and encoding.
        deref encoding_stats, set_encoding_stats, with_encoding_stats => encoding_stats: Option<Vec<PageEncodingStats>> => Option<&[PageEncodingStats]>;
        /// The file offset of the bloom filter.
        copy bloom_filter_offset, set_bloom_filter_offset, with_bloom_filter_offset => bloom_filter_offset: Option<i64>;
        /// The length of the bloom filter, header included.
        copy bloom_filter_length, set_bloom_filter_length, with_bloom_filter_length => bloom_filter_length: Option<i32>;
        /// The total length of the `BYTE_ARRAY` values, without their length
        /// prefixes (`SizeStatistics`).
        copy unencoded_byte_array_data_bytes, set_unencoded_byte_array_data_bytes, with_unencoded_byte_array_data_bytes => unencoded_byte_array_data_bytes: Option<i64>;
        /// The repetition level histogram (`SizeStatistics`).
        ref repetition_level_histogram, set_repetition_level_histogram, with_repetition_level_histogram => repetition_level_histogram: Option<LevelHistogram> => Option<&LevelHistogram>;
        /// The definition level histogram (`SizeStatistics`).
        ref definition_level_histogram, set_definition_level_histogram, with_definition_level_histogram => definition_level_histogram: Option<LevelHistogram> => Option<&LevelHistogram>;
        /// The file offset of the offset index.
        copy offset_index_offset, set_offset_index_offset, with_offset_index_offset => offset_index_offset: Option<i64>;
        /// The length of the offset index.
        copy offset_index_length, set_offset_index_length, with_offset_index_length => offset_index_length: Option<i32>;
        /// The file offset of the column index.
        copy column_index_offset, set_column_index_offset, with_column_index_offset => column_index_offset: Option<i64>;
        /// The length of the column index.
        copy column_index_length, set_column_index_length, with_column_index_length => column_index_length: Option<i32>;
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
                ParquetError::general_fmt(format_args!("page offset {v} + {shift} overflows"))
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

/// The file-level fields of a Parquet footer (Thrift `FileMetaData` excluding
/// its `row_groups` list).
///
/// Holds the format version, total row count, optional `created_by` string
/// (parsed into a [`WriterVersion`] via [`Self::writer_version`]), key-value
/// metadata, shared [`SchemaDescriptor`], and per-leaf [`ColumnOrder`] values
/// (used to interpret min/max statistics). Pair with row groups inside
/// [`ParquetMetaData`] or pass to [`encode_footer`] / [`encode_file_metadata`].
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

    impl_field_accessors! {
        /// The format version: 1 or 2.
        copy version, set_version, with_version => version: i32;
        /// The number of rows of the file.
        copy num_rows, set_num_rows, with_num_rows => num_rows: i64;
        /// The application that wrote the file.
        deref created_by, set_created_by, with_created_by => created_by: Option<String> => Option<&str>;
        /// The key-value metadata; `Some` of an empty slice is written as an empty
        /// list.
        deref key_value_metadata, set_key_value_metadata, with_key_value_metadata => key_value_metadata: Option<Vec<KeyValue>> => Option<&[KeyValue]>;
        /// One column order per leaf column. [`ColumnOrder::_Unknown`] cannot be
        /// written.
        deref column_orders, set_column_orders, with_column_orders => column_orders: Option<Vec<ColumnOrder>> => Option<&[ColumnOrder]>;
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

    /// Sets `schema_descr`.
    #[inline]
    pub fn set_schema_descr(&mut self, schema_descr: Arc<SchemaDescriptor>) {
        self.schema_descr = schema_descr;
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

/// Complete metadata of a Parquet file: [`FileMetaData`], its
/// [`RowGroupMetaData`] list, and optionally loaded out-of-line
/// [`ColumnIndex`] and [`OffsetIndex`] matrices.
///
/// Returned by [`decode_footer`] and [`decode_file_metadata`] without page
/// indexes; load page indexes afterward with [`decode_page_indexes`] and
/// attach them via [`Self::with_column_indexes`] /
/// [`Self::with_offset_indexes`]. Row groups and page indexes live behind
/// `Arc` handles so cloning `ParquetMetaData` is O(1).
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

    /// Approximate heap bytes owned by this metadata (file-level fields,
    /// schema descriptor, row groups, and any loaded page indexes), excluding
    /// `size_of::<Self>()`.
    pub fn heap_size(&self) -> usize {
        fn page_indexes_size<T>(indexes: &PageIndexes<T>, item_heap: fn(&T) -> usize) -> usize {
            let mut size = 0;
            for rg in 0..indexes.num_row_groups() {
                for col in 0..indexes.num_columns() {
                    size += size_of::<Option<T>>() + indexes.get(rg, col).map_or(0, item_heap);
                }
            }
            size
        }
        let file = &self.file_metadata;
        let key_values = file.key_value_metadata().unwrap_or_default();
        let mut size = file.created_by().map_or(0, str::len)
            + key_values
                .iter()
                .map(|kv| size_of_val(kv) + kv.key().len() + kv.value().map_or(0, str::len))
                .sum::<usize>()
            + file.column_orders().map_or(0, size_of_val)
            + file.schema_descr().heap_size();
        for row_group in self.row_groups() {
            size += size_of_val(row_group)
                + row_group.sorting_columns().map_or(0, size_of_val)
                + row_group.chunks_heap_size();
        }
        if let Some(indexes) = self.column_indexes() {
            size += page_indexes_size(indexes, ColumnIndex::heap_size);
        }
        if let Some(indexes) = self.offset_indexes() {
            size += page_indexes_size(indexes, OffsetIndex::heap_size);
        }
        size
    }
}
