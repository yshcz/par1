//! The metadata of a Parquet file: file properties, footer, row groups, column
//! chunks, page indexes, and their Thrift encoders and decoders.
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
//!                   └── total_byte_size, num_rows, sorting_columns, file_offset, total_compressed_size, ordinal
//! ```
//!
//! Because `row_groups` stores `G * C` variable-length `ColumnChunk` entries
//! back-to-back without an offset table, wide files spend most footer-read
//! time decoding or skipping `ColumnChunk` structs.
//!
//! Metadata is encoded with [`crate::thrift`] across three top-level Thrift
//! structs:
//! - `FileMetaData` (in the footer): file-level header, flattened schema,
//!   and `RowGroup` / `ColumnChunk` entries, decoded into [`DecodedFooter`].
//! - `ColumnIndex` (out-of-line, pointed to by `ColumnChunk`): per-page
//!   null flags, min/max values, boundary order, null/NaN counts, and level
//!   histograms for page-level pruning.
//! - `OffsetIndex` (out-of-line, pointed to by `ColumnChunk`): per-page
//!   file offset, compressed size, first row index, and optional unencoded
//!   byte array size for direct page seeking.
//!
//! [`FileMetadata`] pairs a shared [`DecodedFooter`] with a [`PageIndexSet`]
//! of any loaded or written out-of-line page indexes.
//!
//! # Choosing a decoding entry point
//!
//! | Entry point | Input slice | Decodes | Skips / avoids |
//! | --- | --- | --- | --- |
//! | [`locate_footer`] | File tail (`>= 8B`) | Length & magic check | Entire `FileMetaData` |
//! | [`decode_footer`] | Buffer + 8B tail | Full [`DecodedFooter`] | Fields per [`MetadataOptions`] |
//! | [`decode_footer_body`] | Raw `FileMetaData` | Full [`DecodedFooter`] | Fields per [`MetadataOptions`] |
//! | [`decode_file_summary`] | Raw `FileMetaData` | Version, row/row-group counts, `created_by`, key-value metadata | Schema, `row_groups`\*, `column_orders` |
//! | [`ColumnChunkSkipper`] | [`crate::thrift::Decoder`] | None (advances cursor) | Runs of `ColumnChunk` / `RowGroup` (template + straight-line, 0 alloc) |
//! | [`skip_column_chunk`] | [`crate::thrift::Decoder`] | None (advances cursor) | One `ColumnChunk` (stateless, 0 alloc) |
//! | [`decode_page_indexes`] | Index byte range | [`PageIndexSet`] of [`ColumnIndex`] & [`OffsetIndex`] tables | Ranges absent from [`DecodedFooter`] |
//!
//! \* [`decode_file_summary`] skips `row_groups` via [`ColumnChunkSkipper`]. Use
//! [`MetadataOptions`] to skip `statistics`, `size_statistics`,
//! `encoding_stats`, or `geospatial_statistics` while keeping row groups.
//!
//! # Design notes
//!
//! Three representation choices keep the native metadata compact:
//! - A column chunk does not hold its path, physical type, or descriptor (its
//!   position in the row group identifies its column, and the serializer takes
//!   both from the schema).
//! - Statistics keep min and max as PLAIN-encoded bytes ([`Statistics`](crate::statistics::Statistics)).
//! - The column index keeps the page minima and maxima of every physical type
//!   in one byte buffer each ([`ColumnIndex`]).
//!
//! The encoders ([`encode_footer_body`], [`encode_footer`],
//! [`encode_column_index`], [`encode_offset_index`]) append Thrift Compact
//! Protocol bytes to a `Vec<u8>`; the decoders ([`locate_footer`],
//! [`decode_footer`], [`decode_footer_body`], [`decode_page_indexes`]) read
//! them back.
//!
//! # Example
//!
//! ```
//! use std::sync::Arc;
//! use par1_format::metadata::{
//!     ColumnChunkMetadata, FileProperties, MetadataOptions, PARQUET_MAGIC,
//!     RowGroupMetadata, decode_footer, encode_footer, locate_footer,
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
//! let mut rg = RowGroupMetadata::new()
//!     .with_num_rows(100)
//!     .with_total_byte_size(800);
//! rg.push_column(
//!     ColumnChunkMetadata::new()
//!         .with_num_values(100)
//!         .with_data_page_offset(4),
//! );
//!
//! let props = FileProperties::new(1, 100, Some("par1".into()), None, None);
//! let mut file = PARQUET_MAGIC.to_vec();
//! encode_footer(&mut file, &props, &schema, &[rg], false)?;
//!
//! let loc = locate_footer(&file, file.len() as u64)?;
//! assert!(loc.metadata_in(&file).is_some());
//! let decoded = decode_footer(&file, &MetadataOptions::default())?;
//! assert_eq!(decoded.properties().num_rows(), 100);
//! assert_eq!(decoded.num_row_groups(), 1);
//! assert_eq!(decoded.row_group(0).column(0).num_values(), 100);
//! # Ok::<(), par1_format::errors::ParquetError>(())
//! ```

use crate::errors::{ParquetError, Result};
use crate::types::{Encoding, PageType};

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

mod decode;
mod encode;
mod fields;
mod footer;
mod page_index;
mod row_group;
mod writer_version;

#[cfg(test)]
mod tests;

pub use decode::{
    ChunkIndexLocations, ColumnChunkSkipper, FOOTER_TAIL_LEN, FileSummary, FooterLocation,
    MetadataOptions, RowGroupSummary, ThriftFooter, column_index_range, decode_column_index,
    decode_file_summary, decode_footer, decode_footer_body, decode_lazy_footer,
    decode_lazy_footer_body, decode_leaf_column_index, decode_offset_index, decode_page_indexes,
    locate_footer, offset_index_range, skip_column_chunk,
};
pub use encode::{
    PARQUET_MAGIC, encode_column_index, encode_footer, encode_footer_body, encode_offset_index,
    encode_statistics,
};
pub use footer::{DecodedFooter, FileMetadata, FileProperties, FooterView, RowGroupView};
pub use page_index::{
    ColumnIndex, ColumnIndexBuilder, OffsetIndex, OffsetIndexBuilder, PageIndexSet, PageIndexTable,
    PageLocation,
};
pub use row_group::{
    ColumnChunk, ColumnChunkMetadata, ColumnChunkMut, ColumnChunkRef, ColumnChunkRefs,
    RowGroupMetadata,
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
