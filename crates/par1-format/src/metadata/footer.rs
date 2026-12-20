//! File-level Parquet metadata types: [`FileProperties`], [`DecodedFooter`],
//! and [`FileMetadata`].
//!
//! These types separate what is encoded inside the Parquet footer from the
//! out-of-line page indexes stored elsewhere in the file:
//!
//! - [`FileProperties`] holds the file-level header fields (format version,
//!   row count, `created_by`, key-value metadata, and column sort orders).
//! - [`DecodedFooter`] pairs [`FileProperties`] with the shared
//!   [`SchemaDescriptor`] and [`RowGroupMetadata`] slice decoded from the
//!   Thrift `FileMetaData` footer.
//! - [`FileMetadata`] pairs a shared [`DecodedFooter`] with a [`PageIndexSet`]
//!   of any loaded or written out-of-line column and offset indexes.

use std::sync::Arc;

use super::{
    ChunkIndexLocations, ColumnChunk, KeyValue, PageIndexSet, RowGroupMetadata, RowGroupSummary,
    SortingColumn, ThriftFooter, WriterVersion,
};
use crate::errors::{ParquetError, Result};
use crate::schema::SchemaDescriptor;
use crate::types::ColumnOrder;

/// File-level properties recorded in a Parquet footer (Thrift `FileMetaData`
/// without its schema or row groups).
///
/// Holds the format version, total row count, optional `created_by` string
/// (parsed into a [`WriterVersion`] via [`Self::writer_version`]), key-value
/// metadata, and per-leaf [`ColumnOrder`] values (used to interpret min/max
/// statistics). Pair with a [`SchemaDescriptor`] and [`RowGroupMetadata`] slice
/// inside [`DecodedFooter`] or pass directly to
/// [`encode_footer`](super::encode_footer) /
/// [`encode_footer_body`](super::encode_footer_body).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileProperties {
    pub(super) version: i32,
    pub(super) num_rows: i64,
    pub(super) created_by: Option<String>,
    pub(super) key_value_metadata: Option<Vec<KeyValue>>,
    pub(super) column_orders: Option<Vec<ColumnOrder>>,
}

impl FileProperties {
    /// Creates file properties from their footer fields.
    pub fn new(
        version: i32,
        num_rows: i64,
        created_by: Option<String>,
        key_value_metadata: Option<Vec<KeyValue>>,
        column_orders: Option<Vec<ColumnOrder>>,
    ) -> Self {
        Self {
            version,
            num_rows,
            created_by,
            key_value_metadata,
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

    /// Approximate heap bytes owned by these properties, excluding
    /// `size_of::<Self>()`.
    pub fn heap_size(&self) -> usize {
        let key_values = self.key_value_metadata().unwrap_or_default();
        self.created_by().map_or(0, str::len)
            + key_values
                .iter()
                .map(|kv| size_of_val(kv) + kv.key().len() + kv.value().map_or(0, str::len))
                .sum::<usize>()
            + self.column_orders().map_or(0, size_of_val)
    }
}

/// Decoded Parquet footer: [`FileProperties`], the shared
/// [`SchemaDescriptor`], and all [`RowGroupMetadata`] entries (including each
/// column chunk's recorded page-index and bloom-filter file locations).
///
/// Returned by [`decode_footer`](super::decode_footer) and
/// [`decode_footer_body`](super::decode_footer_body). Out-of-line page indexes
/// are decoded separately with
/// [`decode_page_indexes`](super::decode_page_indexes) and combined into
/// [`FileMetadata`].
#[derive(Debug, Clone)]
pub struct DecodedFooter {
    properties: FileProperties,
    schema: Arc<SchemaDescriptor>,
    row_groups: Arc<[RowGroupMetadata]>,
}

impl DecodedFooter {
    /// Creates a Parquet footer from its properties, schema, and row groups.
    pub fn new(
        properties: FileProperties,
        schema: Arc<SchemaDescriptor>,
        row_groups: Arc<[RowGroupMetadata]>,
    ) -> Self {
        Self {
            properties,
            schema,
            row_groups,
        }
    }

    /// File-level footer properties.
    #[inline]
    pub fn properties(&self) -> &FileProperties {
        &self.properties
    }

    /// Mutable access to file-level footer properties.
    #[inline]
    pub fn properties_mut(&mut self) -> &mut FileProperties {
        &mut self.properties
    }

    /// Replaces the file-level footer properties.
    #[inline]
    pub fn set_properties(&mut self, properties: FileProperties) {
        self.properties = properties;
    }

    /// The Parquet schema.
    #[inline]
    pub fn schema(&self) -> &SchemaDescriptor {
        &self.schema
    }

    /// The shared handle to the Parquet schema.
    #[inline]
    pub fn schema_ptr(&self) -> &Arc<SchemaDescriptor> {
        &self.schema
    }

    /// Replaces the Parquet schema.
    #[inline]
    pub fn set_schema(&mut self, schema: Arc<SchemaDescriptor>) {
        self.schema = schema;
    }

    /// Total row count recorded in the footer properties.
    #[inline]
    pub const fn num_rows(&self) -> i64 {
        self.properties.num_rows()
    }

    /// The row groups.
    #[inline]
    pub fn row_groups(&self) -> &[RowGroupMetadata] {
        &self.row_groups
    }

    /// The shared handle to the row groups.
    #[inline]
    pub fn row_groups_ptr(&self) -> &Arc<[RowGroupMetadata]> {
        &self.row_groups
    }

    /// Replaces the row groups.
    #[inline]
    pub fn set_row_groups(&mut self, row_groups: Arc<[RowGroupMetadata]>) {
        self.row_groups = row_groups;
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
    pub fn row_group(&self, i: usize) -> &RowGroupMetadata {
        &self.row_groups[i]
    }

    /// Approximate heap bytes owned by this footer (properties, schema
    /// descriptor, and row groups), excluding `size_of::<Self>()`.
    pub fn heap_size(&self) -> usize {
        let mut size = self.properties.heap_size() + self.schema.heap_size();
        for row_group in self.row_groups() {
            size += size_of_val(row_group)
                + row_group.sorting_columns().map_or(0, size_of_val)
                + row_group.chunks_heap_size();
        }
        size
    }
}

/// Complete native metadata of a Parquet file: a shared [`DecodedFooter`]
/// paired with a [`PageIndexSet`] of any loaded or written out-of-line column
/// and offset indexes.
///
/// Cloning is O(1) because both the footer and page index tables are shared
/// behind `Arc` handles. Convert a footer without page indexes via
/// `FileMetadata::from(footer)`.
#[derive(Debug, Clone)]
pub struct FileMetadata {
    footer: Arc<DecodedFooter>,
    page_indexes: PageIndexSet,
}

impl FileMetadata {
    /// Combines a shared [`DecodedFooter`] with `page_indexes`.
    pub fn new(footer: Arc<DecodedFooter>, page_indexes: PageIndexSet) -> Self {
        Self {
            footer,
            page_indexes,
        }
    }

    /// The decoded Parquet footer.
    #[inline]
    pub fn footer(&self) -> &DecodedFooter {
        &self.footer
    }

    /// The shared handle to the Parquet footer.
    #[inline]
    pub fn footer_ptr(&self) -> &Arc<DecodedFooter> {
        &self.footer
    }

    /// File-level footer properties.
    #[inline]
    pub fn properties(&self) -> &FileProperties {
        self.footer.properties()
    }

    /// The Parquet schema.
    #[inline]
    pub fn schema(&self) -> &SchemaDescriptor {
        self.footer.schema()
    }

    /// The shared handle to the Parquet schema.
    #[inline]
    pub fn schema_ptr(&self) -> &Arc<SchemaDescriptor> {
        self.footer.schema_ptr()
    }

    /// Total row count recorded in the footer properties.
    #[inline]
    pub fn num_rows(&self) -> i64 {
        self.footer.num_rows()
    }

    /// The row groups.
    #[inline]
    pub fn row_groups(&self) -> &[RowGroupMetadata] {
        self.footer.row_groups()
    }

    /// The number of row groups.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        self.footer.num_row_groups()
    }

    /// Row group `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.num_row_groups()`.
    #[inline]
    pub fn row_group(&self, i: usize) -> &RowGroupMetadata {
        self.footer.row_group(i)
    }

    /// The loaded or written out-of-line page indexes.
    #[inline]
    pub fn page_indexes(&self) -> &PageIndexSet {
        &self.page_indexes
    }

    /// Mutable access to the page index set.
    #[inline]
    pub fn page_indexes_mut(&mut self) -> &mut PageIndexSet {
        &mut self.page_indexes
    }

    /// Returns this metadata with `page_indexes` replaced.
    #[inline]
    pub fn with_page_indexes(mut self, page_indexes: PageIndexSet) -> Self {
        self.page_indexes = page_indexes;
        self
    }

    /// Splits this metadata into its shared footer and page index set.
    #[inline]
    pub fn into_parts(self) -> (Arc<DecodedFooter>, PageIndexSet) {
        (self.footer, self.page_indexes)
    }

    /// Approximate heap bytes owned by the footer and any loaded page indexes,
    /// excluding `size_of::<Self>()`.
    pub fn heap_size(&self) -> usize {
        self.footer.heap_size() + self.page_indexes.heap_size()
    }
}

impl From<DecodedFooter> for FileMetadata {
    #[inline]
    fn from(footer: DecodedFooter) -> Self {
        Self::new(Arc::new(footer), PageIndexSet::empty())
    }
}

impl From<Arc<DecodedFooter>> for FileMetadata {
    #[inline]
    fn from(footer: Arc<DecodedFooter>) -> Self {
        Self::new(footer, PageIndexSet::empty())
    }
}

#[derive(Debug, Clone, Copy)]
enum RowGroupViewInner<'a> {
    Eager(&'a RowGroupMetadata),
    Lazy {
        footer: &'a ThriftFooter,
        row_group: usize,
        summary: &'a RowGroupSummary,
    },
}

/// Borrowed read-only view of one row group across eager and lazy footers.
///
/// Scalar metadata (`num_rows`, `total_byte_size`, `sorting_columns`,
/// `file_offset`, `total_compressed_size`, `ordinal`) is always available
/// without decoding column chunks. Call [`Self::try_column`] to access one
/// column chunk.
#[derive(Debug, Clone, Copy)]
pub struct RowGroupView<'a>(RowGroupViewInner<'a>);

impl<'a> RowGroupView<'a> {
    /// Creates a view borrowing a materialized [`RowGroupMetadata`].
    #[inline]
    pub fn from_eager(rg: &'a RowGroupMetadata) -> Self {
        Self(RowGroupViewInner::Eager(rg))
    }

    /// Creates a view referencing row group `row_group` inside a [`ThriftFooter`].
    #[inline]
    pub fn from_lazy(footer: &'a ThriftFooter, row_group: usize) -> Self {
        Self(RowGroupViewInner::Lazy {
            footer,
            row_group,
            summary: footer.row_group_summary(row_group),
        })
    }

    /// Number of rows in this row group.
    #[inline]
    pub fn num_rows(&self) -> i64 {
        match self.0 {
            RowGroupViewInner::Eager(rg) => rg.num_rows(),
            RowGroupViewInner::Lazy { summary, .. } => summary.num_rows(),
        }
    }

    /// Total uncompressed byte size of this row group.
    #[inline]
    pub fn total_byte_size(&self) -> i64 {
        match self.0 {
            RowGroupViewInner::Eager(rg) => rg.total_byte_size(),
            RowGroupViewInner::Lazy { summary, .. } => summary.total_byte_size(),
        }
    }

    /// Optional file byte offset of this row group.
    #[inline]
    pub fn file_offset(&self) -> Option<i64> {
        match self.0 {
            RowGroupViewInner::Eager(rg) => rg.file_offset(),
            RowGroupViewInner::Lazy { summary, .. } => summary.file_offset(),
        }
    }

    /// Optional total compressed byte size recorded on this row group
    /// (`RowGroup.total_compressed_size`).
    #[inline]
    pub fn total_compressed_size(&self) -> Option<i64> {
        match self.0 {
            RowGroupViewInner::Eager(rg) => rg.total_compressed_size(),
            RowGroupViewInner::Lazy { summary, .. } => summary.total_compressed_size(),
        }
    }

    /// Optional ordinal of this row group.
    #[inline]
    pub fn ordinal(&self) -> Option<i16> {
        match self.0 {
            RowGroupViewInner::Eager(rg) => rg.ordinal(),
            RowGroupViewInner::Lazy { summary, .. } => summary.ordinal(),
        }
    }

    /// Optional sorting columns recorded on this row group.
    #[inline]
    pub fn sorting_columns(&self) -> Option<&'a [SortingColumn]> {
        match self.0 {
            RowGroupViewInner::Eager(rg) => rg.sorting_columns(),
            RowGroupViewInner::Lazy { summary, .. } => summary.sorting_columns(),
        }
    }

    /// Number of column chunks in this row group.
    #[inline]
    pub fn num_columns(&self) -> usize {
        match self.0 {
            RowGroupViewInner::Eager(rg) => rg.num_columns(),
            RowGroupViewInner::Lazy { footer, .. } => footer.schema().num_columns(),
        }
    }

    /// Accesses column chunk `column`, borrowing directly in eager mode or
    /// decoding on demand in lazy mode.
    #[inline]
    pub fn try_column(&self, column: usize) -> Result<ColumnChunk<'a>> {
        match self.0 {
            RowGroupViewInner::Eager(rg) => rg
                .get_column(column)
                .map(ColumnChunk::from_ref)
                .ok_or_else(|| {
                    ParquetError::invalid_input_fmt(format_args!(
                        "Column {column} is out of bounds for {} columns",
                        rg.num_columns()
                    ))
                }),
            RowGroupViewInner::Lazy {
                footer, row_group, ..
            } => footer
                .decode_column(row_group, column)
                .map(ColumnChunk::from_owned),
        }
    }

    /// Returns the underlying [`RowGroupMetadata`] if backed by an eager footer.
    #[inline]
    pub fn as_eager(&self) -> Option<&'a RowGroupMetadata> {
        match self.0 {
            RowGroupViewInner::Eager(rg) => Some(rg),
            RowGroupViewInner::Lazy { .. } => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum FooterViewInner<'a> {
    Eager(&'a DecodedFooter),
    Lazy(&'a ThriftFooter),
}

/// Borrowed read-only view of a Parquet footer shared across eager
/// ([`DecodedFooter`]) and lazy ([`ThriftFooter`]) modes.
///
/// Inspecting [`Self::properties`], [`Self::schema`], [`Self::num_rows`],
/// [`Self::num_row_groups`], and row-group summaries never decodes column
/// chunks. Call [`Self::try_column`] to access a single column chunk on demand.
#[derive(Debug, Clone, Copy)]
pub struct FooterView<'a>(FooterViewInner<'a>);

impl<'a> FooterView<'a> {
    /// Creates a view borrowing an eager [`DecodedFooter`].
    #[inline]
    pub fn from_eager(footer: &'a DecodedFooter) -> Self {
        Self(FooterViewInner::Eager(footer))
    }

    /// Creates a view borrowing a [`ThriftFooter`].
    #[inline]
    pub fn from_lazy(footer: &'a ThriftFooter) -> Self {
        Self(FooterViewInner::Lazy(footer))
    }

    /// File-level footer properties.
    #[inline]
    pub fn properties(&self) -> &'a FileProperties {
        match self.0 {
            FooterViewInner::Eager(f) => f.properties(),
            FooterViewInner::Lazy(f) => f.properties(),
        }
    }

    /// The Parquet schema.
    #[inline]
    pub fn schema(&self) -> &'a SchemaDescriptor {
        match self.0 {
            FooterViewInner::Eager(f) => f.schema(),
            FooterViewInner::Lazy(f) => f.schema(),
        }
    }

    /// Shared handle to the Parquet schema.
    #[inline]
    pub fn schema_ptr(&self) -> &'a Arc<SchemaDescriptor> {
        match self.0 {
            FooterViewInner::Eager(f) => f.schema_ptr(),
            FooterViewInner::Lazy(f) => f.schema_ptr(),
        }
    }

    /// Total row count recorded in the footer properties.
    #[inline]
    pub fn num_rows(&self) -> i64 {
        match self.0 {
            FooterViewInner::Eager(f) => f.num_rows(),
            FooterViewInner::Lazy(f) => f.num_rows(),
        }
    }

    /// Number of row groups recorded in the footer.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        match self.0 {
            FooterViewInner::Eager(f) => f.num_row_groups(),
            FooterViewInner::Lazy(f) => f.num_row_groups(),
        }
    }

    /// View of row group `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.num_row_groups()`.
    #[inline]
    pub fn row_group(&self, i: usize) -> RowGroupView<'a> {
        match self.0 {
            FooterViewInner::Eager(f) => RowGroupView::from_eager(f.row_group(i)),
            FooterViewInner::Lazy(f) => RowGroupView::from_lazy(f, i),
        }
    }

    /// View of row group `i`, or `None` if out of bounds.
    #[inline]
    pub fn get_row_group(&self, i: usize) -> Option<RowGroupView<'a>> {
        if i < self.num_row_groups() {
            Some(self.row_group(i))
        } else {
            None
        }
    }

    /// Accesses column chunk `(row_group, leaf)`, borrowing directly in eager
    /// mode or decoding that chunk on demand in lazy mode.
    #[inline]
    pub fn try_column(&self, row_group: usize, leaf: usize) -> Result<ColumnChunk<'a>> {
        match self.0 {
            FooterViewInner::Eager(f) => {
                let rg = f.row_groups().get(row_group).ok_or_else(|| {
                    ParquetError::invalid_input_fmt(format_args!(
                        "Row group {row_group} is out of bounds for {} row groups",
                        f.num_row_groups()
                    ))
                })?;
                rg.get_column(leaf)
                    .map(ColumnChunk::from_ref)
                    .ok_or_else(|| {
                        ParquetError::general_fmt(format_args!(
                            "Row group {row_group} has {} column chunks, the schema {} leaves",
                            rg.num_columns(),
                            f.schema().num_columns()
                        ))
                    })
            }
            FooterViewInner::Lazy(f) => f
                .decode_column(row_group, leaf)
                .map(ColumnChunk::from_owned),
        }
    }

    /// Extracts only the out-of-line page-index offset/length fields for
    /// `(row_group, leaf)` without decoding statistics or encodings in lazy
    /// mode.
    pub fn scan_page_index_locations(
        &self,
        row_group: usize,
        leaf: usize,
    ) -> Result<ChunkIndexLocations> {
        match self.0 {
            FooterViewInner::Eager(f) => {
                let Some(chunk) = f
                    .row_groups()
                    .get(row_group)
                    .and_then(|rg| rg.get_column(leaf))
                else {
                    return Ok(ChunkIndexLocations::default());
                };
                Ok(ChunkIndexLocations {
                    column_index_offset: chunk.column_index_offset(),
                    column_index_length: chunk.column_index_length(),
                    offset_index_offset: chunk.offset_index_offset(),
                    offset_index_length: chunk.offset_index_length(),
                })
            }
            FooterViewInner::Lazy(f) => f.scan_page_index_locations(row_group, leaf),
        }
    }

    /// Collects all recorded structure offsets within `1..=file_size`, sorted
    /// and deduplicated, without decoding chunk statistics or encodings in
    /// lazy mode.
    pub fn collect_structure_offsets(&self, file_size: u64) -> Result<Vec<u64>> {
        match self.0 {
            FooterViewInner::Eager(f) => {
                let mut offsets = Vec::new();
                let mut push = |raw: i64| {
                    if let Ok(o) = u64::try_from(raw)
                        && o > 0
                        && o <= file_size
                    {
                        offsets.push(o);
                    }
                };
                for rg in f.row_groups() {
                    for chunk in rg.chunks() {
                        push(chunk.data_page_offset());
                        if let Some(o) = chunk.dictionary_page_offset() {
                            push(o);
                        }
                        if let Some(o) = chunk.index_page_offset() {
                            push(o);
                        }
                        if let Some(o) = chunk.column_index_offset() {
                            push(o);
                        }
                        if let Some(o) = chunk.offset_index_offset() {
                            push(o);
                        }
                        if let Some(o) = chunk.bloom_filter_offset() {
                            push(o);
                        }
                    }
                }
                offsets.sort_unstable();
                offsets.dedup();
                Ok(offsets)
            }
            FooterViewInner::Lazy(f) => f.collect_structure_offsets(file_size),
        }
    }

    /// Returns the underlying [`DecodedFooter`] if this view is eager.
    #[inline]
    pub fn as_eager(&self) -> Option<&'a DecodedFooter> {
        match self.0 {
            FooterViewInner::Eager(f) => Some(f),
            FooterViewInner::Lazy(_) => None,
        }
    }

    /// Returns the underlying [`ThriftFooter`] if this view is lazy.
    #[inline]
    pub fn as_lazy(&self) -> Option<&'a ThriftFooter> {
        match self.0 {
            FooterViewInner::Eager(_) => None,
            FooterViewInner::Lazy(f) => Some(f),
        }
    }

    /// Whether this footer decodes column chunks lazily on demand.
    #[inline]
    pub fn is_lazy(&self) -> bool {
        matches!(self.0, FooterViewInner::Lazy(_))
    }

    /// Number of lazily decoded column chunks so far, or `None` when eager.
    #[inline]
    pub fn decoded_chunk_count(&self) -> Option<usize> {
        self.as_lazy().map(ThriftFooter::decoded_chunk_count)
    }
}

impl<'a> From<&'a DecodedFooter> for FooterView<'a> {
    #[inline]
    fn from(footer: &'a DecodedFooter) -> Self {
        Self::from_eager(footer)
    }
}

impl<'a> From<&'a ThriftFooter> for FooterView<'a> {
    #[inline]
    fn from(footer: &'a ThriftFooter) -> Self {
        Self::from_lazy(footer)
    }
}
