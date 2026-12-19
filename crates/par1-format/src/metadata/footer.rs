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

use super::{KeyValue, PageIndexSet, RowGroupMetadata, WriterVersion};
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
