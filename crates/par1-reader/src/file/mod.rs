//! Opened Parquet file metadata shared across scans ([`ParquetFile`],
//! [`ParquetFooter`], [`LeafMapping`], and [`PageIndexProvider`]).
//!
//! Opening a file through [`ParquetFile::open`], [`ParquetFile::open_async`],
//! or [`MetadataLoader`](crate::MetadataLoader) parses its footer under
//! [`OpenOptions`](crate::OpenOptions) and [`SchemaOptions`] into an immutable
//! [`ParquetFile`] holding the shared [`ParquetFooter`], mapped native
//! [`IrSchema`], [`LeafMapping`], file length bound, and optional
//! [`PageIndexProvider`]. [`ParquetFile`] holds no I/O handle and clones
//! cheaply across concurrent reads, with remapping helpers for requested
//! schemas and type hints.
//!
//! Callers that want only the Parquet footer without native [`IrSchema`]
//! mapping or page-index loading can open a [`ParquetFooter`] via
//! [`ParquetFooter::open`], [`ParquetFooter::open_async`], or
//! [`ParquetFooter::metadata_loader`], and promote it into a [`ParquetFile`]
//! with zero extra I/O via [`ParquetFile::from_footer`].
//!
//! Callers that already hold a [`FileMetadata`] (for example from a writer's
//! `finish` / `finish_into_inner` or a metadata cache) can construct a
//! [`ParquetFile`] directly via [`ParquetFile::from_metadata`], reusing both
//! the footer and any attached page indexes without re-reading or copying.

pub(crate) mod footer;
pub(crate) mod page_index;
pub(crate) mod schema;
pub(crate) mod validate;

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
pub use par1_format::metadata::ColumnChunk;
use par1_format::metadata::{FileMetadata, FileProperties, FooterView};
use par1_format::schema::SchemaDescriptor;
use par1_ir::schema::IrSchema;
use par1_ir::schema::read::{HintSchema, SchemaMapping, parquet_to_requested, parquet_to_schema};

pub use self::footer::ParquetFooter;
pub use self::page_index::{PageIndexKind, PageIndexProvider, SharedPageIndex, SparsePageIndex};
pub use self::schema::LeafMapping;
use self::schema::ir_options;
use crate::settings::SchemaOptions;

/// Shared metadata of an opened Parquet file: its parsed footer, mapped native
/// [`IrSchema`], [`LeafMapping`], file length bound, and optional
/// [`PageIndexProvider`].
///
/// Holds no I/O handle and clones cheaply via reference counts, so it can live
/// in a metadata cache and serve many concurrent reads. Open one from a source
/// with [`ParquetFile::open`] or [`ParquetFile::open_async`], drive a
/// [`MetadataLoader`](crate::MetadataLoader) directly, promote an already
/// opened [`ParquetFooter`] via [`Self::from_footer`], or build from an
/// existing [`FileMetadata`] (such as the value returned by a writer) via
/// [`Self::from_metadata`].
///
/// To adapt the output schema after opening without re-parsing the footer or
/// dropping attached page indexes:
///
/// - [`Self::with_requested_schema`] maps the file onto a caller-defined
///   output [`IrSchema`] using [`SchemaOptions::field_matching`], renaming or
///   omitting fields as requested.
/// - [`Self::with_schema_hint`] preserves the file's Parquet schema structure
///   while using an [`IrSchema`] as a non-binding type hint on compatible
///   leaves (ignoring incompatible hints).
/// - [`Self::with_hint_schema`] works like [`Self::with_schema_hint`] using a
///   lossless [`HintSchema`] so adapters can ignore unsupported subtrees while
///   keeping hints on sibling fields.
#[derive(Debug, Clone)]
pub struct ParquetFile {
    footer: ParquetFooter,
    leaf_mapping: Arc<LeafMapping>,
    page_index: Option<Arc<dyn PageIndexProvider>>,
    schema_options: Arc<SchemaOptions>,
}

impl ParquetFile {
    /// Builds a [`ParquetFile`] from an already opened [`ParquetFooter`],
    /// mapping Parquet types under `options` with zero extra I/O.
    ///
    /// Embedded `ARROW:schema` key-value metadata is ignored; call
    /// [`Self::with_schema_hint`], [`Self::with_hint_schema`], or
    /// [`Self::with_requested_schema`] on the result to apply explicit schema
    /// hints or a requested output schema.
    pub fn from_footer(footer: ParquetFooter, options: SchemaOptions) -> Result<Self> {
        let key_values = footer.properties().key_value_metadata();
        let mapping = parquet_to_schema(footer.schema(), key_values, &ir_options(&options), None)?;
        Self::from_mapping(footer, mapping, None, Arc::new(options))
    }

    /// Builds a [`ParquetFile`] from an existing [`FileMetadata`] (for example
    /// returned by a writer or decoded from cache) for a file of `file_size`
    /// bytes, mapping Parquet types under `options`.
    ///
    /// Shares the underlying [`DecodedFooter`](par1_format::metadata::DecodedFooter)
    /// and, when `metadata.page_indexes()` is non-empty, validates its
    /// `(row_group, leaf)` dimensions against the footer and connects it
    /// directly as the file's [`PageIndexProvider`] without copying tables.
    ///
    /// Embedded `ARROW:schema` key-value metadata is ignored; call
    /// [`Self::with_schema_hint`] or [`Self::with_hint_schema`] to apply
    /// explicit schema hints.
    ///
    /// `file_size` is the length of the file the metadata belongs to: every
    /// byte range requested by readers is checked against it (see
    /// [`Self::file_size`]), so a wrong size makes valid reads fail rather than
    /// reading past the end.
    pub fn from_metadata(
        metadata: FileMetadata,
        file_size: u64,
        options: SchemaOptions,
    ) -> Result<Self> {
        let (footer, page_indexes) = metadata.into_parts();
        let expected_rgs = footer.num_row_groups();
        let expected_cols = footer.schema().num_columns();
        if let Some(ci) = page_indexes.column_indexes()
            && (ci.num_row_groups() != expected_rgs || ci.num_columns() != expected_cols)
        {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Column index dimensions ({} row groups x {} columns) do not match footer ({expected_rgs} row groups x {expected_cols} columns)",
                ci.num_row_groups(),
                ci.num_columns(),
            )));
        }
        if let Some(oi) = page_indexes.offset_indexes()
            && (oi.num_row_groups() != expected_rgs || oi.num_columns() != expected_cols)
        {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Offset index dimensions ({} row groups x {} columns) do not match footer ({expected_rgs} row groups x {expected_cols} columns)",
                oi.num_row_groups(),
                oi.num_columns(),
            )));
        }
        let page_index: Option<Arc<dyn PageIndexProvider>> = if page_indexes.is_empty() {
            None
        } else {
            Some(Arc::new(page_indexes))
        };
        let footer = ParquetFooter::from_decoded(footer, file_size);
        let key_values = footer.properties().key_value_metadata();
        let mapping = parquet_to_schema(footer.schema(), key_values, &ir_options(&options), None)?;
        Self::from_mapping(footer, mapping, page_index, Arc::new(options))
    }

    fn from_mapping(
        footer: ParquetFooter,
        mapping: SchemaMapping,
        page_index: Option<Arc<dyn PageIndexProvider>>,
        schema_options: Arc<SchemaOptions>,
    ) -> Result<Self> {
        Ok(Self {
            footer,
            leaf_mapping: Arc::new(LeafMapping::new(mapping)),
            page_index,
            schema_options,
        })
    }

    /// The shared [`ParquetFooter`] backing this file.
    #[inline]
    pub fn footer(&self) -> &ParquetFooter {
        &self.footer
    }

    /// Borrowed low-level [`FooterView`] for internal reader and pruning code.
    #[inline]
    pub(crate) fn footer_view(&self) -> FooterView<'_> {
        self.footer.view()
    }

    /// File-level footer properties (version, total rows, writer string,
    /// key-value metadata, and column sort orders).
    #[inline]
    pub fn properties(&self) -> &FileProperties {
        self.footer.properties()
    }

    /// Total row count recorded in the footer.
    #[inline]
    pub fn num_rows(&self) -> i64 {
        self.footer.num_rows()
    }

    /// Number of row groups recorded in the footer.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        self.footer.num_row_groups()
    }

    /// Number of leaf columns in the Parquet schema.
    #[inline]
    pub fn num_columns(&self) -> usize {
        self.footer.num_columns()
    }

    /// The Parquet schema.
    #[inline]
    pub fn parquet_schema(&self) -> &SchemaDescriptor {
        self.footer.schema()
    }

    /// The native schema of a read of every mapped column.
    #[inline]
    pub fn schema(&self) -> &Arc<IrSchema> {
        self.leaf_mapping.mapping().schema()
    }

    /// The mapping between native fields and Parquet leaf columns.
    #[inline]
    pub fn leaf_mapping(&self) -> &LeafMapping {
        &self.leaf_mapping
    }

    /// The attached [`PageIndexProvider`], if loaded or supplied.
    #[inline]
    pub fn page_index(&self) -> Option<&Arc<dyn PageIndexProvider>> {
        self.page_index.as_ref()
    }

    /// Returns a clone with `provider` attached as its [`PageIndexProvider`];
    /// nothing else is copied or derived again.
    pub fn with_page_index(&self, provider: Arc<dyn PageIndexProvider>) -> Self {
        Self {
            page_index: Some(provider),
            ..self.clone()
        }
    }

    /// Remaps the file onto a caller-defined output [`IrSchema`], keeping its
    /// footer and page indexes.
    ///
    /// Matches requested fields against the Parquet schema using
    /// [`SchemaOptions::field_matching`]. Fields omitted from `schema` are not
    /// read, and renamed fields take the names from `schema` for
    /// [`Projection::Names`](crate::Projection::Names) and
    /// [`ColumnSelector::Name`](crate::ColumnSelector::Name).
    pub fn with_requested_schema(&self, schema: &IrSchema) -> Result<Self> {
        self.remap(parquet_to_requested(
            self.parquet_schema(),
            schema,
            self.schema_options.field_matching(),
        )?)
    }

    /// Remaps the file's Parquet schema using `hint` as a non-binding native
    /// type hint, ignoring incompatible hints and retaining the footer, page
    /// indexes, and [`SchemaOptions`].
    pub fn with_schema_hint(&self, hint: &IrSchema) -> Result<Self> {
        let hint = HintSchema::from(hint);
        self.remap(parquet_to_schema(
            self.footer.schema(),
            self.footer.properties().key_value_metadata(),
            &ir_options(&self.schema_options),
            Some(&hint),
        )?)
    }

    /// Remaps the file's Parquet schema using a lossless [`HintSchema`],
    /// ignoring unsupported subtrees while retaining hints on sibling fields,
    /// along with the footer, page indexes, and [`SchemaOptions`].
    pub fn with_hint_schema(&self, hint: &HintSchema) -> Result<Self> {
        self.remap(parquet_to_schema(
            self.footer.schema(),
            self.footer.properties().key_value_metadata(),
            &ir_options(&self.schema_options),
            Some(hint),
        )?)
    }

    fn remap(&self, mapping: SchemaMapping) -> Result<Self> {
        Self::from_mapping(
            self.footer.clone(),
            mapping,
            self.page_index.clone(),
            Arc::clone(&self.schema_options),
        )
    }

    /// The length of the file in bytes, as [`ParquetFile::open`],
    /// [`ParquetFile::open_async`], a [`MetadataLoader`](crate::MetadataLoader),
    /// [`Self::from_footer`], or [`Self::from_metadata`] provided it.
    ///
    /// Every byte range requested by readers and index loaders is checked
    /// against this length before any I/O.
    #[inline]
    pub fn file_size(&self) -> u64 {
        self.footer.file_size()
    }

    /// The options the schema was mapped with.
    #[inline]
    pub(crate) fn schema_options(&self) -> &SchemaOptions {
        &self.schema_options
    }

    /// Approximate heap bytes retained by this file metadata: footer, mapping,
    /// and attached page index.
    pub fn memory_size(&self) -> usize {
        let page_index = self.page_index.as_ref().map_or(0, |p| p.memory_size());
        self.footer.memory_size()
            + self.leaf_mapping.mapping().heap_size()
            + self.leaf_mapping.lookup_heap_size()
            + size_of::<SchemaOptions>()
            + page_index
    }
}

impl AsRef<Self> for ParquetFile {
    #[inline]
    fn as_ref(&self) -> &Self {
        self
    }
}

#[cfg(test)]
mod tests;
