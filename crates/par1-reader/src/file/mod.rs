//! Opens Parquet metadata for reuse across scans.
//!
//! - Start with [`ParquetFile::open`] to read batches. The file pairs a
//!   [`ParquetFooter`] with an output [`IrSchema`] and a [`LeafMapping`]
//!   that connects output fields to stored columns.
//! - Start with [`ParquetFooter::open`] to inspect [`Column`] and [`RowGroup`]
//!   metadata before choosing an output schema. [`ParquetFile::from_footer`]
//!   adds the mapping without reading the footer again.
//! - If a writer or cache already gave you [`FileMetadata`], use
//!   [`ParquetFile::from_metadata`] to reuse its footer and page indexes.
//!
//! A [`ParquetFile`] holds no I/O handle. Clones share the metadata, so
//! each scan can select its own rows and columns.

pub(crate) mod footer;
pub(crate) mod page_index;
pub(crate) mod schema;
pub(crate) mod validate;

use std::sync::{Arc, Mutex, OnceLock};

use par1_format::errors::{ParquetError, Result};
pub use par1_format::metadata::ColumnChunk;
use par1_format::metadata::{FileMetadata, FileProperties, FooterView};
use par1_format::schema::SchemaDescriptor;
use par1_ir::pred::ColumnSelector;
use par1_ir::schema::IrSchema;
use par1_ir::schema::read::{
    HintSchema, SchemaMapping, parquet_to_requested_with_kv, parquet_to_schema,
    parquet_to_schema_with_hints,
};

pub use self::footer::{
    Column, ColumnChunksIter, ColumnsIter, ParquetFooter, RowGroup, RowGroupChunksIter,
    RowGroupsIter,
};
pub use self::page_index::{PageIndexKind, PageIndexProvider, SharedPageIndex, SparsePageIndex};
pub use self::schema::LeafMapping;
use self::schema::ir_options;
use crate::settings::SchemaOptions;

/// Single-flight cache for sorted structure offsets used by length-less Bloom
/// filter bounds. Fast-path lookups are lock-free; cold initialization runs
/// once across concurrent callers while allowing retries after errors.
#[derive(Debug, Default)]
struct BloomOffsetsCache {
    offsets: OnceLock<Arc<[u64]>>,
    init_lock: Mutex<()>,
}

impl BloomOffsetsCache {
    #[inline]
    fn get(&self) -> Option<&Arc<[u64]>> {
        self.offsets.get()
    }

    fn get_or_try_init(&self, build: impl FnOnce() -> Result<Arc<[u64]>>) -> Result<Arc<[u64]>> {
        if let Some(cached) = self.offsets.get() {
            return Ok(Arc::clone(cached));
        }
        let _guard = self.init_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = self.offsets.get() {
            return Ok(Arc::clone(cached));
        }
        let built = build()?;
        let stored = self.offsets.get_or_init(|| Arc::clone(&built));
        Ok(Arc::clone(stored))
    }
}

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
/// You can change the output schema while reusing the footer and page indexes.
///
/// - [`Self::with_schema_hint`] suggests types and metadata for fields with
///   matching names. Use [`Self::with_hint_schema`] when your source schema
///   also contains types that [`IrSchema`] cannot represent.
/// - [`Self::with_requested_schema`] specifies the fields, names, and types
///   the reader must produce. [`SchemaOptions::field_matching`] controls
///   how it finds each field.
#[derive(Debug, Clone)]
pub struct ParquetFile {
    footer: ParquetFooter,
    leaf_mapping: Arc<LeafMapping>,
    page_index: Option<Arc<dyn PageIndexProvider>>,
    schema_options: Arc<SchemaOptions>,
    bloom_offsets: Arc<BloomOffsetsCache>,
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
        Self::from_mapping(
            footer,
            mapping,
            None,
            Arc::new(options),
            Arc::new(BloomOffsetsCache::default()),
        )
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
        Self::from_mapping(
            footer,
            mapping,
            page_index,
            Arc::new(options),
            Arc::new(BloomOffsetsCache::default()),
        )
    }

    fn from_mapping(
        footer: ParquetFooter,
        mapping: SchemaMapping,
        page_index: Option<Arc<dyn PageIndexProvider>>,
        schema_options: Arc<SchemaOptions>,
        bloom_offsets: Arc<BloomOffsetsCache>,
    ) -> Result<Self> {
        Ok(Self {
            footer,
            leaf_mapping: Arc::new(LeafMapping::new(mapping)),
            page_index,
            schema_options,
            bloom_offsets,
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

    /// Sorted, deduplicated structure file offsets within `1..=file_size`,
    /// built on first use for length-less Bloom filter upper-bound checks and
    /// shared across clones of this [`ParquetFile`].
    pub(crate) fn bloom_structure_offsets(&self) -> Result<Arc<[u64]>> {
        self.bloom_offsets.get_or_try_init(|| {
            Ok(self
                .footer
                .view()
                .collect_structure_offsets(self.footer.file_size())?
                .into())
        })
    }

    #[cfg(test)]
    pub(crate) fn bloom_structure_offsets_cached(&self) -> bool {
        self.bloom_offsets.get().is_some()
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

    /// Resolves `selector` unambiguously to a single Parquet leaf column and
    /// returns a [`Column`] view across all row groups.
    #[inline]
    pub fn column(&self, selector: impl Into<ColumnSelector>) -> Result<Column<'_>> {
        self.footer.column(selector)
    }

    /// Iterates over every Parquet leaf column in schema order without decoding
    /// any column chunks.
    #[inline]
    pub fn columns(&self) -> ColumnsIter<'_> {
        self.footer.columns()
    }

    /// Returns a [`RowGroup`] view of row group `index`.
    #[inline]
    pub fn row_group(&self, index: usize) -> Result<RowGroup<'_>> {
        self.footer.row_group(index)
    }

    /// Iterates over every row group in file order without decoding any column
    /// chunks.
    #[inline]
    pub fn row_groups(&self) -> RowGroupsIter<'_> {
        self.footer.row_groups()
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

    /// Returns a new view of the file with the requested output schema.
    ///
    /// The reader matches each field against the original Parquet schema
    /// using [`SchemaOptions::field_matching`]. Missing or incompatible
    /// fields cause an error. The output follows the requested order and
    /// names, so [`Columns::Names`](crate::Columns::Names) and
    /// [`ColumnSelector::Name`] use the new names.
    ///
    /// This reuses the footer and page indexes. Inference hints do not
    /// apply. Use [`Self::with_schema_hint`] for optional preferences.
    pub fn with_requested_schema(&self, schema: &IrSchema) -> Result<Self> {
        self.remap(parquet_to_requested_with_kv(
            self.parquet_schema(),
            self.footer.properties().key_value_metadata(),
            schema,
            self.schema_options.field_matching(),
        )?)
    }

    /// Suggests types and metadata for file fields while preserving their
    /// names, order, and nesting.
    ///
    /// Fields match by unique name at the root and inside each struct.
    /// For example, a hint for `city` still applies if the hint also contains
    /// a field missing from this file. Unmatched, ambiguous, or incompatible
    /// hints leave the default mapping in place.
    ///
    /// Each call starts from the Parquet schema and replaces earlier hints.
    /// Parquet metadata takes precedence. The returned file shares the footer
    /// and page indexes and keeps its [`SchemaOptions`].
    pub fn with_schema_hint(&self, hint: &IrSchema) -> Result<Self> {
        let hint = HintSchema::from(hint);
        self.with_layered_hints(None, Some(&hint))
    }

    /// Applies the same matching rules as [`Self::with_schema_hint`] to
    /// a [`HintSchema`]. Use this when the source schema includes types
    /// that [`IrSchema`] cannot represent. Unsupported fields are skipped
    /// without losing the hints for their siblings.
    pub fn with_hint_schema(&self, hint: &HintSchema) -> Result<Self> {
        self.with_layered_hints(None, Some(hint))
    }

    /// Infers a fresh mapping from the footer and both hints. Compatible
    /// explicit fields take precedence over embedded fields. The reader
    /// then applies the file's [`SchemaOptions`].
    #[doc(hidden)]
    pub fn with_layered_hints(
        &self,
        embedded: Option<&HintSchema>,
        explicit: Option<&HintSchema>,
    ) -> Result<Self> {
        self.remap(parquet_to_schema_with_hints(
            self.footer.schema(),
            self.footer.properties().key_value_metadata(),
            &ir_options(&self.schema_options),
            embedded,
            explicit,
        )?)
    }

    fn remap(&self, mapping: SchemaMapping) -> Result<Self> {
        Self::from_mapping(
            self.footer.clone(),
            mapping,
            self.page_index.clone(),
            Arc::clone(&self.schema_options),
            Arc::clone(&self.bloom_offsets),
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
    /// shared Bloom boundary table (if initialized), and attached page index.
    pub fn memory_size(&self) -> usize {
        let page_index = self.page_index.as_ref().map_or(0, |p| p.memory_size());
        let bloom_offsets = self
            .bloom_offsets
            .get()
            .map_or(0, |o| size_of_val(o.as_ref()));
        self.footer.memory_size()
            + self.leaf_mapping.mapping().heap_size()
            + self.leaf_mapping.lookup_heap_size()
            + size_of::<SchemaOptions>()
            + bloom_offsets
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
