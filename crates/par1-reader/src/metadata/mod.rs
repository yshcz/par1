//! File opening, schema mapping, and metadata loaders.
//!
//! [`ReaderMetadata`] holds the parsed Parquet footer, derived Arrow schema,
//! [`LeafMapping`], and optional page indexes; it is cheap to clone and share
//! across reads. [`MetadataDecoder`], [`PageIndexLoader`], and
//! [`BloomFilterLoader`] fetch and decode footer/index structures incrementally
//! using the same [`IoRequest`] protocol as [`FileDecoder`](crate::FileDecoder),
//! while [`OpenConfig`] and [`SchemaOptions`] control how files and schemas are
//! interpreted.

pub(crate) mod validate;
pub(crate) mod value_types;

use std::collections::HashMap;
use std::io;
use std::ops::Range;
use std::sync::Arc;

use arrow_schema::{FieldRef, Schema, SchemaRef, TimeUnit};
use bytes::Bytes;
use par1_arrow::schema::{
    ARROW_SCHEMA_META_KEY, ArrowSchemaMapping, ParquetField, ParquetFieldKind, decode_arrow_schema,
};
use par1_arrow::{schema_from_arrow, schema_hint};
use par1_format::bloom_filter::{BITSET_MAX_LENGTH, BloomFilterHeader, Sbbf};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{
    ColumnChunkMetaData, ColumnIndex, FOOTER_TAIL_LEN, FooterLocation, MetadataOptions,
    OffsetIndex, PARQUET_MAGIC, PageLocation, ParquetMetaData, column_index_range, locate_footer,
    offset_index_range, read_file_metadata, read_leaf_column_index, read_offset_index,
};
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor, Type};
use par1_ir::schema::{self as ir, Field, Schema as IrSchema};

use crate::schema::{
    SchemaMapping, SchemaOptions as IrOptions, parquet_to_requested, parquet_to_schema,
};

pub use crate::column::Utf8Mode;
use crate::io::{
    IoBudget, IoHints, IoIntent, IoRequest, RangeKind, ReadAt, RequestId, Requester, SyncDispatcher,
};
use crate::settings::{Projection, resolve_projection};

/// Maps names, paths and Parquet `field_id`s to Parquet leaf column
/// indices, and leaves to their Arrow fields, for one file.
///
/// The words mean what they mean everywhere in this crate
/// ([`Projection`], [`ColumnTarget`](crate::ColumnTarget)):
///
/// - a *name* is the name of a top-level field of the Arrow schema of the
///   metadata ([`ReaderMetadata::arrow_schema`]), which is the Parquet name
///   unless a requested schema
///   ([`ReaderMetadata::with_requested_schema`]) renamed it. With
///   [`FieldMatching::Position`] and a requested schema that calls column
///   `c0` `a`, the name is `a`, and `c0` names nothing;
/// - a *path* is a Parquet column path, one Parquet name per level, the
///   `list` and `element` levels of a list included;
/// - a *field id* is a Parquet `field_id`.
///
/// A leaf the Arrow schema does not read (one a requested schema left out)
/// has no name and no Arrow field, but is still found by path and field
/// id.
#[derive(Debug, Clone)]
pub struct LeafMapping {
    mapping: SchemaMapping,
    arrow_mapping: ArrowSchemaMapping,
    /// Top-level flat fields, sorted by name and then index.
    by_name: Vec<usize>,
}

impl LeafMapping {
    fn new(mapping: SchemaMapping) -> Result<Self> {
        let arrow_mapping = ArrowSchemaMapping::from_native(
            mapping.schema(),
            mapping.fields(),
            mapping.num_parquet_leaves(),
            Arc::clone(mapping.lookup()),
        )?;
        let fields = mapping.fields();
        let mut by_name: Vec<usize> = fields
            .iter()
            .enumerate()
            .filter(|(_, field)| matches!(field.kind(), ir::ParquetFieldKind::Primitive { .. }))
            .map(|(root, _)| root)
            .collect();
        // Stable: the roots of one name stay in schema order.
        by_name.sort_by(|&a, &b| fields[a].field().name().cmp(fields[b].field().name()));
        Ok(Self {
            mapping,
            arrow_mapping,
            by_name,
        })
    }

    /// Temporary view for consumers still using Arrow fields.
    pub(crate) fn arrow_mapping(&self) -> &ArrowSchemaMapping {
        &self.arrow_mapping
    }

    /// The mapped native schema and assembly trees used by the planner.
    pub(crate) fn mapping(&self) -> &SchemaMapping {
        &self.mapping
    }

    /// The heap bytes of the name lookup.
    pub(crate) fn lookup_heap_size(&self) -> usize {
        size_of_val(self.by_name.as_slice())
    }

    /// The leaf of the top-level field `name` of the Arrow schema, if it is
    /// a flat (primitive) column; the first in schema order if a corrupt
    /// schema has several. `name` is the Arrow name: the one a requested
    /// schema gave, not the Parquet name it renamed.
    pub fn leaf_for_name(&self, name: &str) -> Option<usize> {
        let fields = self.mapping.fields();
        let name_of = |root: usize| fields.get(root).map(|f| f.field().name());
        let at = self
            .by_name
            .partition_point(|&root| name_of(root).is_some_and(|n| n < name));
        let root = *self.by_name.get(at)?;
        if name_of(root) != Some(name) {
            return None;
        }
        match fields.get(root)?.kind() {
            ir::ParquetFieldKind::Primitive { leaf } => Some(*leaf),
            _ => None,
        }
    }

    /// The leaf at `path`, one name per level; the first in schema order if
    /// a corrupt schema has several.
    pub fn leaf_for_path(&self, path: &[&str]) -> Option<usize> {
        self.mapping.leaf_for_path(path)
    }

    /// The leaf with Parquet `field_id`; the first in schema order if
    /// several have it.
    pub fn leaf_for_field_id(&self, field_id: i32) -> Option<usize> {
        self.mapping.leaf_for_field_id(field_id)
    }

    /// The Arrow field leaf `leaf` is read as (for a list of integers, its
    /// element field); `None` for a leaf that does not exist or that the
    /// Arrow schema does not read.
    pub fn arrow_field_for_leaf(&self, leaf: usize) -> Option<&FieldRef> {
        self.arrow_mapping.field_for_leaf(leaf)
    }

    /// The native field leaf `leaf` is read as, if this mapping reads it.
    pub fn field_for_leaf(&self, leaf: usize) -> Option<&Field> {
        self.mapping.field_for_leaf(leaf)
    }

    /// The leaves `projection` selects, sorted and without repeats, for
    /// [`Projection::Leaves`]. Fails if it names a field, a path, a field id
    /// or a leaf that does not exist or that the Arrow schema does not read.
    ///
    /// The leaves are those the read decodes: selecting a leaf of a map
    /// also selects its whole key, and its whole value if no leaf of the
    /// value is selected.
    pub fn resolve_projection(&self, projection: &Projection) -> Result<Vec<usize>> {
        Ok(resolve_projection(self.mapping(), projection)?.leaves)
    }
}

/// Whether opening a file loads its page index.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PageIndexPolicy {
    /// Not on open; a [`PageIndexLoader`] can load parts of it later.
    #[default]
    Skip,
    /// The column and offset indexes of every column chunk that records
    /// them; one that is invalid, or whose read fails, is left out, and so
    /// is the page index if no index is left.
    Optional,
    /// As [`Self::Optional`], but the open fails if no column chunk records
    /// an index, or a recorded one is invalid or its read fails.
    Required,
}

/// How the fields of a requested schema find their Parquet columns.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FieldMatching {
    /// By name.
    #[default]
    Name,
    /// By Parquet `field_id` (the `PARQUET:field_id` metadata of the Arrow
    /// field), for table formats that rename columns.
    FieldId,
    /// By position.
    Position,
}

/// How Parquet types map to Arrow types.
///
/// Start from the default and change fields:
///
/// ```
/// # use par1_reader::SchemaOptions;
/// let mut options = SchemaOptions::default();
/// options.force_view_types = true;
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SchemaOptions {
    /// Follow the Arrow schema embedded in the file's `ARROW:schema`
    /// metadata, when there is one (default: `true`).
    pub use_embedded_arrow_schema: bool,
    /// Read strings and binaries as `Utf8View` and `BinaryView` (default:
    /// `false`).
    pub force_view_types: bool,
    /// Read a `BYTE_ARRAY` without a string annotation as a string, checked
    /// by [`Self::utf8_mode`] (default: `false`).
    pub binary_as_string: bool,
    /// How strings are checked (default: [`Utf8Mode::Strict`]).
    pub utf8_mode: Utf8Mode,
    /// The unit of `INT96` timestamps (default: nanoseconds).
    ///
    /// With this default and no [`Self::int96_timezone`], an embedded Arrow
    /// schema chooses the type of each `INT96` leaf (arrow-rs writes
    /// microseconds as such a hint), else it is `Timestamp(Nanosecond,
    /// None)`; any other unit or a timezone applies to every `INT96` leaf,
    /// over the embedded schema.
    pub int96_time_unit: TimeUnit,
    /// The timezone of `INT96` timestamps (default: none); see
    /// [`Self::int96_time_unit`]. The values are not shifted.
    pub int96_timezone: Option<Arc<str>>,
    /// How a requested schema is matched (default: [`FieldMatching::Name`]).
    pub field_matching: FieldMatching,
}

impl Default for SchemaOptions {
    fn default() -> Self {
        Self {
            use_embedded_arrow_schema: true,
            force_view_types: false,
            binary_as_string: false,
            utf8_mode: Utf8Mode::Strict,
            int96_time_unit: TimeUnit::Nanosecond,
            int96_timezone: None,
            field_matching: FieldMatching::Name,
        }
    }
}

/// How a file is opened.
///
/// Start from the default and change fields:
///
/// ```
/// # use par1_reader::{OpenConfig, PageIndexPolicy};
/// let mut options = OpenConfig::default();
/// options.page_index = PageIndexPolicy::Optional;
/// ```
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct OpenConfig {
    /// The file's length, if known (from a listing): saves
    /// [`ReaderMetadata::open`] asking the source. A [`MetadataDecoder`]
    /// takes the length as an argument instead.
    pub file_size: Option<u64>,
    /// The length of the first read of the file's tail, instead of the
    /// source's [`footer_prefetch`](crate::IoHints::footer_prefetch); the
    /// footer's exact length, if known, saves a second read.
    pub footer_size_hint: Option<u64>,
    /// The footer fields to leave out.
    pub metadata: MetadataOptions,
    /// Whether the page index is loaded on open.
    pub page_index: PageIndexPolicy,
    /// How the schema is mapped.
    pub schema: SchemaOptions,
}

/// Lookup interface for Parquet page indexes (`ColumnIndex` and `OffsetIndex`)
/// keyed by `(row_group, leaf_column)`.
///
/// [`ReaderMetadata`] keeps the page index separate from [`ParquetMetaData`] so
/// a cached footer can be paired with lazily loaded indexes via
/// [`ReaderMetadata::with_page_index`] without copying the footer. Lookups
/// return [`Arc`] handles so implementations backed by a shared or locked cache
/// can release locks and evict entries while a read is still in flight.
/// [`ParquetPageIndex`] is the built-in sparse in-memory implementation.
pub trait PageIndexProvider: std::fmt::Debug + Send + Sync {
    /// Whether any column index is present.
    fn has_column_indexes(&self) -> bool;

    /// Whether any offset index is present.
    fn has_offset_indexes(&self) -> bool;

    /// The column index of leaf `column` of `row_group`, if present.
    fn column_index(&self, row_group: usize, column: usize) -> Option<Arc<ColumnIndex>>;

    /// The offset index of leaf `column` of `row_group`, if present.
    fn offset_index(&self, row_group: usize, column: usize) -> Option<Arc<OffsetIndex>>;

    /// The heap bytes it holds, about, for cache accounting.
    fn memory_size(&self) -> usize;
}

/// The page indexes a [`PageIndexLoader`] loaded: any subset of the
/// `(row group, leaf column)` pairs of a file.
#[derive(Debug, Clone, Default)]
pub struct ParquetPageIndex {
    column_indexes: HashMap<(usize, usize), Arc<ColumnIndex>>,
    offset_indexes: HashMap<(usize, usize), Arc<OffsetIndex>>,
    memory_size: usize,
}

impl PageIndexProvider for ParquetPageIndex {
    fn has_column_indexes(&self) -> bool {
        !self.column_indexes.is_empty()
    }

    fn has_offset_indexes(&self) -> bool {
        !self.offset_indexes.is_empty()
    }

    fn column_index(&self, row_group: usize, column: usize) -> Option<Arc<ColumnIndex>> {
        self.column_indexes.get(&(row_group, column)).cloned()
    }

    fn offset_index(&self, row_group: usize, column: usize) -> Option<Arc<OffsetIndex>> {
        self.offset_indexes.get(&(row_group, column)).cloned()
    }

    fn memory_size(&self) -> usize {
        self.memory_size
    }
}

/// The metadata of an opened file: its footer, its Arrow schema, the
/// mapping between the two, and the page index if loaded.
///
/// It holds no I/O handle, and cloning it is cheap (reference counts), so
/// that it can live in a metadata cache and serve many reads.
#[derive(Debug, Clone)]
pub struct ReaderMetadata {
    parquet: Arc<ParquetMetaData>,
    leaf_mapping: Arc<LeafMapping>,
    page_index: Option<Arc<dyn PageIndexProvider>>,
    schema_options: Arc<SchemaOptions>,
    file_size: u64,
}

impl ReaderMetadata {
    /// The reader metadata of a footer parsed already, from a file of
    /// `file_size` bytes, with the Arrow schema `options` give. Fails if the
    /// schema cannot be mapped to Arrow.
    ///
    /// `file_size` is the length of the file the footer was read from: a
    /// read checks every byte range it asks for against it (see
    /// [`Self::file_size`]), so a wrong size makes valid reads fail, never
    /// reads past it.
    ///
    /// A page index in `parquet` itself
    /// ([`ParquetMetaData::column_index`]) is not used: attach one with
    /// [`Self::with_page_index`].
    pub fn try_new(
        parquet: Arc<ParquetMetaData>,
        file_size: u64,
        options: SchemaOptions,
    ) -> Result<Self> {
        let file = &parquet.file_metadata;
        let key_values = file.key_value_metadata.as_deref();
        let hint = options
            .use_embedded_arrow_schema
            .then(|| {
                let value = key_values?
                    .iter()
                    .rfind(|kv| kv.key == ARROW_SCHEMA_META_KEY && kv.value.is_some())?
                    .value
                    .as_deref()?;
                let schema = decode_arrow_schema(value).ok()?;
                schema_hint(&schema).ok()
            })
            .flatten();
        let mapping = parquet_to_schema(
            &file.schema_descr,
            key_values,
            &ir_options(&options),
            hint.as_ref(),
        )?;
        Self::from_mapping(parquet, file_size, mapping, None, Arc::new(options))
    }

    fn from_mapping(
        parquet: Arc<ParquetMetaData>,
        file_size: u64,
        mapping: SchemaMapping,
        page_index: Option<Arc<dyn PageIndexProvider>>,
        schema_options: Arc<SchemaOptions>,
    ) -> Result<Self> {
        Ok(Self {
            parquet,
            leaf_mapping: Arc::new(LeafMapping::new(mapping)?),
            page_index,
            schema_options,
            file_size,
        })
    }

    /// Opens `source`: reads and parses its footer, and its page index if
    /// `options` say so. Fails on an I/O error or an invalid footer.
    ///
    /// The file's length is [`OpenConfig::file_size`], or else
    /// [`ReadAt::size`]; the first tail read is
    /// [`OpenConfig::footer_size_hint`] bytes, or else the source's
    /// [`IoHints::footer_prefetch`](crate::IoHints::footer_prefetch). The
    /// reads go through an
    /// [`IoScheduler`](crate::IoScheduler) with the source's hints.
    pub fn open<R: ReadAt + ?Sized>(source: &R, options: OpenConfig) -> Result<Self> {
        let file_size = match options.file_size {
            Some(size) => size,
            None => source.size()?,
        };
        let hints = source.hints();
        let footer_size_hint = options.footer_size_hint.or(Some(hints.footer_prefetch));
        let mut decoder = MetadataDecoder::new(
            file_size,
            OpenConfig {
                footer_size_hint,
                ..options
            },
        );
        let mut dispatcher = SyncDispatcher::new(hints, IoBudget::default());
        loop {
            if let Some(metadata) = decoder.poll_metadata()? {
                return Ok(metadata);
            }
            dispatcher.round(source, &mut decoder)?;
        }
    }

    /// The Parquet metadata.
    pub fn parquet_metadata(&self) -> &Arc<ParquetMetaData> {
        &self.parquet
    }

    /// The Parquet schema.
    pub fn parquet_schema(&self) -> &SchemaDescriptor {
        &self.parquet.file_metadata.schema_descr
    }

    /// The Arrow schema of a read of every column.
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.leaf_mapping.arrow_mapping().schema()
    }

    /// The native schema of a read of every mapped column.
    pub fn schema(&self) -> &Arc<IrSchema> {
        self.leaf_mapping.mapping.schema()
    }

    /// The mapping between Arrow fields and Parquet leaf columns.
    pub fn leaf_mapping(&self) -> &LeafMapping {
        &self.leaf_mapping
    }

    /// The page index, if loaded.
    pub fn page_index(&self) -> Option<&Arc<dyn PageIndexProvider>> {
        self.page_index.as_ref()
    }

    /// The same metadata with `provider` as its page index; nothing else is
    /// copied or derived again.
    pub fn with_page_index(&self, provider: Arc<dyn PageIndexProvider>) -> Self {
        Self {
            page_index: Some(provider),
            ..self.clone()
        }
    }

    /// The same metadata with `schema` as its Arrow schema: other leaf types
    /// (views, dictionaries, an `INT96` unit, binary as string), field
    /// nullability and metadata, matched by
    /// [`SchemaOptions::field_matching`]. Fails if a field does not match a
    /// column, or its type cannot be read from the column's type. The
    /// Parquet metadata is not copied.
    ///
    /// The types are those of `schema`: the type options of
    /// [`SchemaOptions`] and an embedded Arrow schema do not apply. Columns
    /// `schema` does not name are not read. The page index is kept.
    pub fn with_requested_schema(&self, schema: SchemaRef) -> Result<Self> {
        let requested = schema_from_arrow(&schema).map_err(|error| match error {
            ParquetError::NYI(reason) => ParquetError::InvalidInput(format!(
                "Requested schema cannot be read from Parquet: {reason}"
            )),
            other => other,
        })?;
        self.with_requested_ir_schema(&requested)
    }

    /// Remaps the file to a requested native schema, keeping its footer and
    /// page indexes. Matching uses [`SchemaOptions::field_matching`].
    pub fn with_requested_ir_schema(&self, schema: &IrSchema) -> Result<Self> {
        let matching = match self.schema_options.field_matching {
            FieldMatching::Name => ir::FieldMatching::Name,
            FieldMatching::FieldId => ir::FieldMatching::FieldId,
            FieldMatching::Position => ir::FieldMatching::Position,
        };
        self.remap(parquet_to_requested(
            self.parquet_schema(),
            schema,
            matching,
        )?)
    }

    /// Remaps the file with a native type hint, ignoring incompatible hints
    /// and retaining the footer, page indexes and mapping options.
    pub fn with_schema_hint(&self, hint: &IrSchema) -> Result<Self> {
        let file = &self.parquet.file_metadata;
        self.remap(parquet_to_schema(
            &file.schema_descr,
            file.key_value_metadata.as_deref(),
            &ir_options(&self.schema_options),
            Some(hint),
        )?)
    }

    fn remap(&self, mapping: SchemaMapping) -> Result<Self> {
        Self::from_mapping(
            Arc::clone(&self.parquet),
            self.file_size,
            mapping,
            self.page_index.clone(),
            Arc::clone(&self.schema_options),
        )
    }

    /// The length of the file in bytes, as [`Self::open`], a
    /// [`MetadataDecoder`] or the caller of [`Self::try_new`] gave it.
    ///
    /// A read checks every byte range it asks for against it: a column
    /// chunk, or the projected column chunks of a row group together, that
    /// do not fit in the file are an error before any I/O, and so is a page
    /// index range of a [`PageIndexLoader`].
    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    /// The options the schema was mapped with.
    pub(crate) fn schema_options(&self) -> &SchemaOptions {
        &self.schema_options
    }

    /// The heap bytes it holds, about: footer, mapping and page index.
    ///
    /// Everything it refers to counts, shared with clones or not.
    pub fn memory_size(&self) -> usize {
        let page_index = self.page_index.as_ref().map_or(0, |p| p.memory_size());
        size_of::<ParquetMetaData>()
            + parquet_metadata_heap_size(&self.parquet)
            + schema_heap_size(self.arrow_schema())
            + mapping_heap_size(self.leaf_mapping.arrow_mapping(), self.parquet_schema())
            + native_mapping_heap_size(&self.leaf_mapping.mapping)
            + self.leaf_mapping.lookup_heap_size()
            + size_of::<SchemaOptions>()
            + page_index
    }
}

fn ir_options(options: &SchemaOptions) -> IrOptions {
    IrOptions {
        force_view_types: options.force_view_types,
        binary_as_string: options.binary_as_string,
        int96_time_unit: match options.int96_time_unit {
            TimeUnit::Second => ir::TimeUnit::Second,
            TimeUnit::Millisecond => ir::TimeUnit::Millisecond,
            TimeUnit::Microsecond => ir::TimeUnit::Microsecond,
            TimeUnit::Nanosecond => ir::TimeUnit::Nanosecond,
        },
        int96_timezone: options.int96_timezone.clone(),
    }
}

/// The heap bytes of `metadata`, about.
fn parquet_metadata_heap_size(metadata: &ParquetMetaData) -> usize {
    let file = &metadata.file_metadata;
    let key_values = file.key_value_metadata.as_deref().unwrap_or_default();
    let mut size = file.created_by.as_ref().map_or(0, String::len)
        + key_values
            .iter()
            .map(|kv| size_of_val(kv) + kv.key.len() + kv.value.as_ref().map_or(0, String::len))
            .sum::<usize>()
        + file
            .column_orders
            .as_ref()
            .map_or(0, |orders| size_of_val(orders.as_slice()))
        + schema_descriptor_heap_size(&file.schema_descr);
    for row_group in metadata.row_groups.iter() {
        size += size_of_val(row_group)
            + row_group
                .sorting_columns
                .as_ref()
                .map_or(0, |s| size_of_val(s.as_slice()));
        size += row_group
            .columns
            .iter()
            .map(column_chunk_heap_size)
            .sum::<usize>();
    }
    if let Some(indexes) = &metadata.column_index {
        size += page_indexes_heap_size(indexes, column_index_heap_size);
    }
    if let Some(indexes) = &metadata.offset_index {
        size += page_indexes_heap_size(indexes, offset_index_heap_size);
    }
    size
}

fn page_indexes_heap_size<T>(
    indexes: &par1_format::metadata::PageIndexes<T>,
    heap_size: fn(&T) -> usize,
) -> usize {
    let mut size = 0;
    for rg in 0..indexes.num_row_groups() {
        for col in 0..indexes.num_columns() {
            size += size_of::<Option<T>>() + indexes.get(rg, col).map_or(0, heap_size);
        }
    }
    size
}

fn column_chunk_heap_size(chunk: &ColumnChunkMetaData) -> usize {
    let statistics = chunk.statistics.as_ref().map_or(0, |s| {
        s.min_bytes().map_or(0, <[u8]>::len) + s.max_bytes().map_or(0, <[u8]>::len)
    });
    let histogram = |h: Option<&par1_format::metadata::LevelHistogram>| {
        h.map_or(0, |h| h.len() * size_of::<i64>())
    };
    size_of_val(chunk)
        + chunk.file_path.as_ref().map_or(0, String::len)
        + statistics
        + chunk
            .encoding_stats
            .as_ref()
            .map_or(0, |s| size_of_val(s.as_slice()))
        + histogram(chunk.repetition_level_histogram.as_ref())
        + histogram(chunk.definition_level_histogram.as_ref())
}

/// The heap bytes of a schema descriptor: its tree and a descriptor with a
/// path per leaf.
fn schema_descriptor_heap_size(schema: &SchemaDescriptor) -> usize {
    fn tree(ty: &Type) -> usize {
        size_of::<Type>() + ty.name().len() + ty.fields().iter().map(tree).sum::<usize>()
    }
    let root = schema.root();
    let leaves: usize = schema
        .columns()
        .iter()
        .map(|leaf| {
            // An `Arc` holds two counts besides its value.
            2 * size_of::<usize>()
                + size_of_val(leaf.as_ref())
                + path_heap_size(leaf.path().parts())
        })
        .sum();
    root.name().len() + root.fields().iter().map(tree).sum::<usize>() + leaves
}

fn path_heap_size(parts: &[String]) -> usize {
    size_of_val(parts) + parts.iter().map(String::len).sum::<usize>()
}

fn schema_heap_size(schema: &Schema) -> usize {
    size_of::<Schema>()
        + schema.fields().size()
        + schema
            .metadata()
            .iter()
            .map(|(k, v)| size_of::<(String, String)>() + k.len() + v.len())
            .sum::<usize>()
}

/// The heap bytes of the assembly trees and the lookups of a mapping, about;
/// its Arrow fields are those of the schema, counted there.
fn mapping_heap_size(mapping: &ArrowSchemaMapping, schema: &SchemaDescriptor) -> usize {
    fn tree(field: &ParquetField) -> usize {
        size_of::<ParquetField>()
            + match field.kind() {
                ParquetFieldKind::Primitive { .. } => 0,
                ParquetFieldKind::Struct { children } => children.iter().map(tree).sum(),
                ParquetFieldKind::List { element } => tree(element),
                ParquetFieldKind::Map { key, value } => tree(key) + tree(value),
            }
    }
    // The lookups hold each leaf's path, its field id and its place in the
    // leaf table.
    let lookups: usize = schema
        .columns()
        .iter()
        .map(|leaf| path_heap_size(leaf.path().parts()) + 6 * size_of::<usize>())
        .sum();
    mapping.fields().iter().map(tree).sum::<usize>() + lookups
}

/// Extra heap bytes of the native mapping; physical lookups are shared
/// with the Arrow view and counted there.
fn native_mapping_heap_size(mapping: &SchemaMapping) -> usize {
    use ir::{DataType as D, ParquetFieldKind as K};

    fn metadata_size(meta: &std::collections::BTreeMap<String, String>) -> usize {
        meta.iter()
            .map(|(k, v)| size_of::<(String, String)>() + k.len() + v.len())
            .sum()
    }

    fn type_size(ty: &D) -> usize {
        match ty {
            D::List(field)
            | D::LargeList(field)
            | D::ListView(field)
            | D::LargeListView(field)
            | D::FixedSizeList(field, _)
            | D::Map(field, _) => field_size(field),
            D::Struct(fields) => fields.iter().map(field_size).sum(),
            D::Dictionary(key, value) => 2 * size_of::<D>() + type_size(key) + type_size(value),
            D::RunEndEncoded(ends, values) => field_size(ends) + field_size(values),
            D::Timestamp(_, Some(tz)) => tz.len(),
            _ => 0,
        }
    }

    fn field_size(field: &Field) -> usize {
        size_of::<Field>()
            + field.name().len()
            + type_size(field.data_type())
            + metadata_size(field.metadata())
    }

    fn tree(node: &ir::ParquetField) -> usize {
        size_of::<ir::ParquetField>() - size_of::<Field>()
            + field_size(node.field())
            + match node.kind() {
                K::Primitive { .. } => 0,
                K::Struct { children } => children.iter().map(tree).sum(),
                K::List { element } => tree(element),
                K::Map { key, value } => tree(key) + tree(value),
            }
    }

    let schema = mapping.schema();
    let leaf_fields = (0..mapping.num_parquet_leaves())
        .filter_map(|leaf| mapping.field_for_leaf(leaf))
        .map(|field| field_size(field) - size_of::<Field>())
        .sum::<usize>();
    size_of::<IrSchema>()
        + schema.fields().iter().map(field_size).sum::<usize>()
        + metadata_size(schema.metadata())
        + mapping.fields().iter().map(tree).sum::<usize>()
        + mapping.num_parquet_leaves() * size_of::<Option<(Field, usize)>>()
        + leaf_fields
}

/// The heap bytes of a column index, about.
fn column_index_heap_size(index: &ColumnIndex) -> usize {
    let pages = index.num_pages();
    let values: usize = (0..pages)
        .map(|i| {
            index.min_value(i).map_or(0, <[u8]>::len) + index.max_value(i).map_or(0, <[u8]>::len)
        })
        .sum();
    let counts: usize = [
        index.null_counts(),
        index.nan_counts(),
        index.repetition_level_histograms(),
        index.definition_level_histograms(),
    ]
    .iter()
    .map(|c| c.map_or(0, <[i64]>::len) * size_of::<i64>())
    .sum();
    size_of::<ColumnIndex>()
        + values
        + 2 * (pages + 1) * size_of::<usize>()
        + pages.div_ceil(64) * size_of::<u64>()
        + counts
}

/// The heap bytes of an offset index.
fn offset_index_heap_size(index: &OffsetIndex) -> usize {
    size_of::<OffsetIndex>()
        + index.page_locations.len() * size_of::<PageLocation>()
        + index
            .unencoded_byte_array_data_bytes
            .as_ref()
            .map_or(0, |b| b.len() * size_of::<i64>())
}

/// The shortest Parquet file: the leading magic, then the footer's length
/// and the trailing magic.
const MIN_FILE_LEN: u64 = (PARQUET_MAGIC.len() + FOOTER_TAIL_LEN) as u64;

/// Fails if a file of `file_size` bytes is too short to be a Parquet file.
fn check_file_size(file_size: u64) -> Result<()> {
    if file_size < MIN_FILE_LEN {
        return Err(ParquetError::General(format!(
            "A Parquet file has at least {MIN_FILE_LEN} bytes (two magics and the footer length), this one has {file_size}"
        )));
    }
    Ok(())
}

/// Fails if `data` is not the length of `range`.
fn check_answer_len(id: RequestId, range: &Range<u64>, data: &Bytes) -> Result<()> {
    let want = range.end - range.start;
    if data.len() as u64 == want {
        Ok(())
    } else {
        Err(ParquetError::InvalidInput(format!(
            "I/O request {id:?} for {range:?} answered with {} bytes instead of {want}",
            data.len()
        )))
    }
}

/// A new required request of `range`.
fn new_request(range: Range<u64>, kind: RangeKind, target: Option<(usize, usize)>) -> IoRequest {
    IoRequest {
        id: RequestId::fresh(),
        range,
        intent: IoIntent::Required,
        priority: 0,
        kind,
        row_group: target.and_then(|(rg, _)| u32::try_from(rg).ok()),
        column: target.and_then(|(_, col)| u32::try_from(col).ok()),
        page: None,
    }
}

/// Where a [`MetadataDecoder`] is.
#[derive(Debug)]
enum Step {
    /// The tail (from [`MetadataDecoder::from_suffix`]) is to be looked at.
    Tail,
    /// Waits for the tail.
    WaitTail { id: RequestId, range: Range<u64> },
    /// Waits for the start of the footer, which the tail does not hold.
    WaitFooter {
        id: RequestId,
        range: Range<u64>,
        location: FooterLocation,
    },
    /// The start of the footer is read; the tail holds the rest.
    FooterRead {
        location: FooterLocation,
        head: Bytes,
    },
    /// The footer is parsed; waits for the page index.
    PageIndex {
        metadata: ReaderMetadata,
        loader: PageIndexLoader,
    },
    /// The metadata is ready.
    Done(ReaderMetadata),
    /// The open failed: the error, until a poll returns it.
    Failed(Option<ParquetError>),
}

/// Reads a footer with the request protocol of
/// [`FileDecoder`](crate::FileDecoder), for a caller doing its own I/O.
///
/// It asks for the tail of the file first, and for the rest of the footer
/// once the tail gives its length, if the tail does not hold it all; then
/// for the page index, if [`OpenConfig::page_index`] asks for it (the
/// indexes that the tail holds are taken from it). Every length in the file
/// is checked against the file's size before anything is asked for, so that
/// no request ends past the end of the file.
///
/// [`ReaderMetadata::open`] drives one over a [`ReadAt`].
#[derive(Debug)]
pub struct MetadataDecoder {
    file_size: u64,
    options: OpenConfig,
    /// The tail read so far, and its file offset.
    tail: Option<(u64, Bytes)>,
    step: Step,
    /// The requests made and not drained yet.
    requests: Vec<IoRequest>,
}

impl MetadataDecoder {
    /// A decoder for a file of `file_size` bytes; `options.file_size` is
    /// not read. The first tail read is `options.footer_size_hint` bytes, or
    /// else the `footer_prefetch` of [`IoHints::LOCAL`](crate::IoHints::LOCAL)
    /// (a driver should pass the hint of its source, as
    /// [`ReaderMetadata::open`] does); at least 8 bytes, at most the file.
    ///
    /// A file shorter than a Parquet file can be fails the first poll,
    /// without a request.
    pub fn new(file_size: u64, options: OpenConfig) -> Self {
        let mut decoder = Self {
            file_size,
            options,
            tail: None,
            step: Step::Tail,
            requests: Vec::new(),
        };
        decoder.step = match check_file_size(file_size) {
            Ok(()) => decoder.request_tail(),
            Err(e) => Step::Failed(Some(e)),
        };
        decoder
    }

    /// A decoder that starts from a tail read already (by
    /// [`AsyncReadAt::read_suffix`](crate::AsyncReadAt::read_suffix)): the
    /// last `tail.len()` bytes of a file of `file_size` bytes. Fails if the
    /// tail is longer than the file, or the file is shorter than a Parquet
    /// file can be. A tail shorter than 8 bytes is read again, as
    /// [`Self::new`] would.
    pub fn from_suffix(file_size: u64, tail: Bytes, options: OpenConfig) -> Result<Self> {
        let Some(offset) = file_size.checked_sub(tail.len() as u64) else {
            return Err(ParquetError::InvalidInput(format!(
                "A {}-byte tail of a {file_size}-byte file",
                tail.len()
            )));
        };
        check_file_size(file_size)?;
        Ok(Self {
            file_size,
            options,
            tail: Some((offset, tail)),
            step: Step::Tail,
            requests: Vec::new(),
        })
    }

    /// Appends to `out` the requests made since the last call. They are all
    /// [`Required`](crate::IoIntent::Required).
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        out.append(&mut self.requests);
    }

    /// Answers request `id` with its bytes. Fails if `data` is not as long
    /// as the request's range, or `id` is not a request awaiting an answer.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        match &mut self.step {
            Step::WaitTail { id: want, range } if *want == id => {
                check_answer_len(id, range, &data)?;
                self.tail = Some((range.start, data));
                self.step = Step::Tail;
                Ok(())
            }
            Step::WaitFooter {
                id: want,
                range,
                location,
            } if *want == id => {
                check_answer_len(id, range, &data)?;
                self.step = Step::FooterRead {
                    location: *location,
                    head: data,
                };
                Ok(())
            }
            Step::PageIndex { loader, .. } => loader.complete(id, data),
            _ => Err(ParquetError::InvalidInput(format!(
                "I/O request {id:?} does not await an answer from the metadata decoder"
            ))),
        }
    }

    /// Reports that request `id` failed. A failed footer request fails the
    /// open: the next poll returns the error as
    /// [`ParquetError::Io`]. A failed page index
    /// request does so under [`PageIndexPolicy::Required`]; under
    /// [`PageIndexPolicy::Optional`] the page index is left out. An `id`
    /// not awaiting an answer is ignored.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        match &mut self.step {
            Step::WaitTail { id: want, .. } | Step::WaitFooter { id: want, .. } if *want == id => {
                self.step = Step::Failed(Some(ParquetError::Io(error)));
            }
            Step::PageIndex { loader, .. } => loader.fail(id, error),
            _ => {}
        }
    }

    /// The metadata once the footer (and the page index, if the options ask
    /// for it) is read and parsed; `None` while it waits for requests.
    ///
    /// Once it has returned an error, every later poll fails.
    pub fn poll_metadata(&mut self) -> Result<Option<ReaderMetadata>> {
        if let Err(e) = self.advance() {
            self.requests.clear();
            self.step = Step::Failed(Some(e));
        }
        match &mut self.step {
            Step::Done(metadata) => Ok(Some(metadata.clone())),
            Step::Failed(error) => Err(error.take().unwrap_or_else(|| {
                ParquetError::General("The metadata decoder failed already".to_string())
            })),
            _ => Ok(None),
        }
    }

    /// Requests the tail.
    fn request_tail(&mut self) -> Step {
        let hint = self
            .options
            .footer_size_hint
            .unwrap_or(IoHints::LOCAL.footer_prefetch);
        let len = hint.max(FOOTER_TAIL_LEN as u64).min(self.file_size);
        let range = self.file_size - len..self.file_size;
        let request = new_request(range.clone(), RangeKind::FooterTail, None);
        let id = request.id;
        self.requests.push(request);
        Step::WaitTail { id, range }
    }

    /// Does the CPU work that the answers so far allow.
    fn advance(&mut self) -> Result<()> {
        loop {
            let step = std::mem::replace(&mut self.step, Step::Failed(None));
            self.step = match step {
                Step::Tail => self.read_tail()?,
                Step::FooterRead { location, head } => self.read_footer(location, &head)?,
                Step::PageIndex {
                    metadata,
                    mut loader,
                } => {
                    self.forward_page_index_requests(&mut loader)?;
                    if loader.is_waiting() {
                        self.step = Step::PageIndex { metadata, loader };
                        return Ok(());
                    }
                    let index = match self.options.page_index {
                        PageIndexPolicy::Required => loader.finish()?,
                        _ => loader.finish_lenient(),
                    };
                    Step::Done(if index.is_empty() {
                        metadata
                    } else {
                        metadata.with_page_index(Arc::new(index))
                    })
                }
                step => {
                    self.step = step;
                    return Ok(());
                }
            };
        }
    }

    /// Finds the footer in the tail: parses it if the tail holds it, or
    /// requests the rest of it.
    fn read_tail(&mut self) -> Result<Step> {
        let Some((offset, tail)) = &self.tail else {
            return Ok(self.request_tail());
        };
        if tail.len() < FOOTER_TAIL_LEN {
            self.tail = None;
            return Ok(self.request_tail());
        }
        let location = locate_footer(tail, self.file_size)?;
        if let Some(footer) = location.metadata_in(tail) {
            return self.parse(footer);
        }
        // `locate_footer` checked that the footer is in the file after the
        // leading magic, and the tail does not hold its start.
        let range = location.metadata_offset()..*offset;
        let request = new_request(range.clone(), RangeKind::Footer, None);
        let id = request.id;
        self.requests.push(request);
        Ok(Step::WaitFooter {
            id,
            range,
            location,
        })
    }

    /// Parses the footer from `head`, its start, and the tail.
    fn read_footer(&self, location: FooterLocation, head: &[u8]) -> Result<Step> {
        let Some((offset, tail)) = &self.tail else {
            return Err(ParquetError::General(
                "The metadata decoder lost its tail".to_string(),
            ));
        };
        // The footer ends `FOOTER_TAIL_LEN` bytes before the file, inside
        // the tail.
        let in_tail = location
            .metadata_range()
            .end
            .checked_sub(*offset)
            .and_then(|end| usize::try_from(end).ok())
            .and_then(|end| tail.get(..end));
        let Some(in_tail) = in_tail else {
            return Err(ParquetError::General(format!(
                "The tail at {offset} does not hold the end of the footer at {:?}",
                location.metadata_range()
            )));
        };
        if in_tail.is_empty() {
            return self.parse(head);
        }
        let mut footer = Vec::with_capacity(location.metadata_len());
        footer.extend_from_slice(head);
        footer.extend_from_slice(in_tail);
        self.parse(&footer)
    }

    /// Parses the footer `footer`, and starts the page index if the options
    /// ask for it.
    fn parse(&self, footer: &[u8]) -> Result<Step> {
        let parquet = read_file_metadata(footer, &self.options.metadata)?;
        let metadata = ReaderMetadata::try_new(
            Arc::new(parquet),
            self.file_size,
            self.options.schema.clone(),
        )?;
        if self.options.page_index == PageIndexPolicy::Skip {
            return Ok(Step::Done(metadata));
        }
        let loader = PageIndexLoader::for_all(&metadata);
        if loader.entries.is_empty() {
            if self.options.page_index == PageIndexPolicy::Required {
                return Err(ParquetError::General(
                    "The page index is required, and no column chunk of the file has one"
                        .to_string(),
                ));
            }
            return Ok(Step::Done(metadata));
        }
        Ok(Step::PageIndex { metadata, loader })
    }

    /// Takes the loader's new requests (each within the file: the loader
    /// leaves out an index that is not): answers those the tail holds, and
    /// passes on the others.
    fn forward_page_index_requests(&mut self, loader: &mut PageIndexLoader) -> Result<()> {
        let mut requests = Vec::new();
        loader.drain_requests(&mut requests);
        for request in requests {
            if let Some(bytes) = self.tail_slice(&request.range) {
                loader.complete(request.id, bytes)?;
            } else {
                self.requests.push(request);
            }
        }
        Ok(())
    }

    /// The bytes of `range` if the tail holds them.
    fn tail_slice(&self, range: &Range<u64>) -> Option<Bytes> {
        let (offset, tail) = self.tail.as_ref()?;
        let start = usize::try_from(range.start.checked_sub(*offset)?).ok()?;
        let end = usize::try_from(range.end.checked_sub(*offset)?).ok()?;
        (start <= end && end <= tail.len()).then(|| tail.slice(start..end))
    }
}

impl Requester for MetadataDecoder {
    fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        MetadataDecoder::drain_requests(self, out);
    }

    fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        MetadataDecoder::complete(self, id, data)
    }

    fn decline(&mut self, id: RequestId) -> Result<()> {
        Err(ParquetError::General(format!(
            "I/O request {id:?} of the metadata decoder is required and cannot be declined"
        )))
    }

    fn fail(&mut self, id: RequestId, error: io::Error) {
        MetadataDecoder::fail(self, id, error);
    }

    fn buffered_bytes(&self) -> u64 {
        0
    }
}

/// Checks that each `(row group, leaf column)` target exists in `metadata`.
fn check_targets(metadata: &ParquetMetaData, targets: &[(usize, usize)]) -> Result<()> {
    let num_row_groups = metadata.num_row_groups();
    let num_columns = metadata.file_metadata.schema_descr.columns().len();
    match targets
        .iter()
        .find(|&&(rg, col)| rg >= num_row_groups || col >= num_columns)
    {
        Some((rg, col)) => Err(ParquetError::InvalidInput(format!(
            "Row group {rg}, column {col} is not in a file of {num_row_groups} row groups and {num_columns} columns"
        ))),
        None => Ok(()),
    }
}

/// Which index of a column chunk.
#[derive(Debug, Clone)]
enum IndexKind {
    /// A column index, of this leaf.
    Column(Arc<ColumnDescriptor>),
    Offset,
}

/// Where one index of a [`PageIndexLoader`] is.
#[derive(Debug)]
enum IndexState {
    /// Requested.
    Waiting,
    Read(Bytes),
    Failed(ParquetError),
}

/// One index a [`PageIndexLoader`] loads.
#[derive(Debug)]
struct IndexEntry {
    row_group: usize,
    column: usize,
    kind: IndexKind,
    range: Range<u64>,
    state: IndexState,
}

impl IndexEntry {
    fn describe(&self) -> String {
        let what = match self.kind {
            IndexKind::Column(_) => "column index",
            IndexKind::Offset => "offset index",
        };
        format!(
            "The {what} of row group {}, column {} at {:?}",
            self.row_group, self.column, self.range
        )
    }

    /// Decodes the index into `out`.
    fn decode_into(&self, bytes: &[u8], out: &mut ParquetPageIndex) -> Result<()> {
        let key = (self.row_group, self.column);
        let context = |e: ParquetError| ParquetError::General(format!("{}: {e}", self.describe()));
        match &self.kind {
            IndexKind::Column(leaf) => {
                let index = read_leaf_column_index(bytes, leaf).map_err(context)?;
                out.memory_size += column_index_heap_size(&index) + PAGE_INDEX_ENTRY_SIZE;
                out.column_indexes.insert(key, Arc::new(index));
            }
            IndexKind::Offset => {
                let index = read_offset_index(bytes).map_err(context)?;
                out.memory_size += offset_index_heap_size(&index) + PAGE_INDEX_ENTRY_SIZE;
                out.offset_indexes.insert(key, Arc::new(index));
            }
        }
        Ok(())
    }
}

/// The bytes of a map entry of a [`ParquetPageIndex`] besides its index,
/// about: the key, the `Arc` and its counts, and the table's slack.
const PAGE_INDEX_ENTRY_SIZE: usize = 6 * size_of::<usize>();

impl ParquetPageIndex {
    /// Whether it holds no index.
    fn is_empty(&self) -> bool {
        self.column_indexes.is_empty() && self.offset_indexes.is_empty()
    }
}

/// Reads the page index of some `(row group, leaf column)` pairs, with the
/// request protocol of [`FileDecoder`](crate::FileDecoder). The result goes
/// to [`ReaderMetadata::with_page_index`].
///
/// It requests one range per index, the range its column chunk records;
/// coalescing them is the driver's (an [`IoScheduler`](crate::IoScheduler)'s).
/// A target whose chunk records no index of a kind has none. An index whose
/// recorded range is negative, empty, ends past the end of the file
/// ([`ReaderMetadata::file_size`]), or overlaps another requested one is
/// invalid and not requested, as [`MetadataDecoder`] does: an index decodes
/// only bytes of the file that no other index claims, so the work stays
/// bounded by the file's size. An invalid index fails [`Self::finish`] and
/// is left out by [`Self::finish_lenient`].
#[derive(Debug)]
pub struct PageIndexLoader {
    entries: Vec<IndexEntry>,
    /// The requests made and not drained yet.
    requests: Vec<IoRequest>,
    /// The entry of each request awaiting an answer.
    awaiting: HashMap<RequestId, usize>,
}

impl PageIndexLoader {
    /// A loader of the column indexes and/or offset indexes of `targets`,
    /// pairs of `(row group, leaf column)` of `metadata`, whose ranges are
    /// checked against its [`ReaderMetadata::file_size`]. Fails if a target
    /// does not exist. A target named twice is loaded once.
    pub fn new(
        metadata: &ReaderMetadata,
        targets: &[(usize, usize)],
        load_column_index: bool,
        load_offset_index: bool,
    ) -> Result<Self> {
        check_targets(&metadata.parquet, targets)?;
        let mut targets = targets.to_vec();
        targets.sort_unstable();
        targets.dedup();
        Ok(Self::for_targets(
            metadata,
            targets.into_iter(),
            load_column_index,
            load_offset_index,
        ))
    }

    /// A loader for one row group that loads `ColumnIndex` for `ci_leaves` and
    /// `OffsetIndex` for `oi_leaves`, avoiding unnecessary `ColumnIndex` reads
    /// on output-only columns.
    pub(crate) fn for_rg_leaves(
        reader_metadata: &ReaderMetadata,
        row_group: usize,
        ci_leaves: &[usize],
        oi_leaves: &[usize],
    ) -> Self {
        let mut all: Vec<usize> = ci_leaves.iter().chain(oi_leaves.iter()).copied().collect();
        all.sort_unstable();
        all.dedup();
        let metadata = reader_metadata.parquet.as_ref();
        let file_size = reader_metadata.file_size;
        let leaves = metadata.file_metadata.schema_descr.columns();
        let mut entries = Vec::new();
        for column in all {
            let chunk = metadata
                .row_groups
                .get(row_group)
                .and_then(|rg| rg.columns.get(column));
            let (Some(chunk), Some(leaf)) = (chunk, leaves.get(column)) else {
                continue;
            };
            let mut push = |kind, range: Result<Option<Range<u64>>>| {
                let (range, problem) = match range {
                    Ok(None) => return,
                    Ok(Some(range)) if range.is_empty() => (range, Some("is empty".to_string())),
                    Ok(Some(range)) if range.end > file_size => (
                        range,
                        Some(format!("ends past the end of the {file_size}-byte file")),
                    ),
                    Ok(Some(range)) => (range, None),
                    Err(e) => {
                        entries.push(IndexEntry {
                            row_group,
                            column,
                            kind,
                            range: 0..0,
                            state: IndexState::Failed(e),
                        });
                        return;
                    }
                };
                let mut entry = IndexEntry {
                    row_group,
                    column,
                    kind,
                    range,
                    state: IndexState::Waiting,
                };
                if let Some(problem) = problem {
                    entry.state = IndexState::Failed(ParquetError::General(format!(
                        "{} {problem}",
                        entry.describe()
                    )));
                }
                entries.push(entry);
            };
            if ci_leaves.contains(&column) {
                push(
                    IndexKind::Column(Arc::clone(leaf)),
                    column_index_range(chunk),
                );
            }
            if oi_leaves.contains(&column) {
                push(IndexKind::Offset, offset_index_range(chunk));
            }
        }
        fail_overlapping(&mut entries);

        let mut requests = Vec::new();
        let mut awaiting = HashMap::new();
        for (i, entry) in entries.iter().enumerate() {
            if matches!(entry.state, IndexState::Waiting) {
                let kind = match entry.kind {
                    IndexKind::Column(_) => RangeKind::ColumnIndex,
                    IndexKind::Offset => RangeKind::OffsetIndex,
                };
                let request = new_request(
                    entry.range.clone(),
                    kind,
                    Some((entry.row_group, entry.column)),
                );
                awaiting.insert(request.id, i);
                requests.push(request);
            }
        }
        Self {
            entries,
            requests,
            awaiting,
        }
    }

    /// Whether any page index requests are pending or waiting.
    pub(crate) fn has_pending(&self) -> bool {
        !self.requests.is_empty() || !self.awaiting.is_empty()
    }

    /// A loader of every index of `metadata`.
    fn for_all(metadata: &ReaderMetadata) -> Self {
        let num_columns = metadata.parquet_schema().num_columns();
        let targets = (0..metadata.parquet.num_row_groups())
            .flat_map(|rg| (0..num_columns).map(move |col| (rg, col)));
        Self::for_targets(metadata, targets, true, true)
    }

    /// A loader of the indexes of `targets`, which exist and are distinct.
    fn for_targets(
        reader_metadata: &ReaderMetadata,
        targets: impl Iterator<Item = (usize, usize)>,
        load_column_index: bool,
        load_offset_index: bool,
    ) -> Self {
        let metadata = reader_metadata.parquet.as_ref();
        let file_size = reader_metadata.file_size;
        let leaves = metadata.file_metadata.schema_descr.columns();
        let mut entries = Vec::new();
        for (row_group, column) in targets {
            let chunk = metadata
                .row_groups
                .get(row_group)
                .and_then(|rg| rg.columns.get(column));
            let (Some(chunk), Some(leaf)) = (chunk, leaves.get(column)) else {
                continue;
            };
            let mut push = |kind, range: Result<Option<Range<u64>>>| {
                let (range, problem) = match range {
                    Ok(None) => return,
                    Ok(Some(range)) if range.is_empty() => (range, Some("is empty".to_string())),
                    Ok(Some(range)) if range.end > file_size => (
                        range,
                        Some(format!("ends past the end of the {file_size}-byte file")),
                    ),
                    Ok(Some(range)) => (range, None),
                    Err(e) => {
                        entries.push(IndexEntry {
                            row_group,
                            column,
                            kind,
                            range: 0..0,
                            state: IndexState::Failed(e),
                        });
                        return;
                    }
                };
                let mut entry = IndexEntry {
                    row_group,
                    column,
                    kind,
                    range,
                    state: IndexState::Waiting,
                };
                if let Some(problem) = problem {
                    entry.state = IndexState::Failed(ParquetError::General(format!(
                        "{} {problem}",
                        entry.describe()
                    )));
                }
                entries.push(entry);
            };
            if load_column_index {
                push(
                    IndexKind::Column(Arc::clone(leaf)),
                    column_index_range(chunk),
                );
            }
            if load_offset_index {
                push(IndexKind::Offset, offset_index_range(chunk));
            }
        }
        fail_overlapping(&mut entries);

        let mut requests = Vec::new();
        let mut awaiting = HashMap::new();
        for (i, entry) in entries.iter().enumerate() {
            if matches!(entry.state, IndexState::Waiting) {
                let kind = match entry.kind {
                    IndexKind::Column(_) => RangeKind::ColumnIndex,
                    IndexKind::Offset => RangeKind::OffsetIndex,
                };
                let request = new_request(
                    entry.range.clone(),
                    kind,
                    Some((entry.row_group, entry.column)),
                );
                awaiting.insert(request.id, i);
                requests.push(request);
            }
        }
        Self {
            entries,
            requests,
            awaiting,
        }
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        out.append(&mut self.requests);
    }

    /// Answers request `id` with its bytes. Fails if `data` is not as long
    /// as the request's range, or `id` is not a request awaiting an answer.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        let entry = self
            .awaiting
            .get(&id)
            .and_then(|&i| self.entries.get_mut(i))
            .ok_or_else(|| {
                ParquetError::InvalidInput(format!(
                    "I/O request {id:?} does not await an answer from the page index loader"
                ))
            })?;
        check_answer_len(id, &entry.range, &data)?;
        entry.state = IndexState::Read(data);
        self.awaiting.remove(&id);
        Ok(())
    }

    /// Reports that request `id` failed: [`Self::finish`] then fails with
    /// the error, and [`Self::finish_lenient`] leaves out the indexes the
    /// request held. An `id` not awaiting an answer is ignored.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        if let Some(entry) = self
            .awaiting
            .remove(&id)
            .and_then(|i| self.entries.get_mut(i))
        {
            entry.state = IndexState::Failed(ParquetError::Io(error));
        }
    }

    /// Whether a request awaits an answer.
    fn is_waiting(&self) -> bool {
        !self.awaiting.is_empty()
    }

    /// The page indexes, once every request is answered. Fails if one is
    /// still waiting, or an index is invalid or its read failed.
    pub fn finish(self) -> Result<ParquetPageIndex> {
        if self.is_waiting() {
            return Err(ParquetError::General(format!(
                "{} page index requests await an answer",
                self.awaiting.len()
            )));
        }
        let mut out = ParquetPageIndex::default();
        for mut entry in self.entries {
            match std::mem::replace(&mut entry.state, IndexState::Waiting) {
                IndexState::Read(bytes) => entry.decode_into(&bytes, &mut out)?,
                IndexState::Failed(ParquetError::Io(e)) => {
                    return Err(ParquetError::Io(io::Error::new(
                        e.kind(),
                        format!("{}: {e}", entry.describe()),
                    )));
                }
                IndexState::Failed(e) => return Err(e),
                IndexState::Waiting => {
                    return Err(ParquetError::General(format!(
                        "{} was not read",
                        entry.describe()
                    )));
                }
            }
        }
        Ok(out)
    }

    /// The page indexes that are answered and valid; the others are left
    /// out.
    pub fn finish_lenient(self) -> ParquetPageIndex {
        let mut out = ParquetPageIndex::default();
        for entry in &self.entries {
            if let IndexState::Read(bytes) = &entry.state {
                // An invalid index is left out.
                let _ = entry.decode_into(bytes, &mut out);
            }
        }
        out
    }
}

/// Fails each waiting entry whose range overlaps that of another.
fn fail_overlapping(entries: &mut [IndexEntry]) {
    let mut order: Vec<usize> = (0..entries.len())
        .filter(|&i| matches!(entries[i].state, IndexState::Waiting))
        .collect();
    order.sort_unstable_by_key(|&i| (entries[i].range.start, entries[i].range.end));
    // The entry with the furthest end so far.
    let mut furthest: Option<usize> = None;
    let mut overlapping = Vec::new();
    for &i in &order {
        if let Some(f) = furthest {
            if entries[i].range.start < entries[f].range.end {
                overlapping.push((i, f));
            }
            if entries[i].range.end <= entries[f].range.end {
                continue;
            }
        }
        furthest = Some(i);
    }
    for (i, other) in overlapping {
        let message = format!(
            "{} overlaps another page index at {:?}",
            entries[i].describe(),
            entries[other].range
        );
        let other_message = format!(
            "{} overlaps another page index at {:?}",
            entries[other].describe(),
            entries[i].range
        );
        entries[i].state = IndexState::Failed(ParquetError::General(message));
        entries[other].state = IndexState::Failed(ParquetError::General(other_message));
    }
}

/// Initial header probe size when a column chunk omits `bloom_filter_length`
/// (Parquet < 2.10). Standard `BloomFilterHeader` structs are 15–19 bytes, so
/// 256 bytes also covers small bitsets (up to 7 blocks) in one round trip.
const BLOOM_HEADER_PROBE_BYTES: u64 = 256;

/// Upper bound on an advertised `bloom_filter_length`: the maximum valid
/// bitset ([`BITSET_MAX_LENGTH`]) plus room for unknown Thrift header fields.
const MAX_BLOOM_FILTER_LEN: u64 = BITSET_MAX_LENGTH as u64 + 4096;

/// Where one bloom filter of a [`BloomFilterLoader`] is.
#[derive(Debug)]
enum BloomState {
    /// Waiting for the whole filter (`bloom_filter_length` was present).
    WaitingWhole { range: Range<u64> },
    /// Waiting for the initial header probe (`bloom_filter_length` was absent).
    WaitingHeader { offset: u64, range: Range<u64> },
    /// Waiting for the bitset after parsing the header in round 1.
    WaitingBitset {
        header: BloomFilterHeader,
        range: Range<u64>,
    },
    /// Decoded and ready to return from [`BloomFilterLoader::poll_filters`].
    Ready(Sbbf),
    /// Omitted (absent, invalid/corrupt, or failed I/O) or already returned.
    Omitted,
}

/// One target of a [`BloomFilterLoader`].
#[derive(Debug)]
struct BloomEntry {
    row_group: usize,
    column: usize,
    state: BloomState,
}

/// Sorted, deduplicated positive structure offsets in `metadata` within
/// `file_size`, used to bound header probes when `bloom_filter_length` is
/// omitted without reading into the next chunk, bloom filter, or index.
fn collect_sorted_offsets(metadata: &ParquetMetaData, file_size: u64) -> Vec<u64> {
    let mut offsets = Vec::new();
    let mut push = |raw: i64| {
        if let Ok(o) = u64::try_from(raw)
            && o > 0
            && o <= file_size
        {
            offsets.push(o);
        }
    };
    for rg in metadata.row_groups.iter() {
        for chunk in &rg.columns {
            push(chunk.data_page_offset);
            if let Some(o) = chunk.dictionary_page_offset {
                push(o);
            }
            if let Some(o) = chunk.index_page_offset {
                push(o);
            }
            if let Some(o) = chunk.column_index_offset {
                push(o);
            }
            if let Some(o) = chunk.offset_index_offset {
                push(o);
            }
            if let Some(o) = chunk.bloom_filter_offset {
                push(o);
            }
        }
    }
    offsets.sort_unstable();
    offsets.dedup();
    offsets
}

/// Parses a `BloomFilterHeader` and its bitset from the start of `data`.
fn decode_bloom_prefix(data: &[u8]) -> Option<Sbbf> {
    let (header, header_len) = BloomFilterHeader::parse(data).ok()?;
    let bitset_len = header.bitset_length().ok()?;
    let end = header_len.checked_add(bitset_len)?;
    let bitset = data.get(header_len..end)?;
    Sbbf::from_header_and_bitset(&header, bitset).ok()
}

/// Reads the bloom filters of some `(row group, leaf column)` pairs, with
/// the request protocol of [`FileDecoder`](crate::FileDecoder): one round
/// trip when a column chunk records `bloom_filter_length`, or up to two
/// round trips when it is omitted (Parquet < 2.10).
///
/// Every requested range is bounded by [`ReaderMetadata::file_size`]. Targets
/// without a bloom filter, with out-of-bounds or corrupt metadata/headers, or
/// whose I/O fails are omitted from [`Self::poll_filters`] without failing
/// other valid targets, because a missing bloom filter only prunes less.
#[derive(Debug)]
pub struct BloomFilterLoader {
    file_size: u64,
    entries: Vec<BloomEntry>,
    /// The requests made and not drained yet.
    requests: Vec<IoRequest>,
    /// The entry index of each request awaiting an answer.
    awaiting: HashMap<RequestId, usize>,
}

impl BloomFilterLoader {
    /// A loader of the bloom filters of `targets`, pairs of
    /// `(row group, leaf column)` of `metadata`, whose ranges are checked
    /// against [`ReaderMetadata::file_size`]. Fails if a target does not
    /// exist. A target named twice is loaded once.
    pub fn new(metadata: &ReaderMetadata, targets: &[(usize, usize)]) -> Result<Self> {
        check_targets(&metadata.parquet, targets)?;
        let mut targets = targets.to_vec();
        targets.sort_unstable();
        targets.dedup();

        let parquet = metadata.parquet.as_ref();
        let file_size = metadata.file_size;
        let mut sorted_offsets: Option<Vec<u64>> = None;
        let mut entries = Vec::new();
        let mut requests = Vec::new();
        let mut awaiting = HashMap::new();

        for (row_group, column) in targets {
            let chunk = &parquet.row_groups[row_group].columns[column];
            let Some(raw_offset) = chunk.bloom_filter_offset else {
                continue;
            };
            let Ok(offset) = u64::try_from(raw_offset) else {
                continue;
            };
            if offset >= file_size {
                continue;
            }

            let (request, state) = match chunk.bloom_filter_length {
                Some(raw_len) => {
                    let Ok(len) = u64::try_from(raw_len) else {
                        continue;
                    };
                    if len == 0 || len > MAX_BLOOM_FILTER_LEN {
                        continue;
                    }
                    let Some(end) = offset.checked_add(len).filter(|&end| end <= file_size) else {
                        continue;
                    };
                    let range = offset..end;
                    let request = new_request(
                        range.clone(),
                        RangeKind::BloomFilterBitset,
                        Some((row_group, column)),
                    );
                    (request, BloomState::WaitingWhole { range })
                }
                None => {
                    let offsets = sorted_offsets
                        .get_or_insert_with(|| collect_sorted_offsets(parquet, file_size));
                    let upper = offsets
                        .get(offsets.partition_point(|&o| o <= offset))
                        .copied()
                        .unwrap_or(file_size);
                    let end = offset
                        .saturating_add(BLOOM_HEADER_PROBE_BYTES)
                        .min(upper)
                        .min(file_size);
                    if end <= offset {
                        continue;
                    }
                    let range = offset..end;
                    let request = new_request(
                        range.clone(),
                        RangeKind::BloomFilterHeader,
                        Some((row_group, column)),
                    );
                    (request, BloomState::WaitingHeader { offset, range })
                }
            };

            let idx = entries.len();
            awaiting.insert(request.id, idx);
            requests.push(request);
            entries.push(BloomEntry {
                row_group,
                column,
                state,
            });
        }

        Ok(Self {
            file_size,
            entries,
            requests,
            awaiting,
        })
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        out.append(&mut self.requests);
    }

    /// Answers request `id` with its bytes. Fails if `data` is not as long
    /// as the request's range, or `id` is not a request awaiting an answer.
    ///
    /// Corrupt bloom filter headers or invalid bitset lengths omit only that
    /// target rather than returning an error.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        let Some(&idx) = self.awaiting.get(&id) else {
            return Err(ParquetError::InvalidInput(format!(
                "I/O request {id:?} does not await an answer from the bloom filter loader"
            )));
        };
        let range = match &self.entries[idx].state {
            BloomState::WaitingWhole { range }
            | BloomState::WaitingHeader { range, .. }
            | BloomState::WaitingBitset { range, .. } => range,
            BloomState::Ready(_) | BloomState::Omitted => {
                unreachable!("awaiting bloom filter entry must be waiting")
            }
        };
        check_answer_len(id, range, &data)?;
        self.awaiting.remove(&id);

        let state = std::mem::replace(&mut self.entries[idx].state, BloomState::Omitted);
        match state {
            BloomState::WaitingWhole { .. } => {
                if let Some(sbbf) = decode_bloom_prefix(&data) {
                    self.entries[idx].state = BloomState::Ready(sbbf);
                }
            }
            BloomState::WaitingHeader { offset, .. } => {
                let Ok((header, header_len)) = BloomFilterHeader::parse(&data) else {
                    return Ok(());
                };
                let Ok(bitset_len) = header.bitset_length() else {
                    return Ok(());
                };
                if let Some(bitset) = header_len
                    .checked_add(bitset_len)
                    .and_then(|end| data.get(header_len..end))
                {
                    if let Ok(sbbf) = Sbbf::from_header_and_bitset(&header, bitset) {
                        self.entries[idx].state = BloomState::Ready(sbbf);
                    }
                    return Ok(());
                }
                let Some(start) = offset.checked_add(header_len as u64) else {
                    return Ok(());
                };
                let Some(end) = start
                    .checked_add(bitset_len as u64)
                    .filter(|&end| end <= self.file_size)
                else {
                    return Ok(());
                };
                let range = start..end;
                let target = (self.entries[idx].row_group, self.entries[idx].column);
                let request =
                    new_request(range.clone(), RangeKind::BloomFilterBitset, Some(target));
                self.awaiting.insert(request.id, idx);
                self.requests.push(request);
                self.entries[idx].state = BloomState::WaitingBitset { header, range };
            }
            BloomState::WaitingBitset { header, .. } => {
                if let Ok(sbbf) = Sbbf::from_header_and_bitset(&header, &data) {
                    self.entries[idx].state = BloomState::Ready(sbbf);
                }
            }
            BloomState::Ready(_) | BloomState::Omitted => {
                unreachable!("awaiting bloom filter entry must be waiting")
            }
        }
        Ok(())
    }

    /// Reports that request `id` failed: the target the request held is
    /// left out of [`Self::poll_filters`] (a missing bloom filter only
    /// prunes less). An `id` not awaiting an answer is ignored.
    pub fn fail(&mut self, id: RequestId, _error: io::Error) {
        if let Some(idx) = self.awaiting.remove(&id) {
            self.entries[idx].state = BloomState::Omitted;
        }
    }

    /// The bloom filters of the targets that have a valid one, keyed by
    /// `(row group, leaf column)`, once all requests finish; `None` while
    /// requests still await answers (including after round 1 when headers had
    /// to be probed first).
    ///
    /// Calling this again after it has returned `Some` returns an empty list.
    #[expect(clippy::type_complexity, reason = "the signature of the design")]
    pub fn poll_filters(&mut self) -> Result<Option<Vec<((usize, usize), Sbbf)>>> {
        if !self.awaiting.is_empty() {
            return Ok(None);
        }
        let mut out = Vec::new();
        for entry in &mut self.entries {
            if let BloomState::Ready(sbbf) =
                std::mem::replace(&mut entry.state, BloomState::Omitted)
            {
                out.push(((entry.row_group, entry.column), sbbf));
            }
        }
        Ok(Some(out))
    }
}
