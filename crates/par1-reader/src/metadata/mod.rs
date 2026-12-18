//! File opening, schema mapping, and incremental metadata loaders.
//!
//! Opening a file through
//! [`ParquetReader::open_metadata`](crate::ParquetReader::open_metadata),
//! [`AsyncParquetReader::open_metadata`](crate::AsyncParquetReader::open_metadata),
//! or [`MetadataDecoder`] parses its footer under [`OpenOptions`] and
//! [`SchemaOptions`] into an immutable [`PreparedMetadata`] holding the
//! [`ParquetMetaData`], mapped native [`IrSchema`], [`LeafMapping`], file size
//! bound, and optional [`PageIndexProvider`]. [`PreparedMetadata`] holds no
//! I/O handle and clones cheaply across reads, with remapping helpers for
//! requested schemas and type hints.
//!
//! For callers driving their own I/O, [`MetadataDecoder`], [`PageIndexLoader`],
//! and [`BloomFilterLoader`] fetch and decode footer and index structures
//! incrementally using the same [`IoRequest`] protocol as
//! [`ParquetScan`](crate::ParquetScan).

pub(crate) mod validate;
pub(crate) mod value_types;

use std::collections::HashMap;
use std::io;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::bloom_filter::{BITSET_MAX_LENGTH, BloomFilterHeader, Sbbf};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{
    ColumnIndex, FOOTER_TAIL_LEN, FooterLocation, MetadataOptions, OffsetIndex, PARQUET_MAGIC,
    ParquetMetaData, column_index_range, decode_file_metadata, decode_leaf_column_index,
    decode_offset_index, locate_footer, offset_index_range,
};
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_ir::schema::read::{
    HintSchema, Int96Timestamp, ReadSchemaOptions, SchemaMapping, parquet_to_requested,
    parquet_to_schema,
};
use par1_ir::schema::{self as ir, IrField, IrSchema, TimeUnit};

use crate::io::{IoHints, IoIntent, IoRequest, RangeKind, RequestId, Requester};
pub use crate::settings::Utf8Mode;
use crate::settings::{Projection, resolve_projection};

/// Maps names, paths and Parquet `field_id`s to Parquet leaf column
/// indices, and leaves to their native fields, for one file.
///
/// The words mean what they mean everywhere in this crate
/// ([`Projection`], [`ColumnTarget`](crate::ColumnTarget)):
///
/// - a *name* is the name of a top-level field of the metadata schema
///   ([`PreparedMetadata::schema`]), which is the Parquet name
///   unless a requested schema
///   ([`PreparedMetadata::with_requested_schema`]) renamed it. With
///   [`FieldMatching::Position`] and a requested schema that calls column
///   `c0` `a`, the name is `a`, and `c0` names nothing;
/// - a *path* is a Parquet column path, one Parquet name per level, the
///   `list` and `element` levels of a list included;
/// - a *field id* is a Parquet `field_id`.
///
/// A leaf the schema does not read (one a requested schema left out)
/// has no name or field, but is still found by path and field
/// id.
#[derive(Debug, Clone)]
pub struct LeafMapping {
    mapping: SchemaMapping,
    /// Top-level flat fields, sorted by name and then index.
    by_name: Vec<usize>,
}

impl LeafMapping {
    fn new(mapping: SchemaMapping) -> Self {
        let fields = mapping.fields();
        let mut by_name: Vec<usize> = fields
            .iter()
            .enumerate()
            .filter(|(_, field)| matches!(field.kind(), ir::ParquetFieldKind::Primitive { .. }))
            .map(|(root, _)| root)
            .collect();
        // Deterministic tie-break by root index preserves schema order.
        par1_ir::sort::sort_by(&mut by_name, |&a, &b| {
            (fields[a].field().name(), a) < (fields[b].field().name(), b)
        });
        Self { mapping, by_name }
    }

    /// The mapped native schema and assembly trees used by the planner.
    pub(crate) fn mapping(&self) -> &SchemaMapping {
        &self.mapping
    }

    /// The heap bytes of the name lookup.
    pub(crate) fn lookup_heap_size(&self) -> usize {
        size_of_val(self.by_name.as_slice())
    }

    /// The leaf of the top-level field `name`, if it is a flat (primitive)
    /// column; the first in schema order if a corrupt schema has several.
    /// `name` is the name in the read schema, even if renamed.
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

    /// The native field leaf `leaf` is read as, if this mapping reads it.
    pub fn field_for_leaf(&self, leaf: usize) -> Option<&IrField> {
        self.mapping.field_for_leaf(leaf)
    }

    /// The leaves `projection` selects, sorted and without repeats, for
    /// [`Projection::Leaves`]. Fails if it names a field, a path, a field id
    /// or a leaf that does not exist or that the schema does not read.
    ///
    /// The leaves are those the read decodes: selecting a leaf of a map
    /// also selects its whole key, and its whole value if no leaf of the
    /// value is selected.
    pub fn resolve_projection(&self, projection: &Projection) -> Result<Vec<usize>> {
        Ok(resolve_projection(self.mapping(), projection)?.leaves)
    }
}

/// Whether opening a file loads its page index upfront.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PageIndexPolicy {
    /// Do not load page indexes on open. [`ParquetScan`](crate::ParquetScan)
    /// still loads needed column and offset indexes lazily on demand when
    /// filters, partial [`RowSelection`](crate::RowSelection)s, or filter-first
    /// fetches benefit from them, and callers can also preload selected
    /// targets with [`PageIndexLoader`].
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
    /// By Parquet `field_id` (the field's `PARQUET:field_id` metadata), for
    /// table formats that rename columns.
    FieldId,
    /// By position.
    Position,
}

/// How Parquet types map to native types.
///
/// Start from [`Self::new`] (or [`Default::default`]) and override fields:
///
/// ```
/// # use par1_reader::SchemaOptions;
/// let options = SchemaOptions::new().with_force_view_types(true);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaOptions {
    force_view_types: bool,
    binary_as_string: bool,
    utf8_mode: Utf8Mode,
    int96_time_unit: TimeUnit,
    int96_timezone: Option<Arc<str>>,
    field_matching: FieldMatching,
}

impl SchemaOptions {
    /// Default schema mapping options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads strings and binaries as `Utf8View` and `BinaryView` (default:
    /// `false`).
    pub fn with_force_view_types(mut self, force_view_types: bool) -> Self {
        self.force_view_types = force_view_types;
        self
    }

    /// Reads a `BYTE_ARRAY` without a string annotation as a string, checked
    /// by [`Self::utf8_mode`] (default: `false`).
    pub fn with_binary_as_string(mut self, binary_as_string: bool) -> Self {
        self.binary_as_string = binary_as_string;
        self
    }

    /// Sets how strings are checked (default: [`Utf8Mode::Strict`]).
    pub fn with_utf8_mode(mut self, utf8_mode: Utf8Mode) -> Self {
        self.utf8_mode = utf8_mode;
        self
    }

    /// Sets the unit of `INT96` timestamps (default: nanoseconds).
    ///
    /// With this default and no [`Self::int96_timezone`], a schema hint may
    /// choose the type of each `INT96` leaf. Other units or a timezone
    /// override the hint.
    pub fn with_int96_time_unit(mut self, int96_time_unit: TimeUnit) -> Self {
        self.int96_time_unit = int96_time_unit;
        self
    }

    /// Sets the timezone of `INT96` timestamps (default: none); see
    /// [`Self::int96_time_unit`]. The values are not shifted.
    pub fn with_int96_timezone(mut self, timezone: impl Into<Arc<str>>) -> Self {
        self.int96_timezone = Some(timezone.into());
        self
    }

    /// Sets how a requested schema is matched (default:
    /// [`FieldMatching::Name`]).
    pub fn with_field_matching(mut self, field_matching: FieldMatching) -> Self {
        self.field_matching = field_matching;
        self
    }

    /// Whether strings and binaries are read as `Utf8View` and `BinaryView`.
    pub fn force_view_types(&self) -> bool {
        self.force_view_types
    }

    /// Whether unannotated `BYTE_ARRAY` columns are read as strings.
    pub fn binary_as_string(&self) -> bool {
        self.binary_as_string
    }

    /// How strings are checked.
    pub fn utf8_mode(&self) -> Utf8Mode {
        self.utf8_mode
    }

    /// The unit of `INT96` timestamps.
    pub fn int96_time_unit(&self) -> TimeUnit {
        self.int96_time_unit
    }

    /// The timezone of `INT96` timestamps, if set.
    pub fn int96_timezone(&self) -> Option<&str> {
        self.int96_timezone.as_deref()
    }

    /// How a requested schema is matched.
    pub fn field_matching(&self) -> FieldMatching {
        self.field_matching
    }
}

impl Default for SchemaOptions {
    fn default() -> Self {
        Self {
            force_view_types: false,
            binary_as_string: false,
            utf8_mode: Utf8Mode::Strict,
            int96_time_unit: TimeUnit::Nanosecond,
            int96_timezone: None,
            field_matching: FieldMatching::Name,
        }
    }
}

/// Options controlling how a file's footer and page indexes are opened.
///
/// Passed to
/// [`ParquetReader::open_metadata`](crate::ParquetReader::open_metadata),
/// [`AsyncParquetReader::open_metadata`](crate::AsyncParquetReader::open_metadata),
/// [`MetadataDecoder::new`], or [`MetadataDecoder::from_suffix`]. Controls
/// known file length ([`Self::with_file_size`]), initial tail read sizing
/// ([`Self::with_footer_size_hint`]), footer Thrift skipping
/// ([`Self::with_metadata`]), eager page-index loading
/// ([`Self::with_page_index`]), and Parquet-to-native type mapping
/// ([`Self::with_schema`]).
///
/// Start from [`Self::new`] (or [`Default::default`]) and override fields:
///
/// ```
/// # use par1_reader::{OpenOptions, PageIndexPolicy};
/// let options = OpenOptions::new().with_page_index(PageIndexPolicy::Optional);
/// ```
#[derive(Debug, Clone, Default)]
pub struct OpenOptions {
    file_size: Option<u64>,
    footer_size_hint: Option<u64>,
    metadata: MetadataOptions,
    page_index: PageIndexPolicy,
    schema: SchemaOptions,
}

impl OpenOptions {
    /// Default metadata opening options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the file's length, if known (from a listing): saves
    /// [`ParquetReader::open_metadata`](crate::ParquetReader::open_metadata)
    /// and
    /// [`AsyncParquetReader::open_metadata`](crate::AsyncParquetReader::open_metadata)
    /// from querying the source. [`MetadataDecoder::new`] takes the length as
    /// a direct argument instead.
    pub fn with_file_size(mut self, file_size: u64) -> Self {
        self.file_size = Some(file_size);
        self
    }

    /// Sets the length of the first read of the file's tail, instead of the
    /// source's [`IoHints::footer_prefetch`]; the footer's exact length, if
    /// known, saves a second read.
    pub fn with_footer_size_hint(mut self, footer_size_hint: u64) -> Self {
        self.footer_size_hint = Some(footer_size_hint);
        self
    }

    /// Sets [`MetadataOptions`] controlling which footer fields are skipped
    /// while parsing metadata.
    pub fn with_metadata(mut self, metadata: MetadataOptions) -> Self {
        self.metadata = metadata;
        self
    }

    /// Sets whether the page index is loaded on open (default:
    /// [`PageIndexPolicy::Skip`]).
    pub fn with_page_index(mut self, page_index: PageIndexPolicy) -> Self {
        self.page_index = page_index;
        self
    }

    /// Sets the [`SchemaOptions`] controlling how Parquet types map to native
    /// types.
    pub fn with_schema(mut self, schema: SchemaOptions) -> Self {
        self.schema = schema;
        self
    }

    /// The configured file length, if any.
    pub fn file_size(&self) -> Option<u64> {
        self.file_size
    }

    /// The configured initial tail-read length, if any.
    pub fn footer_size_hint(&self) -> Option<u64> {
        self.footer_size_hint
    }

    /// The footer field decoding options.
    pub fn metadata(&self) -> &MetadataOptions {
        &self.metadata
    }

    /// Whether the page index is loaded on open.
    pub fn page_index(&self) -> PageIndexPolicy {
        self.page_index
    }

    /// How the schema is mapped.
    pub fn schema(&self) -> &SchemaOptions {
        &self.schema
    }

    /// Mutable access to how the schema is mapped.
    pub fn schema_mut(&mut self) -> &mut SchemaOptions {
        &mut self.schema
    }
}

/// Lookup interface for Parquet page indexes (`ColumnIndex` and `OffsetIndex`)
/// keyed by `(row_group, leaf_column)`.
///
/// [`PreparedMetadata`] keeps the page index separate from [`ParquetMetaData`]
/// so a cached footer can be paired with lazily loaded indexes via
/// [`PreparedMetadata::with_page_index`] without copying the footer. Lookups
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

/// Prepared metadata of an opened Parquet file: its parsed footer
/// ([`ParquetMetaData`]), mapped native [`IrSchema`], [`LeafMapping`], file
/// size boundary, and optional [`PageIndexProvider`].
///
/// Holds no I/O handle and clones cheaply via reference counts, so it can live
/// in a metadata cache and serve many reads. Load one from a source with
/// [`ParquetReader::open_metadata`](crate::ParquetReader::open_metadata) or
/// [`AsyncParquetReader::open_metadata`](crate::AsyncParquetReader::open_metadata),
/// drive a [`MetadataDecoder`] directly, or build from a cached footer with
/// [`Self::try_new`].
///
/// To adapt the output schema after opening, three remapping methods are
/// available (all keep the parsed footer and attached page index without
/// re-parsing):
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
pub struct PreparedMetadata {
    parquet: Arc<ParquetMetaData>,
    leaf_mapping: Arc<LeafMapping>,
    page_index: Option<Arc<dyn PageIndexProvider>>,
    schema_options: Arc<SchemaOptions>,
    file_size: u64,
}

impl PreparedMetadata {
    /// Prepares reader metadata from an already-parsed footer, for a file of
    /// `file_size` bytes, with the native schema derived under `options`
    /// ([`SchemaOptions`]). Fails if the schema cannot be mapped.
    ///
    /// Embedded `ARROW:schema` key-value metadata is ignored; call
    /// [`Self::with_schema_hint`] or [`Self::with_hint_schema`] to apply
    /// explicit schema hints.
    ///
    /// `file_size` is the length of the file the footer was read from: a
    /// read checks every byte range it asks for against it (see
    /// [`Self::file_size`]), so a wrong size makes valid reads fail rather
    /// than reading past the end.
    ///
    /// A page index inside `parquet` itself
    /// ([`ParquetMetaData::column_index`]) is not used: attach a
    /// [`PageIndexProvider`] with [`Self::with_page_index`].
    pub fn try_new(
        parquet: Arc<ParquetMetaData>,
        file_size: u64,
        options: SchemaOptions,
    ) -> Result<Self> {
        let file = parquet.file_metadata();
        let key_values = file.key_value_metadata();
        let mapping =
            parquet_to_schema(file.schema_descr(), key_values, &ir_options(&options), None)?;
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
            leaf_mapping: Arc::new(LeafMapping::new(mapping)),
            page_index,
            schema_options,
            file_size,
        })
    }

    /// The Parquet metadata.
    pub fn parquet_metadata(&self) -> &Arc<ParquetMetaData> {
        &self.parquet
    }

    /// The Parquet schema.
    pub fn parquet_schema(&self) -> &SchemaDescriptor {
        self.parquet.file_metadata().schema_descr()
    }

    /// The native schema of a read of every mapped column.
    pub fn schema(&self) -> &Arc<IrSchema> {
        self.leaf_mapping.mapping.schema()
    }

    /// The mapping between native fields and Parquet leaf columns.
    pub fn leaf_mapping(&self) -> &LeafMapping {
        &self.leaf_mapping
    }

    /// The attached [`PageIndexProvider`], if loaded.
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
    /// [`Projection::Names`] and [`ColumnTarget::Name`](crate::ColumnTarget::Name).
    pub fn with_requested_schema(&self, schema: &IrSchema) -> Result<Self> {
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

    /// Remaps the file's Parquet schema using `hint` as a non-binding native
    /// type hint, ignoring incompatible hints and retaining the footer, page
    /// indexes, and [`SchemaOptions`].
    pub fn with_schema_hint(&self, hint: &IrSchema) -> Result<Self> {
        let file = self.parquet.file_metadata();
        let hint = HintSchema::from(hint);
        self.remap(parquet_to_schema(
            file.schema_descr(),
            file.key_value_metadata(),
            &ir_options(&self.schema_options),
            Some(&hint),
        )?)
    }

    /// Remaps the file's Parquet schema using a lossless [`HintSchema`],
    /// ignoring unsupported subtrees while retaining hints on sibling fields,
    /// along with the footer, page indexes, and [`SchemaOptions`].
    pub fn with_hint_schema(&self, hint: &HintSchema) -> Result<Self> {
        let file = self.parquet.file_metadata();
        self.remap(parquet_to_schema(
            file.schema_descr(),
            file.key_value_metadata(),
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

    /// The length of the file in bytes, as
    /// [`ParquetReader::open_metadata`](crate::ParquetReader::open_metadata),
    /// [`AsyncParquetReader::open_metadata`](crate::AsyncParquetReader::open_metadata),
    /// a [`MetadataDecoder`], or the caller of [`Self::try_new`] gave it.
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
            + self.parquet.heap_size()
            + self.leaf_mapping.mapping.heap_size()
            + self.leaf_mapping.lookup_heap_size()
            + size_of::<SchemaOptions>()
            + page_index
    }
}

impl AsRef<Self> for PreparedMetadata {
    #[inline]
    fn as_ref(&self) -> &Self {
        self
    }
}

fn ir_options(options: &SchemaOptions) -> ReadSchemaOptions {
    let int96 = (options.int96_time_unit != TimeUnit::Nanosecond
        || options.int96_timezone.is_some())
    .then(|| Int96Timestamp {
        unit: options.int96_time_unit,
        timezone: options.int96_timezone.clone(),
    });
    ReadSchemaOptions {
        force_view_types: options.force_view_types,
        binary_as_string: options.binary_as_string,
        int96,
    }
}

/// The shortest Parquet file: the leading magic, then the footer's length
/// and the trailing magic.
const MIN_FILE_LEN: u64 = (PARQUET_MAGIC.len() + FOOTER_TAIL_LEN) as u64;

/// Fails if a file of `file_size` bytes is too short to be a Parquet file.
fn check_file_size(file_size: u64) -> Result<()> {
    if file_size < MIN_FILE_LEN {
        return Err(ParquetError::general_fmt(format_args!(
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
        Err(ParquetError::invalid_input_fmt(format_args!(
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
        metadata: PreparedMetadata,
        loader: PageIndexLoader,
    },
    /// The metadata is ready.
    Done(PreparedMetadata),
    /// The open failed: the error, until a poll returns it.
    Failed(Option<ParquetError>),
}

/// Reads a footer with the request protocol of
/// [`ParquetScan`](crate::ParquetScan), for a caller doing its own I/O.
///
/// It asks for the tail of the file first, and for the rest of the footer
/// once the tail gives its length, if the tail does not hold it all; then
/// for the page index, if [`OpenOptions::page_index`] asks for it (the
/// indexes that the tail holds are taken from it). Every length in the file
/// is checked against the file's size before anything is asked for, so that
/// no request ends past the end of the file.
///
/// [`ParquetReader::open_metadata`](crate::ParquetReader::open_metadata) and
/// [`AsyncParquetReader::open_metadata`](crate::AsyncParquetReader::open_metadata)
/// drive one over a [`ReadAt`](crate::ReadAt) or
/// [`AsyncReadAt`](crate::AsyncReadAt) source.
#[derive(Debug)]
pub struct MetadataDecoder {
    file_size: u64,
    options: OpenOptions,
    /// The tail read so far, and its file offset.
    tail: Option<(u64, Bytes)>,
    step: Step,
    /// The requests made and not drained yet.
    requests: Vec<IoRequest>,
}

impl MetadataDecoder {
    /// Creates a decoder for a file of `file_size` bytes;
    /// [`OpenOptions::file_size`] is ignored. The first tail read is
    /// [`OpenOptions::footer_size_hint`] bytes, or else
    /// [`IoHints::LOCAL`]'s [`IoHints::footer_prefetch`] (a driver should pass
    /// the hint of its source, as
    /// [`ParquetReader::open_metadata`](crate::ParquetReader::open_metadata)
    /// does); clamped to at least 8 bytes and at most `file_size`.
    ///
    /// A file shorter than the minimum Parquet file length fails the first
    /// [`Self::poll_metadata`] call without emitting a request.
    pub fn new(file_size: u64, options: OpenOptions) -> Self {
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
    pub fn from_suffix(file_size: u64, tail: Bytes, options: OpenOptions) -> Result<Self> {
        let Some(offset) = file_size.checked_sub(tail.len() as u64) else {
            return Err(ParquetError::invalid_input_fmt(format_args!(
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
            _ => Err(ParquetError::invalid_input_fmt(format_args!(
                "I/O request {id:?} does not await an answer from the metadata decoder"
            ))),
        }
    }

    /// Reports that request `id` failed. A failed footer request fails the
    /// open: the next poll returns the error as
    /// [`ParquetErrorKind::Io`](par1_format::errors::ParquetErrorKind::Io). A failed page index
    /// request does so under [`PageIndexPolicy::Required`]; under
    /// [`PageIndexPolicy::Optional`] the page index is left out. An `id`
    /// not awaiting an answer is ignored.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        match &mut self.step {
            Step::WaitTail { id: want, .. } | Step::WaitFooter { id: want, .. } if *want == id => {
                self.step = Step::Failed(Some(ParquetError::io(error)));
            }
            Step::PageIndex { loader, .. } => loader.fail(id, error),
            _ => {}
        }
    }

    /// Returns the [`PreparedMetadata`] once the footer (and page index, if
    /// requested by [`OpenOptions::page_index`]) is read and parsed, or
    /// `Ok(None)` while waiting for [`Self::drain_requests`] answers.
    ///
    /// Idempotent once ready: after returning `Ok(Some(metadata))`, later
    /// calls return a clone of the same [`PreparedMetadata`] without issuing
    /// further I/O. Once an error has been returned, every later call fails.
    pub fn poll_metadata(&mut self) -> Result<Option<PreparedMetadata>> {
        if let Err(e) = self.advance() {
            self.requests.clear();
            self.step = Step::Failed(Some(e));
        }
        match &mut self.step {
            Step::Done(metadata) => Ok(Some(metadata.clone())),
            Step::Failed(error) => Err(error
                .take()
                .unwrap_or_else(|| ParquetError::general("The metadata decoder failed already"))),
            _ => Ok(None),
        }
    }

    /// Requests the tail.
    fn request_tail(&mut self) -> Step {
        let hint = self
            .options
            .footer_size_hint
            .unwrap_or(IoHints::LOCAL.footer_prefetch());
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
            return Err(ParquetError::general("The metadata decoder lost its tail"));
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
            return Err(ParquetError::general_fmt(format_args!(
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
        let parquet = decode_file_metadata(footer, &self.options.metadata)?;
        let metadata = PreparedMetadata::try_new(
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
                return Err(ParquetError::general(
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
        Err(ParquetError::general_fmt(format_args!(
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
    let num_columns = metadata.file_metadata().schema_descr().columns().len();
    match targets
        .iter()
        .find(|&&(rg, col)| rg >= num_row_groups || col >= num_columns)
    {
        Some((rg, col)) => Err(ParquetError::invalid_input_fmt(format_args!(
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
        let context =
            |e: ParquetError| ParquetError::general_fmt(format_args!("{}: {e}", self.describe()));
        match &self.kind {
            IndexKind::Column(leaf) => {
                let index = decode_leaf_column_index(bytes, leaf).map_err(context)?;
                out.memory_size +=
                    size_of::<ColumnIndex>() + index.heap_size() + PAGE_INDEX_ENTRY_SIZE;
                out.column_indexes.insert(key, Arc::new(index));
            }
            IndexKind::Offset => {
                let index = decode_offset_index(bytes).map_err(context)?;
                out.memory_size +=
                    size_of::<OffsetIndex>() + index.heap_size() + PAGE_INDEX_ENTRY_SIZE;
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

/// Reads the page index of selected `(row group, leaf column)` pairs using the
/// request protocol of [`ParquetScan`](crate::ParquetScan), producing a
/// [`ParquetPageIndex`] to attach via [`PreparedMetadata::with_page_index`].
///
/// # Lifecycle
///
/// All index byte ranges are known from the footer at construction time, so
/// `PageIndexLoader` issues a single round of requests and has no polling
/// method:
///
/// 1. Construct with [`Self::new`].
/// 2. Call [`Self::drain_requests`] once to take every pending [`IoRequest`]
///    (coalescing them is up to the caller or an
///    [`IoScheduler`](crate::IoScheduler)).
/// 3. Track completion on the caller side, passing each answer to
///    [`Self::complete`] or [`Self::fail`].
/// 4. Once every drained request has been answered, consume the loader with
///    [`Self::finish`] (strict) or [`Self::finish_lenient`] (drops failed or
///    invalid indexes) and pass the result to
///    [`PreparedMetadata::with_page_index`].
///
/// A target whose column chunk records no index of a requested kind emits no
/// request. An index whose recorded range is negative, empty, ends past
/// [`PreparedMetadata::file_size`], or overlaps another requested index is
/// marked invalid and not requested (keeping decoded bytes bounded by the file
/// size). Invalid indexes fail [`Self::finish`] and are omitted by
/// [`Self::finish_lenient`].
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
    /// checked against its [`PreparedMetadata::file_size`]. Fails if a target
    /// does not exist. A target named twice is loaded once.
    pub fn new<M: AsRef<PreparedMetadata> + ?Sized>(
        metadata: &M,
        targets: &[(usize, usize)],
        load_column_index: bool,
        load_offset_index: bool,
    ) -> Result<Self> {
        let metadata = metadata.as_ref();
        check_targets(&metadata.parquet, targets)?;
        let mut targets = targets.to_vec();
        par1_ir::sort::sort(&mut targets);
        targets.dedup();
        Ok(Self::for_targets(
            metadata,
            targets
                .into_iter()
                .map(|(rg, col)| (rg, col, load_column_index, load_offset_index)),
        ))
    }

    /// A loader for one row group that loads `ColumnIndex` for `ci_leaves` and
    /// `OffsetIndex` for `oi_leaves`, avoiding unnecessary `ColumnIndex` reads
    /// on output-only columns.
    pub(crate) fn for_rg_leaves(
        reader_metadata: &PreparedMetadata,
        row_group: usize,
        ci_leaves: &[usize],
        oi_leaves: &[usize],
    ) -> Self {
        let mut all: Vec<usize> = ci_leaves.iter().chain(oi_leaves.iter()).copied().collect();
        par1_ir::sort::sort_usize(&mut all);
        all.dedup();
        let targets = all.into_iter().map(|col| {
            (
                row_group,
                col,
                ci_leaves.contains(&col),
                oi_leaves.contains(&col),
            )
        });
        Self::for_targets(reader_metadata, targets)
    }

    /// Whether any page index requests are pending or waiting.
    pub(crate) fn has_pending(&self) -> bool {
        !self.requests.is_empty() || !self.awaiting.is_empty()
    }

    /// A loader of every index of `metadata`.
    fn for_all(metadata: &PreparedMetadata) -> Self {
        let num_columns = metadata.parquet_schema().num_columns();
        let targets = (0..metadata.parquet.num_row_groups())
            .flat_map(|rg| (0..num_columns).map(move |col| (rg, col, true, true)));
        Self::for_targets(metadata, targets)
    }

    /// A loader of the indexes requested by `targets`, given as distinct
    /// `(row_group, column, load_column_index, load_offset_index)` tuples.
    fn for_targets(
        reader_metadata: &PreparedMetadata,
        targets: impl Iterator<Item = (usize, usize, bool, bool)>,
    ) -> Self {
        let metadata = reader_metadata.parquet.as_ref();
        let file_size = reader_metadata.file_size;
        let leaves = metadata.file_metadata().schema_descr().columns();
        let mut entries = Vec::new();
        for (row_group, column, load_column_index, load_offset_index) in targets {
            let chunk = metadata
                .row_groups()
                .get(row_group)
                .and_then(|rg| rg.get_column(column));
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
                    entry.state = IndexState::Failed(ParquetError::general_fmt(format_args!(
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
                ParquetError::invalid_input_fmt(format_args!(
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
            entry.state = IndexState::Failed(ParquetError::io(error));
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
            return Err(ParquetError::general_fmt(format_args!(
                "{} page index requests await an answer",
                self.awaiting.len()
            )));
        }
        let mut out = ParquetPageIndex::default();
        for mut entry in self.entries {
            match std::mem::replace(&mut entry.state, IndexState::Waiting) {
                IndexState::Read(bytes) => entry.decode_into(&bytes, &mut out)?,
                IndexState::Failed(err) => {
                    if let par1_format::errors::ParquetErrorKind::Io(e) = err.kind() {
                        return Err(ParquetError::io(io::Error::new(
                            e.kind(),
                            format!("{}: {e}", entry.describe()),
                        )));
                    }
                    return Err(err);
                }
                IndexState::Waiting => {
                    return Err(ParquetError::general_fmt(format_args!(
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
    par1_ir::sort::sort_by(&mut order, |&a, &b| {
        (entries[a].range.start, entries[a].range.end)
            < (entries[b].range.start, entries[b].range.end)
    });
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
        entries[i].state = IndexState::Failed(ParquetError::general(message));
        entries[other].state = IndexState::Failed(ParquetError::general(other_message));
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
    for rg in metadata.row_groups() {
        for chunk in rg.columns() {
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
    par1_ir::sort::sort_u64(&mut offsets);
    offsets.dedup();
    offsets
}

/// Parses a `BloomFilterHeader` and its bitset from the start of `data`.
fn decode_bloom_prefix(data: &[u8]) -> Option<Sbbf> {
    let (header, header_len) = BloomFilterHeader::decode(data).ok()?;
    let bitset_len = header.bitset_length().ok()?;
    let end = header_len.checked_add(bitset_len)?;
    let bitset = data.get(header_len..end)?;
    Sbbf::from_header_and_bitset(&header, bitset).ok()
}

/// Reads the bloom filters of some `(row group, leaf column)` pairs, with
/// the request protocol of [`ParquetScan`](crate::ParquetScan): one round
/// trip when a column chunk records `bloom_filter_length`, or up to two
/// round trips when it is omitted (Parquet < 2.10).
///
/// Every requested range is bounded by [`PreparedMetadata::file_size`]. Targets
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
    /// against [`PreparedMetadata::file_size`]. Fails if a target does not
    /// exist. A target named twice is loaded once.
    pub fn new<M: AsRef<PreparedMetadata> + ?Sized>(
        metadata: &M,
        targets: &[(usize, usize)],
    ) -> Result<Self> {
        let metadata = metadata.as_ref();
        check_targets(&metadata.parquet, targets)?;
        let mut targets = targets.to_vec();
        par1_ir::sort::sort(&mut targets);
        targets.dedup();

        let parquet = metadata.parquet.as_ref();
        let file_size = metadata.file_size;
        let mut sorted_offsets: Option<Vec<u64>> = None;
        let mut entries = Vec::new();
        let mut requests = Vec::new();
        let mut awaiting = HashMap::new();

        for (row_group, column) in targets {
            let rg = parquet.row_group(row_group);
            let Some(chunk) = rg.get_column(column) else {
                return Err(ParquetError::general_fmt(format_args!(
                    "Row group {row_group} has {} column chunks, the schema {} leaves",
                    rg.num_columns(),
                    metadata.parquet_schema().num_columns()
                )));
            };
            let Some(raw_offset) = chunk.bloom_filter_offset() else {
                continue;
            };
            let Ok(offset) = u64::try_from(raw_offset) else {
                continue;
            };
            if offset >= file_size {
                continue;
            }

            let (request, state) = match chunk.bloom_filter_length() {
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
            return Err(ParquetError::invalid_input_fmt(format_args!(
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
                let Ok((header, header_len)) = BloomFilterHeader::decode(&data) else {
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

#[cfg(test)]
mod tests {
    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnChunkMetaData, FileMetaData, ParquetMetaData, RowGroupMetaData,
    };
    use par1_format::schema::{GroupType, PrimitiveType};
    use par1_format::types::{PhysicalType, Repetition};

    use super::*;

    #[test]
    fn bloom_filter_loader_rejects_truncated_row_group_column_chunk() {
        let c0 = PrimitiveType::builder("a", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap()
            .into();
        let c1 = PrimitiveType::builder("b", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap()
            .into();
        let root = GroupType::builder("root")
            .with_fields(vec![c0, c1])
            .build()
            .unwrap();
        let schema = Arc::new(SchemaDescriptor::new(root));
        let file = FileMetaData::new(2, 1, None, None, schema, None);
        let rg = RowGroupMetaData::from_columns([ColumnChunkMetaData::default()]);
        let parquet = Arc::new(ParquetMetaData::new(file, Arc::from(vec![rg])));
        let metadata = PreparedMetadata::try_new(parquet, 100, SchemaOptions::default()).unwrap();

        let err = BloomFilterLoader::new(&metadata, &[(0, 1)]).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::General(_)));
    }
}
