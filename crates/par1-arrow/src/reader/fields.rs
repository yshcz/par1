//! Arrow schema and metadata adapters.

use std::{io, sync::Arc};

use crate::convert::{field_to_arrow, schema_to_arrow};
use crate::schema::arrow_to_ir::{
    physical_hint_schema_from_arrow, reject_virtual_columns_in_schema,
};
use crate::schema::read::embedded_hint_schema;
use crate::schema_from_arrow;
use arrow_schema::{FieldRef, SchemaRef, TimeUnit};
use bytes::Bytes;
use par1_format::metadata::{FileMetadata, FileProperties, MetadataOptions};
use par1_format::schema::SchemaDescriptor;

use super::{
    AsyncReadAt, BloomFilterLoader, Column, ColumnSelector, Columns, ColumnsIter, FieldMatching,
    FooterMode, FooterOptions, IndexErrorPolicy, IoHints, IoRequest, PageIndexKind,
    PageIndexLoader, PageIndexPolicy, PageIndexProvider, ParquetError, ParquetFooter, ReadAt,
    RequestId, Result, RowGroup, RowGroupsIter, Utf8Mode,
};

/// How Parquet types map to Arrow types.
///
/// Start from [`Self::new`] (or [`Default::default`]) and override fields:
///
/// ```
/// # use par1_arrow::reader::SchemaOptions;
/// let options = SchemaOptions::new().with_force_view_types(true);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaOptions {
    use_embedded_arrow_schema: bool,
    force_view_types: bool,
    binary_as_string: bool,
    utf8_mode: Utf8Mode,
    int96_time_unit: Option<TimeUnit>,
    int96_timezone: Option<Arc<str>>,
    field_matching: FieldMatching,
}

impl SchemaOptions {
    /// Default Arrow schema mapping options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Follow the Arrow schema embedded in the file's `ARROW:schema` metadata
    /// when present (default: `true`).
    ///
    /// Requires the `ipc` feature; when `ipc` is disabled, embedded schemas
    /// are ignored and Arrow types are derived from the Parquet schema alone.
    pub fn with_use_embedded_arrow_schema(mut self, use_embedded_arrow_schema: bool) -> Self {
        self.use_embedded_arrow_schema = use_embedded_arrow_schema;
        self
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

    /// Overrides the unit of `INT96` timestamps (default when unset:
    /// nanoseconds).
    ///
    /// When neither this nor [`Self::with_int96_timezone`] is called, a schema
    /// hint (embedded Arrow schema or [`ParquetFile::with_schema_hint`])
    /// determines the unit and timezone of each `INT96` leaf when present,
    /// falling back to `Timestamp(Nanosecond, None)`. Calling this with any
    /// unit (including [`TimeUnit::Nanosecond`]) or setting a timezone
    /// overrides the hint for every `INT96` leaf.
    pub fn with_int96_time_unit(mut self, int96_time_unit: TimeUnit) -> Self {
        self.int96_time_unit = Some(int96_time_unit);
        self
    }

    /// Sets the timezone of `INT96` timestamps (default: none); see
    /// [`Self::with_int96_time_unit`]. The values are not shifted.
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

    /// Whether embedded `ARROW:schema` metadata is followed when present.
    pub fn use_embedded_arrow_schema(&self) -> bool {
        self.use_embedded_arrow_schema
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

    /// The unit of `INT96` timestamps (`TimeUnit::Nanosecond` when unset; see
    /// [`Self::int96_time_unit_override`]).
    pub fn int96_time_unit(&self) -> TimeUnit {
        self.int96_time_unit.unwrap_or(TimeUnit::Nanosecond)
    }

    /// Explicit `INT96` time unit override, if set.
    ///
    /// Distinguishes an omitted unit (`None`) from an explicit
    /// [`Self::with_int96_time_unit`] call (including
    /// `Some(TimeUnit::Nanosecond)`). When both this override and
    /// [`Self::int96_timezone`] are `None`, `INT96` defers to a compatible
    /// schema hint before defaulting to [`TimeUnit::Nanosecond`]; if
    /// [`Self::int96_timezone`] is set while the unit is `None`, the `INT96`
    /// override is active with [`TimeUnit::Nanosecond`].
    pub fn int96_time_unit_override(&self) -> Option<TimeUnit> {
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
            use_embedded_arrow_schema: true,
            force_view_types: false,
            binary_as_string: false,
            utf8_mode: Utf8Mode::Strict,
            int96_time_unit: None,
            int96_timezone: None,
            field_matching: FieldMatching::Name,
        }
    }
}

/// How a file's metadata is opened.
///
/// Start from [`Self::new`] (or [`Default::default`]) and override fields:
///
/// ```
/// # use par1_arrow::reader::{OpenOptions, PageIndexPolicy};
/// let options = OpenOptions::new().with_page_index(PageIndexPolicy::Optional);
/// ```
#[derive(Debug, Clone, Default)]
pub struct OpenOptions {
    footer: FooterOptions,
    page_index: PageIndexPolicy,
    schema: SchemaOptions,
}

impl OpenOptions {
    /// Default metadata opening options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the footer reading and decoding options.
    pub fn with_footer(mut self, footer: FooterOptions) -> Self {
        self.footer = footer;
        self
    }

    /// Sets the file's length, if known (from a listing): saves
    /// [`ParquetFile::open`] and [`ParquetFile::open_async`] from querying
    /// the source. A [`MetadataLoader`] takes the length as an argument
    /// instead.
    pub fn with_file_size(mut self, file_size: u64) -> Self {
        self.footer = self.footer.with_file_size(file_size);
        self
    }

    /// Sets the length of the first read of the file's tail, instead of
    /// [`Self::with_io_hints`] or the source's
    /// [`footer_prefetch`](super::IoHints::footer_prefetch); the footer's
    /// exact length, if known, saves a second read.
    pub fn with_footer_size_hint(mut self, footer_size_hint: u64) -> Self {
        self.footer = self.footer.with_footer_size_hint(footer_size_hint);
        self
    }

    /// Overrides the source's [`ReadAt::hints`] or [`AsyncReadAt::hints`] while
    /// opening the file footer and any eager page index.
    pub fn with_io_hints(mut self, io_hints: IoHints) -> Self {
        self.footer = self.footer.with_io_hints(io_hints);
        self
    }

    /// Sets whether column-chunk footer entries are decoded eagerly on open or
    /// lazily on first use (default: [`FooterMode::Eager`]).
    pub fn with_footer_mode(mut self, footer_mode: FooterMode) -> Self {
        self.footer = self.footer.with_footer_mode(footer_mode);
        self
    }

    /// Sets which footer fields are skipped while parsing metadata.
    pub fn with_metadata(mut self, metadata: MetadataOptions) -> Self {
        self.footer = self.footer.with_metadata(metadata);
        self
    }

    /// Sets whether the page index is loaded on open (default:
    /// [`PageIndexPolicy::Skip`]).
    pub fn with_page_index(mut self, page_index: PageIndexPolicy) -> Self {
        self.page_index = page_index;
        self
    }

    /// Sets how the schema is mapped.
    pub fn with_schema(mut self, schema: SchemaOptions) -> Self {
        self.schema = schema;
        self
    }

    /// The footer reading and decoding options.
    pub fn footer(&self) -> &FooterOptions {
        &self.footer
    }

    /// Mutable access to the footer reading and decoding options.
    pub fn footer_mut(&mut self) -> &mut FooterOptions {
        &mut self.footer
    }

    /// The configured file length, if any.
    pub fn file_size(&self) -> Option<u64> {
        self.footer.file_size()
    }

    /// The configured initial tail-read length, if any.
    pub fn footer_size_hint(&self) -> Option<u64> {
        self.footer.footer_size_hint()
    }

    /// Explicit [`IoHints`] override for opening metadata, if set.
    pub fn io_hints(&self) -> Option<IoHints> {
        self.footer.io_hints()
    }

    /// Whether column-chunk footer entries are decoded eagerly or lazily.
    pub fn footer_mode(&self) -> FooterMode {
        self.footer.footer_mode()
    }

    /// The footer field decoding options.
    pub fn metadata(&self) -> &MetadataOptions {
        self.footer.metadata()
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

impl From<SchemaOptions> for par1_reader::SchemaOptions {
    fn from(options: SchemaOptions) -> Self {
        let mut native = Self::new()
            .with_force_view_types(options.force_view_types)
            .with_binary_as_string(options.binary_as_string)
            .with_utf8_mode(options.utf8_mode)
            .with_field_matching(options.field_matching);
        if let Some(unit) = options.int96_time_unit {
            native = native.with_int96_time_unit(crate::schema::arrow_to_ir::ir_time(unit));
        }
        if let Some(timezone) = options.int96_timezone {
            native = native.with_int96_timezone(timezone);
        }
        native
    }
}

impl From<OpenOptions> for par1_reader::OpenOptions {
    fn from(options: OpenOptions) -> Self {
        Self::new()
            .with_footer(options.footer)
            .with_page_index(options.page_index)
            .with_schema(options.schema.into())
    }
}

/// Maps output Arrow field names, Parquet paths, and Parquet `field_id`s to
/// Parquet leaf column indices, and resolves leaves back to output Arrow
/// fields.
///
/// Lookup keys follow the same conventions as [`Columns`] and
/// [`ColumnSelector`]:
///
/// - A name refers to a flat top-level field of [`ParquetFile::arrow_schema`]
///   (including any rename applied by [`ParquetFile::with_requested_schema`]).
/// - A path is a Parquet column path with one Parquet element name per schema
///   level (including intermediate list/element groups).
/// - A field id is a Parquet `field_id`. Leaves omitted by a requested schema
///   remain reachable by path and field id, while
///   [`Self::arrow_field_for_leaf`] returns `None` for unread leaves.
#[derive(Debug, Clone)]
pub struct LeafMapping {
    file: par1_reader::ParquetFile,
    fields: Arc<[Option<FieldRef>]>,
}

impl LeafMapping {
    /// The leaf of a flat top-level column by output name.
    pub fn leaf_for_name(&self, name: &str) -> Option<usize> {
        self.file.leaf_mapping().leaf_for_name(name)
    }

    /// The leaf at a Parquet path, with one component per schema level.
    pub fn leaf_for_path(&self, path: &[&str]) -> Option<usize> {
        self.file.leaf_mapping().leaf_for_path(path)
    }

    /// The first Parquet leaf with this field id, in schema order.
    pub fn leaf_for_field_id(&self, id: i32) -> Option<usize> {
        self.file.leaf_mapping().leaf_for_field_id(id)
    }

    /// The Arrow field produced from the selected Parquet leaf.
    pub fn arrow_field_for_leaf(&self, leaf: usize) -> Option<&FieldRef> {
        self.fields.get(leaf)?.as_ref()
    }

    /// Resolves a column selection into Parquet leaf indices in schema order.
    pub fn resolve_columns(&self, columns: &Columns) -> Result<Vec<usize>> {
        self.file.leaf_mapping().resolve_columns(columns)
    }
}

/// Shared metadata of an opened Parquet file: its [`ParquetFooter`], mapped
/// Arrow schema, [`LeafMapping`], file length bound, and optional
/// [`PageIndexProvider`].
///
/// Holds no I/O handle, is `Send + Sync`, and clones cheaply via internal
/// reference counts, so one instance can live in a metadata cache and serve
/// concurrent reads. Load one from a source with [`Self::open`] or
/// [`Self::open_async`], drive a [`MetadataLoader`] via
/// [`Self::metadata_loader`] or [`Self::metadata_loader_from_suffix`], wrap an
/// existing [`ParquetFooter`] with [`Self::from_footer`], or build from an
/// existing [`FileMetadata`] (such as the value returned by a writer) via
/// [`Self::from_metadata`].
#[derive(Debug, Clone)]
pub struct ParquetFile {
    pub(super) native: par1_reader::ParquetFile,
    schema: SchemaRef,
    mapping: LeafMapping,
    use_embedded_arrow_schema: bool,
}

impl AsRef<par1_reader::ParquetFile> for ParquetFile {
    #[inline]
    fn as_ref(&self) -> &par1_reader::ParquetFile {
        &self.native
    }
}

impl ParquetFile {
    /// Reads the footer and optionally the page index synchronously, then maps
    /// the Arrow schema.
    pub fn open<R: ReadAt + ?Sized>(source: &R, options: OpenOptions) -> Result<Self> {
        let use_embedded_arrow_schema = options.schema().use_embedded_arrow_schema();
        let native = par1_reader::ParquetFile::open(source, options.into())?;
        Self::from_opened(native, use_embedded_arrow_schema)
    }

    /// Reads the footer and optionally the page index asynchronously, then
    /// maps the Arrow schema.
    pub async fn open_async<R: AsyncReadAt + ?Sized>(
        source: &R,
        options: OpenOptions,
    ) -> Result<Self> {
        let use_embedded_arrow_schema = options.schema().use_embedded_arrow_schema();
        let native = par1_reader::ParquetFile::open_async(source, options.into()).await?;
        Self::from_opened(native, use_embedded_arrow_schema)
    }

    pub(super) fn from_opened(
        native: par1_reader::ParquetFile,
        use_embedded_arrow_schema: bool,
    ) -> Result<Self> {
        let native = if use_embedded_arrow_schema
            && let Some(hint) = embedded_hint_schema(
                native
                    .footer()
                    .properties()
                    .key_value_metadata()
                    .unwrap_or_default(),
            ) {
            native.with_layered_hints(Some(&hint), None)?
        } else {
            native
        };
        Self::from_native(native, use_embedded_arrow_schema)
    }

    /// Wraps a resolved native [`par1_reader::ParquetFile`] into an Arrow
    /// [`ParquetFile`].
    ///
    /// Every caller ensures the physical schema carries no `parquet.virtual.*`
    /// Arrow extension metadata: [`Self::from_opened`] strips it from embedded
    /// `ARROW:schema` hints via [`embedded_hint_schema`],
    /// [`Self::with_requested_schema`] rejects virtual fields up front, and
    /// [`Self::with_schema_hint`] excludes/strips them via
    /// [`physical_hint_schema_from_arrow`].
    fn from_native(
        native: par1_reader::ParquetFile,
        use_embedded_arrow_schema: bool,
    ) -> Result<Self> {
        let schema = schema_to_arrow(native.schema())?;
        debug_assert!(
            reject_virtual_columns_in_schema(&schema).is_ok(),
            "physical ParquetFile schema must not contain parquet.virtual.* extension fields"
        );
        let fields = (0..native.parquet_schema().num_columns())
            .map(|i| {
                native
                    .leaf_mapping()
                    .field_for_leaf(i)
                    .map(field_to_arrow)
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let mapping = LeafMapping {
            file: native.clone(),
            fields: fields.into(),
        };
        Ok(Self {
            native,
            schema,
            mapping,
            use_embedded_arrow_schema,
        })
    }

    /// Starts a pull-driven [`MetadataLoader`] for a file of known length.
    pub fn metadata_loader(file_size: u64, options: OpenOptions) -> MetadataLoader {
        MetadataLoader::new(file_size, options)
    }

    /// Starts a pull-driven [`MetadataLoader`] with a suffix of the file
    /// already in memory.
    pub fn metadata_loader_from_suffix(
        file_size: u64,
        tail: Bytes,
        options: OpenOptions,
    ) -> Result<MetadataLoader> {
        MetadataLoader::from_suffix(file_size, tail, options)
    }

    /// Maps an existing [`ParquetFooter`] to an Arrow [`ParquetFile`] under
    /// `options`, sharing the underlying footer without performing any storage
    /// I/O.
    pub fn from_footer(footer: ParquetFooter, options: SchemaOptions) -> Result<Self> {
        let use_embedded_arrow_schema = options.use_embedded_arrow_schema;
        let native = par1_reader::ParquetFile::from_footer(footer, options.into())?;
        Self::from_opened(native, use_embedded_arrow_schema)
    }

    /// Maps an existing [`FileMetadata`] (such as the value returned by a
    /// writer or stored in a metadata cache) and `file_size` to an Arrow
    /// [`ParquetFile`] under `options`.
    ///
    /// Shares the underlying [`DecodedFooter`](par1_format::metadata::DecodedFooter)
    /// and, when `metadata.page_indexes()` is non-empty, validates its
    /// `(row_group, leaf)` dimensions against the footer and connects it
    /// directly as the file's [`PageIndexProvider`].
    ///
    /// `file_size` is the byte length of the underlying file; subsequent reads
    /// bounds-check every requested byte range against it, so a value smaller
    /// than the actual file causes valid reads to fail rather than reading
    /// past the end.
    pub fn from_metadata(
        metadata: FileMetadata,
        file_size: u64,
        options: SchemaOptions,
    ) -> Result<Self> {
        let use_embedded_arrow_schema = options.use_embedded_arrow_schema;
        let native = par1_reader::ParquetFile::from_metadata(metadata, file_size, options.into())?;
        Self::from_opened(native, use_embedded_arrow_schema)
    }

    /// Gives the native file metadata, with Arrow hints already applied.
    pub fn into_native(self) -> par1_reader::ParquetFile {
        self.native
    }

    /// The shared Parquet footer.
    pub fn footer(&self) -> &ParquetFooter {
        self.native.footer()
    }

    /// File-level properties recorded in the footer.
    pub fn properties(&self) -> &FileProperties {
        self.native.properties()
    }

    /// Total row count recorded in the footer.
    pub fn num_rows(&self) -> i64 {
        self.native.num_rows()
    }

    /// Number of row groups recorded in the footer.
    pub fn num_row_groups(&self) -> usize {
        self.native.num_row_groups()
    }

    /// Number of leaf columns in the Parquet schema.
    pub fn num_columns(&self) -> usize {
        self.native.num_columns()
    }

    /// Resolves `selector` and returns a handle for inspecting its column
    /// chunks across row groups.
    pub fn column(&self, selector: impl Into<ColumnSelector>) -> Result<Column<'_>> {
        self.native.column(selector)
    }

    /// Iterates over all leaf columns in Parquet schema order.
    pub fn columns(&self) -> ColumnsIter<'_> {
        self.native.columns()
    }

    /// Returns a handle for row group `index`, or an error if `index` is out
    /// of range.
    pub fn row_group(&self, index: usize) -> Result<RowGroup<'_>> {
        self.native.row_group(index)
    }

    /// Iterates over all row groups in file order.
    pub fn row_groups(&self) -> RowGroupsIter<'_> {
        self.native.row_groups()
    }

    /// The Parquet schema.
    pub fn parquet_schema(&self) -> &SchemaDescriptor {
        self.native.parquet_schema()
    }

    /// The Arrow schema of a read of every mapped column.
    pub fn arrow_schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// The mapping between Arrow fields and Parquet leaves.
    pub fn leaf_mapping(&self) -> &LeafMapping {
        &self.mapping
    }

    /// The page index, if loaded.
    pub fn page_index(&self) -> Option<&Arc<dyn PageIndexProvider>> {
        self.native.page_index()
    }

    /// Attaches a page index without rebuilding the schema or the footer.
    pub fn with_page_index(&self, provider: Arc<dyn PageIndexProvider>) -> Self {
        let native = self.native.with_page_index(provider);
        Self {
            mapping: LeafMapping {
                file: native.clone(),
                fields: Arc::clone(&self.mapping.fields),
            },
            native,
            schema: Arc::clone(&self.schema),
            use_embedded_arrow_schema: self.use_embedded_arrow_schema,
        }
    }

    /// Remaps the file to a caller-supplied Arrow `schema`, retaining the
    /// underlying footer and page indexes without copying them.
    ///
    /// Columns are matched against the Parquet schema using the
    /// [`FieldMatching`] strategy configured in
    /// [`SchemaOptions::with_field_matching`] (`Name`, `FieldId`, or
    /// `Position`). Returns
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if `schema` contains any top-level or nested `parquet.virtual.*`
    /// virtual column field (register virtual columns via
    /// [`ScanOptions::with_virtual_column`](super::ScanOptions::with_virtual_column)
    /// or
    /// [`ScanOptions::with_virtual_columns`](super::ScanOptions::with_virtual_columns)
    /// instead), or if a requested field or Arrow type cannot be mapped from
    /// the file.
    pub fn with_requested_schema(&self, schema: SchemaRef) -> Result<Self> {
        reject_virtual_columns_in_schema(&schema)?;
        let requested = schema_from_arrow(&schema).map_err(|error| {
            if let par1_format::errors::ParquetErrorKind::NYI(message) = error.kind() {
                ParquetError::invalid_input_fmt(format_args!(
                    "Requested schema cannot be read from Parquet: {message}"
                ))
            } else {
                error
            }
        })?;
        Self::from_native(
            self.native.with_requested_schema(&requested)?,
            self.use_embedded_arrow_schema,
        )
    }

    /// Remaps the file's Parquet schema using `hint` as a non-binding Arrow
    /// type and metadata hint, retaining the underlying footer, page indexes,
    /// and [`SchemaOptions`] without copying them.
    ///
    /// Unlike [`Self::with_requested_schema`], this preserves the file's
    /// Parquet schema structure and matches fields in `hint` by unique name at
    /// the root and within nested structs. Partial, reordered, and superset
    /// (evolved) table schemas apply to uniquely matching fields, while extra
    /// fields, missing fields, ambiguous duplicate names, incompatible field
    /// types, and unsupported Arrow subtrees (such as unions) are ignored
    /// locally without affecting sibling fields.
    ///
    /// Entries carrying `parquet.virtual.*` extension metadata are excluded
    /// from top-level and nested structs before physical matching (and stripped
    /// from container element and map slots) so virtual columns in a table
    /// schema never disrupt matching or attach virtual metadata to physical
    /// Parquet columns.
    ///
    /// At every field and for top-level schema metadata, precedence is:
    ///
    /// 1. Authoritative Parquet metadata (Thrift `PARQUET:field_id` values and
    ///    footer key-value metadata other than `ARROW:schema`).
    /// 2. Compatible type and metadata from `hint` (for example `Utf8View` or
    ///    `PARQUET:field_id` on files written without Thrift field ids).
    /// 3. Compatible type and metadata from the file's embedded `ARROW:schema`,
    ///    when [`SchemaOptions::use_embedded_arrow_schema`] is enabled and the
    ///    `ipc` feature is active.
    /// 4. Default Parquet-to-Arrow mapping.
    ///
    /// Unmentioned or incompatible fields in `hint` therefore keep any
    /// underlying embedded `ARROW:schema` hints when enabled, and calling
    /// `with_schema_hint` again replaces the previous explicit `hint` rather
    /// than accumulating earlier calls. [`SchemaOptions`] (such as
    /// [`SchemaOptions::force_view_types`]) remain active after hint
    /// resolution.
    pub fn with_schema_hint(&self, hint: SchemaRef) -> Result<Self> {
        let explicit = physical_hint_schema_from_arrow(&hint)?;
        let embedded = self
            .use_embedded_arrow_schema
            .then(|| {
                embedded_hint_schema(
                    self.native
                        .footer()
                        .properties()
                        .key_value_metadata()
                        .unwrap_or_default(),
                )
            })
            .flatten();
        let native = self
            .native
            .with_layered_hints(embedded.as_ref(), Some(&explicit))?;
        Self::from_native(native, self.use_embedded_arrow_schema)
    }

    /// The size in bytes of the file.
    pub fn file_size(&self) -> u64 {
        self.native.file_size()
    }

    /// Creates a pull-driven [`PageIndexLoader`] for the requested
    /// `(row_group, leaf, kind)` targets under `policy`.
    pub fn page_index_loader(
        &self,
        targets: &[(usize, usize, PageIndexKind)],
        policy: IndexErrorPolicy,
    ) -> Result<PageIndexLoader> {
        self.native.page_index_loader(targets, policy)
    }

    /// Creates a pull-driven [`BloomFilterLoader`] for the requested
    /// `(row_group, leaf)` targets.
    pub fn bloom_filter_loader(&self, targets: &[(usize, usize)]) -> Result<BloomFilterLoader> {
        self.native.bloom_filter_loader(targets)
    }

    /// The approximate retained metadata size in bytes.
    pub fn memory_size(&self) -> usize {
        self.native.memory_size()
            + self.schema.fields().size()
            + self
                .mapping
                .fields
                .iter()
                .flatten()
                .map(|f| f.size())
                .sum::<usize>()
    }
}

/// Pull-driven footer and optional page-index loader that performs no I/O
/// directly.
///
/// Construct with [`Self::new`] when only the file length is known, or
/// [`Self::from_suffix`] when a tail suffix is already in memory. Loop over
/// [`Self::poll_metadata`], draining pending byte-range requests via
/// [`Self::drain_requests`] and answering them via [`Self::complete`] or
/// [`Self::fail`], until `Ok(Some(ParquetFile))` is returned with the Arrow
/// schema mapped (applying embedded `ARROW:schema` hints when configured and
/// the `ipc` feature is enabled). Polling again after `Ok(Some(_))` returns an
/// error.
#[derive(Debug)]
pub struct MetadataLoader {
    native: par1_reader::MetadataLoader,
    use_embedded_arrow_schema: bool,
}

impl MetadataLoader {
    /// Starts loading metadata of a file of known length.
    pub fn new(file_size: u64, options: OpenOptions) -> Self {
        Self {
            use_embedded_arrow_schema: options.schema.use_embedded_arrow_schema,
            native: par1_reader::MetadataLoader::new(file_size, options.into()),
        }
    }

    /// Starts loading with a suffix of the file already in memory.
    pub fn from_suffix(file_size: u64, tail: Bytes, options: OpenOptions) -> Result<Self> {
        Ok(Self {
            use_embedded_arrow_schema: options.schema.use_embedded_arrow_schema,
            native: par1_reader::MetadataLoader::from_suffix(file_size, tail, options.into())?,
        })
    }

    /// Drains requests for more file bytes.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        self.native.drain_requests(out);
    }

    /// Supplies bytes for a request that completed successfully.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        self.native.complete(id, data)
    }

    /// Supplies the I/O error of a failed request.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        self.native.fail(id, error);
    }

    /// Polls for completed metadata and maps its Arrow schema when ready.
    ///
    /// Returns `Ok(Some(ParquetFile))` once on completion; any subsequent poll
    /// returns an error.
    pub fn poll_metadata(&mut self) -> Result<Option<ParquetFile>> {
        self.native
            .poll_metadata()?
            .map(|native| ParquetFile::from_opened(native, self.use_embedded_arrow_schema))
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_array::builder::{Int64Builder, ListBuilder, MapBuilder, StringBuilder};
    use arrow_array::{
        Array, FixedSizeBinaryArray, Float64Array, Int64Array, LargeStringArray, RecordBatch,
        StringArray, StringViewArray, StructArray,
    };
    use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
    use arrow_schema::{DataType, Field, Fields, Schema, UnionFields, UnionMode};
    use bytes::Bytes;
    use par1_format::errors::ParquetErrorKind;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_writer::ArrowWriterOptions;
    use parquet::file::metadata::KeyValue;
    use parquet::file::properties::WriterProperties;

    use super::*;
    use crate::reader::{
        RowGroupIndex, RowNumber, ScanOptions, SparsePageIndex, is_virtual_column,
    };
    use crate::schema::PARQUET_FIELD_ID_META_KEY;
    use crate::schema::depth::MAX_TYPE_DEPTH;

    fn write_parquet_file(batch: &RecordBatch, skip_arrow_metadata: bool) -> Bytes {
        let mut out = Vec::new();
        let props = WriterProperties::builder()
            .set_key_value_metadata(Some(vec![KeyValue::new(
                "file.origin".to_owned(),
                Some("parquet-kv".to_owned()),
            )]))
            .build();
        let options = ArrowWriterOptions::new()
            .with_properties(props)
            .with_skip_arrow_metadata(skip_arrow_metadata);
        let mut writer =
            ArrowWriter::try_new_with_options(&mut out, batch.schema(), options).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
        Bytes::from(out)
    }

    fn sample_nested_batch() -> RecordBatch {
        let meta_fields = Fields::from(vec![Field::new("tag", DataType::Utf8, true)]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, true),
            Field::new("meta", DataType::Struct(meta_fields.clone()), true),
        ]));
        let meta_array = StructArray::try_new(
            meta_fields,
            vec![Arc::new(StringArray::from(vec![Some("alpha"), None]))],
            None,
        )
        .unwrap();
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(StringArray::from(vec![Some("alice"), Some("bob")])),
                Arc::new(meta_array),
            ],
        )
        .unwrap()
    }

    #[test]
    fn with_schema_hint_attaches_field_ids_types_and_metadata_without_thrift_ids() {
        let input = sample_nested_batch();
        let bytes = write_parquet_file(&input, true);

        let page_index = Arc::new(SparsePageIndex::default());
        let file = ParquetFile::open(
            &bytes,
            OpenOptions::new().with_footer_mode(FooterMode::Lazy),
        )
        .unwrap()
        .with_page_index(Arc::clone(&page_index) as Arc<dyn PageIndexProvider>);

        // The source file has no Thrift field ids and no embedded ARROW:schema.
        assert!(file.arrow_schema().field(0).metadata().is_empty());
        assert_eq!(file.arrow_schema().field(1).data_type(), &DataType::Utf8);
        assert_eq!(file.footer().decoded_chunk_count(), Some(0));

        let hint = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
                    PARQUET_FIELD_ID_META_KEY.to_owned(),
                    "1".to_owned(),
                )])),
                Field::new("name", DataType::Utf8View, true).with_metadata(HashMap::from([
                    (PARQUET_FIELD_ID_META_KEY.to_owned(), "2".to_owned()),
                    ("custom.col".to_owned(), "yes".to_owned()),
                ])),
                Field::new(
                    "meta",
                    DataType::Struct(Fields::from(vec![
                        Field::new("tag", DataType::LargeUtf8, true).with_metadata(HashMap::from(
                            [(PARQUET_FIELD_ID_META_KEY.to_owned(), "4".to_owned())],
                        )),
                    ])),
                    true,
                )
                .with_metadata(HashMap::from([(
                    PARQUET_FIELD_ID_META_KEY.to_owned(),
                    "3".to_owned(),
                )])),
            ],
            HashMap::from([
                ("iceberg.schema".to_owned(), "v2".to_owned()),
                // Parquet KV metadata takes precedence on collision.
                ("file.origin".to_owned(), "hint-ignored".to_owned()),
            ]),
        ));

        let hinted = file.with_schema_hint(hint).unwrap();

        // Applying a schema hint decodes zero column chunks and shares footer + page index.
        assert_eq!(hinted.footer().decoded_chunk_count(), Some(0));
        assert_eq!(hinted.file_size(), file.file_size());
        assert!(Arc::ptr_eq(
            hinted.page_index().unwrap(),
            file.page_index().unwrap()
        ));

        // Schema and field metadata + hinted Arrow types are preserved.
        let schema = hinted.arrow_schema();
        assert_eq!(
            schema.metadata().get("iceberg.schema").map(String::as_str),
            Some("v2")
        );
        assert_eq!(
            schema.metadata().get("file.origin").map(String::as_str),
            Some("parquet-kv")
        );
        assert_eq!(
            schema
                .field(0)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(schema.field(1).data_type(), &DataType::Utf8View);
        assert_eq!(
            schema
                .field(1)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("2")
        );
        assert_eq!(
            schema
                .field(1)
                .metadata()
                .get("custom.col")
                .map(String::as_str),
            Some("yes")
        );
        assert_eq!(
            schema
                .field(2)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("3")
        );
        let DataType::Struct(meta_children) = schema.field(2).data_type() else {
            panic!("expected struct field");
        };
        assert_eq!(meta_children[0].data_type(), &DataType::LargeUtf8);
        assert_eq!(
            meta_children[0]
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("4")
        );

        // LeafMapping reflects the updated Arrow leaf fields as well.
        assert_eq!(
            hinted
                .leaf_mapping()
                .arrow_field_for_leaf(1)
                .unwrap()
                .data_type(),
            &DataType::Utf8View
        );
        assert_eq!(
            hinted
                .leaf_mapping()
                .arrow_field_for_leaf(2)
                .unwrap()
                .data_type(),
            &DataType::LargeUtf8
        );

        // Reading through the hinted ParquetFile produces batches with the hinted types & metadata.
        let batches: Vec<RecordBatch> = hinted
            .scan(ScanOptions::default())
            .unwrap()
            .into_reader(bytes)
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(batches.len(), 1);
        assert!(Arc::ptr_eq(batches[0].schema_ref(), hinted.arrow_schema()));
        let names = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert_eq!(names.value(0), "alice");
        assert_eq!(names.value(1), "bob");
        let meta = batches[0]
            .column(2)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        let tags = meta
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .unwrap();
        assert_eq!(tags.value(0), "alpha");
        assert!(tags.is_null(1));
    }

    #[test]
    fn with_schema_hint_overrides_embedded_arrow_schema_and_keeps_schema_options() {
        let embedded_schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
                    "embedded.id".to_owned(),
                    "kept".to_owned(),
                )])),
                Field::new("name", DataType::LargeUtf8, true).with_metadata(HashMap::from([
                    ("shared.col".to_owned(), "from-embedded".to_owned()),
                    ("embedded.name".to_owned(), "kept".to_owned()),
                ])),
                Field::new("note", DataType::LargeUtf8, true).with_metadata(HashMap::from([(
                    "note.meta".to_owned(),
                    "preserved".to_owned(),
                )])),
            ],
            HashMap::from([
                ("embedded.only".to_owned(), "old".to_owned()),
                ("caller.hint".to_owned(), "from-embedded".to_owned()),
            ]),
        ));
        let input = RecordBatch::try_new(
            Arc::clone(&embedded_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(LargeStringArray::from(vec![Some("x"), Some("y")])),
                Arc::new(LargeStringArray::from(vec![Some("n1"), None])),
            ],
        )
        .unwrap();
        let bytes = write_parquet_file(&input, false);

        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        if cfg!(feature = "ipc") {
            assert_eq!(
                file.arrow_schema().field(1).data_type(),
                &DataType::LargeUtf8
            );
            assert_eq!(
                file.arrow_schema().field(2).data_type(),
                &DataType::LargeUtf8
            );
            assert_eq!(
                file.arrow_schema()
                    .metadata()
                    .get("embedded.only")
                    .map(String::as_str),
                Some("old")
            );
            assert_eq!(
                file.arrow_schema()
                    .metadata()
                    .get("caller.hint")
                    .map(String::as_str),
                Some("from-embedded")
            );
        }

        // Explicit partial hint overrides colliding schema/field metadata and
        // `name`'s Arrow type while preserving non-colliding embedded metadata
        // and omitted field hints.
        let override_hint = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("name", DataType::Utf8View, true).with_metadata(HashMap::from([(
                    "shared.col".to_owned(),
                    "from-hint".to_owned(),
                )])),
            ],
            HashMap::from([
                ("caller.hint".to_owned(), "new".to_owned()),
                // Authoritative Parquet KV metadata still wins on collision.
                ("file.origin".to_owned(), "hint-ignored".to_owned()),
            ]),
        ));
        let hinted = file.with_schema_hint(override_hint).unwrap();
        assert!(std::ptr::eq(
            hinted.footer().as_decoded().unwrap(),
            file.footer().as_decoded().unwrap()
        ));
        assert_eq!(
            hinted.arrow_schema().field(1).data_type(),
            &DataType::Utf8View
        );
        assert_eq!(
            hinted
                .arrow_schema()
                .field(1)
                .metadata()
                .get("shared.col")
                .map(String::as_str),
            Some("from-hint")
        );
        assert_eq!(
            hinted
                .arrow_schema()
                .metadata()
                .get("caller.hint")
                .map(String::as_str),
            Some("new")
        );
        assert_eq!(
            hinted
                .arrow_schema()
                .metadata()
                .get("file.origin")
                .map(String::as_str),
            Some("parquet-kv")
        );
        assert!(
            !hinted
                .arrow_schema()
                .metadata()
                .contains_key(crate::schema::ARROW_SCHEMA_META_KEY)
        );
        if cfg!(feature = "ipc") {
            assert_eq!(
                hinted
                    .arrow_schema()
                    .metadata()
                    .get("embedded.only")
                    .map(String::as_str),
                Some("old")
            );
            assert_eq!(
                hinted
                    .arrow_schema()
                    .field(0)
                    .metadata()
                    .get("embedded.id")
                    .map(String::as_str),
                Some("kept")
            );
            assert_eq!(
                hinted
                    .arrow_schema()
                    .field(1)
                    .metadata()
                    .get("embedded.name")
                    .map(String::as_str),
                Some("kept")
            );
            assert_eq!(
                hinted.arrow_schema().field(2).data_type(),
                &DataType::LargeUtf8
            );
            assert_eq!(
                hinted
                    .arrow_schema()
                    .field(2)
                    .metadata()
                    .get("note.meta")
                    .map(String::as_str),
                Some("preserved")
            );
        }

        // SchemaOptions (such as force_view_types) remain active when applying a hint.
        let forced_view = ParquetFile::open(
            &bytes,
            OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true)),
        )
        .unwrap();
        let plain_hint = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, true),
        ]));
        let still_view = forced_view.with_schema_hint(plain_hint).unwrap();
        assert_eq!(
            still_view.arrow_schema().field(1).data_type(),
            &DataType::Utf8View
        );
        assert_eq!(
            still_view.arrow_schema().field(2).data_type(),
            &DataType::Utf8View
        );
    }

    #[test]
    fn with_schema_hint_ignores_unsupported_subtrees_incompatible_types_and_mismatched_names() {
        let input = sample_nested_batch();
        let bytes = write_parquet_file(&input, true);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

        // Unsupported Union on field 0 and incompatible Int64 on field 2 do not prevent
        // sibling field 1 from receiving its Utf8View type and field-id hint.
        let union_fields =
            UnionFields::try_new([0], [Field::new("v", DataType::Int64, false)]).unwrap();
        let mixed_hint = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Union(union_fields, UnionMode::Dense), false),
            Field::new("name", DataType::Utf8View, true).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_owned(),
                "42".to_owned(),
            )])),
            Field::new("meta", DataType::Int64, true),
        ]));
        let hinted = file.with_schema_hint(mixed_hint).unwrap();
        assert_eq!(hinted.arrow_schema().field(0).data_type(), &DataType::Int64);
        assert_eq!(
            hinted.arrow_schema().field(1).data_type(),
            &DataType::Utf8View
        );
        assert_eq!(
            hinted
                .arrow_schema()
                .field(1)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("42")
        );
        assert!(matches!(
            hinted.arrow_schema().field(2).data_type(),
            DataType::Struct(_)
        ));

        // Mismatched top-level field count / names are ignored without error.
        let mismatched = Arc::new(Schema::new(vec![Field::new(
            "different",
            DataType::Utf8View,
            true,
        )]));
        let unchanged = file.with_schema_hint(mismatched).unwrap();
        assert_eq!(unchanged.arrow_schema(), file.arrow_schema());
    }

    #[test]
    fn with_schema_hint_rejects_excessive_nesting_depth() {
        let input = sample_nested_batch();
        let bytes = write_parquet_file(&input, true);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

        let mut deep = Field::new("leaf", DataType::Int64, true);
        for _ in 0..MAX_TYPE_DEPTH {
            deep = Field::new("wrap", DataType::List(Arc::new(deep)), true);
        }
        let deep_hint = Arc::new(Schema::new(vec![deep]));
        let err = file.with_schema_hint(deep_hint).unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput for deep hint, got {err:?}"
        );
    }

    #[test]
    fn with_schema_hint_preserves_thrift_field_ids_over_omitted_or_conflicting_hints() {
        let meta_fields =
            Fields::from(vec![Field::new("tag", DataType::Utf8, true).with_metadata(
                HashMap::from([(PARQUET_FIELD_ID_META_KEY.to_owned(), "31".to_owned())]),
            )]);
        let input_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_owned(),
                "10".to_owned(),
            )])),
            Field::new("name", DataType::Utf8, true).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_owned(),
                "20".to_owned(),
            )])),
            Field::new("meta", DataType::Struct(meta_fields.clone()), true).with_metadata(
                HashMap::from([(PARQUET_FIELD_ID_META_KEY.to_owned(), "30".to_owned())]),
            ),
            Field::new("no_id", DataType::Int64, true),
        ]));
        let meta_array = StructArray::try_new(
            meta_fields,
            vec![Arc::new(StringArray::from(vec![Some("alpha"), None]))],
            None,
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            input_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec![Some("alice"), Some("bob")])),
                Arc::new(meta_array),
                Arc::new(Int64Array::from(vec![Some(100), None])),
            ],
        )
        .unwrap();
        let bytes = write_parquet_file(&batch, true);

        let file = ParquetFile::open(
            &bytes,
            OpenOptions::new().with_footer_mode(FooterMode::Lazy),
        )
        .unwrap();
        assert_eq!(
            file.parquet_schema().column(0).primitive().field_id(),
            Some(10)
        );
        assert_eq!(
            file.parquet_schema().column(1).primitive().field_id(),
            Some(20)
        );
        assert_eq!(
            file.parquet_schema().column(2).primitive().field_id(),
            Some(31)
        );
        assert_eq!(file.parquet_schema().column(3).primitive().field_id(), None);
        assert_eq!(
            file.arrow_schema()
                .field(2)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("30")
        );

        let hint = Arc::new(Schema::new(vec![
            // Omit PARQUET:field_id while attaching custom hint metadata.
            Field::new("id", DataType::Int64, false)
                .with_metadata(HashMap::from([("custom.id".to_owned(), "kept".to_owned())])),
            // Specify a conflicting PARQUET:field_id alongside Utf8View and custom metadata.
            Field::new("name", DataType::Utf8View, true).with_metadata(HashMap::from([
                (PARQUET_FIELD_ID_META_KEY.to_owned(), "999".to_owned()),
                ("custom.name".to_owned(), "yes".to_owned()),
            ])),
            // Conflicting PARQUET:field_id on struct, omitted PARQUET:field_id on child + LargeUtf8.
            Field::new(
                "meta",
                DataType::Struct(Fields::from(vec![
                    Field::new("tag", DataType::LargeUtf8, true)
                        .with_metadata(HashMap::from([("custom.tag".to_owned(), "v1".to_owned())])),
                ])),
                true,
            )
            .with_metadata(HashMap::from([
                (PARQUET_FIELD_ID_META_KEY.to_owned(), "300".to_owned()),
                ("custom.meta".to_owned(), "struct".to_owned()),
            ])),
            // Attach PARQUET:field_id on a column that has no Thrift field_id.
            Field::new("no_id", DataType::Int64, true).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_owned(),
                "40".to_owned(),
            )])),
        ]));

        let hinted = file.with_schema_hint(hint).unwrap();
        assert_eq!(hinted.footer().decoded_chunk_count(), Some(0));

        let schema = hinted.arrow_schema();
        assert_eq!(
            schema
                .field(0)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("10")
        );
        assert_eq!(
            schema
                .field(0)
                .metadata()
                .get("custom.id")
                .map(String::as_str),
            Some("kept")
        );

        assert_eq!(schema.field(1).data_type(), &DataType::Utf8View);
        assert_eq!(
            schema
                .field(1)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("20")
        );
        assert_eq!(
            schema
                .field(1)
                .metadata()
                .get("custom.name")
                .map(String::as_str),
            Some("yes")
        );

        assert_eq!(
            schema
                .field(2)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("30")
        );
        assert_eq!(
            schema
                .field(2)
                .metadata()
                .get("custom.meta")
                .map(String::as_str),
            Some("struct")
        );
        let DataType::Struct(meta_children) = schema.field(2).data_type() else {
            panic!("expected struct field");
        };
        assert_eq!(meta_children[0].data_type(), &DataType::LargeUtf8);
        assert_eq!(
            meta_children[0]
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("31")
        );
        assert_eq!(
            meta_children[0]
                .metadata()
                .get("custom.tag")
                .map(String::as_str),
            Some("v1")
        );

        assert_eq!(
            schema
                .field(3)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("40")
        );

        // LeafMapping reflects preserved Thrift field IDs and hinted Arrow leaf types.
        assert_eq!(
            hinted
                .leaf_mapping()
                .arrow_field_for_leaf(0)
                .unwrap()
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("10")
        );
        let leaf1 = hinted.leaf_mapping().arrow_field_for_leaf(1).unwrap();
        assert_eq!(leaf1.data_type(), &DataType::Utf8View);
        assert_eq!(
            leaf1
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("20")
        );
        let leaf2 = hinted.leaf_mapping().arrow_field_for_leaf(2).unwrap();
        assert_eq!(leaf2.data_type(), &DataType::LargeUtf8);
        assert_eq!(
            leaf2
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("31")
        );
        assert_eq!(
            hinted
                .leaf_mapping()
                .arrow_field_for_leaf(3)
                .unwrap()
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("40")
        );
    }

    fn uuid_field(name: &str) -> Field {
        Field::new(name, DataType::FixedSizeBinary(16), true).with_metadata(HashMap::from([
            (EXTENSION_TYPE_NAME_KEY.to_owned(), "arrow.uuid".to_owned()),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), "u1".to_owned()),
        ]))
    }

    fn with_field_id(field: Field, id: &str) -> Field {
        let mut meta = field.metadata().clone();
        meta.insert(PARQUET_FIELD_ID_META_KEY.to_owned(), id.to_owned());
        field.with_metadata(meta)
    }

    #[test]
    fn with_schema_hint_ignores_virtual_columns_and_preserves_non_virtual_extensions() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, true),
            Field::new("uuid", DataType::FixedSizeBinary(16), true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec![Some("alice"), Some("bob")])),
                Arc::new(
                    FixedSizeBinaryArray::try_from_iter([[1u8; 16], [2u8; 16]].into_iter())
                        .unwrap(),
                ),
            ],
        )
        .unwrap();
        let bytes = write_parquet_file(&batch, true);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

        let unknown_virtual =
            Field::new("_file", DataType::Utf8, false).with_metadata(HashMap::from([
                (
                    EXTENSION_TYPE_NAME_KEY.to_owned(),
                    "parquet.virtual.file_name".to_owned(),
                ),
                (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
            ]));

        // Trailing, leading, and interleaved virtual columns are excluded from physical matching.
        let hint = Arc::new(Schema::new(vec![
            Field::new("_lead_rg", DataType::Int64, false).with_extension_type(RowGroupIndex),
            with_field_id(Field::new("id", DataType::Int64, false), "1"),
            with_field_id(Field::new("name", DataType::Utf8View, true), "2"),
            unknown_virtual,
            with_field_id(uuid_field("uuid"), "3"),
            Field::new("_pos", DataType::Int64, false).with_extension_type(RowNumber),
        ]));

        let hinted = file.with_schema_hint(hint).unwrap();
        let out = hinted.arrow_schema();
        assert_eq!(out.fields().len(), 3);
        assert_eq!(
            out.field(0)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(out.field(1).data_type(), &DataType::Utf8View);
        assert_eq!(
            out.field(1)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("2")
        );
        assert_eq!(out.field(2).extension_type_name(), Some("arrow.uuid"));
        assert_eq!(out.field(2).extension_type_metadata(), Some("u1"));
        assert_eq!(
            out.field(2)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("3")
        );
        for field in out.fields() {
            assert!(!is_virtual_column(field));
        }
    }

    #[test]
    fn with_schema_hint_does_not_pollute_same_named_physical_column() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("_pos", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(Int64Array::from(vec![100, 200])),
            ],
        )
        .unwrap();
        let bytes = write_parquet_file(&batch, true);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

        let hint = Arc::new(Schema::new(vec![
            with_field_id(Field::new("id", DataType::Int64, false), "1"),
            with_field_id(
                Field::new("_pos", DataType::Int64, false).with_extension_type(RowNumber),
                "2",
            ),
        ]));

        let hinted = file.with_schema_hint(hint).unwrap();
        let pos_field = hinted.arrow_schema().field(1);
        assert_eq!(pos_field.name(), "_pos");
        assert!(!is_virtual_column(pos_field));
        assert!(!pos_field.metadata().contains_key(EXTENSION_TYPE_NAME_KEY));
        assert!(
            !pos_field
                .metadata()
                .contains_key(EXTENSION_TYPE_METADATA_KEY)
        );
        let leaf_field = hinted.leaf_mapping().arrow_field_for_leaf(1).unwrap();
        assert!(!is_virtual_column(leaf_field));
    }

    #[test]
    fn with_schema_hint_isolates_nested_struct_list_and_map_virtual_extensions() {
        // 1. Nested struct hint with an extra virtual child still applies sibling hints cleanly.
        let nested_bytes = write_parquet_file(&sample_nested_batch(), true);
        let nested_file = ParquetFile::open(&nested_bytes, OpenOptions::default()).unwrap();
        let extra_virtual_hint = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
            Field::new(
                "meta",
                DataType::Struct(Fields::from(vec![
                    Field::new("tag", DataType::LargeUtf8, true),
                    Field::new("_v", DataType::Int64, false).with_extension_type(RowNumber),
                ])),
                true,
            ),
        ]));
        let hinted = nested_file.with_schema_hint(extra_virtual_hint).unwrap();
        let DataType::Struct(meta_children) = hinted.arrow_schema().field(2).data_type() else {
            panic!("expected struct");
        };
        assert_eq!(meta_children.len(), 1);
        assert_eq!(meta_children[0].data_type(), &DataType::LargeUtf8);
        assert!(!is_virtual_column(&meta_children[0]));

        // 2. Nested struct with a same-named physical child `_v` is never tagged as virtual.
        let same_name_fields = Fields::from(vec![
            Field::new("tag", DataType::Utf8, true),
            Field::new("_v", DataType::Int64, false),
        ]);
        let same_name_schema = Arc::new(Schema::new(vec![Field::new(
            "meta",
            DataType::Struct(same_name_fields.clone()),
            true,
        )]));
        let same_name_batch = RecordBatch::try_new(
            same_name_schema,
            vec![Arc::new(
                StructArray::try_new(
                    same_name_fields,
                    vec![
                        Arc::new(StringArray::from(vec![Some("a"), Some("b")])),
                        Arc::new(Int64Array::from(vec![7, 8])),
                    ],
                    None,
                )
                .unwrap(),
            )],
        )
        .unwrap();
        let same_name_bytes = write_parquet_file(&same_name_batch, true);
        let same_name_file = ParquetFile::open(&same_name_bytes, OpenOptions::default()).unwrap();
        let same_name_hint = Arc::new(Schema::new(vec![Field::new(
            "meta",
            DataType::Struct(Fields::from(vec![
                Field::new("tag", DataType::LargeUtf8, true),
                Field::new("_v", DataType::Int64, false).with_extension_type(RowNumber),
            ])),
            true,
        )]));
        let hinted_same = same_name_file.with_schema_hint(same_name_hint).unwrap();
        let DataType::Struct(children) = hinted_same.arrow_schema().field(0).data_type() else {
            panic!("expected struct");
        };
        assert_eq!(children.len(), 2);
        assert!(!is_virtual_column(&children[1]));
        assert!(!children[1].metadata().contains_key(EXTENSION_TYPE_NAME_KEY));

        // 3. List elements and Map key/value slots keep container hints while stripping virtual metadata.
        let mut list_builder = ListBuilder::new(Int64Builder::new());
        list_builder.values().append_value(1);
        list_builder.values().append_value(2);
        list_builder.append(true);
        let list_array = list_builder.finish();

        let mut map_builder = MapBuilder::new(None, StringBuilder::new(), Int64Builder::new());
        map_builder.keys().append_value("k");
        map_builder.values().append_value(99);
        map_builder.append(true).unwrap();
        let map_array = map_builder.finish();

        let container_schema = Arc::new(Schema::new(vec![
            Field::new("items", list_array.data_type().clone(), true),
            Field::new("attrs", map_array.data_type().clone(), true),
        ]));
        let container_batch = RecordBatch::try_new(
            container_schema,
            vec![Arc::new(list_array), Arc::new(map_array)],
        )
        .unwrap();
        let container_bytes = write_parquet_file(&container_batch, true);
        let container_file = ParquetFile::open(&container_bytes, OpenOptions::default()).unwrap();

        let list_elem_hint = with_field_id(
            Field::new("item", DataType::Int64, true).with_extension_type(RowNumber),
            "51",
        );
        let mut map_val_meta = HashMap::from([("val.note".to_owned(), "kept".to_owned())]);
        let mut map_val_hint = Field::new("value", DataType::Int64, true);
        map_val_hint.try_with_extension_type(RowGroupIndex).unwrap();
        map_val_meta.extend(map_val_hint.metadata().clone());
        map_val_hint = map_val_hint.with_metadata(map_val_meta);

        let container_hint = Arc::new(Schema::new(vec![
            Field::new("items", DataType::LargeList(Arc::new(list_elem_hint)), true),
            Field::new(
                "attrs",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            Field::new("keys", DataType::Utf8View, false),
                            map_val_hint,
                        ])),
                        false,
                    )),
                    true,
                ),
                true,
            ),
        ]));

        let hinted_container = container_file.with_schema_hint(container_hint).unwrap();
        let DataType::LargeList(elem_out) = hinted_container.arrow_schema().field(0).data_type()
        else {
            panic!("expected LargeList hint to apply");
        };
        assert!(!is_virtual_column(elem_out));
        assert!(!elem_out.metadata().contains_key(EXTENSION_TYPE_NAME_KEY));
        assert!(
            !elem_out
                .metadata()
                .contains_key(EXTENSION_TYPE_METADATA_KEY)
        );
        assert_eq!(
            elem_out
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("51")
        );

        let DataType::Map(entries_out, true) = hinted_container.arrow_schema().field(1).data_type()
        else {
            panic!("expected sorted Map hint to apply");
        };
        let DataType::Struct(kv_out) = entries_out.data_type() else {
            panic!("expected map entries struct");
        };
        assert_eq!(kv_out[0].data_type(), &DataType::Utf8View);
        assert!(!is_virtual_column(&kv_out[1]));
        assert!(!kv_out[1].metadata().contains_key(EXTENSION_TYPE_NAME_KEY));
        assert!(
            !kv_out[1]
                .metadata()
                .contains_key(EXTENSION_TYPE_METADATA_KEY)
        );
        assert_eq!(
            kv_out[1].metadata().get("val.note").map(String::as_str),
            Some("kept")
        );
    }

    #[test]
    fn with_requested_schema_rejects_virtual_columns_and_allows_non_virtual_extensions() {
        let meta_fields = Fields::from(vec![
            with_field_id(Field::new("tag", DataType::Utf8, true), "4"),
            with_field_id(Field::new("_nested", DataType::Int64, false), "5"),
        ]);
        let input_schema = Arc::new(Schema::new(vec![
            with_field_id(Field::new("id", DataType::Int64, false), "1"),
            with_field_id(Field::new("_pos", DataType::Int64, false), "2"),
            with_field_id(
                Field::new("meta", DataType::Struct(meta_fields.clone()), true),
                "3",
            ),
            with_field_id(Field::new("uuid", DataType::FixedSizeBinary(16), true), "6"),
        ]));
        let batch = RecordBatch::try_new(
            input_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(
                    StructArray::try_new(
                        meta_fields,
                        vec![
                            Arc::new(StringArray::from(vec![Some("a"), None])),
                            Arc::new(Int64Array::from(vec![100, 200])),
                        ],
                        None,
                    )
                    .unwrap(),
                ),
                Arc::new(
                    FixedSizeBinaryArray::try_from_iter([[3u8; 16], [4u8; 16]].into_iter())
                        .unwrap(),
                ),
            ],
        )
        .unwrap();
        let bytes = write_parquet_file(&batch, true);

        for matching in [
            FieldMatching::Name,
            FieldMatching::FieldId,
            FieldMatching::Position,
        ] {
            let file = ParquetFile::open(
                &bytes,
                OpenOptions::new().with_schema(SchemaOptions::new().with_field_matching(matching)),
            )
            .unwrap();

            // Top-level virtual column matching name, field_id, and position is rejected.
            let top_rn = Arc::new(Schema::new(vec![
                with_field_id(Field::new("id", DataType::Int64, false), "1"),
                with_field_id(
                    Field::new("_pos", DataType::Int64, false).with_extension_type(RowNumber),
                    "2",
                ),
            ]));
            let err = file.with_requested_schema(top_rn).unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "expected InvalidInput for {matching:?}, got {err:?}"
            );
            let msg = err.to_string();
            assert!(msg.contains("_pos"), "{msg}");
            assert!(msg.contains("parquet.virtual.row_number"), "{msg}");
            assert!(msg.contains("ScanOptions::with_virtual_column"), "{msg}");

            // Unknown parquet.virtual.* extension is rejected.
            let unknown = Arc::new(Schema::new(vec![with_field_id(
                Field::new("_file", DataType::Utf8, false).with_metadata(HashMap::from([
                    (
                        EXTENSION_TYPE_NAME_KEY.to_owned(),
                        "parquet.virtual.file_name".to_owned(),
                    ),
                    (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
                ])),
                "1",
            )]));
            let err = file.with_requested_schema(unknown).unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "expected InvalidInput for {matching:?}, got {err:?}"
            );
            assert!(err.to_string().contains("parquet.virtual.file_name"));

            // Nested struct virtual child is rejected.
            let nested = Arc::new(Schema::new(vec![
                with_field_id(Field::new("id", DataType::Int64, false), "1"),
                with_field_id(Field::new("_pos", DataType::Int64, false), "2"),
                with_field_id(
                    Field::new(
                        "meta",
                        DataType::Struct(Fields::from(vec![
                            with_field_id(Field::new("tag", DataType::Utf8, true), "4"),
                            with_field_id(
                                Field::new("_nested", DataType::Int64, false)
                                    .with_extension_type(RowGroupIndex),
                                "5",
                            ),
                        ])),
                        true,
                    ),
                    "3",
                ),
            ]));
            let err = file.with_requested_schema(nested).unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "expected InvalidInput for {matching:?}, got {err:?}"
            );
            let msg = err.to_string();
            assert!(msg.contains("_nested"), "{msg}");
            assert!(msg.contains("parquet.virtual.row_group_index"), "{msg}");

            // Non-virtual Arrow extensions pass through cleanly.
            let with_uuid = Arc::new(Schema::new(vec![
                with_field_id(Field::new("id", DataType::Int64, false), "1"),
                with_field_id(Field::new("_pos", DataType::Int64, false), "2"),
                with_field_id(
                    Field::new(
                        "meta",
                        DataType::Struct(Fields::from(vec![with_field_id(
                            Field::new("tag", DataType::Utf8, true),
                            "4",
                        )])),
                        true,
                    ),
                    "3",
                ),
                with_field_id(uuid_field("uuid"), "6"),
            ]));
            let remapped = file.with_requested_schema(with_uuid).unwrap();
            let uuid_out = remapped.arrow_schema().field(3);
            assert_eq!(uuid_out.extension_type_name(), Some("arrow.uuid"));
            assert_eq!(uuid_out.extension_type_metadata(), Some("u1"));
        }
    }

    #[test]
    fn embedded_arrow_schema_strips_virtual_extensions_and_keeps_sibling_hints() {
        let mut pos_field = Field::new("_pos", DataType::Int64, false).with_metadata(
            HashMap::from([("custom.pos".to_owned(), "keep".to_owned())]),
        );
        pos_field.try_with_extension_type(RowNumber).unwrap();

        let meta_fields = Fields::from(vec![
            Field::new("tag", DataType::Utf8View, true),
            Field::new("_rg", DataType::Int64, false).with_extension_type(RowGroupIndex),
        ]);
        let embedded_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::LargeUtf8, true),
            pos_field,
            uuid_field("uuid"),
            Field::new("meta", DataType::Struct(meta_fields.clone()), true),
        ]));
        let batch = RecordBatch::try_new(
            embedded_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(LargeStringArray::from(vec![Some("alice"), Some("bob")])),
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(
                    FixedSizeBinaryArray::try_from_iter([[5u8; 16], [6u8; 16]].into_iter())
                        .unwrap(),
                ),
                Arc::new(
                    StructArray::try_new(
                        meta_fields,
                        vec![
                            Arc::new(StringViewArray::from(vec![Some("x"), None])),
                            Arc::new(Int64Array::from(vec![0, 0])),
                        ],
                        None,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let bytes = write_parquet_file(&batch, false);

        let opened = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        let from_footer =
            ParquetFile::from_footer(opened.footer().clone(), SchemaOptions::default()).unwrap();

        for file in [&opened, &from_footer] {
            let out = file.arrow_schema();
            assert_eq!(out.fields().len(), 5);

            // Physical _pos has virtual extension metadata stripped.
            let pos_out = out.field(2);
            assert_eq!(pos_out.name(), "_pos");
            assert!(!is_virtual_column(pos_out));
            assert!(!pos_out.metadata().contains_key(EXTENSION_TYPE_NAME_KEY));
            assert!(!pos_out.metadata().contains_key(EXTENSION_TYPE_METADATA_KEY));
            assert!(!is_virtual_column(
                file.leaf_mapping().arrow_field_for_leaf(2).unwrap()
            ));

            // Nested physical _rg has virtual extension metadata stripped.
            let DataType::Struct(meta_children) = out.field(4).data_type() else {
                panic!("expected struct");
            };
            assert!(!is_virtual_column(&meta_children[1]));
            assert!(
                !meta_children[1]
                    .metadata()
                    .contains_key(EXTENSION_TYPE_NAME_KEY)
            );
            assert!(
                !meta_children[1]
                    .metadata()
                    .contains_key(EXTENSION_TYPE_METADATA_KEY)
            );

            if cfg!(feature = "ipc") {
                // Sibling embedded Arrow hints remain active.
                assert_eq!(out.field(1).data_type(), &DataType::LargeUtf8);
                assert_eq!(meta_children[0].data_type(), &DataType::Utf8View);
                // Non-virtual metadata on _pos and non-virtual extension on uuid are preserved.
                assert_eq!(
                    pos_out.metadata().get("custom.pos").map(String::as_str),
                    Some("keep")
                );
                assert_eq!(out.field(3).extension_type_name(), Some("arrow.uuid"));
                assert_eq!(out.field(3).extension_type_metadata(), Some("u1"));
            }
        }
    }

    #[test]
    fn with_schema_hint_preserves_compatible_hints_across_schema_evolution() {
        let file_schema = Arc::new(Schema::new(vec![
            with_field_id(Field::new("id", DataType::Int64, false), "1"),
            Field::new("name", DataType::LargeUtf8, true),
            Field::new("price", DataType::Float64, true).with_metadata(HashMap::from([
                ("currency".to_owned(), "USD".to_owned()),
                ("unit".to_owned(), "dollars".to_owned()),
            ])),
        ]));
        let input = RecordBatch::try_new(
            file_schema,
            vec![
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(LargeStringArray::from(vec![Some("widget"), Some("gadget")])),
                Arc::new(Float64Array::from(vec![Some(9.5), None])),
            ],
        )
        .unwrap();
        let bytes = write_parquet_file(&input, false);

        let file = ParquetFile::open(
            &bytes,
            OpenOptions::new().with_footer_mode(FooterMode::Lazy),
        )
        .unwrap();
        assert_eq!(
            file.parquet_schema().column(0).primitive().field_id(),
            Some(1)
        );
        assert_eq!(file.footer().decoded_chunk_count(), Some(0));

        // Evolved table schema: reordered columns, conflicting field_id on `id`,
        // extra evolved column `category`, omitted legacy column `price`, and a
        // virtual column `_pos`.
        let evolved_hint = Arc::new(Schema::new(vec![
            Field::new("name", DataType::Utf8View, true),
            with_field_id(
                Field::new("id", DataType::Int64, false)
                    .with_metadata(HashMap::from([("table.pk".to_owned(), "true".to_owned())])),
                "99",
            ),
            Field::new("category", DataType::Utf8, true),
            Field::new("_pos", DataType::Int64, false).with_extension_type(RowNumber),
        ]));

        let hinted = file.with_schema_hint(evolved_hint).unwrap();
        assert_eq!(hinted.footer().decoded_chunk_count(), Some(0));

        let out = hinted.arrow_schema();
        assert_eq!(out.fields().len(), 3);
        assert_eq!(out.field(0).name(), "id");
        assert_eq!(out.field(1).name(), "name");
        assert_eq!(out.field(2).name(), "price");

        // `id` keeps authoritative Thrift field_id=1 while accepting compatible extra metadata.
        assert_eq!(
            out.field(0)
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            out.field(0).metadata().get("table.pk").map(String::as_str),
            Some("true")
        );

        // `name` upgrades from embedded LargeUtf8 to explicit Utf8View.
        assert_eq!(out.field(1).data_type(), &DataType::Utf8View);
        assert_eq!(
            hinted
                .leaf_mapping()
                .arrow_field_for_leaf(1)
                .unwrap()
                .data_type(),
            &DataType::Utf8View
        );

        // `price` was absent from the evolved hint and keeps embedded custom metadata.
        assert_eq!(out.field(2).data_type(), &DataType::Float64);
        if cfg!(feature = "ipc") {
            assert_eq!(
                out.field(2).metadata().get("currency").map(String::as_str),
                Some("USD")
            );
            assert_eq!(
                out.field(2).metadata().get("unit").map(String::as_str),
                Some("dollars")
            );
            assert_eq!(
                hinted
                    .leaf_mapping()
                    .arrow_field_for_leaf(2)
                    .unwrap()
                    .metadata()
                    .get("currency")
                    .map(String::as_str),
                Some("USD")
            );
        }

        // Extra evolved column and virtual column are ignored without leaking metadata.
        assert!(out.index_of("category").is_err());
        assert!(out.index_of("_pos").is_err());
        for field in out.fields() {
            assert!(!is_virtual_column(field));
            assert!(!field.metadata().contains_key(EXTENSION_TYPE_NAME_KEY));
            assert!(!field.metadata().contains_key(EXTENSION_TYPE_METADATA_KEY));
        }

        // Scanning produces batches with the upgraded Utf8View column and original values.
        let batches: Vec<RecordBatch> = hinted
            .scan(ScanOptions::default())
            .unwrap()
            .into_reader(bytes)
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(batches.len(), 1);
        assert!(Arc::ptr_eq(batches[0].schema_ref(), hinted.arrow_schema()));
        let names = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert_eq!(names.value(0), "widget");
        assert_eq!(names.value(1), "gadget");
    }

    #[test]
    fn with_schema_hint_incompatible_or_unsupported_fields_preserve_embedded_hints() {
        let embedded_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false)
                .with_metadata(HashMap::from([("emb.id".to_owned(), "v1".to_owned())])),
            Field::new("name", DataType::LargeUtf8, true)
                .with_metadata(HashMap::from([("emb.name".to_owned(), "v2".to_owned())])),
            Field::new("tag", DataType::LargeUtf8, true)
                .with_metadata(HashMap::from([("emb.tag".to_owned(), "v3".to_owned())])),
            Field::new("note", DataType::LargeUtf8, true)
                .with_metadata(HashMap::from([("emb.note".to_owned(), "v4".to_owned())])),
        ]));
        let batch = RecordBatch::try_new(
            embedded_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(LargeStringArray::from(vec![Some("a"), Some("b")])),
                Arc::new(LargeStringArray::from(vec![Some("t1"), None])),
                Arc::new(LargeStringArray::from(vec![Some("n1"), Some("n2")])),
            ],
        )
        .unwrap();
        let bytes = write_parquet_file(&batch, false);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

        let union_fields =
            UnionFields::try_new([0], [Field::new("v", DataType::Int64, false)]).unwrap();
        let explicit_hint = Arc::new(Schema::new(vec![
            // Unsupported Union type: must not leak metadata and must keep embedded metadata.
            Field::new("id", DataType::Union(union_fields, UnionMode::Dense), false)
                .with_metadata(HashMap::from([("bad.id".to_owned(), "leak".to_owned())])),
            // Incompatible scalar type: must not leak metadata and must keep embedded LargeUtf8.
            Field::new("name", DataType::Int32, true)
                .with_metadata(HashMap::from([("bad.name".to_owned(), "leak".to_owned())])),
            // Compatible sibling still adopts explicit Utf8View and merges metadata.
            Field::new("tag", DataType::Utf8View, true).with_metadata(HashMap::from([(
                "explicit.tag".to_owned(),
                "ok".to_owned(),
            )])),
            // Ambiguous duplicate names in explicit hint are ignored locally.
            Field::new("note", DataType::Utf8View, true)
                .with_metadata(HashMap::from([("dup.note".to_owned(), "1".to_owned())])),
            Field::new("note", DataType::Utf8, true)
                .with_metadata(HashMap::from([("dup.note".to_owned(), "2".to_owned())])),
        ]));

        let hinted = file.with_schema_hint(explicit_hint).unwrap();
        let out = hinted.arrow_schema();

        assert_eq!(out.field(0).data_type(), &DataType::Int64);
        assert!(!out.field(0).metadata().contains_key("bad.id"));
        assert!(!out.field(1).metadata().contains_key("bad.name"));
        assert_eq!(out.field(2).data_type(), &DataType::Utf8View);
        assert_eq!(
            out.field(2)
                .metadata()
                .get("explicit.tag")
                .map(String::as_str),
            Some("ok")
        );
        assert!(!out.field(3).metadata().contains_key("dup.note"));

        if cfg!(feature = "ipc") {
            assert_eq!(
                out.field(0).metadata().get("emb.id").map(String::as_str),
                Some("v1")
            );
            assert_eq!(out.field(1).data_type(), &DataType::LargeUtf8);
            assert_eq!(
                out.field(1).metadata().get("emb.name").map(String::as_str),
                Some("v2")
            );
            assert_eq!(
                out.field(2).metadata().get("emb.tag").map(String::as_str),
                Some("v3")
            );
            assert_eq!(out.field(3).data_type(), &DataType::LargeUtf8);
            assert_eq!(
                out.field(3).metadata().get("emb.note").map(String::as_str),
                Some("v4")
            );
        } else {
            assert_eq!(out.field(1).data_type(), &DataType::Utf8);
            assert_eq!(out.field(3).data_type(), &DataType::Utf8);
        }
    }

    #[test]
    fn with_schema_hint_respects_disabled_embedded_arrow_schema() {
        let embedded_schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("id", DataType::Int64, false)
                    .with_metadata(HashMap::from([("emb.id".to_owned(), "hidden".to_owned())])),
                Field::new("name", DataType::LargeUtf8, true).with_metadata(HashMap::from([(
                    "emb.name".to_owned(),
                    "hidden".to_owned(),
                )])),
                Field::new("bio", DataType::LargeUtf8, true)
                    .with_metadata(HashMap::from([("emb.bio".to_owned(), "hidden".to_owned())])),
            ],
            HashMap::from([("emb.schema".to_owned(), "hidden".to_owned())]),
        ));
        let batch = RecordBatch::try_new(
            embedded_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(LargeStringArray::from(vec![Some("alice"), Some("bob")])),
                Arc::new(LargeStringArray::from(vec![Some("bio1"), None])),
            ],
        )
        .unwrap();
        let bytes = write_parquet_file(&batch, false);

        let no_embedded = SchemaOptions::new().with_use_embedded_arrow_schema(false);
        let opened =
            ParquetFile::open(&bytes, OpenOptions::new().with_schema(no_embedded.clone())).unwrap();
        let from_footer =
            ParquetFile::from_footer(opened.footer().clone(), no_embedded.clone()).unwrap();
        let with_index = opened
            .with_page_index(Arc::new(SparsePageIndex::default()) as Arc<dyn PageIndexProvider>);
        let after_requested = opened
            .with_requested_schema(Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("name", DataType::Utf8, true),
                Field::new("bio", DataType::Utf8, true),
            ])))
            .unwrap();
        let mut loader = ParquetFile::metadata_loader_from_suffix(
            bytes.len() as u64,
            bytes.clone(),
            OpenOptions::new().with_schema(no_embedded.clone()),
        )
        .unwrap();
        let from_loader = loader.poll_metadata().unwrap().unwrap();
        let decoded_meta = par1_format::metadata::FileMetadata::new(
            Arc::new(opened.footer().as_decoded().unwrap().clone()),
            par1_format::metadata::PageIndexSet::default(),
        );
        let from_metadata =
            ParquetFile::from_metadata(decoded_meta, bytes.len() as u64, no_embedded).unwrap();

        let partial_hint = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("name", DataType::Utf8View, true).with_metadata(HashMap::from([(
                    "caller.name".to_owned(),
                    "yes".to_owned(),
                )])),
            ],
            HashMap::from([
                ("caller.schema".to_owned(), "yes".to_owned()),
                (
                    crate::schema::ARROW_SCHEMA_META_KEY.to_owned(),
                    "must-be-stripped".to_owned(),
                ),
            ]),
        ));

        for file in [
            &opened,
            &from_footer,
            &from_loader,
            &from_metadata,
            &with_index,
            &after_requested,
        ] {
            let hinted = file.with_schema_hint(Arc::clone(&partial_hint)).unwrap();
            let out = hinted.arrow_schema();

            // Explicit partial hint applies to `name` and schema metadata.
            assert_eq!(out.field(1).data_type(), &DataType::Utf8View);
            assert_eq!(
                out.field(1)
                    .metadata()
                    .get("caller.name")
                    .map(String::as_str),
                Some("yes")
            );
            assert_eq!(
                out.metadata().get("caller.schema").map(String::as_str),
                Some("yes")
            );
            assert!(
                !out.metadata()
                    .contains_key(crate::schema::ARROW_SCHEMA_META_KEY)
            );
            assert_eq!(
                out.metadata().get("file.origin").map(String::as_str),
                Some("parquet-kv")
            );

            // Disabled embedded ARROW:schema is never resurrected on matched or omitted fields.
            assert!(!out.metadata().contains_key("emb.schema"));
            assert!(!out.field(0).metadata().contains_key("emb.id"));
            assert!(!out.field(1).metadata().contains_key("emb.name"));
            assert_eq!(out.field(2).data_type(), &DataType::Utf8);
            assert!(!out.field(2).metadata().contains_key("emb.bio"));
        }

        // Conversely, with embedded schemas enabled, `with_page_index` preserves that flag.
        let enabled_with_index = ParquetFile::open(&bytes, OpenOptions::default())
            .unwrap()
            .with_page_index(Arc::new(SparsePageIndex::default()) as Arc<dyn PageIndexProvider>);
        let hinted_enabled = enabled_with_index.with_schema_hint(partial_hint).unwrap();
        if cfg!(feature = "ipc") {
            assert_eq!(
                hinted_enabled.arrow_schema().field(2).data_type(),
                &DataType::LargeUtf8
            );
            assert_eq!(
                hinted_enabled
                    .arrow_schema()
                    .metadata()
                    .get("emb.schema")
                    .map(String::as_str),
                Some("hidden")
            );
        }
    }

    #[test]
    fn with_schema_hint_is_invariant_to_field_order_and_virtual_columns() {
        let meta_fields = Fields::from(vec![
            Field::new("a", DataType::Utf8, true),
            Field::new("b", DataType::Int64, false)
                .with_metadata(HashMap::from([("emb.b".to_owned(), "kept".to_owned())])),
        ]);
        let file_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, true),
            Field::new("meta", DataType::Struct(meta_fields.clone()), true),
        ]));
        let meta_array = StructArray::try_new(
            meta_fields,
            vec![
                Arc::new(StringArray::from(vec![Some("alpha"), None])),
                Arc::new(Int64Array::from(vec![7, 8])),
            ],
            None,
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            file_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec![Some("alice"), Some("bob")])),
                Arc::new(meta_array),
            ],
        )
        .unwrap();
        let bytes = write_parquet_file(&batch, false);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

        // Top-level equivalence: hint([id, name]) == hint([id, name, _pos]) == hint([name, id]).
        let id_hint = with_field_id(Field::new("id", DataType::Int64, false), "1");
        let name_hint = with_field_id(Field::new("name", DataType::Utf8View, true), "2");
        let pos_virtual = Field::new("_pos", DataType::Int64, false).with_extension_type(RowNumber);
        let rg_virtual =
            Field::new("_rg", DataType::Int64, false).with_extension_type(RowGroupIndex);

        let top_base = file
            .with_schema_hint(Arc::new(Schema::new(vec![
                id_hint.clone(),
                name_hint.clone(),
            ])))
            .unwrap();
        let top_with_virtual = file
            .with_schema_hint(Arc::new(Schema::new(vec![
                id_hint.clone(),
                name_hint.clone(),
                pos_virtual.clone(),
            ])))
            .unwrap();
        let top_reordered = file
            .with_schema_hint(Arc::new(Schema::new(vec![
                name_hint.clone(),
                id_hint.clone(),
            ])))
            .unwrap();

        assert_eq!(top_base.arrow_schema(), top_with_virtual.arrow_schema());
        assert_eq!(top_base.arrow_schema(), top_reordered.arrow_schema());
        assert_eq!(
            top_base.arrow_schema().field(1).data_type(),
            &DataType::Utf8View
        );

        // Nested struct equivalence with reordered, extra, and virtual fields.
        let a_hint = with_field_id(Field::new("a", DataType::LargeUtf8, true), "11");
        let b_hint = Field::new("b", DataType::Int64, false)
            .with_metadata(HashMap::from([("hint.b".to_owned(), "yes".to_owned())]));
        let nested_virtual =
            Field::new("_nested_pos", DataType::Int64, false).with_extension_type(RowNumber);

        let nested_base = file
            .with_schema_hint(Arc::new(Schema::new(vec![
                id_hint.clone(),
                name_hint.clone(),
                Field::new(
                    "meta",
                    DataType::Struct(Fields::from(vec![a_hint.clone(), b_hint.clone()])),
                    true,
                ),
            ])))
            .unwrap();
        let nested_with_virtual_and_extra = file
            .with_schema_hint(Arc::new(Schema::new(vec![
                rg_virtual,
                id_hint.clone(),
                pos_virtual,
                name_hint.clone(),
                Field::new(
                    "meta",
                    DataType::Struct(Fields::from(vec![
                        a_hint.clone(),
                        nested_virtual,
                        b_hint.clone(),
                        Field::new("extra_nested", DataType::Boolean, true),
                    ])),
                    true,
                ),
                Field::new("extra_top", DataType::Float64, true),
            ])))
            .unwrap();
        let nested_reordered = file
            .with_schema_hint(Arc::new(Schema::new(vec![
                Field::new(
                    "meta",
                    DataType::Struct(Fields::from(vec![b_hint, a_hint])),
                    true,
                ),
                name_hint,
                id_hint,
            ])))
            .unwrap();

        assert_eq!(
            nested_base.arrow_schema(),
            nested_with_virtual_and_extra.arrow_schema()
        );
        assert_eq!(nested_base.arrow_schema(), nested_reordered.arrow_schema());

        let DataType::Struct(meta_out) = nested_base.arrow_schema().field(2).data_type() else {
            panic!("expected struct");
        };
        assert_eq!(meta_out[0].data_type(), &DataType::LargeUtf8);
        assert_eq!(
            meta_out[0]
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("11")
        );
        assert_eq!(
            meta_out[1].metadata().get("hint.b").map(String::as_str),
            Some("yes")
        );
        if cfg!(feature = "ipc") {
            assert_eq!(
                meta_out[1].metadata().get("emb.b").map(String::as_str),
                Some("kept")
            );
        }
    }

    #[test]
    fn with_schema_hint_sequential_calls_replace_prior_explicit_hint() {
        let embedded_schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("id", DataType::Int64, false)
                    .with_metadata(HashMap::from([("emb.id".to_owned(), "v0".to_owned())])),
                Field::new("name", DataType::LargeUtf8, true)
                    .with_metadata(HashMap::from([("emb.name".to_owned(), "v0".to_owned())])),
                Field::new("note", DataType::LargeUtf8, true)
                    .with_metadata(HashMap::from([("emb.note".to_owned(), "v0".to_owned())])),
            ],
            HashMap::from([("emb.schema".to_owned(), "v0".to_owned())]),
        ));
        let batch = RecordBatch::try_new(
            embedded_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(LargeStringArray::from(vec![Some("a"), Some("b")])),
                Arc::new(LargeStringArray::from(vec![Some("x"), None])),
            ],
        )
        .unwrap();
        let bytes = write_parquet_file(&batch, false);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

        let h1 = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("name", DataType::Utf8View, true)
                    .with_metadata(HashMap::from([("h1.name".to_owned(), "1".to_owned())])),
                Field::new("note", DataType::Utf8, true)
                    .with_metadata(HashMap::from([("h1.note".to_owned(), "1".to_owned())])),
            ],
            HashMap::from([("h1.schema".to_owned(), "1".to_owned())]),
        ));
        let h2 = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("id", DataType::Int64, false)
                    .with_metadata(HashMap::from([("h2.id".to_owned(), "2".to_owned())])),
            ],
            HashMap::from([("h2.schema".to_owned(), "2".to_owned())]),
        ));

        let step1 = file.with_schema_hint(h1).unwrap();
        assert_eq!(
            step1.arrow_schema().field(1).data_type(),
            &DataType::Utf8View
        );
        assert_eq!(
            step1
                .arrow_schema()
                .metadata()
                .get("h1.schema")
                .map(String::as_str),
            Some("1")
        );

        let step2 = step1.with_schema_hint(Arc::clone(&h2)).unwrap();
        let direct = file.with_schema_hint(h2).unwrap();

        // Chaining `with_schema_hint(h1)?.with_schema_hint(h2)?` matches calling
        // `with_schema_hint(h2)` directly: no stale types or metadata leak from `h1`.
        assert_eq!(step2.arrow_schema(), direct.arrow_schema());
        let out = step2.arrow_schema();
        assert!(!out.metadata().contains_key("h1.schema"));
        assert!(!out.field(1).metadata().contains_key("h1.name"));
        assert!(!out.field(2).metadata().contains_key("h1.note"));
        assert_eq!(
            out.metadata().get("h2.schema").map(String::as_str),
            Some("2")
        );
        assert_eq!(
            out.field(0).metadata().get("h2.id").map(String::as_str),
            Some("2")
        );

        if cfg!(feature = "ipc") {
            assert_eq!(
                out.metadata().get("emb.schema").map(String::as_str),
                Some("v0")
            );
            assert_eq!(
                out.field(0).metadata().get("emb.id").map(String::as_str),
                Some("v0")
            );
            assert_eq!(out.field(1).data_type(), &DataType::LargeUtf8);
            assert_eq!(
                out.field(1).metadata().get("emb.name").map(String::as_str),
                Some("v0")
            );
            assert_eq!(out.field(2).data_type(), &DataType::LargeUtf8);
            assert_eq!(
                out.field(2).metadata().get("emb.note").map(String::as_str),
                Some("v0")
            );
        } else {
            assert_eq!(out.field(1).data_type(), &DataType::Utf8);
            assert_eq!(out.field(2).data_type(), &DataType::Utf8);
        }
    }

    #[test]
    fn with_schema_hint_replaces_arrow_extension_metadata_atomically_and_guards_type_changes() {
        use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};

        let embedded_schema = Arc::new(Schema::new(vec![
            // 0: embedded (example.a, payload-a) + user meta -> explicit (example.b, no payload)
            Field::new("replace_ext", DataType::Utf8, true).with_metadata(HashMap::from([
                (EXTENSION_TYPE_NAME_KEY.to_owned(), "example.a".to_owned()),
                (
                    EXTENSION_TYPE_METADATA_KEY.to_owned(),
                    "payload-a".to_owned(),
                ),
                ("user.keep".to_owned(), "emb".to_owned()),
            ])),
            // 1: embedded (example.a, payload-a) -> explicit (example.a, no payload)
            Field::new("same_name_drop_meta", DataType::Utf8, true).with_metadata(HashMap::from([
                (EXTENSION_TYPE_NAME_KEY.to_owned(), "example.a".to_owned()),
                (
                    EXTENSION_TYPE_METADATA_KEY.to_owned(),
                    "payload-a".to_owned(),
                ),
            ])),
            // 2: embedded (example.a, payload-a) -> explicit plain same type (Utf8) + custom meta
            Field::new("same_type_keep_ext", DataType::Utf8, true).with_metadata(HashMap::from([
                (EXTENSION_TYPE_NAME_KEY.to_owned(), "example.a".to_owned()),
                (
                    EXTENSION_TYPE_METADATA_KEY.to_owned(),
                    "payload-a".to_owned(),
                ),
            ])),
            // 3: embedded (example.a, payload-a) on Utf8 -> explicit plain Utf8View (storage changed)
            Field::new("type_change_drops_ext", DataType::Utf8, true).with_metadata(HashMap::from(
                [
                    (EXTENSION_TYPE_NAME_KEY.to_owned(), "example.a".to_owned()),
                    (
                        EXTENSION_TYPE_METADATA_KEY.to_owned(),
                        "payload-a".to_owned(),
                    ),
                    ("user.keep".to_owned(), "emb".to_owned()),
                ],
            )),
            // 4: embedded (example.a, payload-a) on Utf8 -> explicit INCOMPATIBLE Int32 + example.b
            Field::new("incompat_keeps_emb_ext", DataType::Utf8, true).with_metadata(
                HashMap::from([
                    (EXTENSION_TYPE_NAME_KEY.to_owned(), "example.a".to_owned()),
                    (
                        EXTENSION_TYPE_METADATA_KEY.to_owned(),
                        "payload-a".to_owned(),
                    ),
                ]),
            ),
        ]));
        let batch = RecordBatch::try_new(
            embedded_schema,
            vec![
                Arc::new(StringArray::from(vec![Some("a")])),
                Arc::new(StringArray::from(vec![Some("b")])),
                Arc::new(StringArray::from(vec![Some("c")])),
                Arc::new(StringArray::from(vec![Some("d")])),
                Arc::new(StringArray::from(vec![Some("e")])),
            ],
        )
        .unwrap();
        let bytes = write_parquet_file(&batch, false);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

        let explicit_hint = Arc::new(Schema::new(vec![
            Field::new("replace_ext", DataType::Utf8, true).with_metadata(HashMap::from([
                (EXTENSION_TYPE_NAME_KEY.to_owned(), "example.b".to_owned()),
                ("user.exp".to_owned(), "new".to_owned()),
            ])),
            Field::new("same_name_drop_meta", DataType::Utf8, true).with_metadata(HashMap::from([
                (EXTENSION_TYPE_NAME_KEY.to_owned(), "example.a".to_owned()),
            ])),
            Field::new("same_type_keep_ext", DataType::Utf8, true)
                .with_metadata(HashMap::from([("user.extra".to_owned(), "ok".to_owned())])),
            Field::new("type_change_drops_ext", DataType::Utf8View, true)
                .with_metadata(HashMap::from([("user.view".to_owned(), "yes".to_owned())])),
            Field::new("incompat_keeps_emb_ext", DataType::Int32, true).with_metadata(
                HashMap::from([(EXTENSION_TYPE_NAME_KEY.to_owned(), "example.b".to_owned())]),
            ),
        ]));

        let hinted = file.with_schema_hint(explicit_hint).unwrap();
        let out = hinted.arrow_schema();

        // 0: `example.b` replaces `example.a` AND clears `payload-a`; non-extension metadata merges.
        assert_eq!(out.field(0).extension_type_name(), Some("example.b"));
        assert_eq!(out.field(0).extension_type_metadata(), None);
        assert_eq!(
            out.field(0).metadata().get("user.exp").map(String::as_str),
            Some("new")
        );
        if cfg!(feature = "ipc") {
            assert_eq!(
                out.field(0).metadata().get("user.keep").map(String::as_str),
                Some("emb")
            );
        }

        // 1: Same extension name without payload still clears old embedded payload.
        assert_eq!(out.field(1).extension_type_name(), Some("example.a"));
        assert_eq!(out.field(1).extension_type_metadata(), None);

        // 2: Plain hint with identical storage type preserves embedded extension + payload.
        assert_eq!(
            out.field(2)
                .metadata()
                .get("user.extra")
                .map(String::as_str),
            Some("ok")
        );
        if cfg!(feature = "ipc") {
            assert_eq!(out.field(2).extension_type_name(), Some("example.a"));
            assert_eq!(out.field(2).extension_type_metadata(), Some("payload-a"));
        }

        // 3: Plain hint changing storage type (`Utf8` -> `Utf8View`) drops embedded extension
        //    keys while retaining non-extension custom metadata.
        assert_eq!(out.field(3).data_type(), &DataType::Utf8View);
        assert_eq!(out.field(3).extension_type_name(), None);
        assert_eq!(out.field(3).extension_type_metadata(), None);
        assert_eq!(
            out.field(3).metadata().get("user.view").map(String::as_str),
            Some("yes")
        );
        if cfg!(feature = "ipc") {
            assert_eq!(
                out.field(3).metadata().get("user.keep").map(String::as_str),
                Some("emb")
            );
        }

        // 4: Incompatible explicit hint (`Int32` on `Utf8`) is ignored completely -> embedded
        //    extension name & payload remain untouched.
        assert_eq!(out.field(4).data_type(), &DataType::Utf8);
        if cfg!(feature = "ipc") {
            assert_eq!(out.field(4).extension_type_name(), Some("example.a"));
            assert_eq!(out.field(4).extension_type_metadata(), Some("payload-a"));
        }
    }

    #[test]
    fn schema_options_int96_time_unit_override_distinguishes_unset_from_nanosecond() {
        let default_opts = SchemaOptions::default();
        assert_eq!(default_opts.int96_time_unit(), TimeUnit::Nanosecond);
        assert_eq!(default_opts.int96_time_unit_override(), None);

        for unit in [
            TimeUnit::Second,
            TimeUnit::Millisecond,
            TimeUnit::Microsecond,
            TimeUnit::Nanosecond,
        ] {
            let opts = SchemaOptions::new().with_int96_time_unit(unit);
            assert_eq!(opts.int96_time_unit(), unit);
            assert_eq!(opts.int96_time_unit_override(), Some(unit));
        }
    }
}
