//! Arrow schema and metadata adapters.

use std::{io, sync::Arc};

use crate::convert::{field_to_arrow, schema_to_arrow};
use crate::schema::read::embedded_hint_schema;
use crate::schema_from_arrow;
use arrow_schema::{FieldRef, SchemaRef, TimeUnit};
use bytes::Bytes;
use par1_format::metadata::{FileMetadata, FileProperties, MetadataOptions};
use par1_format::schema::SchemaDescriptor;

use super::{
    AsyncReadAt, BloomFilterLoader, Column, ColumnSelector, ColumnsIter, FieldMatching, FooterMode,
    FooterOptions, IndexErrorPolicy, IoHints, IoRequest, PageIndexKind, PageIndexLoader,
    PageIndexPolicy, PageIndexProvider, ParquetError, ParquetFooter, Projection, ReadAt, RequestId,
    Result, RowGroup, RowGroupsIter, Utf8Mode,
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
    int96_time_unit: TimeUnit,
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

    /// Sets the unit of `INT96` timestamps (default: nanoseconds).
    ///
    /// With this default and no [`Self::int96_timezone`], an embedded Arrow
    /// schema determines the unit and timezone of each `INT96` leaf when
    /// present, falling back to `Timestamp(Nanosecond, None)`. Setting any
    /// other unit or a timezone overrides the embedded schema for every
    /// `INT96` leaf.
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

/// How a file's metadata is opened.
///
/// Embeds [`FooterOptions`] (configurable wholesale via [`Self::with_footer`]
/// or field by field via [`Self::with_file_size`],
/// [`Self::with_footer_size_hint`], [`Self::with_footer_mode`], and
/// [`Self::with_metadata`]), eager page-index loading
/// ([`Self::with_page_index`]), and Arrow schema mapping
/// ([`Self::with_schema`]).
///
/// Start from [`Self::new`] (or [`Default::default`]) and override fields:
///
/// ```
/// # use par1_arrow::reader::{FooterMode, OpenOptions, PageIndexPolicy};
/// let options = OpenOptions::new()
///     .with_footer_mode(FooterMode::Lazy)
///     .with_page_index(PageIndexPolicy::Optional);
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
            .with_int96_time_unit(crate::schema::arrow_to_ir::ir_time(options.int96_time_unit))
            .with_field_matching(options.field_matching);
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
/// Lookup keys follow the same conventions as [`Projection`] and
/// [`ColumnSelector`](super::ColumnSelector):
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

    /// Resolves a projection into Parquet leaf indices in schema order.
    pub fn resolve_projection(&self, projection: &Projection) -> Result<Vec<usize>> {
        self.file.leaf_mapping().resolve_projection(projection)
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
/// [`Self::from_metadata`]. Inspect column and row-group metadata
/// bidirectionally via [`Self::column`], [`Self::columns`],
/// [`Self::row_group`], and [`Self::row_groups`].
#[derive(Debug, Clone)]
pub struct ParquetFile {
    pub(super) native: par1_reader::ParquetFile,
    schema: SchemaRef,
    mapping: LeafMapping,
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
            native.with_hint_schema(&hint)?
        } else {
            native
        };
        Self::from_native(native)
    }

    fn from_native(native: par1_reader::ParquetFile) -> Result<Self> {
        let schema = schema_to_arrow(native.schema())?;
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

    /// Resolves `selector` unambiguously to a single Parquet leaf column and
    /// returns a [`Column`] view across all row groups.
    pub fn column(&self, selector: impl Into<ColumnSelector>) -> Result<Column<'_>> {
        self.native.column(selector)
    }

    /// Iterates over all leaf columns in Parquet schema order without decoding
    /// any column chunks.
    pub fn columns(&self) -> ColumnsIter<'_> {
        self.native.columns()
    }

    /// Returns a [`RowGroup`] view for row group `index`, or an error if
    /// `index` is out of range.
    pub fn row_group(&self, index: usize) -> Result<RowGroup<'_>> {
        self.native.row_group(index)
    }

    /// Iterates over all row groups in file order without decoding any column
    /// chunks.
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
    /// if a requested field or Arrow type cannot be mapped from the file.
    pub fn with_requested_schema(&self, schema: SchemaRef) -> Result<Self> {
        let requested = schema_from_arrow(&schema).map_err(|error| {
            if let par1_format::errors::ParquetErrorKind::NYI(message) = error.kind() {
                ParquetError::invalid_input_fmt(format_args!(
                    "Requested schema cannot be read from Parquet: {message}"
                ))
            } else {
                error
            }
        })?;
        Self::from_native(self.native.with_requested_schema(&requested)?)
    }

    /// The size in bytes of the file.
    pub fn file_size(&self) -> u64 {
        self.native.file_size()
    }

    /// Creates a pull-driven [`PageIndexLoader`] for the requested
    /// `(row_group, leaf, kind)` targets under `policy`.
    ///
    /// Fails with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if any target references a non-existent row group or leaf column.
    /// Duplicate targets are requested once, and targets without a recorded
    /// location in the footer are skipped.
    pub fn page_index_loader(
        &self,
        targets: &[(usize, usize, PageIndexKind)],
        policy: IndexErrorPolicy,
    ) -> Result<PageIndexLoader> {
        self.native.page_index_loader(targets, policy)
    }

    /// Creates a pull-driven [`BloomFilterLoader`] for the requested
    /// `(row_group, leaf)` targets.
    ///
    /// Fails with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if any target references a non-existent row group or leaf column.
    /// Duplicate targets are requested once, and targets without a recorded
    /// bloom filter in the footer are skipped.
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
