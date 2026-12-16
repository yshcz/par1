//! Arrow schema and metadata adapters.

use std::{io, sync::Arc};

use crate::arrow_to_ir::hint_schema_from_arrow;
use crate::convert::{field_to_arrow, schema_to_arrow};
use crate::schema::{ARROW_SCHEMA_META_KEY, decode_arrow_schema};
use crate::schema_from_arrow;
use arrow_schema::{FieldRef, SchemaRef, TimeUnit};
use bytes::Bytes;
use par1_format::bloom_filter::Sbbf;
use par1_format::metadata::{MetadataOptions, ParquetMetaData};
use par1_format::schema::SchemaDescriptor;

use super::{
    FieldMatching, IoRequest, PageIndexPolicy, PageIndexProvider, ParquetError, ParquetPageIndex,
    Projection, RequestId, Result, Utf8Mode,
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
    /// schema chooses the type of each `INT96` leaf (arrow-rs writes
    /// microseconds as such a hint), else it is `Timestamp(Nanosecond,
    /// None)`; any other unit or a timezone applies to every `INT96` leaf,
    /// over the embedded schema.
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
/// Start from [`Self::new`] (or [`Default::default`]) and override fields:
///
/// ```
/// # use par1_arrow::reader::{OpenOptions, PageIndexPolicy};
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
    /// [`ParquetReader::open_metadata`](super::ParquetReader::open_metadata)
    /// and
    /// [`AsyncParquetReader::open_metadata`](super::AsyncParquetReader::open_metadata)
    /// from querying the source. A [`MetadataDecoder`] takes the length as an
    /// argument instead.
    pub fn with_file_size(mut self, file_size: u64) -> Self {
        self.file_size = Some(file_size);
        self
    }

    /// Sets the length of the first read of the file's tail, instead of the
    /// source's [`footer_prefetch`](super::IoHints::footer_prefetch); the
    /// footer's exact length, if known, saves a second read.
    pub fn with_footer_size_hint(mut self, footer_size_hint: u64) -> Self {
        self.footer_size_hint = Some(footer_size_hint);
        self
    }

    /// Sets which footer fields are skipped while parsing metadata.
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

    /// Sets how the schema is mapped.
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

impl From<SchemaOptions> for par1_reader::SchemaOptions {
    fn from(options: SchemaOptions) -> Self {
        let mut native = Self::new()
            .with_force_view_types(options.force_view_types)
            .with_binary_as_string(options.binary_as_string)
            .with_utf8_mode(options.utf8_mode)
            .with_int96_time_unit(crate::arrow_to_ir::ir_time(options.int96_time_unit))
            .with_field_matching(options.field_matching);
        if let Some(timezone) = options.int96_timezone {
            native = native.with_int96_timezone(timezone);
        }
        native
    }
}

impl From<OpenOptions> for par1_reader::OpenOptions {
    fn from(options: OpenOptions) -> Self {
        let mut native = Self::new()
            .with_metadata(options.metadata)
            .with_page_index(options.page_index)
            .with_schema(options.schema.into());
        if let Some(file_size) = options.file_size {
            native = native.with_file_size(file_size);
        }
        if let Some(footer_size_hint) = options.footer_size_hint {
            native = native.with_footer_size_hint(footer_size_hint);
        }
        native
    }
}

/// Maps output Arrow fields to Parquet leaves.
#[derive(Debug, Clone)]
pub struct LeafMapping {
    metadata: par1_reader::PreparedMetadata,
    fields: Arc<[Option<FieldRef>]>,
}

impl LeafMapping {
    /// The leaf of a flat top-level column by output name.
    pub fn leaf_for_name(&self, name: &str) -> Option<usize> {
        self.metadata.leaf_mapping().leaf_for_name(name)
    }

    /// The leaf at a Parquet path, with one component per schema level.
    pub fn leaf_for_path(&self, path: &[&str]) -> Option<usize> {
        self.metadata.leaf_mapping().leaf_for_path(path)
    }

    /// The first Parquet leaf with this field id, in schema order.
    pub fn leaf_for_field_id(&self, id: i32) -> Option<usize> {
        self.metadata.leaf_mapping().leaf_for_field_id(id)
    }

    /// The Arrow field produced from the selected Parquet leaf.
    pub fn arrow_field_for_leaf(&self, leaf: usize) -> Option<&FieldRef> {
        self.fields.get(leaf)?.as_ref()
    }

    /// Resolves a projection into Parquet leaf indices in schema order.
    pub fn resolve_projection(&self, projection: &Projection) -> Result<Vec<usize>> {
        self.metadata.leaf_mapping().resolve_projection(projection)
    }
}

/// Prepared metadata of an opened Parquet file, with its mapped Arrow fields.
///
/// Load one from a source with
/// [`ParquetReader::open_metadata`](super::ParquetReader::open_metadata) or
/// [`AsyncParquetReader::open_metadata`](super::AsyncParquetReader::open_metadata),
/// drive a [`MetadataDecoder`] directly, or build from a cached footer with
/// [`Self::try_new`].
#[derive(Debug, Clone)]
pub struct PreparedMetadata {
    pub(super) native: par1_reader::PreparedMetadata,
    schema: SchemaRef,
    mapping: LeafMapping,
}

impl PreparedMetadata {
    pub(super) fn from_opened(
        native: par1_reader::PreparedMetadata,
        use_embedded_arrow_schema: bool,
    ) -> Result<Self> {
        let native = if use_embedded_arrow_schema {
            let embedded = native
                .parquet_metadata()
                .file_metadata()
                .key_value_metadata()
                .unwrap_or_default()
                .iter()
                .rfind(|kv| kv.key() == ARROW_SCHEMA_META_KEY && kv.value().is_some())
                .and_then(par1_format::metadata::KeyValue::value)
                .and_then(|value| decode_arrow_schema(value).ok());
            match embedded.and_then(|schema| hint_schema_from_arrow(&schema).ok()) {
                Some(hint) => native.with_hint_schema(&hint)?,
                None => native,
            }
        } else {
            native
        };
        Self::from_native(native)
    }

    fn from_native(native: par1_reader::PreparedMetadata) -> Result<Self> {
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
            metadata: native.clone(),
            fields: fields.into(),
        };
        Ok(Self {
            native,
            schema,
            mapping,
        })
    }

    /// Maps an already parsed footer and the file size to Arrow metadata.
    pub fn try_new(
        parquet: Arc<ParquetMetaData>,
        file_size: u64,
        options: SchemaOptions,
    ) -> Result<Self> {
        let use_embedded_arrow_schema = options.use_embedded_arrow_schema;
        let native = par1_reader::PreparedMetadata::try_new(parquet, file_size, options.into())?;
        Self::from_opened(native, use_embedded_arrow_schema)
    }

    /// Gives the native metadata, with Arrow hints already applied.
    pub fn into_native(self) -> par1_reader::PreparedMetadata {
        self.native
    }

    /// The Parquet metadata.
    pub fn parquet_metadata(&self) -> &Arc<ParquetMetaData> {
        self.native.parquet_metadata()
    }

    /// The Parquet schema.
    pub fn parquet_schema(&self) -> &SchemaDescriptor {
        self.native.parquet_schema()
    }

    /// The schema of a read of every selected Arrow field.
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
                metadata: native.clone(),
                fields: Arc::clone(&self.mapping.fields),
            },
            native,
            schema: Arc::clone(&self.schema),
        }
    }

    /// Attempts to read the file with the caller's Arrow schema.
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

/// A pull-driven footer and page index decoder.
#[derive(Debug)]
pub struct MetadataDecoder {
    native: par1_reader::MetadataDecoder,
    use_embedded_arrow_schema: bool,
}

impl MetadataDecoder {
    /// Starts decoding metadata of a file of known length.
    pub fn new(file_size: u64, options: OpenOptions) -> Self {
        Self {
            use_embedded_arrow_schema: options.schema.use_embedded_arrow_schema,
            native: par1_reader::MetadataDecoder::new(file_size, options.into()),
        }
    }

    /// Starts decoding with a suffix of the file already in memory.
    pub fn from_suffix(file_size: u64, tail: Bytes, options: OpenOptions) -> Result<Self> {
        Ok(Self {
            use_embedded_arrow_schema: options.schema.use_embedded_arrow_schema,
            native: par1_reader::MetadataDecoder::from_suffix(file_size, tail, options.into())?,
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
    pub fn poll_metadata(&mut self) -> Result<Option<PreparedMetadata>> {
        self.native
            .poll_metadata()?
            .map(|native| PreparedMetadata::from_opened(native, self.use_embedded_arrow_schema))
            .transpose()
    }
}

/// A pull-driven loader for a subset of a file's Parquet page indexes.
#[derive(Debug)]
pub struct PageIndexLoader(par1_reader::PageIndexLoader);

impl PageIndexLoader {
    /// Plans requests for the `(row group, leaf)` targets.
    pub fn new(
        metadata: &PreparedMetadata,
        targets: &[(usize, usize)],
        load_column_index: bool,
        load_offset_index: bool,
    ) -> Result<Self> {
        Ok(Self(par1_reader::PageIndexLoader::new(
            &metadata.native,
            targets,
            load_column_index,
            load_offset_index,
        )?))
    }

    /// Drains planned index requests.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        self.0.drain_requests(out);
    }

    /// Supplies the bytes of a completed request.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        self.0.complete(id, data)
    }

    /// Supplies an I/O error instead of bytes for a request.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        self.0.fail(id, error);
    }

    /// Builds the index or returns the first error.
    pub fn finish(self) -> Result<ParquetPageIndex> {
        self.0.finish()
    }

    /// Builds an index containing only the successfully read entries.
    pub fn finish_lenient(self) -> ParquetPageIndex {
        self.0.finish_lenient()
    }
}

/// A pull-driven loader for selected column-chunk bloom filters.
#[derive(Debug)]
pub struct BloomFilterLoader(par1_reader::BloomFilterLoader);

impl BloomFilterLoader {
    /// Requests the `(row group, leaf)` targets that have bloom filters.
    pub fn new(metadata: &PreparedMetadata, targets: &[(usize, usize)]) -> Result<Self> {
        Ok(Self(par1_reader::BloomFilterLoader::new(
            &metadata.native,
            targets,
        )?))
    }

    /// Appends pending read requests.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        self.0.drain_requests(out);
    }

    /// Supplies bytes for a request.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        self.0.complete(id, data)
    }

    /// Reports a failed read.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        self.0.fail(id, error);
    }

    /// Takes the filters once all targets have completed.
    #[expect(clippy::type_complexity, reason = "preserve the loader signature")]
    pub fn poll_filters(&mut self) -> Result<Option<Vec<((usize, usize), Sbbf)>>> {
        self.0.poll_filters()
    }
}
