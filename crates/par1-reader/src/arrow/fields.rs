//! Arrow schema and metadata adapters.

use std::{io, sync::Arc};

use arrow_schema::{FieldRef, SchemaRef, TimeUnit};
use bytes::Bytes;
use par1_arrow::convert::{field_to_arrow, schema_to_arrow};
use par1_arrow::schema::{ARROW_SCHEMA_META_KEY, decode_arrow_schema};
use par1_arrow::{schema_from_arrow, schema_hint};
use par1_format::bloom_filter::Sbbf;
use par1_format::metadata::{MetadataOptions, ParquetMetaData};
use par1_format::schema::SchemaDescriptor;

use super::{
    FieldMatching, IoRequest, PageIndexPolicy, PageIndexProvider, ParquetError, ParquetPageIndex,
    Projection, ReadAt, RequestId, Result, Utf8Mode,
};
use crate::metadata as par1_reader;

/// How Parquet types map to Arrow types.
///
/// Start from the default and change fields:
///
/// ```
/// # use par1_reader::arrow::SchemaOptions;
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
/// # use par1_reader::arrow::{OpenConfig, PageIndexPolicy};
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
    /// source's [`footer_prefetch`](crate::io::IoHints::footer_prefetch); the
    /// footer's exact length, if known, saves a second read.
    pub footer_size_hint: Option<u64>,
    /// The footer fields to leave out.
    pub metadata: MetadataOptions,
    /// Whether the page index is loaded on open.
    pub page_index: PageIndexPolicy,
    /// How the schema is mapped.
    pub schema: SchemaOptions,
}

impl From<SchemaOptions> for par1_reader::SchemaOptions {
    fn from(options: SchemaOptions) -> Self {
        Self {
            force_view_types: options.force_view_types,
            binary_as_string: options.binary_as_string,
            utf8_mode: options.utf8_mode,
            int96_time_unit: match options.int96_time_unit {
                TimeUnit::Second => par1_ir::schema::TimeUnit::Second,
                TimeUnit::Millisecond => par1_ir::schema::TimeUnit::Millisecond,
                TimeUnit::Microsecond => par1_ir::schema::TimeUnit::Microsecond,
                TimeUnit::Nanosecond => par1_ir::schema::TimeUnit::Nanosecond,
            },
            int96_timezone: options.int96_timezone,
            field_matching: options.field_matching,
        }
    }
}

impl From<OpenConfig> for par1_reader::OpenConfig {
    fn from(options: OpenConfig) -> Self {
        Self {
            file_size: options.file_size,
            footer_size_hint: options.footer_size_hint,
            metadata: options.metadata,
            page_index: options.page_index,
            schema: options.schema.into(),
        }
    }
}

/// Maps output Arrow fields to Parquet leaves.
#[derive(Debug, Clone)]
pub struct LeafMapping {
    metadata: par1_reader::ReaderMetadata,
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

/// The metadata of an opened file, with its mapped Arrow fields.
#[derive(Debug, Clone)]
pub struct ReaderMetadata {
    pub(super) native: par1_reader::ReaderMetadata,
    schema: SchemaRef,
    mapping: LeafMapping,
}

impl ReaderMetadata {
    fn from_opened(
        native: par1_reader::ReaderMetadata,
        use_embedded_arrow_schema: bool,
    ) -> Result<Self> {
        let native = if use_embedded_arrow_schema {
            let embedded = native
                .parquet_metadata()
                .file_metadata
                .key_value_metadata
                .as_deref()
                .unwrap_or_default()
                .iter()
                .rfind(|kv| kv.key == ARROW_SCHEMA_META_KEY && kv.value.is_some())
                .and_then(|kv| kv.value.as_deref())
                .and_then(|value| decode_arrow_schema(value).ok());
            match embedded.and_then(|schema| schema_hint(&schema).ok()) {
                Some(hint) => native.with_schema_hint(&hint)?,
                None => native,
            }
        } else {
            native
        };
        Self::from_native(native)
    }

    fn from_native(native: par1_reader::ReaderMetadata) -> Result<Self> {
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
        let native = par1_reader::ReaderMetadata::try_new(parquet, file_size, options.into())?;
        Self::from_opened(native, use_embedded_arrow_schema)
    }

    /// Reads the footer and optionally the page index, then maps the Arrow schema.
    pub fn open<R: ReadAt + ?Sized>(source: &R, options: OpenConfig) -> Result<Self> {
        let use_embedded_arrow_schema = options.schema.use_embedded_arrow_schema;
        let native = par1_reader::ReaderMetadata::open(source, options.into())?;
        Self::from_opened(native, use_embedded_arrow_schema)
    }

    /// Gives the native metadata, with Arrow hints already applied.
    pub fn into_native(self) -> par1_reader::ReaderMetadata {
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
        let requested = schema_from_arrow(&schema).map_err(|error| match error {
            ParquetError::NYI(message) => ParquetError::InvalidInput(format!(
                "Requested schema cannot be read from Parquet: {message}"
            )),
            other => other,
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
    pub fn new(file_size: u64, options: OpenConfig) -> Self {
        Self {
            use_embedded_arrow_schema: options.schema.use_embedded_arrow_schema,
            native: par1_reader::MetadataDecoder::new(file_size, options.into()),
        }
    }

    /// Starts decoding with a suffix of the file already in memory.
    pub fn from_suffix(file_size: u64, tail: Bytes, options: OpenConfig) -> Result<Self> {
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
    pub fn poll_metadata(&mut self) -> Result<Option<ReaderMetadata>> {
        self.native
            .poll_metadata()?
            .map(|native| ReaderMetadata::from_opened(native, self.use_embedded_arrow_schema))
            .transpose()
    }
}

/// A pull-driven loader for a subset of a file's Parquet page indexes.
#[derive(Debug)]
pub struct PageIndexLoader(par1_reader::PageIndexLoader);

impl PageIndexLoader {
    /// Plans requests for the `(row group, leaf)` targets.
    pub fn new(
        metadata: &ReaderMetadata,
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
    pub fn new(metadata: &ReaderMetadata, targets: &[(usize, usize)]) -> Result<Self> {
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
