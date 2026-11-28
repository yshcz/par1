//! Opening a file: its metadata and Arrow schema ([`ReaderMetadata`]), how
//! the schema is mapped ([`SchemaOptions`]), and the small decoders that
//! read the footer, the page index and bloom filters with the same request
//! protocol as [`FileDecoder`](crate::FileDecoder).

use std::sync::Arc;

use arrow_schema::{SchemaRef, TimeUnit};
use bytes::Bytes;
use par1_format::bloom_filter::Sbbf;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{ColumnIndex, MetadataOptions, OffsetIndex, ParquetMetaData};
use par1_format::schema::SchemaDescriptor;

use crate::decoder::{IoRequest, RequestId};
use crate::io::ReadAt;
use crate::pruning::LeafMapping;
use crate::{nyi, nyi_value};

/// Whether opening a file loads its page index.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PageIndexPolicy {
    /// Not on open; a [`PageIndexLoader`] can load parts of it later.
    #[default]
    Skip,
    /// If the file has one; a missing or invalid one is left out.
    Optional,
    /// A missing or invalid page index fails the open.
    Required,
}

/// How strings are checked. An Arrow string array never holds invalid
/// UTF-8.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Utf8Mode {
    /// Invalid UTF-8 is an error.
    #[default]
    Strict,
    /// Invalid UTF-8 sequences become U+FFFD.
    Replace,
}

/// How the fields of a requested schema find their Parquet columns.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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
#[derive(Debug, Clone, PartialEq, Eq)]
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
    pub int96_time_unit: TimeUnit,
    /// The timezone of `INT96` timestamps (default: none).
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
#[derive(Debug, Clone, Default)]
pub struct OpenOptions {
    /// The file's length, if known (from a listing): saves asking the
    /// source.
    pub file_size: Option<u64>,
    /// The length of the first read of the file's tail, instead of
    /// [`IoHints::footer_prefetch`](crate::IoHints::footer_prefetch); the
    /// footer's exact length, if known, saves a second read.
    pub footer_size_hint: Option<u64>,
    /// The footer fields to leave out.
    pub metadata: MetadataOptions,
    /// Whether the page index is loaded on open.
    pub page_index: PageIndexPolicy,
    /// How the schema is mapped.
    pub schema: SchemaOptions,
}

/// Page indexes for `(row group, leaf column)` pairs, attached to a
/// [`ReaderMetadata`] without copying its [`ParquetMetaData`].
///
/// Dyn-compatible, so that a caller can attach a sparse or shared cache of
/// its own.
pub trait PageIndexProvider: std::fmt::Debug + Send + Sync {
    /// Whether any column index is present.
    fn has_column_indexes(&self) -> bool;

    /// Whether any offset index is present.
    fn has_offset_indexes(&self) -> bool;

    /// The column index of leaf `column` of `row_group`, if present.
    fn column_index(&self, row_group: usize, column: usize) -> Option<&ColumnIndex>;

    /// The offset index of leaf `column` of `row_group`, if present.
    fn offset_index(&self, row_group: usize, column: usize) -> Option<&OffsetIndex>;

    /// The heap bytes it holds, about, for cache accounting.
    fn memory_size(&self) -> usize;
}

/// The page indexes a [`PageIndexLoader`] loaded: any subset of the
/// `(row group, leaf column)` pairs of a file.
#[derive(Debug, Clone, Default)]
pub struct ParquetPageIndex {
    column_indexes: std::collections::HashMap<(usize, usize), ColumnIndex>,
    offset_indexes: std::collections::HashMap<(usize, usize), OffsetIndex>,
    memory_size: usize,
}

impl PageIndexProvider for ParquetPageIndex {
    fn has_column_indexes(&self) -> bool {
        !self.column_indexes.is_empty()
    }

    fn has_offset_indexes(&self) -> bool {
        !self.offset_indexes.is_empty()
    }

    fn column_index(&self, row_group: usize, column: usize) -> Option<&ColumnIndex> {
        self.column_indexes.get(&(row_group, column))
    }

    fn offset_index(&self, row_group: usize, column: usize) -> Option<&OffsetIndex> {
        self.offset_indexes.get(&(row_group, column))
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
    arrow_schema: SchemaRef,
    leaf_mapping: Arc<LeafMapping>,
    page_index: Option<Arc<dyn PageIndexProvider>>,
    schema_options: Arc<SchemaOptions>,
}

impl ReaderMetadata {
    /// The reader metadata of a footer parsed already, with the Arrow schema
    /// `options` give. Fails if the schema cannot be mapped to Arrow.
    pub fn try_new(parquet: Arc<ParquetMetaData>, options: SchemaOptions) -> Result<Self> {
        let _ = (parquet, options);
        nyi("ReaderMetadata::try_new")
    }

    /// Opens `source`: reads and parses its footer, and its page index if
    /// `options` say so. Fails on an I/O error or an invalid footer.
    pub fn open<R: ReadAt + ?Sized>(source: &R, options: OpenOptions) -> Result<Self> {
        let file_size = match options.file_size {
            Some(size) => size,
            None => source.size()?,
        };
        let mut decoder = MetadataDecoder::new(OpenOptions {
            file_size: Some(file_size),
            ..options
        });
        let mut requests = Vec::new();
        loop {
            if let Some(metadata) = decoder.poll_metadata()? {
                return Ok(metadata);
            }
            decoder.drain_requests(&mut requests);
            if requests.is_empty() {
                return Err(ParquetError::General(
                    "The metadata decoder waits for I/O it did not request".to_string(),
                ));
            }
            for request in std::mem::take(&mut requests) {
                let data = source.read_at(request.range)?;
                decoder.complete(request.id, data)?;
            }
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
        &self.arrow_schema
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
    pub fn with_requested_schema(&self, schema: SchemaRef) -> Result<Self> {
        let _ = (schema, &self.schema_options);
        nyi("ReaderMetadata::with_requested_schema")
    }

    /// The heap bytes it holds, about: footer, mapping and page index.
    pub fn memory_size(&self) -> usize {
        let page_index = self.page_index.as_ref().map_or(0, |p| p.memory_size());
        nyi_value("ReaderMetadata::memory_size", page_index)
    }
}

/// Reads a footer with the request protocol of
/// [`FileDecoder`](crate::FileDecoder), for a caller doing its own I/O.
///
/// [`ReaderMetadata::open`] drives one over a [`ReadAt`].
#[derive(Debug)]
pub struct MetadataDecoder {
    options: OpenOptions,
    /// The tail read so far, and its file offset.
    #[expect(dead_code, reason = "read by the footer decoding, not built yet")]
    tail: Option<(u64, Bytes)>,
}

impl MetadataDecoder {
    /// A decoder for a file of `options.file_size` bytes. Without a file
    /// size it cannot place its requests, and its first poll fails.
    pub fn new(options: OpenOptions) -> Self {
        Self {
            options,
            tail: None,
        }
    }

    /// A decoder that starts from a tail read already (by
    /// [`AsyncReadAt::read_suffix`](crate::AsyncReadAt::read_suffix)): the
    /// last `tail.len()` bytes of a file of `file_size` bytes. Fails if the
    /// tail is longer than the file.
    pub fn from_suffix(file_size: u64, tail: Bytes, options: OpenOptions) -> Result<Self> {
        let Some(offset) = file_size.checked_sub(tail.len() as u64) else {
            return Err(ParquetError::InvalidInput(format!(
                "A {}-byte tail of a {file_size}-byte file",
                tail.len()
            )));
        };
        Ok(Self {
            options: OpenOptions {
                file_size: Some(file_size),
                ..options
            },
            tail: Some((offset, tail)),
        })
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        let _ = (out, &self.options);
        nyi_value("MetadataDecoder::drain_requests", ());
    }

    /// Answers request `id` with its bytes. Fails if `data` is not as long
    /// as the request's range, or `id` is not a request awaiting an answer.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        let _ = (id, data);
        nyi("MetadataDecoder::complete")
    }

    /// The metadata once the footer (and the page index, if the options ask
    /// for it) is read and parsed; `None` while it waits for requests.
    pub fn poll_metadata(&mut self) -> Result<Option<ReaderMetadata>> {
        nyi("MetadataDecoder::poll_metadata")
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

/// Reads the page index of some `(row group, leaf column)` pairs, with the
/// request protocol of [`FileDecoder`](crate::FileDecoder). The result goes
/// to [`ReaderMetadata::with_page_index`].
#[derive(Debug)]
pub struct PageIndexLoader {
    #[expect(dead_code, reason = "read by the page index loading, not built yet")]
    targets: Vec<(usize, usize)>,
    #[expect(dead_code, reason = "read by the page index loading, not built yet")]
    load_column_index: bool,
    #[expect(dead_code, reason = "read by the page index loading, not built yet")]
    load_offset_index: bool,
}

impl PageIndexLoader {
    /// A loader of the column indexes and/or offset indexes of `targets`,
    /// pairs of `(row group, leaf column)` of `metadata`. Fails if a target
    /// does not exist.
    pub fn new(
        metadata: &ParquetMetaData,
        targets: &[(usize, usize)],
        load_column_index: bool,
        load_offset_index: bool,
    ) -> Result<Self> {
        check_targets(metadata, targets)?;
        Ok(Self {
            targets: targets.to_vec(),
            load_column_index,
            load_offset_index,
        })
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        let _ = out;
        nyi_value("PageIndexLoader::drain_requests", ());
    }

    /// Answers request `id` with its bytes. Fails if `data` is not as long
    /// as the request's range, or `id` is not a request awaiting an answer.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        let _ = (id, data);
        nyi("PageIndexLoader::complete")
    }

    /// The page indexes, once every request is answered. Fails if one is
    /// still waiting, or an index is invalid.
    pub fn finish(self) -> Result<ParquetPageIndex> {
        nyi("PageIndexLoader::finish")
    }

    /// The page indexes that are answered and valid; the others are left
    /// out.
    pub fn finish_lenient(self) -> ParquetPageIndex {
        nyi_value(
            "PageIndexLoader::finish_lenient",
            ParquetPageIndex::default(),
        )
    }
}

/// Reads the bloom filters of some `(row group, leaf column)` pairs, with
/// the request protocol of [`FileDecoder`](crate::FileDecoder): one round
/// trip when the column chunks record the filters' lengths, two when not.
#[derive(Debug)]
pub struct BloomFilterLoader {
    #[expect(dead_code, reason = "read by the bloom filter loading, not built yet")]
    targets: Vec<(usize, usize)>,
}

impl BloomFilterLoader {
    /// A loader of the bloom filters of `targets`, pairs of
    /// `(row group, leaf column)` of `metadata`. Fails if a target does not
    /// exist.
    pub fn new(metadata: &ParquetMetaData, targets: &[(usize, usize)]) -> Result<Self> {
        check_targets(metadata, targets)?;
        Ok(Self {
            targets: targets.to_vec(),
        })
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        let _ = out;
        nyi_value("BloomFilterLoader::drain_requests", ());
    }

    /// Answers request `id` with its bytes. Fails if `data` is not as long
    /// as the request's range, or `id` is not a request awaiting an answer.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        let _ = (id, data);
        nyi("BloomFilterLoader::complete")
    }

    /// The bloom filters of the targets that have one, keyed by
    /// `(row group, leaf column)`, once read; `None` while it waits for
    /// requests (after the first round when headers had to be read first).
    #[expect(clippy::type_complexity, reason = "the signature of the design")]
    pub fn poll_filters(&mut self) -> Result<Option<Vec<((usize, usize), Sbbf)>>> {
        nyi("BloomFilterLoader::poll_filters")
    }
}
