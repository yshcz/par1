//! Low-level Parquet file framing: leading magic, column chunks, Bloom
//! filters, page indexes, and footer.
//!
//! [`FileFramer`] sits directly below [`ParquetWriter`](crate::ParquetWriter).
//! It writes the leading `PAR1` magic, gathers short writes below
//! [`DIRECT_WRITE_MIN`], validates each incoming [`ColumnCloseResult`] against
//! the schema and row count, rebases chunk-relative page and offset-index
//! positions into file offsets, places Bloom filters (after each row group or
//! at the end of the file), and serializes Column Indexes, Offset Indexes, and
//! the Thrift footer.
//!
//! Most callers should use [`ParquetWriter`](crate::ParquetWriter) or
//! [`AsyncParquetWriter`](crate::AsyncParquetWriter), which layer schema
//! resolution, sequential [`ColumnEncoder`](crate::ColumnEncoder) management,
//! and automatic row-group splitting on top. Use [`FileFramer`] directly when
//! assembling a Parquet file from externally produced column chunks or
//! building a custom writer driver.

use std::io::Write;
use std::sync::Arc;

use par1_format::bloom_filter::Sbbf;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{
    ColumnChunkMetadata, ColumnIndex, DecodedFooter, FileMetadata, FileProperties, KeyValue,
    OffsetIndex, PARQUET_MAGIC, PageIndexSet, PageIndexTable, RowGroupMetadata, SortingColumn,
    encode_column_index, encode_footer, encode_offset_index,
};
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_ir::geospatial::ResolvedGeospatialType;

use crate::geospatial::GeospatialSchema;

/// What a column writer hands over when it closes a chunk: its counts and
/// metadata, and the bloom filter and page indexes to write after the row
/// group.
///
/// The offsets in `metadata` and `offset_index` are relative to the buffer
/// that holds the chunk until [`FileFramer`] rebases them.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ColumnCloseResult {
    /// The leaf column of the chunk. The file writer appends a chunk only
    /// where its schema has an equal leaf.
    pub column_descr: Arc<ColumnDescriptor>,
    /// The bytes of the chunk.
    pub bytes_written: u64,
    /// The top-level rows of the chunk.
    pub rows_written: u64,
    /// The chunk metadata.
    pub metadata: ColumnChunkMetadata,
    /// The bloom filter, if enabled.
    pub bloom_filter: Option<Sbbf>,
    /// The column index, if enabled and valid.
    pub column_index: Option<ColumnIndex>,
    /// The offset index, if enabled.
    pub offset_index: Option<OffsetIndex>,
    /// Resolved geospatial type verified by the producing
    /// [`ColumnEncoder`](crate::ColumnEncoder) against its frozen CRS bindings,
    /// when the column carries Parquet or IR geospatial metadata.
    pub(crate) resolved_geospatial: Option<ResolvedGeospatialType>,
}

impl ColumnCloseResult {
    /// The close result of a chunk of the leaf `column_descr`, without a
    /// bloom filter or page index.
    pub fn new(
        column_descr: Arc<ColumnDescriptor>,
        bytes_written: u64,
        rows_written: u64,
        metadata: ColumnChunkMetadata,
    ) -> Self {
        Self {
            column_descr,
            bytes_written,
            rows_written,
            metadata,
            bloom_filter: None,
            column_index: None,
            offset_index: None,
            resolved_geospatial: None,
        }
    }
}

/// Buffers at least this long are written to the sink directly; shorter ones
/// are gathered first, so that small chunks and pages do not each cost a
/// write call.
pub const DIRECT_WRITE_MIN: usize = 32 << 10;

/// Capacity of the buffer that gathers short writes.
pub(crate) const GATHER_CAPACITY: usize = 64 << 10;

/// Where in the file bloom filters are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BloomFilterPosition {
    /// After each row group, as soon as it is closed.
    #[default]
    AfterRowGroup,
    /// At the end of the file, before the page indexes.
    End,
}

/// File-level framing settings for [`FileFramer`], derived from
/// [`WriteOptions`](crate::WriteOptions) when used through
/// [`ParquetWriter`](crate::ParquetWriter).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FramerOptions {
    /// The `FileMetaData.version` value recorded in the footer (typically `1`,
    /// which [`ParquetWriter`](crate::ParquetWriter) always writes per the
    /// Parquet specification).
    pub writer_version: i32,
    /// The `created_by` of the footer.
    pub created_by: String,
    /// Key-value metadata of the footer, before the pairs added with
    /// [`FileFramer::append_key_value_metadata`].
    pub key_value_metadata: Option<Vec<KeyValue>>,
    /// The sorting columns of every row group.
    pub sorting_columns: Option<Vec<SortingColumn>>,
    /// Where bloom filters are written.
    pub bloom_filter_position: BloomFilterPosition,
    /// Whether offset indexes are left out of the file.
    pub offset_index_disabled: bool,
    /// Whether the footer holds `ColumnMetaData.path_in_schema` for each
    /// column chunk.
    ///
    /// # Compatibility
    ///
    /// `ColumnMetaData.path_in_schema` is declared `required` (field 3) in
    /// `parquet.thrift`. Setting this to `false` emits non-standard footers
    /// rejected by strict Parquet readers including DuckDB, `parquet-java`
    /// (Spark), and `arrow-cpp` (PyArrow); only readers that reconstruct leaf
    /// paths from the schema tree (such as `par1` and `arrow-rs`) accept them.
    /// Keep `true` for interoperable Parquet files.
    pub write_path_in_schema: bool,
}

/// Writes a Parquet file from already encoded column chunks.
///
/// Writes each chunk buffer of at least [`DIRECT_WRITE_MIN`] bytes to the sink
/// with a single `write_all`, gathering only shorter ones.
///
/// # States
///
/// | Method | Open | Row group open | Finished | Failed |
/// |---|---|---|---|---|
/// | [`Self::start_row_group`] | opens one | error | error | error |
/// | [`Self::check_chunk`], [`Self::append_chunk`] | error | appends | error | error |
/// | [`Self::close_row_group`] | error | closes it | error | error |
/// | [`Self::flush`] | flushes | flushes | flushes the sink | error |
/// | [`Self::finish`], [`Self::close`] | finishes | error | error | error |
/// | [`Self::into_inner`] | error | error | the sink | error |
/// | [`Self::append_key_value_metadata`] | adds | adds | ignored | ignored |
///
/// An error from checking the arguments of a call (a chunk of another
/// column, a row group still open) leaves the state as it was. Any other
/// error, such as one from the sink, makes it *Failed*: what the sink holds
/// is unknown, and the file is incomplete. The accessors
/// ([`Self::inner`], [`Self::bytes_written`], [`Self::flushed_row_groups`]
/// and the like) answer in every state.
pub struct FileFramer<W> {
    sink: Gather<W>,
    core: FramerCore,
    scratch: Vec<u8>,
}

/// Pure, I/O-free Parquet file framing state machine shared by sync
/// [`FileFramer`] and async file writers.
pub(crate) struct FramerCore {
    offset: u64,
    descr: Arc<SchemaDescriptor>,
    options: FramerOptions,
    row_groups: Vec<RowGroupMetadata>,
    /// The row groups once the footer was written, shared with the returned
    /// metadata.
    finished_row_groups: Option<Arc<[RowGroupMetadata]>>,
    bloom_filters: Vec<Vec<Option<Sbbf>>>,
    column_indexes: Vec<Option<ColumnIndex>>,
    offset_indexes: Vec<Option<OffsetIndex>>,
    kv_metadata: Vec<KeyValue>,
    /// Shared frozen geospatial schema covering all leaf columns and referenced
    /// `"projjson:<key>"` metadata keys (`None` for non-geospatial files).
    geospatial: Option<Arc<GeospatialSchema>>,
    /// Deferred error recorded if `append_key_value_metadata` tried to add or
    /// redefine a CRS key referenced by `geospatial` after writer creation.
    projjson_mutation_error: Option<String>,
    open: Option<RowGroupWriteState>,
    state: State,
}

/// Tail metadata assembled by [`FramerCore::prepare_tail`] and finalized by
/// [`FramerCore::commit_finish`] once the serialized bytes reach the sink.
pub(crate) struct PendingTail {
    properties: FileProperties,
    num_columns: usize,
    column_indexes: Vec<Option<ColumnIndex>>,
    offset_indexes: Option<Vec<Option<OffsetIndex>>>,
}

impl std::fmt::Debug for FramerCore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FramerCore")
            .field("offset", &self.offset)
            .field("row_groups", &self.flushed_row_groups().len())
            .field("open", &self.open.is_some())
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

impl FramerCore {
    /// Creates framing state initialized right after the leading `PAR1` magic,
    /// validating and freezing any geospatial `"projjson:<key>"` CRS bindings
    /// from `descr` and `options.key_value_metadata`.
    pub fn try_new(descr: Arc<SchemaDescriptor>, options: FramerOptions) -> Result<Self> {
        let initial_kvs = options.key_value_metadata.as_deref().unwrap_or(&[]);
        let geospatial = GeospatialSchema::try_from_parquet(&descr, initial_kvs)?.map(Arc::new);
        Ok(Self::with_geospatial(descr, options, geospatial))
    }

    /// Creates framing state initialized with a pre-validated
    /// [`GeospatialSchema`] (including any IR/Arrow-only geospatial columns).
    pub(crate) fn with_geospatial(
        descr: Arc<SchemaDescriptor>,
        options: FramerOptions,
        geospatial: Option<Arc<GeospatialSchema>>,
    ) -> Self {
        Self {
            offset: PARQUET_MAGIC.len() as u64,
            descr,
            options,
            row_groups: Vec::new(),
            finished_row_groups: None,
            bloom_filters: Vec::new(),
            column_indexes: Vec::new(),
            offset_indexes: Vec::new(),
            kv_metadata: Vec::new(),
            geospatial,
            projjson_mutation_error: None,
            open: None,
            state: State::Open,
        }
    }

    /// The schema of the file.
    pub fn schema_descr(&self) -> &Arc<SchemaDescriptor> {
        &self.descr
    }

    /// The settings of the file.
    pub fn options(&self) -> &FramerOptions {
        &self.options
    }

    /// Bytes of the file framed so far.
    pub fn bytes_written(&self) -> u64 {
        self.offset
    }

    /// The metadata of the closed row groups.
    pub fn flushed_row_groups(&self) -> &[RowGroupMetadata] {
        match &self.finished_row_groups {
            Some(row_groups) => row_groups,
            None => &self.row_groups,
        }
    }

    /// The current state of the file.
    pub fn state(&self) -> State {
        self.state
    }

    /// Marks the file as [`State::Failed`].
    pub fn set_failed(&mut self) {
        self.state = State::Failed;
    }

    /// Restores the file state to [`State::Open`].
    pub fn set_open(&mut self) {
        self.state = State::Open;
    }

    /// Returns whether a row group is currently open.
    pub fn has_open_row_group(&self) -> bool {
        self.open.is_some()
    }

    /// Number of column chunks recorded in the currently open row group, or `0`
    /// if no row group is open.
    pub fn open_row_group_columns(&self) -> usize {
        self.open.as_ref().map_or(0, |rg| rg.columns.len())
    }

    /// Adds a key-value pair to the footer while the file is [`State::Open`].
    ///
    /// Keys referenced by a geospatial `"projjson:<key>"` CRS are frozen at
    /// creation; attempting to append one records a deferred error surfaced by
    /// [`Self::check_finish`] without modifying footer metadata.
    pub fn append_key_value_metadata(&mut self, kv: KeyValue) {
        if self.state != State::Open {
            return;
        }
        if self
            .geospatial
            .as_deref()
            .is_some_and(|geo| geo.references_crs_key(kv.key()))
        {
            if self.projjson_mutation_error.is_none() {
                self.projjson_mutation_error = Some(format!(
                    "Cannot append key-value metadata for '{}' referenced by a geospatial 'projjson:{}' CRS after writer creation; configure it via WriteOptions::with_metadata or FramerOptions::key_value_metadata",
                    kv.key(),
                    kv.key(),
                ));
            }
            return;
        }
        self.kv_metadata.push(kv);
    }

    /// Advances the file byte offset after writing raw bytes.
    pub fn advance_offset(&mut self, len: u64) {
        self.offset += len;
    }

    /// Starts the next row group.
    pub fn start_row_group(&mut self) -> Result<()> {
        self.start_row_group_inner(None)
    }

    /// Starts the next row group with an explicit row count.
    ///
    /// Used by sequential writers so 0-column row groups retain their row
    /// count and non-empty schemas verify every column chunk matches it.
    pub(crate) fn start_row_group_with_rows(&mut self, rows: u64) -> Result<()> {
        self.start_row_group_inner(Some(rows))
    }

    fn start_row_group_inner(&mut self, rows: Option<u64>) -> Result<()> {
        self.state.check_open()?;

        if self.open.is_some() {
            return Err(general("Previous row group was not closed"));
        }

        let ordinal = self.row_groups.len();
        if i32::try_from(ordinal).is_err() {
            return Err(ParquetError::general_fmt(format_args!(
                "Parquet does not support more than {} row groups per file (currently: {ordinal})",
                i32::MAX
            )));
        }
        let columns = self.descr.num_columns();
        self.open = Some(RowGroupWriteState {
            ordinal: i16::try_from(ordinal).ok(),
            file_offset: to_i64(self.offset)?,
            rows,
            uncompressed_bytes: 0,
            columns: Vec::with_capacity(columns),
            bloom_filters: Vec::with_capacity(columns),
            column_indexes: Vec::with_capacity(columns),
            offset_indexes: Vec::with_capacity(columns),
        });

        Ok(())
    }

    /// Drops the currently open row group if no column chunks were appended to
    /// it yet, leaving the file [`State::Open`].
    pub fn abort_empty_row_group(&mut self) {
        if self.open.as_ref().is_some_and(|rg| rg.columns.is_empty()) {
            self.open = None;
        }
    }

    /// Validates a column chunk of `write_length` bytes and returns the offset
    /// shift from chunk-relative offsets to file offsets.
    pub fn check_chunk(&self, write_length: u64, close: &ColumnCloseResult) -> Result<i64> {
        self.state.check_open()?;
        let open = self
            .open
            .as_ref()
            .ok_or_else(|| general("No open row group"))?;
        self.validate_chunk_at(
            open.columns.len(),
            self.offset,
            open.rows,
            write_length,
            close,
        )
    }

    /// Validates every chunk of a complete row group up front before opening
    /// the row group or writing any bytes to the sink, so validation failures
    /// on later columns leave the writer open and every chunk unconsumed.
    pub(crate) fn check_row_group_closes<'a>(
        &self,
        chunks: impl ExactSizeIterator<Item = Result<(u64, &'a ColumnCloseResult)>>,
    ) -> Result<()> {
        self.state.check_open()?;
        if self.open.is_some() {
            return Err(general("Previous row group was not closed"));
        }
        if chunks.len() != self.descr.num_columns() {
            return Err(ParquetError::general_fmt(format_args!(
                "Column length mismatch: {} != {}",
                self.descr.num_columns(),
                chunks.len()
            )));
        }
        let mut expected_rows: Option<u64> = None;
        let mut write_offset = self.offset;
        for (position, item) in chunks.enumerate() {
            let (write_length, close) = item?;
            self.validate_chunk_at(position, write_offset, expected_rows, write_length, close)?;
            expected_rows = Some(close.rows_written);
            write_offset = write_offset
                .checked_add(write_length)
                .ok_or_else(|| general("file offset exceeds u64::MAX"))?;
        }
        Ok(())
    }

    fn validate_chunk_at(
        &self,
        position: usize,
        write_offset: u64,
        expected_rows: Option<u64>,
        write_length: u64,
        close: &ColumnCloseResult,
    ) -> Result<i64> {
        let desc = self
            .descr
            .columns()
            .get(position)
            .ok_or_else(|| general("exhausted columns in row group"))?;
        let metadata = &close.metadata;

        let got = &close.column_descr;

        if !Arc::ptr_eq(got, desc) && got != desc {
            return Err(ParquetError::general_fmt(format_args!(
                "column descriptor mismatch, expected {desc:?} got {got:?}"
            )));
        }

        if let (Some(geo), Some(chunk_geo)) = (
            self.geospatial.as_deref(),
            close.resolved_geospatial.as_ref(),
        ) {
            geo.validate_chunk(position, chunk_geo, desc.path())?;
        }

        if let Some(rows) = expected_rows
            && rows != close.rows_written
        {
            return Err(ParquetError::general_fmt(format_args!(
                "Incorrect number of rows, expected {rows} != {} rows",
                close.rows_written
            )));
        }

        let src_offset = metadata.start_offset();
        let src_length = metadata.total_compressed_size();

        if u64::try_from(src_length).ok() != Some(write_length) {
            return Err(ParquetError::general_fmt(format_args!(
                "Failed to splice column data, expected {src_length} got {write_length}"
            )));
        }

        check_chunk_offsets(close, src_offset, src_length)?;

        Ok(to_i64(write_offset)? - src_offset)
    }

    /// Records a validated chunk whose bytes have been handed to the sink.
    pub fn record_chunk(
        &mut self,
        write_length: u64,
        shift: i64,
        mut close: ColumnCloseResult,
    ) -> Result<()> {
        self.offset += write_length;

        rebase(&mut close.metadata, shift)?;

        if let Some(index) = close.offset_index.as_mut() {
            index.shift_offsets(shift)?;
        }

        let open = self.open.as_mut().expect("checked above");
        open.rows = Some(close.rows_written);
        open.uncompressed_bytes = open
            .uncompressed_bytes
            .wrapping_add(close.metadata.total_uncompressed_size());
        open.columns.push(close.metadata);
        open.bloom_filters.push(close.bloom_filter);
        open.column_indexes.push(close.column_index);
        open.offset_indexes.push(close.offset_index);

        Ok(())
    }

    /// Checks that the open row group is ready to close.
    pub fn check_close_row_group(&self) -> Result<()> {
        self.state.check_open()?;
        let open = self
            .open
            .as_ref()
            .ok_or_else(|| general("No open row group"))?;

        if open.columns.len() != self.descr.num_columns() {
            return Err(ParquetError::general_fmt(format_args!(
                "Column length mismatch: {} != {}",
                self.descr.num_columns(),
                open.columns.len()
            )));
        }
        Ok(())
    }

    /// Closes the validated open row group and appends any `AfterRowGroup`
    /// bloom filters to `out`, leaving `self.offset` updated only after caller
    /// writes `out` (call [`Self::advance_offset`] with `out.len() as u64`).
    pub fn close_row_group_into(&mut self, out: &mut Vec<u8>) -> Result<()> {
        let open = self.open.take().expect("checked by the caller");
        let row_group = RowGroupMetadata::from_columns(open.columns)
            .with_total_byte_size(open.uncompressed_bytes)
            .with_num_rows(to_i64(open.rows.unwrap_or(0))?)
            .with_sorting_columns(self.options.sorting_columns.clone())
            .with_file_offset(Some(open.file_offset))
            .with_ordinal(open.ordinal);
        self.bloom_filters.push(open.bloom_filters);
        self.column_indexes.extend(open.column_indexes);
        self.offset_indexes.extend(open.offset_indexes);
        self.row_groups.push(row_group);

        let origin = out.len();
        if self.options.bloom_filter_position == BloomFilterPosition::AfterRowGroup {
            self.encode_bloom_filters(self.row_groups.len() - 1, origin, out)?;
        }

        Ok(())
    }

    /// Checks that the file is ready to finish (open, no open row group, and
    /// no rejected `projjson:<key>` metadata mutation).
    pub fn check_finish(&self) -> Result<()> {
        self.state.check_open()?;
        if self.open.is_some() {
            return Err(general("Previous row group was not closed"));
        }
        if let Some(msg) = &self.projjson_mutation_error {
            return Err(ParquetError::invalid_input(msg.clone()));
        }
        Ok(())
    }

    /// Encodes all remaining bloom filters, column indexes, offset indexes, and
    /// the Thrift footer into `out`.
    ///
    /// On success, the caller writes `out` to the sink, calls
    /// [`Self::advance_offset`] with `out.len() as u64`, flushes/completes the
    /// sink, and finishes with [`Self::commit_finish`]. On any error while
    /// preparing or writing the tail, call [`Self::fail_finish`].
    pub fn prepare_tail(&mut self, out: &mut Vec<u8>) -> Result<PendingTail> {
        let initial_len = out.len();
        for row_group in 0..self.row_groups.len() {
            self.encode_bloom_filters(row_group, initial_len, out)?;
        }

        let key_value_metadata = match &self.options.key_value_metadata {
            Some(kv) => Some(kv.iter().chain(&self.kv_metadata).cloned().collect()),
            None if self.kv_metadata.is_empty() => None,
            None => Some(std::mem::take(&mut self.kv_metadata)),
        };

        let num_rows = self
            .row_groups
            .iter()
            .fold(0i64, |sum, rg| sum.wrapping_add(rg.num_rows()));
        let properties = FileProperties::new(
            self.options.writer_version,
            num_rows,
            Some(self.options.created_by.clone()),
            key_value_metadata,
            Some(FileProperties::column_orders_for(&self.descr)),
        );

        // The page indexes precede the footer, which records where they are:
        // all column indexes, then all offset indexes, each row group by row
        // group.
        let num_columns = self.descr.num_columns();
        let column_indexes = std::mem::take(&mut self.column_indexes);
        let offset_indexes = match self.options.offset_index_disabled {
            true => None,
            false => Some(std::mem::take(&mut self.offset_indexes)),
        };
        let tail_base = self.offset + (out.len() - initial_len) as u64;
        self.encode_tail(
            tail_base,
            out,
            &properties,
            &column_indexes,
            offset_indexes.as_deref(),
        )?;

        Ok(PendingTail {
            properties,
            num_columns,
            column_indexes,
            offset_indexes,
        })
    }

    /// Commits a finished tail after all bytes reached the sink and flushed.
    pub fn commit_finish(&mut self, pending: PendingTail) -> FileMetadata {
        let row_groups: Arc<[RowGroupMetadata]> = std::mem::take(&mut self.row_groups).into();
        self.finished_row_groups = Some(Arc::clone(&row_groups));
        self.state = State::Finished;

        let footer = Arc::new(DecodedFooter::new(
            pending.properties,
            Arc::clone(&self.descr),
            row_groups,
        ));
        let page_indexes = PageIndexSet::new(
            PageIndexTable::from_flat(pending.num_columns, pending.column_indexes).map(Arc::new),
            pending
                .offset_indexes
                .and_then(|v| PageIndexTable::from_flat(pending.num_columns, v))
                .map(Arc::new),
        );
        FileMetadata::new(footer, page_indexes)
    }

    /// Clears recorded tail locations and marks the file as [`State::Failed`].
    pub fn fail_finish(&mut self) {
        self.forget_tail_locations();
        self.state = State::Failed;
    }

    /// Clears the locations that a failed finish recorded in the row groups,
    /// for bytes that may not have reached the sink: the page indexes and the
    /// bloom filters written at the end. Every other bloom filter was written
    /// when its row group closed, and none of the locations is set before
    /// `finish`.
    fn forget_tail_locations(&mut self) {
        let bloom_filters_at_end = self.options.bloom_filter_position == BloomFilterPosition::End;

        for rg in &mut self.row_groups {
            rg.clear_tail_locations(bloom_filters_at_end);
        }
    }

    /// Appends to `out`, starting at file offset `base`, the present column
    /// indexes, the present offset indexes unless `None`, and the footer.
    fn encode_tail(
        &mut self,
        base: u64,
        out: &mut Vec<u8>,
        properties: &FileProperties,
        column_indexes: &[Option<ColumnIndex>],
        offset_indexes: Option<&[Option<OffsetIndex>]>,
    ) -> Result<()> {
        let origin = out.len();

        let mut flat = 0usize;
        for rg in &mut self.row_groups {
            for col in 0..rg.num_columns() {
                if let Some(index) = column_indexes.get(flat).and_then(Option::as_ref) {
                    let start = out.len();
                    encode_column_index(out, index)?;
                    let mut chunk = rg.column_mut(col);
                    chunk.set_column_index_offset(Some(to_i64(base + (start - origin) as u64)?));
                    chunk.set_column_index_length(Some(index_length(out.len() - start)?));
                }
                flat += 1;
            }
        }

        if let Some(offset_indexes) = offset_indexes {
            let mut flat = 0usize;
            for rg in &mut self.row_groups {
                for col in 0..rg.num_columns() {
                    if let Some(index) = offset_indexes.get(flat).and_then(Option::as_ref) {
                        let start = out.len();
                        encode_offset_index(out, index)?;
                        let mut chunk = rg.column_mut(col);
                        chunk
                            .set_offset_index_offset(Some(to_i64(base + (start - origin) as u64)?));
                        chunk.set_offset_index_length(Some(index_length(out.len() - start)?));
                    }
                    flat += 1;
                }
            }
        }

        encode_footer(
            out,
            properties,
            &self.descr,
            &self.row_groups,
            self.options.write_path_in_schema,
        )
    }

    /// Appends the not yet written bloom filters of `row_group` to `out`
    /// (where `out[origin..]` starts at `self.offset`) and records their
    /// locations.
    fn encode_bloom_filters(
        &mut self,
        row_group: usize,
        origin: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let filters = &mut self.bloom_filters[row_group];

        if filters.iter().all(Option::is_none) {
            return Ok(());
        }

        let base = self.offset;
        let rg = &mut self.row_groups[row_group];

        for (col, filter) in filters.iter_mut().enumerate().take(rg.num_columns()) {
            if let Some(filter) = filter.take() {
                let start = out.len();
                filter.encode(out);
                let length = i32::try_from(out.len() - start)
                    .map_err(|_| general("bloom filter larger than i32::MAX bytes"))?;

                let mut chunk = rg.column_mut(col);
                chunk.set_bloom_filter_offset(Some(to_i64(base + (start - origin) as u64)?));
                chunk.set_bloom_filter_length(Some(length));
            }
        }

        Ok(())
    }
}

/// Where a writer is in writing its file; whether a row group is open is
/// tracked apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    /// Accepting row groups and column chunks.
    Open,
    /// The footer was written.
    Finished,
    /// An error left the file incomplete.
    Failed,
}

impl State {
    /// The error of a call that writes, unless the state is [`Self::Open`].
    pub fn check_open(self) -> Result<()> {
        match self {
            Self::Open => Ok(()),
            Self::Finished => Err(general("the file was finished already")),
            Self::Failed => Err(general("an earlier error left the file incomplete")),
        }
    }
}

impl<W: Write> std::fmt::Debug for FileFramer<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileFramer")
            .field("offset", &self.core.bytes_written())
            .field("row_groups", &self.flushed_row_groups().len())
            .field("open", &self.core.has_open_row_group())
            .field("state", &self.state())
            .finish_non_exhaustive()
    }
}

struct RowGroupWriteState {
    ordinal: Option<i16>,
    file_offset: i64,
    rows: Option<u64>,
    uncompressed_bytes: i64,
    columns: Vec<ColumnChunkMetadata>,
    bloom_filters: Vec<Option<Sbbf>>,
    column_indexes: Vec<Option<ColumnIndex>>,
    offset_indexes: Vec<Option<OffsetIndex>>,
}

impl<W> FileFramer<W> {
    /// The state of the file.
    pub fn state(&self) -> State {
        match self.sink.failed {
            true => State::Failed,
            false => self.core.state(),
        }
    }

    /// Number of column chunks recorded in the open row group, or `0`.
    pub(crate) fn open_row_group_columns(&self) -> usize {
        self.core.open_row_group_columns()
    }

    /// Drops an empty open row group without changing [`State::Open`].
    pub(crate) fn abort_empty_row_group(&mut self) {
        self.core.abort_empty_row_group();
    }

    /// Marks the framer as [`State::Failed`].
    pub(crate) fn mark_failed(&mut self) {
        self.core.set_failed();
    }

    /// Returns the underlying sink regardless of writer state.
    pub(crate) fn into_sink(self) -> W {
        self.sink.inner
    }
}

impl<W: Write> FileFramer<W> {
    /// Creates a writer of a file with schema `descr` and `options` to `sink`
    /// and writes the leading magic.
    pub fn try_new(sink: W, descr: Arc<SchemaDescriptor>, options: FramerOptions) -> Result<Self> {
        let core = FramerCore::try_new(descr, options)?;
        let mut sink = Gather::new(sink);
        sink.write_all(PARQUET_MAGIC)?;

        Ok(Self {
            sink,
            core,
            scratch: Vec::new(),
        })
    }

    pub(crate) fn try_new_with_geospatial(
        sink: W,
        descr: Arc<SchemaDescriptor>,
        options: FramerOptions,
        geospatial: Option<Arc<GeospatialSchema>>,
    ) -> Result<Self> {
        let core = FramerCore::with_geospatial(descr, options, geospatial);
        let mut sink = Gather::new(sink);
        sink.write_all(PARQUET_MAGIC)?;

        Ok(Self {
            sink,
            core,
            scratch: Vec::new(),
        })
    }

    pub(crate) fn check_row_group_closes<'a>(
        &self,
        chunks: impl ExactSizeIterator<Item = Result<(u64, &'a ColumnCloseResult)>>,
    ) -> Result<()> {
        self.check_writable()?;
        self.core.check_row_group_closes(chunks)
    }

    /// The schema of the file.
    pub fn schema_descr(&self) -> &Arc<SchemaDescriptor> {
        self.core.schema_descr()
    }

    /// The settings of the file.
    pub fn options(&self) -> &FramerOptions {
        self.core.options()
    }

    /// Bytes of the file so far, including gathered bytes not yet passed to
    /// the sink.
    pub fn bytes_written(&self) -> u64 {
        self.core.bytes_written()
    }

    /// The metadata of the closed row groups.
    pub fn flushed_row_groups(&self) -> &[RowGroupMetadata] {
        self.core.flushed_row_groups()
    }

    /// The sink, which may not have received the gathered bytes yet.
    pub fn inner(&self) -> &W {
        &self.sink.inner
    }

    /// Passes the gathered bytes to the sink and flushes it.
    pub fn flush(&mut self) -> std::io::Result<()> {
        if self.state() == State::Failed {
            return Err(std::io::Error::other(
                "an earlier error left the file incomplete",
            ));
        }

        let result = self.sink.drain().and_then(|()| self.sink.flush());

        if result.is_err() {
            self.core.set_failed();
        }

        result
    }

    /// Makes the state [`State::Failed`] if `result` is an error.
    fn fail_on_err<T>(&mut self, result: Result<T>) -> Result<T> {
        if result.is_err() {
            self.core.set_failed();
        }
        result
    }

    /// Adds a key-value pair to the footer, after those of the
    /// [`FramerOptions`].
    /// Ignored once the footer was written or an error left the file
    /// incomplete. Keys referenced by a geospatial `"projjson:<key>"` CRS are
    /// frozen at creation and cannot be appended here (doing so causes
    /// [`Self::finish`] to fail with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)).
    pub fn append_key_value_metadata(&mut self, kv: KeyValue) {
        if self.state() == State::Open {
            self.core.append_key_value_metadata(kv);
        }
    }

    /// Starts the next row group.
    pub fn start_row_group(&mut self) -> Result<()> {
        self.check_writable()?;
        self.core.start_row_group()
    }

    pub(crate) fn start_row_group_with_rows(&mut self, rows: u64) -> Result<()> {
        self.check_writable()?;
        self.core.start_row_group_with_rows(rows)
    }

    /// Appends the next column chunk of the open row group.
    ///
    /// `buffers` hold the chunk bytes in file order (e.g. the dictionary page,
    /// then the data pages) and together must be exactly the
    /// `compressed_size` bytes that start at the chunk's first page offset.
    /// The offsets in `close` are relative to the start of the concatenated
    /// chunk bytes (`close.metadata.start_offset()`, typically `0`) and are
    /// rebased to file offsets here. `close.column_descr` must equal the leaf
    /// of the schema at the chunk's position in the row group.
    ///
    /// On an error from validation the row group is left unchanged.
    pub fn append_chunk(&mut self, buffers: &[&[u8]], close: ColumnCloseResult) -> Result<()> {
        let write_length: u64 = buffers.iter().map(|b| b.len() as u64).sum();
        let shift = self.check_chunk(write_length, &close)?;
        let result = self.append_checked(buffers, write_length, shift, close);
        self.fail_on_err(result)
    }

    /// [`Self::append_chunk`] after the checks, given the shift from chunk
    /// offsets to file offsets.
    fn append_checked(
        &mut self,
        buffers: &[&[u8]],
        write_length: u64,
        shift: i64,
        close: ColumnCloseResult,
    ) -> Result<()> {
        for buffer in buffers {
            self.sink.write_all(buffer)?;
        }

        self.core.record_chunk(write_length, shift, close)
    }

    /// Writes raw bytes belonging to the currently streaming column chunk without
    /// advancing the committed metadata offset (recorded in [`Self::finish_streamed_chunk`]).
    pub(crate) fn write_chunk_bytes(&mut self, buf: &[u8]) -> Result<()> {
        let result = (|| {
            self.sink.write_all(buf)?;
            Ok(())
        })();
        self.fail_on_err(result)
    }

    /// Writes any unstreamed tail `remaining` of a validated chunk whose prefix was
    /// emitted through [`Self::write_chunk_bytes`], then records chunk metadata.
    pub(crate) fn finish_streamed_chunk(
        &mut self,
        remaining: &[&[u8]],
        total_len: u64,
        shift: i64,
        close: ColumnCloseResult,
    ) -> Result<()> {
        let result = self.append_checked(remaining, total_len, shift, close);
        self.fail_on_err(result)
    }

    /// Returns the error [`Self::append_chunk`] returns from validation for a
    /// chunk of `write_length` bytes, or else the shift from chunk offsets to
    /// file offsets.
    pub fn check_chunk(&self, write_length: u64, close: &ColumnCloseResult) -> Result<i64> {
        self.check_writable()?;
        self.core.check_chunk(write_length, close)
    }

    /// Closes the open row group, which must have a chunk for every column.
    /// Afterwards every byte of the row group has been passed to the sink.
    pub fn close_row_group(&mut self) -> Result<()> {
        self.check_writable()?;
        self.core.check_close_row_group()?;

        let mut out = std::mem::take(&mut self.scratch);
        out.clear();
        let result = self.core.close_row_group_into(&mut out).and_then(|()| {
            if !out.is_empty() {
                self.write(&out)?;
            }
            self.sink.drain()?;
            Ok(())
        });
        self.scratch = out;
        self.fail_on_err(result)
    }

    /// Writes the remaining bloom filters, the page indexes and the footer,
    /// flushes the sink, and returns the file metadata. Afterwards the state
    /// is *Finished*, or *Failed* if this returns an error other than for a
    /// row group still open.
    pub fn finish(&mut self) -> Result<FileMetadata> {
        self.check_writable()?;
        self.core.check_finish()?;

        let mut out = std::mem::take(&mut self.scratch);
        out.clear();
        let result = self.core.prepare_tail(&mut out).and_then(|pending| {
            self.write(&out)?;
            self.sink.drain()?;
            self.sink.flush()?;
            Ok(self.core.commit_finish(pending))
        });
        self.scratch = out;

        if result.is_err() {
            self.core.fail_finish();
        }

        result
    }

    /// [`Self::finish`], consuming the writer.
    pub fn close(mut self) -> Result<FileMetadata> {
        self.finish()
    }

    /// Returns the sink of a writer whose [`Self::finish`] succeeded.
    pub fn into_inner(self) -> Result<W> {
        match self.state() {
            State::Finished => Ok(self.sink.inner),
            State::Open => Err(general("the file was not finished")),
            State::Failed => Err(general("an earlier error left the file incomplete")),
        }
    }

    fn check_writable(&self) -> Result<()> {
        self.state().check_open()
    }

    fn write(&mut self, bytes: &[u8]) -> Result<()> {
        self.sink.write_all(bytes)?;
        self.core.advance_offset(bytes.len() as u64);
        Ok(())
    }
}

/// A sink that gathers writes shorter than [`DIRECT_WRITE_MIN`], and that
/// refuses every write after one to the inner sink failed.
struct Gather<W> {
    inner: W,
    gathered: Vec<u8>,
    failed: bool,
}

impl<W: Write> Gather<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            gathered: Vec::new(),
            failed: false,
        }
    }

    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        self.check()?;

        if buf.len() >= DIRECT_WRITE_MIN {
            self.drain()?;
            return self.inner_write(buf);
        }

        if self.gathered.len() + buf.len() > GATHER_CAPACITY {
            self.drain()?;
        }

        if self.gathered.capacity() == 0 {
            self.gathered.reserve_exact(GATHER_CAPACITY);
        }

        self.gathered.extend_from_slice(buf);

        Ok(())
    }

    /// Writes the gathered bytes to the sink.
    fn drain(&mut self) -> std::io::Result<()> {
        if !self.gathered.is_empty() {
            let gathered = std::mem::take(&mut self.gathered);
            let result = self.inner_write(&gathered);
            self.gathered = gathered;
            self.gathered.clear();
            result?;
        }

        Ok(())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.check()?;
        let result = self.inner.flush();
        self.failed |= result.is_err();
        result
    }

    fn inner_write(&mut self, buf: &[u8]) -> std::io::Result<()> {
        self.check()?;
        let result = self.inner.write_all(buf);
        self.failed |= result.is_err();
        result
    }

    fn check(&self) -> std::io::Result<()> {
        if self.failed {
            return Err(std::io::Error::other("an earlier write to the sink failed"));
        }
        Ok(())
    }
}

/// Clears file-level metadata fields that [`FileFramer`] populates itself
/// (index and Bloom filter locations, file path, and file offset) and moves
/// page offsets by `shift`. Callers check offsets lie in the chunk beforehand,
/// so rebasing cannot overflow.
fn rebase(metadata: &mut ColumnChunkMetadata, shift: i64) -> Result<()> {
    metadata.set_index_page_offset(None);
    metadata.shift_page_offsets(shift)?;
    metadata.set_file_path(None);
    metadata.set_file_offset(0);
    metadata.set_bloom_filter_offset(None);
    metadata.set_bloom_filter_length(None);
    metadata.set_offset_index_offset(None);
    metadata.set_offset_index_length(None);
    metadata.set_column_index_offset(None);
    metadata.set_column_index_length(None);
    Ok(())
}

/// Checks that the page offsets of `close` lie in the chunk, so that
/// rebasing cannot overflow and the offsets point into the written bytes.
fn check_chunk_offsets(close: &ColumnCloseResult, start: i64, length: i64) -> Result<()> {
    let end = start
        .checked_add(length)
        .filter(|_| start >= 0 && length >= 0)
        .ok_or_else(|| {
            ParquetError::general_fmt(format_args!(
                "invalid column chunk range: offset {start}, length {length}"
            ))
        })?;
    let data = close.metadata.data_page_offset();

    if data < start || data > end {
        return Err(ParquetError::general_fmt(format_args!(
            "data page offset {data} outside of column chunk {start}..{end}"
        )));
    }

    if let Some(index) = &close.offset_index {
        for location in index.page_locations() {
            let page_end = location
                .offset()
                .checked_add(i64::from(location.compressed_page_size()));

            if location.offset() < start || page_end.is_none_or(|e| e > end) {
                return Err(ParquetError::general_fmt(format_args!(
                    "page at offset {} outside of column chunk {start}..{end}",
                    location.offset()
                )));
            }
        }
    }

    Ok(())
}

/// The length of a page index, which the footer holds as an `i32`.
fn index_length(len: usize) -> Result<i32> {
    i32::try_from(len).map_err(|_| general("page index larger than i32::MAX bytes"))
}

fn to_i64(v: u64) -> Result<i64> {
    i64::try_from(v).map_err(|_| general("file offset exceeds i64::MAX"))
}

fn general(msg: &str) -> ParquetError {
    ParquetError::general(msg.to_string())
}
