//! Top-level file writers: [`ParquetWriter`] for sequential [`IrBatch`]
//! writing with automatic row-group splitting, [`FileWriter`] for assembling a
//! file from independently encoded [`EncodedChunk`]s, and
//! [`ParquetWriterOptions`] for schema and metadata configuration.

use std::io::Write;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use par1_arrow::InputAdapter;
use par1_arrow::schema::{arrow_to_parquet_schema, embed_arrow_schema};
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::file::{FileFramer, FramerOptions, State};
use par1_format::metadata::{KeyValue, ParquetMetaData, RowGroupMetaData};
use par1_format::schema::SchemaDescriptor;
use par1_ir::IrBatch;
use par1_ir::schema::Schema;

use crate::column::{ColumnEncoder, EncodedChunk};
use crate::leaf::{IrLeaf, compute_leaves, incompatible, types_compatible, verify_null_counts};
use crate::properties::WriterProperties;
use crate::schema::ir_to_parquet_schema;

/// Assembles a Parquet file from [`EncodedChunk`]s, one row group at a time.
///
/// For callers that encode columns themselves, for example the columns of
/// several row groups in parallel: create the encoders with
/// [`Self::column_encoders`], and for each row group call
/// [`Self::start_row_group`], [`Self::append_chunk`] with the chunk of every
/// column in order, and [`Self::close_row_group`]. The file uses the same
/// schema and footer serialization as [`ParquetWriter`].
///
/// Chunks reach the sink without further copies; short writes are gathered,
/// so an unbuffered sink such as a `File` is fine.
///
/// # States
///
/// | Method | Open | Row group open | Failed |
/// |---|---|---|---|
/// | [`Self::start_row_group`] | opens one | error | error |
/// | [`Self::append_chunk`] | error | appends | error |
/// | [`Self::close_row_group`] | error | closes it | error |
/// | [`Self::close`] | writes the footer | error | error |
/// | [`Self::append_key_value_metadata`] | adds | adds | ignored |
/// | [`Self::column_encoders`] | encoders | encoders | encoders |
///
/// An error from checking the arguments of a call (a chunk of another
/// column or with another number of rows, a chunk appended already, a row
/// group still open or missing chunks) leaves the state as it was. Any other
/// error, such as one from the sink, makes it *Failed*: what the sink holds
/// is unknown, the file is incomplete, and every later call that writes
/// returns an error and writes nothing.
pub struct FileWriter<W: Write> {
    framer: FileFramer<W>,
    schema: Arc<Schema>,
    props: WriterProperties,
}

impl<W: Write> std::fmt::Debug for FileWriter<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileWriter")
            .field("schema", &self.schema)
            .field("framer", &self.framer)
            .finish()
    }
}

/// Options for [`ParquetWriter`] and [`FileWriter`] beyond [`WriterProperties`].
#[derive(Debug, Clone, Default)]
pub struct ParquetWriterOptions {
    properties: WriterProperties,
    skip_arrow_metadata: bool,
    schema_root: Option<String>,
    schema_descr: Option<SchemaDescriptor>,
}

impl ParquetWriterOptions {
    /// Default options and writer properties.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the [`WriterProperties`].
    pub fn with_properties(self, properties: WriterProperties) -> Self {
        Self { properties, ..self }
    }

    /// Whether to leave out the embedded Arrow schema (defaults to `false`).
    pub fn with_skip_arrow_metadata(self, skip_arrow_metadata: bool) -> Self {
        Self {
            skip_arrow_metadata,
            ..self
        }
    }

    /// Sets the name of the root element of the Parquet schema (defaults to
    /// `"par1_schema"`).
    pub fn with_schema_root(self, schema_root: String) -> Self {
        Self {
            schema_root: Some(schema_root),
            ..self
        }
    }

    /// Sets an explicit Parquet schema instead of converting the input schema.
    /// Its leaf columns must match those of the input schema in order.
    pub fn with_parquet_schema(self, schema_descr: SchemaDescriptor) -> Self {
        Self {
            schema_descr: Some(schema_descr),
            ..self
        }
    }
}

/// Resolves the Parquet schema and writer properties.
fn file_schema(
    schema: &Schema,
    options: ParquetWriterOptions,
) -> Result<(SchemaDescriptor, WriterProperties)> {
    let props = options.properties;
    let parquet = match options.schema_descr {
        Some(parquet) => parquet,
        None => ir_to_parquet_schema(schema, props.coerce_types(), options.schema_root.as_deref())?,
    };
    Ok((parquet, props))
}

/// Resolves the Parquet schema and embeds the Arrow schema in `props` when enabled.
fn arrow_file_schema(
    schema: &SchemaRef,
    options: ParquetWriterOptions,
) -> Result<(SchemaDescriptor, WriterProperties)> {
    let mut props = options.properties;
    let parquet = match options.schema_descr {
        Some(parquet) => parquet,
        None => {
            arrow_to_parquet_schema(schema, props.coerce_types(), options.schema_root.as_deref())?
        }
    };

    if !options.skip_arrow_metadata {
        embed_arrow_schema(schema, &mut props.key_value_metadata);
    }

    Ok((parquet, props))
}

fn options(props: Option<WriterProperties>) -> ParquetWriterOptions {
    ParquetWriterOptions::new().with_properties(props.unwrap_or_default())
}

impl<W: Write> FileWriter<W> {
    /// Creates a writer of a file with `schema` to `sink`, with
    /// default properties if `props` is `None`, and writes the leading magic.
    ///
    /// Returns [`ParquetError::NYI`] for properties that this writer does not
    /// support yet.
    pub fn try_new(sink: W, schema: SchemaRef, props: Option<WriterProperties>) -> Result<Self> {
        Self::try_new_with_options(sink, schema, options(props))
    }

    /// [`Self::try_new`] with [`ParquetWriterOptions`].
    pub fn try_new_with_options(
        sink: W,
        schema: SchemaRef,
        options: ParquetWriterOptions,
    ) -> Result<Self> {
        let (parquet, props) = arrow_file_schema(&schema, options)?;
        Self::from_parts(
            sink,
            Arc::new(par1_arrow::schema_from_arrow(&schema)?),
            parquet,
            props,
        )
    }

    /// Creates a writer of a file with the IR `schema` to `sink`, with
    /// default properties if `props` is `None`, and writes the leading magic.
    ///
    /// Returns [`ParquetError::NYI`] for properties that this writer does not
    /// support yet.
    pub fn try_new_ir(
        sink: W,
        schema: Arc<Schema>,
        props: Option<WriterProperties>,
    ) -> Result<Self> {
        Self::try_new_ir_with_options(sink, schema, options(props))
    }

    /// [`Self::try_new_ir`] with [`ParquetWriterOptions`].
    pub fn try_new_ir_with_options(
        sink: W,
        schema: Arc<Schema>,
        options: ParquetWriterOptions,
    ) -> Result<Self> {
        let (parquet, props) = file_schema(&schema, options)?;
        Self::from_parts(sink, schema, parquet, props)
    }

    fn from_parts(
        sink: W,
        schema: Arc<Schema>,
        parquet: SchemaDescriptor,
        props: WriterProperties,
    ) -> Result<Self> {
        let options = FramerOptions {
            writer_version: props.writer_version().as_num(),
            created_by: props.created_by().to_string(),
            key_value_metadata: props.key_value_metadata().cloned(),
            sorting_columns: props.sorting_columns().cloned(),
            bloom_filter_position: props.bloom_filter_position(),
            offset_index_disabled: props.offset_index_disabled(),
            write_path_in_schema: props.write_path_in_schema(),
        };
        let framer = FileFramer::try_new(sink, Arc::new(parquet), options)?;
        Ok(Self {
            framer,
            schema,
            props,
        })
    }

    /// Creates an encoder for each leaf column of the file, in column order.
    ///
    /// Returns [`ParquetError::NYI`] for column types and properties that
    /// this writer does not support yet.
    pub fn column_encoders(&self) -> Result<Vec<ColumnEncoder>> {
        ColumnEncoder::try_new_for_ir_schema(&self.schema, self.framer.schema_descr(), &self.props)
    }

    /// Starts the next row group. The previous one must be closed.
    pub fn start_row_group(&mut self) -> Result<()> {
        self.framer.start_row_group()
    }

    /// Writes `chunk` as the next column chunk of the open row group.
    ///
    /// Afterwards, hand the chunk back with [`ColumnEncoder::recycle`] to
    /// reuse its buffers. Returns an error, leaving the row group and the
    /// chunk unchanged, if `chunk` is not of the next column, has a different
    /// number of rows than the other chunks of the row group, or was
    /// appended already.
    pub fn append_chunk(&mut self, chunk: &mut EncodedChunk) -> Result<()> {
        let close = chunk
            .close_result()
            .ok_or_else(|| ParquetError::General("column chunk already appended".to_string()))?;
        let len = chunk.slices().map(|s| s.len() as u64).sum();
        self.framer.check_chunk(len, close)?;
        let close = chunk.take_close()?;
        let slices: Vec<&[u8]> = chunk.slices().collect();
        self.framer.append_chunk(&slices, close)
    }

    /// Closes the open row group, which must have a chunk for every column.
    pub fn close_row_group(&mut self) -> Result<()> {
        self.framer.close_row_group()
    }

    /// Adds a key-value pair to the footer, after those of the
    /// [`WriterProperties`]. Ignored after an
    /// error left the file incomplete.
    pub fn append_key_value_metadata(&mut self, kv: KeyValue) {
        self.framer.append_key_value_metadata(kv);
    }

    /// Writes the bloom filters not written yet, the page indexes and the
    /// footer, flushes the sink, and returns the file metadata. The open row
    /// group, if any, must be closed first.
    pub fn close(self) -> Result<ParquetMetaData> {
        self.framer.close()
    }
}

/// Writes [`IrBatch`]es to a Parquet file.
///
/// Row-group row and byte limits are set with [`WriterProperties`]. The byte
/// limit is based on the writer's estimate of the final encoded size.
///
/// Pages without a dictionary use the encoding of the properties, or else
/// `parquet`'s default for the writer version: `PLAIN`, or with
/// [`WriterVersion::PARQUET_2_0`](crate::properties::WriterVersion::PARQUET_2_0)
/// `DELTA_BINARY_PACKED` (`INT32`, `INT64`), `DELTA_BYTE_ARRAY` (byte arrays,
/// including fixed-length ones such as decimals) or `RLE` (`BOOLEAN`). This
/// writer gives up a dictionary that does not pay off after the first rows of
/// a chunk, where `parquet` keeps it until its page limit, so it writes those
/// encodings for more chunks than `parquet` does — except for
/// [`WriterVersion::PARQUET_2_0`](crate::properties::WriterVersion::PARQUET_2_0)
/// default `DELTA_BYTE_ARRAY` on typed `FIXED_LEN_BYTE_ARRAY` columns (such as
/// decimals), where early abandonment is skipped so they only fall back at the
/// dictionary page limit (matching `parquet` and keeping them readable by
/// DuckDB 1.4.1). Set the column's encoding, or turn its dictionary off, to
/// choose explicitly.
///
/// Columns may nest structs, lists (`List`, `LargeList`, `FixedSizeList`,
/// `ListView`, `LargeListView`) and maps in any order. Their pages end only
/// between top-level rows and hold at least one row. Besides the row count
/// limit, a page ends where its levels (values and nulls) reach the rows a
/// page of a flat column of the same type would hold. The values of list
/// views are copied into the order of their rows first. Dictionary and
/// run-end encoded arrays of non-nested values, in any layers, are written
/// like their values; unions are not supported yet.
///
/// Bloom filters and distinct counts of
/// [`WriterProperties::write_row_group_number_distinct_values`] hold what
/// `parquet`'s writer puts in them, so that the same values make the same
/// filters, with two exceptions in the distinct counts, which this writer
/// counts of the values as stored:
///
/// - It rejects distinct counts of `Date64` columns stored as `INT32`, where
///   `parquet` counts milliseconds rather than the days stored.
/// - Decimals whose values exceed their precision, which Arrow does not
///   check when an array is made, are stored truncated to the width of the
///   physical type by both writers. Values that are equal once truncated
///   count once here, and once per Arrow value in `parquet`'s count.
///
/// Content-defined chunking, the `ALP` encoding and encryption are not
/// supported yet.
///
/// Built on [`ColumnEncoder`] and [`FileWriter`], which can be used
/// directly to encode the columns of row groups in parallel.
///
/// # States
///
/// A writer is *Open* until [`Self::finish`] succeeds, which makes it
/// *Finished*, or until an error leaves the file incomplete, which makes it
/// *Failed*.
///
/// | Method | Open | Finished | Failed |
/// |---|---|---|---|
/// | [`Self::write`], [`Self::flush`], [`Self::write_all`] | writes | error | error |
/// | [`Self::finish`], [`Self::close`] | writes the footer | error | error |
/// | [`Self::into_inner`] | writes the footer, then the sink | the sink | error |
/// | [`Self::sync`] | flushes | flushes the sink | error |
/// | [`Self::append_key_value_metadata`] | adds | ignored | ignored |
/// | [`Self::flushed_row_groups`] | written row groups | all row groups | row groups written before the error |
/// | [`Self::in_progress_rows`], [`Self::in_progress_size`], [`Self::memory_size`] | buffered rows | 0 | rows not written |
/// | [`Self::bytes_written`] | bytes so far | file length | bytes the writer produced, not all of which the sink took |
/// | [`Self::inner`], [`Self::inner_mut`] | the sink | the sink | the sink, with an incomplete file |
///
/// A batch that [`Self::write`] rejects as invalid (wrong schema, nulls in a
/// non-nullable column, malformed arrays) leaves the writer *Open* and as it
/// was. Any other error, such as one from the sink, makes it *Failed*, after
/// which every call in the table that writes returns an error and writes
/// nothing, so that no call reports success for an incomplete file.
///
/// Two differences from `parquet`'s writer are deliberate: after a
/// successful [`Self::finish`], [`Self::into_inner`] returns the sink
/// rather than an error, so that a caller can take both the metadata and
/// the file; and [`Self::flushed_row_groups`] still lists the row groups,
/// where `parquet`'s writer has moved them into the footer and lists none.
pub struct ParquetWriter<W: Write> {
    writer: FileWriter<W>,
    schema: Arc<Schema>,
    arrow_schema: Option<SchemaRef>,
    input: InputAdapter,
    encoders: Vec<ColumnEncoder>,
    buffered_rows: usize,
    max_row_group_row_count: Option<usize>,
    max_row_group_bytes: Option<usize>,
    /// Besides the state of the file, an error of the encoders makes it
    /// [`State::Failed`].
    state: State,
}

impl<W: Write> std::fmt::Debug for ParquetWriter<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetWriter")
            .field("schema", &self.schema)
            .field("buffered_rows", &self.buffered_rows)
            .finish_non_exhaustive()
    }
}

impl<W: Write> ParquetWriter<W> {
    /// Creates a writer of `schema` to `sink`, with default properties if
    /// `props` is `None`.
    ///
    /// Returns [`ParquetError::NYI`] for column types and properties that
    /// this writer does not support yet.
    pub fn try_new(sink: W, schema: SchemaRef, props: Option<WriterProperties>) -> Result<Self> {
        Self::try_new_with_options(sink, schema, options(props))
    }

    /// [`Self::try_new`] with [`ParquetWriterOptions`].
    pub fn try_new_with_options(
        sink: W,
        schema: SchemaRef,
        options: ParquetWriterOptions,
    ) -> Result<Self> {
        let (parquet, props) = arrow_file_schema(&schema, options)?;
        let ir = Arc::new(par1_arrow::schema_from_arrow(&schema)?);
        let mut writer = Self::from_parts(sink, ir, parquet, props)?;
        writer.arrow_schema = Some(schema);
        Ok(writer)
    }

    /// Creates a writer of the IR `schema` to `sink`, with default properties if
    /// `props` is `None`.
    ///
    /// Returns [`ParquetError::NYI`] for column types and properties that
    /// this writer does not support yet.
    pub fn try_new_ir(
        sink: W,
        schema: Arc<Schema>,
        props: Option<WriterProperties>,
    ) -> Result<Self> {
        Self::try_new_ir_with_options(sink, schema, options(props))
    }

    /// [`Self::try_new_ir`] with [`ParquetWriterOptions`].
    pub fn try_new_ir_with_options(
        sink: W,
        schema: Arc<Schema>,
        options: ParquetWriterOptions,
    ) -> Result<Self> {
        let (parquet, props) = file_schema(&schema, options)?;
        Self::from_parts(sink, schema, parquet, props)
    }

    fn from_parts(
        sink: W,
        schema: Arc<Schema>,
        parquet: SchemaDescriptor,
        props: WriterProperties,
    ) -> Result<Self> {
        // Before the magic is written
        let encoders = ColumnEncoder::try_new_for_ir_schema(&schema, &parquet, &props)?;
        let writer = FileWriter::from_parts(sink, Arc::clone(&schema), parquet, props)?;
        let max_row_group_row_count = writer.props.max_row_group_row_count();
        let max_row_group_bytes = writer.props.max_row_group_bytes();

        Ok(Self {
            writer,
            schema,
            arrow_schema: None,
            input: InputAdapter::default(),
            encoders,
            buffered_rows: 0,
            max_row_group_row_count,
            max_row_group_bytes,
            state: State::Open,
        })
    }

    /// The metadata of the row groups written so far.
    pub fn flushed_row_groups(&self) -> &[RowGroupMetaData] {
        self.writer.framer.flushed_row_groups()
    }

    /// Estimated memory, in bytes, that the buffered rows take in the column
    /// encoders: their encoded pages and dictionaries, and bloom filters.
    ///
    /// In uncompressed columns, a page of at least 32 KiB of fixed-width
    /// `PLAIN` values without nulls, all from one input array that holds them
    /// as they are written, refers to the array instead of copying them: the
    /// writer keeps the array's buffer until the row group is written, and
    /// counts the page by its size as if copied. An array that covers less
    /// than half of its buffer is copied instead, so that a small slice does
    /// not keep a large buffer alive.
    pub fn memory_size(&self) -> usize {
        self.encoders.iter().map(ColumnEncoder::memory_size).sum()
    }

    /// Estimated encoded size, in bytes, of the buffered rows, which the
    /// next row group holds.
    pub fn in_progress_size(&self) -> usize {
        match self.buffered_rows {
            0 => 0,
            _ => self.estimated_row_group_size(),
        }
    }

    /// The number of buffered rows, which the next row group holds.
    pub fn in_progress_rows(&self) -> usize {
        self.buffered_rows
    }

    /// Bytes of the file written so far, including bytes not yet passed to
    /// the sink.
    pub fn bytes_written(&self) -> usize {
        self.writer.framer.bytes_written() as usize
    }

    /// Adds a key-value pair to the footer, after those of the
    /// [`WriterProperties`]. Ignored once the
    /// footer was written or an error left the file incomplete.
    pub fn append_key_value_metadata(&mut self, kv: KeyValue) {
        if self.state() == State::Open {
            self.writer.append_key_value_metadata(kv);
        }
    }

    /// The sink, which may not have received every written byte yet.
    pub fn inner(&self) -> &W {
        self.writer.framer.inner()
    }

    /// The sink. Writing to it directly corrupts the file; use
    /// [`Self::write_all`] instead.
    pub fn inner_mut(&mut self) -> &mut W {
        self.writer.framer.inner_mut()
    }

    /// Writes `buf` to the file after the row groups written so far, for
    /// data that Parquet readers skip, such as custom indexes.
    pub fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        self.check_usable().map_err(std::io::Error::from)?;
        let result = self.writer.framer.write_all(buf);
        self.fail_on_err(result).map_err(std::io::Error::from)
    }

    /// Passes the written bytes to the sink and flushes it. Buffered rows
    /// stay buffered; see [`Self::flush`].
    pub fn sync(&mut self) -> std::io::Result<()> {
        if self.state() == State::Failed {
            return Err(std::io::Error::other(
                "an earlier error left the file incomplete",
            ));
        }

        self.writer.framer.flush()
    }

    /// Encodes an Arrow record batch, closing row groups at the configured limits.
    pub fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        self.check_usable()?;
        if let Some(schema) = &self.arrow_schema {
            if schema.fields().len() != batch.num_columns() {
                return Err(ParquetError::InvalidInput(format!(
                    "Incompatible schema: writer has {} top-level fields but batch has {} columns",
                    schema.fields().len(),
                    batch.num_columns(),
                )));
            }
            for (field, column) in schema.fields().iter().zip(batch.columns()) {
                if !par1_arrow::leaf::types_compatible(field.data_type(), column.data_type()) {
                    return Err(par1_arrow::leaf::incompatible(field, column.data_type()));
                }
            }
        }
        let batch = self.input.batch(batch)?;
        self.write_ir(&batch)
    }

    /// Encodes `batch`, closing row groups when they reach
    /// [`WriterProperties::max_row_group_row_count`] rows or their estimated
    /// encoded size reaches [`WriterProperties::max_row_group_bytes`].
    pub fn write_ir(&mut self, batch: &IrBatch) -> Result<()> {
        self.check_usable()?;
        batch.validate_layout()?;
        self.check_schema(batch.schema())?;
        batch.columns().iter().try_for_each(verify_null_counts)?;
        let leaves = compute_leaves(&self.schema, batch)?;
        self.write_leaves(batch.row_count(), &leaves)
    }

    /// Encodes already computed leaves in schema order.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible leaves, inconsistent row counts,
    /// or errors in encoding or writing the leaves.
    pub fn write_leaves(&mut self, num_rows: usize, leaves: &[IrLeaf]) -> Result<()> {
        self.check_usable()?;
        if leaves.len() != self.encoders.len() || leaves.iter().any(|leaf| leaf.len() != num_rows) {
            return Err(ParquetError::InvalidInput(
                "Leaf count or row count does not match the writer".into(),
            ));
        }
        for (encoder, leaf) in self.encoders.iter_mut().zip(leaves) {
            encoder.check_ir(leaf)?;
        }
        let result = self.write_checked(num_rows, leaves);
        self.fail_on_err(result)
    }

    /// The state of the writer: that of the file, or [`State::Failed`]
    /// after an error of the encoders.
    fn state(&self) -> State {
        match (self.state, self.writer.framer.state()) {
            (State::Failed, _) | (_, State::Failed) => State::Failed,
            (state, _) => state,
        }
    }

    fn check_usable(&self) -> Result<()> {
        self.state().check_open()
    }

    /// Makes the state [`State::Failed`] if `result` is an error.
    fn fail_on_err<T>(&mut self, result: Result<T>) -> Result<T> {
        if result.is_err() {
            self.state = State::Failed;
        }
        result
    }

    fn check_schema(&self, schema: &Schema) -> Result<()> {
        if schema.len() != self.schema.len() {
            return Err(ParquetError::InvalidInput(format!(
                "Incompatible schema: writer has {} top-level fields but batch has {} columns",
                self.schema.len(),
                schema.len()
            )));
        }
        for (expected, actual) in self.schema.fields().iter().zip(schema.fields()) {
            if !types_compatible(expected.data_type(), actual.data_type()) {
                return Err(incompatible(expected, actual.data_type()));
            }
        }
        Ok(())
    }

    /// Writes leaves after validating all of them.
    fn write_checked(&mut self, num_rows: usize, leaves: &[IrLeaf]) -> Result<()> {
        let mut start = 0;
        while start < num_rows {
            let mut take = num_rows - start;

            if let Some(max) = self.max_row_group_row_count {
                take = take.min(max.saturating_sub(self.buffered_rows).max(1));
            }

            if let Some(max) = self.max_row_group_bytes {
                let bytes = self.estimated_row_group_size();

                match bytes.checked_div(self.buffered_rows) {
                    // No row size to extrapolate from yet: start with one row.
                    None => take = take.min(1),
                    Some(_) if bytes >= max => {
                        self.flush_row_group()?;
                        continue;
                    }
                    Some(avg) => {
                        if let Some(fit) = (max - bytes).checked_div(avg) {
                            if fit == 0 {
                                self.flush_row_group()?;
                                continue;
                            }
                            take = take.min(fit);
                        }
                    }
                }
            }

            self.write_rows(leaves, start, start + take)?;
            start += take;

            let full_rows = self
                .max_row_group_row_count
                .is_some_and(|max| self.buffered_rows >= max);

            let full_bytes = self
                .max_row_group_bytes
                .is_some_and(|max| self.estimated_row_group_size() >= max);

            if full_rows || full_bytes {
                self.flush_row_group()?;
            }
        }

        Ok(())
    }

    /// Writes the rows `start..end` of the `leaves` of a batch that passed
    /// [`Self::write_leaves`].
    fn write_rows(&mut self, leaves: &[IrLeaf], start: usize, end: usize) -> Result<()> {
        for (encoder, leaf) in self.encoders.iter_mut().zip(leaves) {
            encoder.write_range(leaf, start, end)?;
        }
        self.buffered_rows += end - start;
        Ok(())
    }

    fn estimated_row_group_size(&self) -> usize {
        self.encoders
            .iter()
            .map(ColumnEncoder::estimated_chunk_size)
            .sum()
    }

    /// Writes the buffered rows as a row group. Does nothing if no rows are
    /// buffered.
    pub fn flush(&mut self) -> Result<()> {
        self.check_usable()?;
        let result = self.flush_row_group();
        self.fail_on_err(result)
    }

    fn flush_row_group(&mut self) -> Result<()> {
        if self.buffered_rows == 0 {
            return Ok(());
        }

        self.writer.start_row_group()?;

        for encoder in &mut self.encoders {
            let mut chunk = encoder.finish_chunk()?;
            self.writer.append_chunk(&mut chunk)?;
            encoder.recycle(chunk);
        }

        self.writer.close_row_group()?;
        self.buffered_rows = 0;

        Ok(())
    }

    /// Writes the buffered rows and the file footer, and returns the file
    /// metadata.
    pub fn close(mut self) -> Result<ParquetMetaData> {
        self.finish()
    }

    /// [`Self::close`], without consuming the writer. Afterwards the writer
    /// is *Finished*, or *Failed* if this returns an error; see the states
    /// in the [type documentation](Self).
    pub fn finish(&mut self) -> Result<ParquetMetaData> {
        self.check_usable()?;
        let result = self
            .flush_row_group()
            .and_then(|()| self.writer.framer.finish());

        self.state = match result {
            Ok(_) => State::Finished,
            Err(_) => State::Failed,
        };

        result
    }

    /// Writes the buffered rows and the file footer, unless a successful
    /// [`Self::finish`] did, and returns the sink. Returns an error if an
    /// earlier error left the file incomplete.
    pub fn into_inner(mut self) -> Result<W> {
        match self.state() {
            State::Open => {
                self.finish()?;
            }
            State::Finished => {}
            State::Failed => {
                return Err(ParquetError::General(
                    "an earlier error left the file incomplete".to_string(),
                ));
            }
        }

        self.writer.framer.into_inner()
    }
}
