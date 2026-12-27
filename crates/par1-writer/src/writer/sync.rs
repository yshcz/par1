//! Synchronous Parquet writer ([`ParquetWriter`]) and scoped row-group guard
//! ([`RowGroupWriter`]).

use std::fmt;
use std::io::Write;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{FileMetadata, KeyValue, RowGroupMetadata};
use par1_format::schema::SchemaDescriptor;
use par1_ir::IrBatch;
use par1_ir::geospatial::ResolvedGeospatialType;
use par1_ir::schema::IrSchema;

use crate::column::{ColumnEncoder, EncodedChunk};
use crate::file::{FileFramer, State};
use crate::leaf::WriteLeaf;
use crate::options::WriteOptions;

use super::{
    EncoderState, SplitDecision, WriteMetrics, chunk_byte_len, chunk_close_and_len,
    pre_resolved_for, resolve_file,
};

/// Synchronous Parquet writer encoding native [`IrBatch`] values or
/// pre-encoded [`EncodedChunk`]s to any [`std::io::Write`] sink.
///
/// Call [`Self::finish`] or [`Self::finish_into_inner`] to flush remaining
/// rows and write the Parquet footer. Dropping a `ParquetWriter` without
/// finishing leaves an incomplete file.
///
/// # Writing modes and row-group buffering
///
/// - **Sequential ([`Self::write`], [`Self::write_leaves`]):** internal
///   [`ColumnEncoder`]s are allocated lazily on the first call, buffer rows
///   in memory, and split row groups automatically when
///   [`WriteOptions::max_row_group_rows`] or
///   [`WriteOptions::max_row_group_bytes`] is reached. [`Self::flush_row_group`]
///   closes the open row group early; [`Self::flush`] only drains already
///   encoded bytes to the sink without closing the open row group.
/// - **Column-parallel ([`Self::column_encoders`]):** creates independent
///   `Send` encoders to encode leaf columns on worker threads and commit the
///   resulting [`EncodedChunk`]s via [`Self::write_row_group`] or
///   [`Self::begin_row_group`]. When only pre-encoded chunks are written, no
///   internal encoder buffers are allocated. Call [`Self::flush_row_group`]
///   before switching from buffered sequential writes to pre-encoded chunks.
///
/// # Geospatial CRS metadata
///
/// Any `"projjson:<key>"` CRS reference on the writer schema or incoming
/// batches/leaves is resolved exclusively against this writer's initial file
/// metadata ([`WriteOptions::with_metadata`]), never against incoming
/// [`IrBatch`] schema metadata. The writer does not reproject coordinates;
/// callers combining data from multiple source files are responsible for
/// keeping shared `"projjson:<key>"` definitions consistent. Pre-encoded
/// [`EncodedChunk`]s preserve the resolved geospatial type established by their
/// encoder and are validated against the destination file when appended via
/// [`Self::write_row_group`] or [`Self::begin_row_group`].
///
/// # Error handling
///
/// Input validation errors (schema mismatches, bad row or leaf counts in
/// [`Self::write_leaves`], or appending chunks while rows are buffered) leave
/// the writer open. After a sink or encoding failure, the writer enters a
/// failed state: further writes return an error and emit no bytes.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
///
/// use par1_ir::{IrBatch, IrBuf, IrColumn, IrField, IrSchema, IrType};
/// use par1_writer::{ParquetWriter, WriteOptions};
///
/// # fn main() -> par1_writer::Result<()> {
/// let schema = Arc::new(IrSchema::new(vec![IrField::new("id", IrType::Int64, false)]));
/// let col = IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1i64, 2, 3]), 0, 3, None)?;
/// let batch = IrBatch::try_new(Arc::clone(&schema), vec![col], 3)?;
///
/// let options = WriteOptions::new().with_max_row_group_rows(Some(1024));
/// let mut writer = ParquetWriter::try_new_with(Vec::new(), schema, options)?;
/// writer.write(&batch)?;
/// let (metadata, bytes) = writer.finish_into_inner()?;
///
/// assert_eq!(metadata.num_rows(), 3);
/// assert!(bytes.starts_with(b"PAR1"));
/// # Ok(())
/// # }
/// ```
pub struct ParquetWriter<W> {
    framer: FileFramer<W>,
    enc: EncoderState,
}

impl<W> fmt::Debug for ParquetWriter<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParquetWriter")
            .field("schema", &self.enc.schema)
            .field("buffered_rows", &self.enc.buffered_rows)
            .field("state", &self.state())
            .finish_non_exhaustive()
    }
}

impl<W> ParquetWriter<W> {
    fn state(&self) -> State {
        self.framer.state()
    }

    fn check_usable(&self) -> Result<()> {
        self.state().check_open()
    }

    fn fail_on_err<T>(&mut self, result: Result<T>) -> Result<T> {
        if result.is_err() {
            self.framer.mark_failed();
        }
        result
    }
}

impl<W: Write> ParquetWriter<W> {
    /// Creates a writer for `schema` targeting `sink` with default
    /// [`WriteOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI) for unsupported column types or options,
    /// or an error if writing the leading `PAR1` magic fails.
    pub fn try_new(sink: W, schema: Arc<IrSchema>) -> Result<Self> {
        Self::try_new_with(sink, schema, WriteOptions::default())
    }

    /// Creates a writer for `schema` targeting `sink` configured by `options`.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid options, unsupported schemas or
    /// encodings, a disabled codec, or failure to initialize the file.
    pub fn try_new_with(sink: W, schema: Arc<IrSchema>, options: WriteOptions) -> Result<Self> {
        let resolved = resolve_file(&schema, &options)?;
        let framer = FileFramer::try_new_with_geospatial(
            sink,
            resolved.parquet,
            resolved.framer_options,
            resolved.geospatial.clone(),
        )?;
        let enc = EncoderState::new(schema, options, resolved.geospatial);
        Ok(Self { framer, enc })
    }

    /// Creates one independent, `Send` [`ColumnEncoder`] per Parquet leaf
    /// column in schema order, for encoding row groups or columns in parallel.
    ///
    /// Keep and reuse the returned encoders across row groups via
    /// [`ColumnEncoder::recycle`] to reuse page buffers and dictionary
    /// heuristics.
    ///
    /// # Errors
    ///
    /// Returns an error if a column type or option is unsupported.
    pub fn column_encoders(&self) -> Result<Vec<ColumnEncoder>> {
        self.enc.column_encoders(self.framer.schema_descr())
    }

    /// The input IR schema of this writer.
    pub fn schema(&self) -> &Arc<IrSchema> {
        &self.enc.schema
    }

    /// The resolved Parquet schema descriptor written into the footer.
    pub fn parquet_schema(&self) -> &Arc<SchemaDescriptor> {
        self.framer.schema_descr()
    }

    /// Metadata of completed row groups written so far.
    pub fn row_groups(&self) -> &[RowGroupMetadata] {
        self.framer.flushed_row_groups()
    }

    /// Snapshot of bytes framed, rows written, and buffered encoder memory.
    pub fn metrics(&self) -> WriteMetrics {
        self.enc.metrics(
            self.framer.bytes_written(),
            self.framer.flushed_row_groups(),
        )
    }

    /// Appends a key-value pair to the file footer after those in
    /// [`WriteOptions`]. Ignored if the writer has failed.
    ///
    /// Keys referenced by a geospatial `"projjson:<key>"` CRS are frozen at
    /// writer creation and must be provided via [`WriteOptions::with_metadata`];
    /// appending one here causes [`Self::finish`] to fail with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn append_metadata(&mut self, key: impl Into<String>, value: Option<String>) {
        if self.state() == State::Open {
            self.framer
                .append_key_value_metadata(KeyValue::new(key.into(), value));
        }
    }

    /// Whether the writer is still open and able to accept further writes or
    /// [`Self::finish`].
    ///
    /// Pre-write validation errors from [`Self::write`] or
    /// [`Self::write_leaves`] leave the writer open; encoding or sink I/O
    /// failures transition it to a failed state (`false`).
    pub fn is_open(&self) -> bool {
        self.state() == State::Open
    }

    /// Borrows the underlying sink (which may not have received gathered bytes
    /// yet; call [`Self::flush`] to drain them).
    pub fn inner(&self) -> &W {
        self.framer.inner()
    }

    /// Encodes `batch` sequentially, closing row groups whenever
    /// [`WriteOptions::max_row_group_rows`] or
    /// [`WriteOptions::max_row_group_bytes`] is reached.
    ///
    /// Validation errors leave the writer open and unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible or malformed input, failed encoding,
    /// or failed sink I/O.
    pub fn write(&mut self, batch: &IrBatch) -> Result<()> {
        self.check_usable()?;
        let leaves = self.enc.validate_batch(batch)?;
        self.write_leaves(batch.num_rows(), &leaves)
    }

    /// Encodes pre-computed leaf columns sequentially in schema order.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible leaves, mismatched row counts, failed
    /// encoding, or failed sink I/O.
    pub fn write_leaves(&mut self, num_rows: usize, leaves: &[WriteLeaf]) -> Result<()> {
        self.check_usable()?;
        let observed = self
            .enc
            .prepare_leaves(self.framer.schema_descr(), num_rows, leaves)?;
        let result = self.write_checked(num_rows, leaves, &observed);
        self.fail_on_err(result)
    }

    /// Closes the currently buffered rows as a new row group. Does nothing if
    /// no rows are buffered.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer has failed or if encoding/writing the row
    /// group fails.
    pub fn flush_row_group(&mut self) -> Result<()> {
        self.check_usable()?;
        let result = self.flush_row_group_inner();
        self.fail_on_err(result)
    }

    /// Drains gathered bytes to the sink and calls [`Write::flush`] without
    /// closing the in-progress row group.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer has failed or flushing the sink fails.
    pub fn flush(&mut self) -> Result<()> {
        self.check_usable()?;
        let result = self.framer.flush().map_err(ParquetError::from);
        self.fail_on_err(result)
    }

    /// Appends a complete row group of pre-encoded column chunks in schema
    /// order.
    ///
    /// Afterwards, pass each chunk back to [`ColumnEncoder::recycle`] to reuse
    /// its buffers. Returns
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// (leaving the writer open and unchanged) if sequential rows are still
    /// buffered; call [`Self::flush_row_group`] first.
    ///
    /// # Errors
    ///
    /// Returns an error if rows are buffered, `chunks` does not match the
    /// schema columns or row count, a chunk was already appended, or writing to
    /// the sink fails.
    pub fn write_row_group(&mut self, chunks: &mut [EncodedChunk]) -> Result<()> {
        self.check_usable()?;
        self.enc.check_no_buffered_rows()?;
        self.framer
            .check_row_group_closes(chunks.iter().map(chunk_close_and_len))?;
        let mut rg = self.begin_row_group()?;
        for chunk in chunks {
            rg.append(chunk)?;
        }
        rg.finish()
    }

    /// Opens a scoped [`RowGroupWriter`] for streaming pre-encoded column
    /// chunks one by one in schema order.
    ///
    /// The returned handle mutably borrows `self`, preventing a second row
    /// group or [`Self::finish`] from being started until
    /// [`RowGroupWriter::finish`] completes. If the handle is dropped before
    /// `finish`:
    /// - if zero chunks were appended, the empty row group is rolled back and
    ///   the writer remains open;
    /// - if one or more chunks were appended, the writer transitions to
    ///   *Failed*.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput) if sequential rows are buffered
    /// (call [`Self::flush_row_group`] first), or an error if the writer has
    /// failed or exceeded `i32::MAX` row groups.
    pub fn begin_row_group(&mut self) -> Result<RowGroupWriter<'_, W>> {
        self.check_usable()?;
        self.enc.check_no_buffered_rows()?;
        self.framer.start_row_group()?;
        Ok(RowGroupWriter {
            writer: self,
            finished: false,
        })
    }

    /// Flushes any buffered rows, writes trailing Bloom filters, Page Indexes,
    /// and the Parquet footer, flushes the sink, and returns the file metadata.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer has failed or if finalizing/flushing
    /// fails.
    pub fn finish(self) -> Result<FileMetadata> {
        self.finish_into_inner().map(|(metadata, _)| metadata)
    }

    /// Like [`Self::finish`], returning both the file metadata and the
    /// underlying sink.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer has failed or if finalizing/flushing
    /// fails.
    pub fn finish_into_inner(mut self) -> Result<(FileMetadata, W)> {
        self.check_usable()?;
        self.flush_row_group_inner()?;
        let metadata = self.framer.finish()?;
        Ok((metadata, self.framer.into_sink()))
    }

    /// Returns an error if the writer is no longer open (used by facades before
    /// shredding external inputs).
    #[doc(hidden)]
    pub fn check_open(&self) -> Result<()> {
        self.check_usable()
    }

    fn write_checked(
        &mut self,
        num_rows: usize,
        leaves: &[WriteLeaf],
        observed: &[(usize, ResolvedGeospatialType)],
    ) -> Result<()> {
        let mut start = 0;
        while start < num_rows {
            match self.enc.decide_split(num_rows - start) {
                SplitDecision::FlushFirst => self.flush_row_group_inner()?,
                SplitDecision::Take(take) if self.enc.can_stream_full_row_group(take) => {
                    self.write_full_row_group_streamed(leaves, start, start + take, observed)?;
                    start += take;
                }
                SplitDecision::Take(take) => {
                    self.enc.write_rows(leaves, start, start + take, observed)?;
                    start += take;
                    if self.enc.is_row_group_full() {
                        self.flush_row_group_inner()?;
                    }
                }
            }
        }
        Ok(())
    }

    fn write_full_row_group_streamed(
        &mut self,
        leaves: &[WriteLeaf],
        start: usize,
        end: usize,
        observed: &[(usize, ResolvedGeospatialType)],
    ) -> Result<()> {
        self.framer
            .start_row_group_with_rows((end - start) as u64)?;
        let encoders = self
            .enc
            .encoders
            .as_mut()
            .expect("prepare_leaves initializes encoders");
        let framer = &mut self.framer;
        for (idx, (encoder, leaf)) in encoders.iter_mut().zip(leaves).enumerate() {
            let pre_resolved = pre_resolved_for(observed, idx);
            let (streamed, mut chunk) = {
                let mut write = |buf: &[u8]| framer.write_chunk_bytes(buf);
                encoder.encode_chunk_streamed(leaf, start, end, pre_resolved, &mut write)?
            };
            append_streamed_chunk_sync(framer, streamed, &mut chunk)?;
            encoder.recycle(chunk);
        }
        framer.close_row_group()
    }

    fn flush_row_group_inner(&mut self) -> Result<()> {
        if self.enc.buffered_rows == 0 {
            return Ok(());
        }

        self.framer
            .start_row_group_with_rows(self.enc.buffered_rows as u64)?;
        let encoders = self
            .enc
            .encoders
            .as_mut()
            .expect("buffered_rows > 0 requires encoders");
        for encoder in encoders {
            let mut chunk = encoder.finish_chunk()?;
            append_chunk_sync(&mut self.framer, &mut chunk)?;
            encoder.recycle(chunk);
        }
        self.framer.close_row_group()?;
        self.enc.buffered_rows = 0;
        Ok(())
    }
}

fn append_chunk_sync<W: Write>(framer: &mut FileFramer<W>, chunk: &mut EncodedChunk) -> Result<()> {
    let len = chunk_byte_len(chunk)?;
    let close = chunk.close_result().expect("checked by chunk_byte_len");
    framer.check_chunk(len, close)?;
    let close = chunk.take_close()?;
    let slices: Vec<&[u8]> = chunk.slices().collect();
    let result = framer.append_chunk(&slices, close);
    if result.is_err() {
        framer.mark_failed();
    }
    result
}

fn append_streamed_chunk_sync<W: Write>(
    framer: &mut FileFramer<W>,
    streamed: u64,
    chunk: &mut EncodedChunk,
) -> Result<()> {
    let remaining_len = chunk_byte_len(chunk)?;
    let total_len = streamed
        .checked_add(remaining_len)
        .ok_or_else(|| ParquetError::general("column chunk length overflows u64"))?;
    let close = chunk.close_result().expect("checked by chunk_byte_len");
    let shift = framer.check_chunk(total_len, close)?;
    let close = chunk.take_close()?;
    let slices: Vec<&[u8]> = chunk.slices().collect();
    framer.finish_streamed_chunk(&slices, total_len, shift, close)
}

/// Scoped guard for appending the pre-encoded column chunks of one row group to
/// a [`ParquetWriter`].
///
/// Created by [`ParquetWriter::begin_row_group`]. Call [`Self::append`] once
/// per leaf column in schema order, then call [`Self::finish`]. Dropping before
/// `finish` rolls back an empty row group or marks the writer *Failed* if any
/// column chunk was already written.
pub struct RowGroupWriter<'a, W> {
    writer: &'a mut ParquetWriter<W>,
    finished: bool,
}

impl<W> fmt::Debug for RowGroupWriter<'_, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowGroupWriter")
            .field(
                "columns_appended",
                &self.writer.framer.open_row_group_columns(),
            )
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl<W: Write> RowGroupWriter<'_, W> {
    /// Writes `chunk` as the next column chunk of this row group.
    ///
    /// Validation errors (wrong column descriptor, mismatched row count, or a
    /// chunk already appended) leave both the row group and `chunk` unchanged.
    /// Hand `chunk` back via [`ColumnEncoder::recycle`] after appending.
    ///
    /// # Errors
    ///
    /// Returns an error if validation fails or writing to the sink fails.
    pub fn append(&mut self, chunk: &mut EncodedChunk) -> Result<()> {
        append_chunk_sync(&mut self.writer.framer, chunk)
    }

    /// Closes this row group, writing any `AfterRowGroup` Bloom filters and
    /// draining gathered bytes to the sink.
    ///
    /// # Errors
    ///
    /// Returns an error if not all leaf columns were appended, the writer has
    /// failed, or writing fails.
    pub fn finish(mut self) -> Result<()> {
        let result = self.writer.framer.close_row_group();
        if result.is_ok() {
            self.finished = true;
        }
        result
    }
}

impl<W> Drop for RowGroupWriter<'_, W> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        if self.writer.state() == State::Open && self.writer.framer.open_row_group_columns() == 0 {
            self.writer.framer.abort_empty_row_group();
        } else {
            self.writer.framer.mark_failed();
        }
    }
}
