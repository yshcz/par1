//! Asynchronous Parquet writer ([`AsyncParquetWriter`]) and scoped row-group
//! guard ([`AsyncRowGroupWriter`]).

use std::fmt;
use std::sync::Arc;

use par1_format::errors::Result;
use par1_format::metadata::{FileMetadata, KeyValue, RowGroupMetadata};
use par1_format::schema::SchemaDescriptor;
use par1_ir::IrBatch;
use par1_ir::geospatial::ResolvedGeospatialType;
use par1_ir::schema::IrSchema;

use crate::column::{ColumnEncoder, EncodedChunk};
use crate::file::State;
use crate::io::AsyncWriteSink;
use crate::leaf::WriteLeaf;
use crate::options::WriteOptions;

use super::async_framer::AsyncFileFramer;
use super::{EncoderState, SplitDecision, WriteMetrics, resolve_file};

/// Asynchronous Parquet writer encoding native [`IrBatch`] values or
/// pre-encoded [`EncodedChunk`]s to any [`AsyncWriteSink`].
///
/// Runtime-agnostic counterpart to [`ParquetWriter`](crate::ParquetWriter),
/// supporting both sequential [`Self::write`] buffering (auto-splitting row
/// groups per [`WriteOptions`]) and column-parallel [`Self::column_encoders`]
/// assembly. Construction buffers the leading `PAR1` magic and performs no
/// I/O.
///
/// Call [`Self::finish`] or [`Self::finish_into_inner`] to flush remaining
/// rows, write the Parquet footer, and commit the sink. [`Self::flush`] drains
/// gathered bytes to the sink without closing the open row group; call
/// [`Self::flush_row_group`] to close one early or before switching from
/// buffered writes to pre-encoded chunks.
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
/// # Errors and cancellation
///
/// Input validation errors leave the writer open. A sink error or dropped I/O
/// future leaves the writer in a failed state; while the caller still owns the
/// writer, [`Self::abort`] discards staged remote output.
///
/// [`Self::finish`] and [`Self::finish_into_inner`] consume the writer and
/// attempt [`AsyncWriteSink::abort`] before returning an error. Dropping a
/// pending finalization future also drops the writer, preventing a subsequent
/// [`Self::abort`] call; constructing the writer over `&mut sink` preserves
/// access to the sink for explicit cleanup across cancellation.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use par1_ir::{IrBatch, IrBuf, IrColumn, IrField, IrSchema, IrType};
/// use par1_writer::AsyncParquetWriter;
///
/// async fn example() -> par1_writer::Result<()> {
///     let schema = Arc::new(IrSchema::new(vec![IrField::new("id", IrType::Int64, false)]));
///     let ids = IrBuf::from_vec(vec![1i64, 2, 3]);
///     let col = IrColumn::from_typed(&IrType::Int64, ids, 0, 3, None)?;
///     let batch = IrBatch::try_new(Arc::clone(&schema), vec![col], 3)?;
///
///     let mut writer = AsyncParquetWriter::try_new(Vec::new(), schema)?;
///     writer.write(&batch).await?;
///     let (metadata, bytes) = writer.finish_into_inner().await?;
///     assert_eq!(metadata.footer().properties().num_rows(), 3);
///     assert!(bytes.starts_with(b"PAR1"));
///     Ok(())
/// }
/// # let mut future = std::pin::pin!(example());
/// # let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
/// # match future.as_mut().poll(&mut cx) {
/// #     std::task::Poll::Ready(result) => result.unwrap(),
/// #     std::task::Poll::Pending => panic!("in-memory I/O should be ready"),
/// # }
/// ```
pub struct AsyncParquetWriter<W> {
    framer: AsyncFileFramer<W>,
    enc: EncoderState,
}

impl<W> fmt::Debug for AsyncParquetWriter<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncParquetWriter")
            .field("schema", &self.enc.schema)
            .field("buffered_rows", &self.enc.buffered_rows)
            .field("state", &self.state())
            .finish_non_exhaustive()
    }
}

impl<W> AsyncParquetWriter<W> {
    fn state(&self) -> State {
        self.framer.state()
    }

    fn check_usable(&self) -> Result<()> {
        self.framer.check_open()
    }

    fn fail_on_err<T>(&mut self, result: Result<T>) -> Result<T> {
        if result.is_err() {
            self.framer.mark_failed();
        }
        result
    }
}

impl<W: AsyncWriteSink> AsyncParquetWriter<W> {
    /// Creates an async writer for `schema` targeting `sink` with default
    /// [`WriteOptions`]. Performs no I/O.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI) for unsupported column types or options.
    pub fn try_new(sink: W, schema: Arc<IrSchema>) -> Result<Self> {
        Self::try_new_with(sink, schema, WriteOptions::default())
    }

    /// Creates an async writer for `schema` targeting `sink` configured by
    /// `options`. Performs no I/O.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid options, unsupported schemas or
    /// encodings, or a codec disabled at compile time.
    pub fn try_new_with(sink: W, schema: Arc<IrSchema>, options: WriteOptions) -> Result<Self> {
        let resolved = resolve_file(&schema, &options)?;
        let framer = AsyncFileFramer::with_geospatial(
            sink,
            resolved.parquet,
            resolved.framer_options,
            resolved.geospatial.clone(),
        );
        let enc = EncoderState::new(schema, options, resolved.geospatial);
        Ok(Self { framer, enc })
    }

    /// Creates one independent, `Send` [`ColumnEncoder`] per Parquet leaf
    /// column in schema order, for encoding columns or row groups on worker
    /// threads before calling [`Self::write_row_group`] or
    /// [`Self::begin_row_group`].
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

    /// Borrows the underlying sink (which may not have received gathered bytes
    /// yet; call [`Self::flush`] to drain them).
    pub fn inner(&self) -> &W {
        self.framer.inner()
    }

    /// Encodes `batch` sequentially, flushing completed row groups
    /// asynchronously whenever [`WriteOptions::max_row_group_rows`] or
    /// [`WriteOptions::max_row_group_bytes`] is reached.
    ///
    /// Validation errors leave the writer open and unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible or malformed input, failed encoding,
    /// or failed sink I/O.
    pub async fn write(&mut self, batch: &IrBatch) -> Result<()> {
        self.check_usable()?;
        let leaves = self.enc.validate_batch(batch)?;
        self.write_leaves(batch.num_rows(), &leaves).await
    }

    /// Encodes pre-computed leaf columns sequentially in schema order.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible leaves, mismatched row counts, failed
    /// encoding, or failed sink I/O.
    pub async fn write_leaves(&mut self, num_rows: usize, leaves: &[WriteLeaf]) -> Result<()> {
        self.check_usable()?;
        let observed = self
            .enc
            .prepare_leaves(self.framer.schema_descr(), num_rows, leaves)?;
        let result = self.write_checked(num_rows, leaves, &observed).await;
        self.fail_on_err(result)
    }

    /// Closes the currently buffered rows as a new row group and streams its
    /// column chunks to the sink. Does nothing if no rows are buffered.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer has failed or if encoding/writing fails.
    pub async fn flush_row_group(&mut self) -> Result<()> {
        self.check_usable()?;
        let result = self.flush_row_group_inner().await;
        self.fail_on_err(result)
    }

    /// Drains gathered bytes to the sink and calls [`AsyncWriteSink::flush`]
    /// without closing the in-progress row group or publishing the output.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer has failed or flushing the sink fails.
    pub async fn flush(&mut self) -> Result<()> {
        self.check_usable()?;
        self.framer.flush().await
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
    /// schema columns or row count, a chunk was already appended, or sink I/O
    /// fails.
    pub async fn write_row_group(&mut self, chunks: &mut [EncodedChunk]) -> Result<()> {
        self.check_usable()?;
        self.enc.check_no_buffered_rows()?;
        self.framer.check_row_group_chunks(chunks)?;
        let mut rg = self.begin_row_group()?;
        for chunk in chunks {
            rg.append(chunk).await?;
        }
        rg.finish().await
    }

    /// Opens a scoped [`AsyncRowGroupWriter`] for streaming pre-encoded column
    /// chunks one by one in schema order. Performs no I/O.
    ///
    /// The handle mutably borrows `self`, preventing a second row group or
    /// [`Self::finish`] from being started until
    /// [`AsyncRowGroupWriter::finish`] completes. If dropped before `finish`:
    /// - if zero chunks were appended and the writer is still open, the empty
    ///   row group is rolled back;
    /// - otherwise the writer transitions to *Failed*.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput) if sequential rows are buffered
    /// (call [`Self::flush_row_group`] first), or an error if the writer has
    /// failed or exceeded `i32::MAX` row groups.
    pub fn begin_row_group(&mut self) -> Result<AsyncRowGroupWriter<'_, W>> {
        self.check_usable()?;
        self.enc.check_no_buffered_rows()?;
        self.framer.start_row_group()?;
        Ok(AsyncRowGroupWriter {
            writer: self,
            finished: false,
        })
    }

    /// Flushes any buffered rows, writes trailing Bloom filters, Page Indexes,
    /// and the Parquet footer, commits the sink via [`AsyncWriteSink::complete`],
    /// and returns the file metadata.
    ///
    /// If finalizing fails, attempts a best-effort [`AsyncWriteSink::abort`]
    /// before returning the original error.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer has failed or if finalizing/committing
    /// fails.
    pub async fn finish(self) -> Result<FileMetadata> {
        self.finish_into_inner().await.map(|(metadata, _)| metadata)
    }

    /// Like [`Self::finish`], returning both the file metadata and the
    /// underlying sink (for example to read an object store `PutResult`).
    ///
    /// If finalizing fails, attempts a best-effort [`AsyncWriteSink::abort`]
    /// before returning the original error.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer has failed or if finalizing/committing
    /// fails.
    pub async fn finish_into_inner(mut self) -> Result<(FileMetadata, W)> {
        let result = match self.check_usable() {
            Ok(()) => match self.flush_row_group_inner().await {
                Ok(()) => {
                    self.enc.encoders = None;
                    self.framer.finish().await
                }
                Err(err) => Err(err),
            },
            Err(err) => Err(err),
        };
        match result {
            Ok(metadata) => Ok((metadata, self.framer.into_sink())),
            Err(err) => {
                self.enc.encoders = None;
                self.framer.fail_and_abort().await;
                Err(err)
            }
        }
    }

    /// Returns an error if the writer is no longer open (used by facades before
    /// shredding external inputs).
    #[doc(hidden)]
    pub fn check_open(&self) -> Result<()> {
        self.check_usable()
    }

    /// Aborts an incomplete write by calling [`AsyncWriteSink::abort`] and
    /// consumes the writer.
    ///
    /// Callable from both *Open* and *Failed* states (for instance after a
    /// failed or cancelled [`Self::write`]). Because [`Self::finish`] also
    /// consumes `self`, calling `abort` after a completed write is rejected at
    /// compile time.
    ///
    /// # Errors
    ///
    /// Returns an error if [`AsyncWriteSink::abort`] itself fails.
    pub async fn abort(self) -> Result<()> {
        self.framer.abort().await
    }

    async fn write_checked(
        &mut self,
        num_rows: usize,
        leaves: &[WriteLeaf],
        observed: &[(usize, ResolvedGeospatialType)],
    ) -> Result<()> {
        let mut start = 0;
        while start < num_rows {
            match self.enc.decide_split(num_rows - start) {
                SplitDecision::FlushFirst => self.flush_row_group_inner().await?,
                SplitDecision::Take(take) => {
                    self.enc.write_rows(leaves, start, start + take, observed)?;
                    start += take;
                    if self.enc.is_row_group_full() {
                        self.flush_row_group_inner().await?;
                    }
                }
            }
        }
        Ok(())
    }

    async fn flush_row_group_inner(&mut self) -> Result<()> {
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
            self.framer.append_chunk(&mut chunk).await?;
            encoder.recycle(chunk);
        }
        self.framer.close_row_group().await?;
        self.enc.buffered_rows = 0;
        Ok(())
    }
}

/// Scoped guard for streaming pre-encoded column chunks of one row group to an
/// [`AsyncParquetWriter`].
///
/// Created by [`AsyncParquetWriter::begin_row_group`]. Call [`Self::append`]
/// once per leaf column in schema order, then call [`Self::finish`]. Dropping
/// before `finish` rolls back an empty row group (if the writer is still open)
/// or marks the writer *Failed*.
pub struct AsyncRowGroupWriter<'a, W> {
    writer: &'a mut AsyncParquetWriter<W>,
    finished: bool,
}

impl<W> fmt::Debug for AsyncRowGroupWriter<'_, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncRowGroupWriter")
            .field(
                "columns_appended",
                &self.writer.framer.open_row_group_columns(),
            )
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl<W: AsyncWriteSink> AsyncRowGroupWriter<'_, W> {
    /// Streams `chunk` as the next column chunk of this row group.
    ///
    /// Validation errors (wrong column descriptor, mismatched row count, or a
    /// chunk already appended) leave both the row group and `chunk` unchanged.
    /// Hand `chunk` back via [`ColumnEncoder::recycle`] after appending.
    ///
    /// # Errors
    ///
    /// Returns an error if validation fails or writing to the sink fails.
    pub async fn append(&mut self, chunk: &mut EncodedChunk) -> Result<()> {
        self.writer.framer.append_chunk(chunk).await
    }

    /// Closes this row group, writes any `AfterRowGroup` Bloom filters, and
    /// drains gathered bytes to the sink.
    ///
    /// # Errors
    ///
    /// Returns an error if not all leaf columns were appended, the writer has
    /// failed, or sink I/O fails.
    pub async fn finish(mut self) -> Result<()> {
        let result = self.writer.framer.close_row_group().await;
        if result.is_ok() {
            self.finished = true;
        }
        result
    }
}

impl<W> Drop for AsyncRowGroupWriter<'_, W> {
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
