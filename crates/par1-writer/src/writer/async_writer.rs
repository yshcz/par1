//! Asynchronous Parquet writer ([`AsyncParquetWriter`]) and scoped row-group
//! guard ([`AsyncRowGroupWriter`]).

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{KeyValue, PARQUET_MAGIC, ParquetMetaData, RowGroupMetaData};
use par1_format::schema::SchemaDescriptor;
use par1_ir::IrBatch;
use par1_ir::buffer::IrBuf;
use par1_ir::schema::IrSchema;

use crate::column::{ChunkSlice, ColumnEncoder, EncodedChunk};
use crate::file::{DIRECT_WRITE_MIN, FramerCore, GATHER_CAPACITY, State};
use crate::io::AsyncWriteSink;
use crate::leaf::WriteLeaf;
use crate::options::WriteOptions;

use super::{EncoderState, SplitDecision, WriteMetrics, chunk_byte_len, resolve_file};

/// Writes a Parquet file asynchronously to any [`AsyncWriteSink`].
///
/// Mirrors [`ParquetWriter`](crate::ParquetWriter) 1:1 while keeping encoding
/// and chunk framing decoupled from any async runtime:
///
/// - **Zero I/O at creation:** [`Self::try_new`] and [`Self::try_new_with`] are
///   non-async because the 4-byte leading `PAR1` magic sits in the internal
///   gather buffer until the first chunk flush or finish.
/// - **Streaming per-chunk I/O:** column chunks are flushed directly rather
///   than concatenating an entire row group into one contiguous `Vec<u8>`.
///   Referred uncompressed `PLAIN` pages backed by [`IrBuf`] are handed
///   to [`AsyncWriteSink::write`] as zero-copy [`Bytes`] while still letting
///   callers reuse chunk buffers via [`ColumnEncoder::recycle`].
/// - **Cancellation & failure safety:** dropping a pending async write, flush,
///   or finish future mid-flight marks the sink *Failed* so partial byte offsets
///   can never be committed as a valid Parquet file. Call [`Self::abort`] from
///   either *Open* or *Failed* state to discard staged remote state (such as a
///   multipart upload). A failing [`Self::finish`] or
///   [`Self::finish_into_inner`] performs a best-effort [`AsyncWriteSink::abort`]
///   before returning the original error.
pub struct AsyncParquetWriter<W> {
    sink: AsyncGather<W>,
    core: FramerCore,
    enc: EncoderState,
    scratch: Vec<u8>,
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
        if self.enc.failed || self.sink.failed {
            return State::Failed;
        }
        self.core.state()
    }

    fn check_usable(&self) -> Result<()> {
        self.state().check_open()
    }

    fn fail_on_err<T>(&mut self, result: Result<T>) -> Result<T> {
        if result.is_err() {
            self.enc.failed = true;
            self.core.set_failed();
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
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput) for invalid `options` or
    /// [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI) for unsupported column types or options.
    pub fn try_new_with(sink: W, schema: Arc<IrSchema>, options: WriteOptions) -> Result<Self> {
        let (parquet, framer_options) = resolve_file(&schema, &options)?;
        Ok(Self {
            sink: AsyncGather::new(sink),
            core: FramerCore::new(parquet, framer_options),
            enc: EncoderState::new(schema, options),
            scratch: Vec::new(),
        })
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
        self.enc.column_encoders(self.core.schema_descr())
    }

    /// The input IR schema of this writer.
    pub fn schema(&self) -> &Arc<IrSchema> {
        &self.enc.schema
    }

    /// The resolved Parquet schema descriptor written into the footer.
    pub fn parquet_schema(&self) -> &Arc<SchemaDescriptor> {
        self.core.schema_descr()
    }

    /// Metadata of completed row groups written so far.
    pub fn row_groups(&self) -> &[RowGroupMetaData] {
        self.core.flushed_row_groups()
    }

    /// Snapshot of bytes framed, rows written, and buffered encoder memory.
    pub fn metrics(&self) -> WriteMetrics {
        self.enc
            .metrics(self.core.bytes_written(), self.core.flushed_row_groups())
    }

    /// Appends a key-value pair to the file footer after those in
    /// [`WriteOptions`]. Ignored if the writer has failed.
    pub fn append_metadata(&mut self, key: impl Into<String>, value: Option<String>) {
        if self.state() == State::Open {
            self.core
                .append_key_value_metadata(KeyValue::new(key.into(), value));
        }
    }

    /// Borrows the underlying sink (which may not have received gathered bytes
    /// yet; call [`Self::flush`] to drain them).
    pub fn inner(&self) -> &W {
        &self.sink.inner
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
        self.enc
            .prepare_leaves(self.core.schema_descr(), num_rows, leaves)?;
        let result = self.write_checked(num_rows, leaves).await;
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
        let result = self.sink.flush().await;
        self.fail_on_err(result)
    }

    /// Appends a complete row group of pre-encoded column chunks in schema
    /// order.
    ///
    /// Afterwards, pass each chunk back to [`ColumnEncoder::recycle`] to reuse
    /// its buffers. Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput) (leaving the writer
    /// open and unchanged) if sequential rows are still buffered — call
    /// [`Self::flush_row_group`] first.
    ///
    /// # Errors
    ///
    /// Returns an error if rows are buffered, `chunks` does not match the
    /// schema columns or row count, a chunk was already appended, or sink I/O
    /// fails.
    pub async fn write_row_group(&mut self, chunks: &mut [EncodedChunk]) -> Result<()> {
        self.check_usable()?;
        self.enc.check_no_buffered_rows()?;
        let expected = self.core.schema_descr().num_columns();
        if chunks.len() != expected {
            return Err(ParquetError::general_fmt(format_args!(
                "Column length mismatch: {expected} != {}",
                chunks.len()
            )));
        }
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
        self.core.start_row_group()?;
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
    pub async fn finish(self) -> Result<ParquetMetaData> {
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
    pub async fn finish_into_inner(mut self) -> Result<(ParquetMetaData, W)> {
        match self.finish_inner().await {
            Ok(metadata) => Ok((metadata, self.sink.inner)),
            Err(err) => {
                self.enc.failed = true;
                self.core.fail_finish();
                // Best-effort remote cleanup; never hide the original error.
                drop(self.sink.abort().await);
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
    pub async fn abort(mut self) -> Result<()> {
        self.enc.failed = true;
        self.core.set_failed();
        self.sink.abort().await
    }

    async fn finish_inner(&mut self) -> Result<ParquetMetaData> {
        self.check_usable()?;
        self.flush_row_group_inner().await?;
        self.core.check_finish()?;

        let mut out = std::mem::take(&mut self.scratch);
        out.clear();
        let pending = match self.core.prepare_tail(&mut out) {
            Ok(pending) => pending,
            Err(err) => {
                self.scratch = out;
                return Err(err);
            }
        };
        let len = out.len() as u64;
        self.sink.write_owned(out).await?;
        self.core.advance_offset(len);
        self.sink.complete().await?;
        Ok(self.core.commit_finish(pending))
    }

    async fn write_checked(&mut self, num_rows: usize, leaves: &[WriteLeaf]) -> Result<()> {
        let mut start = 0;
        while start < num_rows {
            match self.enc.decide_split(num_rows - start) {
                SplitDecision::FlushFirst => self.flush_row_group_inner().await?,
                SplitDecision::Take(take) => {
                    self.enc.write_rows(leaves, start, start + take)?;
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

        self.core.start_row_group()?;
        let encoders = self
            .enc
            .encoders
            .as_mut()
            .expect("buffered_rows > 0 requires encoders");
        for encoder in encoders {
            let mut chunk = encoder.finish_chunk()?;
            append_chunk_async(&mut self.core, &mut self.sink, &mut chunk).await?;
            encoder.recycle(chunk);
        }
        close_row_group_async(&mut self.core, &mut self.sink, &mut self.scratch).await?;
        self.enc.buffered_rows = 0;
        Ok(())
    }
}

async fn append_chunk_async<W: AsyncWriteSink>(
    core: &mut FramerCore,
    sink: &mut AsyncGather<W>,
    chunk: &mut EncodedChunk,
) -> Result<()> {
    let len = chunk_byte_len(chunk)?;
    let close = chunk.close_result().expect("checked by chunk_byte_len");
    let shift = core.check_chunk(len, close)?;
    let close = chunk.take_close()?;
    let slices: Vec<ChunkSlice<'_>> = chunk.async_slices().collect();
    for slice in slices {
        match slice {
            ChunkSlice::Borrowed(buf) => sink.write_borrowed(buf).await?,
            ChunkSlice::Shared(buf) => sink.write_shared(buf).await?,
        }
    }
    core.record_chunk(len, shift, close)
}

async fn close_row_group_async<W: AsyncWriteSink>(
    core: &mut FramerCore,
    sink: &mut AsyncGather<W>,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    core.check_close_row_group()?;
    let mut out = std::mem::take(scratch);
    out.clear();
    if let Err(err) = core.close_row_group_into(&mut out) {
        *scratch = out;
        return Err(err);
    }
    if !out.is_empty() {
        let len = out.len() as u64;
        sink.write_owned(out).await?;
        core.advance_offset(len);
    } else {
        *scratch = out;
    }
    sink.drain().await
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
                &self.writer.core.open_row_group_columns(),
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
        self.writer.check_usable()?;
        let len = chunk_byte_len(chunk)?;
        let close = chunk.close_result().expect("checked by chunk_byte_len");
        let shift = self.writer.core.check_chunk(len, close)?;
        let close = chunk.take_close()?;
        let slices: Vec<ChunkSlice<'_>> = chunk.async_slices().collect();
        let result = async {
            for slice in slices {
                match slice {
                    ChunkSlice::Borrowed(buf) => self.writer.sink.write_borrowed(buf).await?,
                    ChunkSlice::Shared(buf) => self.writer.sink.write_shared(buf).await?,
                }
            }
            self.writer.core.record_chunk(len, shift, close)
        }
        .await;
        self.writer.fail_on_err(result)
    }

    /// Closes this row group, writes any `AfterRowGroup` Bloom filters, and
    /// drains gathered bytes to the sink.
    ///
    /// # Errors
    ///
    /// Returns an error if not all leaf columns were appended, the writer has
    /// failed, or sink I/O fails.
    pub async fn finish(mut self) -> Result<()> {
        self.writer.check_usable()?;
        self.writer.core.check_close_row_group()?;
        let result = close_row_group_async(
            &mut self.writer.core,
            &mut self.writer.sink,
            &mut self.writer.scratch,
        )
        .await;
        if result.is_ok() {
            self.finished = true;
        }
        self.writer.fail_on_err(result)
    }
}

impl<W> Drop for AsyncRowGroupWriter<'_, W> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        if self.writer.state() == State::Open && self.writer.core.open_row_group_columns() == 0 {
            self.writer.core.abort_empty_row_group();
        } else {
            self.writer.enc.failed = true;
            self.writer.core.set_failed();
        }
    }
}

/// Async counterpart of `FileFramer`'s short-write gather buffer.
///
/// Marks `failed = true` *before* every `.await` on the underlying sink and
/// clears it only when the future resolves to `Ok(())`, guaranteeing that both
/// errors and dropped/cancelled futures permanently poison subsequent writes
/// while still permitting [`Self::abort`].
struct AsyncGather<W> {
    inner: W,
    gathered: Vec<u8>,
    failed: bool,
}

impl<W: AsyncWriteSink> AsyncGather<W> {
    fn new(inner: W) -> Self {
        let mut gathered = Vec::with_capacity(GATHER_CAPACITY);
        gathered.extend_from_slice(PARQUET_MAGIC);
        Self {
            inner,
            gathered,
            failed: false,
        }
    }

    async fn write_borrowed(&mut self, buf: &[u8]) -> Result<()> {
        self.check()?;
        if buf.len() >= DIRECT_WRITE_MIN {
            self.drain().await?;
            return self.inner_write(Bytes::copy_from_slice(buf)).await;
        }
        self.push_short(buf).await
    }

    async fn write_shared(&mut self, buf: &IrBuf<u8>) -> Result<()> {
        self.check()?;
        if buf.len() >= DIRECT_WRITE_MIN {
            self.drain().await?;
            let bytes = buf
                .as_bytes_if_bytes()
                .unwrap_or_else(|| Bytes::from_owner(buf.clone()));
            return self.inner_write(bytes).await;
        }
        self.push_short(buf.bytes()).await
    }

    async fn write_owned(&mut self, buf: Vec<u8>) -> Result<()> {
        self.check()?;
        if buf.len() >= DIRECT_WRITE_MIN {
            self.drain().await?;
            return self.inner_write(Bytes::from(buf)).await;
        }
        self.push_short(&buf).await
    }

    async fn push_short(&mut self, buf: &[u8]) -> Result<()> {
        if self.gathered.len() + buf.len() > GATHER_CAPACITY {
            self.drain().await?;
        }
        if self.gathered.capacity() == 0 {
            self.gathered.reserve_exact(GATHER_CAPACITY);
        }
        self.gathered.extend_from_slice(buf);
        Ok(())
    }

    async fn drain(&mut self) -> Result<()> {
        if !self.gathered.is_empty() {
            // Independent allocation so an in-flight upload never pins a
            // larger reusable slab.
            let bytes = Bytes::from(std::mem::take(&mut self.gathered));
            self.inner_write(bytes).await?;
        }
        Ok(())
    }

    async fn flush(&mut self) -> Result<()> {
        self.check()?;
        self.drain().await?;
        self.failed = true;
        self.inner.flush().await?;
        self.failed = false;
        Ok(())
    }

    async fn complete(&mut self) -> Result<()> {
        self.check()?;
        self.drain().await?;
        self.failed = true;
        self.inner.complete().await?;
        self.failed = false;
        Ok(())
    }

    async fn abort(&mut self) -> Result<()> {
        self.gathered.clear();
        self.failed = true;
        self.inner.abort().await?;
        Ok(())
    }

    async fn inner_write(&mut self, bytes: Bytes) -> Result<()> {
        self.check()?;
        self.failed = true;
        self.inner.write(bytes).await?;
        self.failed = false;
        Ok(())
    }

    fn check(&self) -> Result<()> {
        if self.failed {
            return Err(ParquetError::general(
                "an earlier error left the file incomplete",
            ));
        }
        Ok(())
    }
}
