//! Write Arrow record batches or pre-encoded column chunks to Parquet.
//!
//! Use [`ParquetWriter`] with a [`std::io::Write`] sink or
//! [`AsyncParquetWriter`] with an [`AsyncWriteSink`]. Both accept
//! [`RecordBatch`] values directly through [`ArrayInput`]. For parallel
//! writes, split each array into leaves with [`LeafColumn::compute`] and
//! pass them to independent [`ColumnEncoder`] instances.
//!
//! With `ipc` enabled, the writer embeds the Arrow schema by default.
//! Call [`WriteOptions::with_embed_arrow_schema`] to change this setting.

mod input;
mod leaf;
pub mod options;

use std::fmt;
use std::io::Write;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{Field, Schema, SchemaRef};
use par1_writer::{WriteLeaf, shred_column_into};

use input::{incompatible, types_compatible};

pub use crate::schema::arrow_to_ir::{
    write_field_from_arrow as ir_field, write_schema_from_arrow as ir_schema,
    write_type_from_arrow as ir_data_type,
};
pub use input::ArrayInput;
pub use leaf::LeafColumn;
pub use options::{
    BloomFilterOptions, BloomFilterPosition, ColumnOptions, DataPageVersion,
    DeltaBinaryPackedOptions, StatisticsLevel, WriteOptions,
};
pub use par1_writer::file;
pub use par1_writer::io;
pub use par1_writer::{
    AsyncWriteSink, BrotliLevel, ColumnCloseResult, ColumnDescriptor, ColumnPath, Compression,
    CompressionCodec, DecodedFooter, EncodedChunk, Encoding, FileMetadata, FileProperties,
    GzipLevel, KeyValue, PageIndexSet, ParquetError, Result, RowGroupMetadata, SchemaDescriptor,
    SortingColumn, WriteFuture, WriteMetrics, ZstdLevel,
};

fn check_batch_schema(expected: &Schema, batch: &RecordBatch) -> Result<()> {
    if expected.fields().len() != batch.num_columns() {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Incompatible schema: writer has {} top-level fields but batch has {} columns",
            expected.fields().len(),
            batch.num_columns(),
        )));
    }
    for (field, column) in expected.fields().iter().zip(batch.columns()) {
        if !types_compatible(field.data_type(), column.data_type()) {
            return Err(incompatible(field, column.data_type()));
        }
    }
    Ok(())
}

fn shred_batch(
    expected_arrow: &Schema,
    expected_ir: &par1_ir::schema::IrSchema,
    batch: &RecordBatch,
    out: &mut Vec<WriteLeaf>,
) -> Result<()> {
    if !std::ptr::eq(expected_arrow, batch.schema_ref().as_ref()) {
        check_batch_schema(expected_arrow, batch)?;
    }
    out.clear();
    let rows = batch.num_rows();
    for (field, column) in expected_ir.fields().iter().zip(batch.columns()) {
        let data = column.to_data();
        if data.len() != rows {
            return Err(ParquetError::invalid_input(
                "Column length does not match batch row count",
            ));
        }
        shred_column_into(field, ArrayInput::new(&data), rows, out)?;
    }
    Ok(())
}

/// Writes Arrow [`RecordBatch`]es or pre-encoded [`EncodedChunk`]s
/// synchronously to any [`std::io::Write`] sink.
///
/// Supports two writing modes on the same writer:
///
/// - Sequential mode: call [`Self::write`] to shred and encode Arrow
///   [`RecordBatch`]es in order. Internal column encoders are allocated lazily
///   on the first call and split row groups automatically whenever
///   [`WriteOptions::max_row_group_rows`] or
///   [`WriteOptions::max_row_group_bytes`] is reached. Call
///   [`Self::flush_row_group`] to close buffered rows early.
/// - Parallel or pre-encoded mode: call [`Self::column_encoders`] to obtain
///   independent `Send` [`ColumnEncoder`]s, shred batches into [`LeafColumn`]s
///   via [`LeafColumn::compute`], encode columns across threads, and append
///   the resulting [`EncodedChunk`]s with [`Self::write_row_group`] or the
///   scoped [`Self::begin_row_group`] guard. When only pre-encoded chunks are
///   written, no internal encoder buffers are allocated.
///
/// Call [`Self::flush_row_group`] before switching from buffered rows to
/// pre-encoded chunks. [`Self::flush`] drains bytes and keeps the row group
/// open. [`Self::finish`] and [`Self::finish_into_inner`] consume the writer.
///
/// A schema mismatch or an attempt to append chunks while rows are buffered
/// leaves the writer open. After a sink or encoding failure, further writes
/// return an error and emit no bytes.
pub struct ParquetWriter<W> {
    inner: par1_writer::ParquetWriter<W>,
    schema: SchemaRef,
    leaves: Vec<WriteLeaf>,
}

impl<W> fmt::Debug for ParquetWriter<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

impl<W: Write> ParquetWriter<W> {
    /// Creates a writer for `schema` targeting `sink` with default
    /// [`WriteOptions`] (embedding the Arrow schema).
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported schemas or options, or failed I/O.
    pub fn try_new(sink: W, schema: SchemaRef) -> Result<Self> {
        Self::try_new_with(sink, schema, WriteOptions::default())
    }

    /// Creates a writer for `schema` targeting `sink` configured by `options`.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid options, unsupported schemas, or failed
    /// I/O.
    pub fn try_new_with(sink: W, schema: SchemaRef, options: WriteOptions) -> Result<Self> {
        let ir = ir_schema(&schema)?;
        let native_options = options.into_native_for_schema(&schema, &ir)?;
        let inner = par1_writer::ParquetWriter::try_new_with(sink, Arc::new(ir), native_options)?;
        Ok(Self {
            inner,
            schema,
            leaves: Vec::new(),
        })
    }

    /// Creates one independent, `Send` [`ColumnEncoder`] per Parquet leaf
    /// column in schema order.
    ///
    /// # Errors
    ///
    /// Returns an error if a column type or option is unsupported.
    pub fn column_encoders(&self) -> Result<Vec<ColumnEncoder>> {
        Ok(self
            .inner
            .column_encoders()?
            .into_iter()
            .map(ColumnEncoder::from_ir)
            .collect())
    }

    /// The input Arrow schema of this writer.
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// The resolved Parquet schema descriptor written into the footer.
    pub fn parquet_schema(&self) -> &Arc<SchemaDescriptor> {
        self.inner.parquet_schema()
    }

    /// Metadata of completed row groups written so far.
    pub fn row_groups(&self) -> &[RowGroupMetadata] {
        self.inner.row_groups()
    }

    /// Snapshot of bytes framed, rows written, and buffered encoder memory.
    pub fn metrics(&self) -> WriteMetrics {
        self.inner.metrics()
    }

    /// Appends a key-value pair to the file footer unless the writer has
    /// failed.
    pub fn append_metadata(&mut self, key: impl Into<String>, value: Option<String>) {
        self.inner.append_metadata(key, value);
    }

    /// Borrows the underlying sink.
    pub fn inner(&self) -> &W {
        self.inner.inner()
    }

    /// Encodes `batch`, closing row groups when configured limits are reached.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible input, failed encoding, or failed I/O.
    pub fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        self.inner.check_open()?;
        let shred = shred_batch(&self.schema, self.inner.schema(), batch, &mut self.leaves);
        let result = shred.and_then(|()| self.inner.write_leaves(batch.num_rows(), &self.leaves));
        self.leaves.clear();
        result
    }

    /// Closes currently buffered rows as a row group, if any.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer failed or writing the row group fails.
    pub fn flush_row_group(&mut self) -> Result<()> {
        self.inner.flush_row_group()
    }

    /// Drains gathered bytes to the sink and calls [`Write::flush`] without
    /// closing buffered rows.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer failed or flushing the sink fails.
    pub fn flush(&mut self) -> Result<()> {
        self.inner.flush()
    }

    /// Appends a complete row group of pre-encoded column chunks in schema
    /// order.
    ///
    /// # Errors
    ///
    /// Returns an error if sequential rows are buffered, `chunks` is invalid,
    /// or writing fails.
    pub fn write_row_group(&mut self, chunks: &mut [EncodedChunk]) -> Result<()> {
        self.inner.write_row_group(chunks)
    }

    /// Opens a scoped [`RowGroupWriter`] for streaming pre-encoded column
    /// chunks one by one in schema order.
    ///
    /// # Errors
    ///
    /// Returns an error if sequential rows are buffered or the writer failed.
    pub fn begin_row_group(&mut self) -> Result<RowGroupWriter<'_, W>> {
        self.inner.begin_row_group().map(RowGroupWriter)
    }

    /// Finishes the file, flushes the sink, and returns its metadata.
    ///
    /// # Errors
    ///
    /// Returns an error for a failed writer or failed encoding or I/O.
    pub fn finish(self) -> Result<FileMetadata> {
        self.inner.finish()
    }

    /// Finishes the file, flushes the sink, and returns both its metadata and
    /// the sink.
    ///
    /// # Errors
    ///
    /// Returns an error for a failed writer or failed encoding or I/O.
    pub fn finish_into_inner(self) -> Result<(FileMetadata, W)> {
        self.inner.finish_into_inner()
    }
}

/// Scoped guard for appending the pre-encoded column chunks of one row group to
/// an Arrow [`ParquetWriter`].
///
/// Created by [`ParquetWriter::begin_row_group`]. Mutably borrows the writer
/// until finished; call [`Self::append`] once per leaf column in schema order
/// and then call [`Self::finish`]. Dropping before `finish` rolls back an
/// empty row group (leaving the writer open) if zero chunks were appended, or
/// marks the writer failed if any chunk was already written.
#[derive(Debug)]
pub struct RowGroupWriter<'a, W>(par1_writer::RowGroupWriter<'a, W>);

impl<W: Write> RowGroupWriter<'_, W> {
    /// Writes `chunk` as the next column chunk of this row group.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid chunk or failed I/O.
    pub fn append(&mut self, chunk: &mut EncodedChunk) -> Result<()> {
        self.0.append(chunk)
    }

    /// Closes this completed row group.
    ///
    /// # Errors
    ///
    /// Returns an error for an incomplete row group or failed I/O.
    pub fn finish(self) -> Result<()> {
        self.0.finish()
    }
}

/// Writes Arrow [`RecordBatch`]es or pre-encoded [`EncodedChunk`]s
/// asynchronously to any [`AsyncWriteSink`].
///
/// Use [`Self::write`] for sequential batches. For parallel encoding, call
/// [`Self::column_encoders`] and assemble the chunks with [`Self::write_row_group`]
/// or [`Self::begin_row_group`].
///
/// Construction buffers the leading `PAR1` magic and performs no I/O.
/// The writer streams column chunks to the sink, gathering small writes
/// into a buffer. Large shared `PLAIN` buffers can pass directly to
/// [`AsyncWriteSink::write`] as [`Bytes`](bytes::Bytes).
///
/// # Errors and cancellation
///
/// A sink error or cancellation during sink I/O leaves the writer in a
/// failed state. If you still own the writer after a failed or cancelled
/// write or flush, call [`Self::abort`] to discard staged output.
///
/// [`Self::finish`] and [`Self::finish_into_inner`] consume the writer.
/// Both attempt [`AsyncWriteSink::abort`] before returning an error.
/// Await finalization to completion. Dropping its future also drops the
/// writer, so you cannot call [`Self::abort`] afterwards. If you need to
/// retain access to the sink across cancellation, pass `&mut sink` to
/// the constructor.
pub struct AsyncParquetWriter<W> {
    inner: par1_writer::AsyncParquetWriter<W>,
    schema: SchemaRef,
    leaves: Vec<WriteLeaf>,
}

impl<W> fmt::Debug for AsyncParquetWriter<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

impl<W: AsyncWriteSink> AsyncParquetWriter<W> {
    /// Creates an async writer for `schema` targeting `sink` with default
    /// [`WriteOptions`] (embedding the Arrow schema). Performs no I/O.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported schemas or options.
    pub fn try_new(sink: W, schema: SchemaRef) -> Result<Self> {
        Self::try_new_with(sink, schema, WriteOptions::default())
    }

    /// Creates an async writer for `schema` targeting `sink` configured by
    /// `options`. Performs no I/O.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid options or unsupported schemas.
    pub fn try_new_with(sink: W, schema: SchemaRef, options: WriteOptions) -> Result<Self> {
        let ir = ir_schema(&schema)?;
        let native_options = options.into_native_for_schema(&schema, &ir)?;
        let inner =
            par1_writer::AsyncParquetWriter::try_new_with(sink, Arc::new(ir), native_options)?;
        Ok(Self {
            inner,
            schema,
            leaves: Vec::new(),
        })
    }

    /// Creates one independent, `Send` [`ColumnEncoder`] per Parquet leaf
    /// column in schema order.
    ///
    /// # Errors
    ///
    /// Returns an error if a column type or option is unsupported.
    pub fn column_encoders(&self) -> Result<Vec<ColumnEncoder>> {
        Ok(self
            .inner
            .column_encoders()?
            .into_iter()
            .map(ColumnEncoder::from_ir)
            .collect())
    }

    /// The input Arrow schema of this writer.
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// The resolved Parquet schema descriptor written into the footer.
    pub fn parquet_schema(&self) -> &Arc<SchemaDescriptor> {
        self.inner.parquet_schema()
    }

    /// Metadata of completed row groups written so far.
    pub fn row_groups(&self) -> &[RowGroupMetadata] {
        self.inner.row_groups()
    }

    /// Snapshot of bytes framed, rows written, and buffered encoder memory.
    pub fn metrics(&self) -> WriteMetrics {
        self.inner.metrics()
    }

    /// Appends a key-value pair to the file footer unless the writer has
    /// failed.
    pub fn append_metadata(&mut self, key: impl Into<String>, value: Option<String>) {
        self.inner.append_metadata(key, value);
    }

    /// Borrows the underlying sink.
    pub fn inner(&self) -> &W {
        self.inner.inner()
    }

    /// Encodes `batch`, flushing completed row groups asynchronously when
    /// configured limits are reached.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible input, failed encoding, or failed I/O.
    pub async fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        self.inner.check_open()?;
        let mut leaves = std::mem::take(&mut self.leaves);
        let shred = shred_batch(&self.schema, self.inner.schema(), batch, &mut leaves);
        let result = match shred {
            Ok(()) => self.inner.write_leaves(batch.num_rows(), &leaves).await,
            Err(err) => Err(err),
        };
        leaves.clear();
        self.leaves = leaves;
        result
    }

    /// Closes currently buffered rows as a row group and streams its chunks to
    /// the sink.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer failed or writing the row group fails.
    pub async fn flush_row_group(&mut self) -> Result<()> {
        self.inner.flush_row_group().await
    }

    /// Drains gathered bytes to the sink and calls [`AsyncWriteSink::flush`]
    /// without closing buffered rows or committing the output.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer failed or flushing the sink fails.
    pub async fn flush(&mut self) -> Result<()> {
        self.inner.flush().await
    }

    /// Appends a complete row group of pre-encoded column chunks in schema
    /// order.
    ///
    /// # Errors
    ///
    /// Returns an error if sequential rows are buffered, `chunks` is invalid,
    /// or writing fails.
    pub async fn write_row_group(&mut self, chunks: &mut [EncodedChunk]) -> Result<()> {
        self.inner.write_row_group(chunks).await
    }

    /// Opens a scoped [`AsyncRowGroupWriter`] for streaming pre-encoded column
    /// chunks one by one in schema order. Performs no I/O.
    ///
    /// # Errors
    ///
    /// Returns an error if sequential rows are buffered or the writer failed.
    pub fn begin_row_group(&mut self) -> Result<AsyncRowGroupWriter<'_, W>> {
        self.inner.begin_row_group().map(AsyncRowGroupWriter)
    }

    /// Finishes the file, commits the sink via [`AsyncWriteSink::complete`],
    /// and returns its metadata. Performs best-effort [`AsyncWriteSink::abort`]
    /// on failure before returning the original error.
    ///
    /// # Errors
    ///
    /// Returns an error for a failed writer or failed encoding or I/O.
    pub async fn finish(self) -> Result<FileMetadata> {
        self.inner.finish().await
    }

    /// Finishes the file, commits the sink, and returns both its metadata and
    /// the sink. Performs best-effort [`AsyncWriteSink::abort`] on failure
    /// before returning the original error.
    ///
    /// # Errors
    ///
    /// Returns an error for a failed writer or failed encoding or I/O.
    pub async fn finish_into_inner(self) -> Result<(FileMetadata, W)> {
        self.inner.finish_into_inner().await
    }

    /// Aborts an incomplete write by calling [`AsyncWriteSink::abort`].
    /// Callable from both *Open* and *Failed* states.
    ///
    /// # Errors
    ///
    /// Returns an error if [`AsyncWriteSink::abort`] fails.
    pub async fn abort(self) -> Result<()> {
        self.inner.abort().await
    }
}

/// Scoped guard for streaming the pre-encoded column chunks of one row group to
/// an Arrow [`AsyncParquetWriter`].
///
/// Created by [`AsyncParquetWriter::begin_row_group`]. Call [`Self::append`]
/// once per leaf column in schema order, then call [`Self::finish`]. Dropping
/// before `finish` rolls back an empty row group if the writer is still open
/// and zero chunks were appended; otherwise it marks the writer failed.
#[derive(Debug)]
pub struct AsyncRowGroupWriter<'a, W>(par1_writer::AsyncRowGroupWriter<'a, W>);

impl<W: AsyncWriteSink> AsyncRowGroupWriter<'_, W> {
    /// Streams `chunk` as the next column chunk of this row group.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid chunk or failed I/O.
    pub async fn append(&mut self, chunk: &mut EncodedChunk) -> Result<()> {
        self.0.append(chunk).await
    }

    /// Closes this completed row group.
    ///
    /// # Errors
    ///
    /// Returns an error for an incomplete row group or failed I/O.
    pub async fn finish(self) -> Result<()> {
        self.0.finish().await
    }
}

/// Encodes [`LeafColumn`] values for one Parquet leaf column into
/// [`EncodedChunk`]s, one chunk per row group.
///
/// `ColumnEncoder` is `Send`, allowing each leaf column of a row group to be
/// encoded on its own worker thread before appending chunks in schema order
/// via [`ParquetWriter::write_row_group`] or [`RowGroupWriter::append`] (and
/// their async counterparts on [`AsyncParquetWriter`]).
///
/// Reuse each encoder across row groups: [`Self::finish_chunk`] resets
/// per-row-group state (including dictionary decisions) while retaining
/// internal buffers, and passing each appended chunk back to [`Self::recycle`]
/// reuses its page and dictionary allocations. Input validation errors
/// (including deferred required-null errors carried on a [`LeafColumn`]) leave
/// the encoder usable; any other encoding failure poisons the encoder so
/// subsequent calls to [`Self::write`] or [`Self::finish_chunk`] return an
/// error.
#[derive(Debug)]
pub struct ColumnEncoder {
    inner: par1_writer::ColumnEncoder,
}

impl ColumnEncoder {
    fn from_ir(inner: par1_writer::ColumnEncoder) -> Self {
        Self { inner }
    }

    /// Creates an encoder for an Arrow leaf field, given its Parquet column.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid options or an unsupported type or option.
    pub fn try_new(
        field: &Field,
        descr: Arc<ColumnDescriptor>,
        options: &WriteOptions,
    ) -> Result<Self> {
        par1_writer::ColumnEncoder::try_new(&ir_field(field)?, descr, &options.native)
            .map(Self::from_ir)
    }

    /// Makes encoders for the leaves of `schema` in Parquet column order.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid options or an incompatible/unsupported
    /// schema.
    pub fn try_new_for_schema(
        schema: &Schema,
        parquet: &SchemaDescriptor,
        options: &WriteOptions,
    ) -> Result<Vec<Self>> {
        Ok(par1_writer::ColumnEncoder::try_new_for_schema(
            &ir_schema(schema)?,
            parquet,
            &options.native,
        )?
        .into_iter()
        .map(Self::from_ir)
        .collect())
    }

    /// Returns the Parquet column descriptor.
    pub fn column_descr(&self) -> &Arc<ColumnDescriptor> {
        self.inner.column_descr()
    }

    /// Writes the rows of an Arrow leaf.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible input, invalid levels or a failed
    /// encoder, or if the chunk cannot be encoded.
    pub fn write(&mut self, leaf: &LeafColumn) -> Result<()> {
        match &leaf.state {
            leaf::LeafState::Ready(inner) => self.inner.write(inner),
            leaf::LeafState::Error { message, .. } => {
                self.inner.check_open()?;
                Err(ParquetError::invalid_input_fmt(format_args!(
                    "{message} (column '{}')",
                    self.inner.column_descr().path()
                )))
            }
        }
    }

    /// Estimates the encoded size including the currently buffered page.
    pub fn estimated_chunk_size(&self) -> usize {
        self.inner.estimated_chunk_size()
    }

    /// Finishes the chunk and resets the encoder for the next row group.
    ///
    /// # Errors
    ///
    /// Returns an error if the encoder is failed or cannot finish the chunk.
    pub fn finish_chunk(&mut self) -> Result<EncodedChunk> {
        self.inner.finish_chunk()
    }

    /// Recycles buffers from a consumed chunk.
    pub fn recycle(&mut self, chunk: EncodedChunk) {
        self.inner.recycle(chunk);
    }
}

const _: () = {
    const fn assert_send<T: Send>() {}
    const fn assert_clone<T: Clone>() {}

    assert_send::<ColumnEncoder>();
    assert_send::<ParquetWriter<Vec<u8>>>();
    assert_send::<AsyncParquetWriter<Vec<u8>>>();
    assert_send::<AsyncParquetWriter<Box<dyn AsyncWriteSink>>>();
    assert_clone::<WriteOptions>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::arrow_to_parquet_schema;
    use crate::schema::depth::MAX_TYPE_DEPTH;
    use arrow_array::Int64Array;
    use arrow_schema::DataType;

    fn block_ready<F: std::future::Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(out) => out,
            std::task::Poll::Pending => panic!("unexpected Pending"),
        }
    }

    #[test]
    fn writer_constructors_reject_over_depth_schemas() {
        let mut ty = DataType::Int32;
        for _ in 0..MAX_TYPE_DEPTH {
            ty = DataType::List(Arc::new(Field::new("item", ty, false)));
        }
        let schema = Arc::new(Schema::new(vec![Field::new("a", ty, false)]));
        let shallow = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
        let descr = arrow_to_parquet_schema(&shallow, false, None).unwrap();
        let options = WriteOptions::default();
        let explicit = || WriteOptions::new().with_parquet_schema(descr.clone());
        let mut sink = Vec::new();
        for error in [
            ParquetWriter::try_new(&mut sink, Arc::clone(&schema)).unwrap_err(),
            ParquetWriter::try_new_with(&mut sink, Arc::clone(&schema), explicit()).unwrap_err(),
            AsyncParquetWriter::try_new(&mut sink, Arc::clone(&schema)).unwrap_err(),
            AsyncParquetWriter::try_new_with(&mut sink, Arc::clone(&schema), explicit())
                .unwrap_err(),
            ColumnEncoder::try_new(schema.field(0), Arc::clone(descr.column(0)), &options)
                .unwrap_err(),
            ColumnEncoder::try_new_for_schema(&schema, &descr, &options).unwrap_err(),
        ] {
            assert!(
                matches!(
                    error.kind(),
                    par1_format::errors::ParquetErrorKind::InvalidInput(_)
                ),
                "{error}"
            );
            assert!(error.to_string().contains("nested deeper"), "{error}");
        }
        assert!(sink.is_empty());
    }

    #[test]
    fn arrow_sync_and_async_writers_match_and_honor_embed_arrow_schema() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![10, 20, 30]))],
        )
        .unwrap();

        for embed in [true, false] {
            let opts = WriteOptions::new().with_embed_arrow_schema(embed);
            let mut sync_w =
                ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts.clone()).unwrap();
            sync_w.write(&batch).unwrap();
            let (sync_meta, sync_bytes) = sync_w.finish_into_inner().unwrap();

            let mut async_w =
                AsyncParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();
            block_ready(async_w.write(&batch)).unwrap();
            let (async_meta, async_bytes) = block_ready(async_w.finish_into_inner()).unwrap();

            assert_eq!(sync_bytes, async_bytes);
            assert_eq!(sync_meta.num_rows(), 3);
            assert_eq!(async_meta.properties().version(), 1);
            let has_arrow_key = async_meta
                .properties()
                .key_value_metadata()
                .unwrap_or_default()
                .iter()
                .any(|kv| kv.key() == crate::schema::ARROW_SCHEMA_META_KEY);
            assert_eq!(has_arrow_key, embed);
        }
    }
}
