//! Write `arrow-rs` `RecordBatch` values or pre-encoded column chunks to
//! Parquet.
//!
//! This module mirrors `par1`'s native writer API and shreds Arrow arrays
//! directly without copying backing buffers. With the `ipc` feature enabled,
//! the Arrow schema is embedded in footer metadata under `ARROW:schema` by
//! default so Arrow-specific types and metadata round-trip cleanly on read
//! ([`WriteOptions::with_embed_arrow_schema`] toggles this behavior).
//!
//! # API overview
//!
//! | Entry point | Role |
//! |---|---|
//! | [`ParquetWriter`] | Synchronous writer to any [`std::io::Write`] sink |
//! | [`AsyncParquetWriter`] | Runtime-agnostic async writer to any [`AsyncWriteSink`] (such as `par1-object-store`) |
//! | [`WriteOptions`] / [`ColumnOptions`] | Compression, encoding, data page version, row-group limits, statistics, geospatial statistics accumulators, page indexes, and Bloom filters |
//! | [`ColumnEncoder`] / [`LeafColumn`] | Column-parallel encoding across worker threads into [`EncodedChunk`]s |
//! | [`RowGroupWriter`] / [`AsyncRowGroupWriter`] | Scoped row-group assembly from pre-encoded [`EncodedChunk`]s |
//!
//! # Writing modes
//!
//! - **Sequential:** pass [`RecordBatch`] values to [`ParquetWriter::write`]
//!   (or [`AsyncParquetWriter::write`]). Row groups split automatically at the
//!   configured row or byte limits; call `flush_row_group` to close one early,
//!   and call `finish` or `finish_into_inner` to write the footer.
//! - **Column-parallel:** obtain one independent [`ColumnEncoder`] per leaf
//!   column via `column_encoders`, shred arrays with [`LeafColumn::compute`],
//!   encode chunks across threads, and append them with `write_row_group` or
//!   `begin_row_group`. See the [crate-level parallel encoding
//!   example](crate#encoding-columns-in-parallel).
//!
//! # Examples
//!
//! ## Sequential write
//!
//! ```
//! # #[cfg(feature = "writer")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//!
//! use arrow_array::{Int64Array, RecordBatch, StringArray};
//! use arrow_schema::{DataType, Field, Schema};
//! use par1_arrow::writer::{ParquetWriter, WriteOptions};
//!
//! let schema = Arc::new(Schema::new(vec![
//!     Field::new("id", DataType::Int64, false),
//!     Field::new("name", DataType::Utf8, true),
//! ]));
//! let batch = RecordBatch::try_new(
//!     Arc::clone(&schema),
//!     vec![
//!         Arc::new(Int64Array::from(vec![1, 2, 3])),
//!         Arc::new(StringArray::from(vec![Some("alice"), None, Some("carol")])),
//!     ],
//! )?;
//!
//! let options = WriteOptions::new().with_max_row_group_rows(Some(1024));
//! let mut out = Vec::new();
//! let mut writer = ParquetWriter::try_new_with(&mut out, schema, options)?;
//! writer.write(&batch)?;
//! let metadata = writer.finish()?;
//!
//! assert_eq!(metadata.num_rows(), 3);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "writer"))]
//! # fn main() {}
//! ```
//!
//! ## Asynchronous write
//!
//! ```no_run
//! # #[cfg(feature = "writer")]
//! # {
//! use arrow_array::RecordBatch;
//! use par1_arrow::writer::{AsyncParquetWriter, AsyncWriteSink, Result};
//!
//! async fn write_batches(sink: impl AsyncWriteSink, batches: &[RecordBatch]) -> Result<()> {
//!     let Some(first) = batches.first() else {
//!         return Ok(());
//!     };
//!     let mut writer = AsyncParquetWriter::try_new(sink, first.schema())?;
//!     for batch in batches {
//!         writer.write(batch).await?;
//!     }
//!     writer.finish().await?;
//!     Ok(())
//! }
//! # }
//! ```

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
pub use par1_writer::geospatial;
pub use par1_writer::io;
pub use par1_writer::{
    AsyncWriteSink, BoundingBox, BrotliLevel, ColumnCloseResult, ColumnDescriptor, ColumnPath,
    Compression, CompressionCodec, DecodedFooter, EncodedChunk, Encoding, FileMetadata,
    FileProperties, GeoStatsAccumulator, GeospatialStatistics, GzipLevel, KeyValue, PageIndexSet,
    ParquetError, Result, RowGroupMetadata, SchemaDescriptor, SortingColumn, WriteFuture,
    WriteMetrics, ZstdLevel,
};

fn check_batch_schema(expected: &Schema, batch: &RecordBatch) -> Result<()> {
    if expected.fields().len() != batch.num_columns() {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Incompatible schema: writer has {} top-level fields but batch has {} columns",
            expected.fields().len(),
            batch.num_columns(),
        )));
    }
    for ((field, batch_field), column) in expected
        .fields()
        .iter()
        .zip(batch.schema_ref().fields())
        .zip(batch.columns())
    {
        if !types_compatible(field.data_type(), column.data_type()) {
            return Err(incompatible(field, column.data_type()));
        }
        input::check_field_extensions(batch_field)?;
    }
    Ok(())
}

fn shred_batch(
    expected_arrow: &Schema,
    expected_ir: &par1_ir::schema::IrSchema,
    batch: &RecordBatch,
    out: &mut Vec<WriteLeaf>,
) -> Result<()> {
    let same_schema = std::ptr::eq(expected_arrow, batch.schema_ref().as_ref());
    if !same_schema {
        check_batch_schema(expected_arrow, batch)?;
    }
    out.clear();
    let rows = batch.num_rows();
    let batch_fields = batch.schema_ref().fields();
    for ((field, batch_field), column) in expected_ir
        .fields()
        .iter()
        .zip(batch_fields.iter())
        .zip(batch.columns())
    {
        let data = column.to_data();
        if data.len() != rows {
            return Err(ParquetError::invalid_input(
                "Column length does not match batch row count",
            ));
        }
        let input = if same_schema {
            ArrayInput::with_ir_type(&data, field.data_type())
        } else {
            ArrayInput::with_field(&data, batch_field.as_ref())
        };
        shred_column_into(field, input, rows, out)?;
    }
    Ok(())
}

const EMBEDDED_ARROW_SCHEMA_MUTATION_ERROR: &str = "Cannot append 'ARROW:schema' metadata after writer creation when embed_arrow_schema is enabled; disable embed_arrow_schema to supply custom Arrow schema metadata";

/// Synchronous Parquet writer encoding `arrow-rs` [`RecordBatch`] values or
/// pre-encoded [`EncodedChunk`]s to any [`std::io::Write`] sink.
///
/// Call [`Self::finish`] or [`Self::finish_into_inner`] to flush remaining
/// rows and write the Parquet footer. Dropping a `ParquetWriter` without
/// finishing leaves an incomplete file. With the `ipc` feature enabled, the
/// Arrow schema is embedded under `ARROW:schema` by default
/// ([`WriteOptions::with_embed_arrow_schema`]).
///
/// # Writing modes and row-group buffering
///
/// - **Sequential ([`Self::write`]):** internal column encoders are allocated
///   lazily on the first call, buffer rows in memory, and split row groups
///   automatically when [`WriteOptions::max_row_group_rows`] or
///   [`WriteOptions::max_row_group_bytes`] is reached. [`Self::flush_row_group`]
///   closes the open row group early; [`Self::flush`] only drains already
///   encoded bytes to the sink without closing the open row group.
/// - **Column-parallel ([`Self::column_encoders`]):** creates independent
///   `Send` [`ColumnEncoder`]s, shreds batches via [`LeafColumn::compute`],
///   and appends finished [`EncodedChunk`]s with [`Self::write_row_group`] or
///   [`Self::begin_row_group`]. When only pre-encoded chunks are written, no
///   internal encoder buffers are allocated. Call [`Self::flush_row_group`]
///   before switching from buffered rows to pre-encoded chunks.
///
/// # Geospatial CRS metadata
///
/// Any `"projjson:<key>"` CRS reference on the writer schema or incoming
/// batches is resolved exclusively against this writer's initial file metadata
/// ([`WriteOptions::with_metadata`]), never against incoming batch schema
/// metadata. The writer does not reproject coordinates; callers combining
/// batches from multiple sources are responsible for keeping shared
/// `"projjson:<key>"` definitions consistent. Pre-encoded [`EncodedChunk`]s
/// retain the resolved geospatial type established by their encoder and are
/// checked against the destination file when appended.
///
/// # Error handling
///
/// Schema mismatches or attempts to append chunks while rows are buffered
/// leave the writer open. After a sink or encoding failure, the writer enters
/// a failed state: further writes return an error and emit no bytes.
pub struct ParquetWriter<W> {
    inner: par1_writer::ParquetWriter<W>,
    schema: SchemaRef,
    leaves: Vec<WriteLeaf>,
    arrow_schema_embedded: bool,
    arrow_schema_mutation_error: Option<&'static str>,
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
        let arrow_schema_embedded = cfg!(feature = "ipc") && options.embed_arrow_schema();
        let native_options = options.into_native_for_schema(&schema, &ir)?;
        let inner = par1_writer::ParquetWriter::try_new_with(sink, Arc::new(ir), native_options)?;
        Ok(Self {
            inner,
            schema,
            leaves: Vec::new(),
            arrow_schema_embedded,
            arrow_schema_mutation_error: None,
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
    ///
    /// Keys referenced by a geospatial `"projjson:<key>"` CRS — and
    /// `ARROW:schema` when [`WriteOptions::embed_arrow_schema`] is enabled
    /// with the `ipc` feature — are frozen at writer creation; appending one
    /// here causes [`Self::finish`] to fail with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn append_metadata(&mut self, key: impl Into<String>, value: Option<String>) {
        let key = key.into();
        if self.arrow_schema_embedded && key == crate::schema::ARROW_SCHEMA_META_KEY {
            if self.inner.check_open().is_ok() && self.arrow_schema_mutation_error.is_none() {
                self.arrow_schema_mutation_error = Some(EMBEDDED_ARROW_SCHEMA_MUTATION_ERROR);
            }
            return;
        }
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
        self.inner.check_open()?;
        if let Some(err) = self.arrow_schema_mutation_error {
            return Err(ParquetError::invalid_input(err));
        }
        self.inner.finish()
    }

    /// Finishes the file, flushes the sink, and returns both its metadata and
    /// the sink.
    ///
    /// # Errors
    ///
    /// Returns an error for a failed writer or failed encoding or I/O.
    pub fn finish_into_inner(self) -> Result<(FileMetadata, W)> {
        self.inner.check_open()?;
        if let Some(err) = self.arrow_schema_mutation_error {
            return Err(ParquetError::invalid_input(err));
        }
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

/// Asynchronous Parquet writer encoding `arrow-rs` [`RecordBatch`] values or
/// pre-encoded [`EncodedChunk`]s to any [`AsyncWriteSink`].
///
/// Runtime-agnostic counterpart to [`ParquetWriter`], supporting both
/// sequential [`Self::write`] buffering (auto-splitting row groups per
/// [`WriteOptions`]) and column-parallel [`Self::column_encoders`] assembly.
/// Construction buffers the leading `PAR1` magic and performs no I/O. With the
/// `ipc` feature enabled, the Arrow schema is embedded under `ARROW:schema` by
/// default ([`WriteOptions::with_embed_arrow_schema`]).
///
/// Call [`Self::finish`] or [`Self::finish_into_inner`] to flush remaining
/// rows, write the Parquet footer, and commit the sink. [`Self::flush`] drains
/// gathered bytes without closing the open row group; call
/// [`Self::flush_row_group`] to close one early or before switching from
/// buffered writes to pre-encoded chunks.
///
/// # Geospatial CRS metadata
///
/// Any `"projjson:<key>"` CRS reference on the writer schema or incoming
/// batches is resolved exclusively against this writer's initial file metadata
/// ([`WriteOptions::with_metadata`]), never against incoming batch schema
/// metadata. The writer does not reproject coordinates; callers combining
/// batches from multiple sources are responsible for keeping shared
/// `"projjson:<key>"` definitions consistent. Pre-encoded [`EncodedChunk`]s
/// retain the resolved geospatial type established by their encoder and are
/// checked against the destination file when appended.
///
/// # Errors and cancellation
///
/// Schema mismatches or mode-mixing errors leave the writer open. A sink error
/// or dropped I/O future leaves the writer in a failed state; while the caller
/// still owns the writer, [`Self::abort`] discards staged remote output.
///
/// [`Self::finish`] and [`Self::finish_into_inner`] consume the writer and
/// attempt [`AsyncWriteSink::abort`] before returning an error. Dropping a
/// pending finalization future also drops the writer, preventing a subsequent
/// [`Self::abort`] call; constructing the writer over `&mut sink` preserves
/// access to the sink for explicit cleanup across cancellation.
pub struct AsyncParquetWriter<W> {
    inner: par1_writer::AsyncParquetWriter<W>,
    schema: SchemaRef,
    leaves: Vec<WriteLeaf>,
    arrow_schema_embedded: bool,
    arrow_schema_mutation_error: Option<&'static str>,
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
        let arrow_schema_embedded = cfg!(feature = "ipc") && options.embed_arrow_schema();
        let native_options = options.into_native_for_schema(&schema, &ir)?;
        let inner =
            par1_writer::AsyncParquetWriter::try_new_with(sink, Arc::new(ir), native_options)?;
        Ok(Self {
            inner,
            schema,
            leaves: Vec::new(),
            arrow_schema_embedded,
            arrow_schema_mutation_error: None,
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
    ///
    /// Keys referenced by a geospatial `"projjson:<key>"` CRS — and
    /// `ARROW:schema` when [`WriteOptions::embed_arrow_schema`] is enabled
    /// with the `ipc` feature — are frozen at writer creation; appending one
    /// here causes [`Self::finish`] to fail with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn append_metadata(&mut self, key: impl Into<String>, value: Option<String>) {
        let key = key.into();
        if self.arrow_schema_embedded && key == crate::schema::ARROW_SCHEMA_META_KEY {
            if self.inner.check_open().is_ok() && self.arrow_schema_mutation_error.is_none() {
                self.arrow_schema_mutation_error = Some(EMBEDDED_ARROW_SCHEMA_MUTATION_ERROR);
            }
            return;
        }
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
        let Self {
            inner,
            schema,
            leaves,
            arrow_schema_mutation_error,
            ..
        } = self;
        drop((schema, leaves));
        if let Some(err) = arrow_schema_mutation_error
            && inner.check_open().is_ok()
        {
            let _ = inner.abort().await;
            return Err(ParquetError::invalid_input(err));
        }
        inner.finish().await
    }

    /// Finishes the file, commits the sink, and returns both its metadata and
    /// the sink. Performs best-effort [`AsyncWriteSink::abort`] on failure
    /// before returning the original error.
    ///
    /// # Errors
    ///
    /// Returns an error for a failed writer or failed encoding or I/O.
    pub async fn finish_into_inner(self) -> Result<(FileMetadata, W)> {
        let Self {
            inner,
            schema,
            leaves,
            arrow_schema_mutation_error,
            ..
        } = self;
        drop((schema, leaves));
        if let Some(err) = arrow_schema_mutation_error
            && inner.check_open().is_ok()
        {
            let _ = inner.abort().await;
            return Err(ParquetError::invalid_input(err));
        }
        inner.finish_into_inner().await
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
    const fn assert_sync<T: Sync>() {}
    const fn assert_clone<T: Clone>() {}
    const fn assert_unwind_safe<T: std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}

    assert_send::<ColumnEncoder>();
    assert_send::<ParquetWriter<Vec<u8>>>();
    assert_send::<AsyncParquetWriter<Vec<u8>>>();
    assert_send::<AsyncParquetWriter<Box<dyn AsyncWriteSink>>>();
    assert_send::<WriteOptions>();
    assert_sync::<WriteOptions>();
    assert_unwind_safe::<WriteOptions>();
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
            assert_eq!(has_arrow_key, embed && cfg!(feature = "ipc"));
        }
    }

    #[test]
    fn time_columns_honor_adjusted_to_utc_false_and_zero_on_wire() {
        use std::collections::HashMap;

        use arrow_array::{
            ArrayRef, Time32MillisecondArray, Time64MicrosecondArray, Time64NanosecondArray,
        };
        use arrow_schema::TimeUnit;
        use par1_format::metadata::{MetadataOptions, decode_footer};
        use par1_format::types::{LogicalType, TimeUnit as PqTimeUnit};

        let meta_of = |v: Option<&str>| -> HashMap<String, String> {
            v.map(|s| HashMap::from([("adjusted_to_utc".to_string(), s.to_string())]))
                .unwrap_or_default()
        };

        let cases: &[(&str, Option<&str>, bool)] = &[
            ("absent", None, false),
            ("empty", Some(""), true),
            ("true", Some("true"), true),
            ("one", Some("1"), true),
            ("false", Some("false"), false),
            ("false_upper", Some("FALSE"), false),
            ("false_ws", Some(" false "), false),
            ("zero", Some("0"), false),
        ];

        let mut fields = Vec::new();
        let mut columns: Vec<ArrayRef> = Vec::new();
        let mut expected = Vec::new();

        for &(name, raw, utc) in cases {
            fields.push(
                Field::new(
                    format!("ms_{name}"),
                    DataType::Time32(TimeUnit::Millisecond),
                    true,
                )
                .with_metadata(meta_of(raw)),
            );
            columns.push(Arc::new(Time32MillisecondArray::from(vec![Some(
                3_600_000,
            )])));
            expected.push(LogicalType::time(utc, PqTimeUnit::MILLIS));

            fields.push(
                Field::new(
                    format!("us_{name}"),
                    DataType::Time64(TimeUnit::Microsecond),
                    true,
                )
                .with_metadata(meta_of(raw)),
            );
            columns.push(Arc::new(Time64MicrosecondArray::from(vec![Some(
                3_600_000_000,
            )])));
            expected.push(LogicalType::time(utc, PqTimeUnit::MICROS));

            fields.push(
                Field::new(
                    format!("ns_{name}"),
                    DataType::Time64(TimeUnit::Nanosecond),
                    true,
                )
                .with_metadata(meta_of(raw)),
            );
            columns.push(Arc::new(Time64NanosecondArray::from(vec![Some(
                3_600_000_000_000,
            )])));
            expected.push(LogicalType::time(utc, PqTimeUnit::NANOS));
        }

        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
        let mut writer = ParquetWriter::try_new(Vec::new(), schema).unwrap();
        writer.write(&batch).unwrap();
        let (_, bytes) = writer.finish_into_inner().unwrap();

        let footer = decode_footer(&bytes, &MetadataOptions::new()).unwrap();
        let pq_schema = footer.schema();
        assert_eq!(pq_schema.num_columns(), expected.len());
        for (i, want) in expected.iter().enumerate() {
            assert_eq!(
                pq_schema.column(i).logical_type(),
                Some(want),
                "col {i} ({})",
                pq_schema.column(i).name()
            );
        }
    }

    #[cfg(feature = "reader")]
    #[test]
    fn utc_time_roundtrips_through_reader_and_writer() {
        use arrow_array::{
            ArrayRef, Time32MillisecondArray, Time64MicrosecondArray, Time64NanosecondArray,
        };
        use arrow_schema::TimeUnit;
        use par1_format::metadata::{MetadataOptions, decode_footer};
        use par1_format::types::{LogicalType, TimeUnit as PqTimeUnit};

        let utc_meta = || {
            std::collections::HashMap::from([("adjusted_to_utc".to_string(), "true".to_string())])
        };
        let orig_schema = Arc::new(Schema::new(vec![
            Field::new("t_ms_utc", DataType::Time32(TimeUnit::Millisecond), true)
                .with_metadata(utc_meta()),
            Field::new("t_us_utc", DataType::Time64(TimeUnit::Microsecond), true)
                .with_metadata(utc_meta()),
            Field::new("t_ns_utc", DataType::Time64(TimeUnit::Nanosecond), true)
                .with_metadata(utc_meta()),
            Field::new("t_us_naive", DataType::Time64(TimeUnit::Microsecond), true),
        ]));
        let orig_batch = RecordBatch::try_new(
            Arc::clone(&orig_schema),
            vec![
                Arc::new(Time32MillisecondArray::from(vec![
                    Some(25_496_789),
                    Some(0),
                ])) as ArrayRef,
                Arc::new(Time64MicrosecondArray::from(vec![
                    Some(25_496_789_000),
                    Some(0),
                ])) as ArrayRef,
                Arc::new(Time64NanosecondArray::from(vec![
                    Some(25_496_789_000_000),
                    Some(0),
                ])) as ArrayRef,
                Arc::new(Time64MicrosecondArray::from(vec![
                    Some(25_496_789_000),
                    Some(86_400_000_000),
                ])) as ArrayRef,
            ],
        )
        .unwrap();

        // Write without ARROW:schema (matching DuckDB / external writers).
        let mut w = ParquetWriter::try_new_with(
            Vec::new(),
            orig_schema,
            WriteOptions::new().with_embed_arrow_schema(false),
        )
        .unwrap();
        w.write(&orig_batch).unwrap();
        let (_, duck_like_bytes) = w.finish_into_inner().unwrap();
        let duck_like_bytes = bytes::Bytes::from(duck_like_bytes);

        // Read back with par1-arrow reader: UTC TIME columns carry
        // `"adjusted_to_utc": "true"`, while naive TIME carries no key.
        let file = crate::reader::ParquetFile::open(
            &duck_like_bytes,
            crate::reader::OpenOptions::default(),
        )
        .unwrap();
        assert_eq!(
            file.arrow_schema()
                .field(0)
                .metadata()
                .get("adjusted_to_utc")
                .map(String::as_str),
            Some("true")
        );
        assert_eq!(
            file.arrow_schema()
                .field(1)
                .metadata()
                .get("adjusted_to_utc")
                .map(String::as_str),
            Some("true")
        );
        assert_eq!(
            file.arrow_schema()
                .field(2)
                .metadata()
                .get("adjusted_to_utc")
                .map(String::as_str),
            Some("true")
        );
        assert_eq!(
            file.arrow_schema()
                .field(3)
                .metadata()
                .get("adjusted_to_utc"),
            None
        );
        let batches: Vec<RecordBatch> = file
            .scan(crate::reader::ScanOptions::new())
            .unwrap()
            .into_reader(duck_like_bytes)
            .map(Result::unwrap)
            .collect();
        assert_eq!(batches.len(), 1);

        // Re-write through ParquetWriter (both with and without ARROW:schema)
        // and verify wire LogicalType::Time preserves is_adjusted_to_utc.
        for embed in [false, true] {
            let mut rw = ParquetWriter::try_new_with(
                Vec::new(),
                batches[0].schema(),
                WriteOptions::new().with_embed_arrow_schema(embed),
            )
            .unwrap();
            rw.write(&batches[0]).unwrap();
            let (_, out_bytes) = rw.finish_into_inner().unwrap();
            let footer = decode_footer(&out_bytes, &MetadataOptions::new()).unwrap();
            let pq = footer.schema();
            assert_eq!(
                pq.column(0).logical_type(),
                Some(&LogicalType::time(true, PqTimeUnit::MILLIS)),
                "embed={embed}"
            );
            assert_eq!(
                pq.column(1).logical_type(),
                Some(&LogicalType::time(true, PqTimeUnit::MICROS)),
                "embed={embed}"
            );
            assert_eq!(
                pq.column(2).logical_type(),
                Some(&LogicalType::time(true, PqTimeUnit::NANOS)),
                "embed={embed}"
            );
            assert_eq!(
                pq.column(3).logical_type(),
                Some(&LogicalType::time(false, PqTimeUnit::MICROS)),
                "embed={embed}"
            );
        }
    }

    #[cfg(feature = "reader")]
    #[test]
    fn interval_month_day_nano_roundtrips_and_validates() {
        use arrow_array::builder::FixedSizeListBuilder;
        use arrow_array::types::{Int8Type, Int32Type, IntervalMonthDayNanoType};
        use arrow_array::{
            Array, ArrayRef, DictionaryArray, FixedSizeListArray, Int8Array, Int32Array,
            IntervalMonthDayNanoArray, ListArray, MapArray, PrimitiveArray, RunArray, StructArray,
            cast::AsArray,
        };
        use arrow_buffer::{IntervalMonthDayNano, NullBuffer, OffsetBuffer, ScalarBuffer};
        use arrow_schema::{Fields, IntervalUnit};
        use par1_format::bloom_filter::Sbbf;
        use par1_format::errors::ParquetErrorKind;
        use par1_format::metadata::{MetadataOptions, decode_footer};
        use par1_format::types::{ConvertedType, Encoding, PhysicalType, SortOrder};
        use par1_kernel::bloom::hash_bytes;

        let samples = vec![
            IntervalMonthDayNano::new(0, 0, 0),
            IntervalMonthDayNano::new(1, 2, 3_000_000_000),
            IntervalMonthDayNano::new(-5, -10, 0),
            IntervalMonthDayNano::new(i32::MIN, i32::MAX, i64::from(i32::MAX) * 1_000_000),
            IntervalMonthDayNano::new(0, 0, 2_520_000_000 * 1_000_000),
            IntervalMonthDayNano::new(0, 0, i64::from(u32::MAX) * 1_000_000),
        ];

        // 1. Flat + nullable (with garbage in NULL slots) across all FLBA encodings.
        let mut raw_with_garbage = samples.clone();
        raw_with_garbage.push(IntervalMonthDayNano::new(0, 0, 1)); // sub-ms in NULL
        raw_with_garbage.push(IntervalMonthDayNano::new(0, 0, -1_000_000)); // negative in NULL
        raw_with_garbage.push(IntervalMonthDayNano::new(
            0,
            0,
            (i64::from(u32::MAX) + 1) * 1_000_000,
        )); // overflow in NULL
        let null_buf = NullBuffer::from(vec![
            true, true, true, true, true, true, false, false, false,
        ]);
        let nullable_arr = PrimitiveArray::<IntervalMonthDayNanoType>::new(
            ScalarBuffer::from(raw_with_garbage),
            Some(null_buf),
        );
        let schema = Arc::new(Schema::new(vec![Field::new(
            "iv",
            DataType::Interval(IntervalUnit::MonthDayNano),
            true,
        )]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(nullable_arr.clone()) as ArrayRef],
        )
        .unwrap();

        let bloom = Some(crate::writer::BloomFilterOptions::default());
        let encoding_configs = [
            (
                "rle_dict",
                WriteOptions::new()
                    .with_dictionary(true)
                    .with_bloom_filter(bloom)
                    .with_bloom_filter_for_dictionary(true),
            ),
            (
                "plain",
                WriteOptions::new()
                    .with_dictionary(false)
                    .with_encoding(Encoding::PLAIN)
                    .with_bloom_filter(bloom),
            ),
            (
                "bss",
                WriteOptions::new()
                    .with_dictionary(false)
                    .with_encoding(Encoding::BYTE_STREAM_SPLIT)
                    .with_bloom_filter(bloom),
            ),
            (
                "delta_ba",
                WriteOptions::new()
                    .with_dictionary(false)
                    .with_encoding(Encoding::DELTA_BYTE_ARRAY)
                    .with_bloom_filter(bloom),
            ),
        ];

        for embed in [false, true] {
            for (name, base_opts) in &encoding_configs {
                let opts = base_opts.clone().with_embed_arrow_schema(embed);
                let mut w =
                    ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();
                w.write(&batch).unwrap();
                let (_, bytes) = w.finish_into_inner().unwrap();

                // Verify schema, statistics (no min/max, exact null_count), and Bloom filter.
                let footer = decode_footer(&bytes, &MetadataOptions::new()).unwrap();
                let col_descr = footer.schema().column(0);
                assert_eq!(
                    col_descr.physical_type(),
                    PhysicalType::FIXED_LEN_BYTE_ARRAY
                );
                assert_eq!(col_descr.type_length(), Some(12));
                assert_eq!(col_descr.converted_type(), Some(ConvertedType::INTERVAL));
                assert_eq!(col_descr.sort_order(), SortOrder::UNDEFINED);

                let rg = footer.row_group(0);
                let chunk = rg.column(0);
                let stats = chunk.statistics().unwrap();
                assert_eq!(stats.null_count(), Some(3), "{name} embed={embed}");
                assert!(stats.min_bytes().is_none(), "{name} embed={embed}");
                assert!(stats.max_bytes().is_none(), "{name} embed={embed}");

                let bf_offset = chunk.bloom_filter_offset().unwrap() as usize;
                let bf_len = chunk.bloom_filter_length().unwrap() as usize;
                let bf = Sbbf::from_bytes(&bytes[bf_offset..bf_offset + bf_len]).unwrap();
                let mut wire_sample = [0u8; 12];
                wire_sample[..4].copy_from_slice(&1i32.to_le_bytes());
                wire_sample[4..8].copy_from_slice(&2i32.to_le_bytes());
                wire_sample[8..].copy_from_slice(&3_000u32.to_le_bytes());
                assert!(
                    bf.check_hash(hash_bytes(&wire_sample)),
                    "{name} bloom filter miss"
                );

                // Read back via par1-arrow reader.
                let bytes = bytes::Bytes::from(bytes);
                let file =
                    crate::reader::ParquetFile::open(&bytes, crate::reader::OpenOptions::default())
                        .unwrap();
                assert_eq!(
                    file.arrow_schema().field(0).data_type(),
                    &DataType::Interval(IntervalUnit::MonthDayNano)
                );
                let got: Vec<RecordBatch> = file
                    .scan(crate::reader::ScanOptions::new())
                    .unwrap()
                    .into_reader(bytes)
                    .map(Result::unwrap)
                    .collect();
                assert_eq!(got.len(), 1);
                let got_arr = got[0].column(0).as_primitive::<IntervalMonthDayNanoType>();
                assert_eq!(got_arr.len(), nullable_arr.len());
                for i in 0..nullable_arr.len() {
                    if nullable_arr.is_null(i) {
                        assert!(got_arr.is_null(i), "{name} embed={embed} row {i}");
                    } else {
                        assert!(!got_arr.is_null(i), "{name} embed={embed} row {i}");
                        assert_eq!(
                            got_arr.value(i),
                            nullable_arr.value(i),
                            "{name} embed={embed} row {i}"
                        );
                    }
                }
            }
        }

        // 2. Dictionary<Int8, Interval(MonthDayNano)> with NULL key, NULL value slot
        //    containing invalid nanoseconds, and unreferenced invalid value slot.
        let dict_values = PrimitiveArray::<IntervalMonthDayNanoType>::new(
            ScalarBuffer::from(vec![
                samples[1],
                IntervalMonthDayNano::new(0, 0, 777), // NULL in dict values
                samples[4],
                IntervalMonthDayNano::new(0, 0, -5_000_000), // unreferenced invalid slot
            ]),
            Some(NullBuffer::from(vec![true, false, true, true])),
        );
        let dict_keys = Int8Array::from(vec![Some(0), None, Some(1), Some(2), Some(0)]);
        let dict_arr =
            DictionaryArray::<Int8Type>::try_new(dict_keys, Arc::new(dict_values)).unwrap();
        let dict_schema = Arc::new(Schema::new(vec![Field::new(
            "d",
            DataType::Dictionary(
                Box::new(DataType::Int8),
                Box::new(DataType::Interval(IntervalUnit::MonthDayNano)),
            ),
            true,
        )]));
        let dict_batch = RecordBatch::try_new(
            Arc::clone(&dict_schema),
            vec![Arc::new(dict_arr) as ArrayRef],
        )
        .unwrap();
        for (name, base_opts) in &encoding_configs {
            let mut w = ParquetWriter::try_new_with(
                Vec::new(),
                Arc::clone(&dict_schema),
                base_opts.clone().with_embed_arrow_schema(false),
            )
            .unwrap();
            w.write(&dict_batch).unwrap();
            let (_, bytes) = w.finish_into_inner().unwrap();
            let bytes = bytes::Bytes::from(bytes);
            let file =
                crate::reader::ParquetFile::open(&bytes, crate::reader::OpenOptions::default())
                    .unwrap();
            let got: Vec<RecordBatch> = file
                .scan(crate::reader::ScanOptions::new())
                .unwrap()
                .into_reader(bytes)
                .map(Result::unwrap)
                .collect();
            let arr = got[0].column(0).as_primitive::<IntervalMonthDayNanoType>();
            assert_eq!(arr.len(), 5, "dict {name}");
            assert_eq!(arr.value(0), samples[1], "dict {name}");
            assert!(arr.is_null(1), "dict {name}");
            assert!(arr.is_null(2), "dict {name}");
            assert_eq!(arr.value(3), samples[4], "dict {name}");
            assert_eq!(arr.value(4), samples[1], "dict {name}");
        }

        // 3. RunEndEncoded<Int32, Interval(MonthDayNano)> with garbage in NULL run.
        let ree_ends = Int32Array::from(vec![2, 4, 6]);
        let ree_vals = PrimitiveArray::<IntervalMonthDayNanoType>::new(
            ScalarBuffer::from(vec![
                samples[1],
                IntervalMonthDayNano::new(0, 0, 999), // NULL run garbage
                samples[5],
            ]),
            Some(NullBuffer::from(vec![true, false, true])),
        );
        let ree_arr = RunArray::<Int32Type>::try_new(&ree_ends, &ree_vals).unwrap();
        let ree_schema = Arc::new(Schema::new(vec![Field::new(
            "r",
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new(
                    "values",
                    DataType::Interval(IntervalUnit::MonthDayNano),
                    true,
                )),
            ),
            true,
        )]));
        let ree_batch =
            RecordBatch::try_new(Arc::clone(&ree_schema), vec![Arc::new(ree_arr) as ArrayRef])
                .unwrap();
        for dict in [true, false] {
            let mut w = ParquetWriter::try_new_with(
                Vec::new(),
                Arc::clone(&ree_schema),
                WriteOptions::new()
                    .with_dictionary(dict)
                    .with_embed_arrow_schema(false),
            )
            .unwrap();
            w.write(&ree_batch).unwrap();
            let (_, bytes) = w.finish_into_inner().unwrap();
            let bytes = bytes::Bytes::from(bytes);
            let file =
                crate::reader::ParquetFile::open(&bytes, crate::reader::OpenOptions::default())
                    .unwrap();
            let got: Vec<RecordBatch> = file
                .scan(crate::reader::ScanOptions::new())
                .unwrap()
                .into_reader(bytes)
                .map(Result::unwrap)
                .collect();
            let arr = got[0].column(0).as_primitive::<IntervalMonthDayNanoType>();
            assert_eq!(arr.len(), 6, "ree dict={dict}");
            assert_eq!(arr.value(0), samples[1]);
            assert_eq!(arr.value(1), samples[1]);
            assert!(arr.is_null(2));
            assert!(arr.is_null(3));
            assert_eq!(arr.value(4), samples[5]);
            assert_eq!(arr.value(5), samples[5]);
        }

        // 4. Nested Struct, List, FixedSizeList, and Map (including NULL parent with
        //    invalid nanoseconds in unreachable child slots).
        let struct_child = PrimitiveArray::<IntervalMonthDayNanoType>::new(
            ScalarBuffer::from(vec![samples[1], IntervalMonthDayNano::new(0, 0, 123)]),
            None,
        );
        let struct_field = Arc::new(Field::new(
            "iv",
            DataType::Interval(IntervalUnit::MonthDayNano),
            false,
        ));
        let struct_arr = StructArray::try_new(
            Fields::from(vec![Arc::clone(&struct_field)]),
            vec![Arc::new(struct_child) as ArrayRef],
            Some(NullBuffer::from(vec![true, false])),
        )
        .unwrap();

        let list_item = Arc::new(Field::new(
            "item",
            DataType::Interval(IntervalUnit::MonthDayNano),
            true,
        ));
        let list_vals = IntervalMonthDayNanoArray::from(vec![Some(samples[1]), Some(samples[4])]);
        let list_arr = ListArray::try_new(
            Arc::clone(&list_item),
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 2, 2])),
            Arc::new(list_vals),
            None,
        )
        .unwrap();

        let mut fsl_builder =
            FixedSizeListBuilder::new(arrow_array::builder::IntervalMonthDayNanoBuilder::new(), 2);
        fsl_builder.values().append_value(samples[0]);
        fsl_builder.values().append_value(samples[5]);
        fsl_builder.append(true);
        // Unreachable invalid child values under a NULL FixedSizeList row.
        fsl_builder
            .values()
            .append_value(IntervalMonthDayNano::new(0, 0, 42));
        fsl_builder
            .values()
            .append_value(IntervalMonthDayNano::new(0, 0, -1));
        fsl_builder.append(false);
        let fsl_arr: FixedSizeListArray = fsl_builder.finish();

        let map_entries_field = Arc::new(Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("keys", DataType::Int32, false),
                Field::new(
                    "values",
                    DataType::Interval(IntervalUnit::MonthDayNano),
                    true,
                ),
            ])),
            false,
        ));
        let map_entries = StructArray::try_new(
            Fields::from(vec![
                Field::new("keys", DataType::Int32, false),
                Field::new(
                    "values",
                    DataType::Interval(IntervalUnit::MonthDayNano),
                    true,
                ),
            ]),
            vec![
                Arc::new(Int32Array::from(vec![10, 20])) as ArrayRef,
                Arc::new(IntervalMonthDayNanoArray::from(vec![
                    Some(samples[2]),
                    Some(samples[5]),
                ])) as ArrayRef,
            ],
            None,
        )
        .unwrap();
        let map_arr = MapArray::try_new(
            Arc::clone(&map_entries_field),
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 2])),
            map_entries,
            None,
            false,
        )
        .unwrap();

        let nested_schema = Arc::new(Schema::new(vec![
            Field::new("s", struct_arr.data_type().clone(), true),
            Field::new("l", list_arr.data_type().clone(), false),
            Field::new("fsl", fsl_arr.data_type().clone(), true),
            Field::new("m", map_arr.data_type().clone(), false),
        ]));
        let nested_batch = RecordBatch::try_new(
            Arc::clone(&nested_schema),
            vec![
                Arc::new(struct_arr) as ArrayRef,
                Arc::new(list_arr) as ArrayRef,
                Arc::new(fsl_arr) as ArrayRef,
                Arc::new(map_arr) as ArrayRef,
            ],
        )
        .unwrap();
        let mut nw = ParquetWriter::try_new(Vec::new(), Arc::clone(&nested_schema)).unwrap();
        nw.write(&nested_batch).unwrap();
        let (_, nested_bytes) = nw.finish_into_inner().unwrap();
        let nested_bytes = bytes::Bytes::from(nested_bytes);
        let mut nested_file =
            crate::reader::ParquetFile::open(&nested_bytes, crate::reader::OpenOptions::default())
                .unwrap();
        if !cfg!(feature = "ipc") {
            nested_file = nested_file.with_schema_hint(nested_schema).unwrap();
        }
        let nested_got: Vec<RecordBatch> = nested_file
            .scan(crate::reader::ScanOptions::new())
            .unwrap()
            .into_reader(nested_bytes)
            .map(Result::unwrap)
            .collect();
        assert_eq!(nested_got.len(), 1);
        assert_eq!(nested_got[0].num_rows(), 2);
        let got_struct = nested_got[0].column(0).as_struct();
        assert!(!got_struct.is_null(0));
        assert!(got_struct.is_null(1));
        assert_eq!(
            got_struct
                .column(0)
                .as_primitive::<IntervalMonthDayNanoType>()
                .value(0),
            samples[1]
        );
        let got_list = nested_got[0].column(1).as_list::<i32>();
        assert_eq!(
            got_list
                .value(0)
                .as_primitive::<IntervalMonthDayNanoType>()
                .values(),
            &[samples[1], samples[4]]
        );
        assert_eq!(got_list.value(1).len(), 0);
        let got_fsl = nested_got[0].column(2).as_fixed_size_list();
        assert!(!got_fsl.is_null(0));
        assert!(got_fsl.is_null(1));
        assert_eq!(
            got_fsl
                .value(0)
                .as_primitive::<IntervalMonthDayNanoType>()
                .values(),
            &[samples[0], samples[5]]
        );
        let got_map = nested_got[0].column(3).as_map();
        assert_eq!(
            got_map
                .values()
                .as_primitive::<IntervalMonthDayNanoType>()
                .values(),
            &[samples[2], samples[5]]
        );

        // 5. Invalid non-null nanoseconds fail eagerly on write() with InvalidInput
        //    and leave the writer usable for subsequent valid batches.
        let bad_cases = [
            IntervalMonthDayNano::new(0, 0, 1),
            IntervalMonthDayNano::new(0, 0, 1_500_000),
            IntervalMonthDayNano::new(0, 0, -1_000_000),
            IntervalMonthDayNano::new(0, 0, (i64::from(u32::MAX) + 1) * 1_000_000),
        ];
        for (name, base_opts) in &encoding_configs {
            let mut w =
                ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), base_opts.clone())
                    .unwrap();
            let good_batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(IntervalMonthDayNanoArray::from(vec![Some(samples[1])])) as ArrayRef],
            )
            .unwrap();
            w.write(&good_batch).unwrap();

            for &bad in &bad_cases {
                let bad_batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(IntervalMonthDayNanoArray::from(vec![Some(bad)])) as ArrayRef],
                )
                .unwrap();
                let err = w.write(&bad_batch).unwrap_err();
                assert!(
                    matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                    "{name} bad={bad:?}: {err:?}"
                );
            }

            // Writer must still be usable after rejected batches.
            w.write(&good_batch).unwrap();
            let (meta, bytes) = w.finish_into_inner().unwrap();
            assert_eq!(meta.num_rows(), 2, "{name}");
            let bytes = bytes::Bytes::from(bytes);
            let file =
                crate::reader::ParquetFile::open(&bytes, crate::reader::OpenOptions::default())
                    .unwrap();
            let got: Vec<RecordBatch> = file
                .scan(crate::reader::ScanOptions::new())
                .unwrap()
                .into_reader(bytes)
                .map(Result::unwrap)
                .collect();
            assert_eq!(
                got[0]
                    .column(0)
                    .as_primitive::<IntervalMonthDayNanoType>()
                    .values(),
                &[samples[1], samples[1]],
                "{name}"
            );
        }

        // 6. Referenced invalid key in Dictionary fails with InvalidInput, while
        //    slicing away out-of-window invalid rows (flat or dictionary) succeeds.
        let bad_dict_vals = IntervalMonthDayNanoArray::from(vec![
            Some(samples[0]),
            Some(IntervalMonthDayNano::new(0, 0, 1_500_000)),
        ]);
        let bad_dict_keys = Int8Array::from(vec![Some(0), Some(1)]);
        let bad_dict_arr =
            DictionaryArray::<Int8Type>::try_new(bad_dict_keys, Arc::new(bad_dict_vals)).unwrap();
        let bad_dict_batch = RecordBatch::try_new(
            Arc::clone(&dict_schema),
            vec![Arc::new(bad_dict_arr.clone()) as ArrayRef],
        )
        .unwrap();
        let mut dw = ParquetWriter::try_new(Vec::new(), Arc::clone(&dict_schema)).unwrap();
        let err = dw.write(&bad_dict_batch).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));

        // Slicing away row 1 (which points to the invalid entry) succeeds.
        let sliced_dict_batch = RecordBatch::try_new(
            Arc::clone(&dict_schema),
            vec![Arc::new(bad_dict_arr.slice(0, 1)) as ArrayRef],
        )
        .unwrap();
        dw.write(&sliced_dict_batch).unwrap();
        let (meta, _) = dw.finish_into_inner().unwrap();
        assert_eq!(meta.num_rows(), 1);

        // Slicing away invalid flat elements outside the window succeeds.
        let flat_with_outer_bad = IntervalMonthDayNanoArray::from(vec![
            Some(IntervalMonthDayNano::new(0, 0, -1)),
            Some(samples[1]),
            Some(samples[4]),
            Some(IntervalMonthDayNano::new(0, 0, 1)),
        ]);
        let sliced_flat_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(flat_with_outer_bad.slice(1, 2)) as ArrayRef],
        )
        .unwrap();
        let mut sw = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
        sw.write(&sliced_flat_batch).unwrap();
        let (meta, _) = sw.finish_into_inner().unwrap();
        assert_eq!(meta.num_rows(), 2);

        // 7. Rejecting a multi-column batch with an invalid MonthDayNano in col 1
        //    does not partially write col 0, leaving the writer cleanly usable.
        let multi_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("iv", DataType::Interval(IntervalUnit::MonthDayNano), false),
        ]));
        let good_multi = RecordBatch::try_new(
            Arc::clone(&multi_schema),
            vec![
                Arc::new(Int32Array::from(vec![10, 20])) as ArrayRef,
                Arc::new(IntervalMonthDayNanoArray::from(vec![
                    samples[1], samples[4],
                ])) as ArrayRef,
            ],
        )
        .unwrap();
        let bad_multi = RecordBatch::try_new(
            Arc::clone(&multi_schema),
            vec![
                Arc::new(Int32Array::from(vec![99])) as ArrayRef,
                Arc::new(IntervalMonthDayNanoArray::from(vec![
                    IntervalMonthDayNano::new(0, 0, 500),
                ])) as ArrayRef,
            ],
        )
        .unwrap();
        let mut mw = ParquetWriter::try_new(Vec::new(), Arc::clone(&multi_schema)).unwrap();
        mw.write(&good_multi).unwrap();
        let err = mw.write(&bad_multi).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
        mw.write(&good_multi).unwrap();
        let (meta, bytes) = mw.finish_into_inner().unwrap();
        assert_eq!(meta.num_rows(), 4);
        let bytes = bytes::Bytes::from(bytes);
        let file = crate::reader::ParquetFile::open(&bytes, crate::reader::OpenOptions::default())
            .unwrap();
        let got: Vec<RecordBatch> = file
            .scan(crate::reader::ScanOptions::new())
            .unwrap()
            .into_reader(bytes)
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            got[0].column(0).as_primitive::<Int32Type>().values(),
            &[10, 20, 10, 20]
        );
    }

    #[cfg(feature = "reader")]
    #[test]
    fn zero_column_record_batches_preserve_num_rows_on_write_and_read() {
        use arrow_array::RecordBatchOptions;

        let schema = Arc::new(Schema::empty());
        let batch_n = |rows: usize| {
            RecordBatch::try_new_with_options(
                Arc::clone(&schema),
                vec![],
                &RecordBatchOptions::new().with_row_count(Some(rows)),
            )
            .unwrap()
        };

        let check_read = |bytes: Vec<u8>, expected_rgs: &[i64]| {
            let expected_total: i64 = expected_rgs.iter().sum();
            let bytes = bytes::Bytes::from(bytes);
            let file =
                crate::reader::ParquetFile::open(&bytes, crate::reader::OpenOptions::default())
                    .unwrap();
            assert_eq!(file.arrow_schema().fields().len(), 0);
            assert_eq!(file.footer().properties().num_rows(), expected_total);
            let rg_rows: Vec<i64> = file.footer().row_groups().map(|rg| rg.num_rows()).collect();
            assert_eq!(rg_rows, expected_rgs);

            for batch_size in [1024usize, 3] {
                let batches: Vec<RecordBatch> = file
                    .scan(crate::reader::ScanOptions::new().with_batch_size(batch_size))
                    .unwrap()
                    .into_reader(bytes.clone())
                    .map(Result::unwrap)
                    .collect();
                let read_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
                assert_eq!(read_rows as i64, expected_total, "batch_size={batch_size}");
                assert!(batches.iter().all(|b| b.num_columns() == 0));
            }
        };

        for embed in [false, true] {
            for (batches, opts, expected_rgs) in [
                (
                    vec![10usize],
                    WriteOptions::new().with_embed_arrow_schema(embed),
                    vec![10i64],
                ),
                (
                    vec![6, 4],
                    WriteOptions::new()
                        .with_max_row_group_rows(Some(4))
                        .with_embed_arrow_schema(embed),
                    vec![4, 4, 2],
                ),
                (
                    vec![10],
                    WriteOptions::new()
                        .with_max_row_group_bytes(Some(1024))
                        .with_embed_arrow_schema(embed),
                    vec![10],
                ),
                (
                    vec![0],
                    WriteOptions::new().with_embed_arrow_schema(embed),
                    vec![],
                ),
            ] {
                let mut sync_w =
                    ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts.clone())
                        .unwrap();
                let mut async_w =
                    AsyncParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts)
                        .unwrap();
                for rows in batches {
                    let b = batch_n(rows);
                    sync_w.write(&b).unwrap();
                    block_ready(async_w.write(&b)).unwrap();
                }
                let (sync_meta, sync_bytes) = sync_w.finish_into_inner().unwrap();
                let (async_meta, async_bytes) = block_ready(async_w.finish_into_inner()).unwrap();
                assert_eq!(sync_bytes, async_bytes);
                let expected_total: i64 = expected_rgs.iter().sum();
                assert_eq!(sync_meta.num_rows(), expected_total);
                assert_eq!(async_meta.num_rows(), expected_total);
                check_read(sync_bytes, &expected_rgs);
            }
        }

        // Explicit mid-stream flush_row_group() and empty flush.
        let mut w = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
        w.flush_row_group().unwrap();
        w.write(&batch_n(3)).unwrap();
        w.flush_row_group().unwrap();
        w.flush_row_group().unwrap();
        w.write(&batch_n(7)).unwrap();
        let (meta, bytes) = w.finish_into_inner().unwrap();
        assert_eq!(meta.num_rows(), 10);
        check_read(bytes, &[3, 7]);
    }

    #[cfg(feature = "reader")]
    #[test]
    fn byte_view_writer_skips_garbage_null_and_unreachable_slots() {
        use arrow_array::cast::AsArray;
        use arrow_array::types::{Int16Type, Int32Type};
        use arrow_array::{
            Array, ArrayRef, BinaryViewArray, DictionaryArray, Int16Array, Int32Array, ListArray,
            RunArray, StringViewArray, StructArray,
        };
        use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
        use arrow_data::ArrayData;
        use arrow_schema::Fields;
        use par1_format::types::Encoding;
        use par1_writer::StatisticsLevel;

        let pack_view = |len: u32, prefix: [u8; 4], buf: u32, off: u32| -> u128 {
            let mut raw = [0u8; 16];
            raw[0..4].copy_from_slice(&len.to_le_bytes());
            raw[4..8].copy_from_slice(&prefix);
            raw[8..12].copy_from_slice(&buf.to_le_bytes());
            raw[12..16].copy_from_slice(&off.to_le_bytes());
            u128::from_le_bytes(raw)
        };
        let inline_ok = pack_view(2, [b'o', b'k', 0, 0], 0, 0);
        let long_str = b"a_long_out_of_line_string_value";
        let long_view = pack_view(long_str.len() as u32, *b"a_lo", 0, 0);
        let oob_buf = pack_view(20, [0; 4], 99, 0);
        let all_ff = u128::MAX;

        // Helper building an Arrow ByteView array whose raw slots may contain
        // arbitrary garbage in NULL or unreachable positions.
        let raw_view_array = |dt: DataType,
                              views: &[u128],
                              data_bufs: Vec<Buffer>,
                              nulls: Option<&[bool]>|
         -> ArrayData {
            let mut buffers = Vec::with_capacity(1 + data_bufs.len());
            buffers.push(Buffer::from_slice_ref(views));
            buffers.extend(data_bufs);
            let (null_count, null_buf) = match nulls {
                None => (0, None),
                Some(flags) => {
                    let nb = NullBuffer::from(flags.to_vec());
                    (nb.null_count(), Some(nb.into_inner().into_inner()))
                }
            };
            #[expect(
                unsafe_code,
                reason = "constructs Arrow ByteView test fixture with undefined NULL slots"
            )]
            unsafe {
                ArrayData::new_unchecked(
                    dt,
                    views.len(),
                    Some(null_count),
                    null_buf,
                    0,
                    buffers,
                    vec![],
                )
            }
        };

        let read_all = |bytes: Vec<u8>, hint: &SchemaRef| -> Vec<RecordBatch> {
            let bytes = bytes::Bytes::from(bytes);
            let mut file =
                crate::reader::ParquetFile::open(&bytes, crate::reader::OpenOptions::default())
                    .unwrap();
            if !cfg!(feature = "ipc") {
                file = file.with_schema_hint(Arc::clone(hint)).unwrap();
            }
            file.scan(crate::reader::ScanOptions::new())
                .unwrap()
                .into_reader(bytes)
                .map(Result::unwrap)
                .collect()
        };

        let bloom = Some(crate::writer::BloomFilterOptions::default());
        let configs = [
            (
                "rle_dict_tiny_page",
                WriteOptions::new()
                    .with_dictionary(true)
                    .with_data_page_bytes(16)
                    .with_statistics(StatisticsLevel::Page)
                    .with_bloom_filter(bloom)
                    .with_bloom_filter_for_dictionary(true),
            ),
            (
                "plain_tiny_page",
                WriteOptions::new()
                    .with_dictionary(false)
                    .with_encoding(Encoding::PLAIN)
                    .with_data_page_bytes(16)
                    .with_statistics(StatisticsLevel::Page)
                    .with_bloom_filter(bloom),
            ),
            (
                "dlba",
                WriteOptions::new()
                    .with_dictionary(false)
                    .with_encoding(Encoding::DELTA_LENGTH_BYTE_ARRAY)
                    .with_data_page_bytes(16)
                    .with_statistics(StatisticsLevel::Page)
                    .with_bloom_filter(bloom),
            ),
            (
                "dba",
                WriteOptions::new()
                    .with_dictionary(false)
                    .with_encoding(Encoding::DELTA_BYTE_ARRAY)
                    .with_data_page_bytes(16)
                    .with_statistics(StatisticsLevel::Page)
                    .with_bloom_filter(bloom),
            ),
        ];

        // 1. Flat Utf8View and BinaryView with empty buffers + OOB garbage NULL slot,
        //    mixed inline/long + all-0xFF NULL slot, and non-byte-aligned slicing.
        let sv_minimal = StringViewArray::from(raw_view_array(
            DataType::Utf8View,
            &[inline_ok, oob_buf],
            vec![],
            Some(&[true, false]),
        ));
        let bv_minimal = BinaryViewArray::from(raw_view_array(
            DataType::BinaryView,
            &[inline_ok, all_ff],
            vec![],
            Some(&[true, false]),
        ));
        let sv_mixed = StringViewArray::from(raw_view_array(
            DataType::Utf8View,
            &[
                all_ff, oob_buf, inline_ok, oob_buf, long_view, all_ff, inline_ok, oob_buf,
                long_view, all_ff,
            ],
            vec![Buffer::from_slice_ref(long_str)],
            Some(&[
                false, false, true, false, true, false, true, false, true, false,
            ]),
        ));
        // Slice at offset 3 (non-byte-aligned) and take 6 elements.
        let sv_sliced = sv_mixed.slice(3, 6);

        for (label, schema, batch, expected) in [
            (
                "minimal_utf8_and_binary",
                Arc::new(Schema::new(vec![
                    Field::new("sv", DataType::Utf8View, true),
                    Field::new("bv", DataType::BinaryView, true),
                ])),
                RecordBatch::try_new(
                    Arc::new(Schema::new(vec![
                        Field::new("sv", DataType::Utf8View, true),
                        Field::new("bv", DataType::BinaryView, true),
                    ])),
                    vec![Arc::new(sv_minimal) as ArrayRef, Arc::new(bv_minimal)],
                )
                .unwrap(),
                vec![Some("ok"), None],
            ),
            (
                "sliced_mixed_utf8",
                Arc::new(Schema::new(vec![Field::new(
                    "sv",
                    DataType::Utf8View,
                    true,
                )])),
                RecordBatch::try_new(
                    Arc::new(Schema::new(vec![Field::new(
                        "sv",
                        DataType::Utf8View,
                        true,
                    )])),
                    vec![Arc::new(sv_sliced) as ArrayRef],
                )
                .unwrap(),
                vec![
                    None,
                    Some("a_long_out_of_line_string_value"),
                    None,
                    Some("ok"),
                    None,
                    Some("a_long_out_of_line_string_value"),
                ],
            ),
        ] {
            for (cfg_name, opts) in &configs {
                let mut w = ParquetWriter::try_new_with(
                    Vec::new(),
                    Arc::clone(&schema),
                    opts.clone().with_embed_arrow_schema(true),
                )
                .unwrap();
                w.write(&batch).unwrap();
                let (_, bytes) = w.finish_into_inner().unwrap();
                let back = read_all(bytes, &schema);
                let got: Vec<Option<&str>> = back
                    .iter()
                    .flat_map(|b| {
                        let arr = b.column(0).as_string_view();
                        (0..arr.len()).map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
                    })
                    .collect();
                assert_eq!(got, expected, "{label}/{cfg_name}");
                if schema.fields().len() == 2 {
                    let got_bin: Vec<Option<&[u8]>> = back
                        .iter()
                        .flat_map(|b| {
                            let arr = b.column(1).as_binary_view();
                            (0..arr.len()).map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
                        })
                        .collect();
                    assert_eq!(got_bin, vec![Some(b"ok".as_slice()), None]);
                }
            }
        }

        // 2. Struct with non-nullable Utf8View child whose slot under a NULL Struct row is garbage.
        let child_non_null = StringViewArray::from(raw_view_array(
            DataType::Utf8View,
            &[inline_ok, all_ff],
            vec![],
            None,
        ));
        let st_fields = Fields::from(vec![Field::new("s", DataType::Utf8View, false)]);
        let st_arr = StructArray::try_new(
            st_fields.clone(),
            vec![Arc::new(child_non_null.clone()) as ArrayRef],
            Some(NullBuffer::from(vec![true, false])),
        )
        .unwrap();
        let st_schema = Arc::new(Schema::new(vec![Field::new(
            "st",
            DataType::Struct(st_fields),
            true,
        )]));
        let st_batch =
            RecordBatch::try_new(Arc::clone(&st_schema), vec![Arc::new(st_arr)]).unwrap();
        let mut w = ParquetWriter::try_new_with(
            Vec::new(),
            Arc::clone(&st_schema),
            WriteOptions::new().with_embed_arrow_schema(true),
        )
        .unwrap();
        w.write(&st_batch).unwrap();
        let (_, st_bytes) = w.finish_into_inner().unwrap();
        let st_back = read_all(st_bytes, &st_schema);
        let got_st = st_back[0].column(0).as_struct();
        assert!(!got_st.is_null(0));
        assert!(got_st.is_null(1));
        assert_eq!(got_st.column(0).as_string_view().value(0), "ok");

        // 3. List with non-nullable Utf8View child whose unreachable slot under a NULL list is garbage.
        let list_item = Arc::new(Field::new("item", DataType::Utf8View, false));
        let list_arr = ListArray::try_new(
            Arc::clone(&list_item),
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 2])),
            Arc::new(child_non_null.clone()),
            Some(NullBuffer::from(vec![true, false])),
        )
        .unwrap();
        let list_schema = Arc::new(Schema::new(vec![Field::new(
            "xs",
            DataType::List(list_item),
            true,
        )]));
        let list_batch =
            RecordBatch::try_new(Arc::clone(&list_schema), vec![Arc::new(list_arr)]).unwrap();
        let mut w = ParquetWriter::try_new_with(
            Vec::new(),
            Arc::clone(&list_schema),
            WriteOptions::new().with_embed_arrow_schema(true),
        )
        .unwrap();
        w.write(&list_batch).unwrap();
        let (_, list_bytes) = w.finish_into_inner().unwrap();
        let list_back = read_all(list_bytes, &list_schema);
        let got_list = list_back[0].column(0).as_list::<i32>();
        assert!(!got_list.is_null(0));
        assert!(got_list.is_null(1));
        assert_eq!(got_list.value(0).as_string_view().value(0), "ok");

        // 4. Dictionary<Int32, Utf8View>:
        //    (a) nullable dict values with garbage in NULL dict value slot -> Ok
        //    (b) non-nullable dict values with garbage in unreferenced slot -> Ok on batch 1,
        //        and batch 2 sharing the SAME dict values referencing the garbage slot -> Err!
        let dict_vals_nullable: ArrayRef = Arc::new(StringViewArray::from(raw_view_array(
            DataType::Utf8View,
            &[inline_ok, oob_buf],
            vec![],
            Some(&[true, false]),
        )));
        let dict_a = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![Some(0), Some(1), None]),
            dict_vals_nullable,
        )
        .unwrap();
        let dict_schema = Arc::new(Schema::new(vec![Field::new(
            "d",
            dict_a.data_type().clone(),
            true,
        )]));
        let dict_batch_a =
            RecordBatch::try_new(Arc::clone(&dict_schema), vec![Arc::new(dict_a)]).unwrap();
        for (_, opts) in &configs {
            let mut w = ParquetWriter::try_new_with(
                Vec::new(),
                Arc::clone(&dict_schema),
                opts.clone().with_embed_arrow_schema(true),
            )
            .unwrap();
            w.write(&dict_batch_a).unwrap();
            let (_, bytes) = w.finish_into_inner().unwrap();
            let back = read_all(bytes, &dict_schema);
            assert_eq!(back[0].num_rows(), 3);
        }

        let shared_dict_vals: ArrayRef = Arc::new(child_non_null);
        let dict_b1 = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![Some(0), None]),
            Arc::clone(&shared_dict_vals),
        )
        .unwrap();
        let dict_b2_bad = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![Some(1)]),
            Arc::clone(&shared_dict_vals),
        )
        .unwrap();
        let mut w = ParquetWriter::try_new_with(
            Vec::new(),
            Arc::clone(&dict_schema),
            WriteOptions::new().with_embed_arrow_schema(true),
        )
        .unwrap();
        w.write(&RecordBatch::try_new(Arc::clone(&dict_schema), vec![Arc::new(dict_b1)]).unwrap())
            .unwrap();
        assert!(
            w.write(
                &RecordBatch::try_new(Arc::clone(&dict_schema), vec![Arc::new(dict_b2_bad)])
                    .unwrap()
            )
            .is_err(),
            "batch 2 referencing garbage slot in shared dict must fail"
        );

        // 5. RunEndEncoded<Int16, Utf8View> with garbage in NULL run value slot.
        let ree_vals = StringViewArray::from(raw_view_array(
            DataType::Utf8View,
            &[inline_ok, oob_buf],
            vec![],
            Some(&[true, false]),
        ));
        let ree_ends = Int16Array::from(vec![2, 4]);
        let ree_arr = RunArray::<Int16Type>::try_new(&ree_ends, &ree_vals).unwrap();
        let ree_schema = Arc::new(Schema::new(vec![Field::new(
            "r",
            ree_arr.data_type().clone(),
            true,
        )]));
        let mut w = ParquetWriter::try_new_with(
            Vec::new(),
            Arc::clone(&ree_schema),
            WriteOptions::new().with_embed_arrow_schema(true),
        )
        .unwrap();
        w.write(&RecordBatch::try_new(Arc::clone(&ree_schema), vec![Arc::new(ree_arr)]).unwrap())
            .unwrap();
        let (_, ree_bytes) = w.finish_into_inner().unwrap();
        let ree_back = read_all(ree_bytes, &ree_schema);
        assert_eq!(ree_back[0].num_rows(), 4);

        // 6. Negative controls: garbage in a NON-NULL slot must still be rejected.
        for (label, bad_view) in [("oob_buf", oob_buf), ("all_ff", all_ff)] {
            let bad_arr = StringViewArray::from(raw_view_array(
                DataType::Utf8View,
                &[inline_ok, bad_view],
                vec![],
                Some(&[true, true]),
            ));
            let bad_schema = Arc::new(Schema::new(vec![Field::new(
                "sv",
                DataType::Utf8View,
                true,
            )]));
            let bad_batch =
                RecordBatch::try_new(Arc::clone(&bad_schema), vec![Arc::new(bad_arr)]).unwrap();
            let mut w = ParquetWriter::try_new(Vec::new(), bad_schema).unwrap();
            assert!(
                w.write(&bad_batch).is_err(),
                "non-null garbage view ({label}) must be rejected"
            );
        }
    }

    #[cfg(feature = "reader")]
    #[test]
    fn boolean_columns_omit_bloom_filters_across_shapes_while_preserving_other_columns() {
        use arrow_array::types::{Int8Type, Int16Type};
        use arrow_array::{
            ArrayRef, BooleanArray, DictionaryArray, Int8Array, Int16Array, Int32Array, ListArray,
            RunArray, StructArray,
        };
        use arrow_buffer::{OffsetBuffer, ScalarBuffer};
        use arrow_schema::Fields;
        use par1_format::metadata::{MetadataOptions, decode_footer};
        use par1_format::schema::ColumnPath;
        use par1_format::types::PhysicalType;
        use par1_writer::ColumnOptions;

        let id: ArrayRef = Arc::new(Int32Array::from(vec![10, 20, 30, 40]));
        let flag_req: ArrayRef = Arc::new(BooleanArray::from(vec![true, false, true, true]));
        let flag_opt: ArrayRef = Arc::new(BooleanArray::from(vec![
            Some(true),
            None,
            Some(false),
            Some(true),
        ]));
        let dict_bool: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(
                Int8Array::from(vec![Some(0), Some(1), None, Some(0)]),
                Arc::new(BooleanArray::from(vec![true, false])),
            )
            .unwrap(),
        );
        let ree_bool: ArrayRef = Arc::new(
            RunArray::<Int16Type>::try_new(
                &Int16Array::from(vec![2, 4]),
                &BooleanArray::from(vec![Some(true), None]),
            )
            .unwrap(),
        );
        let st_fields = Fields::from(vec![
            Field::new("b", DataType::Boolean, true),
            Field::new("n", DataType::Int32, false),
        ]);
        let st: ArrayRef = Arc::new(
            StructArray::try_new(
                st_fields.clone(),
                vec![Arc::clone(&flag_opt), Arc::clone(&id)],
                None,
            )
            .unwrap(),
        );
        let list_elem = Arc::new(Field::new("element", DataType::Boolean, true));
        let list_bool: ArrayRef = Arc::new(
            ListArray::try_new(
                Arc::clone(&list_elem),
                OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 2, 3, 4])),
                Arc::clone(&flag_opt),
                None,
            )
            .unwrap(),
        );

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("flag_req", DataType::Boolean, false),
            Field::new("flag_opt", DataType::Boolean, true),
            Field::new("dict_bool", dict_bool.data_type().clone(), true),
            Field::new("ree_bool", ree_bool.data_type().clone(), true),
            Field::new("st", DataType::Struct(st_fields), false),
            Field::new("list_bool", DataType::List(list_elem), false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![id, flag_req, flag_opt, dict_bool, ree_bool, st, list_bool],
        )
        .unwrap();

        let bloom = Some(crate::writer::BloomFilterOptions::default());
        for (label, opts) in [
            (
                "file_wide_bloom_and_distinct",
                WriteOptions::new()
                    .with_bloom_filter(bloom)
                    .with_bloom_filter_for_dictionary(true)
                    .with_row_group_distinct_counts(true),
            ),
            (
                "per_column_explicit_bool_bloom",
                WriteOptions::new()
                    .with_column(
                        ColumnPath::from("id"),
                        ColumnOptions::new().with_bloom_filter(bloom),
                    )
                    .with_column(
                        ColumnPath::from("flag_req"),
                        ColumnOptions::new().with_bloom_filter(bloom),
                    )
                    .with_column(
                        ColumnPath::from("flag_opt"),
                        ColumnOptions::new().with_bloom_filter(bloom),
                    )
                    .with_column(
                        ColumnPath::from("dict_bool"),
                        ColumnOptions::new().with_bloom_filter(bloom),
                    )
                    .with_column(
                        ColumnPath::from("ree_bool"),
                        ColumnOptions::new().with_bloom_filter(bloom),
                    )
                    .with_column(
                        ColumnPath::from(vec!["st".into(), "b".into()]),
                        ColumnOptions::new().with_bloom_filter(bloom),
                    )
                    .with_column(
                        ColumnPath::from(vec!["st".into(), "n".into()]),
                        ColumnOptions::new().with_bloom_filter(bloom),
                    )
                    .with_column(
                        ColumnPath::from(vec!["list_bool".into(), "list".into(), "element".into()]),
                        ColumnOptions::new().with_bloom_filter(bloom),
                    )
                    .with_bloom_filter_for_dictionary(true),
            ),
        ] {
            let mut w = ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();
            w.write(&batch).unwrap();
            let (_, bytes) = w.finish_into_inner().unwrap();

            let footer = decode_footer(&bytes, &MetadataOptions::new()).unwrap();
            let rg = footer.row_group(0);
            for col_idx in 0..footer.schema().num_columns() {
                let descr = footer.schema().column(col_idx);
                let chunk = rg.column(col_idx);
                if descr.physical_type() == PhysicalType::BOOLEAN {
                    assert!(
                        chunk.bloom_filter_offset().is_none(),
                        "{label}: BOOLEAN col {} unexpectedly wrote bloom_filter_offset",
                        descr.path()
                    );
                    assert!(
                        chunk.bloom_filter_length().is_none(),
                        "{label}: BOOLEAN col {} unexpectedly wrote bloom_filter_length",
                        descr.path()
                    );
                } else {
                    assert!(
                        chunk.bloom_filter_offset().is_some(),
                        "{label}: non-BOOLEAN col {} missing bloom_filter_offset",
                        descr.path()
                    );
                    assert!(
                        chunk.bloom_filter_length().is_some(),
                        "{label}: non-BOOLEAN col {} missing bloom_filter_length",
                        descr.path()
                    );
                }
            }
            if label == "file_wide_bloom_and_distinct" {
                assert_eq!(rg.column(1).statistics().unwrap().distinct_count(), Some(2));
            }

            // Read back cleanly via par1-arrow.
            let bytes = bytes::Bytes::from(bytes);
            let file =
                crate::reader::ParquetFile::open(&bytes, crate::reader::OpenOptions::default())
                    .unwrap();
            let got: Vec<RecordBatch> = file
                .scan(crate::reader::ScanOptions::new())
                .unwrap()
                .into_reader(bytes)
                .map(Result::unwrap)
                .collect();
            assert_eq!(got.len(), 1);
            assert_eq!(got[0].num_rows(), 4);
        }
    }
}
