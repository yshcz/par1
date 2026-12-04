//! [`ArrowWriter`], [`ArrowWriterOptions`] and [`FileWriter`] with
//! `parquet`'s types: the writers of `par1_arrow::writer`, made from `parquet`'s
//! properties and schema, returning `parquet`'s metadata.

use std::io::Write;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use par1_arrow::schema::arrow_to_parquet_schema;
use parquet::errors::Result;
use parquet::file::metadata::{KeyValue, ParquetMetaData, RowGroupMetaData};
use parquet::file::properties::WriterProperties;
use parquet::schema::types::{SchemaDescPtr, SchemaDescriptor};

use crate::column::{ColumnEncoder, EncodedChunk};
use crate::errors::error_to_parquet;
use crate::metadata::{
    key_value_from_parquet, parquet_metadata_to_parquet_with_schema, row_group_to_parquet,
};
use crate::properties::writer_properties_from_parquet;
use crate::schema::{schema_descriptor_from_parquet, schema_descriptor_to_parquet};

/// Options for [`ArrowWriter`] and [`FileWriter`] beyond
/// [`WriterProperties`]: [`par1_arrow::writer::ParquetWriterOptions`] with
/// `parquet`'s properties and schema.
#[derive(Debug, Clone, Default)]
pub struct ArrowWriterOptions {
    properties: WriterProperties,
    skip_arrow_metadata: bool,
    schema_root: Option<String>,
    schema_descr: Option<SchemaDescriptor>,
}

impl ArrowWriterOptions {
    /// Default options: default properties, with the embedded Arrow schema.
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
    /// `"arrow_schema"`).
    pub fn with_schema_root(self, schema_root: String) -> Self {
        Self {
            schema_root: Some(schema_root),
            ..self
        }
    }

    /// Sets an explicit Parquet schema instead of converting from the Arrow
    /// schema. Its leaf columns must match those of the Arrow schema in order.
    pub fn with_parquet_schema(self, schema_descr: SchemaDescriptor) -> Self {
        Self {
            schema_descr: Some(schema_descr),
            ..self
        }
    }
}

/// The native options of a file of the Arrow `schema`, and its Parquet
/// schema in `parquet`'s form.
///
/// The Parquet schema comes first, from the explicit one or from the Arrow
/// schema with the `coerce_types` of `parquet`'s properties, as the native
/// writer would derive it; the properties are resolved for its leaves.
fn native_options(
    schema: &SchemaRef,
    options: ArrowWriterOptions,
) -> par1_format::errors::Result<(par1_arrow::writer::ParquetWriterOptions, SchemaDescPtr)> {
    let (native, parquet) = match options.schema_descr {
        Some(parquet) => (schema_descriptor_from_parquet(&parquet)?, Arc::new(parquet)),
        None => {
            let native = arrow_to_parquet_schema(
                schema,
                options.properties.coerce_types(),
                options.schema_root.as_deref(),
            )?;
            let parquet = Arc::new(schema_descriptor_to_parquet(&native)?);
            (native, parquet)
        }
    };
    let props = writer_properties_from_parquet(&options.properties, &parquet)?;
    let options = par1_arrow::writer::ParquetWriterOptions::new()
        .with_properties(props)
        .with_skip_arrow_metadata(options.skip_arrow_metadata)
        .with_parquet_schema(native);
    Ok((options, parquet))
}

fn options(props: Option<WriterProperties>) -> ArrowWriterOptions {
    ArrowWriterOptions::new().with_properties(props.unwrap_or_default())
}

/// [`par1_arrow::writer::FileWriter`] with `parquet`'s types: assembles a
/// Parquet file from [`EncodedChunk`]s, one row group at a time.
///
/// For callers that encode columns themselves, for example the columns of
/// several row groups in parallel: create the encoders with
/// [`Self::column_encoders`], and for each row group call
/// [`Self::start_row_group`], [`Self::append_chunk`] with the chunk of every
/// column in order, and [`Self::close_row_group`]. The file has the schema,
/// embedded Arrow schema and footer of one written by [`ArrowWriter`].
///
/// The properties and schema are converted on creation and the metadata on
/// [`Self::close`]; nothing is converted per row group or chunk. Its states
/// are those of [`par1_arrow::writer::FileWriter`], which it calls.
pub struct FileWriter<W: Write> {
    inner: par1_arrow::writer::FileWriter<W>,
    schema: SchemaDescPtr,
}

impl<W: Write> std::fmt::Debug for FileWriter<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileWriter")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl<W: Write> FileWriter<W> {
    /// Creates a writer of a file with the Arrow `schema` to `sink`, with
    /// default properties if `props` is `None`, and writes the leading magic.
    ///
    /// Returns [`ParquetError::NYI`](parquet::errors::ParquetError::NYI) for
    /// properties that this writer does not support.
    pub fn try_new(sink: W, schema: SchemaRef, props: Option<WriterProperties>) -> Result<Self> {
        Self::try_new_with_options(sink, schema, options(props))
    }

    /// [`Self::try_new`] with [`ArrowWriterOptions`].
    pub fn try_new_with_options(
        sink: W,
        schema: SchemaRef,
        options: ArrowWriterOptions,
    ) -> Result<Self> {
        let (options, parquet) = native_options(&schema, options).map_err(error_to_parquet)?;
        let inner = par1_arrow::writer::FileWriter::try_new_with_options(sink, schema, options)
            .map_err(error_to_parquet)?;
        Ok(Self {
            inner,
            schema: parquet,
        })
    }

    /// Creates an encoder for each leaf column of the file, in column order.
    ///
    /// Returns [`ParquetError::NYI`](parquet::errors::ParquetError::NYI) for
    /// column types and properties that this writer does not support.
    pub fn column_encoders(&self) -> Result<Vec<ColumnEncoder>> {
        let encoders = self.inner.column_encoders().map_err(error_to_parquet)?;
        Ok(ColumnEncoder::wrap(encoders, &self.schema))
    }

    /// Starts the next row group. The previous one must be closed.
    pub fn start_row_group(&mut self) -> Result<()> {
        self.inner.start_row_group().map_err(error_to_parquet)
    }

    /// Writes `chunk` as the next column chunk of the open row group.
    ///
    /// Afterwards, hand the chunk back with [`ColumnEncoder::recycle`] to
    /// reuse its buffers. Returns an error, leaving the row group and the
    /// chunk unchanged, if `chunk` is not of the next column (see
    /// [`ColumnEncoder::try_new`]), has a different number of rows than the
    /// other chunks of the row group, or was appended already.
    pub fn append_chunk(&mut self, chunk: &mut EncodedChunk) -> Result<()> {
        self.inner
            .append_chunk(&mut chunk.inner)
            .map_err(error_to_parquet)
    }

    /// Closes the open row group, which must have a chunk for every column.
    pub fn close_row_group(&mut self) -> Result<()> {
        self.inner.close_row_group().map_err(error_to_parquet)
    }

    /// Adds a key-value pair to the footer, after those of the
    /// [`WriterProperties`] and the embedded Arrow schema. Ignored after an
    /// error left the file incomplete.
    pub fn append_key_value_metadata(&mut self, kv: KeyValue) {
        self.inner
            .append_key_value_metadata(key_value_from_parquet(&kv));
    }

    /// Writes the bloom filters not written yet, the page indexes and the
    /// footer, flushes the sink, and returns the file metadata, with the page
    /// index. The open row group, if any, must be closed first.
    pub fn close(self) -> Result<ParquetMetaData> {
        let metadata = self.inner.close().map_err(error_to_parquet)?;
        parquet_metadata_to_parquet_with_schema(&metadata, &self.schema).map_err(error_to_parquet)
    }
}

/// [`par1_arrow::writer::ParquetWriter`] with `parquet`'s types: writes Arrow
/// [`RecordBatch`]es to a Parquet file, with the signatures of
/// `parquet::arrow::ArrowWriter` (all its methods but
/// `into_serialized_writer`, and no `RecordBatchWriter` impl; see the
/// [crate docs](crate#writers)).
///
/// The file is the one the native writer writes with the converted
/// properties (see [`writer_properties_from_parquet`]); see
/// [`par1_arrow::writer::ParquetWriter`] for how it compares with the file of
/// `parquet::arrow::ArrowWriter`. The properties and schema are converted on
/// creation, each row group's metadata once when it is flushed, and the file
/// metadata on [`Self::finish`] or [`Self::close`]; batches and values are
/// not converted.
///
/// Its states, and the two deliberate differences from `parquet`'s writer
/// (after [`Self::finish`], [`Self::into_inner`] returns the sink and
/// [`Self::flushed_row_groups`] still lists the row groups), are those of
/// [`par1_arrow::writer::ParquetWriter`], which it calls.
pub struct ArrowWriter<W: Write> {
    inner: par1_arrow::writer::ParquetWriter<W>,
    schema: SchemaDescPtr,
    /// `parquet`'s form of the row groups the native writer has flushed, or
    /// after a successful [`Self::finish`] those of the footer.
    row_groups: Vec<RowGroupMetaData>,
}

impl<W: Write> std::fmt::Debug for ArrowWriter<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArrowWriter")
            .field("inner", &self.inner)
            .field("row_groups", &self.row_groups.len())
            .finish_non_exhaustive()
    }
}

impl<W: Write> ArrowWriter<W> {
    /// Creates a writer of `schema` to `sink`, with default properties if
    /// `props` is `None`.
    ///
    /// Returns [`ParquetError::NYI`](parquet::errors::ParquetError::NYI) for
    /// column types and properties that this writer does not support.
    pub fn try_new(sink: W, schema: SchemaRef, props: Option<WriterProperties>) -> Result<Self> {
        Self::try_new_with_options(sink, schema, options(props))
    }

    /// [`Self::try_new`] with [`ArrowWriterOptions`].
    pub fn try_new_with_options(
        sink: W,
        schema: SchemaRef,
        options: ArrowWriterOptions,
    ) -> Result<Self> {
        let (options, parquet) = native_options(&schema, options).map_err(error_to_parquet)?;
        let inner = par1_arrow::writer::ParquetWriter::try_new_with_options(sink, schema, options)
            .map_err(error_to_parquet)?;
        Ok(Self {
            inner,
            schema: parquet,
            row_groups: Vec::new(),
        })
    }

    /// The metadata of the row groups written so far, converted when each
    /// was written.
    pub fn flushed_row_groups(&self) -> &[RowGroupMetaData] {
        &self.row_groups
    }

    /// Estimated memory, in bytes, that the buffered rows take in the column
    /// encoders: their encoded pages and dictionaries, and bloom filters.
    pub fn memory_size(&self) -> usize {
        self.inner.memory_size()
    }

    /// Estimated encoded size, in bytes, of the buffered rows, which the
    /// next row group holds.
    pub fn in_progress_size(&self) -> usize {
        self.inner.in_progress_size()
    }

    /// The number of buffered rows, which the next row group holds.
    pub fn in_progress_rows(&self) -> usize {
        self.inner.in_progress_rows()
    }

    /// Bytes of the file written so far, including bytes not yet passed to
    /// the sink.
    pub fn bytes_written(&self) -> usize {
        self.inner.bytes_written()
    }

    /// Adds a key-value pair to the footer, after those of the
    /// [`WriterProperties`] and the embedded Arrow schema. Ignored once the
    /// footer was written or an error left the file incomplete.
    pub fn append_key_value_metadata(&mut self, kv: KeyValue) {
        self.inner
            .append_key_value_metadata(key_value_from_parquet(&kv));
    }

    /// The sink, which may not have received every written byte yet.
    pub fn inner(&self) -> &W {
        self.inner.inner()
    }

    /// The sink. Writing to it directly corrupts the file; use
    /// [`Self::write_all`] instead.
    pub fn inner_mut(&mut self) -> &mut W {
        self.inner.inner_mut()
    }

    /// Writes `buf` to the file after the row groups written so far, for
    /// data that Parquet readers skip, such as custom indexes.
    pub fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        self.inner.write_all(buf)
    }

    /// Passes the written bytes to the sink and flushes it. Buffered rows
    /// stay buffered; see [`Self::flush`].
    pub fn sync(&mut self) -> std::io::Result<()> {
        self.inner.sync()
    }

    /// Encodes `batch`, closing row groups when they reach
    /// [`WriterProperties::max_row_group_row_count`] rows or their estimated
    /// encoded size reaches [`WriterProperties::max_row_group_bytes`].
    pub fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        let result = self.inner.write(batch);
        self.convert_flushed(result)
    }

    /// Writes the buffered rows as a row group. Does nothing if no rows are
    /// buffered.
    pub fn flush(&mut self) -> Result<()> {
        let result = self.inner.flush();
        self.convert_flushed(result)
    }

    /// Writes the buffered rows and the file footer, and returns the file
    /// metadata, with the page index.
    pub fn close(self) -> Result<ParquetMetaData> {
        let metadata = self.inner.close().map_err(error_to_parquet)?;
        parquet_metadata_to_parquet_with_schema(&metadata, &self.schema).map_err(error_to_parquet)
    }

    /// [`Self::close`], without consuming the writer. Afterwards the writer
    /// is *Finished*, or *Failed* if this returns an error; see the states
    /// of [`par1_arrow::writer::ParquetWriter`].
    pub fn finish(&mut self) -> Result<ParquetMetaData> {
        let metadata = match self.inner.finish() {
            Ok(metadata) => metadata,
            Err(e) => return self.convert_flushed(Err(e)),
        };
        let metadata = parquet_metadata_to_parquet_with_schema(&metadata, &self.schema)
            .map_err(error_to_parquet)?;
        // The footer added the locations of the indexes and bloom filters.
        self.row_groups = metadata.row_groups().to_vec();
        Ok(metadata)
    }

    /// Writes the buffered rows and the file footer, unless a successful
    /// [`Self::finish`] did, and returns the sink. Returns an error if an
    /// earlier error left the file incomplete.
    pub fn into_inner(self) -> Result<W> {
        self.inner.into_inner().map_err(error_to_parquet)
    }

    /// Converts the row groups the native writer flushed since the last
    /// call, then returns `result` converted, or else an error of the
    /// conversion.
    fn convert_flushed<T>(&mut self, result: par1_format::errors::Result<T>) -> Result<T> {
        let flushed = self.inner.flushed_row_groups();
        let converted = flushed
            .get(self.row_groups.len()..)
            .unwrap_or_default()
            .iter()
            .try_for_each(|row_group| {
                self.row_groups
                    .push(row_group_to_parquet(row_group, &self.schema)?);
                Ok(())
            });
        let value = result.map_err(error_to_parquet)?;
        converted.map_err(error_to_parquet)?;
        Ok(value)
    }
}
