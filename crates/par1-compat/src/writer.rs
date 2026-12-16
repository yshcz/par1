//! [`ArrowWriter`], [`ArrowWriterOptions`] and [`FileWriter`] with
//! `parquet`'s types: compatibility wrappers over `par1_arrow::writer` and
//! `par1_writer::file::FileFramer`, accepting `parquet`'s properties and schema
//! and returning `parquet`'s metadata.

use std::io::Write;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use par1_arrow::schema::{arrow_to_parquet_schema, embed_arrow_schema};
use par1_arrow::writer::WriteOptions;
use par1_arrow::writer::file::{FileFramer, FramerOptions};
use parquet::errors::{ParquetError, Result};
use parquet::file::metadata::{KeyValue, ParquetMetaData, RowGroupMetaData};
use parquet::file::properties::WriterProperties;
use parquet::schema::types::{SchemaDescPtr, SchemaDescriptor};

use crate::column::{ColumnEncoder, EncodedChunk};
use crate::errors::error_to_parquet;
use crate::metadata::{
    key_value_from_parquet, parquet_metadata_to_parquet_with_schema, row_group_to_parquet,
};
use crate::properties::write_options_from_parquet;
use crate::schema::{schema_descriptor_from_parquet, schema_descriptor_to_parquet};

/// Options for [`ArrowWriter`] and [`FileWriter`] beyond
/// [`WriterProperties`]: matches `parquet::arrow::arrow_writer::ArrowWriterOptions`.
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

/// Converts [`ArrowWriterOptions`] into native [`WriteOptions`] and `parquet`'s
/// [`SchemaDescriptor`].
fn native_options(
    schema: &SchemaRef,
    options: ArrowWriterOptions,
) -> par1_format::errors::Result<(
    WriteOptions,
    par1_format::schema::SchemaDescriptor,
    SchemaDescPtr,
)> {
    let (native_schema, parquet) = match options.schema_descr {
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
    let native_opts = write_options_from_parquet(&options.properties, &parquet)?
        .with_embed_arrow_schema(!options.skip_arrow_metadata)
        .with_parquet_schema(native_schema.clone());
    Ok((native_opts, native_schema, parquet))
}

fn default_options(props: Option<WriterProperties>) -> ArrowWriterOptions {
    ArrowWriterOptions::new().with_properties(props.unwrap_or_default())
}

/// Assembles a Parquet file from [`EncodedChunk`]s, one row group at a time,
/// using `parquet`'s properties, schema, and metadata types.
pub struct FileWriter<W: Write> {
    framer: FileFramer<W>,
    arrow_schema: SchemaRef,
    options: WriteOptions,
    schema: SchemaDescPtr,
}

impl<W: Write> std::fmt::Debug for FileWriter<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileWriter")
            .field("framer", &self.framer)
            .finish_non_exhaustive()
    }
}

impl<W: Write> FileWriter<W> {
    /// Creates a writer of a file with the Arrow `schema` to `sink`, with
    /// default properties if `props` is `None`, and writes the leading magic.
    pub fn try_new(sink: W, schema: SchemaRef, props: Option<WriterProperties>) -> Result<Self> {
        Self::try_new_with_options(sink, schema, default_options(props))
    }

    /// [`Self::try_new`] with [`ArrowWriterOptions`].
    pub fn try_new_with_options(
        sink: W,
        schema: SchemaRef,
        options: ArrowWriterOptions,
    ) -> Result<Self> {
        let (native_opts, native_schema, parquet) =
            native_options(&schema, options).map_err(error_to_parquet)?;
        let mut key_value_metadata = (!native_opts.key_value_metadata().is_empty())
            .then(|| native_opts.key_value_metadata().to_vec());
        if native_opts.embed_arrow_schema() {
            embed_arrow_schema(&schema, &mut key_value_metadata);
        }
        let sorting = native_opts.sorting_columns();
        let framer_options = FramerOptions {
            writer_version: par1_writer::compat::options(par1_arrow::writer::compat::options(
                &native_opts,
            ))
            .file_version,
            created_by: native_opts.created_by().to_string(),
            key_value_metadata,
            sorting_columns: (!sorting.is_empty()).then(|| sorting.to_vec()),
            bloom_filter_position: native_opts.bloom_filter_position(),
            offset_index_disabled: !native_opts.offset_index(),
            write_path_in_schema: native_opts.write_path_in_schema(),
        };
        let framer = FileFramer::try_new(sink, Arc::new(native_schema), framer_options)
            .map_err(error_to_parquet)?;
        Ok(Self {
            framer,
            arrow_schema: schema,
            options: native_opts,
            schema: parquet,
        })
    }

    /// Creates an encoder for each leaf column of the file, in column order.
    pub fn column_encoders(&self) -> Result<Vec<ColumnEncoder>> {
        let encoders = par1_arrow::writer::ColumnEncoder::try_new_for_schema(
            &self.arrow_schema,
            self.framer.schema_descr(),
            &self.options,
        )
        .map_err(error_to_parquet)?;
        Ok(ColumnEncoder::wrap(encoders, &self.schema))
    }

    /// Starts the next row group. The previous one must be closed.
    pub fn start_row_group(&mut self) -> Result<()> {
        self.framer.start_row_group().map_err(error_to_parquet)
    }

    /// Writes `chunk` as the next column chunk of the open row group.
    pub fn append_chunk(&mut self, chunk: &mut EncodedChunk) -> Result<()> {
        let inner = &mut chunk.inner;
        let close = inner
            .close_result()
            .ok_or_else(|| ParquetError::General("column chunk already appended".to_string()))?;
        let len = inner.slices().map(|s| s.len() as u64).sum();
        self.framer
            .check_chunk(len, close)
            .map_err(error_to_parquet)?;
        let close = inner.take_close().map_err(error_to_parquet)?;
        let slices: Vec<&[u8]> = inner.slices().collect();
        self.framer
            .append_chunk(&slices, close)
            .map_err(error_to_parquet)
    }

    /// Closes the open row group, which must have a chunk for every column.
    pub fn close_row_group(&mut self) -> Result<()> {
        self.framer.close_row_group().map_err(error_to_parquet)
    }

    /// Adds a key-value pair to the footer, after those of the
    /// [`WriterProperties`] and the embedded Arrow schema. Ignored after an
    /// error left the file incomplete.
    pub fn append_key_value_metadata(&mut self, kv: KeyValue) {
        self.framer
            .append_key_value_metadata(key_value_from_parquet(&kv));
    }

    /// Writes the bloom filters not written yet, the page indexes and the
    /// footer, flushes the sink, and returns the file metadata, with the page
    /// index. The open row group, if any, must be closed first.
    pub fn close(self) -> Result<ParquetMetaData> {
        let metadata = self.framer.close().map_err(error_to_parquet)?;
        parquet_metadata_to_parquet_with_schema(&metadata, &self.schema).map_err(error_to_parquet)
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "ArrowWriter spends its active lifetime in Open; Finished only holds the sink after finish()"
)]
enum CompatState<W> {
    Open(par1_arrow::writer::ParquetWriter<W>),
    Finished { sink: W, bytes_written: usize },
}

/// [`par1_arrow::writer::ParquetWriter`] with `parquet`'s types: writes Arrow
/// [`RecordBatch`]es to a Parquet file, with the signatures of
/// `parquet::arrow::ArrowWriter`.
pub struct ArrowWriter<W: Write> {
    state: Option<CompatState<W>>,
    schema: SchemaDescPtr,
    /// `parquet`'s form of the row groups the native writer has flushed, or
    /// after a successful [`Self::finish`] those of the footer.
    row_groups: Vec<RowGroupMetaData>,
}

impl<W: Write> std::fmt::Debug for ArrowWriter<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArrowWriter")
            .field(
                "finished",
                &matches!(self.state, Some(CompatState::Finished { .. })),
            )
            .field("row_groups", &self.row_groups.len())
            .finish_non_exhaustive()
    }
}

fn finished_err() -> ParquetError {
    ParquetError::General("the file was finished already".to_string())
}

impl<W: Write> ArrowWriter<W> {
    /// Creates a writer of `schema` to `sink`, with default properties if
    /// `props` is `None`.
    pub fn try_new(sink: W, schema: SchemaRef, props: Option<WriterProperties>) -> Result<Self> {
        Self::try_new_with_options(sink, schema, default_options(props))
    }

    /// [`Self::try_new`] with [`ArrowWriterOptions`].
    pub fn try_new_with_options(
        sink: W,
        schema: SchemaRef,
        options: ArrowWriterOptions,
    ) -> Result<Self> {
        let (native_opts, _, parquet) =
            native_options(&schema, options).map_err(error_to_parquet)?;
        let inner = par1_arrow::writer::ParquetWriter::try_new_with(sink, schema, native_opts)
            .map_err(error_to_parquet)?;
        Ok(Self {
            state: Some(CompatState::Open(inner)),
            schema: parquet,
            row_groups: Vec::new(),
        })
    }

    fn state_ref(&self) -> &CompatState<W> {
        self.state.as_ref().expect("compat writer state present")
    }

    fn state_mut(&mut self) -> &mut CompatState<W> {
        self.state.as_mut().expect("compat writer state present")
    }

    /// The metadata of the row groups written so far, converted when each
    /// was written.
    pub fn flushed_row_groups(&self) -> &[RowGroupMetaData] {
        &self.row_groups
    }

    /// Estimated memory, in bytes, that the buffered rows take in the column
    /// encoders: their encoded pages and dictionaries, and bloom filters.
    pub fn memory_size(&self) -> usize {
        match self.state_ref() {
            CompatState::Open(inner) => inner.metrics().memory_bytes,
            CompatState::Finished { .. } => 0,
        }
    }

    /// Estimated encoded size, in bytes, of the buffered rows, which the
    /// next row group holds.
    pub fn in_progress_size(&self) -> usize {
        match self.state_ref() {
            CompatState::Open(inner) => inner.metrics().estimated_row_group_bytes,
            CompatState::Finished { .. } => 0,
        }
    }

    /// The number of buffered rows, which the next row group holds.
    pub fn in_progress_rows(&self) -> usize {
        match self.state_ref() {
            CompatState::Open(inner) => inner.metrics().buffered_rows,
            CompatState::Finished { .. } => 0,
        }
    }

    /// Bytes of the file written so far, including bytes not yet passed to
    /// the sink.
    pub fn bytes_written(&self) -> usize {
        match self.state_ref() {
            CompatState::Open(inner) => inner.metrics().bytes_written as usize,
            CompatState::Finished { bytes_written, .. } => *bytes_written,
        }
    }

    /// Adds a key-value pair to the footer, after those of the
    /// [`WriterProperties`] and the embedded Arrow schema. Ignored once the
    /// footer was written or an error left the file incomplete.
    pub fn append_key_value_metadata(&mut self, kv: KeyValue) {
        if let CompatState::Open(inner) = self.state_mut() {
            inner.append_metadata(kv.key, kv.value);
        }
    }

    /// The sink, which may not have received every written byte yet.
    pub fn inner(&self) -> &W {
        match self.state_ref() {
            CompatState::Open(inner) => inner.inner(),
            CompatState::Finished { sink, .. } => sink,
        }
    }

    /// The sink. Writing to it directly corrupts the file; use
    /// [`Self::write_all`] instead.
    pub fn inner_mut(&mut self) -> &mut W {
        match self.state_mut() {
            CompatState::Open(inner) => {
                par1_writer::compat::inner_mut(par1_arrow::writer::compat::writer_mut(inner))
            }
            CompatState::Finished { sink, .. } => sink,
        }
    }

    /// Writes `buf` to the file after the row groups written so far, for
    /// data that Parquet readers skip, such as custom indexes.
    pub fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        match self.state_mut() {
            CompatState::Open(inner) => {
                par1_writer::compat::write_raw(par1_arrow::writer::compat::writer_mut(inner), buf)
                    .map_err(std::io::Error::from)
            }
            CompatState::Finished { .. } => Err(std::io::Error::other(finished_err().to_string())),
        }
    }

    /// Passes the written bytes to the sink and flushes it. Buffered rows
    /// stay buffered; see [`Self::flush`].
    pub fn sync(&mut self) -> std::io::Result<()> {
        match self.state_mut() {
            CompatState::Open(inner) => inner.flush().map_err(std::io::Error::from),
            CompatState::Finished { sink, .. } => sink.flush(),
        }
    }

    /// Encodes `batch`, closing row groups when configured limits are reached.
    pub fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        let CompatState::Open(inner) = self.state_mut() else {
            return Err(finished_err());
        };
        let result = inner.write(batch);
        self.convert_flushed(result)
    }

    /// Writes the buffered rows as a row group. Does nothing if no rows are
    /// buffered.
    pub fn flush(&mut self) -> Result<()> {
        let CompatState::Open(inner) = self.state_mut() else {
            return Err(finished_err());
        };
        let result = inner.flush_row_group();
        self.convert_flushed(result)
    }

    /// Writes the buffered rows and the file footer, and returns the file
    /// metadata, with the page index.
    pub fn close(mut self) -> Result<ParquetMetaData> {
        self.finish()
    }

    /// [`Self::close`], without consuming the writer.
    pub fn finish(&mut self) -> Result<ParquetMetaData> {
        let state = self.state.take().expect("compat writer state present");
        let CompatState::Open(inner) = state else {
            self.state = Some(state);
            return Err(finished_err());
        };
        let (native, schema) = par1_arrow::writer::compat::into_writer_parts(inner);
        match par1_writer::compat::finish_into_inner_or_self(native) {
            Ok((metadata, sink, bytes_written)) => {
                self.state = Some(CompatState::Finished {
                    sink,
                    bytes_written: bytes_written as usize,
                });
                let metadata = parquet_metadata_to_parquet_with_schema(&metadata, &self.schema)
                    .map_err(error_to_parquet)?;
                self.row_groups = metadata.row_groups().to_vec();
                Ok(metadata)
            }
            Err((err, native)) => {
                let inner = par1_arrow::writer::compat::from_writer_parts(native, schema);
                self.state = Some(CompatState::Open(inner));
                self.convert_flushed(Err(err))
            }
        }
    }

    /// Writes the buffered rows and the file footer, unless a successful
    /// [`Self::finish`] did, and returns the sink.
    pub fn into_inner(mut self) -> Result<W> {
        match self.state.take().expect("compat writer state present") {
            CompatState::Open(inner) => inner
                .finish_into_inner()
                .map(|(_, sink)| sink)
                .map_err(error_to_parquet),
            CompatState::Finished { sink, .. } => Ok(sink),
        }
    }

    fn convert_flushed<T>(&mut self, result: par1_format::errors::Result<T>) -> Result<T> {
        let Some(CompatState::Open(inner)) = self.state.as_ref() else {
            return result.map_err(error_to_parquet);
        };
        let flushed = inner.row_groups();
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
