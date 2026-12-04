//! Parquet writers and column encoders that accept Arrow input.

mod input;

use std::io::Write;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{Field, Schema, SchemaRef};

use crate::leaf::{incompatible, types_compatible};
use crate::schema::depth::check_depth;
use crate::schema::{arrow_to_parquet_schema, embed_arrow_schema};

pub use crate::LeafColumn;
pub use crate::arrow_to_ir::{
    field_from_arrow as ir_field, schema_from_arrow as ir_schema,
    type_from_arrow_checked as ir_data_type,
};
pub use input::InputAdapter;
pub use par1_writer::properties;
pub use par1_writer::{
    BloomFilterPosition, BloomFilterProperties, BloomFilterPropertiesBuilder, BrotliLevel,
    ColumnCloseResult, ColumnDescriptor, ColumnPath, Compression, CompressionCodec,
    DeltaBinaryPackedEncoderOptions, EnabledStatistics, EncodedChunk, Encoding, GzipLevel,
    KeyValue, ParquetError, ParquetMetaData, Result, RowGroupMetaData, SchemaDescriptor,
    SortingColumn, WriterProperties, WriterPropertiesBuilder, WriterVersion, ZstdLevel,
};

/// Options for Arrow writers beyond [`WriterProperties`].
#[derive(Debug, Clone, Default)]
pub struct ParquetWriterOptions {
    properties: WriterProperties,
    skip_arrow_metadata: bool,
    schema_root: Option<String>,
    schema_descr: Option<SchemaDescriptor>,
}

impl ParquetWriterOptions {
    /// Default properties with embedded Arrow schema metadata.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the writer properties.
    #[must_use]
    pub fn with_properties(self, properties: WriterProperties) -> Self {
        Self { properties, ..self }
    }

    /// Whether to omit the Arrow schema from the file metadata.
    #[must_use]
    pub fn with_skip_arrow_metadata(self, skip_arrow_metadata: bool) -> Self {
        Self {
            skip_arrow_metadata,
            ..self
        }
    }

    /// Sets the Parquet root name, which defaults to `arrow_schema`.
    #[must_use]
    pub fn with_schema_root(self, schema_root: String) -> Self {
        Self {
            schema_root: Some(schema_root),
            ..self
        }
    }

    /// Uses an explicit Parquet schema whose leaves match the input leaves.
    #[must_use]
    pub fn with_parquet_schema(self, schema_descr: SchemaDescriptor) -> Self {
        Self {
            schema_descr: Some(schema_descr),
            ..self
        }
    }

    fn for_ir(self, schema: &Schema) -> Result<par1_writer::ParquetWriterOptions> {
        let parquet = match self.schema_descr {
            Some(parquet) => {
                check_depth(schema.fields().iter().map(|f| f.data_type()))?;
                parquet
            }
            None => arrow_to_parquet_schema(
                schema,
                self.properties.coerce_types(),
                self.schema_root.as_deref(),
            )?,
        };
        let mut properties = self.properties;
        if !self.skip_arrow_metadata {
            let mut metadata = properties.key_value_metadata().cloned();
            embed_arrow_schema(schema, &mut metadata);
            properties = properties.with_key_value_metadata(metadata);
        }
        Ok(par1_writer::ParquetWriterOptions::new()
            .with_properties(properties)
            .with_parquet_schema(parquet))
    }
}

/// Writes Arrow record batches to a Parquet file, pinning the batch buffers
/// that are still needed for open pages or uncompressed page output.
/// See [`par1_writer::ParquetWriter`] for row-group limits and writer states.
pub struct ParquetWriter<W: Write> {
    inner: par1_writer::ParquetWriter<W>,
    schema: SchemaRef,
    input: InputAdapter,
}

impl<W: Write> std::fmt::Debug for ParquetWriter<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.fmt(f)
    }
}

impl<W: Write> ParquetWriter<W> {
    /// Creates a writer for `schema` with the supplied or default properties.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported schemas or properties, or failed I/O.
    pub fn try_new(sink: W, schema: SchemaRef, props: Option<WriterProperties>) -> Result<Self> {
        Self::try_new_with_options(
            sink,
            schema,
            ParquetWriterOptions::new().with_properties(props.unwrap_or_default()),
        )
    }

    /// Creates a writer with schema and metadata options.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported schemas or properties, or failed I/O.
    pub fn try_new_with_options(
        sink: W,
        schema: SchemaRef,
        options: ParquetWriterOptions,
    ) -> Result<Self> {
        let options = options.for_ir(&schema)?;
        let inner = par1_writer::ParquetWriter::try_new_with_options(
            sink,
            Arc::new(ir_schema(&schema)?),
            options,
        )?;
        Ok(Self {
            inner,
            schema,
            input: InputAdapter::default(),
        })
    }

    /// Writes `batch`, closing a row group when a configured limit is reached.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible input, writes after finalization,
    /// or errors in encoding or writing the batch.
    pub fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        if self.schema.fields().len() != batch.num_columns() {
            return Err(ParquetError::InvalidInput(format!(
                "Incompatible schema: writer has {} top-level fields but batch has {} columns",
                self.schema.fields().len(),
                batch.num_columns(),
            )));
        }
        for (field, column) in self.schema.fields().iter().zip(batch.columns()) {
            if !types_compatible(field.data_type(), column.data_type()) {
                return Err(incompatible(field, column.data_type()));
            }
        }
        let batch = self.input.batch(batch)?;
        self.inner.write(&batch)
    }

    /// Metadata of previously flushed row groups.
    pub fn flushed_row_groups(&self) -> &[RowGroupMetaData] {
        self.inner.flushed_row_groups()
    }

    /// Estimated encoder memory, including buffered pages and dictionaries.
    pub fn memory_size(&self) -> usize {
        self.inner.memory_size()
    }

    /// Estimated encoded size of the current row group.
    pub fn in_progress_size(&self) -> usize {
        self.inner.in_progress_size()
    }

    /// Buffered rows of the current row group.
    pub fn in_progress_rows(&self) -> usize {
        self.inner.in_progress_rows()
    }

    /// Bytes written, including bytes still buffered.
    pub fn bytes_written(&self) -> usize {
        self.inner.bytes_written()
    }

    /// Adds a footer metadata pair unless the writer is closed or failed.
    pub fn append_key_value_metadata(&mut self, kv: KeyValue) {
        self.inner.append_key_value_metadata(kv);
    }

    /// Borrows the sink.
    pub fn inner(&self) -> &W {
        self.inner.inner()
    }

    /// Mutably borrows the sink. Use [`Self::write_all`] to append to it.
    pub fn inner_mut(&mut self) -> &mut W {
        self.inner.inner_mut()
    }

    /// Appends bytes to the file that Parquet readers will ignore.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed or the write fails.
    pub fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        self.inner.write_all(buf)
    }

    /// Flushes written bytes to the sink without flushing buffered rows.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer failed or cannot flush the sink.
    pub fn sync(&mut self) -> std::io::Result<()> {
        self.inner.sync()
    }

    /// Writes buffered rows as a row group, if any.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is closed or cannot write the row group.
    pub fn flush(&mut self) -> Result<()> {
        self.inner.flush()
    }

    /// Finishes the file and returns its metadata.
    ///
    /// # Errors
    ///
    /// Returns an error for a failed writer or failed encoding or I/O.
    pub fn close(self) -> Result<ParquetMetaData> {
        self.inner.close()
    }

    /// Finishes the file without consuming the writer.
    ///
    /// # Errors
    ///
    /// Returns an error for a closed or failed writer or failed encoding or I/O.
    pub fn finish(&mut self) -> Result<ParquetMetaData> {
        self.inner.finish()
    }

    /// Finishes the file if needed, then returns the sink.
    ///
    /// # Errors
    ///
    /// Returns an error for a failed writer or failed encoding or I/O.
    pub fn into_inner(self) -> Result<W> {
        self.inner.into_inner()
    }
}

/// Assembles a Parquet file from independently encoded column chunks.
/// See [`par1_writer::FileWriter`] for the row-group protocol.
pub struct FileWriter<W: Write>(par1_writer::FileWriter<W>);

impl<W: Write> std::fmt::Debug for FileWriter<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl<W: Write> FileWriter<W> {
    /// Creates a file writer for the Arrow `schema`.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported schema or failed I/O.
    pub fn try_new(sink: W, schema: SchemaRef, props: Option<WriterProperties>) -> Result<Self> {
        Self::try_new_with_options(
            sink,
            schema,
            ParquetWriterOptions::new().with_properties(props.unwrap_or_default()),
        )
    }

    /// Creates a file writer with schema and metadata options.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported schema or failed I/O.
    pub fn try_new_with_options(
        sink: W,
        schema: SchemaRef,
        options: ParquetWriterOptions,
    ) -> Result<Self> {
        let options = options.for_ir(&schema)?;
        par1_writer::FileWriter::try_new_with_options(sink, Arc::new(ir_schema(&schema)?), options)
            .map(Self)
    }

    /// Makes one encoder for each Parquet leaf, in column order.
    ///
    /// # Errors
    ///
    /// Returns an error if a column type or setting is unsupported.
    pub fn column_encoders(&self) -> Result<Vec<ColumnEncoder>> {
        Ok(self
            .0
            .column_encoders()?
            .into_iter()
            .map(ColumnEncoder::from_ir)
            .collect())
    }

    /// Starts the next row group.
    ///
    /// # Errors
    ///
    /// Returns an error when a row group is already open or the writer failed.
    pub fn start_row_group(&mut self) -> Result<()> {
        self.0.start_row_group()
    }

    /// Appends a chunk in Parquet column order.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid chunk or if the write fails.
    pub fn append_chunk(&mut self, chunk: &mut EncodedChunk) -> Result<()> {
        self.0.append_chunk(chunk)
    }

    /// Closes the completed row group.
    ///
    /// # Errors
    ///
    /// Returns an error for an incomplete row group or failed writer.
    pub fn close_row_group(&mut self) -> Result<()> {
        self.0.close_row_group()
    }

    /// Adds a footer metadata pair unless the writer has failed.
    pub fn append_key_value_metadata(&mut self, kv: KeyValue) {
        self.0.append_key_value_metadata(kv);
    }

    /// Writes the footer and returns its metadata.
    ///
    /// # Errors
    ///
    /// Returns an error for an open row group, a failed writer, or failed I/O.
    pub fn close(self) -> Result<ParquetMetaData> {
        self.0.close()
    }
}

/// Encodes Arrow leaves for a single Parquet column, one chunk per row group.
#[derive(Debug)]
pub struct ColumnEncoder {
    inner: par1_writer::ColumnEncoder,
    input: InputAdapter,
}

impl ColumnEncoder {
    fn from_ir(inner: par1_writer::ColumnEncoder) -> Self {
        Self {
            inner,
            input: InputAdapter::default(),
        }
    }

    /// Creates an encoder for an Arrow leaf field, given its Parquet column.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported type or unsupported properties.
    pub fn try_new(
        field: &Field,
        descr: Arc<ColumnDescriptor>,
        props: &WriterProperties,
    ) -> Result<Self> {
        check_depth([field.data_type()])?;
        par1_writer::ColumnEncoder::try_new(&ir_field(field)?, descr, props).map(Self::from_ir)
    }

    /// Makes encoders for the leaves of `schema` in Parquet column order.
    ///
    /// # Errors
    ///
    /// Returns an error for an incompatible or unsupported schema.
    pub fn try_new_for_schema(
        schema: &Schema,
        parquet: &SchemaDescriptor,
        props: &WriterProperties,
    ) -> Result<Vec<Self>> {
        check_depth(schema.fields().iter().map(|f| f.data_type()))?;
        Ok(
            par1_writer::ColumnEncoder::try_new_for_schema(&ir_schema(schema)?, parquet, props)?
                .into_iter()
                .map(Self::from_ir)
                .collect(),
        )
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
        if let Some(error) = leaf.error() {
            return Err(ParquetError::InvalidInput(format!(
                "{error} (column '{}')",
                self.column_descr().path()
            )));
        }
        let (ty, array) =
            if crate::dict_input::logical_type(leaf.data_type()) == &arrow_schema::DataType::Null {
                let data = par1_ir::column::ColumnData::Null;
                (
                    par1_ir::schema::DataType::Null,
                    par1_ir::IrColumn::new(data, 0, leaf.array().len(), None)?,
                )
            } else {
                (
                    ir_data_type(leaf.array().data_type())?,
                    self.input.column(leaf.array().as_ref())?,
                )
            };
        let leaf = if let Some(levels) = leaf.levels() {
            let (levels, rows) = levels.to_compact_ir(array.len(), leaf.array().nulls())?;
            par1_writer::IrLeaf::try_project(ty, &array, Arc::new(levels), rows)?
        } else {
            par1_writer::IrLeaf::try_new(ty, array, None)?
        };
        self.inner.write(&leaf)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::depth::MAX_TYPE_DEPTH;
    use arrow_schema::DataType;

    #[test]
    fn writer_constructors_reject_over_depth_schemas() {
        let mut ty = DataType::Int32;
        for _ in 0..MAX_TYPE_DEPTH {
            ty = DataType::List(Arc::new(Field::new("item", ty, false)));
        }
        let schema = Arc::new(Schema::new(vec![Field::new("a", ty, false)]));
        let shallow = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
        let descr = arrow_to_parquet_schema(&shallow, false, None).unwrap();
        let props = WriterProperties::default();
        let explicit = || ParquetWriterOptions::new().with_parquet_schema(descr.clone());
        let mut sink = Vec::new();
        for error in [
            ParquetWriter::try_new(&mut sink, Arc::clone(&schema), None).unwrap_err(),
            ParquetWriter::try_new_with_options(&mut sink, Arc::clone(&schema), explicit())
                .unwrap_err(),
            FileWriter::try_new(&mut sink, Arc::clone(&schema), None).unwrap_err(),
            FileWriter::try_new_with_options(&mut sink, Arc::clone(&schema), explicit())
                .unwrap_err(),
            ColumnEncoder::try_new(schema.field(0), Arc::clone(descr.column(0)), &props)
                .unwrap_err(),
            ColumnEncoder::try_new_for_schema(&schema, &descr, &props).unwrap_err(),
        ] {
            assert!(matches!(error, ParquetError::InvalidInput(_)), "{error}");
            assert!(error.to_string().contains("nested deeper"), "{error}");
        }
        assert!(sink.is_empty());
    }
}
