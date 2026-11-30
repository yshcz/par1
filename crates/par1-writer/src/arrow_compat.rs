//! Parquet writers and column encoders that accept Arrow input.

use std::io::Write;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{Schema, SchemaRef};

use par1_arrow::leaf::{incompatible, types_compatible};
use par1_arrow::schema::{arrow_to_parquet_schema, embed_arrow_schema};

use crate::{
    KeyValue, ParquetError, ParquetMetaData, Result, RowGroupMetaData, SchemaDescriptor,
    WriterProperties,
};
use par1_arrow::InputAdapter;
use par1_arrow::schema_from_arrow as ir_schema;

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

    pub(crate) fn for_ir(self, schema: &Schema) -> Result<crate::native::ParquetWriterOptions> {
        let parquet = match self.schema_descr {
            Some(parquet) => parquet,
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
        Ok(crate::native::ParquetWriterOptions::new()
            .with_properties(properties)
            .with_parquet_schema(parquet))
    }
}

/// Writes Arrow record batches to a Parquet file, pinning the batch buffers
/// that are still needed for open pages or uncompressed page output.
/// See [`crate::native::ParquetWriter`] for row-group limits and writer states.
pub struct ParquetWriter<W: Write> {
    inner: crate::native::ParquetWriter<W>,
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
        let inner = crate::native::ParquetWriter::try_new_with_options(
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
