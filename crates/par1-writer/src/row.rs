//! Typed sync and async row writers and one-line helpers backed by `par1-row`.

use std::fmt;
use std::fs::File;
use std::io::Write;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{ParquetMetaData, SortingColumn};
use par1_format::schema::ColumnPath;
use par1_ir::schema::{IrField, IrType};
use par1_row::{DEFAULT_ROW_BATCH_SIZE, ParquetSchema, ParquetWrite, RowBatchBuilder, StatsMode};

use crate::leaf::shred_column_into;
use crate::{
    AsyncParquetWriter, AsyncWriteSink, BloomFilterOptions, ColumnOptions, ParquetWriter,
    StatisticsLevel, WriteLeaf, WriteMetrics, WriteOptions,
};

fn collect_leaf_paths(field: &IrField, prefix: &mut Vec<String>, out: &mut Vec<Vec<String>>) {
    prefix.push(field.name().to_string());
    match field.data_type() {
        IrType::Struct(children) => {
            for child in children {
                collect_leaf_paths(child, prefix, out);
            }
        }
        IrType::Map(map) => {
            prefix.push(map.entries_name.to_string());
            collect_leaf_paths(&map.key, prefix, out);
            collect_leaf_paths(&map.value, prefix, out);
            prefix.pop();
        }
        ty => match ty.list_element() {
            Some(elem) => {
                prefix.push("list".to_string());
                collect_leaf_paths(elem, prefix, out);
                prefix.pop();
            }
            None => out.push(prefix.clone()),
        },
    }
    prefix.pop();
}

/// Builds [`WriteOptions`] pre-populated with every field-level compression,
/// encoding, dictionary, bloom filter, statistics, and container `sort_by`
/// attribute declared on `T`.
pub fn write_options<T: ParquetSchema>() -> WriteOptions {
    let mut opts = WriteOptions::new();
    for setting in T::column_settings() {
        let mut col = ColumnOptions::new();
        if let Some(compression) = setting.compression {
            col = col.with_compression(compression);
        }
        if let Some(encoding) = setting.encoding {
            col = col.with_encoding(encoding);
        }
        if let Some(dictionary) = setting.dictionary {
            col = col.with_dictionary(dictionary);
        }
        if let Some(bloom) = setting.bloom {
            let mut bf = BloomFilterOptions::new();
            if let Some(fpp) = bloom.fpp {
                bf = bf.with_fpp(fpp);
            }
            if let Some(ndv) = bloom.ndv {
                bf = bf.with_ndv(ndv);
            }
            col = col.with_bloom_filter(Some(bf));
        }
        if let Some(stats) = setting.stats {
            let level = match stats {
                StatsMode::None => StatisticsLevel::None,
                StatsMode::Chunk => StatisticsLevel::Chunk,
                StatsMode::Page => StatisticsLevel::Page,
            };
            col = col.with_statistics(level);
        }
        opts = opts.with_column(ColumnPath::new(setting.path), col);
    }

    let sort_specs = T::sort_specs();
    if !sort_specs.is_empty() {
        let schema = T::schema();
        let mut leaf_paths = Vec::new();
        let mut prefix = Vec::new();
        for field in schema.fields() {
            collect_leaf_paths(field, &mut prefix, &mut leaf_paths);
        }
        let mut sorting = Vec::with_capacity(sort_specs.len());
        for spec in sort_specs {
            if let Some(idx) = leaf_paths.iter().position(|p| {
                p.len() == spec.path.len() && p.iter().zip(spec.path).all(|(a, b)| a == b)
            }) && let Ok(col_idx) = i32::try_from(idx)
            {
                sorting.push(SortingColumn::new(
                    col_idx,
                    spec.descending,
                    spec.nulls_first,
                ));
            }
        }
        if !sorting.is_empty() {
            opts = opts.with_sorting_columns(sorting);
        }
    }
    opts
}

/// Writes `rows` to a new Parquet file at `path` using `T`'s derived schema
/// and [`write_options::<T>()`](write_options).
pub fn write_file<T: ParquetWrite>(path: impl AsRef<Path>, rows: &[T]) -> Result<ParquetMetaData> {
    let mut writer = RowWriter::<T, File>::create_path(path)?;
    writer.write_slice(rows)?;
    writer.finish()
}

/// Encodes `rows` into an in-memory Parquet `Vec<u8>`.
pub fn write_to_vec<T: ParquetWrite>(rows: &[T]) -> Result<Vec<u8>> {
    let mut writer = RowWriter::<T, Vec<u8>>::try_new(Vec::new())?;
    writer.write_slice(rows)?;
    let (_, buf) = writer.finish_into_inner()?;
    Ok(buf)
}

/// Encodes `rows` into an in-memory Parquet [`Bytes`] buffer.
pub fn write_to_bytes<T: ParquetWrite>(rows: &[T]) -> Result<Bytes> {
    write_to_vec(rows).map(Bytes::from)
}

/// Synchronous typed Parquet writer buffering rows into internal columnar
/// batches before encoding through [`ParquetWriter`].
pub struct RowWriter<T: ParquetWrite, W> {
    writer: ParquetWriter<W>,
    builder: T::BatchBuilder,
    leaves: Vec<WriteLeaf>,
    batch_size: usize,
    _ty: PhantomData<fn(&T)>,
}

impl<T: ParquetWrite, W> fmt::Debug for RowWriter<T, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowWriter")
            .field("pending_rows", &self.builder.len())
            .field("batch_size", &self.batch_size)
            .field("writer", &self.writer)
            .finish()
    }
}

impl<T: ParquetWrite> RowWriter<T, File> {
    /// Creates a new file at `path` using `T`'s derived schema and
    /// [`write_options::<T>()`](write_options).
    pub fn create_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::try_new(File::create(path)?)
    }

    /// Creates a new file at `path` configured with explicit `options`.
    pub fn create_path_with(path: impl AsRef<Path>, options: WriteOptions) -> Result<Self> {
        Self::try_new_with(File::create(path)?, options)
    }
}

impl<T: ParquetWrite, W: Write> RowWriter<T, W> {
    /// Creates a writer targeting `sink` with `T`'s derived schema and
    /// [`write_options::<T>()`](write_options).
    pub fn try_new(sink: W) -> Result<Self> {
        Self::try_new_with(sink, write_options::<T>())
    }

    /// Creates a writer targeting `sink` with explicit `options`.
    ///
    /// Start from [`write_options::<T>()`](write_options) to keep field
    /// attributes while overriding file-level settings.
    pub fn try_new_with(sink: W, options: WriteOptions) -> Result<Self> {
        let writer = ParquetWriter::try_new_with(sink, Arc::new(T::schema()), options)?;
        let batch_size = DEFAULT_ROW_BATCH_SIZE;
        Ok(Self {
            writer,
            builder: T::new_batch_builder(batch_size),
            leaves: Vec::new(),
            batch_size,
            _ty: PhantomData,
        })
    }

    /// Sets the internal columnar batch size (rows buffered before
    /// flushing into [`ParquetWriter`]).
    pub fn with_batch_size(mut self, rows: usize) -> Result<Self> {
        if rows == 0 {
            return Err(ParquetError::invalid_input(
                "row writer batch size must be at least 1",
            ));
        }
        self.batch_size = rows;
        Ok(self)
    }

    /// Buffers one row, flushing an internal batch once `batch_size` is
    /// reached.
    pub fn write(&mut self, row: &T) -> Result<()> {
        self.builder.push(row)?;
        if self.builder.len() >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    /// Encodes a slice of rows using `T`'s column-by-column fast path.
    pub fn write_slice(&mut self, mut rows: &[T]) -> Result<()>
    where
        T: Sized,
    {
        while !rows.is_empty() {
            let room = self.batch_size.saturating_sub(self.builder.len()).max(1);
            let take = rows.len().min(room);
            self.builder.push_slice(&rows[..take])?;
            rows = &rows[take..];
            if self.builder.len() >= self.batch_size {
                self.flush_batch()?;
            }
        }
        Ok(())
    }

    /// Encodes every row yielded by `rows`.
    pub fn write_iter(&mut self, rows: impl IntoIterator<Item = T>) -> Result<()> {
        for row in rows {
            self.write(&row)?;
        }
        Ok(())
    }

    /// Flushes any pending rows from the internal batch builder into the
    /// underlying [`ParquetWriter`].
    pub fn flush_batch(&mut self) -> Result<()> {
        if self.builder.is_empty() {
            return Ok(());
        }
        self.writer.check_open()?;
        let (columns, rows) = self.builder.finish_columns()?;
        if columns.len() != self.writer.schema().len() {
            return Err(ParquetError::invalid_input(
                "row batch builder column count does not match schema",
            ));
        }
        self.leaves.clear();
        let shred = self
            .writer
            .schema()
            .fields()
            .iter()
            .zip(&columns)
            .try_for_each(|(field, col)| {
                shred_column_into(
                    field,
                    crate::input::IrColumnInput::new(col, field.data_type()),
                    rows,
                    false,
                    &mut self.leaves,
                )
            });
        let result = match shred {
            Ok(()) => self.writer.write_leaves(rows, &self.leaves),
            Err(err) => Err(err),
        };
        self.leaves.clear();
        result
    }

    /// Flushes pending rows and closes the current Parquet row group.
    pub fn flush_row_group(&mut self) -> Result<()> {
        self.flush_batch()?;
        self.writer.flush_row_group()
    }

    /// Flushes gathered bytes to the underlying sink without closing the
    /// row group.
    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush()
    }

    /// Appends a footer key-value metadata entry.
    pub fn append_metadata(&mut self, key: impl Into<String>, value: Option<String>) {
        self.writer.append_metadata(key, value);
    }

    /// Snapshot of the underlying writer's metrics.
    pub fn metrics(&self) -> WriteMetrics {
        self.writer.metrics()
    }

    /// Number of rows staged in the batch builder not yet pushed to the
    /// underlying [`ParquetWriter`].
    pub fn pending_rows(&self) -> usize {
        self.builder.len()
    }

    /// Borrows the underlying sink.
    pub fn inner(&self) -> &W {
        self.writer.inner()
    }

    /// Flushes pending rows, writes the Parquet footer, and returns its
    /// metadata.
    pub fn finish(mut self) -> Result<ParquetMetaData> {
        self.flush_batch()?;
        self.writer.finish()
    }

    /// Like [`Self::finish`], returning both metadata and the underlying
    /// sink.
    pub fn finish_into_inner(mut self) -> Result<(ParquetMetaData, W)> {
        self.flush_batch()?;
        self.writer.finish_into_inner()
    }
}

/// Asynchronous typed Parquet writer buffering rows into internal columnar
/// batches before streaming through [`AsyncParquetWriter`].
pub struct AsyncRowWriter<T: ParquetWrite, W> {
    writer: AsyncParquetWriter<W>,
    builder: T::BatchBuilder,
    leaves: Vec<WriteLeaf>,
    batch_size: usize,
    _ty: PhantomData<fn(&T)>,
}

impl<T: ParquetWrite, W> fmt::Debug for AsyncRowWriter<T, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncRowWriter")
            .field("pending_rows", &self.builder.len())
            .field("batch_size", &self.batch_size)
            .field("writer", &self.writer)
            .finish()
    }
}

impl<T: ParquetWrite, W: AsyncWriteSink> AsyncRowWriter<T, W> {
    /// Creates an async writer targeting `sink` with `T`'s derived schema
    /// and [`write_options::<T>()`](write_options). Performs no I/O.
    pub fn try_new(sink: W) -> Result<Self> {
        Self::try_new_with(sink, write_options::<T>())
    }

    /// Creates an async writer targeting `sink` with explicit `options`.
    /// Performs no I/O.
    pub fn try_new_with(sink: W, options: WriteOptions) -> Result<Self> {
        let writer = AsyncParquetWriter::try_new_with(sink, Arc::new(T::schema()), options)?;
        let batch_size = DEFAULT_ROW_BATCH_SIZE;
        Ok(Self {
            writer,
            builder: T::new_batch_builder(batch_size),
            leaves: Vec::new(),
            batch_size,
            _ty: PhantomData,
        })
    }

    /// Sets the internal columnar batch size.
    pub fn with_batch_size(mut self, rows: usize) -> Result<Self> {
        if rows == 0 {
            return Err(ParquetError::invalid_input(
                "row writer batch size must be at least 1",
            ));
        }
        self.batch_size = rows;
        Ok(self)
    }

    /// Buffers one row, flushing asynchronously once `batch_size` is
    /// reached.
    pub async fn write(&mut self, row: &T) -> Result<()> {
        self.builder.push(row)?;
        if self.builder.len() >= self.batch_size {
            self.flush_batch().await?;
        }
        Ok(())
    }

    /// Encodes a slice of rows using `T`'s column-by-column fast path.
    pub async fn write_slice(&mut self, mut rows: &[T]) -> Result<()>
    where
        T: Sized,
    {
        while !rows.is_empty() {
            let room = self.batch_size.saturating_sub(self.builder.len()).max(1);
            let take = rows.len().min(room);
            self.builder.push_slice(&rows[..take])?;
            rows = &rows[take..];
            if self.builder.len() >= self.batch_size {
                self.flush_batch().await?;
            }
        }
        Ok(())
    }

    /// Flushes staged rows into the underlying [`AsyncParquetWriter`].
    pub async fn flush_batch(&mut self) -> Result<()> {
        if self.builder.is_empty() {
            return Ok(());
        }
        self.writer.check_open()?;
        let (columns, rows) = self.builder.finish_columns()?;
        if columns.len() != self.writer.schema().len() {
            return Err(ParquetError::invalid_input(
                "row batch builder column count does not match schema",
            ));
        }
        let mut leaves = std::mem::take(&mut self.leaves);
        leaves.clear();
        let shred = self
            .writer
            .schema()
            .fields()
            .iter()
            .zip(&columns)
            .try_for_each(|(field, col)| {
                shred_column_into(
                    field,
                    crate::input::IrColumnInput::new(col, field.data_type()),
                    rows,
                    false,
                    &mut leaves,
                )
            });
        let result = match shred {
            Ok(()) => self.writer.write_leaves(rows, &leaves).await,
            Err(err) => Err(err),
        };
        leaves.clear();
        self.leaves = leaves;
        result
    }

    /// Flushes staged rows and closes the current Parquet row group.
    pub async fn flush_row_group(&mut self) -> Result<()> {
        self.flush_batch().await?;
        self.writer.flush_row_group().await
    }

    /// Flushes gathered bytes to the sink without closing the row group.
    pub async fn flush(&mut self) -> Result<()> {
        self.writer.flush().await
    }

    /// Appends a footer key-value metadata entry.
    pub fn append_metadata(&mut self, key: impl Into<String>, value: Option<String>) {
        self.writer.append_metadata(key, value);
    }

    /// Snapshot of the underlying writer's metrics.
    pub fn metrics(&self) -> WriteMetrics {
        self.writer.metrics()
    }

    /// Borrows the underlying sink.
    pub fn inner(&self) -> &W {
        self.writer.inner()
    }

    /// Flushes pending rows, writes the footer, commits the sink, and
    /// returns the file metadata.
    pub async fn finish(mut self) -> Result<ParquetMetaData> {
        self.flush_batch().await?;
        self.writer.finish().await
    }

    /// Like [`Self::finish`], returning both metadata and the underlying
    /// sink.
    pub async fn finish_into_inner(mut self) -> Result<(ParquetMetaData, W)> {
        self.flush_batch().await?;
        self.writer.finish_into_inner().await
    }

    /// Aborts an incomplete write and discards staged sink state.
    pub async fn abort(self) -> Result<()> {
        self.writer.abort().await
    }
}
