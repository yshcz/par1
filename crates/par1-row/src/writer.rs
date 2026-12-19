//! Write Rust structs to Parquet files.
//!
//! # Choosing an entry point
//!
//! - Use [`write_file`], [`write_to_vec`], or [`write_to_bytes`] to write
//!   a slice of rows in one call.
//! - Use [`RowWriter`] or [`AsyncRowWriter`] to write rows incrementally
//!   with `write`, `write_slice`, or `write_iter`.
//!
//! # Batches and writer options
//!
//! The writer collects up to [`DEFAULT_ROW_BATCH_SIZE`] rows at a time.
//! Set `with_batch_size` to change this threshold. Each batch feeds the
//! underlying Parquet writer directly through reusable [`WriteLeaf`] buffers.
//! A row group can span multiple batches.
//!
//! `try_new` and `create_path` use [`write_options::<T>()`](write_options)
//! to apply the type's column settings and `sort_by` metadata. The writer
//! records the declared sort order and expects the input to be sorted.
//! When calling `try_new_with` or `create_path_with`, start with
//! `write_options::<T>()` to preserve these settings.
//!
//! # Flushing and finalization
//!
//! - `flush_batch()` sends staged rows to the Parquet writer. The configured
//!   row and byte limits can still trigger a row group boundary.
//! - `flush_row_group()` sends staged rows and closes the current row group.
//! - `flush()` drains encoded bytes to the sink. Staged rows and the current
//!   row group stay open.
//! - `finish()` and `finish_into_inner()` consume the writer, write remaining
//!   rows and the footer, and commit the async sink. Use `finish_into_inner()`
//!   to recover the sink. Dropping the writer skips finalization.
//! - Call [`AsyncRowWriter::abort`] to discard an incomplete async write
//!   while you still own the writer.
//!
//! # Example
//!
//! ```
//! # #[cfg(all(feature = "writer", feature = "derive"))]
//! # fn main() -> par1_row::Result<()> {
//! use par1_row::ParquetRow;
//! use par1_row::writer::{RowWriter, write_options};
//!
//! #[derive(ParquetRow)]
//! #[parquet(crate = "par1_row")]
//! struct Metric {
//!     ts: i64,
//!     value: f64,
//! }
//!
//! let opts = write_options::<Metric>().with_max_row_group_rows(Some(1024));
//! let mut writer = RowWriter::<Metric, _>::try_new_with(Vec::new(), opts)?;
//! writer.write(&Metric { ts: 1, value: 0.5 })?;
//! writer.write_slice(&[Metric { ts: 2, value: 1.5 }])?;
//! let (meta, buf) = writer.finish_into_inner()?;
//! assert_eq!(meta.footer().properties().num_rows(), 2);
//! assert!(!buf.is_empty());
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "writer", feature = "derive")))]
//! # fn main() {}
//! ```

use std::fmt;
use std::fs::File;
use std::io::Write;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{FileMetadata, SortingColumn};
use par1_format::schema::ColumnPath;
use par1_ir::schema::{IrSchema, ir_to_parquet_schema};
use par1_writer::input::IrColumnInput;
use par1_writer::{
    AsyncParquetWriter, AsyncWriteSink, BloomFilterOptions, ColumnOptions, ParquetWriter,
    StatisticsLevel, WriteLeaf, WriteMetrics, WriteOptions, shred_column_into,
};

use crate::{DEFAULT_ROW_BATCH_SIZE, ParquetSchema, ParquetWrite, RowBatchBuilder, StatsMode};

/// Builds [`WriteOptions`] pre-populated with every field-level compression,
/// encoding, dictionary, bloom filter, statistics, and container `sort_by`
/// attribute declared on `T`.
///
/// Container `#[parquet(sort_by(...))]` attributes populate Parquet row-group
/// `sorting_columns` metadata only (skipping any path that does not resolve to
/// a Parquet leaf column). The writer does not sort rows; callers must write
/// rows already ordered as declared.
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

    let sort_columns = T::sort_columns();
    if !sort_columns.is_empty()
        && let Ok(parquet) =
            ir_to_parquet_schema(&T::schema(), opts.coerce_types(), opts.schema_root())
    {
        let mut sorting = Vec::with_capacity(sort_columns.len());
        for col in sort_columns {
            if let Some(idx) = parquet.columns().iter().position(|leaf| {
                let parts = leaf.path().parts();
                parts.len() == col.path.len() && parts.iter().zip(col.path).all(|(a, b)| a == b)
            }) && let Ok(col_idx) = i32::try_from(idx)
            {
                sorting.push(SortingColumn::new(col_idx, col.descending, col.nulls_first));
            }
        }
        if !sorting.is_empty() {
            opts = opts.with_sorting_columns(sorting);
        }
    }
    opts
}

/// In-memory row staging buffer and reusable leaf scratch shared by
/// [`RowWriter`] and [`AsyncRowWriter`].
struct RowStage<T: ParquetWrite> {
    builder: T::BatchBuilder,
    leaves: Vec<WriteLeaf>,
    batch_size: usize,
    _ty: PhantomData<fn(&T)>,
}

impl<T: ParquetWrite> RowStage<T> {
    fn new() -> Self {
        let batch_size = DEFAULT_ROW_BATCH_SIZE;
        Self {
            builder: T::new_batch_builder(batch_size),
            leaves: Vec::new(),
            batch_size,
            _ty: PhantomData,
        }
    }

    fn set_batch_size(&mut self, rows: usize) -> Result<()> {
        if rows == 0 {
            return Err(ParquetError::invalid_input(
                "row writer batch size must be at least 1",
            ));
        }
        self.batch_size = rows;
        Ok(())
    }

    fn pending_rows(&self) -> usize {
        self.builder.len()
    }

    fn is_empty(&self) -> bool {
        self.builder.is_empty()
    }

    fn push(&mut self, row: &T) -> Result<bool> {
        self.builder.push(row)?;
        Ok(self.builder.len() >= self.batch_size)
    }

    fn push_chunk<'a>(&mut self, rows: &'a [T]) -> Result<(&'a [T], bool)>
    where
        T: Sized,
    {
        let room = self.batch_size.saturating_sub(self.builder.len()).max(1);
        let take = rows.len().min(room);
        self.builder.push_slice(&rows[..take])?;
        Ok((&rows[take..], self.builder.len() >= self.batch_size))
    }

    fn take_leaves(&mut self, schema: &IrSchema) -> Result<(usize, Vec<WriteLeaf>)> {
        let (columns, rows) = self.builder.finish_columns()?;
        if columns.len() != schema.len() {
            return Err(ParquetError::invalid_input(
                "row batch builder column count does not match schema",
            ));
        }
        let mut leaves = std::mem::take(&mut self.leaves);
        leaves.clear();
        let shred = schema
            .fields()
            .iter()
            .zip(&columns)
            .try_for_each(|(field, col)| {
                shred_column_into(
                    field,
                    IrColumnInput::new(col, field.data_type()),
                    rows,
                    &mut leaves,
                )
            });
        if let Err(err) = shred {
            self.recycle_leaves(leaves);
            return Err(err);
        }
        Ok((rows, leaves))
    }

    fn recycle_leaves(&mut self, mut leaves: Vec<WriteLeaf>) {
        leaves.clear();
        self.leaves = leaves;
    }
}

/// Writes `rows` to a new Parquet file at `path` using `T`'s derived schema
/// and [`write_options::<T>()`](write_options).
pub fn write_file<T: ParquetWrite>(path: impl AsRef<Path>, rows: &[T]) -> Result<FileMetadata> {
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

/// Synchronous streaming writer encoding typed Rust structs to a Parquet file
/// or [`std::io::Write`] sink.
///
/// Rows are buffered into columnar batches before encoding, and row groups
/// split automatically according to [`WriteOptions`]. The Parquet schema and
/// field-level writer settings derived on `T` are applied automatically (start
/// from [`write_options::<T>()`](write_options) when customizing file-level
/// options to retain derived field settings).
///
/// Call [`Self::finish`] or [`Self::finish_into_inner`] to flush remaining
/// rows and write the Parquet footer. Dropping a `RowWriter` without finishing
/// leaves an incomplete file.
///
/// # Example
///
/// ```
/// # #[cfg(all(feature = "writer", feature = "derive"))]
/// # fn main() -> par1_row::Result<()> {
/// use par1_row::{ParquetRow, RowWriter, write_options};
///
/// #[derive(ParquetRow)]
/// #[parquet(crate = "par1_row")] // Omit when using the `par1` crate.
/// struct Event {
///     id: i64,
///     city: String,
/// }
///
/// let options = write_options::<Event>().with_max_row_group_rows(Some(1024));
/// let mut writer = RowWriter::<Event, _>::try_new_with(Vec::new(), options)?;
///
/// writer.write_slice(&[
///     Event { id: 1, city: "Seoul".into() },
///     Event { id: 2, city: "Tokyo".into() },
/// ])?;
/// writer.write(&Event { id: 3, city: "Busan".into() })?;
///
/// let (metadata, bytes) = writer.finish_into_inner()?;
/// assert_eq!(metadata.num_rows(), 3);
/// assert!(!bytes.is_empty());
/// # Ok(())
/// # }
/// # #[cfg(not(all(feature = "writer", feature = "derive")))]
/// # fn main() {}
/// ```
pub struct RowWriter<T: ParquetWrite, W> {
    writer: ParquetWriter<W>,
    stage: RowStage<T>,
}

impl<T: ParquetWrite, W> fmt::Debug for RowWriter<T, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowWriter")
            .field("pending_rows", &self.stage.pending_rows())
            .field("batch_size", &self.stage.batch_size)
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
    ///
    /// Start from [`write_options::<T>()`](write_options) to keep field
    /// attributes while overriding file-level settings.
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
        Ok(Self {
            writer,
            stage: RowStage::new(),
        })
    }

    /// Sets the internal columnar batch size (rows buffered before
    /// flushing into [`ParquetWriter`]).
    pub fn with_batch_size(mut self, rows: usize) -> Result<Self> {
        self.stage.set_batch_size(rows)?;
        Ok(self)
    }

    /// Buffers one row, flushing an internal batch once `batch_size` is
    /// reached.
    pub fn write(&mut self, row: &T) -> Result<()> {
        if self.stage.push(row)? {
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
            let (rest, full) = self.stage.push_chunk(rows)?;
            rows = rest;
            if full {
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
        if self.stage.is_empty() {
            return Ok(());
        }
        self.writer.check_open()?;
        let (rows, leaves) = self.stage.take_leaves(self.writer.schema())?;
        let result = self.writer.write_leaves(rows, &leaves);
        self.stage.recycle_leaves(leaves);
        result
    }

    /// Flushes pending rows and closes the current Parquet row group.
    pub fn flush_row_group(&mut self) -> Result<()> {
        self.flush_batch()?;
        self.writer.flush_row_group()
    }

    /// Flushes gathered bytes to the underlying sink without flushing
    /// [`Self::pending_rows`] or closing the current row group.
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
        self.stage.pending_rows()
    }

    /// Borrows the underlying sink.
    pub fn inner(&self) -> &W {
        self.writer.inner()
    }

    /// Flushes pending rows, writes the Parquet footer, and returns its
    /// metadata.
    pub fn finish(mut self) -> Result<FileMetadata> {
        self.flush_batch()?;
        self.writer.finish()
    }

    /// Like [`Self::finish`], returning both metadata and the underlying
    /// sink.
    pub fn finish_into_inner(mut self) -> Result<(FileMetadata, W)> {
        self.flush_batch()?;
        self.writer.finish_into_inner()
    }
}

/// Asynchronous streaming writer encoding typed Rust structs to any
/// [`AsyncWriteSink`].
///
/// Runtime-agnostic counterpart to [`RowWriter`] for any async executor and
/// sink (such as `par1-object-store`). Buffers rows into columnar batches and
/// applies the schema and writer settings derived on `T`.
///
/// Call [`Self::finish`] or [`Self::finish_into_inner`] to flush remaining
/// rows, write the Parquet footer, and commit the sink. Both methods attempt a
/// best-effort abort on failure; call [`Self::abort`] to discard an incomplete
/// write after an earlier error.
///
/// # Example
///
/// ```no_run
/// # #[cfg(all(feature = "writer", feature = "derive"))]
/// # {
/// use par1_row::{AsyncRowWriter, ParquetWrite};
/// use par1_writer::AsyncWriteSink;
///
/// #[derive(ParquetWrite)]
/// #[parquet(crate = "par1_row")] // Omit when using the `par1` crate.
/// struct Event {
///     id: i64,
///     city: String,
/// }
///
/// async fn upload_events(sink: impl AsyncWriteSink, events: &[Event]) -> par1_row::Result<()> {
///     let mut writer = AsyncRowWriter::<Event, _>::try_new(sink)?;
///     writer.write_slice(events).await?;
///     writer.finish().await?;
///     Ok(())
/// }
/// # }
/// ```
pub struct AsyncRowWriter<T: ParquetWrite, W> {
    writer: AsyncParquetWriter<W>,
    stage: RowStage<T>,
}

impl<T: ParquetWrite, W> fmt::Debug for AsyncRowWriter<T, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncRowWriter")
            .field("pending_rows", &self.stage.pending_rows())
            .field("batch_size", &self.stage.batch_size)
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
    ///
    /// Start from [`write_options::<T>()`](write_options) to keep field
    /// attributes while overriding file-level settings.
    pub fn try_new_with(sink: W, options: WriteOptions) -> Result<Self> {
        let writer = AsyncParquetWriter::try_new_with(sink, Arc::new(T::schema()), options)?;
        Ok(Self {
            writer,
            stage: RowStage::new(),
        })
    }

    /// Sets the internal columnar batch size.
    pub fn with_batch_size(mut self, rows: usize) -> Result<Self> {
        self.stage.set_batch_size(rows)?;
        Ok(self)
    }

    /// Buffers one row, flushing asynchronously once `batch_size` is
    /// reached.
    pub async fn write(&mut self, row: &T) -> Result<()> {
        if self.stage.push(row)? {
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
            let (rest, full) = self.stage.push_chunk(rows)?;
            rows = rest;
            if full {
                self.flush_batch().await?;
            }
        }
        Ok(())
    }

    /// Encodes every row yielded by `rows`.
    pub async fn write_iter(&mut self, rows: impl IntoIterator<Item = T>) -> Result<()> {
        for row in rows {
            self.write(&row).await?;
        }
        Ok(())
    }

    /// Flushes staged rows into the underlying [`AsyncParquetWriter`].
    pub async fn flush_batch(&mut self) -> Result<()> {
        if self.stage.is_empty() {
            return Ok(());
        }
        self.writer.check_open()?;
        let (rows, leaves) = self.stage.take_leaves(self.writer.schema())?;
        let result = self.writer.write_leaves(rows, &leaves).await;
        self.stage.recycle_leaves(leaves);
        result
    }

    /// Flushes staged rows and closes the current Parquet row group.
    pub async fn flush_row_group(&mut self) -> Result<()> {
        self.flush_batch().await?;
        self.writer.flush_row_group().await
    }

    /// Flushes gathered bytes to the sink without flushing
    /// [`Self::pending_rows`] or closing the current row group.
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

    /// Number of rows staged in the batch builder not yet pushed to the
    /// underlying [`AsyncParquetWriter`].
    pub fn pending_rows(&self) -> usize {
        self.stage.pending_rows()
    }

    /// Borrows the underlying sink.
    pub fn inner(&self) -> &W {
        self.writer.inner()
    }

    /// Flushes pending rows, writes the footer, commits the sink, and
    /// returns the file metadata.
    pub async fn finish(mut self) -> Result<FileMetadata> {
        if let Err(err) = self.flush_batch().await {
            drop(self.writer.abort().await);
            return Err(err);
        }
        self.writer.finish().await
    }

    /// Like [`Self::finish`], returning both metadata and the underlying
    /// sink.
    pub async fn finish_into_inner(mut self) -> Result<(FileMetadata, W)> {
        if let Err(err) = self.flush_batch().await {
            drop(self.writer.abort().await);
            return Err(err);
        }
        self.writer.finish_into_inner().await
    }

    /// Aborts an incomplete write and discards staged sink state.
    pub async fn abort(self) -> Result<()> {
        self.writer.abort().await
    }
}
