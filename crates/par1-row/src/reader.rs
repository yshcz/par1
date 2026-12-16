//! Typed sync and async row readers and one-line helpers backed by `par1-row`.

use std::collections::VecDeque;
use std::fmt;
use std::fs::File;
use std::path::Path;

use bytes::Bytes;
use par1_format::errors::{ParquetErrorKind, Result};
use par1_reader::{
    AsyncParquetReader, AsyncReadAt, DecodeMetrics, OpenOptions, ParquetReader, PreparedMetadata,
    Projection, ReadAt, ReadOptions,
};

use crate::{ParquetRead, ParquetRowView, ParquetSchema, RowBatchReader, iter_batch};

/// Resolves the Parquet [`Projection`] required to read `T` from
/// `metadata`, honoring `field_id`, nested partial struct paths, and
/// `#[parquet(default)]` fields absent from older files.
pub fn resolve_projection<T: ParquetSchema>(metadata: &PreparedMetadata) -> Result<Projection> {
    let mapping = metadata.leaf_mapping();
    let mut leaves = Vec::new();
    for spec in T::field_specs() {
        let sub = if let Some(id) = spec.field_id {
            Projection::FieldIds(vec![id])
        } else {
            Projection::Paths(vec![spec.path.clone()])
        };
        match mapping.resolve_projection(&sub) {
            Ok(found) => leaves.extend(found),
            Err(err)
                if spec.has_default && matches!(err.kind(), ParquetErrorKind::InvalidInput(_)) => {}
            Err(err) => return Err(err),
        }
    }
    leaves.sort_unstable();
    leaves.dedup();
    if leaves.is_empty() {
        Ok(Projection::None)
    } else {
        Ok(Projection::Leaves(leaves))
    }
}

/// Reads every row of `path` into a `Vec<T>`, automatically projecting only
/// `T`'s fields.
pub fn read_file<T: for<'a> ParquetRead<'a>>(path: impl AsRef<Path>) -> Result<Vec<T>> {
    RowReader::<T, File>::open_path(path)?.collect()
}

/// Reads every row from in-memory `bytes` into a `Vec<T>`, automatically
/// projecting only `T`'s fields.
pub fn read_from_bytes<T: for<'a> ParquetRead<'a>>(bytes: impl Into<Bytes>) -> Result<Vec<T>> {
    RowReader::<T, Bytes>::open(bytes.into())?.collect()
}

/// Streams every row from `source` into `f`, automatically projecting `T`'s
/// fields and reusing decoded batch buffers across iterations via
/// [`ParquetReader::next_batch_into`].
///
/// Works for both owned structs and zero-copy borrowed `#[derive(ParquetRead)]`
/// views (`for_each_row::<RowView<'_>, _, _>(...)`). Each batch stays alive
/// only across its callback invocations so the borrow checker forbids borrowed
/// fields from outliving recycled buffers.
pub fn for_each_row<T, R, F>(
    source: R,
    open_options: OpenOptions,
    read_options: ReadOptions,
    mut f: F,
) -> Result<()>
where
    T: ParquetRowView,
    R: ReadAt,
    F: for<'a> FnMut(T::View<'a>) -> Result<()>,
{
    let mut reader = open_batches::<T, R>(source, open_options, read_options)?;
    let mut slot = None;
    while reader.next_batch_into(&mut slot)? {
        let batch = slot.as_ref().expect("next_batch_into populated batch slot");
        if batch.is_empty() {
            continue;
        }
        for row in iter_batch::<T::View<'_>>(batch)? {
            f(row?)?;
        }
    }
    Ok(())
}

/// Opens `source` as a [`ParquetReader`] pre-projected for `T` (useful when
/// iterating zero-copy borrowed structs via [`iter_batch`]).
pub fn open_batches<T: ParquetSchema, R: ReadAt>(
    source: R,
    open_options: OpenOptions,
    read_options: ReadOptions,
) -> Result<ParquetReader<R>> {
    let metadata = ParquetReader::open_metadata(&source, open_options)?;
    let projection = resolve_projection::<T>(&metadata)?;
    ParquetReader::from_metadata(source, metadata, read_options.with_projection(projection))
}

/// Opens `source` asynchronously as an [`AsyncParquetReader`] pre-projected
/// for `T` (useful when iterating zero-copy borrowed structs via
/// [`iter_batch`]).
pub async fn open_batches_async<T: ParquetSchema, R: AsyncReadAt>(
    source: R,
    open_options: OpenOptions,
    read_options: ReadOptions,
) -> Result<AsyncParquetReader<R>> {
    let metadata = AsyncParquetReader::open_metadata(&source, open_options).await?;
    let projection = resolve_projection::<T>(&metadata)?;
    AsyncParquetReader::from_metadata(source, metadata, read_options.with_projection(projection))
}

/// Synchronous streaming iterator decoding typed rows `T` from a [`ReadAt`]
/// source.
///
/// Automatically projects only the columns referenced by `T` (including
/// partial nested structs and `field_id` matches) and omits missing
/// `#[parquet(default)]` columns.
pub struct RowReader<T, R: ?Sized> {
    buffered: VecDeque<T>,
    done: bool,
    reader: ParquetReader<R>,
}

impl<T, R: ?Sized> fmt::Debug for RowReader<T, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowReader")
            .field("buffered_rows", &self.buffered.len())
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

impl<T: for<'a> ParquetRead<'a>> RowReader<T, File> {
    /// Opens the file at `path` with default options and automatic
    /// projection for `T`.
    pub fn open_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::open(File::open(path)?)
    }
}

impl<T: for<'a> ParquetRead<'a>, R: ReadAt> RowReader<T, R> {
    /// Opens `source` with default options and automatic projection for `T`.
    pub fn open(source: R) -> Result<Self> {
        Self::open_with(source, OpenOptions::default(), ReadOptions::default())
    }

    /// Opens `source` with custom `open_options` and `read_options`,
    /// applying `T`'s automatic projection.
    pub fn open_with(
        source: R,
        open_options: OpenOptions,
        read_options: ReadOptions,
    ) -> Result<Self> {
        let metadata = ParquetReader::open_metadata(&source, open_options)?;
        Self::from_metadata(source, metadata, read_options)
    }

    /// Builds a typed row reader from already opened `metadata`, applying
    /// `T`'s automatic projection onto `read_options`.
    pub fn from_metadata(
        source: R,
        metadata: PreparedMetadata,
        read_options: ReadOptions,
    ) -> Result<Self> {
        let projection = resolve_projection::<T>(&metadata)?;
        let reader = ParquetReader::from_metadata(
            source,
            metadata,
            read_options.with_projection(projection),
        )?;
        Ok(Self::from_reader(reader))
    }

    /// Wraps an already configured [`ParquetReader`].
    pub fn from_reader(reader: ParquetReader<R>) -> Self {
        Self {
            buffered: VecDeque::new(),
            done: false,
            reader,
        }
    }

    /// File metadata of the underlying reader.
    pub fn metadata(&self) -> &PreparedMetadata {
        self.reader.metadata()
    }

    /// Decode metrics gathered so far.
    pub fn metrics(&self) -> DecodeMetrics {
        self.reader.metrics()
    }

    /// Returns the underlying source.
    pub fn into_inner(self) -> R {
        self.reader.into_inner()
    }

    fn refill(&mut self) -> Result<bool> {
        let mut slot = None;
        loop {
            if !self.reader.next_batch_into(&mut slot)? {
                return Ok(false);
            }
            let batch = slot.take().expect("next_batch_into populated batch slot");
            if batch.is_empty() {
                self.reader.recycle_batch(batch);
                continue;
            }
            {
                let bound = T::bind_batch(&batch)?;
                let len = bound.len();
                self.buffered.reserve(len);
                for i in 0..len {
                    self.buffered.push_back(bound.read_row(i)?);
                }
            }
            self.reader.recycle_batch(batch);
            return Ok(true);
        }
    }
}

impl<T: for<'a> ParquetRead<'a>, R: ReadAt> Iterator for RowReader<T, R> {
    type Item = Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(row) = self.buffered.pop_front() {
            return Some(Ok(row));
        }
        if self.done {
            return None;
        }
        match self.refill() {
            Ok(true) => self.buffered.pop_front().map(Ok),
            Ok(false) => {
                self.done = true;
                None
            }
            Err(err) => {
                self.done = true;
                Some(Err(err))
            }
        }
    }
}

/// Asynchronous streaming reader decoding typed rows `T` from an
/// [`AsyncReadAt`] source.
pub struct AsyncRowReader<T, R: ?Sized> {
    buffered: VecDeque<T>,
    done: bool,
    reader: AsyncParquetReader<R>,
}

impl<T, R: ?Sized> fmt::Debug for AsyncRowReader<T, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncRowReader")
            .field("buffered_rows", &self.buffered.len())
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

impl<T: for<'a> ParquetRead<'a>, R: AsyncReadAt> AsyncRowReader<T, R> {
    /// Opens `source` asynchronously with default options and automatic
    /// projection for `T`.
    pub async fn open(source: R) -> Result<Self> {
        Self::open_with(source, OpenOptions::default(), ReadOptions::default()).await
    }

    /// Opens `source` asynchronously with custom `open_options` and
    /// `read_options`, applying `T`'s automatic projection.
    pub async fn open_with(
        source: R,
        open_options: OpenOptions,
        read_options: ReadOptions,
    ) -> Result<Self> {
        let metadata = AsyncParquetReader::open_metadata(&source, open_options).await?;
        Self::from_metadata(source, metadata, read_options)
    }

    /// Builds a typed async row reader from pre-opened `metadata`, applying
    /// `T`'s automatic projection onto `read_options`.
    pub fn from_metadata(
        source: R,
        metadata: PreparedMetadata,
        read_options: ReadOptions,
    ) -> Result<Self> {
        let projection = resolve_projection::<T>(&metadata)?;
        let reader = AsyncParquetReader::from_metadata(
            source,
            metadata,
            read_options.with_projection(projection),
        )?;
        Ok(Self::from_reader(reader))
    }

    /// Wraps an already configured [`AsyncParquetReader`].
    pub fn from_reader(reader: AsyncParquetReader<R>) -> Self {
        Self {
            buffered: VecDeque::new(),
            done: false,
            reader,
        }
    }

    /// Returns the next decoded row, or `Ok(None)` when finished.
    pub async fn next(&mut self) -> Result<Option<T>> {
        if let Some(row) = self.buffered.pop_front() {
            return Ok(Some(row));
        }
        if self.done {
            return Ok(None);
        }
        let mut slot = None;
        loop {
            match self.reader.next_batch_into(&mut slot).await {
                Ok(true) => {}
                Ok(false) => {
                    self.done = true;
                    return Ok(None);
                }
                Err(err) => {
                    self.done = true;
                    return Err(err);
                }
            }
            let batch = slot.take().expect("next_batch_into populated batch slot");
            if batch.is_empty() {
                self.reader.recycle_batch(batch);
                continue;
            }
            let filled = iter_batch::<T>(&batch).and_then(|iter| {
                self.buffered.reserve(iter.len());
                for item in iter {
                    self.buffered.push_back(item?);
                }
                Ok(())
            });
            match filled {
                Ok(()) => {
                    self.reader.recycle_batch(batch);
                    return Ok(self.buffered.pop_front());
                }
                Err(err) => {
                    self.done = true;
                    return Err(err);
                }
            }
        }
    }

    /// File metadata of the underlying reader.
    pub fn metadata(&self) -> &PreparedMetadata {
        self.reader.metadata()
    }

    /// Decode metrics gathered so far.
    pub fn metrics(&self) -> DecodeMetrics {
        self.reader.metrics()
    }

    /// Returns the underlying source.
    pub fn into_inner(self) -> R {
        self.reader.into_inner()
    }
}
