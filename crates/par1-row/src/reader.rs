//! Read Parquet files into Rust structs.
//!
//! # Choosing an entry point
//!
//! - Use [`read_file`] or [`read_from_bytes`] to collect owned rows into
//!   a `Vec<T>`.
//! - Iterate over [`RowReader`] or call `next().await` on [`AsyncRowReader`]
//!   to process owned rows one at a time.
//! - Use [`for_each_row`] to borrow values from the current batch. For
//!   asynchronous reads or direct control over batch lifetimes, open a
//!   reader with [`open_batches`] or [`open_batches_async`] and call
//!   [`iter_batch`] on each batch.
//!
//! # Automatic projection and filter pushdown
//!
//! [`read_file`], [`read_from_bytes`], [`for_each_row`], [`open_batches`],
//! [`open_batches_async`], and the `open*` / `from_metadata` constructors on
//! [`RowReader`] and [`AsyncRowReader`] call [`resolve_projection`] to project
//! only the columns referenced by `T`. This replaces any [`Projection`]
//! previously set on the caller's [`ScanOptions`].
//!
//! Projection honors `#[parquet(field_id = ...)]`, projects only declared
//! sub-fields of nested partial structs, and omits columns absent from older
//! files when annotated with `#[parquet(default)]`.
//!
//! To push predicates down to metadata pruning and page decoding, pass typed
//! [`ColumnCondition`](crate::ColumnCondition) expressions from `T::cols()` to
//! [`ScanOptions::with_filter`].
//!
//! # Example
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer", feature = "derive"))]
//! # fn main() -> par1_row::Result<()> {
//! use par1_reader::{OpenOptions, ScanOptions};
//! use par1_row::{ParquetRead, ParquetRow, for_each_row, write_to_bytes};
//!
//! #[derive(ParquetRow)]
//! #[parquet(crate = "par1_row")]
//! struct Event {
//!     id: i64,
//!     city: String,
//! }
//!
//! #[derive(ParquetRead)]
//! #[parquet(crate = "par1_row")]
//! struct EventView<'a> {
//!     id: i64,
//!     city: &'a str,
//! }
//!
//! let bytes = write_to_bytes(&[
//!     Event { id: 1, city: "Seoul".into() },
//!     Event { id: 2, city: "Tokyo".into() },
//! ])?;
//!
//! let c = EventView::cols();
//! let opts = ScanOptions::new().with_filter(c.id.gt(1));
//! let mut matched = Vec::new();
//! for_each_row::<EventView<'_>, _, _>(bytes, OpenOptions::default(), opts, |row| {
//!     matched.push((row.id, row.city.to_owned()));
//!     Ok(())
//! })?;
//! assert_eq!(matched, vec![(2, "Tokyo".to_string())]);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "reader", feature = "writer", feature = "derive")))]
//! # fn main() {}
//! ```

use std::collections::VecDeque;
use std::fmt;
use std::fs::File;
use std::path::Path;

use bytes::Bytes;
use par1_format::errors::{ParquetErrorKind, Result};
use par1_reader::{
    AsyncParquetReader, AsyncReadAt, OpenOptions, ParquetReader, PreparedMetadata, Projection,
    ReadAt, ScanMetrics, ScanOptions,
};

use crate::{ParquetRead, ParquetRowView, ParquetSchema, RowBatchReader, iter_batch};

/// Resolves the Parquet [`Projection`] required to read `T` from
/// `metadata`, honoring `field_id`, nested partial struct paths, and
/// `#[parquet(default)]` fields absent from older files.
pub fn resolve_projection<T: ParquetSchema>(metadata: &PreparedMetadata) -> Result<Projection> {
    let mapping = metadata.leaf_mapping();
    let mut leaves = Vec::new();
    for field in T::fields() {
        let sub = if let Some(id) = field.field_id {
            Projection::FieldIds(vec![id])
        } else {
            Projection::Paths(vec![field.path.clone()])
        };
        match mapping.resolve_projection(&sub) {
            Ok(found) => leaves.extend(found),
            Err(err)
                if field.has_default && matches!(err.kind(), ParquetErrorKind::InvalidInput(_)) => {
            }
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
    scan_options: ScanOptions,
    mut f: F,
) -> Result<()>
where
    T: ParquetRowView,
    R: ReadAt,
    F: for<'a> FnMut(T::View<'a>) -> Result<()>,
{
    let mut reader = open_batches::<T, R>(source, open_options, scan_options)?;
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
///
/// Replaces any [`Projection`] already set on `scan_options` with
/// [`resolve_projection::<T>`](resolve_projection).
pub fn open_batches<T: ParquetSchema, R: ReadAt>(
    source: R,
    open_options: OpenOptions,
    scan_options: ScanOptions,
) -> Result<ParquetReader<R>> {
    let metadata = ParquetReader::open_metadata(&source, open_options)?;
    let projection = resolve_projection::<T>(&metadata)?;
    ParquetReader::from_metadata(source, metadata, scan_options.with_projection(projection))
}

/// Opens `source` asynchronously as an [`AsyncParquetReader`] pre-projected
/// for `T` (useful when iterating zero-copy borrowed structs via
/// [`iter_batch`]).
///
/// Replaces any [`Projection`] already set on `scan_options` with
/// [`resolve_projection::<T>`](resolve_projection).
pub async fn open_batches_async<T: ParquetSchema, R: AsyncReadAt>(
    source: R,
    open_options: OpenOptions,
    scan_options: ScanOptions,
) -> Result<AsyncParquetReader<R>> {
    let metadata = AsyncParquetReader::open_metadata(&source, open_options).await?;
    let projection = resolve_projection::<T>(&metadata)?;
    AsyncParquetReader::from_metadata(source, metadata, scan_options.with_projection(projection))
}

/// Synchronous streaming iterator decoding owned rows `T` from a [`ReadAt`]
/// source.
///
/// Requires `T: for<'a> `[`ParquetRead<'a>`](trait@ParquetRead) because rows
/// are decoded out of recycled internal batches; for zero-copy views that
/// borrow from a batch, use [`for_each_row`] or [`open_batches`] with
/// [`iter_batch`].
///
/// Constructors (`open_path`, `open`, `open_with`, `from_metadata`) compute
/// [`resolve_projection::<T>`](resolve_projection) automatically, replacing
/// any [`Projection`] set on `scan_options`. Error termination is sticky: once
/// [`Iterator::next`] yields `Some(Err(_))`, all subsequent calls yield `None`.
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
        Self::open_with(source, OpenOptions::default(), ScanOptions::default())
    }

    /// Opens `source` with custom `open_options` and `scan_options`, replacing
    /// any projection on `scan_options` with `T`'s automatic projection.
    pub fn open_with(
        source: R,
        open_options: OpenOptions,
        scan_options: ScanOptions,
    ) -> Result<Self> {
        let metadata = ParquetReader::open_metadata(&source, open_options)?;
        Self::from_metadata(source, metadata, scan_options)
    }

    /// Builds a typed row reader from already opened `metadata`, replacing any
    /// projection on `scan_options` with `T`'s automatic projection.
    pub fn from_metadata(
        source: R,
        metadata: PreparedMetadata,
        scan_options: ScanOptions,
    ) -> Result<Self> {
        let projection = resolve_projection::<T>(&metadata)?;
        let reader = ParquetReader::from_metadata(
            source,
            metadata,
            scan_options.with_projection(projection),
        )?;
        Ok(Self::from_reader(reader))
    }

    /// Wraps an already configured [`ParquetReader`] without applying
    /// automatic projection.
    ///
    /// The caller is responsible for ensuring `reader` projects every
    /// non-default column required by `T` (for example via
    /// [`resolve_projection`]).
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

    /// Scan metrics gathered so far.
    pub fn metrics(&self) -> ScanMetrics {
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

/// Asynchronous streaming reader decoding owned rows `T` from an
/// [`AsyncReadAt`] source.
///
/// Requires `T: for<'a> `[`ParquetRead<'a>`](trait@ParquetRead) because rows
/// are buffered out of recycled internal batches; for zero-copy views that
/// borrow from a batch, use [`open_batches_async`] with [`iter_batch`].
///
/// Constructors (`open`, `open_with`, `from_metadata`) compute
/// [`resolve_projection::<T>`](resolve_projection) automatically, replacing
/// any [`Projection`] set on `scan_options`. Error termination is sticky: once
/// [`Self::next`] returns `Err(_)`, subsequent calls return `Ok(None)`.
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
        Self::open_with(source, OpenOptions::default(), ScanOptions::default()).await
    }

    /// Opens `source` asynchronously with custom `open_options` and
    /// `scan_options`, replacing any projection on `scan_options` with `T`'s
    /// automatic projection.
    pub async fn open_with(
        source: R,
        open_options: OpenOptions,
        scan_options: ScanOptions,
    ) -> Result<Self> {
        let metadata = AsyncParquetReader::open_metadata(&source, open_options).await?;
        Self::from_metadata(source, metadata, scan_options)
    }

    /// Builds a typed async row reader from pre-opened `metadata`, replacing
    /// any projection on `scan_options` with `T`'s automatic projection.
    pub fn from_metadata(
        source: R,
        metadata: PreparedMetadata,
        scan_options: ScanOptions,
    ) -> Result<Self> {
        let projection = resolve_projection::<T>(&metadata)?;
        let reader = AsyncParquetReader::from_metadata(
            source,
            metadata,
            scan_options.with_projection(projection),
        )?;
        Ok(Self::from_reader(reader))
    }

    /// Wraps an already configured [`AsyncParquetReader`] without applying
    /// automatic projection.
    ///
    /// The caller is responsible for ensuring `reader` projects every
    /// non-default column required by `T` (for example via
    /// [`resolve_projection`]).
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

    /// Scan metrics gathered so far.
    pub fn metrics(&self) -> ScanMetrics {
        self.reader.metrics()
    }

    /// Returns the underlying source.
    pub fn into_inner(self) -> R {
        self.reader.into_inner()
    }
}
