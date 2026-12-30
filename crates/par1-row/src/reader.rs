//! Read Parquet files into Rust structs.
//!
//! # Choosing an entry point
//!
//! - Use [`read_file`] or [`read_from_bytes`] to collect owned rows into
//!   a `Vec<T>`.
//! - Open a streaming [`RowReader`] or [`AsyncRowReader`] directly from the
//!   struct type via [`ParquetRowView::reader`],
//!   [`ParquetRowView::reader_with`], [`ParquetRowView::async_reader`], or
//!   [`ParquetRowView::async_reader_with`].
//! - For zero-copy views borrowing from the current batch (or to control batch
//!   boundaries on owned structs), loop over [`RowReader::next_batch`] or
//!   [`AsyncRowReader::next_batch`]. Each call recycles the previous batch's
//!   buffers before decoding the next one.
//! - For owned structs implementing `for<'a> `[`ParquetRead<'a>`], you can
//!   also iterate [`RowReader`] directly or await [`AsyncRowReader::next`].
//!
//! # Automatic projection and filter pushdown
//!
//! [`read_file`], [`read_from_bytes`], and the `open*` / `from_file`
//! constructors on [`RowReader`] and [`AsyncRowReader`] call
//! [`resolve_columns`] to select only the columns referenced by `T`. This
//! replaces any [`Columns`] previously set on the caller's [`ScanOptions`],
//! while preserving [`ScanOptions::with_rows`], [`ScanOptions::with_offset`],
//! [`ScanOptions::with_limit`], and [`ScanOptions::with_filter`].
//!
//! Projection honors `#[parquet(field_id = ...)]`, projects only declared
//! sub-fields of nested partial structs, and omits columns absent from older
//! files when annotated with `#[parquet(default)]`.
//!
//! To push predicates down to metadata pruning and page decoding, pass typed
//! [`ColumnPredicate`](crate::ColumnPredicate) expressions from `T::cols()` to
//! [`ScanOptions::with_filter`].
//!
//! # Example
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer", feature = "derive"))]
//! # fn main() -> par1_row::Result<()> {
//! use par1_reader::ScanOptions;
//! use par1_row::{ParquetRead, ParquetRow, ParquetRowView, write_to_bytes};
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
//! let mut reader = EventView::reader_with(bytes, opts)?;
//! let mut matched = Vec::new();
//! while let Some(batch) = reader.next_batch()? {
//!     for row in batch {
//!         let row = row?;
//!         matched.push((row.id, row.city.to_owned()));
//!     }
//! }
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
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_ir::IrBatch;
use par1_ir::schema::{IrSchema, ParquetField, ParquetFieldKind};
use par1_reader::{
    AsyncParquetReader, AsyncReadAt, Columns, OpenOptions, ParquetFile, ParquetReader, ReadAt,
    ScanMetrics, ScanOptions,
};

use crate::__rt::BindMetadata;
use crate::{
    BatchRows, ParquetRead, ParquetRowView, ParquetSchema, RowBatchReader, RowFieldStep,
    iter_batch_with_metadata,
};

fn file_bind_metadata(file: &ParquetFile) -> BindMetadata<'_> {
    match file.footer().properties().key_value_metadata() {
        Some(kvs) => BindMetadata::KeyValues(kvs),
        None => BindMetadata::None,
    }
}

fn validate_empty_view<T: ParquetRowView>(
    schema: &Arc<IrSchema>,
    file: &ParquetFile,
) -> Result<()> {
    let empty = IrBatch::empty(Arc::clone(schema))?;
    let metadata = file_bind_metadata(file);
    let _ = iter_batch_with_metadata::<T::View<'_>>(&empty, metadata)?;
    Ok(())
}

fn validate_empty_read<T: for<'a> ParquetRead<'a>>(
    schema: &Arc<IrSchema>,
    file: &ParquetFile,
) -> Result<()> {
    let empty = IrBatch::empty(Arc::clone(schema))?;
    let metadata = file_bind_metadata(file);
    let _ = T::bind_batch_with_metadata(&empty, metadata)?;
    Ok(())
}

fn find_parquet_field<'a>(
    fields: &'a [ParquetField],
    step: &RowFieldStep,
) -> Option<&'a ParquetField> {
    if let Some(id) = step.field_id {
        fields.iter().find(|f| f.field().field_id() == Some(id))
    } else {
        fields.iter().find(|f| f.field().name() == step.name)
    }
}

fn first_leaf(node: &ParquetField) -> Option<usize> {
    match node.kind() {
        ParquetFieldKind::Primitive { leaf } => Some(*leaf),
        ParquetFieldKind::Struct { children } => children.iter().find_map(first_leaf),
        ParquetFieldKind::List { element } => first_leaf(element),
        ParquetFieldKind::Map { key, value } => first_leaf(key).or_else(|| first_leaf(value)),
    }
}

fn missing_field_error(steps: &[RowFieldStep]) -> ParquetError {
    let last = steps.last().expect("non-empty field steps");
    if let Some(id) = last.field_id {
        if steps.len() == 1 {
            ParquetError::invalid_input(format!("The schema has no column with field id {id}"))
        } else {
            let path: Vec<&str> = steps.iter().map(|s| s.name.as_str()).collect();
            ParquetError::invalid_input(format!(
                "The schema has no column with field id {id} at path {path:?}"
            ))
        }
    } else {
        let path: Vec<&str> = steps.iter().map(|s| s.name.as_str()).collect();
        ParquetError::invalid_input(format!("The schema has no column at path {path:?}"))
    }
}

/// Resolves the Parquet [`Columns`] required to read `T` from
/// `file`, walking the mapped schema tree step by step to honor per-level
/// `field_id`, nested partial struct projection, and `#[parquet(default)]`
/// fields absent from older files.
pub fn resolve_columns<T: ParquetSchema>(file: &ParquetFile) -> Result<Columns> {
    let root_fields = file.leaf_mapping().fields();
    let mut leaves = Vec::new();
    let mut fallback_structs: Vec<(usize, &ParquetField)> = Vec::new();

    for field in T::fields() {
        let Some((first, rest)) = field.steps.split_first() else {
            continue;
        };
        let Some(mut current) = find_parquet_field(root_fields, first) else {
            if first.has_default {
                continue;
            }
            return Err(missing_field_error(&field.steps[..1]));
        };
        let mut defaulted_child = false;
        for (idx, step) in rest.iter().enumerate() {
            let ParquetFieldKind::Struct { children } = current.kind() else {
                return Err(ParquetError::invalid_input(format!(
                    "column {:?}: expected Struct column, found {}",
                    current.field().name(),
                    current.field().data_type(),
                )));
            };
            let Some(next) = find_parquet_field(children, step) else {
                if step.has_default {
                    fallback_structs.push((idx + 1, current));
                    defaulted_child = true;
                    break;
                }
                return Err(missing_field_error(&field.steps[..=idx + 1]));
            };
            current = next;
        }
        if !defaulted_child {
            current.leaves(&mut leaves);
        }
    }

    // If a present parent struct had every declared child omitted via
    // `#[parquet(default)]`, retain one leaf beneath it (deepest structs first
    // so an inner fallback also satisfies its ancestors) so `bind_parts` still
    // sees the struct column and its nullability bitmap.
    fallback_structs.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    for (_, parent) in fallback_structs {
        if !leaves.iter().any(|&leaf| parent.contains_leaf(leaf))
            && let Some(leaf) = first_leaf(parent)
        {
            leaves.push(leaf);
        }
    }

    leaves.sort_unstable();
    leaves.dedup();
    if leaves.is_empty() {
        Ok(Columns::None)
    } else {
        Ok(Columns::Leaves(leaves))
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

/// Synchronous streaming reader decoding Parquet files into typed Rust
/// structs one columnar batch at a time.
///
/// `RowReader` reads only the columns required by `T` and applies
/// [`ScanOptions`] such as typed filters from `T::cols()`, row selections,
/// offset, and limit. Open one via [`Self::open_path`], [`Self::open`],
/// [`Self::open_with`], [`Self::from_file`], or through [`ParquetRowView`]
/// (`T::reader`, `T::reader_with`).
///
/// Owned structs can be iterated directly via [`Iterator`] or read per batch
/// via [`Self::next_batch`]. Borrowed views (`&'a str`, `&'a [u8]`) are read
/// via [`Self::next_batch`], which recycles batch buffers between iterations.
///
/// # Example
///
/// ```
/// # #[cfg(all(feature = "reader", feature = "writer", feature = "derive"))]
/// # fn main() -> par1_row::Result<()> {
/// use par1_reader::ScanOptions;
/// use par1_row::{ParquetRead, ParquetRow, ParquetRowView, RowReader, write_to_bytes};
///
/// #[derive(Debug, PartialEq, ParquetRow)]
/// #[parquet(crate = "par1_row")] // Omit when using the `par1` crate.
/// struct Event {
///     id: i64,
///     city: String,
/// }
///
/// #[derive(ParquetRead)]
/// #[parquet(crate = "par1_row")] // Omit when using the `par1` crate.
/// struct CityView<'a> {
///     city: &'a str,
/// }
///
/// let bytes = write_to_bytes(&[
///     Event { id: 1, city: "Seoul".into() },
///     Event { id: 2, city: "Tokyo".into() },
/// ])?;
///
/// // Iterate owned rows directly.
/// let owned: Vec<Event> = RowReader::<Event, _>::open(bytes.clone())?
///     .collect::<par1_row::Result<_>>()?;
/// assert_eq!(owned.len(), 2);
///
/// // Stream zero-copy borrowed views one batch at a time with a pushdown filter.
/// let options = ScanOptions::new().with_filter(Event::cols().id.gt(1));
/// let mut reader = CityView::reader_with(bytes, options)?;
/// let mut cities = Vec::new();
/// while let Some(batch) = reader.next_batch()? {
///     for row in batch {
///         cities.push(row?.city.to_owned());
///     }
/// }
/// assert_eq!(cities, ["Tokyo"]);
/// # Ok(())
/// # }
/// # #[cfg(not(all(feature = "reader", feature = "writer", feature = "derive")))]
/// # fn main() {}
/// ```
///
/// # Error handling
///
/// Schema and logical type mismatches (including `Timestamp`, `Decimal`,
/// `Uuid`, `Geometry`, and `Geography`) are validated against the projected
/// schema and file key-value metadata during batch binding. Even when a file is
/// empty or a filter eliminates every row, the reader validates the projected
/// schema once before reporting end-of-stream so type mismatches never return
/// an empty result silently.
///
/// Error termination is sticky for I/O and decode failures: once
/// [`Self::next_batch`] or [`Iterator::next`] returns a read or row-decoding
/// error, any partially decoded rows from the failing batch are discarded and
/// subsequent calls report end-of-stream (`Ok(None)` / `None`). Calling
/// [`Self::next_batch`] while [`Iterator::next`] still holds unread buffered
/// rows returns a recoverable [`par1_format::errors::ParquetErrorKind::InvalidInput`] error without
/// ending the reader.
pub struct RowReader<T, R: ?Sized> {
    buffered: VecDeque<T>,
    slot: Option<IrBatch>,
    done: bool,
    validated: bool,
    reader: ParquetReader<R>,
}

impl<T, R: ?Sized> fmt::Debug for RowReader<T, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowReader")
            .field("buffered_rows", &self.buffered.len())
            .field("has_slot", &self.slot.is_some())
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

impl<T, R: ReadAt + ?Sized> RowReader<T, R> {
    /// Projected native schema of the underlying reader.
    pub fn schema(&self) -> &Arc<IrSchema> {
        self.reader.schema()
    }

    /// Opened Parquet file of the underlying reader.
    pub fn file(&self) -> &ParquetFile {
        self.reader.file()
    }

    /// Scan metrics gathered so far.
    pub fn metrics(&self) -> ScanMetrics {
        self.reader.metrics()
    }
}

impl<T: ParquetSchema> RowReader<T, File> {
    /// Opens the file at `path` with default options and automatic
    /// projection for `T`.
    pub fn open_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::open(File::open(path)?)
    }
}

impl<T, R: ReadAt> RowReader<T, R> {
    /// Wraps an already configured [`ParquetReader`] without applying
    /// automatic projection.
    ///
    /// The caller is responsible for ensuring `reader` projects every
    /// non-default column required by `T` (for example via
    /// [`resolve_columns`]).
    pub fn from_reader(reader: ParquetReader<R>) -> Self {
        Self {
            buffered: VecDeque::new(),
            slot: None,
            done: false,
            validated: false,
            reader,
        }
    }

    /// Returns the underlying source.
    pub fn into_inner(self) -> R {
        self.reader.into_inner()
    }
}

impl<T: ParquetSchema, R: ReadAt> RowReader<T, R> {
    /// Opens `source` with default options and automatic projection for `T`.
    pub fn open(source: R) -> Result<Self> {
        Self::open_with(source, ScanOptions::default())
    }

    /// Opens `source` with default [`OpenOptions`] and custom `options`,
    /// replacing any [`Columns`] set on `options` with
    /// [`resolve_columns::<T>`](resolve_columns).
    ///
    /// If `options` sets [`ScanOptions::with_io_hints`], those hints also
    /// govern opening the footer. For custom [`OpenOptions`] (or to reuse
    /// opened metadata across reads), open a [`ParquetFile`] first and call
    /// [`Self::from_file`].
    pub fn open_with(source: R, options: ScanOptions) -> Result<Self> {
        let mut open_options = OpenOptions::default();
        if let Some(hints) = options.io_hints() {
            open_options = open_options.with_io_hints(hints);
        }
        let file = ParquetFile::open(&source, open_options)?;
        Self::from_file(file, source, options)
    }

    /// Builds a typed row reader from an already opened `file`, replacing any
    /// [`Columns`] set on `options` with
    /// [`resolve_columns::<T>`](resolve_columns).
    pub fn from_file(file: ParquetFile, source: R, options: ScanOptions) -> Result<Self> {
        let columns = resolve_columns::<T>(&file)?;
        let reader = file
            .scan(options.with_columns(columns))?
            .into_reader(source);
        Ok(Self::from_reader(reader))
    }
}

impl<T: ParquetRowView, R: ReadAt> RowReader<T, R> {
    /// Decodes the next non-empty batch into this reader's internal buffer
    /// slot (recycling the previous batch's uniquely owned buffers) and
    /// returns an iterator over rows borrowing from that batch.
    ///
    /// Works for both zero-copy borrowed views (`struct RowView<'a>`) and owned
    /// structs. Returns `Ok(None)` when finished (or after a prior error).
    ///
    /// Returns a recoverable [`par1_format::errors::ParquetErrorKind::InvalidInput`] if called while
    /// [`Iterator::next`] still holds buffered rows from an earlier batch
    /// (without terminating the reader).
    pub fn next_batch(&mut self) -> Result<Option<BatchRows<'_, T::View<'_>>>> {
        if self.done {
            return Ok(None);
        }
        if !self.buffered.is_empty() {
            return Err(ParquetError::invalid_input(
                "Cannot call RowReader::next_batch while Iterator::next has unread buffered rows",
            ));
        }
        loop {
            match self.reader.next_batch_into(&mut self.slot) {
                Ok(true) => {
                    if self.slot.as_ref().is_some_and(|b| !b.is_empty()) {
                        break;
                    }
                }
                Ok(false) => {
                    self.done = true;
                    if !self.validated {
                        validate_empty_view::<T>(self.reader.schema(), self.reader.file())?;
                        self.validated = true;
                    }
                    return Ok(None);
                }
                Err(err) => {
                    self.done = true;
                    return Err(err);
                }
            }
        }
        let batch = self
            .slot
            .as_ref()
            .expect("next_batch_into populated non-empty batch slot");
        let metadata = file_bind_metadata(self.reader.file());
        match iter_batch_with_metadata::<T::View<'_>>(batch, metadata) {
            Ok(rows) => {
                self.validated = true;
                Ok(Some(rows))
            }
            Err(err) => {
                self.done = true;
                Err(err)
            }
        }
    }
}

impl<T: for<'a> ParquetRead<'a>, R: ReadAt> RowReader<T, R> {
    fn refill(&mut self) -> Result<bool> {
        loop {
            if !self.reader.next_batch_into(&mut self.slot)? {
                if !self.validated {
                    validate_empty_read::<T>(self.reader.schema(), self.reader.file())?;
                    self.validated = true;
                }
                return Ok(false);
            }
            let batch = self
                .slot
                .take()
                .expect("next_batch_into populated batch slot");
            if batch.is_empty() {
                self.reader.recycle_batch(batch);
                continue;
            }
            {
                let metadata = file_bind_metadata(self.reader.file());
                let bound = T::bind_batch_with_metadata(&batch, metadata)?;
                self.validated = true;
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
        if self.done {
            return None;
        }
        if let Some(row) = self.buffered.pop_front() {
            return Some(Ok(row));
        }
        match self.refill() {
            Ok(true) => self.buffered.pop_front().map(Ok),
            Ok(false) => {
                self.done = true;
                None
            }
            Err(err) => {
                self.buffered.clear();
                self.done = true;
                Some(Err(err))
            }
        }
    }
}

/// Asynchronous streaming reader decoding Parquet files into typed Rust
/// structs one columnar batch at a time over any [`AsyncReadAt`] source.
///
/// Runtime-agnostic counterpart to [`RowReader`] for any async executor and
/// storage backend (such as `par1-object-store`). Reads only the columns
/// required by `T` and applies [`ScanOptions`] such as typed filters, row
/// selections, offset, and limit.
///
/// Call [`Self::next_batch`] to stream zero-copy borrowed views or owned
/// structs one batch at a time with automatic buffer reuse, or [`Self::next`]
/// to pull owned structs one row at a time.
///
/// # Example
///
/// ```no_run
/// # #[cfg(all(feature = "reader", feature = "derive"))]
/// # {
/// use par1_reader::{AsyncReadAt, ScanOptions};
/// use par1_row::{ParquetRead, ParquetRowView};
///
/// #[derive(ParquetRead)]
/// #[parquet(crate = "par1_row")] // Omit when using the `par1` crate.
/// struct EventView<'a> {
///     id: i64,
///     city: &'a str,
/// }
///
/// async fn read_seoul_ids(source: impl AsyncReadAt) -> par1_row::Result<Vec<i64>> {
///     let options = ScanOptions::new().with_filter(EventView::cols().city.eq("Seoul"));
///     let mut reader = EventView::async_reader_with(source, options).await?;
///     let mut ids = Vec::new();
///     while let Some(batch) = reader.next_batch().await? {
///         for row in batch {
///             ids.push(row?.id);
///         }
///     }
///     Ok(ids)
/// }
/// # }
/// ```
///
/// # Error handling
///
/// Schema and logical type mismatches (including `Timestamp`, `Decimal`,
/// `Uuid`, `Geometry`, and `Geography`) are validated against the projected
/// schema and file key-value metadata during batch binding. Even when a file is
/// empty or a filter eliminates every row, the reader validates the projected
/// schema once before reporting end-of-stream so type mismatches never return
/// an empty result silently.
///
/// Error termination is sticky for I/O and decode failures: once
/// [`Self::next_batch`] or [`Self::next`] returns a read or row-decoding
/// error, any partially decoded rows from the failing batch are discarded and
/// subsequent calls return `Ok(None)`. Calling [`Self::next_batch`] while
/// [`Self::next`] still holds unread buffered rows returns a recoverable
/// [`par1_format::errors::ParquetErrorKind::InvalidInput`] error without ending the reader.
pub struct AsyncRowReader<T, R: ?Sized> {
    buffered: VecDeque<T>,
    slot: Option<IrBatch>,
    done: bool,
    validated: bool,
    reader: AsyncParquetReader<R>,
}

impl<T, R: ?Sized> fmt::Debug for AsyncRowReader<T, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncRowReader")
            .field("buffered_rows", &self.buffered.len())
            .field("has_slot", &self.slot.is_some())
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

impl<T, R: AsyncReadAt + ?Sized> AsyncRowReader<T, R> {
    /// Projected native schema of the underlying reader.
    pub fn schema(&self) -> &Arc<IrSchema> {
        self.reader.schema()
    }

    /// Opened Parquet file of the underlying reader.
    pub fn file(&self) -> &ParquetFile {
        self.reader.file()
    }

    /// Scan metrics gathered so far.
    pub fn metrics(&self) -> ScanMetrics {
        self.reader.metrics()
    }
}

impl<T, R: AsyncReadAt> AsyncRowReader<T, R> {
    /// Wraps an already configured [`AsyncParquetReader`] without applying
    /// automatic projection.
    ///
    /// The caller is responsible for ensuring `reader` projects every
    /// non-default column required by `T` (for example via
    /// [`resolve_columns`]).
    pub fn from_reader(reader: AsyncParquetReader<R>) -> Self {
        Self {
            buffered: VecDeque::new(),
            slot: None,
            done: false,
            validated: false,
            reader,
        }
    }

    /// Returns the underlying source.
    pub fn into_inner(self) -> R {
        self.reader.into_inner()
    }
}

impl<T: ParquetSchema, R: AsyncReadAt> AsyncRowReader<T, R> {
    /// Opens `source` asynchronously with default options and automatic
    /// projection for `T`.
    pub async fn open(source: R) -> Result<Self> {
        Self::open_with(source, ScanOptions::default()).await
    }

    /// Opens `source` asynchronously with default [`OpenOptions`] and custom
    /// `options`, replacing any [`Columns`] set on `options` with
    /// [`resolve_columns::<T>`](resolve_columns).
    ///
    /// If `options` sets [`ScanOptions::with_io_hints`], those hints also
    /// govern opening the footer. For custom [`OpenOptions`] (or to reuse
    /// opened metadata across reads), open a [`ParquetFile`] first and call
    /// [`Self::from_file`].
    pub async fn open_with(source: R, options: ScanOptions) -> Result<Self> {
        let mut open_options = OpenOptions::default();
        if let Some(hints) = options.io_hints() {
            open_options = open_options.with_io_hints(hints);
        }
        let file = ParquetFile::open_async(&source, open_options).await?;
        Self::from_file(file, source, options)
    }

    /// Builds a typed async row reader from an already opened `file`, replacing
    /// any [`Columns`] set on `options` with
    /// [`resolve_columns::<T>`](resolve_columns).
    pub fn from_file(file: ParquetFile, source: R, options: ScanOptions) -> Result<Self> {
        let columns = resolve_columns::<T>(&file)?;
        let reader = file
            .scan(options.with_columns(columns))?
            .into_async_reader(source);
        Ok(Self::from_reader(reader))
    }
}

impl<T: ParquetRowView, R: AsyncReadAt> AsyncRowReader<T, R> {
    /// Asynchronously decodes the next non-empty batch into this reader's
    /// internal buffer slot (recycling the previous batch's uniquely owned
    /// buffers) and returns an iterator over rows borrowing from that batch.
    ///
    /// Works for both zero-copy borrowed views (`struct RowView<'a>`) and owned
    /// structs. Returns `Ok(None)` when finished (or after a prior error).
    ///
    /// Returns a recoverable [`par1_format::errors::ParquetErrorKind::InvalidInput`] if called while
    /// [`Self::next`] still holds buffered rows from an earlier batch (without
    /// terminating the reader).
    pub async fn next_batch(&mut self) -> Result<Option<BatchRows<'_, T::View<'_>>>> {
        if self.done {
            return Ok(None);
        }
        if !self.buffered.is_empty() {
            return Err(ParquetError::invalid_input(
                "Cannot call AsyncRowReader::next_batch while AsyncRowReader::next has unread buffered rows",
            ));
        }
        loop {
            match self.reader.next_batch_into(&mut self.slot).await {
                Ok(true) => {
                    if self.slot.as_ref().is_some_and(|b| !b.is_empty()) {
                        break;
                    }
                }
                Ok(false) => {
                    self.done = true;
                    if !self.validated {
                        validate_empty_view::<T>(self.reader.schema(), self.reader.file())?;
                        self.validated = true;
                    }
                    return Ok(None);
                }
                Err(err) => {
                    self.done = true;
                    return Err(err);
                }
            }
        }
        let batch = self
            .slot
            .as_ref()
            .expect("next_batch_into populated non-empty batch slot");
        let metadata = file_bind_metadata(self.reader.file());
        match iter_batch_with_metadata::<T::View<'_>>(batch, metadata) {
            Ok(rows) => {
                self.validated = true;
                Ok(Some(rows))
            }
            Err(err) => {
                self.done = true;
                Err(err)
            }
        }
    }
}

impl<T: for<'a> ParquetRead<'a>, R: AsyncReadAt> AsyncRowReader<T, R> {
    /// Returns the next decoded owned row, or `Ok(None)` when finished.
    pub async fn next(&mut self) -> Result<Option<T>> {
        if self.done {
            return Ok(None);
        }
        if let Some(row) = self.buffered.pop_front() {
            return Ok(Some(row));
        }
        loop {
            match self.reader.next_batch_into(&mut self.slot).await {
                Ok(true) => {}
                Ok(false) => {
                    self.done = true;
                    if !self.validated {
                        validate_empty_read::<T>(self.reader.schema(), self.reader.file())?;
                        self.validated = true;
                    }
                    return Ok(None);
                }
                Err(err) => {
                    self.done = true;
                    return Err(err);
                }
            }
            let batch = self
                .slot
                .take()
                .expect("next_batch_into populated batch slot");
            if batch.is_empty() {
                self.reader.recycle_batch(batch);
                continue;
            }
            let metadata = file_bind_metadata(self.reader.file());
            let filled = iter_batch_with_metadata::<T>(&batch, metadata).and_then(|iter| {
                self.buffered.reserve(iter.len());
                for item in iter {
                    self.buffered.push_back(item?);
                }
                Ok(())
            });
            match filled {
                Ok(()) => {
                    self.validated = true;
                    self.reader.recycle_batch(batch);
                    return Ok(self.buffered.pop_front());
                }
                Err(err) => {
                    self.buffered.clear();
                    self.done = true;
                    return Err(err);
                }
            }
        }
    }
}
