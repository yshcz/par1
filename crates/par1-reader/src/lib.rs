//! A standalone [Apache Parquet] reader that decodes directly into
//! [`par1_ir::IrBatch`] with no Arrow or async-runtime dependency.
//!
//! # Should you use this crate?
//!
//! Most callers should start with `par1` (adds writing and `#[derive]` row
//! mapping behind feature flags) or `par1-arrow` (returns Arrow `RecordBatch`
//! values by wrapping this reader's decoded buffers without copying). Depend on
//! `par1-reader` directly when you want the read engine alone, such as
//! embedding Parquet scans inside a query engine or custom I/O loop without
//! coupling upgrades to Arrow or Tokio.
//!
//! It handles Data Page v1 and v2, flat and nested types (including nested
//! sub-field projection and dictionary/view outputs), `PLAIN`,
//! `RLE_DICTIONARY`, `RLE`, `DELTA_*`, and `BYTE_STREAM_SPLIT` encodings,
//! optional page CRC-32 checks, and strict or lossy UTF-8 handling
//! ([`Utf8Mode`]). **Not supported yet:** Parquet Modular Encryption,
//! Variant/Geometry/Geography logical types, `ALP` decoding, and virtual
//! columns (the latter two return [`ParquetErrorKind::NYI`]).
//!
//! No codecs are enabled by default; add `features = ["codecs"]` for `snap`,
//! `zstd`, `lz4`, `brotli`, and `flate2-zlib-rs`, or pick individual flags
//! (plus `flate2-rust_backend`) so you only compile the codecs your files use.
//!
//! # How a read works
//!
//! - **Metadata outlives scans.** Opening a file parses its footer and resolves
//!   the read schema into an immutable, `Clone + Send + Sync`
//!   [`PreparedMetadata`] holding no file handle or decode buffers. Cache and
//!   clone it across repeated or concurrent reads, varying projection, filters,
//!   row-group selection, `offset`, `limit`, and batch size per scan through
//!   [`ReadOptions`].
//! - **I/O stays outside the decoder.** [`FileDecoder`] is a sans-I/O state
//!   machine: polling it yields either the next [`par1_ir::IrBatch`] or logical
//!   byte ranges ([`IoRequest`]) to fetch. [`ParquetReader`] and
//!   [`AsyncParquetReader`] pair it with [`IoScheduler`] to coalesce and
//!   pipeline positioned reads over [`ReadAt`] or [`AsyncReadAt`]. If you run
//!   your own executor or thread pool, drive [`FileDecoder`] directly and move
//!   each owned [`RowGroupDecoder`] (`Send + 'static`) onto any worker thread.
//! - **Rows narrow before payload columns are read.** Row groups and pages are
//!   eliminated first via statistics, bloom filters, and page indexes; under
//!   the default [`StatisticsTrustPolicy`], legacy writer bounds with known
//!   ordering or buffer-reuse bugs are distrusted rather than risking skipped
//!   matches. In surviving row groups, predicate columns run ahead of projected
//!   payload columns—matching straight against dictionary pages, definition
//!   levels, or raw encoded buffers when possible—so excluded payload pages are
//!   skipped instead of fetched and materialized.
//! - **Batches are owned; buffer reuse is opt-in.** Iterating yields
//!   self-contained batches you can hold for as long as needed. In a streaming
//!   loop that processes one batch at a time, pass the previous `Option` back
//!   into [`ParquetReader::next_batch_into`] (or
//!   [`AsyncParquetReader::next_batch_into`] / [`FileDecoder::poll_batch_into`])
//!   so uniquely owned column allocations return to the reader's internal pool.
//! - **Untrusted files are bounded before allocation.** Footer metadata,
//!   declared decompressed page sizes, and per-row nested growth are checked
//!   against configured limits before reserving buffers, returning errors
//!   instead of panicking or honoring bogus expansion claims.
//!
//! # Example
//!
//! ```no_run
//! use par1_ir::IrBatch;
//! use par1_reader::{OpenOptions, ParquetReader, Projection, ReadOptions, Result};
//!
//! # fn main() -> Result<()> {
//! # let path = "data.parquet";
//! // Read every column of every row.
//! for batch in ParquetReader::open(std::fs::File::open(path)?)? {
//!     let batch: IrBatch = batch?;
//! }
//!
//! // Single-file read with options.
//! let options = ReadOptions::new()
//!     .with_projection(Projection::names(["id", "name"]))
//!     .with_offset(100)
//!     .with_limit(1000);
//! for batch in ParquetReader::open_with(std::fs::File::open(path)?, options.clone())? {
//!     let batch: IrBatch = batch?;
//! }
//!
//! // Open metadata once, then reuse across reads.
//! let file = std::fs::File::open(path)?;
//! let meta = ParquetReader::open_metadata(&file, OpenOptions::default())?;
//! for batch in ParquetReader::from_metadata(&file, meta, options)? {
//!     let batch: IrBatch = batch?;
//! }
//! # Ok(())
//! # }
//! ```
//!
//! [Apache Parquet]: https://parquet.apache.org/

#![forbid(unsafe_code)]

mod col_ops;
pub mod decoder;
pub mod filter;
pub mod io;
mod leaf;
pub mod metadata;
mod nested;
mod page;
pub mod pruning;
pub mod reader;
mod scan_filter;
#[cfg(test)]
#[path = "schema/tests.rs"]
mod schema_tests;
pub mod selection;
pub mod settings;
mod stat_bounds;
mod value;

pub use decoder::{
    DecodeMetrics, FileDecoder, FilterMetrics, MemoryUsage, PollDecode, RowGroupDecoder,
    RowGroupReport, SkipReason,
};
pub use filter::{
    BatchFilter, ColFilter, ColumnFilter, ColumnPred, ColumnTarget, DynamicFilter, Filter,
    FilterOrder, ScalarValue,
};
pub use io::{
    AsyncReadAt, FetchId, IoBudget, IoFetch, IoFuture, IoHints, IoIntent, IoRequest, IoScheduler,
    RangeKind, ReadAt, RequestId,
};
pub use metadata::{
    BloomFilterLoader, FieldMatching, LeafMapping, MetadataDecoder, OpenOptions, PageIndexLoader,
    PageIndexPolicy, PageIndexProvider, ParquetPageIndex, PreparedMetadata, SchemaOptions,
};
pub use pruning::{StatisticsConverter, StatisticsTrustPolicy, check_bloom_filter};
pub use reader::{AsyncParquetReader, ParquetReader, ReadOptions};
pub use selection::{RowSelection, RowSelector};
pub use settings::{
    FetchPolicy, Projection, PruningOptions, RowGroupSpec, Utf8Mode, VirtualColumn,
};

// The types of the format that the reader's API takes and returns, so that a
// user need not name `par1_format`.
pub use par1_format::errors::{ParquetError, ParquetErrorKind, Result};

use std::fmt::Display;

/// The error of a body that is not built yet. Every such body calls this,
/// so that `grep nyi` finds the remaining work.
fn nyi<T>(what: impl Display) -> Result<T> {
    Err(ParquetError::nyi_fmt(format_args!(
        "{what} is not implemented yet"
    )))
}

/// Compile-time `Send` / `Sync` / `Clone` trait assertions for the public API.
const _: () = {
    const fn send<T: Send + ?Sized>() {}
    const fn sync<T: Sync + ?Sized>() {}
    const fn clone<T: Clone>() {}
    const fn send_sync_static<T: Send + Sync + 'static + ?Sized>() {}
    const fn send_static<T: Send + 'static>() {}

    send_static::<RowGroupDecoder>();
    clone::<RowGroupReport>();
    send::<RowGroupReport>();
    clone::<FilterMetrics>();
    send::<FilterMetrics>();
    send::<FileDecoder>();
    clone::<PreparedMetadata>();
    send::<PreparedMetadata>();
    sync::<PreparedMetadata>();
    clone::<OpenOptions>();
    send::<OpenOptions>();
    clone::<SchemaOptions>();
    send::<SchemaOptions>();
    clone::<ReadOptions>();
    send::<ReadOptions>();
    send_sync_static::<Filter>();
    send_sync_static::<dyn ColumnFilter>();
    send_sync_static::<dyn BatchFilter>();
    send_sync_static::<dyn DynamicFilter>();
    send_sync_static::<dyn PageIndexProvider>();
    send_sync_static::<dyn ReadAt>();
    send_sync_static::<dyn AsyncReadAt>();
    send_static::<IoFuture<bytes::Bytes>>();
    send::<ParquetReader<std::fs::File>>();
    send::<AsyncParquetReader<Box<dyn AsyncReadAt>>>();
    send::<IoScheduler>();
};
