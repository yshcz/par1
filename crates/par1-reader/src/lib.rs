//! An [Apache Parquet] reader producing native columnar batches.
//!
//! Opening a file's metadata ([`PreparedMetadata`]) is separate from
//! configuring a read ([`ReadOptions`]: column [`Projection`] including nested
//! sub-fields, row-group selection, filters, `offset`, `limit`, and batch
//! size), so metadata parsed once can be shared across reads
//! (`Clone + Send + Sync`). [`ParquetReader`] drives reads synchronously over
//! any [`ReadAt`] source, and [`AsyncParquetReader`] drives reads
//! asynchronously over any [`AsyncReadAt`] source; callers with a custom I/O
//! loop can drive [`FileDecoder`] and [`IoScheduler`] directly and decode each
//! [`RowGroupDecoder`] from owned bytes (`Send + 'static`).
//!
//! Supports Data Page v1 and v2; flat primitives, decimals, temporals,
//! strings/binaries/views, `Dictionary` targets, and nested `Struct`,
//! `List*`, `FixedSizeList`, and `Map` columns; `PLAIN`, `RLE_DICTIONARY`,
//! `RLE`, `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`,
//! `DELTA_BYTE_ARRAY`, and `BYTE_STREAM_SPLIT`; all six Parquet compression
//! codecs (`SNAPPY`, `ZSTD`, `LZ4_RAW`, `LZ4`, `GZIP`, `BROTLI`), optional
//! page CRC-32 verification, and strict or lossy UTF-8 validation
//! ([`Utf8Mode`]). Untrusted inputs are bounded against file size, codec
//! expansion claims, and per-row nested memory limits.
//!
//! Virtual columns return [`ParquetErrorKind::NYI`] when configured; `ALP` returns
//! [`ParquetErrorKind::NYI`] when decoded.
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

mod compact;
pub mod decoder;
pub mod filter;
mod flat;
mod gather;
pub mod io;
pub mod metadata;
mod nested;
mod page;
pub mod pruning;
pub mod reader;
pub mod row;
mod schema;
pub mod selection;
pub mod settings;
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
pub use settings::{FetchPolicy, Projection, PruningOptions, RowGroupSpec, VirtualColumn};
pub use value::Utf8Mode;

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
