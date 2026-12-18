//! Read [Apache Parquet] files into native [`par1_ir::IrBatch`] values.
//!
//! Use `par1-reader` directly to embed scans in a query engine or custom I/O
//! loop. It has no dependency on Arrow or an async runtime. For typed Rust
//! rows, use `par1` with the `reader` and `derive` features. For Arrow
//! `RecordBatch` output, use `par1-arrow` with `reader`.
//!
//! The reader supports data pages v1 and v2, nested projection, dictionary
//! and view output, optional page CRC-32 checks, and strict or lossy UTF-8
//! handling ([`Utf8Mode`]). Supported encodings include `PLAIN`,
//! `RLE_DICTIONARY`, `RLE`, `DELTA_*`, and `BYTE_STREAM_SPLIT`.
//! Encryption, Variant, Geometry, Geography, `ALP`, and virtual columns are
//! currently unsupported.
//!
//! The default build reads uncompressed pages. Enable `codecs` for `snap`,
//! `zstd`, `lz4`, `brotli`, and `flate2-zlib-rs`, or select individual
//! codecs. `flate2-rust_backend` is also available for GZIP.
//!
//! # How a read works
//!
//! Opening a file reads the footer and resolves the schema ([`par1_ir::IrSchema`]).
//! The resulting [`PreparedMetadata`] has no file handle or decode buffers.
//! Clone it to run concurrent scans of the same file. Configure [`Projection`],
//! [`Filter`] predicates, row groups ([`RowGroupSpec`]), offset, limit, and
//! batch size independently for each scan with [`ReadOptions`].
//!
//! [`FileDecoder`] requests byte ranges through [`IoRequest`]. [`ParquetReader`]
//! and [`AsyncParquetReader`] use [`IoScheduler`] to group these requests and
//! issue reads through [`ReadAt`] or [`AsyncReadAt`]. To manage I/O yourself,
//! drive [`FileDecoder`] directly. You can send each [`RowGroupDecoder`] to
//! a worker thread.
//!
//! Statistics, Bloom filters, and page indexes can rule out entire row groups
//! or pages. [`StatisticsTrustPolicy::SpecCompliant`] ignores unreliable
//! bounds from legacy writers. For custom pruning, choose a policy with
//! [`StatisticsConverter::with_trust_policy`]. Within a row group, the reader
//! can evaluate predicates against dictionary pages, definition levels, or
//! encoded values before fetching other columns.
//!
//! Each returned batch owns its data. To reuse buffers in a streaming loop,
//! pass the previous batch back in an `Option<IrBatch>` to
//! [`ParquetReader::next_batch_into`], [`AsyncParquetReader::next_batch_into`],
//! or [`FileDecoder::poll_batch_into`]. The reader recycles uniquely owned
//! allocations.
//!
//! Footer metadata, declared decompressed page sizes, and per-row nested
//! growth are checked against configured limits before reserving buffers,
//! returning errors when a file exceeds those limits.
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
