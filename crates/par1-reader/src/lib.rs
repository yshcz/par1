//! Read [Apache Parquet] files into native [`par1_ir::IrBatch`] values.
//!
//! Use `par1-reader` directly to embed scans in a query engine or custom I/O
//! loop. It has no dependency on Arrow or an async runtime. For typed Rust
//! rows, use `par1` with the `reader` and `derive` features. For Arrow
//! `RecordBatch` output, use `par1-arrow` with `reader`.
//!
//! # How a read works
//!
//! Opening a file reads the footer and maps the native
//! [`par1_ir::IrSchema`]. The resulting [`ParquetFile`] holds no file handle
//! or decode buffers. For wide files where each scan touches only a few
//! columns, [`OpenOptions::with_footer_mode`] with [`FooterMode::Lazy`] defers
//! per-column-chunk Thrift decoding until first use. Clone [`ParquetFile`] and
//! call [`ParquetFile::scan`] to run concurrent scans of the same file.
//!
//! Use [`ScanOptions`] to choose what each scan returns.
//!
//! 1. [`Rows`] selects original file rows or schedules row groups in the
//!    order you specify.
//! 2. The reader keeps rows that pass every enabled [`ScanFilter`].
//! 3. [`ScanOptions::with_offset`] skips matching rows and
//!    [`ScanOptions::with_limit`] caps the result.
//!
//! [`Columns`] selects the file columns to return. To keep the original
//! position of each row, append a [`VirtualColumn`]. To filter by position
//! without including it in the output, use [`row_number`] or [`row_group_index`].
//!
//! # How the reader skips work
//!
//! The reader can check row positions using footer counts alone. For
//! stored columns it can use statistics, Bloom filters, and page indexes
//! to skip groups or pages. [`StatisticsTrustPolicy::SpecCompliant`] ignores
//! unreliable bounds from legacy writers.
//!
//! Within a group, the reader evaluates filters on a window of rows at a
//! time and combines surviving rows into batches. [`ScanOptions::with_window_bytes`]
//! controls the work per window. [`ScanOptions::with_batch_size`] and
//! [`ScanOptions::with_batch_bytes`] control the output batches.
//!
//! [`FetchPolicy`] determines when the reader requests column data.
//!
//! - [`FetchPolicy::Eager`] requests the needed columns together.
//! - [`FetchPolicy::FilterFirst`] reads filter columns first and can use
//!   the offset index to fetch only pages containing surviving rows.
//! - [`FetchPolicy::Adaptive`], the default, decides per group using
//!   [`IoHints`] and the fraction of rows that passed earlier filters.
//!
//! # Driving a scan
//!
//! [`ParquetScan`] requests byte ranges through [`IoRequest`] without owning
//! a storage handle or async runtime. Attach a storage driver via
//! [`ParquetScan::into_reader`] or [`ParquetScan::into_async_reader`] to obtain
//! [`ParquetReader`] or [`AsyncParquetReader`], which group requests
//! with [`IoScheduler`] and issue reads through [`ReadAt`] or [`AsyncReadAt`].
//! To manage I/O yourself, drive [`ParquetScan`] directly. To decode row
//! groups in parallel across threads or tasks, create independent
//! [`ParquetScan`]s from the same cloned [`ParquetFile`] with disjoint
//! [`Rows`] plans.
//!
//! Each returned batch owns its data. To reuse buffers in a streaming loop,
//! pass the previous batch back in an `Option<IrBatch>` to
//! [`ParquetReader::next_batch_into`],
//! [`AsyncParquetReader::next_batch_into`], or
//! [`ParquetScan::poll_batch_into`]. The reader recycles uniquely owned
//! allocations. Footer metadata, declared decompressed page sizes, and per-row
//! nested growth are checked against configured limits before reserving
//! buffers, returning errors when a file exceeds those limits.
//!
//! # Example
//!
//! ```no_run
//! use par1_ir::IrBatch;
//! use par1_reader::{
//!     Columns, OpenOptions, ParquetFile, ParquetReader, Result, Rows, ScanOptions,
//! };
//!
//! # fn main() -> Result<()> {
//! # let path = "data.parquet";
//! // Read every column of every row.
//! for batch in ParquetReader::open(std::fs::File::open(path)?)? {
//!     let batch: IrBatch = batch?;
//! }
//!
//! // Select original file rows 800..1200, then skip 10 and take at most 50.
//! let options = ScanOptions::new()
//!     .with_columns(Columns::names(["id", "name"]))
//!     .with_rows(Rows::range(800..1200))
//!     .with_offset(10)
//!     .with_limit(50);
//! for batch in ParquetReader::open_with(std::fs::File::open(path)?, options.clone())? {
//!     let batch: IrBatch = batch?;
//! }
//!
//! // Open file metadata once, then reuse across reads.
//! let source = std::fs::File::open(path)?;
//! let file = ParquetFile::open(&source, OpenOptions::default())?;
//! for batch in file.scan(options)?.into_reader(&source) {
//!     let batch: IrBatch = batch?;
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Feature flags and format support
//!
//! The default build reads uncompressed pages. Enable `codecs` for `snap`,
//! `zstd`, `lz4`, `brotli`, and `flate2-zlib-rs`, or select individual
//! codecs. `flate2-rust_backend` is also available for GZIP.
//!
//! The reader supports data pages v1 and v2, nested projection, dictionary
//! and view output, virtual columns ([`VirtualColumn`]), optional page CRC-32
//! checks, strict or lossy UTF-8 handling ([`Utf8Mode`]), native `GEOMETRY`
//! and `GEOGRAPHY` columns with bounding-box pruning
//! ([`ColumnSelector::bbox_intersects`], [`prune_row_groups_by_bbox`]), and
//! `PLAIN`, `RLE_DICTIONARY`, `RLE`, `DELTA_*`, and `BYTE_STREAM_SPLIT`
//! encodings. Encryption, Variant, and `ALP` are currently unsupported.
//!
//! [Apache Parquet]: https://parquet.apache.org/

#![forbid(unsafe_code)]

mod adaptive;
mod decode;
pub mod driver;
pub mod file;
pub mod filter;
pub mod io;
mod leaf;
pub mod metadata;
mod nested;
mod page;
mod page_filter;
pub mod pruning;
pub mod scan;
mod selection;
pub mod settings;
mod stat_bounds;
mod transform;
mod value;

pub use driver::{AsyncParquetReader, ParquetReader};
pub use file::{
    Column, ColumnChunk, ColumnChunksIter, ColumnsIter, LeafMapping, PageIndexKind,
    PageIndexProvider, ParquetFile, ParquetFooter, RowGroup, RowGroupChunksIter, RowGroupsIter,
    SharedPageIndex, SparsePageIndex,
};
pub use filter::{
    BatchFilter, Collation, ColumnFilter, ColumnPredicate, ColumnSelector, ColumnStep,
    CompiledCondition, DynamicPredicate, DynamicPredicateSource, FilterExpr, FilterOrder,
    FloatComparison, PredicateSemantics, PredicateSnapshot, ScalarValue, ScanFilter,
    ValuePredicate, col, row_group_index, row_number,
};
pub use io::{
    AsyncReadAt, FetchId, IoBudget, IoFetch, IoFuture, IoHints, IoIntent, IoRequest, IoScheduler,
    RangeKind, ReadAt, RequestId,
};
pub use metadata::{BloomFilterLoader, MetadataLoader, PageIndexLoader};
pub use pruning::{
    BoundingBox, GeospatialStatistics, StatisticsConverter, StatisticsTrustPolicy,
    check_bloom_filter, geography_bbox_may_intersect, geometry_bbox_may_intersect,
    prune_row_groups_by_bbox, row_group_may_match_bbox,
};
pub use scan::{
    AdaptiveFeedback, MemoryUsage, ParquetScan, ScanMetrics, ScanOptions, ScanPoll, SkipReason,
};
pub use settings::{
    Columns, FetchPolicy, FieldMatching, FooterMode, FooterOptions, GroupRows, IndexErrorPolicy,
    IntoGroupRows, OpenOptions, PageIndexPolicy, PruningOptions, Rows, RowsBuilder, SchemaOptions,
    Utf8Mode, VirtualColumn,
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
    const fn default<T: Default>() {}
    const fn send_sync_static<T: Send + Sync + 'static + ?Sized>() {}
    const fn send_static<T: Send + 'static>() {}

    default::<AdaptiveFeedback>();
    clone::<AdaptiveFeedback>();
    send_sync_static::<AdaptiveFeedback>();
    default::<FloatComparison>();
    clone::<FloatComparison>();
    send::<ParquetScan>();
    send::<MetadataLoader<ParquetFile>>();
    send::<MetadataLoader<ParquetFooter>>();
    clone::<ParquetFile>();
    send::<ParquetFile>();
    sync::<ParquetFile>();
    clone::<ParquetFooter>();
    send::<ParquetFooter>();
    sync::<ParquetFooter>();
    clone::<FooterOptions>();
    send::<FooterOptions>();
    clone::<OpenOptions>();
    send::<OpenOptions>();
    clone::<SchemaOptions>();
    send::<SchemaOptions>();
    clone::<ScanOptions>();
    send::<ScanOptions>();
    clone::<Columns>();
    send_sync_static::<Columns>();
    clone::<VirtualColumn>();
    send_sync_static::<VirtualColumn>();
    clone::<Rows>();
    send_sync_static::<Rows>();
    clone::<RowsBuilder>();
    send_sync_static::<RowsBuilder>();
    clone::<GroupRows>();
    send_sync_static::<GroupRows>();
    send_sync_static::<ScanFilter>();
    clone::<FilterExpr>();
    send_sync_static::<FilterExpr>();
    clone::<CompiledCondition>();
    send_sync_static::<CompiledCondition>();
    send_sync_static::<DynamicPredicate>();
    send_sync_static::<PredicateSnapshot>();
    clone::<PredicateSnapshot>();
    send_sync_static::<PredicateSemantics>();
    send_sync_static::<FloatComparison>();
    send_sync_static::<Collation>();
    send_sync_static::<dyn ColumnFilter>();
    send_sync_static::<dyn BatchFilter>();
    send_sync_static::<dyn DynamicPredicateSource>();
    send_sync_static::<dyn PageIndexProvider>();
    send_sync_static::<dyn ReadAt>();
    send_sync_static::<dyn AsyncReadAt>();
    send_static::<IoFuture<bytes::Bytes>>();
    send::<ParquetReader<std::fs::File>>();
    send::<AsyncParquetReader<Box<dyn AsyncReadAt>>>();
    send::<IoScheduler>();
};
