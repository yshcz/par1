//! High-performance [Apache Parquet] reader into [Apache Arrow] record
//! batches.
//!
//! One decoder that does no I/O ([`FileDecoder`]) executes a read; the sync
//! [`ArrowReader`] is a thin loop over it that reads through a [`ReadAt`]
//! source. Opening a file ([`ReaderMetadata`]) is separate from configuring
//! a read ([`ReadBuilder`]), so that metadata read once serves many reads.
//!
//! ```no_run
//! use arrow_array::RecordBatch;
//! use par1_reader::{
//!     ArrowReader, ColumnPredicate, ColumnTarget, Filter, OpenConfig, Projection, ReadBuilder,
//!     ReaderMetadata, Result, ScalarValue,
//! };
//!
//! # fn main() -> Result<()> {
//! # let path = "data.parquet";
//! // Every column of every row.
//! for batch in ArrowReader::open(std::fs::File::open(path)?)? {
//!     let batch: RecordBatch = batch?;
//! }
//!
//! // Two columns, the rows with `id > 100`, at most 1000 of them.
//! let file = std::fs::File::open(path)?;
//! let meta = ReaderMetadata::open(&file, OpenConfig::default())?;
//! let reader = ReadBuilder::new(meta)
//!     .with_projection(Projection::names(["id", "name"]))
//!     .with_filter(Filter::Column {
//!         target: ColumnTarget::Name("id".into()),
//!         predicate: ColumnPredicate::Range {
//!             lower: Some((ScalarValue::Int64(100), false)),
//!             upper: None,
//!         },
//!         null_allowed: false,
//!     })
//!     .with_limit(1000)
//!     .build_reader(file)?;
//! for batch in reader {
//!     let batch: RecordBatch = batch?;
//! }
//! # Ok(())
//! # }
//! ```
//!
//! [Apache Parquet]: https://parquet.apache.org/
//! [Apache Arrow]: https://arrow.apache.org/

mod column;
pub mod decoder;
pub mod filter;
pub mod io;
pub mod metadata;
pub mod pruning;
pub mod reader;
pub mod selection;
pub mod settings;

pub use decoder::{
    DecodeMetrics, DecodeTask, FileDecoder, IoIntent, IoRequest, MemoryUsage, PollDecode,
    RangeKind, RequestId, SkipReason, TaskReport,
};
pub use filter::{
    ArrayEvaluator, BatchEvaluator, ColumnPredicate, ColumnTarget, DynamicColumnFilter, Filter,
    FilterOrder, ScalarValue,
};
pub use io::{
    AsyncReadAt, IoBudget, IoFuture, IoHints, IoPlanner, PhysicalRead, PhysicalReadId, ReadAt,
};
pub use metadata::{
    BloomFilterLoader, FieldMatching, MetadataDecoder, OpenConfig, PageIndexLoader,
    PageIndexPolicy, PageIndexProvider, ParquetPageIndex, ReaderMetadata, SchemaOptions, Utf8Mode,
};
pub use pruning::{LeafMapping, StatisticsConverter, StatisticsTrustPolicy, check_bloom_filter};
pub use reader::ArrowReader;
pub use selection::{RowSelection, RowSelector};
pub use settings::{
    FetchPolicy, Projection, PruningOptions, ReadBuilder, RowGroupSpec, VirtualColumn,
};

// The types of the format that the reader's API takes and returns, so that a
// user need not name `par1_format`.
pub use par1_format::errors::{ParquetError, Result};

use std::fmt::Display;

// nyi: the decode paths, not built yet, use these (page decompression, the
// Parquet to Arrow schema mapping).
use par1_arrow as _;
use par1_compress as _;

/// The error of a body that is not built yet. Every such body calls this or
/// [`nyi_value`], so that `grep nyi` finds the remaining work.
fn nyi<T>(what: impl Display) -> Result<T> {
    Err(ParquetError::NYI(format!("{what} is not implemented yet")))
}

/// Marks a body that is not built yet and whose signature cannot return an
/// error: it returns `value`, the harmless answer.
fn nyi_value<T>(_what: &'static str, value: T) -> T {
    value
}

/// The guarantees later work builds on (parallel decode, engines that move
/// tasks and filters between threads), checked at compile time.
const _: () = {
    const fn send<T: Send + ?Sized>() {}
    const fn sync<T: Sync + ?Sized>() {}
    const fn clone<T: Clone>() {}
    const fn send_sync_static<T: Send + Sync + 'static + ?Sized>() {}
    const fn send_static<T: Send + 'static>() {}

    send_static::<DecodeTask>();
    send::<FileDecoder>();
    clone::<ReaderMetadata>();
    send::<ReaderMetadata>();
    sync::<ReaderMetadata>();
    send_sync_static::<Filter>();
    send_sync_static::<dyn ArrayEvaluator>();
    send_sync_static::<dyn BatchEvaluator>();
    send_sync_static::<dyn DynamicColumnFilter>();
    send_sync_static::<dyn PageIndexProvider>();
    send_sync_static::<dyn ReadAt>();
    send_sync_static::<dyn AsyncReadAt>();
    send_static::<IoFuture<bytes::Bytes>>();
    send::<ArrowReader<std::fs::File>>();
    send::<IoPlanner>();
};
