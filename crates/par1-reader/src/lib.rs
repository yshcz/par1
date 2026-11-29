//! A high-performance [Apache Parquet] reader producing [Apache Arrow] record
//! batches.
//!
//! ```text
//! Driver                                        Source
//! ───────────────────────────────────────────   ─────────────────────
//! ParquetReader (par1-reader's sync iterator)   ReadAt
//! Caller's async or custom loop                 AsyncReadAt or ReadAt
//!
//! FileDecoderBuilder ◀── ReaderMetadata ◀── Parquet footer
//!        │ build()
//!        ▼
//! ┌─────────────┐              ┌─────────────┐              ┌─────────────┐
//! │ FileDecoder │              │ IoScheduler │              │   Source    │
//! └──────┬──────┘              └──────┬──────┘              └──────┬──────┘
//!        ├─ IoRequest (chunk range) ─▶│                            │
//!        │                            ├─ PhysicalRead.range ──────▶│
//!        │                            │◀───────── Bytes per range ─┘
//!        │◀────── (RequestId, Bytes) ─┘
//!        │
//!        └── owned chunk Bytes ──▶ RowGroupDecoder ──▶ Arrow RecordBatch
//! ```
//!
//! # Key Features
//!
//! - **Decoupled I/O and decoding**: [`FileDecoder`] and [`IoScheduler`]
//!   separate request scheduling from storage I/O, and [`RowGroupDecoder`]
//!   decodes a single row group from owned bytes (`Send + 'static`).
//! - **Reusable metadata**: Opening a file ([`ReaderMetadata`]) is separate
//!   from configuring a read ([`FileDecoderBuilder`]), so metadata parsed once
//!   serves many reads (`Clone + Send + Sync`).
//! - **Flat and nested Arrow types**: Decodes primitives, decimals, temporals,
//!   strings/binaries/views, Arrow `Dictionary` targets, and arbitrarily nested
//!   `Struct`, `List*`, `FixedSizeList`, and `Map` columns.
//! - **Encodings and codecs**: Data Page v1 & v2, `PLAIN`, `RLE_DICTIONARY`,
//!   `RLE`, `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`,
//!   `DELTA_BYTE_ARRAY`, and `BYTE_STREAM_SPLIT` (all standard encodings except
//!   `ALP`), all six compression codecs (`SNAPPY`, `ZSTD`, `LZ4_RAW`, `LZ4`,
//!   `GZIP`, `BROTLI`), plus optional page CRC-32 verification.
//! - **Projection and slicing**: Supports column projection ([`Projection`])
//!   including nested sub-fields, row-group selection, `offset`, and `limit`.
//! - **Bounded memory on untrusted files**: Validates chunk ranges against the
//!   file size, checks codec size claims before allocating, caps per-row nested
//!   memory, and enforces strict or lossy UTF-8 checks ([`Utf8Mode`]).
//! - **Not implemented yet**: Row filters, virtual columns, and some
//!   [`FileDecoderBuilder`] settings return [`ParquetError::NYI`] when configured, as
//!   do [`StatisticsConverter`], [`BloomFilterLoader`], and
//!   [`check_bloom_filter`].
//!
//! # Example
//!
//! ```no_run
//! use arrow_array::RecordBatch;
//! use par1_reader::{FileDecoderBuilder, OpenConfig, ParquetReader, Projection, ReaderMetadata, Result};
//!
//! # fn main() -> Result<()> {
//! # let path = "data.parquet";
//! // Read every column of every row.
//! for batch in ParquetReader::open(std::fs::File::open(path)?)? {
//!     let batch: RecordBatch = batch?;
//! }
//!
//! // Open metadata once, then project two columns with offset and limit.
//! let file = std::fs::File::open(path)?;
//! let meta = ReaderMetadata::open(&file, OpenConfig::default())?;
//! let reader = FileDecoderBuilder::new(meta)
//!     .with_projection(Projection::names(["id", "name"]))
//!     .with_offset(100)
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
mod nested;
pub mod pruning;
pub mod reader;
pub mod selection;
pub mod settings;

pub use column::Utf8Mode;
pub use decoder::{
    DecodeMetrics, RowGroupDecoder, FileDecoder, MemoryUsage, PollDecode, SkipReason, RowGroupReport,
};
pub use filter::{
    ArrayEvaluator, BatchEvaluator, ColumnPredicate, ColumnTarget, DynamicColumnFilter, Filter,
    FilterOrder, ScalarValue,
};
pub use io::{
    AsyncReadAt, IoBudget, IoFuture, IoHints, IoIntent, IoRequest, IoScheduler, PhysicalRead,
    PhysicalReadId, RangeKind, ReadAt, RequestId,
};
pub use metadata::{
    BloomFilterLoader, FieldMatching, LeafMapping, MetadataDecoder, OpenConfig, PageIndexLoader,
    PageIndexPolicy, PageIndexProvider, ParquetPageIndex, ReaderMetadata, SchemaOptions,
};
pub use pruning::{StatisticsConverter, StatisticsTrustPolicy, check_bloom_filter};
pub use reader::{FileDecoderBuilder, ParquetReader};
pub use selection::{RowSelection, RowSelector};
pub use settings::{FetchPolicy, Projection, PruningOptions, RowGroupSpec, VirtualColumn};

// The types of the format that the reader's API takes and returns, so that a
// user need not name `par1_format`.
pub use par1_format::errors::{ParquetError, Result};

use std::fmt::Display;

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

/// Compile-time `Send` / `Sync` / `Clone` trait assertions for the public API.
const _: () = {
    const fn send<T: Send + ?Sized>() {}
    const fn sync<T: Sync + ?Sized>() {}
    const fn clone<T: Clone>() {}
    const fn send_sync_static<T: Send + Sync + 'static + ?Sized>() {}
    const fn send_static<T: Send + 'static>() {}

    send_static::<RowGroupDecoder>();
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
    send::<ParquetReader<std::fs::File>>();
    send::<IoScheduler>();
};
