//! Arrow-facing Parquet reader facade over `par1-reader`.
//!
//! Separates immutable file metadata ([`PreparedMetadata`], parsed once and
//! shared across reads) from per-read execution configured via
//! [`ReadOptions`] (projection, pushdown [`Filter`]s, row selections,
//! `offset`/`limit`, and batch size):
//! - **Synchronous**: [`ParquetReader`] drives I/O and yields Arrow
//!   `RecordBatch`es over any [`ReadAt`] source.
//! - **Asynchronous**: [`AsyncParquetReader`] pipelines I/O and yields Arrow
//!   `RecordBatch`es over any [`AsyncReadAt`] source.
//! - **Pull-driven**: [`FileDecoder`] + [`IoScheduler`] let
//!   callers schedule physical reads externally and hand owned row-group bytes
//!   to [`RowGroupDecoder`] tasks (`Send + 'static`).
//! - **Pruning helpers**: [`pruning`] exposes Arrow-typed statistics and Bloom
//!   filter checks ([`StatisticsConverter`], [`check_bloom_filter`]).

mod decode;
mod fields;
mod filter_adapter;
pub mod pruning;
mod settings_impl;

pub use decode::{AsyncParquetReader, FileDecoder, ParquetReader, ReadOptions, RowGroupDecoder};
pub use fields::{
    BloomFilterLoader, LeafMapping, MetadataDecoder, OpenOptions, PageIndexLoader,
    PreparedMetadata, SchemaOptions,
};

pub use pruning::{StatisticsConverter, StatisticsTrustPolicy, check_bloom_filter};
pub use settings_impl::{
    ArrayFilter, BatchFilter, Filter, RowGroupSpec, RowSelection, VirtualColumn,
};

pub use par1_format::errors::{ParquetError, ParquetErrorKind, Result};
pub use par1_reader::decoder::{
    DecodeMetrics, FilterMetrics, MemoryUsage, PollDecode, RowGroupReport, SkipReason,
};
pub use par1_reader::filter::{ColumnPred, ColumnTarget, DynamicFilter, FilterOrder, ScalarValue};
pub use par1_reader::io;
pub use par1_reader::io::{
    AsyncReadAt, FetchId, IoBudget, IoFetch, IoFuture, IoHints, IoIntent, IoRequest, IoScheduler,
    RangeKind, ReadAt, RequestId,
};
pub use par1_reader::metadata::{
    FieldMatching, PageIndexPolicy, PageIndexProvider, ParquetPageIndex, Utf8Mode,
};
pub use par1_reader::selection::RowSelector;
pub use par1_reader::settings::{FetchPolicy, Projection, PruningOptions};

/// Reader configuration and sync/async drivers.
#[expect(clippy::module_inception, reason = "preserve the public module path")]
pub mod reader {
    pub use super::{AsyncParquetReader, ParquetReader, ReadOptions};
}

/// File and row group decoder state machines.
pub mod decoder {
    pub use super::{
        DecodeMetrics, FileDecoder, FilterMetrics, MemoryUsage, PollDecode, RowGroupDecoder,
        RowGroupReport, SkipReason,
    };
}

/// File metadata and pull-driven metadata loaders.
pub mod metadata {
    pub use super::{
        BloomFilterLoader, FieldMatching, LeafMapping, MetadataDecoder, OpenOptions,
        PageIndexLoader, PageIndexPolicy, PageIndexProvider, ParquetPageIndex, PreparedMetadata,
        SchemaOptions, Utf8Mode,
    };
}

/// Column and batch filters.
pub mod filter {
    pub use super::{
        ArrayFilter, BatchFilter, ColumnPred, ColumnTarget, DynamicFilter, Filter, FilterOrder,
        ScalarValue,
    };
}

/// Row-run selections and Arrow bitmap helpers.
pub mod selection {
    pub use super::{RowSelection, RowSelector};
}

/// Read settings.
pub mod settings {
    pub use super::{FetchPolicy, Projection, PruningOptions, RowGroupSpec, VirtualColumn};
}

// Keep the concurrency and sharing guarantees of the public Arrow API.
const _: () = {
    const fn send_static<T: Send + 'static>() {}
    const fn send_sync_static<T: Send + Sync + 'static + ?Sized>() {}
    const fn clone<T: Clone>() {}

    send_static::<FileDecoder>();
    send_static::<RowGroupDecoder>();
    send_static::<ParquetReader<std::fs::File>>();
    send_static::<AsyncParquetReader<Box<dyn AsyncReadAt>>>();
    send_sync_static::<PreparedMetadata>();
    send_sync_static::<OpenOptions>();
    send_sync_static::<SchemaOptions>();
    send_static::<ReadOptions>();
    send_sync_static::<Filter>();
    send_sync_static::<dyn ArrayFilter>();
    send_sync_static::<dyn BatchFilter>();
    send_sync_static::<RowGroupReport>();
    send_sync_static::<FilterMetrics>();
    clone::<PreparedMetadata>();
    clone::<OpenOptions>();
    clone::<SchemaOptions>();
    clone::<ReadOptions>();
    clone::<RowGroupReport>();
    clone::<FilterMetrics>();
};

#[cfg(all(test, feature = "writer", feature = "ipc"))]
mod tests;
