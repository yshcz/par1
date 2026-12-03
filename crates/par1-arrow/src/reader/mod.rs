//! Arrow-facing views over the reader's native metadata and decoder state.

mod decode;
mod eval;
mod fields;
pub mod pruning;
mod settings_impl;

pub use decode::{FileDecoder, FileDecoderBuilder, ParquetReader, RowGroupDecoder};
pub use fields::{
    BloomFilterLoader, LeafMapping, MetadataDecoder, OpenConfig, PageIndexLoader, ReaderMetadata,
    SchemaOptions,
};

pub use pruning::{StatisticsConverter, StatisticsTrustPolicy, check_bloom_filter};
pub use settings_impl::{
    ArrayEvaluator, BatchEvaluator, Filter, RowGroupSpec, RowSelection, VirtualColumn,
};

pub use par1_format::errors::{ParquetError, Result};
pub use par1_reader::decoder::{
    DecodeMetrics, FilterMetrics, MemoryUsage, PollDecode, RowGroupReport, SkipReason,
};
pub use par1_reader::filter::{
    ColumnPredicate, ColumnTarget, DynamicColumnFilter, FilterOrder, ScalarValue,
};
pub use par1_reader::io;
pub use par1_reader::io::{
    AsyncReadAt, IoBudget, IoFuture, IoHints, IoIntent, IoRequest, IoScheduler, PhysicalRead,
    PhysicalReadId, RangeKind, ReadAt, RequestId,
};
pub use par1_reader::metadata::{
    FieldMatching, PageIndexPolicy, PageIndexProvider, ParquetPageIndex, Utf8Mode,
};
pub use par1_reader::selection::RowSelector;
pub use par1_reader::settings::{FetchPolicy, Projection, PruningOptions};

/// Reader configuration and synchronous driver.
#[expect(clippy::module_inception, reason = "preserve the public module path")]
pub mod reader {
    pub use super::{FileDecoderBuilder, ParquetReader};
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
        BloomFilterLoader, FieldMatching, LeafMapping, MetadataDecoder, OpenConfig,
        PageIndexLoader, PageIndexPolicy, PageIndexProvider, ParquetPageIndex, ReaderMetadata,
        SchemaOptions, Utf8Mode,
    };
}

/// Column and batch predicates.
pub mod filter {
    pub use super::{
        ArrayEvaluator, BatchEvaluator, ColumnPredicate, ColumnTarget, DynamicColumnFilter, Filter,
        FilterOrder, ScalarValue,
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
    send_sync_static::<ReaderMetadata>();
    send_sync_static::<Filter>();
    send_sync_static::<dyn ArrayEvaluator>();
    send_sync_static::<dyn BatchEvaluator>();
    send_sync_static::<RowGroupReport>();
    send_sync_static::<FilterMetrics>();
    clone::<ReaderMetadata>();
    clone::<RowGroupReport>();
    clone::<FilterMetrics>();
};

#[cfg(all(test, feature = "writer", feature = "ipc"))]
mod tests;
