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

pub use crate::decoder::{
    DecodeMetrics, FilterMetrics, MemoryUsage, PollDecode, RowGroupReport, SkipReason,
};
pub use crate::filter::{
    ColumnPredicate, ColumnTarget, DynamicColumnFilter, FilterOrder, ScalarValue,
};
pub use crate::io;
pub use crate::io::{
    AsyncReadAt, IoBudget, IoFuture, IoHints, IoIntent, IoRequest, IoScheduler, PhysicalRead,
    PhysicalReadId, RangeKind, ReadAt, RequestId,
};
pub use crate::metadata::{
    FieldMatching, PageIndexPolicy, PageIndexProvider, ParquetPageIndex, Utf8Mode,
};
pub use crate::selection::RowSelector;
pub use crate::settings::{FetchPolicy, Projection, PruningOptions};
pub use par1_format::errors::{ParquetError, Result};

/// Reader configuration and synchronous driver.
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

#[cfg(test)]
mod tests;
