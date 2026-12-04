//! Arrow-facing views over the reader's native metadata and decoder state.

mod fields;
pub mod pruning;
mod settings_impl;

pub use fields::{
    BloomFilterLoader, LeafMapping, MetadataDecoder, OpenConfig, PageIndexLoader, ReaderMetadata,
    SchemaOptions,
};

pub use pruning::{StatisticsConverter, StatisticsTrustPolicy, check_bloom_filter};
pub use settings_impl::{
    ArrayEvaluator, BatchEvaluator, Filter, RowGroupSpec, RowSelection, VirtualColumn,
};

pub use crate::io;
pub use crate::io::{IoRequest, ReadAt, RequestId};
pub use crate::metadata::{
    FieldMatching, PageIndexPolicy, PageIndexProvider, ParquetPageIndex, Utf8Mode,
};
pub use crate::selection::RowSelector;
pub use crate::settings::Projection;
pub use par1_format::errors::{ParquetError, Result};
