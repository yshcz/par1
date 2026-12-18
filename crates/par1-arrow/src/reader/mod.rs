//! Read Parquet files into Arrow record batches.
//!
//! Reuse [`PreparedMetadata`] across scans of the same file. Configure
//! projection, [`Filter`] predicates, row selections, offsets, limits, and
//! batch size for each scan with [`ScanOptions`].
//!
//! - Pull-driven scanning: [`ParquetScan`] and [`IoScheduler`] let callers
//!   schedule physical reads externally and decode batches in place via
//!   [`ParquetScan::poll_batch`]. To decode row groups in parallel across
//!   threads or tasks, clone [`PreparedMetadata`] and drive independent
//!   [`ParquetScan`] instances with disjoint row-group plans.
//! - Synchronous reading: [`ParquetReader`] (built via
//!   [`ParquetReader::open`], [`ParquetReader::open_with`],
//!   [`ParquetReader::from_metadata`], or [`ParquetScan::into_reader`]) drives
//!   I/O and yields Arrow `RecordBatch`es via [`Iterator`] over any [`ReadAt`]
//!   source.
//! - Asynchronous reading: [`AsyncParquetReader`] (built via
//!   [`AsyncParquetReader::open`], [`AsyncParquetReader::open_with`],
//!   [`AsyncParquetReader::from_metadata`], or
//!   [`ParquetScan::into_async_reader`]) pipelines I/O and yields Arrow
//!   `RecordBatch`es via [`AsyncParquetReader::next_batch`] over any
//!   [`AsyncReadAt`] source.
//! - Pruning helpers: [`pruning`] exposes Arrow-typed statistics and Bloom
//!   filter checks ([`StatisticsConverter`], [`check_bloom_filter`]).
//!
//! All primary reader types are re-exported flat at `par1_arrow::reader::*`
//! for convenience, and are also grouped into categorized submodules
//! ([`driver`], [`scan`], [`metadata`], [`filter`], [`selection`],
//! [`settings`], [`io`], and [`pruning`]).
//!
//! # Example
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//!
//! use arrow_array::{Int64Array, RecordBatch, StringArray};
//! use arrow_schema::{DataType, Field, Schema};
//! use bytes::Bytes;
//! use par1_arrow::reader::{
//!     ColumnPred, ColumnTarget, Filter, OpenOptions, ParquetReader, Projection, ScalarValue,
//!     ScanOptions,
//! };
//! use par1_arrow::writer::ParquetWriter;
//!
//! let schema = Arc::new(Schema::new(vec![
//!     Field::new("id", DataType::Int64, false),
//!     Field::new("name", DataType::Utf8, false),
//! ]));
//! let batch = RecordBatch::try_new(
//!     Arc::clone(&schema),
//!     vec![
//!         Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
//!         Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
//!     ],
//! )?;
//! let mut buf = Vec::new();
//! let mut writer = ParquetWriter::try_new(&mut buf, schema)?;
//! writer.write(&batch)?;
//! writer.finish()?;
//! let file = Bytes::from(buf);
//!
//! // Open footer metadata once and reuse it across multiple reads.
//! let metadata = ParquetReader::open_metadata(&file, OpenOptions::default())?;
//!
//! let options = ScanOptions::new()
//!     .with_projection(Projection::names(["name"]))
//!     .with_filter(Filter::Pred {
//!         target: ColumnTarget::Name("id".into()),
//!         pred: ColumnPred::Range {
//!             lower: Some((ScalarValue::Int64(3), true)),
//!             upper: None,
//!         },
//!         null_allowed: false,
//!     });
//! let filtered: Vec<RecordBatch> =
//!     ParquetReader::from_metadata(file.clone(), metadata.clone(), options)?
//!         .collect::<Result<_, _>>()?;
//! let matched_rows: usize = filtered.iter().map(RecordBatch::num_rows).sum();
//! assert_eq!(matched_rows, 2);
//! assert_eq!(filtered[0].num_columns(), 1);
//! assert_eq!(filtered[0].schema().field(0).name(), "name");
//!
//! let count_only = ParquetReader::from_metadata(
//!     file,
//!     metadata,
//!     ScanOptions::new().with_projection(Projection::None),
//! )?;
//! let all_rows: usize = count_only
//!     .collect::<Result<Vec<_>, _>>()?
//!     .iter()
//!     .map(RecordBatch::num_rows)
//!     .sum();
//! assert_eq!(all_rows, 4);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "reader", feature = "writer")))]
//! # fn main() {}
//! ```

mod decode;
mod fields;
mod filter_adapter;
pub mod pruning;
mod settings_impl;

pub use decode::{AsyncParquetReader, ParquetReader, ParquetScan, ScanOptions};
pub use fields::{LeafMapping, MetadataDecoder, OpenOptions, PreparedMetadata, SchemaOptions};

pub use pruning::{StatisticsConverter, StatisticsTrustPolicy, check_bloom_filter};
pub use settings_impl::{
    ArrayFilter, BatchFilter, Filter, RowGroupSpec, RowSelection, VirtualColumn,
};

pub use par1_format::errors::{ParquetError, ParquetErrorKind, Result};
pub use par1_reader::filter::{ColumnPred, ColumnTarget, DynamicFilter, FilterOrder, ScalarValue};
pub use par1_reader::io;
pub use par1_reader::io::{
    AsyncReadAt, FetchId, IoBudget, IoFetch, IoFuture, IoHints, IoIntent, IoRequest, IoScheduler,
    RangeKind, ReadAt, RequestId,
};
pub use par1_reader::metadata::{
    BloomFilterLoader, FieldMatching, PageIndexLoader, PageIndexPolicy, PageIndexProvider,
    ParquetPageIndex, Utf8Mode,
};
pub use par1_reader::scan::{MemoryUsage, ScanMetrics, ScanPoll, SkipReason};
pub use par1_reader::selection::RowSelector;
pub use par1_reader::settings::{FetchPolicy, Projection, PruningOptions};

/// Synchronous and asynchronous Arrow drivers.
pub mod driver {
    pub use super::{AsyncParquetReader, ParquetReader};
}

/// Pull-driven scans, options, and scan metrics.
pub mod scan {
    pub use super::{MemoryUsage, ParquetScan, ScanMetrics, ScanOptions, ScanPoll, SkipReason};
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

    send_static::<ParquetScan>();
    send_static::<ParquetReader<std::fs::File>>();
    send_static::<AsyncParquetReader<Box<dyn AsyncReadAt>>>();
    send_sync_static::<PreparedMetadata>();
    send_sync_static::<OpenOptions>();
    send_sync_static::<SchemaOptions>();
    send_static::<ScanOptions>();
    send_sync_static::<Filter>();
    send_sync_static::<dyn ArrayFilter>();
    send_sync_static::<dyn BatchFilter>();
    clone::<PreparedMetadata>();
    clone::<OpenOptions>();
    clone::<SchemaOptions>();
    clone::<ScanOptions>();
};

#[cfg(all(test, feature = "writer", feature = "ipc"))]
mod tests;
