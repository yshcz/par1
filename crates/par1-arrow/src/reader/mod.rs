//! Read Parquet files into `arrow-rs` `RecordBatch` values.
//!
//! This module mirrors `par1`'s native reader API and wraps decoded column
//! buffers in Arrow arrays without copying payload bytes. When the `ipc`
//! feature is enabled, embedded `ARROW:schema` footer metadata is decoded
//! automatically so Arrow-specific types and field metadata round-trip cleanly;
//! otherwise Arrow types are derived from the Parquet schema alone.
//!
//! # API overview
//!
//! | Entry point | Role |
//! |---|---|
//! | [`ParquetReader`] | Synchronous `Iterator<Item = Result<RecordBatch>>` over any [`ReadAt`] source (`File`, `Bytes`) |
//! | [`AsyncParquetReader`] | Runtime-agnostic async reader (`next_batch().await`) over any [`AsyncReadAt`] source |
//! | [`ParquetFile`] | Parsed file metadata shared across scans (`Clone`, no file handle); supports [`FooterMode::Lazy`] |
//! | [`ParquetScan`] | Pull-driven scan emitting byte-range [`IoRequest`]s for custom I/O loops |
//! | [`pruning`] | Arrow-typed statistics ([`StatisticsConverter`]) and Bloom filters ([`check_bloom_filter`]) |
//!
//! Configure column projection ([`Columns`]), virtual columns
//! ([`VirtualColumn`]), row inclusion/exclusion or row-group selection
//! ([`Rows`]), pushdown predicates ([`col`], [`row_number`],
//! [`row_group_index`], [`Filter`], [`ArrayFilter`], [`BatchFilter`]), fetch
//! strategy ([`FetchPolicy`]), offset, limit, and batch sizing through
//! [`ScanOptions`]. To decode row groups in parallel across threads or tasks,
//! clone [`ParquetFile`] and run independent [`ParquetScan`]s with disjoint
//! [`Rows::row_groups`] selections.
//!
//! All primary types are re-exported flat at `par1_arrow::reader::*` and also
//! organized under [`driver`], [`scan`], [`metadata`], [`file`](mod@file),
//! [`filter`], [`settings`], [`io`], [`pruning`], and [`virtual_type`].
//!
//! # Examples
//!
//! ## Filtering and projecting a file
//!
//! ```no_run
//! # #[cfg(feature = "reader")]
//! # fn main() -> par1_arrow::reader::Result<()> {
//! use std::fs::File;
//!
//! use arrow_array::RecordBatch;
//! use par1_arrow::reader::{Columns, ParquetReader, ScanOptions, col};
//!
//! let options = ScanOptions::new()
//!     .with_columns(Columns::names(["id", "name"]))
//!     .with_filter(col("score").ge(90i64));
//!
//! for batch in ParquetReader::open_with(File::open("scores.parquet")?, options)? {
//!     let batch: RecordBatch = batch?;
//!     assert_eq!(batch.num_columns(), 2);
//! }
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "reader"))]
//! # fn main() {}
//! ```
//!
//! ## Reusing `ParquetFile` metadata across scans
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//!
//! use arrow_array::{Int64Array, RecordBatch, StringArray};
//! use arrow_schema::{DataType, Field, Schema};
//! use bytes::Bytes;
//! use par1_arrow::reader::{Columns, OpenOptions, ParquetFile, Rows, ScanOptions, col};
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
//! let bytes = Bytes::from(buf);
//!
//! // Open file metadata once and reuse it across multiple reads.
//! let file = ParquetFile::open(&bytes, OpenOptions::default())?;
//!
//! let options = ScanOptions::new()
//!     .with_columns(Columns::names(["name"]))
//!     .with_rows(Rows::range(1..4))
//!     .with_filter(col("id").ge(3i64));
//! let filtered: Vec<RecordBatch> = file
//!     .scan(options)?
//!     .into_reader(bytes.clone())
//!     .collect::<Result<_, _>>()?;
//! let matched_rows: usize = filtered.iter().map(RecordBatch::num_rows).sum();
//! assert_eq!(matched_rows, 2);
//! assert_eq!(filtered[0].num_columns(), 1);
//! assert_eq!(filtered[0].schema().field(0).name(), "name");
//!
//! let count_only = file
//!     .scan(ScanOptions::new().with_columns(Columns::None))?
//!     .into_reader(bytes);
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
pub mod virtual_type;

pub use decode::{AsyncParquetReader, ParquetReader, ParquetScan, ScanOptions};
pub use fields::{LeafMapping, MetadataLoader, OpenOptions, ParquetFile, SchemaOptions};

pub use pruning::{StatisticsConverter, StatisticsTrustPolicy, check_bloom_filter};
pub use settings_impl::{
    ArrayFilter, BatchFilter, Filter, GroupRows, IntoGroupRows, Rows, RowsBuilder, VirtualColumn,
};
pub use virtual_type::{RowGroupIndex, RowNumber, is_virtual_column};

pub use par1_format::errors::{ParquetError, ParquetErrorKind, Result};
pub use par1_reader::file::{
    Column, ColumnChunk, ColumnChunksIter, ColumnsIter, PageIndexKind, PageIndexProvider,
    ParquetFooter, RowGroup, RowGroupChunksIter, RowGroupsIter, SharedPageIndex, SparsePageIndex,
};
pub use par1_reader::filter::{
    ColumnCondition, ColumnSelector, ColumnStep, DynamicFilter, FilterOrder, Predicate,
    ScalarValue, col, row_group_index, row_number,
};
pub use par1_reader::io;
pub use par1_reader::io::{
    AsyncReadAt, FetchId, IoBudget, IoFetch, IoFuture, IoHints, IoIntent, IoRequest, IoScheduler,
    RangeKind, ReadAt, RequestId,
};
pub use par1_reader::metadata::{BloomFilterLoader, PageIndexLoader};
pub use par1_reader::scan::{MemoryUsage, ScanMetrics, ScanPoll, SkipReason};
pub use par1_reader::settings::{
    Columns, FetchPolicy, FieldMatching, FooterMode, FooterOptions, IndexErrorPolicy,
    PageIndexPolicy, PruningOptions, Utf8Mode,
};

/// Synchronous and asynchronous Arrow drivers.
pub mod driver {
    pub use super::{AsyncParquetReader, ParquetReader};
}

/// Pull-driven scans, options, and scan metrics.
pub mod scan {
    pub use super::{MemoryUsage, ParquetScan, ScanMetrics, ScanOptions, ScanPoll, SkipReason};
}

/// Pull-driven metadata, page-index, and Bloom filter loaders.
pub mod metadata {
    pub use super::{BloomFilterLoader, MetadataLoader, PageIndexLoader};
}

/// Shared file metadata and page-index lookup.
pub mod file {
    pub use super::{
        Column, ColumnChunk, ColumnChunksIter, ColumnsIter, LeafMapping, PageIndexKind,
        PageIndexProvider, ParquetFile, ParquetFooter, RowGroup, RowGroupChunksIter, RowGroupsIter,
        SharedPageIndex, SparsePageIndex,
    };
}

/// Column and batch filters.
pub mod filter {
    pub use super::{
        ArrayFilter, BatchFilter, ColumnCondition, ColumnSelector, ColumnStep, DynamicFilter,
        Filter, FilterOrder, Predicate, ScalarValue, col, row_group_index, row_number,
    };
}

/// Read and open settings.
pub mod settings {
    pub use super::{
        Columns, FetchPolicy, FieldMatching, FooterMode, FooterOptions, GroupRows,
        IndexErrorPolicy, IntoGroupRows, OpenOptions, PageIndexPolicy, PruningOptions, Rows,
        RowsBuilder, SchemaOptions, Utf8Mode, VirtualColumn,
    };
}

// Keep the concurrency and sharing guarantees of the public Arrow API.
const _: () = {
    const fn send_static<T: Send + 'static>() {}
    const fn send_sync_static<T: Send + Sync + 'static + ?Sized>() {}
    const fn clone<T: Clone>() {}
    const fn copy<T: Copy>() {}

    send_static::<ParquetScan>();
    send_static::<ParquetReader<std::fs::File>>();
    send_static::<AsyncParquetReader<Box<dyn AsyncReadAt>>>();
    send_sync_static::<ParquetFile>();
    send_sync_static::<ParquetFooter>();
    send_sync_static::<OpenOptions>();
    send_sync_static::<FooterOptions>();
    send_sync_static::<SchemaOptions>();
    send_static::<ScanOptions>();
    send_sync_static::<Columns>();
    send_sync_static::<VirtualColumn>();
    send_sync_static::<RowNumber>();
    send_sync_static::<RowGroupIndex>();
    send_sync_static::<Rows>();
    send_sync_static::<RowsBuilder>();
    send_sync_static::<GroupRows>();
    send_sync_static::<Filter>();
    send_sync_static::<dyn ArrayFilter>();
    send_sync_static::<dyn BatchFilter>();
    clone::<ParquetFile>();
    clone::<ParquetFooter>();
    clone::<OpenOptions>();
    clone::<FooterOptions>();
    clone::<SchemaOptions>();
    clone::<ScanOptions>();
    clone::<Columns>();
    clone::<VirtualColumn>();
    clone::<RowNumber>();
    clone::<RowGroupIndex>();
    copy::<RowNumber>();
    copy::<RowGroupIndex>();
    clone::<Rows>();
    clone::<RowsBuilder>();
    clone::<GroupRows>();
};

#[cfg(all(test, feature = "writer", feature = "ipc"))]
mod tests;
