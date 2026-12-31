//! Read Parquet files into `arrow-rs` `RecordBatch` values.
//!
//! The reader wraps decoded column buffers in Arrow arrays without copying
//! payload bytes. It infers Arrow types from the Parquet schema. With the
//! `ipc` feature, it also uses compatible types and metadata from the file's
//! embedded `ARROW:schema`.
//!
//! With or without `ipc`, use [`ParquetFile::with_schema_hint`] to suggest
//! types for matching fields or [`ParquetFile::with_requested_schema`] to
//! specify the output schema the reader must produce.
//!
//! # API overview
//!
//! | Entry point | Role |
//! |---|---|
//! | [`ParquetReader`] | Synchronous `Iterator<Item = Result<RecordBatch>>` over any [`ReadAt`] source (`File`, `Bytes`) |
//! | [`AsyncParquetReader`] | Runtime-agnostic async reader (`next_batch().await`) over any [`AsyncReadAt`] source |
//! | [`ParquetFile`] | Parsed file metadata shared across scans (`Clone`, no file handle); supports [`FooterMode::Lazy`] |
//! | [`ParquetScan`] | Pull-driven scan emitting byte-range [`IoRequest`]s for custom I/O loops |
//! | [`pruning`] | Arrow-typed statistics ([`StatisticsConverter`]), geospatial bounding-box pruning ([`prune_row_groups_by_bbox`]), and Bloom filters ([`check_bloom_filter`]) |
//!
//! Use [`ScanOptions`] to choose the rows and columns in each batch.
//!
//! - [`Rows`] selects rows before filtering. The scan offset and limit apply
//!   to the rows that pass the enabled filters.
//! - [`Columns`] selects file columns. Append a [`VirtualColumn`] to keep
//!   the original row number or row group index in the output.
//! - Filters can use [`col`], [`row_number`], and [`row_group_index`] even
//!   when the corresponding columns are absent from the output.
//!
//! To read groups in parallel, clone [`ParquetFile`] and give each scan
//! a disjoint [`Rows::row_groups`] selection.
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
//! ## Reusing a file for two scans
//!
//! The first scan returns the name and one-based line number of the
//! last matching row in this four-row file. The filter sees line numbers
//! `3` and `4` as matches. The scan offset skips one match, leaving line `4`.
//! The second scan counts all four rows using the same footer.
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//!
//! use arrow_array::{Int64Array, RecordBatch, StringArray};
//! use arrow_schema::{DataType, Field, Schema};
//! use bytes::Bytes;
//! use par1_arrow::reader::{Columns, OpenOptions, ParquetFile, ScanOptions, VirtualColumn, col};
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
//!     .with_virtual_column(VirtualColumn::row_number_with_offset("line", 1))
//!     .with_filter(col("line").ge(3i64))
//!     .with_offset(1);
//!
//! let scan = file.scan(options)?;
//! // The plan uses zero-based file positions, before the scan offset.
//! assert_eq!(scan.planned_row_range()?, Some(2..4));
//! let mut reader = scan.into_reader(bytes.clone());
//! let batch = reader.next().unwrap()?;
//! let lines = batch.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
//! assert_eq!(lines.values().as_ref(), &[4]);
//! assert!(reader.next().is_none());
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

pub use pruning::{
    BoundingBox, GeospatialStatistics, StatisticsConverter, StatisticsTrustPolicy,
    check_bloom_filter, geography_bbox_may_intersect, geometry_bbox_may_intersect,
    prune_row_groups_by_bbox, row_group_may_match_bbox,
};
pub use settings_impl::{
    BatchFilter, ColumnFilter, GroupRows, IntoGroupRows, Rows, RowsBuilder, ScanFilter,
    VirtualColumn,
};
pub use virtual_type::{RowGroupIndex, RowNumber, is_virtual_column};

pub use par1_format::errors::{ParquetError, ParquetErrorKind, Result};
pub use par1_reader::file::{
    Column, ColumnChunk, ColumnChunksIter, ColumnsIter, PageIndexKind, PageIndexProvider,
    ParquetFooter, RowGroup, RowGroupChunksIter, RowGroupsIter, SharedPageIndex, SparsePageIndex,
};
pub use par1_reader::filter::{
    Collation, ColumnPredicate, ColumnSelector, ColumnStep, DynamicPredicate,
    DynamicPredicateSource, FilterExpr, FilterOrder, FloatComparison, PredicateSemantics,
    PredicateSnapshot, ScalarValue, ValuePredicate, col, row_group_index, row_number,
};
pub use par1_reader::io;
pub use par1_reader::io::{
    AsyncReadAt, FetchId, IoBudget, IoFetch, IoFuture, IoHints, IoIntent, IoRequest, IoScheduler,
    RangeKind, ReadAt, RequestId,
};
pub use par1_reader::metadata::{BloomFilterLoader, PageIndexLoader};
pub use par1_reader::scan::{AdaptiveFeedback, MemoryUsage, ScanMetrics, ScanPoll, SkipReason};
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
    pub use super::{
        AdaptiveFeedback, MemoryUsage, ParquetScan, ScanMetrics, ScanOptions, ScanPoll, SkipReason,
    };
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
        BatchFilter, BoundingBox, Collation, ColumnFilter, ColumnPredicate, ColumnSelector,
        ColumnStep, DynamicPredicate, DynamicPredicateSource, FilterExpr, FilterOrder,
        FloatComparison, PredicateSemantics, PredicateSnapshot, ScalarValue, ScanFilter,
        ValuePredicate, col, row_group_index, row_number,
    };
}

/// Read and open settings.
pub mod settings {
    pub use super::{
        Collation, Columns, FetchPolicy, FieldMatching, FloatComparison, FooterMode, FooterOptions,
        GroupRows, IndexErrorPolicy, IntoGroupRows, OpenOptions, PageIndexPolicy,
        PredicateSemantics, PruningOptions, Rows, RowsBuilder, SchemaOptions, Utf8Mode,
        VirtualColumn,
    };
}

// Keep the concurrency and sharing guarantees of the public Arrow API.
const _: () = {
    const fn send_static<T: Send + 'static>() {}
    const fn send_sync_static<T: Send + Sync + 'static + ?Sized>() {}
    const fn clone<T: Clone>() {}
    const fn copy<T: Copy>() {}
    const fn default<T: Default>() {}

    default::<AdaptiveFeedback>();
    clone::<AdaptiveFeedback>();
    send_sync_static::<AdaptiveFeedback>();
    default::<FloatComparison>();
    clone::<FloatComparison>();
    send_sync_static::<FloatComparison>();
    send_sync_static::<dyn DynamicPredicateSource>();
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
    send_sync_static::<ScanFilter>();
    clone::<FilterExpr>();
    send_sync_static::<FilterExpr>();
    send_sync_static::<DynamicPredicate>();
    send_sync_static::<PredicateSnapshot>();
    send_sync_static::<dyn ColumnFilter>();
    send_sync_static::<dyn BatchFilter>();
    clone::<PredicateSnapshot>();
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
