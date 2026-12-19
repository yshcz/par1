//! The reader's public paths agree at the crate root and in its submodules.

#![cfg(feature = "reader")]

use std::fs::File;

use par1::ir::{BitBuf, BitSlice, IrBatch, IrColumn};
use par1::reader;

// These assignments check identity as well as whether each path resolves.
macro_rules! same_types {
    ($left:path, $right:path; $($name:ident),+ $(,)?) => {{
        use $left as left;
        use $right as right;
        $(let _: Option<left::$name> = None::<right::$name>;)+
    }};
}

macro_rules! same_traits {
    ($left:path, $right:path; $($name:ident),+ $(,)?) => {{
        use $left as left;
        use $right as right;
        $(let _: Option<&dyn left::$name> = None::<&dyn right::$name>;)+
    }};
}

macro_rules! check_module_paths {
    ($column_filter:ident, $batch_filter:ident) => {{
    use reader::{driver, file, filter, io, metadata, pruning, scan, selection, settings};
    let _: Option<reader::ParquetReader<File>> = None::<driver::ParquetReader<File>>;
    let _: Option<reader::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>> =
        None::<driver::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>>;

    same_types!(reader, scan;
        MemoryUsage, ParquetScan, ScanMetrics, ScanOptions, SkipReason,
    );
    let _: Option<reader::ScanPoll<()>> = None::<scan::ScanPoll<()>>;

    same_types!(reader, metadata;
        BloomFilterLoader, MetadataLoader, PageIndexLoader,
    );
    let _: Option<reader::MetadataLoader<reader::ParquetFooter>> =
        None::<metadata::MetadataLoader<file::ParquetFooter>>;

    same_types!(reader, filter;
        ColumnCondition, ColumnSelector, Filter, FilterOrder, Predicate, ScalarValue,
    );
    let _: fn(&'static str) -> reader::ColumnSelector = reader::col;
    let _: fn(&'static str) -> filter::ColumnSelector = filter::col;
    same_traits!(reader, filter; $column_filter, $batch_filter, DynamicFilter);

    same_types!(reader, io;
        FetchId, IoBudget, IoFetch, IoHints, IoIntent, IoRequest, IoScheduler, RangeKind,
        RequestId,
    );
    same_traits!(reader, io; AsyncReadAt, ReadAt);
    let _: Option<reader::IoFuture<u64>> = None::<io::IoFuture<u64>>;

    same_types!(reader, file;
        LeafMapping, PageIndexKind, ParquetFile, ParquetFooter, SparsePageIndex,
    );
    let _: Option<reader::Column<'_>> = None::<file::Column<'_>>;
    let _: Option<reader::ColumnChunk<'_>> = None::<file::ColumnChunk<'_>>;
    let _: Option<reader::ColumnChunksIter<'_>> = None::<file::ColumnChunksIter<'_>>;
    let _: Option<reader::ColumnsIter<'_>> = None::<file::ColumnsIter<'_>>;
    let _: Option<reader::RowGroup<'_>> = None::<file::RowGroup<'_>>;
    let _: Option<reader::RowGroupChunksIter<'_>> = None::<file::RowGroupChunksIter<'_>>;
    let _: Option<reader::RowGroupsIter<'_>> = None::<file::RowGroupsIter<'_>>;
    same_traits!(reader, file; PageIndexProvider);
    let _: Option<reader::SharedPageIndex<()>> = None::<file::SharedPageIndex<()>>;

    same_types!(reader, pruning; StatisticsTrustPolicy);
    let _: Option<reader::StatisticsConverter<'_>> = None::<pruning::StatisticsConverter<'_>>;
    type BloomProbe = fn(
        &par1::format::bloom_filter::Sbbf,
        &reader::ScalarValue,
        &par1::format::schema::ColumnDescriptor,
    ) -> reader::Result<bool>;
    let _: BloomProbe = reader::check_bloom_filter;
    let _: BloomProbe = pruning::check_bloom_filter;

    same_types!(reader, selection; RowSelection, RowSelector);
    same_types!(reader, settings;
        FetchPolicy, FieldMatching, FooterMode, FooterOptions, IndexErrorPolicy, OpenOptions,
        PageIndexPolicy, Projection, PruningOptions, RowGroupSpec, SchemaOptions, Utf8Mode,
        VirtualColumn,
    );
    }};
}

#[test]
fn native_reader_module_paths() {
    check_module_paths!(ColumnFilter, BatchFilter);
}

#[test]
fn reader_root_paths() {
    same_types!(par1, reader;
        BloomFilterLoader, ColumnCondition, ColumnSelector, FetchId, FetchPolicy, FieldMatching,
        Filter, FilterOrder, FooterMode, FooterOptions, IndexErrorPolicy, IoBudget, IoFetch,
        IoHints, IoIntent, IoRequest, IoScheduler, LeafMapping, MemoryUsage, MetadataLoader,
        OpenOptions, PageIndexKind, PageIndexLoader, PageIndexPolicy, ParquetError, ParquetFile,
        ParquetFooter, ParquetScan, Predicate, Projection, PruningOptions, RangeKind, RequestId,
        RowGroupSpec, RowSelection, RowSelector, ScalarValue, ScanMetrics, ScanOptions,
        SchemaOptions, SkipReason, SparsePageIndex, StatisticsTrustPolicy, Utf8Mode, VirtualColumn,
    );
    let _: fn(&'static str) -> par1::ColumnSelector = par1::col;
    let _: fn(&'static str) -> reader::ColumnSelector = reader::col;
    same_traits!(par1, reader;
        AsyncReadAt, BatchFilter, ColumnFilter, DynamicFilter, PageIndexProvider, ReadAt,
    );
    let _: par1::Result<()> = reader::Result::Ok(());
    let _: Option<par1::IoFuture<u64>> = None::<reader::IoFuture<u64>>;
    let _: Option<par1::ParquetReader<File>> = None::<reader::ParquetReader<File>>;
    let _: Option<par1::AsyncParquetReader<Box<dyn par1::AsyncReadAt>>> =
        None::<reader::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>>;
    let _: Option<par1::MetadataLoader<par1::ParquetFooter>> =
        None::<reader::MetadataLoader<reader::ParquetFooter>>;
    let _: Option<par1::Column<'_>> = None::<reader::Column<'_>>;
    let _: Option<par1::ColumnChunk<'_>> = None::<reader::ColumnChunk<'_>>;
    let _: Option<par1::ColumnChunksIter<'_>> = None::<reader::ColumnChunksIter<'_>>;
    let _: Option<par1::ColumnsIter<'_>> = None::<reader::ColumnsIter<'_>>;
    let _: Option<par1::RowGroup<'_>> = None::<reader::RowGroup<'_>>;
    let _: Option<par1::RowGroupChunksIter<'_>> = None::<reader::RowGroupChunksIter<'_>>;
    let _: Option<par1::RowGroupsIter<'_>> = None::<reader::RowGroupsIter<'_>>;
    let _: Option<par1::ScanPoll<()>> = None::<reader::ScanPoll<()>>;
    let _: Option<par1::SharedPageIndex<()>> = None::<reader::SharedPageIndex<()>>;
    let _: Option<par1::StatisticsConverter<'_>> = None::<reader::StatisticsConverter<'_>>;
}

#[test]
fn reader_native_signatures() {
    use par1::ir::schema::IrSchema;

    type Reader = par1::ParquetReader<File>;
    type PollBatch = par1::Result<par1::ScanPoll<IrBatch>>;
    type NextBatch = Option<par1::Result<IrBatch>>;
    let _: fn(&mut Reader) -> NextBatch = Reader::next;
    let _: fn(&mut par1::ParquetScan) -> PollBatch = par1::ParquetScan::poll_batch;
    let _: fn(&par1::ParquetFile, &IrSchema) -> par1::Result<par1::ParquetFile> =
        par1::ParquetFile::with_requested_schema;
    let _: fn(BitSlice<'_>) -> par1::RowSelection = par1::RowSelection::from_mask;
    let _: fn(&par1::RowSelection) -> BitBuf = par1::RowSelection::to_mask;
    let _: fn(&par1::StatisticsConverter<'_>, &[usize]) -> par1::Result<IrColumn> =
        |stats, row_groups| stats.row_group_mins(row_groups);
}
