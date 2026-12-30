//! The reader's public paths agree at the crate root and in its submodules.

#![cfg(feature = "reader")]

use std::fs::File;

use par1::ir::{BitBuf, IrBatch, IrColumn};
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
    use reader::{driver, file, filter, io, metadata, pruning, scan, settings};
    let _: Option<reader::ParquetReader<File>> = None::<driver::ParquetReader<File>>;
    let _: Option<reader::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>> =
        None::<driver::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>>;

    same_types!(reader, scan;
        AdaptiveFeedback, MemoryUsage, ParquetScan, ScanMetrics, ScanOptions, SkipReason,
    );
    let _: Option<reader::ScanPoll<()>> = None::<scan::ScanPoll<()>>;

    same_types!(reader, metadata;
        BloomFilterLoader, MetadataLoader, PageIndexLoader,
    );
    let _: Option<reader::MetadataLoader<reader::ParquetFooter>> =
        None::<metadata::MetadataLoader<file::ParquetFooter>>;

    same_types!(reader, filter;
        ColumnPredicate, ColumnSelector, DynamicPredicate, PredicateSnapshot, ScanFilter, FilterOrder,
        FloatComparison, ValuePredicate, PredicateSemantics, ScalarValue, Collation,
    );
    let _: fn(&'static str) -> reader::ColumnSelector = reader::col;
    let _: fn(&'static str) -> filter::ColumnSelector = filter::col;
    let _: fn() -> reader::ColumnSelector = reader::row_number;
    let _: fn() -> filter::ColumnSelector = filter::row_number;
    let _: fn() -> reader::ColumnSelector = reader::row_group_index;
    let _: fn() -> filter::ColumnSelector = filter::row_group_index;
    same_traits!(reader, filter; $column_filter, $batch_filter, DynamicPredicateSource);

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
    let _: Option<reader::RowGroup<'_>> = None::<file::RowGroup<'_>>;
    let _: Option<reader::ColumnChunk<'_>> = None::<file::ColumnChunk<'_>>;
    let _: Option<reader::ColumnsIter<'_>> = None::<file::ColumnsIter<'_>>;
    let _: Option<reader::RowGroupsIter<'_>> = None::<file::RowGroupsIter<'_>>;
    let _: Option<reader::ColumnChunksIter<'_>> = None::<file::ColumnChunksIter<'_>>;
    let _: Option<reader::RowGroupChunksIter<'_>> = None::<file::RowGroupChunksIter<'_>>;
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

    same_types!(reader, settings;
        Columns, FetchPolicy, FieldMatching, FloatComparison, FooterMode, FooterOptions,
        GroupRows, IndexErrorPolicy, OpenOptions, PageIndexPolicy, PredicateSemantics,
        PruningOptions, Rows, RowsBuilder, SchemaOptions, Collation, Utf8Mode,
        VirtualColumn,
    );
    same_traits!(reader, settings; IntoGroupRows);
    }};
}

#[test]
fn native_reader_module_paths() {
    check_module_paths!(ColumnFilter, BatchFilter);
}

#[test]
fn reader_root_paths() {
    same_types!(par1, reader;
        AdaptiveFeedback, BloomFilterLoader, ColumnPredicate, ColumnSelector, Columns,
        DynamicPredicate, PredicateSnapshot, FetchId, FetchPolicy, FieldMatching, ScanFilter,
        FilterOrder, FloatComparison, FooterMode, FooterOptions, GroupRows, IndexErrorPolicy,
        IoBudget, IoFetch, IoHints, IoIntent, IoRequest, IoScheduler, LeafMapping, MemoryUsage,
        MetadataLoader, OpenOptions, PageIndexKind, PageIndexLoader, PageIndexPolicy, ParquetError,
        ParquetFile, ParquetFooter, ParquetScan, ValuePredicate, PredicateSemantics, PruningOptions,
        RangeKind, RequestId, Rows, RowsBuilder, ScalarValue, ScanMetrics, ScanOptions,
        SchemaOptions, SkipReason, SparsePageIndex, StatisticsTrustPolicy, Collation,
        Utf8Mode, VirtualColumn,
    );
    let _: fn(&'static str) -> par1::ColumnSelector = par1::col;
    let _: fn(&'static str) -> reader::ColumnSelector = reader::col;
    let _: fn() -> par1::ColumnSelector = par1::row_number;
    let _: fn() -> reader::ColumnSelector = reader::row_number;
    let _: fn() -> par1::ColumnSelector = par1::row_group_index;
    let _: fn() -> reader::ColumnSelector = reader::row_group_index;
    same_traits!(par1, reader;
        AsyncReadAt, BatchFilter, ColumnFilter, DynamicPredicateSource, IntoGroupRows, PageIndexProvider,
        ReadAt,
    );
    let _: par1::Result<()> = reader::Result::Ok(());
    let _: Option<par1::IoFuture<u64>> = None::<reader::IoFuture<u64>>;
    let _: Option<par1::ParquetReader<File>> = None::<reader::ParquetReader<File>>;
    let _: Option<par1::AsyncParquetReader<Box<dyn par1::AsyncReadAt>>> =
        None::<reader::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>>;
    let _: Option<par1::MetadataLoader<par1::ParquetFooter>> =
        None::<reader::MetadataLoader<reader::ParquetFooter>>;
    let _: Option<par1::RowGroup<'_>> = None::<reader::RowGroup<'_>>;
    let _: Option<par1::ColumnChunk<'_>> = None::<reader::ColumnChunk<'_>>;
    let _: Option<par1::ScanPoll<()>> = None::<reader::ScanPoll<()>>;
    let _: Option<par1::SharedPageIndex<()>> = None::<reader::SharedPageIndex<()>>;
    let _: Option<par1::StatisticsConverter<'_>> = None::<reader::StatisticsConverter<'_>>;
}

#[test]
fn reader_native_signatures() {
    use std::ops::Range;

    use par1::ir::schema::{IrField, IrSchema};

    type Reader = par1::ParquetReader<File>;
    type DecodeBatch = par1::Result<par1::ScanPoll<IrBatch>>;
    type NextBatch = Option<par1::Result<IrBatch>>;
    let _: fn(&mut Reader) -> NextBatch = Reader::next;
    let _: fn(&mut par1::ParquetScan) -> DecodeBatch = par1::ParquetScan::poll_batch;
    let _: fn(&par1::ParquetScan) -> par1::Result<Option<Range<u64>>> =
        par1::ParquetScan::planned_row_range;
    let _: fn(&par1::ParquetFile, &IrSchema) -> par1::Result<par1::ParquetFile> =
        par1::ParquetFile::with_requested_schema;
    let _: fn(&par1::ParquetFile, &IrSchema) -> par1::Result<par1::ParquetFile> =
        par1::ParquetFile::with_schema_hint;
    let _: fn(&par1::ParquetFooter, Range<u64>) -> par1::Result<Vec<usize>> =
        par1::ParquetFooter::row_groups_in_byte_range;
    let _: fn(&par1::RowGroup<'_>) -> Option<i64> = |rg| rg.total_compressed_size();
    let _: fn(&par1::RowGroup<'_>) -> par1::Result<i64> = |rg| rg.row_index_offset();
    let _: fn(par1::ScanOptions, par1::VirtualColumn) -> par1::ScanOptions =
        par1::ScanOptions::with_virtual_column;
    let _: fn(par1::ScanOptions, [par1::VirtualColumn; 0]) -> par1::ScanOptions =
        par1::ScanOptions::with_virtual_columns;
    let _: fn(BitBuf) -> par1::Rows = par1::Rows::mask;
    let _: fn(Range<u64>) -> par1::Rows = par1::Rows::exclude_range;
    let _: fn([u64; 0]) -> par1::Rows = par1::Rows::exclude_indices;
    let _: fn([Range<u64>; 0]) -> par1::Rows = par1::Rows::exclude_ranges;
    let _: fn(BitBuf) -> par1::Rows = par1::Rows::exclude_mask;
    let _: fn(BitBuf) -> par1::GroupRows = par1::GroupRows::mask;
    let _: fn(Range<usize>) -> par1::GroupRows = par1::GroupRows::exclude_range;
    let _: fn([usize; 0]) -> par1::GroupRows = par1::GroupRows::exclude_indices;
    let _: fn([Range<usize>; 0]) -> par1::GroupRows = par1::GroupRows::exclude_ranges;
    let _: fn(BitBuf) -> par1::GroupRows = par1::GroupRows::exclude_mask;
    let _: fn(&'static str, i64) -> par1::VirtualColumn =
        par1::VirtualColumn::row_number_with_offset;
    let _: fn(&par1::VirtualColumn) -> &IrField = par1::VirtualColumn::field;
    let _: fn(&par1::VirtualColumn) -> Option<i64> = par1::VirtualColumn::row_number_offset;
    let _: fn(&par1::StatisticsConverter<'_>, &[usize]) -> par1::Result<IrColumn> =
        |stats, row_groups| stats.row_group_mins(row_groups);
}
