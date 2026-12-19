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
    use reader::{driver, filter, io, metadata, pruning, scan, selection, settings};
    let _: Option<reader::ParquetReader<File>> = None::<driver::ParquetReader<File>>;
    let _: Option<reader::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>> =
        None::<driver::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>>;

    same_types!(reader, scan;
        MemoryUsage, ParquetScan, ScanMetrics, ScanOptions, SkipReason,
    );
    let _: Option<reader::ScanPoll<()>> = None::<scan::ScanPoll<()>>;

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

    same_types!(reader, metadata;
        BloomFilterLoader, FieldMatching, LeafMapping, MetadataDecoder, OpenOptions,
        PageIndexLoader, PageIndexPolicy, ParquetPageIndex, PreparedMetadata, SchemaOptions,
        Utf8Mode,
    );
    same_traits!(reader, metadata; PageIndexProvider);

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
    same_types!(reader, settings; FetchPolicy, Projection, PruningOptions, RowGroupSpec, VirtualColumn);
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
        Filter, FilterOrder, IoBudget, IoFetch, IoHints, IoIntent, IoRequest, IoScheduler,
        LeafMapping, MemoryUsage, MetadataDecoder, OpenOptions, PageIndexLoader, PageIndexPolicy,
        ParquetError, ParquetPageIndex, ParquetScan, Predicate, PreparedMetadata, Projection,
        PruningOptions, RangeKind, RequestId, RowGroupSpec, RowSelection, RowSelector, ScalarValue,
        ScanMetrics, ScanOptions, SchemaOptions, SkipReason, StatisticsTrustPolicy, Utf8Mode,
        VirtualColumn,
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
    let _: Option<par1::ScanPoll<()>> = None::<reader::ScanPoll<()>>;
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
    let _: fn(&par1::PreparedMetadata, &IrSchema) -> par1::Result<par1::PreparedMetadata> =
        par1::PreparedMetadata::with_requested_schema;
    let _: fn(BitSlice<'_>) -> par1::RowSelection = par1::RowSelection::from_mask;
    let _: fn(&par1::RowSelection) -> BitBuf = par1::RowSelection::to_mask;
    let _: fn(&par1::StatisticsConverter<'_>, &[usize]) -> par1::Result<IrColumn> =
        |stats, row_groups| stats.row_group_mins(row_groups);
}
