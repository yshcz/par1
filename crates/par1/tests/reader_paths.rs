//! The reader's public paths agree at the crate root and in its submodules.

#![cfg(feature = "reader")]

use std::fs::File;

use par1::ir::{Bitmap, IrBatch, IrColumn, Mask};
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
    use reader::{decoder, filter, io, metadata, pruning, selection, settings};
    same_types!(reader, reader::reader; ReadOptions);
    let _: Option<reader::ParquetReader<File>> = None::<reader::reader::ParquetReader<File>>;
    let _: Option<reader::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>> =
        None::<reader::reader::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>>;

    same_types!(reader, decoder;
        DecodeMetrics, FileDecoder, FilterMetrics, MemoryUsage, RowGroupDecoder,
        RowGroupReport, SkipReason,
    );
    let _: Option<reader::PollDecode<()>> = None::<decoder::PollDecode<()>>;

    same_types!(reader, filter;
        ColumnPred, ColumnTarget, Filter, FilterOrder, ScalarValue,
    );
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
        BloomFilterLoader, ColumnPred, ColumnTarget, DecodeMetrics, FetchId, FetchPolicy,
        FieldMatching, FileDecoder, Filter, FilterMetrics, FilterOrder,
        IoBudget, IoFetch, IoHints, IoIntent, IoRequest, IoScheduler, LeafMapping, MemoryUsage,
        MetadataDecoder, OpenOptions, PageIndexLoader, PageIndexPolicy, ParquetError,
        ParquetPageIndex, PreparedMetadata, Projection, PruningOptions, RangeKind, ReadOptions,
        RequestId,
        RowGroupDecoder, RowGroupReport, RowGroupSpec, RowSelection, RowSelector, ScalarValue,
        SchemaOptions, SkipReason, StatisticsTrustPolicy, Utf8Mode, VirtualColumn,
    );
    same_traits!(par1, reader;
        AsyncReadAt, BatchFilter, ColumnFilter, DynamicFilter, PageIndexProvider, ReadAt,
    );
    let _: par1::Result<()> = reader::Result::Ok(());
    let _: Option<par1::IoFuture<u64>> = None::<reader::IoFuture<u64>>;
    let _: Option<par1::ParquetReader<File>> = None::<reader::ParquetReader<File>>;
    let _: Option<par1::AsyncParquetReader<Box<dyn par1::AsyncReadAt>>> =
        None::<reader::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>>;
    let _: Option<par1::PollDecode<()>> = None::<reader::PollDecode<()>>;
    let _: Option<par1::StatisticsConverter<'_>> = None::<reader::StatisticsConverter<'_>>;
}

#[test]
fn reader_native_signatures() {
    use par1::ir::schema::Schema;

    type Reader = par1::ParquetReader<File>;
    type DecodeBatch = par1::Result<par1::PollDecode<IrBatch>>;
    type NextBatch = Option<par1::Result<IrBatch>>;
    let _: fn(&mut Reader) -> NextBatch = Reader::next;
    let _: fn(&mut par1::RowGroupDecoder) -> NextBatch = par1::RowGroupDecoder::next_batch;
    let _: fn(&mut par1::FileDecoder) -> DecodeBatch = par1::FileDecoder::poll_batch;
    let _: fn(&par1::PreparedMetadata, &Schema) -> par1::Result<par1::PreparedMetadata> =
        par1::PreparedMetadata::with_requested_schema;
    let _: fn(Mask<'_>) -> par1::RowSelection = par1::RowSelection::from_mask;
    let _: fn(&par1::RowSelection) -> Bitmap = par1::RowSelection::to_mask;
    let _: fn(&par1::StatisticsConverter<'_>, &[usize]) -> par1::Result<IrColumn> =
        |stats, row_groups| stats.row_group_mins(row_groups);
}

#[cfg(feature = "arrow")]
#[test]
fn reader_arrow_signatures() {
    use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch};
    use arrow_buffer::BooleanBuffer;
    use arrow_schema::{FieldRef, SchemaRef};
    use par1::arrow::reader::{self, filter, metadata, pruning, selection};

    check_module_paths!(ArrayFilter, BatchFilter);
    type Reader = reader::ParquetReader<File>;
    type DecodeBatch = reader::Result<reader::PollDecode<RecordBatch>>;
    type NextBatch = Option<reader::Result<RecordBatch>>;
    let _: fn(&mut Reader) -> NextBatch = Reader::next;
    let _: fn(&mut reader::RowGroupDecoder) -> NextBatch = reader::RowGroupDecoder::next;
    let _: fn(&mut reader::FileDecoder) -> DecodeBatch = reader::FileDecoder::poll_batch;
    let _: fn(&reader::PreparedMetadata) -> &SchemaRef = metadata::PreparedMetadata::arrow_schema;
    let _: fn(&reader::PreparedMetadata, SchemaRef) -> reader::Result<reader::PreparedMetadata> =
        metadata::PreparedMetadata::with_requested_schema;
    let _: fn(&reader::LeafMapping, usize) -> Option<&FieldRef> =
        metadata::LeafMapping::arrow_field_for_leaf;
    let _: fn(BooleanBuffer) -> reader::RowSelection = selection::RowSelection::from_mask;
    let _: fn(&reader::RowSelection) -> BooleanBuffer = selection::RowSelection::to_mask;

    type ArrayFn = fn(&dyn filter::ArrayFilter, &dyn Array) -> reader::Result<BooleanArray>;
    type BatchFn = fn(&dyn filter::BatchFilter, &RecordBatch) -> reader::Result<BooleanArray>;
    let _: ArrayFn = |f, array| f.filter(array);
    let _: BatchFn = |f, batch| f.filter(batch);

    type Targets<'a> = &'a [(usize, usize)];
    let _: fn(
        &metadata::PreparedMetadata,
        Targets<'_>,
    ) -> reader::Result<metadata::BloomFilterLoader> = metadata::BloomFilterLoader::new;
    let _: fn(&pruning::StatisticsConverter<'_>, &[usize]) -> reader::Result<ArrayRef> =
        |stats, row_groups| stats.row_group_mins(row_groups);
}
