//! The reader's public paths agree at the crate root and in its submodules.

#![cfg(all(feature = "reader", feature = "arrow"))]

use std::fs::File;

use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{FieldRef, SchemaRef};
use par1::reader::{self, decoder, filter, io, metadata, pruning, selection, settings};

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

#[test]
fn reader_module_paths() {
    same_types!(reader, reader::reader; FileDecoderBuilder);
    let _: Option<reader::ParquetReader<File>> = None::<reader::reader::ParquetReader<File>>;

    same_types!(reader, decoder;
        DecodeMetrics, FileDecoder, FilterMetrics, MemoryUsage, RowGroupDecoder,
        RowGroupReport, SkipReason,
    );
    let _: Option<reader::PollDecode<()>> = None::<decoder::PollDecode<()>>;

    same_types!(reader, filter;
        ColumnPredicate, ColumnTarget, Filter, FilterOrder, ScalarValue,
    );
    same_traits!(reader, filter; ArrayEvaluator, BatchEvaluator, DynamicColumnFilter);

    same_types!(reader, io;
        IoBudget, IoHints, IoIntent, IoRequest, IoScheduler, PhysicalRead, PhysicalReadId,
        RangeKind, RequestId,
    );
    same_traits!(reader, io; AsyncReadAt, ReadAt);
    let _: Option<reader::IoFuture<u64>> = None::<io::IoFuture<u64>>;

    same_types!(reader, metadata;
        BloomFilterLoader, FieldMatching, LeafMapping, MetadataDecoder, OpenConfig,
        PageIndexLoader, PageIndexPolicy, ParquetPageIndex, ReaderMetadata, SchemaOptions,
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
}

#[test]
fn reader_root_paths() {
    same_types!(par1, reader;
        ColumnPredicate, ColumnTarget, DecodeMetrics, FetchPolicy, FieldMatching, FileDecoder,
        FileDecoderBuilder, Filter, FilterMetrics, FilterOrder, IoBudget, IoHints, IoIntent,
        IoRequest, IoScheduler, LeafMapping, MemoryUsage, MetadataDecoder, OpenConfig,
        PageIndexLoader, PageIndexPolicy, ParquetError, ParquetPageIndex, PhysicalRead,
        PhysicalReadId, Projection, PruningOptions, RangeKind, ReaderMetadata, RequestId,
        RowGroupDecoder, RowGroupReport, RowGroupSpec, RowSelection, RowSelector, ScalarValue,
        SchemaOptions, SkipReason, Utf8Mode, VirtualColumn,
    );
    same_traits!(par1, reader;
        ArrayEvaluator, AsyncReadAt, BatchEvaluator, DynamicColumnFilter, PageIndexProvider, ReadAt,
    );
    let _: par1::Result<()> = reader::Result::Ok(());
    let _: Option<par1::IoFuture<u64>> = None::<reader::IoFuture<u64>>;
    let _: Option<par1::ParquetReader<File>> = None::<reader::ParquetReader<File>>;
    let _: Option<par1::PollDecode<()>> = None::<reader::PollDecode<()>>;
}

#[test]
fn reader_arrow_signatures() {
    type Reader = reader::ParquetReader<File>;
    type DecodeBatch = reader::Result<reader::PollDecode<RecordBatch>>;
    type NextBatch = Option<reader::Result<RecordBatch>>;
    let _: fn(&mut Reader) -> NextBatch = Reader::next;
    let _: fn(&mut reader::RowGroupDecoder) -> NextBatch = reader::RowGroupDecoder::next;
    let _: fn(&mut reader::FileDecoder) -> DecodeBatch = reader::FileDecoder::poll_batch;
    let _: fn(&reader::ReaderMetadata) -> &SchemaRef = metadata::ReaderMetadata::arrow_schema;
    let _: fn(&reader::ReaderMetadata, SchemaRef) -> reader::Result<reader::ReaderMetadata> =
        metadata::ReaderMetadata::with_requested_schema;
    let _: fn(&reader::LeafMapping, usize) -> Option<&FieldRef> =
        metadata::LeafMapping::arrow_field_for_leaf;
    let _: fn(BooleanBuffer) -> reader::RowSelection = selection::RowSelection::from_mask;
    let _: fn(&reader::RowSelection) -> BooleanBuffer = selection::RowSelection::to_mask;

    type ArrayEval = fn(&dyn filter::ArrayEvaluator, &dyn Array) -> reader::Result<BooleanArray>;
    type BatchEval = fn(&dyn filter::BatchEvaluator, &RecordBatch) -> reader::Result<BooleanArray>;
    let _: ArrayEval = |eval, array| eval.evaluate(array);
    let _: BatchEval = |eval, batch| eval.evaluate(batch);

    type Targets<'a> = &'a [(usize, usize)];
    let _: fn(
        &metadata::ReaderMetadata,
        Targets<'_>,
    ) -> reader::Result<metadata::BloomFilterLoader> = metadata::BloomFilterLoader::new;
    let _: fn(&pruning::StatisticsConverter<'_>, &[usize]) -> reader::Result<ArrayRef> =
        |stats, row_groups| stats.row_group_mins(row_groups);
}
