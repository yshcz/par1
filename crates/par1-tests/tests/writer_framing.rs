//! Tests of `par1_writer::file::FileFramer` against `parquet`'s
//! `SerializedFileWriter`, and of files whose page headers come from
//! `par1_format::page_header`.
//!
//! `parquet`'s column writer encodes the chunks; both writers frame the same
//! chunks, the framer after they are converted to the native types.

use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Int32Array, Int64Array, RecordBatch};
use bytes::Bytes;
use par1_format::bloom_filter::Sbbf as NativeSbbf;
use par1_format::metadata::{
    self as native, ColumnChunkMetadata, ColumnIndex, ColumnIndexBuilder, LevelHistogram,
    OffsetIndex, OffsetIndexBuilder, PageEncodingStats, PageLocation, RowGroupMetadata,
    encode_column_index, encode_footer, encode_offset_index,
};
use par1_format::page_header::{
    DataPageV1Header, DataPageV2Header, DictionaryPageHeader, PageStatistics,
    encode_data_page_v1_header, encode_data_page_v2_header, encode_dictionary_page_header,
};
use par1_format::schema as ns;
use par1_format::statistics::{MinMaxEncoding, StatValue, Statistics};
use par1_format::types::{
    BoundaryOrder, CompressionCodec, Encoding, EncodingMask, LogicalType, PageType, PhysicalType,
    Repetition,
};
use par1_writer::file::{self, ColumnCloseResult, FileFramer, FramerOptions};
use parquet::arrow::arrow_reader::{
    ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection, RowSelector,
};
use parquet::basic as pq;
use parquet::bloom_filter::Sbbf;
use parquet::column::writer::{ColumnWriter, get_column_writer};
use parquet::data_type::{AsBytes, ByteArray};
use parquet::errors::Result;
use parquet::file::metadata::{
    KeyValue, PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader, SortingColumn,
};
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::page_index::offset_index::OffsetIndexMetaData;
use parquet::file::properties::{
    BloomFilterPosition, EnabledStatistics, WriterProperties, WriterPropertiesPtr, WriterVersion,
};
use parquet::file::statistics::Statistics as PqStatistics;
use parquet::file::writer::{SerializedFileWriter, SerializedPageWriter, TrackedWrite};
use parquet::schema::parser::parse_message_type;
use parquet::schema::types::{ColumnPath, SchemaDescPtr, SchemaDescriptor};

const SCHEMA: &str = "
message schema {
    required int32 a;
    optional int64 b;
    optional binary s (STRING);
    optional double d;
}";

/// A schema of `message` for `parquet` and the same schema for the framer.
/// Leaves are top-level primitive fields, the only ones the tests use.
fn schema(message: &str) -> (SchemaDescPtr, Arc<ns::SchemaDescriptor>) {
    let root = parse_message_type(message).unwrap();
    let fields = root
        .get_fields()
        .iter()
        .map(|field| {
            let info = field.get_basic_info();
            let logical_type = info.logical_type_ref().map(|t| match t {
                pq::LogicalType::String => LogicalType::String,
                t => unimplemented!("{t:?}"),
            });
            ns::PrimitiveType::builder(
                field.name(),
                PhysicalType::try_from(field.get_physical_type() as i32).unwrap(),
            )
            .with_repetition(Repetition::try_from(info.repetition() as i32).unwrap())
            .with_logical_type(logical_type)
            .build()
            .unwrap()
            .into()
        })
        .collect();
    let native = ns::GroupType::builder(root.name())
        .with_fields(fields)
        .build()
        .unwrap();

    (
        Arc::new(SchemaDescriptor::new(Arc::new(root))),
        Arc::new(ns::SchemaDescriptor::new(native)),
    )
}

/// The framer options of `props`.
fn options(props: &WriterProperties) -> FramerOptions {
    FramerOptions {
        writer_version: props.writer_version().as_num(),
        created_by: props.created_by().to_string(),
        key_value_metadata: props
            .key_value_metadata()
            .map(|kv| kv.iter().map(native_kv).collect()),
        sorting_columns: props
            .sorting_columns()
            .map(|c| c.iter().map(native_sorting_column).collect()),
        bloom_filter_position: match props.bloom_filter_position() {
            BloomFilterPosition::AfterRowGroup => file::BloomFilterPosition::AfterRowGroup,
            BloomFilterPosition::End => file::BloomFilterPosition::End,
        },
        offset_index_disabled: props.offset_index_disabled(),
        write_path_in_schema: props.write_path_in_schema(),
    }
}

fn native_kv(kv: &KeyValue) -> native::KeyValue {
    native::KeyValue::new(kv.key.clone(), kv.value.clone())
}

fn native_sorting_column(c: &SortingColumn) -> native::SortingColumn {
    native::SortingColumn::new(c.column_idx, c.descending, c.nulls_first)
}

fn native_encoding(e: pq::Encoding) -> Encoding {
    Encoding::try_from(e as i32).unwrap()
}

fn native_compression(c: pq::Compression) -> CompressionCodec {
    match c {
        pq::Compression::UNCOMPRESSED => CompressionCodec::UNCOMPRESSED,
        pq::Compression::SNAPPY => CompressionCodec::SNAPPY,
        pq::Compression::GZIP(_) => CompressionCodec::GZIP,
        pq::Compression::LZO => CompressionCodec::LZO,
        pq::Compression::BROTLI(_) => CompressionCodec::BROTLI,
        pq::Compression::LZ4 => CompressionCodec::LZ4,
        pq::Compression::ZSTD(_) => CompressionCodec::ZSTD,
        pq::Compression::LZ4_RAW => CompressionCodec::LZ4_RAW,
    }
}

fn native_statistics(stats: &PqStatistics) -> Statistics {
    let encoding = match (
        stats.is_min_max_deprecated(),
        stats.is_min_max_backwards_compatible(),
    ) {
        (true, _) => MinMaxEncoding::DeprecatedOnly,
        (false, true) => MinMaxEncoding::CurrentAndDeprecated,
        (false, false) => MinMaxEncoding::Current,
    };
    Statistics::new(
        stats.min_bytes_opt().map(StatValue::new),
        stats.max_bytes_opt().map(StatValue::new),
    )
    .with_distinct_count(stats.distinct_count_opt())
    .with_null_count(stats.null_count_opt())
    .with_min_max_encoding(encoding)
    .with_min_is_exact(stats.min_is_exact())
    .with_max_is_exact(stats.max_is_exact())
    .with_nan_count(stats.nan_count_opt())
}

fn native_histogram(h: &parquet::file::metadata::LevelHistogram) -> LevelHistogram {
    LevelHistogram::from(h.values().to_vec())
}

fn native_chunk(m: &parquet::file::metadata::ColumnChunkMetaData) -> ColumnChunkMetadata {
    let mut chunk = ColumnChunkMetadata::default();
    chunk.set_file_path(m.file_path().map(str::to_owned));
    chunk.set_file_offset(m.file_offset());
    chunk.set_compression(native_compression(m.compression()));
    chunk.set_encodings(EncodingMask::try_new(m.encodings_mask().as_i32()).unwrap());
    chunk.set_num_values(m.num_values());
    chunk.set_total_uncompressed_size(m.uncompressed_size());
    chunk.set_total_compressed_size(m.compressed_size());
    chunk.set_data_page_offset(m.data_page_offset());
    chunk.set_index_page_offset(m.index_page_offset());
    chunk.set_dictionary_page_offset(m.dictionary_page_offset());
    chunk.set_statistics(m.statistics().map(native_statistics));
    chunk.set_encoding_stats(m.page_encoding_stats().map(|stats| {
        stats
            .iter()
            .map(|s| {
                PageEncodingStats::new(
                    PageType::try_from(s.page_type as i32).unwrap(),
                    native_encoding(s.encoding),
                    s.count,
                )
            })
            .collect()
    }));
    chunk.set_bloom_filter_offset(m.bloom_filter_offset());
    chunk.set_bloom_filter_length(m.bloom_filter_length());
    chunk.set_unencoded_byte_array_data_bytes(m.unencoded_byte_array_data_bytes());
    chunk.set_repetition_level_histogram(m.repetition_level_histogram().map(native_histogram));
    chunk.set_definition_level_histogram(m.definition_level_histogram().map(native_histogram));
    chunk.set_offset_index_offset(m.offset_index_offset());
    chunk.set_offset_index_length(m.offset_index_length());
    chunk.set_column_index_offset(m.column_index_offset());
    chunk.set_column_index_length(m.column_index_length());
    chunk
}

fn native_row_group(rg: &parquet::file::metadata::RowGroupMetaData) -> RowGroupMetadata {
    let mut row_group = RowGroupMetadata::from_columns(rg.columns().iter().map(native_chunk));
    row_group.set_total_byte_size(rg.total_byte_size());
    row_group.set_num_rows(rg.num_rows());
    row_group.set_sorting_columns(
        rg.sorting_columns()
            .map(|c| c.iter().map(native_sorting_column).collect()),
    );
    row_group.set_file_offset(rg.file_offset());
    row_group.set_ordinal(rg.ordinal().and_then(|o| i16::try_from(o).ok()));
    row_group
}

/// The min and max of page `i` of a column index, PLAIN-encoded.
fn min_max(index: &ColumnIndexMetaData, i: usize) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    macro_rules! values {
        ($index:expr) => {
            (
                $index.min_value(i).map(|v| v.as_bytes().to_vec()),
                $index.max_value(i).map(|v| v.as_bytes().to_vec()),
            )
        };
    }
    match index {
        ColumnIndexMetaData::BOOLEAN(x) => values!(x),
        ColumnIndexMetaData::INT32(x) => values!(x),
        ColumnIndexMetaData::INT64(x) => values!(x),
        ColumnIndexMetaData::INT96(x) => values!(x),
        ColumnIndexMetaData::FLOAT(x) => values!(x),
        ColumnIndexMetaData::DOUBLE(x) => values!(x),
        ColumnIndexMetaData::BYTE_ARRAY(x) | ColumnIndexMetaData::FIXED_LEN_BYTE_ARRAY(x) => (
            x.min_value(i).map(<[u8]>::to_vec),
            x.max_value(i).map(<[u8]>::to_vec),
        ),
    }
}

fn native_column_index(index: &ColumnIndexMetaData, physical_type: PhysicalType) -> ColumnIndex {
    let mut builder = ColumnIndexBuilder::new(physical_type);

    for page in 0..index.num_pages() as usize {
        let (min, max) = min_max(index, page);
        builder.append(
            index.is_null_page(page),
            min.as_deref().unwrap_or_default(),
            max.as_deref().unwrap_or_default(),
            index.null_count(page),
            index.nan_count(page),
        );
        builder.append_histograms(
            index.repetition_level_histogram(page),
            index.definition_level_histogram(page),
        );
    }

    let order = index.get_boundary_order().unwrap();
    builder.set_boundary_order(BoundaryOrder::try_from(order as i32).unwrap());
    builder.build().unwrap()
}

fn native_offset_index(index: &OffsetIndexMetaData) -> OffsetIndex {
    let page_locations = index
        .page_locations()
        .iter()
        .map(|l| PageLocation::new(l.offset, l.compressed_page_size, l.first_row_index))
        .collect();
    OffsetIndex::new(
        page_locations,
        index.unencoded_byte_array_data_bytes().cloned(),
    )
}

fn native_bloom_filter(filter: &Sbbf) -> NativeSbbf {
    let mut bytes = Vec::new();
    filter.write(&mut bytes).unwrap();
    NativeSbbf::from_bytes(&bytes).unwrap()
}

/// A chunk as `parquet`'s column writer closed it, and the same chunk for
/// the framer.
#[derive(Clone)]
struct Chunk {
    bytes: Vec<u8>,
    reference: parquet::column::writer::ColumnCloseResult,
    close: ColumnCloseResult,
}

impl Chunk {
    /// The chunk of `reference`, of the native leaf `column`.
    fn new(
        bytes: Vec<u8>,
        reference: parquet::column::writer::ColumnCloseResult,
        column: Arc<ns::ColumnDescriptor>,
    ) -> Self {
        let physical_type =
            PhysicalType::try_from(reference.metadata.column_descr().physical_type() as i32)
                .unwrap();
        let mut close = ColumnCloseResult::new(
            column,
            reference.bytes_written,
            reference.rows_written,
            native_chunk(&reference.metadata),
        );
        close.bloom_filter = reference.bloom_filter.as_ref().map(native_bloom_filter);
        close.column_index = reference
            .column_index
            .as_ref()
            .map(|index| native_column_index(index, physical_type));
        close.offset_index = reference.offset_index.as_ref().map(native_offset_index);

        Self {
            bytes,
            reference,
            close,
        }
    }
}

/// Encodes rows `rows` of column `column` of `descr` with `parquet`'s column
/// writer into a buffer of its own, as `ArrowWriter` does before
/// `append_column`; `native` is the same schema for the framer.
fn encode(
    (descr, native): &(SchemaDescPtr, Arc<ns::SchemaDescriptor>),
    column: usize,
    props: &WriterPropertiesPtr,
    rows: Range<usize>,
) -> Chunk {
    let mut sink = TrackedWrite::new(Vec::new());
    let close = {
        let page_writer = Box::new(SerializedPageWriter::new(&mut sink));
        let mut writer = get_column_writer(
            descr.column(column),
            WriterPropertiesPtr::clone(props),
            page_writer,
        );

        write_values(&mut writer, rows);
        writer.close().unwrap()
    };

    Chunk::new(
        sink.into_inner().unwrap(),
        close,
        Arc::clone(native.column(column)),
    )
}

fn write_values(writer: &mut ColumnWriter<'_>, rows: Range<usize>) {
    fn levels(rows: &Range<usize>, null: impl Fn(usize) -> bool) -> Vec<i16> {
        rows.clone().map(|i| i16::from(!null(i))).collect()
    }

    match writer {
        ColumnWriter::Int32ColumnWriter(w) => {
            let values: Vec<i32> = rows.map(|i| i as i32).collect();
            w.write_batch(&values, None, None).unwrap();
        }
        ColumnWriter::Int64ColumnWriter(w) => {
            let null = |i: usize| i.is_multiple_of(3);
            let values: Vec<i64> = rows
                .clone()
                .filter(|&i| !null(i))
                .map(|i| (i % 7) as i64 - 3)
                .collect();

            w.write_batch(&values, Some(&levels(&rows, null)), None)
                .unwrap();
        }
        ColumnWriter::ByteArrayColumnWriter(w) => {
            let null = |i: usize| i.is_multiple_of(5);
            let values: Vec<ByteArray> = rows
                .clone()
                .filter(|&i| !null(i))
                .map(|i| ByteArray::from(format!("value-{}", i % 13).as_str()))
                .collect();

            w.write_batch(&values, Some(&levels(&rows, null)), None)
                .unwrap();
        }
        ColumnWriter::DoubleColumnWriter(w) => {
            let null = |i: usize| i.is_multiple_of(4);
            let values: Vec<f64> = rows
                .clone()
                .filter(|&i| !null(i))
                .map(|i| {
                    if i.is_multiple_of(11) {
                        f64::NAN
                    } else {
                        i as f64 * 0.5 - 10.0
                    }
                })
                .collect();

            w.write_batch(&values, Some(&levels(&rows, null)), None)
                .unwrap();
        }
        _ => unreachable!("not in the test schema"),
    }
}

fn encode_row_groups(
    schema: &(SchemaDescPtr, Arc<ns::SchemaDescriptor>),
    props: &WriterPropertiesPtr,
    row_groups: &[usize],
) -> Vec<Vec<Chunk>> {
    let mut start = 0;

    row_groups
        .iter()
        .map(|&rows| {
            let range = start..start + rows;
            start += rows;
            (0..schema.0.num_columns())
                .map(|c| encode(schema, c, props, range.clone()))
                .collect()
        })
        .collect()
}

/// Splits a chunk at its dictionary page and at every data page, so it is
/// handed over as several buffers in file order, including an empty one.
fn split<'a>(bytes: &'a [u8], close: &ColumnCloseResult) -> Vec<&'a [u8]> {
    let metadata = &close.metadata;
    let mut cuts = vec![0];

    if metadata.dictionary_page_offset().is_some() {
        cuts.push(metadata.data_page_offset() as usize);
    }

    if let Some(index) = &close.offset_index {
        cuts.extend(index.page_locations().iter().map(|l| l.offset() as usize));
    }

    cuts.push(bytes.len());
    cuts.sort_unstable();
    let mut parts: Vec<&[u8]> = cuts.windows(2).map(|w| &bytes[w[0]..w[1]]).collect();
    parts.insert(parts.len() / 2, &[]);
    parts
}

fn write_old(
    descr: &SchemaDescPtr,
    props: &WriterPropertiesPtr,
    row_groups: &[Vec<Chunk>],
    late_kv: &[KeyValue],
) -> (Bytes, ParquetMetaData) {
    let mut out = Vec::new();
    let mut writer = SerializedFileWriter::new(
        &mut out,
        descr.root_schema_ptr(),
        WriterPropertiesPtr::clone(props),
    )
    .unwrap();

    for chunks in row_groups {
        let mut row_group = writer.next_row_group().unwrap();
        for chunk in chunks {
            row_group
                .append_column(&Bytes::from(chunk.bytes.clone()), chunk.reference.clone())
                .unwrap();
        }

        row_group.close().unwrap();
    }

    for kv in late_kv {
        writer.append_key_value_metadata(kv.clone());
    }

    let metadata = writer.close().unwrap();
    (Bytes::from(out), metadata)
}

fn write_new(
    descr: &Arc<ns::SchemaDescriptor>,
    options: FramerOptions,
    row_groups: &[Vec<Chunk>],
    late_kv: &[KeyValue],
) -> (Bytes, native::FileMetadata) {
    let mut out = Vec::new();
    let mut writer = FileFramer::try_new(&mut out, Arc::clone(descr), options).unwrap();

    for chunks in row_groups {
        writer.start_row_group().unwrap();

        for chunk in chunks {
            writer
                .append_chunk(&split(&chunk.bytes, &chunk.close), chunk.close.clone())
                .unwrap();
        }

        writer.close_row_group().unwrap();
    }

    for kv in late_kv {
        writer.append_key_value_metadata(native_kv(kv));
    }

    let metadata = writer.close().unwrap();
    (Bytes::from(out), metadata)
}

fn read_batches(file: &Bytes) -> (Vec<RecordBatch>, Arc<ParquetMetaData>) {
    let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
    let builder =
        ParquetRecordBatchReaderBuilder::try_new_with_options(file.clone(), options).unwrap();
    let metadata = Arc::clone(builder.metadata());
    let batches = builder.build().unwrap().collect::<Result<_, _>>().unwrap();
    (batches, metadata)
}

fn parse_metadata(file: &Bytes) -> ParquetMetaData {
    ParquetMetaDataReader::new()
        .with_page_index_policy(PageIndexPolicy::Optional)
        .parse_and_finish(file)
        .unwrap()
}

/// The file locations of each column chunk of `row_groups`.
fn native_locations(row_groups: &[RowGroupMetadata]) -> Vec<[Option<i64>; 7]> {
    row_groups
        .iter()
        .flat_map(|rg| rg.chunks())
        .map(|c| {
            [
                Some(c.data_page_offset()),
                c.dictionary_page_offset(),
                c.bloom_filter_offset(),
                c.column_index_offset(),
                c.column_index_length().map(i64::from),
                c.offset_index_offset(),
                c.offset_index_length().map(i64::from),
            ]
        })
        .collect()
}

/// Checks the metadata the framer returned against what `parquet`'s writer
/// returned for the same file, and against the bytes of `file`.
fn check_returned(
    file: &[u8],
    descr: &Arc<ns::SchemaDescriptor>,
    returned: &native::FileMetadata,
    reference: &ParquetMetaData,
    write_path_in_schema: bool,
) {
    let row_groups: Vec<_> = reference
        .row_groups()
        .iter()
        .map(native_row_group)
        .collect();
    assert_eq!(
        returned.row_groups(),
        row_groups.as_slice(),
        "returned row groups differ"
    );

    let fm = returned.properties();
    let ofm = reference.file_metadata();
    assert_eq!(fm.version(), ofm.version());
    assert_eq!(fm.num_rows(), ofm.num_rows());
    assert_eq!(fm.created_by(), ofm.created_by());
    assert_eq!(
        fm.key_value_metadata(),
        ofm.key_value_metadata()
            .map(|kv| kv.iter().map(native_kv).collect::<Vec<_>>())
            .as_deref()
    );
    assert_eq!(
        format!("{:?}", fm.column_orders()),
        format!("{:?}", ofm.column_orders())
    );
    assert_eq!(returned.schema_ptr(), descr);

    let page_index = reference.page_index();
    let has = |f: fn(&dyn parquet::file::metadata::page_index::PageIndexProvider) -> bool| {
        page_index.is_some_and(|p| f(p.as_ref()))
    };
    assert_eq!(
        returned.page_indexes().column_indexes().is_some(),
        has(|p| p.has_column_indexes())
    );
    assert_eq!(
        returned.page_indexes().offset_indexes().is_some(),
        has(|p| p.has_offset_indexes())
    );

    // The footer and the page indexes of the file are those of the returned
    // metadata.
    let mut footer = Vec::new();
    encode_footer(
        &mut footer,
        fm,
        returned.schema(),
        returned.row_groups(),
        write_path_in_schema,
    )
    .unwrap();
    assert_eq!(&file[file.len() - footer.len()..], footer, "footer differs");

    let at = |offset: Option<i64>, length: Option<i32>| {
        let start = offset.unwrap() as usize;
        &file[start..start + length.unwrap() as usize]
    };

    for (rg, row_group) in returned.row_groups().iter().enumerate() {
        for (c, chunk) in row_group.chunks().enumerate() {
            let column_index = returned.page_indexes().column_index(rg, c);
            assert_eq!(
                column_index.is_some(),
                chunk.column_index_offset().is_some()
            );
            let reference_index = page_index.and_then(|p| p.column_index(rg, c));
            let physical_type = descr.column(c).physical_type();
            assert_eq!(
                column_index,
                reference_index
                    .map(|i| native_column_index(i, physical_type))
                    .as_ref()
            );

            if let Some(index) = column_index {
                let mut bytes = Vec::new();
                encode_column_index(&mut bytes, index).unwrap();
                assert_eq!(
                    at(chunk.column_index_offset(), chunk.column_index_length()),
                    bytes
                );
            }

            let offset_index = returned.page_indexes().offset_index(rg, c);
            assert_eq!(
                offset_index.is_some(),
                chunk.offset_index_offset().is_some()
            );
            let reference_index = page_index.and_then(|p| p.offset_index(rg, c));
            assert_eq!(
                offset_index,
                reference_index.map(native_offset_index).as_ref()
            );

            if let Some(index) = offset_index {
                let mut bytes = Vec::new();
                encode_offset_index(&mut bytes, index).unwrap();
                assert_eq!(
                    at(chunk.offset_index_offset(), chunk.offset_index_length()),
                    bytes
                );
            }
        }
    }
}

/// The file locations the footer records for each column chunk.
fn locations(metadata: &ParquetMetaData) -> Vec<[Option<i64>; 7]> {
    metadata
        .row_groups()
        .iter()
        .flat_map(|rg| rg.columns())
        .map(|c| {
            [
                Some(c.data_page_offset()),
                c.dictionary_page_offset(),
                c.bloom_filter_offset(),
                c.column_index_offset(),
                c.column_index_length().map(i64::from),
                c.offset_index_offset(),
                c.offset_index_length().map(i64::from),
            ]
        })
        .collect()
}

/// Writes the same chunks through both writers and checks the results agree.
fn check(props: WriterProperties, row_groups: &[usize], late_kv: &[KeyValue]) -> Bytes {
    let schemas = schema(SCHEMA);
    let (descr, native_descr) = schemas.clone();
    let props = Arc::new(props);
    let chunks = encode_row_groups(&schemas, &props, row_groups);
    let (old_file, old_metadata) = write_old(&descr, &props, &chunks, late_kv);
    let (new_file, new_metadata) = write_new(&native_descr, options(&props), &chunks, late_kv);

    assert_eq!(old_file, new_file, "files differ");
    check_returned(
        &new_file,
        &native_descr,
        &new_metadata,
        &old_metadata,
        props.write_path_in_schema(),
    );

    let old_parsed = parse_metadata(&old_file);
    let new_parsed = parse_metadata(&new_file);
    assert_eq!(old_parsed, new_parsed, "parsed metadata differs");
    assert_eq!(
        native_locations(new_metadata.row_groups()),
        locations(&new_parsed)
    );
    assert_eq!(
        new_metadata.properties().key_value_metadata(),
        new_parsed
            .file_metadata()
            .key_value_metadata()
            .map(|kv| kv.iter().map(native_kv).collect::<Vec<_>>())
            .as_deref()
    );
    assert_eq!(new_metadata.num_row_groups(), row_groups.len());

    let (old_batches, _) = read_batches(&old_file);
    let (new_batches, new_read_metadata) = read_batches(&new_file);
    assert_eq!(old_batches, new_batches);
    let rows: usize = new_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows, row_groups.iter().sum::<usize>());
    assert_eq!(
        new_read_metadata.page_index().is_some(),
        new_parsed.page_index().is_some()
    );
    new_file
}

fn small_pages() -> parquet::file::properties::WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_data_page_row_count_limit(100)
        .set_write_batch_size(10)
}

#[test]
fn default_properties() {
    check(WriterProperties::default(), &[1000, 10, 2500], &[]);
}

#[test]
fn multiple_pages_with_page_statistics() {
    let file = check(
        small_pages()
            .set_statistics_enabled(EnabledStatistics::Page)
            .build(),
        &[1000, 333, 1],
        &[],
    );

    let metadata = parse_metadata(&file);
    let page_index = metadata.page_index().unwrap();
    assert!(page_index.is_complete());
    let column = metadata.row_group(0).column(1);
    assert!(column.dictionary_page_offset().is_some());
    assert!(page_index.offset_index(0, 1).unwrap().page_locations.len() > 1);
}

#[test]
fn chunk_statistics_without_column_index() {
    let file = check(
        small_pages()
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build(),
        &[500, 500],
        &[],
    );

    let metadata = parse_metadata(&file);
    assert!(metadata.row_group(0).column(0).statistics().is_some());
    assert!(
        metadata
            .row_group(0)
            .column(0)
            .column_index_offset()
            .is_none()
    );

    assert!(
        metadata
            .row_group(0)
            .column(0)
            .offset_index_offset()
            .is_some()
    );
}

#[test]
fn no_statistics_no_offset_index() {
    let file = check(
        small_pages()
            .set_statistics_enabled(EnabledStatistics::None)
            .set_offset_index_disabled(true)
            .build(),
        &[700, 300],
        &[],
    );

    let metadata = parse_metadata(&file);
    assert!(metadata.row_group(0).column(0).statistics().is_none());

    assert!(
        metadata
            .row_group(0)
            .column(0)
            .offset_index_offset()
            .is_none()
    );
}

#[test]
fn plain_columns() {
    check(
        small_pages().set_dictionary_enabled(false).build(),
        &[400, 400],
        &[],
    );
}

#[test]
fn data_page_v2_and_footer_options() {
    let kv = |k: &str, v: &str| KeyValue::new(k.to_string(), v.to_string());
    let file = check(
        small_pages()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_created_by("framing test".to_string())
            .set_key_value_metadata(Some(vec![kv("from", "props"), kv("x", "1")]))
            .set_sorting_columns(Some(vec![SortingColumn {
                column_idx: 0,
                descending: false,
                nulls_first: true,
            }]))
            .set_write_path_in_schema(false)
            .build(),
        &[600, 50],
        &[kv("late", "value"), kv("x", "2")],
    );

    let metadata = parse_metadata(&file);
    assert_eq!(metadata.file_metadata().version(), 2);
    assert_eq!(
        metadata.file_metadata().key_value_metadata().unwrap().len(),
        4
    );
    assert!(metadata.row_group(0).sorting_columns().is_some());
}

#[test]
fn late_key_value_metadata_only() {
    let kv = KeyValue::new("only".to_string(), None);
    check(WriterProperties::default(), &[10], &[kv]);
}

#[test]
fn bloom_filters_at_end() {
    let file = check(
        small_pages()
            .set_column_bloom_filter_enabled(ColumnPath::from("s"), true)
            .set_column_bloom_filter_enabled(ColumnPath::from("a"), true)
            .build(),
        &[300, 200],
        &[],
    );

    check_bloom_filters(&file);
}

#[test]
fn bloom_filters_after_row_group() {
    let file = check(
        small_pages()
            .set_column_bloom_filter_enabled(ColumnPath::from("s"), true)
            .set_bloom_filter_position(BloomFilterPosition::AfterRowGroup)
            .build(),
        &[300, 200, 100],
        &[],
    );

    check_bloom_filters(&file);
    let metadata = parse_metadata(&file);

    // Each row group starts after the previous one's bloom filter.
    let first = metadata.row_group(0).column(2);
    let second = metadata.row_group(1);
    assert!(first.bloom_filter_offset().unwrap() < second.file_offset().unwrap());
}

fn check_bloom_filters(file: &Bytes) {
    let metadata = parse_metadata(file);

    for row_group in metadata.row_groups() {
        let column = row_group.column(2);
        assert!(column.bloom_filter_offset().is_some());
        let filter = Sbbf::read_from_column_chunk(column, file).unwrap().unwrap();
        assert!(filter.check(&ByteArray::from("value-1")));
        assert!(row_group.column(1).bloom_filter_offset().is_none());
    }
}

#[test]
fn empty_file() {
    check(WriterProperties::default(), &[], &[]);
    check(
        WriterProperties::builder()
            .set_offset_index_disabled(true)
            .build(),
        &[],
        &[],
    );
}

#[test]
fn row_group_without_rows() {
    check(WriterProperties::default(), &[0], &[]);
    check(small_pages().build(), &[100, 0, 100], &[]);
}

fn simple_writer(out: &mut Vec<u8>) -> (FileFramer<&mut Vec<u8>>, Vec<Chunk>) {
    let schemas = schema(SCHEMA);
    let props = Arc::new(WriterProperties::default());
    let chunks = encode_row_groups(&schemas, &props, &[20]).remove(0);
    let writer = FileFramer::try_new(out, schemas.1, options(&props)).unwrap();
    (writer, chunks)
}

#[test]
fn invalid_use_is_an_error() {
    let mut out = Vec::new();
    let (mut writer, chunks) = simple_writer(&mut out);
    fn all(c: &Chunk) -> [&[u8]; 1] {
        [c.bytes.as_slice()]
    }

    let err = writer
        .append_chunk(&all(&chunks[0]), chunks[0].close.clone())
        .unwrap_err();

    assert!(err.to_string().contains("No open row group"), "{err}");
    assert!(writer.close_row_group().is_err());

    writer.start_row_group().unwrap();
    assert!(writer.start_row_group().is_err());

    let err = writer
        .append_chunk(&all(&chunks[1]), chunks[1].close.clone())
        .unwrap_err();

    assert!(
        err.to_string().contains("column descriptor mismatch"),
        "{err}"
    );

    // The bytes of the first column, said to be of a column the schema
    // does not have.
    let (_, other) = schema(&SCHEMA.replace("int32 a", "int32 z"));
    let mut unknown = chunks[0].close.clone();
    unknown.column_descr = Arc::clone(other.column(0));
    let err = writer.append_chunk(&all(&chunks[0]), unknown).unwrap_err();

    assert!(
        err.to_string().contains("column descriptor mismatch"),
        "{err}"
    );
    assert_eq!(writer.bytes_written(), 4);

    let short = &chunks[0].bytes[..chunks[0].bytes.len() - 1];
    let err = writer
        .append_chunk(&[short], chunks[0].close.clone())
        .unwrap_err();

    assert!(err.to_string().contains("Failed to splice"), "{err}");

    let mut wrong_rows = chunks[0].close.clone();
    wrong_rows.rows_written += 1;
    writer.append_chunk(&all(&chunks[0]), wrong_rows).unwrap();
    let err = writer
        .append_chunk(&all(&chunks[1]), chunks[1].close.clone())
        .unwrap_err();

    assert!(
        err.to_string().contains("Incorrect number of rows"),
        "{err}"
    );

    let err = writer.close_row_group().unwrap_err();
    assert!(err.to_string().contains("Column length mismatch"), "{err}");
    let err = writer.finish().unwrap_err();
    assert!(err.to_string().contains("not closed"), "{err}");
}

#[test]
fn invalid_offsets_are_an_error() {
    let mut out = Vec::new();
    let (mut writer, chunks) = simple_writer(&mut out);
    writer.start_row_group().unwrap();
    let chunk = &chunks[0];
    let mut close = chunk.close.clone();
    close.offset_index.as_mut().unwrap().page_locations_mut()[0].set_offset(1_000);
    let err = writer
        .append_chunk(&[chunk.bytes.as_slice()], close)
        .unwrap_err();

    assert!(err.to_string().contains("outside of column chunk"), "{err}");

    let mut close = chunk.close.clone();
    close.metadata.set_data_page_offset(-1);
    assert!(
        writer
            .append_chunk(&[chunk.bytes.as_slice()], close)
            .is_err()
    );
    assert_eq!(writer.bytes_written(), 4);
}

#[test]
fn too_many_columns_and_use_after_finish() {
    let mut out = Vec::new();
    let (mut writer, chunks) = simple_writer(&mut out);
    writer.start_row_group().unwrap();

    for chunk in &chunks {
        writer
            .append_chunk(&[chunk.bytes.as_slice()], chunk.close.clone())
            .unwrap();
    }

    let err = writer
        .append_chunk(&[chunks[0].bytes.as_slice()], chunks[0].close.clone())
        .unwrap_err();

    assert!(err.to_string().contains("exhausted columns"), "{err}");
    writer.close_row_group().unwrap();
    writer.finish().unwrap();
    assert!(writer.start_row_group().is_err());
    assert!(writer.finish().is_err());
    let out = Bytes::from(writer.into_inner().unwrap().clone());
    let (batches, _) = read_batches(&out);
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 20);
}

#[test]
fn chunks_of_another_column_or_schema_are_rejected() {
    let int64 = schema("message schema { optional int64 a; }");
    let int32 = schema("message schema { optional int32 a; }");
    let props = Arc::new(WriterProperties::default());
    let chunk = encode(&int64, 0, &props, 0..10);
    let options = options(&props);

    // The same column of another schema, of another type.
    let mut out = Vec::new();
    let mut writer = FileFramer::try_new(&mut out, int32.1, options.clone()).unwrap();
    writer.start_row_group().unwrap();
    let err = writer
        .append_chunk(&[chunk.bytes.as_slice()], chunk.close.clone())
        .unwrap_err();
    assert!(
        err.to_string().contains("column descriptor mismatch"),
        "{err}"
    );
    assert_eq!(writer.bytes_written(), 4);

    // An equal schema made apart takes the chunk.
    let (_, same) = schema("message schema { optional int64 a; }");
    assert!(!Arc::ptr_eq(same.column(0), &chunk.close.column_descr));
    let mut writer = FileFramer::try_new(&mut out, same, options).unwrap();
    writer.start_row_group().unwrap();
    writer
        .append_chunk(&[chunk.bytes.as_slice()], chunk.close)
        .unwrap();

    // The columns of one schema in swapped positions.
    let mut out = Vec::new();
    let (mut writer, chunks) = simple_writer(&mut out);
    writer.start_row_group().unwrap();
    for (position, chunk) in [&chunks[1], &chunks[0]].into_iter().enumerate() {
        let err = writer
            .append_chunk(&[chunk.bytes.as_slice()], chunk.close.clone())
            .unwrap_err();
        assert!(
            err.to_string().contains("column descriptor mismatch"),
            "{err}"
        );
        let right = &chunks[position];
        writer
            .append_chunk(&[right.bytes.as_slice()], right.close.clone())
            .unwrap();
    }
}

/// A sink that takes `limit` bytes, then fails.
struct Limited {
    bytes: Vec<u8>,
    limit: Cell<usize>,
}

impl std::io::Write for Limited {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.bytes.len() + buf.len() > self.limit.get() {
            return Err(std::io::Error::other("full"));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn failed_finish_leaves_the_row_groups() {
    for position in [BloomFilterPosition::End, BloomFilterPosition::AfterRowGroup] {
        let schemas = schema(SCHEMA);
        let props = Arc::new(
            small_pages()
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_column_bloom_filter_enabled(ColumnPath::from("s"), true)
                .set_bloom_filter_position(position)
                .build(),
        );
        let row_groups = encode_row_groups(&schemas, &props, &[300, 200]);
        let sink = Limited {
            bytes: Vec::new(),
            limit: Cell::new(usize::MAX),
        };
        let mut writer = FileFramer::try_new(sink, schemas.1, options(&props)).unwrap();

        for chunks in &row_groups {
            writer.start_row_group().unwrap();
            for chunk in chunks {
                writer
                    .append_chunk(&[chunk.bytes.as_slice()], chunk.close.clone())
                    .unwrap();
            }
            writer.close_row_group().unwrap();
        }

        let before = writer.flushed_row_groups().to_vec();
        let columns = before.iter().flat_map(|rg| rg.chunks());
        assert!(columns.clone().all(|c| c.column_index_offset().is_none()));
        assert!(columns.clone().all(|c| c.offset_index_offset().is_none()));
        let limit = writer.bytes_written() as usize;
        writer.inner().limit.set(limit);

        assert!(writer.finish().is_err());
        assert_eq!(writer.flushed_row_groups(), before, "{position:?}");
        assert_eq!(writer.inner().bytes.len(), limit);
    }
}

/// CRC-32 (IEEE), as the Parquet spec requires for page checksums.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }

    !crc
}

fn plain_i32(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A column chunk assembled from hand-encoded pages, with the metadata the
/// reader needs.
struct HandChunk {
    bytes: Vec<u8>,
    data_page_offset: usize,
    dictionary: bool,
    offset_index: OffsetIndexBuilder,
    num_values: i64,
}

impl HandChunk {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            data_page_offset: 0,
            dictionary: false,
            offset_index: OffsetIndexBuilder::new(),
            num_values: 0,
        }
    }

    fn data_page(&mut self, header_len: usize, body: &[u8], rows: i64) {
        let start = self.bytes.len() - header_len;
        self.bytes.extend_from_slice(body);
        self.offset_index
            .append(start as i64, (header_len + body.len()) as i32, rows, None);
        self.num_values += rows;
    }

    fn close(
        self,
        column: Arc<ns::ColumnDescriptor>,
        encodings: &[Encoding],
    ) -> (Vec<u8>, ColumnCloseResult) {
        let len = self.bytes.len() as i64;
        let metadata = ColumnChunkMetadata::new()
            .with_compression(CompressionCodec::UNCOMPRESSED)
            .with_encodings(EncodingMask::new_from_encodings(encodings.iter()))
            .with_total_compressed_size(len)
            .with_total_uncompressed_size(len)
            .with_num_values(self.num_values)
            .with_data_page_offset(self.data_page_offset as i64)
            .with_dictionary_page_offset(self.dictionary.then_some(0));

        let mut close =
            ColumnCloseResult::new(column, len as u64, self.num_values as u64, metadata);
        close.offset_index = Some(self.offset_index.build());

        (self.bytes, close)
    }
}

/// Writes a file whose pages use this crate's page headers for all three
/// page kinds, and reads it back with `parquet`.
#[test]
fn own_page_headers_read_back() {
    let (_, descr) = schema(
        "message schema {
            required int32 a;
            optional int64 b;
            optional int32 c;
        }",
    );

    // a: two Data Page v1, PLAIN, with statistics and a CRC.
    let mut a = HandChunk::new();
    for values in [&[1, 2, 3][..], &[4]] {
        let body = plain_i32(values);
        let (min, max) = (
            values[0].to_le_bytes(),
            values[values.len() - 1].to_le_bytes(),
        );

        let header = DataPageV1Header {
            uncompressed_size: body.len(),
            compressed_size: body.len(),
            crc: Some(crc32(&body)),
            num_values: values.len() as u32,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: Some(
                PageStatistics::new()
                    .with_null_count(Some(0))
                    .with_min_value(Some(&min))
                    .with_max_value(Some(&max))
                    .with_is_min_value_exact(Some(true))
                    .with_is_max_value_exact(Some(true)),
            ),
        };

        let len = encode_data_page_v1_header(&mut a.bytes, &header).unwrap();
        a.data_page(len, &body, values.len() as i64);
    }

    let a = a.close(
        Arc::clone(descr.column(0)),
        &[Encoding::PLAIN, Encoding::RLE],
    );

    // b = [10, null, 20, 10]: dictionary page, then a Data Page v2 with
    // RLE_DICTIONARY keys [0, 1, 0].
    let mut b = HandChunk::new();
    let dictionary: Vec<u8> = [10i64, 20].iter().flat_map(|v| v.to_le_bytes()).collect();
    let header = DictionaryPageHeader {
        uncompressed_size: dictionary.len(),
        compressed_size: dictionary.len(),
        crc: None,
        num_values: 2,
        encoding: Encoding::PLAIN,
        is_sorted: true,
    };

    encode_dictionary_page_header(&mut b.bytes, &header).unwrap();
    b.bytes.extend_from_slice(&dictionary);
    b.dictionary = true;
    b.data_page_offset = b.bytes.len();

    // Def levels 1,0,1,1 and keys 0,1,0, each one bit-packed group of 8.
    let levels = [0x03, 0b1101];
    let keys = [0x01, 0x03, 0b010];
    let body = [&levels[..], &keys[..]].concat();
    let header = DataPageV2Header {
        uncompressed_size: body.len(),
        compressed_size: body.len(),
        crc: Some(crc32(&body)),
        num_values: 4,
        num_nulls: 1,
        num_rows: 4,
        encoding: Encoding::RLE_DICTIONARY,
        def_levels_byte_len: levels.len() as u32,
        rep_levels_byte_len: 0,
        is_compressed: false,
        statistics: Some(
            PageStatistics::new()
                .with_null_count(Some(1))
                .with_distinct_count(Some(2)),
        ),
    };

    let len = encode_data_page_v2_header(&mut b.bytes, &header).unwrap();
    b.data_page(len, &body, 4);
    let b = b.close(
        Arc::clone(descr.column(1)),
        &[Encoding::PLAIN, Encoding::RLE, Encoding::RLE_DICTIONARY],
    );

    // c = [5, null, null, 7]: Data Page v1 with length-prefixed def levels.
    let mut c = HandChunk::new();
    let mut body = vec![2, 0, 0, 0, 0x03, 0b1001];
    body.extend(plain_i32(&[5, 7]));
    let header = DataPageV1Header {
        uncompressed_size: body.len(),
        compressed_size: body.len(),
        crc: None,
        num_values: 4,
        encoding: Encoding::PLAIN,
        def_level_encoding: Encoding::RLE,
        rep_level_encoding: Encoding::RLE,
        statistics: None,
    };

    let len = encode_data_page_v1_header(&mut c.bytes, &header).unwrap();
    c.data_page(len, &body, 4);
    let c = c.close(
        Arc::clone(descr.column(2)),
        &[Encoding::PLAIN, Encoding::RLE],
    );

    let mut out = Vec::new();
    let mut writer =
        FileFramer::try_new(&mut out, descr, options(&WriterProperties::default())).unwrap();

    writer.start_row_group().unwrap();

    for (bytes, close) in [&a, &b, &c] {
        writer
            .append_chunk(&split(bytes, close), close.clone())
            .unwrap();
    }

    writer.close_row_group().unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);

    let expected: [ArrayRef; 3] = [
        Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
        Arc::new(Int64Array::from(vec![Some(10), None, Some(20), Some(10)])),
        Arc::new(Int32Array::from(vec![Some(5), None, None, Some(7)])),
    ];
    let (batches, metadata) = read_batches(&file);
    assert_eq!(batches.len(), 1);

    for (column, expected) in batches[0].columns().iter().zip(&expected) {
        assert_eq!(column.as_ref(), expected.as_ref());
    }

    assert_eq!(
        metadata.row_group(0).column(1).dictionary_page_offset(),
        Some(metadata.row_group(0).column(0).data_page_offset() + a.0.len() as i64)
    );

    // Skipping the first page of `a` relies on the offset index locations.
    let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Required);
    let batches = ParquetRecordBatchReaderBuilder::try_new_with_options(file, options)
        .unwrap()
        .with_row_selection(RowSelection::from(vec![
            RowSelector::skip(3),
            RowSelector::select(1),
        ]))
        .build()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();

    let batch = &batches[0];
    assert_eq!(batch.num_rows(), 1);

    for (column, expected) in batch.columns().iter().zip(&expected) {
        assert_eq!(column.as_ref(), expected.slice(3, 1).as_ref());
    }
}
