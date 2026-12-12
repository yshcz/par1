//! The native API of the writer, without `par1_compat`: the metadata that
//! [`ParquetWriter`] returns against what the footer decoder of `par1_format`
//! reads from the file, and the options of [`WriteOptions`] and pre-encoded
//! chunk assembly as `parquet` reads them.

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use par1_arrow::writer::{
    BloomFilterOptions, BloomFilterPosition, ColumnOptions, ColumnPath, Compression,
    DataPageVersion, KeyValue, LeafColumn, ParquetMetaData, ParquetWriter, RowGroupMetaData,
    SortingColumn, StatisticsLevel, WriteOptions, ZstdLevel,
};
use par1_format::metadata::{MetadataOptions, decode_footer, decode_page_indexes};
use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor, Type};
use par1_format::types::{LogicalType, Repetition, Type as PhysicalType};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

fn flat_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int64, true),
        Field::new("s", DataType::Utf8, false),
        Field::new("f", DataType::Float64, true),
        Field::new("b", DataType::Boolean, true),
    ]))
}

/// Rows `start..start + len` of [`flat_schema`].
fn flat_batch(start: usize, len: usize) -> RecordBatch {
    let rows = start..start + len;
    let i = Int64Array::from_iter(rows.clone().map(|i| (i % 7 != 0).then_some(i as i64)));
    let s = StringArray::from_iter_values(rows.clone().map(|i| format!("v{}", i % 50)));
    let f = Float64Array::from_iter(rows.clone().map(|i| (i % 5 != 0).then_some(i as f64 * 0.5)));
    let b = BooleanArray::from_iter(rows.map(|i| (i % 11 != 0).then_some(i % 3 == 0)));
    let columns: Vec<ArrayRef> = vec![Arc::new(i), Arc::new(s), Arc::new(f), Arc::new(b)];
    RecordBatch::try_new(flat_schema(), columns).unwrap()
}

/// Rows `start..start + len` of a schema with a struct holding a list, and a
/// map.
fn nested_batch(start: usize, len: usize) -> RecordBatch {
    let rows = start..start + len;
    let id = Int32Array::from_iter_values(rows.clone().map(|i| i as i32));

    let a = Int32Array::from_iter(
        rows.clone()
            .map(|i| (i % 4 != 0).then_some((i % 100) as i32)),
    );
    let mut l = ListBuilder::new(StringBuilder::new());
    for i in rows.clone() {
        if i % 9 == 0 {
            l.append_null();
            continue;
        }
        for j in 0..i % 4 {
            match (i + j) % 6 {
                0 => l.values().append_null(),
                k => l.values().append_value(format!("e{k}")),
            }
        }
        l.append(true);
    }
    let l = l.finish();
    let st = StructArray::from(vec![
        (
            Arc::new(Field::new("a", DataType::Int32, true)),
            Arc::new(a) as ArrayRef,
        ),
        (
            Arc::new(Field::new("l", l.data_type().clone(), true)),
            Arc::new(l) as ArrayRef,
        ),
    ]);

    let mut m = MapBuilder::new(None, StringBuilder::new(), Int64Builder::new());
    for i in rows {
        if i % 13 == 0 {
            m.append(false).unwrap();
            continue;
        }
        for j in 0..i % 3 {
            m.keys().append_value(format!("k{j}"));
            m.values().append_option((j != 1).then_some((i * j) as i64));
        }
        m.append(true).unwrap();
    }
    let m = m.finish();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("st", st.data_type().clone(), true),
        Field::new("m", m.data_type().clone(), true),
    ]));
    let columns: Vec<ArrayRef> = vec![Arc::new(id), Arc::new(st), Arc::new(m)];
    RecordBatch::try_new(schema, columns).unwrap()
}

/// What `par1_format` decodes from `file`: the footer and the page
/// indexes.
fn decode(file: &[u8]) -> ParquetMetaData {
    let mut decoded = decode_footer(file, &MetadataOptions::new()).unwrap();
    decode_page_indexes(&mut decoded, file, 0).unwrap();
    decoded
}

/// Asserts that `written`, the metadata a writer returned for `file`, is
/// what the file holds, field for field.
fn assert_metadata_matches(written: &ParquetMetaData, file: &[u8]) {
    let decoded = decode(file);
    assert_eq!(written.file_metadata, decoded.file_metadata);
    assert_eq!(written.num_row_groups(), decoded.num_row_groups());
    for (r, (w, d)) in written
        .row_groups
        .iter()
        .zip(decoded.row_groups.iter())
        .enumerate()
    {
        assert_eq!(w.num_columns(), d.num_columns(), "row group {r}");
        for (c, (w, d)) in w.columns.iter().zip(&d.columns).enumerate() {
            assert_eq!(w, d, "row group {r}, column {c}");
        }
        assert_eq!(w, d, "row group {r}");
    }
    assert_eq!(written.column_index, decoded.column_index);
    assert_eq!(written.offset_index, decoded.offset_index);
}

/// `row_groups` without the locations that only closing the file sets: the
/// page indexes and the bloom filters written at the end.
fn without_tail_locations(
    row_groups: &[RowGroupMetaData],
    options: &WriteOptions,
) -> Vec<RowGroupMetaData> {
    let mut row_groups = row_groups.to_vec();
    for chunk in row_groups.iter_mut().flat_map(|rg| &mut rg.columns) {
        chunk.column_index_offset = None;
        chunk.column_index_length = None;
        chunk.offset_index_offset = None;
        chunk.offset_index_length = None;
        if options.bloom_filter_position() == BloomFilterPosition::End {
            chunk.bloom_filter_offset = None;
            chunk.bloom_filter_length = None;
        }
    }
    row_groups
}

/// Asserts that `parquet` reads `file` back as `batches`.
fn assert_reads_back(file: Vec<u8>, batches: &[RecordBatch]) {
    let expected = arrow::compute::concat_batches(&batches[0].schema(), batches).unwrap();
    let read: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(file))
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let read = arrow::compute::concat_batches(&expected.schema(), &read).unwrap();
    assert_eq!(read, expected);
}

/// Writes `batches` with the native [`ParquetWriter`] and checks its metadata:
/// [`ParquetWriter::row_groups`] while writing, and what
/// [`ParquetWriter::finish`] or (with `into_inner`)
/// [`ParquetWriter::finish_into_inner`] returns, against the file. Returns the
/// file.
fn write_and_check(batches: &[RecordBatch], options: &WriteOptions, into_inner: bool) -> Vec<u8> {
    let mut flushed = Vec::new();
    let (metadata, file) = if into_inner {
        let mut writer =
            ParquetWriter::try_new_with(Vec::new(), batches[0].schema(), options.clone()).unwrap();
        for batch in batches {
            writer.write(batch).unwrap();
            flushed.push(writer.row_groups().to_vec());
        }
        writer.finish_into_inner().unwrap()
    } else {
        let mut file = Vec::new();
        let mut writer =
            ParquetWriter::try_new_with(&mut file, batches[0].schema(), options.clone()).unwrap();
        for batch in batches {
            writer.write(batch).unwrap();
            flushed.push(writer.row_groups().to_vec());
        }
        let metadata = writer.finish().unwrap();
        (metadata, file)
    };

    assert_metadata_matches(&metadata, &file);
    let decoded = decode(&file);
    assert_eq!(decoded.num_row_groups(), metadata.num_row_groups());
    let all = without_tail_locations(&decoded.row_groups, options);
    for (after, flushed) in flushed.iter().enumerate() {
        assert_eq!(
            flushed.as_slice(),
            &all[..flushed.len()],
            "row groups flushed after batch {after}"
        );
    }
    file
}

/// [`write_and_check`] with both ways of finishing, which must write the same
/// file, and the file read back by `parquet`.
fn check(batches: &[RecordBatch], options: WriteOptions) {
    let finished = write_and_check(batches, &options, false);
    let into_inner = write_and_check(batches, &options, true);
    assert!(
        finished == into_inner,
        "finish and finish_into_inner wrote different files"
    );
    assert_reads_back(into_inner, batches);
}

#[test]
fn flat_metadata_with_page_index() {
    let batches: Vec<_> = (0..4).map(|b| flat_batch(b * 700, 700)).collect();
    let options = WriteOptions::new()
        .with_max_row_group_rows(Some(1000))
        .with_data_page_rows(300);
    check(&batches, options);
}

#[test]
fn flat_metadata_without_statistics_or_page_index() {
    let batches: Vec<_> = (0..3).map(|b| flat_batch(b * 900, 900)).collect();
    let options = WriteOptions::new()
        .with_data_page_version(DataPageVersion::V2)
        .with_compression(Compression::SNAPPY)
        .with_statistics(StatisticsLevel::None)
        .with_offset_index(false)
        .with_max_row_group_rows(Some(1000))
        .with_data_page_rows(250);
    check(&batches, options);
}

#[test]
fn flat_metadata_with_bloom_filters_after_each_row_group() {
    let batches: Vec<_> = (0..3).map(|b| flat_batch(b * 800, 800)).collect();
    let options = WriteOptions::new()
        .with_bloom_filter(Some(BloomFilterOptions::new()))
        .with_bloom_filter_position(BloomFilterPosition::AfterRowGroup)
        .with_column("s", ColumnOptions::new().with_dictionary(false))
        .with_column(
            "f",
            ColumnOptions::new().with_statistics(StatisticsLevel::Chunk),
        )
        .with_page_header_statistics(true)
        .with_row_group_distinct_counts(true)
        .with_max_row_group_rows(Some(700));
    check(&batches, options);
}

#[test]
fn nested_metadata_with_bloom_filters_at_end() {
    let batches: Vec<_> = (0..3).map(|b| nested_batch(b * 450, 450)).collect();
    let options = WriteOptions::new()
        .with_compression(Compression::ZSTD(ZstdLevel::try_new(3).unwrap()))
        .with_statistics(StatisticsLevel::Chunk)
        .with_bloom_filter(Some(BloomFilterOptions::new()))
        .with_bloom_filter_position(BloomFilterPosition::End)
        .with_key_value_metadata([KeyValue::new("k".to_string(), "v".to_string())])
        .with_sorting_columns(vec![SortingColumn {
            column_idx: 0,
            descending: false,
            nulls_first: true,
        }])
        .with_max_row_group_rows(Some(400))
        .with_data_page_rows(100);
    check(&batches, options);
}

#[test]
fn nested_metadata_with_page_index() {
    let batches: Vec<_> = (0..2).map(|b| nested_batch(b * 600, 600)).collect();
    let options = WriteOptions::new()
        .with_data_page_version(DataPageVersion::V2)
        .with_compression(Compression::LZ4_RAW)
        .with_column(
            ColumnPath::new(vec!["st".into(), "a".into()]),
            ColumnOptions::new().with_bloom_filter(Some(BloomFilterOptions::new())),
        )
        .with_max_row_group_rows(Some(500))
        .with_data_page_rows(128);
    check(&batches, options);
}

/// The metadata of the file `parquet` reads.
fn parquet_metadata(file: Vec<u8>) -> Arc<parquet::file::metadata::ParquetMetaData> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(file)).unwrap();
    Arc::clone(builder.metadata())
}

fn write_with_options(batch: &RecordBatch, options: WriteOptions) -> Vec<u8> {
    let mut writer = ParquetWriter::try_new_with(Vec::new(), batch.schema(), options).unwrap();
    writer.write(batch).unwrap();
    let (_, file) = writer.finish_into_inner().unwrap();
    file
}

fn has_arrow_schema(metadata: &parquet::file::metadata::ParquetMetaData) -> bool {
    metadata
        .file_metadata()
        .key_value_metadata()
        .is_some_and(|kv| kv.iter().any(|kv| kv.key == "ARROW:schema"))
}

#[test]
fn options_schema_root() {
    let batch = flat_batch(0, 100);
    let file = write_with_options(&batch, WriteOptions::new().with_schema_root("custom_root"));
    let metadata = parquet_metadata(file.clone());
    let root = metadata.file_metadata().schema_descr().root_schema();
    assert_eq!(root.name(), "custom_root");
    assert_reads_back(file, &[batch]);
}

#[test]
fn options_skip_arrow_metadata() {
    let batch = nested_batch(0, 100);
    let with = write_with_options(&batch, WriteOptions::new());
    assert!(has_arrow_schema(&parquet_metadata(with)));

    let without = write_with_options(&batch, WriteOptions::new().with_embed_arrow_schema(false));
    assert!(!has_arrow_schema(&parquet_metadata(without.clone())));
    assert_reads_back(without, &[batch]);
}

#[test]
fn options_parquet_schema() {
    let batch = flat_batch(0, 500);
    let leaf = |name: &str, physical: PhysicalType, repetition, logical, id| {
        Type::from(
            PrimitiveType::builder(name, physical)
                .with_repetition(repetition)
                .with_logical_type(logical)
                .with_id(id)
                .build()
                .unwrap(),
        )
    };
    let root = GroupType::builder("custom")
        .with_fields(vec![
            leaf("x_i", PhysicalType::INT64, Repetition::OPTIONAL, None, 10),
            leaf(
                "x_s",
                PhysicalType::BYTE_ARRAY,
                Repetition::REQUIRED,
                Some(LogicalType::String),
                11,
            ),
            leaf("x_f", PhysicalType::DOUBLE, Repetition::OPTIONAL, None, 12),
            leaf("x_b", PhysicalType::BOOLEAN, Repetition::OPTIONAL, None, 13),
        ])
        .build()
        .unwrap();
    let schema = SchemaDescriptor::new(root);

    let file = write_with_options(
        &batch,
        WriteOptions::new()
            .with_parquet_schema(schema.clone())
            .with_embed_arrow_schema(false),
    );

    // The file holds the given schema, as both decoders read it.
    assert_eq!(*decode(&file).file_metadata.schema_descr, schema);
    let metadata = parquet_metadata(file.clone());
    let read_schema = metadata.file_metadata().schema_descr();
    assert_eq!(read_schema.root_schema().name(), "custom");
    let leaves: Vec<_> = read_schema
        .columns()
        .iter()
        .map(|c| {
            let info = c.self_type().get_basic_info();
            (
                c.name().to_string(),
                c.physical_type().to_string(),
                info.repetition().to_string(),
                c.logical_type_ref().cloned(),
                info.id(),
            )
        })
        .collect();
    let s = Some(parquet::basic::LogicalType::String);
    assert_eq!(
        leaves,
        [
            ("x_i".into(), "INT64".into(), "OPTIONAL".into(), None, 10),
            ("x_s".into(), "BYTE_ARRAY".into(), "REQUIRED".into(), s, 11),
            ("x_f".into(), "DOUBLE".into(), "OPTIONAL".into(), None, 12),
            ("x_b".into(), "BOOLEAN".into(), "OPTIONAL".into(), None, 13),
        ]
    );

    // The values are the batch's, under the schema's names.
    let read: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(file))
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let read = arrow::compute::concat_batches(&read[0].schema(), &read).unwrap();
    let names: Vec<_> = read
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    assert_eq!(names, ["x_i", "x_s", "x_f", "x_b"]);
    assert_eq!(read.columns(), batch.columns());
}

/// [`ParquetWriter`] with one [`ColumnEncoder`](par1_arrow::writer::ColumnEncoder)
/// per leaf, each row group encoded on one thread per leaf.
#[test]
fn file_writer_with_encoders_on_threads() {
    let batches = [nested_batch(0, 700), nested_batch(700, 300)];
    let schema = batches[0].schema();
    let options = WriteOptions::new()
        .with_bloom_filter(Some(BloomFilterOptions::new()))
        .with_data_page_rows(200);

    let mut file = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut file, Arc::clone(&schema), options).unwrap();
    let mut encoders = writer.column_encoders().unwrap();

    for batch in &batches {
        let mut leaves = Vec::new();
        for (field, column) in schema.fields().iter().zip(batch.columns()) {
            leaves.extend(LeafColumn::compute(field, column).unwrap());
        }
        assert_eq!(leaves.len(), encoders.len());

        let chunks = std::thread::scope(|scope| {
            let threads: Vec<_> = encoders
                .iter_mut()
                .zip(&leaves)
                .map(|(encoder, leaf)| {
                    scope.spawn(move || {
                        encoder.write(leaf)?;
                        encoder.finish_chunk()
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|t| t.join().unwrap())
                .collect::<Result<Vec<_>, _>>()
        })
        .unwrap();

        let mut rg = writer.begin_row_group().unwrap();
        for (encoder, mut chunk) in encoders.iter_mut().zip(chunks) {
            rg.append(&mut chunk).unwrap();
            encoder.recycle(chunk);
        }
        rg.finish().unwrap();
    }

    let metadata = writer.finish().unwrap();
    assert_eq!(metadata.num_row_groups(), 2);
    assert_eq!(metadata.file_metadata.num_rows, 1000);
    assert_metadata_matches(&metadata, &file);
    assert_reads_back(file, &batches);
}
