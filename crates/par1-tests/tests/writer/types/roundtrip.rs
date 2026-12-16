//! Files written by `parquet_writer` read back with `parquet`'s reader.

use crate::helpers;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::NullBuffer;
use arrow::datatypes::*;
use bytes::Bytes;
use helpers::*;
use par1_compat::{ArrowWriter, ColumnEncoder, LeafColumn};
use parquet::arrow::ArrowSchemaConverter;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReaderBuilder, RowSelection, RowSelector};
use parquet::basic::{Compression, Encoding, PageType};
use parquet::errors::ParquetError;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::file::statistics::Statistics;
use parquet::file::writer::SerializedFileWriter;
use rand::RngExt;

fn small_pages() -> WriterProperties {
    WriterProperties::builder()
        .set_data_page_row_count_limit(700)
        .set_max_row_group_row_count(Some(4000))
        .build()
}

#[test]
fn every_type_required_and_nullable() {
    let mut rng = rng(1);
    for data_type in supported_types() {
        for nullable in [false, true] {
            let schema = schema_of(&data_type, nullable);
            let null_density = if nullable { 0.3 } else { 0.0 };
            let batches: Vec<_> = [3000, 1, 0, 2500]
                .into_iter()
                .map(|len| {
                    batch(
                        &schema,
                        random_array(&data_type, len, null_density, &mut rng),
                    )
                })
                .collect();

            check_roundtrip(&schema, &batches, None);
            check_roundtrip(&schema, &batches, Some(small_pages()));
        }
    }
}

#[test]
fn empty_input() {
    let schema = schema_of(&DataType::Int64, true);
    let empty = batch(&schema, Arc::new(Int64Array::from(Vec::<i64>::new())));
    let file = check_roundtrip(&schema, &[], None);
    let (_, metadata) = read(&file);
    assert_eq!(metadata.num_row_groups(), 0);
    let file = check_roundtrip(&schema, &[empty.clone(), empty], None);
    let (_, metadata) = read(&file);
    assert_eq!(metadata.num_row_groups(), 0);
}

#[test]
fn all_null() {
    for data_type in [DataType::Int32, DataType::Float64] {
        let schema = schema_of(&data_type, true);
        let array = new_null_array(&data_type, 50_000);
        let file = check_roundtrip(&schema, &[batch(&schema, array)], None);
        let (_, metadata) = read(&file);
        let stats = metadata.row_group(0).column(0).statistics().unwrap();
        assert_eq!(stats.null_count_opt(), Some(50_000));
        assert_eq!(stats.min_bytes_opt(), None);
        assert_eq!(stats.nan_count_opt(), None);
    }
}

#[test]
fn zero_null_buffer_matches_no_null_buffer() {
    let values: Int32Array = (0..30_000).collect();
    let with_nulls = Int32Array::new(
        values.values().clone(),
        Some(NullBuffer::new_valid(values.len())),
    );

    assert!(values.nulls().is_none());

    for nullable in [false, true] {
        let schema = schema_of(&DataType::Int32, nullable);
        let a = check_roundtrip(&schema, &[batch(&schema, Arc::new(values.clone()))], None);
        let b = check_roundtrip(
            &schema,
            &[batch(&schema, Arc::new(with_nulls.clone()))],
            None,
        );

        assert_eq!(a, b);
    }
}

#[test]
fn sliced_arrays() {
    let mut rng = rng(2);
    for data_type in [
        DataType::Int16,
        DataType::Int64,
        DataType::Float32,
        DataType::UInt32,
    ] {
        let schema = schema_of(&data_type, true);
        let array = random_array(&data_type, 10_000, 0.4, &mut rng);
        let batches: Vec<_> = [(3, 5000), (13, 1), (5001, 4990), (8, 64), (0, 9999)]
            .into_iter()
            .map(|(offset, len)| batch(&schema, array.slice(offset, len)))
            .collect();

        check_roundtrip(&schema, &batches, None);
        check_roundtrip(&schema, &batches, Some(small_pages()));

        let whole = batch(&schema, array);
        check_roundtrip(&schema, &[whole.slice(77, 9000)], Some(small_pages()));
    }
}

#[test]
fn many_small_batches_match_one_batch() {
    let mut rng = rng(3);
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Float64, false),
        Field::new("c", DataType::Int8, true),
    ]));

    let whole = batch_of(
        &schema,
        vec![
            random_array(&DataType::Int64, 5000, 0.2, &mut rng),
            random_array(&DataType::Float64, 5000, 0.0, &mut rng),
            random_array(&DataType::Int8, 5000, 0.9, &mut rng),
        ],
    );

    let pieces: Vec<_> = (0..5000)
        .step_by(7)
        .map(|o| whole.slice(o, 7.min(5000 - o)))
        .collect();

    for props in [None, Some(small_pages())] {
        let a = check_roundtrip(&schema, std::slice::from_ref(&whole), props.clone());
        let b = check_roundtrip(&schema, &pieces, props);
        assert_eq!(a, b);
    }
}

#[test]
fn pages_and_row_groups() {
    let mut rng = rng(4);
    let schema = schema_of(&DataType::Int32, true);
    let batches: Vec<_> = (0..5)
        .map(|_| {
            batch_of(
                &schema,
                vec![random_array(&DataType::Int32, 10_000, 0.1, &mut rng)],
            )
        })
        .collect();

    let props = WriterProperties::builder()
        .set_data_page_row_count_limit(1000)
        .set_max_row_group_row_count(Some(12_345))
        .build();

    let file = check_roundtrip(&schema, &batches, Some(props));
    let (_, metadata) = read(&file);
    let rows: Vec<_> = metadata
        .row_groups()
        .iter()
        .map(|rg| rg.num_rows())
        .collect();

    assert_eq!(rows, vec![12_345, 12_345, 12_345, 12_345, 620]);
    let pages = metadata
        .page_index_for_row_group(0)
        .offset_index(0)
        .unwrap()
        .page_locations
        .len();

    assert_eq!(pages, 13);

    // The byte limit caps pages too: 4000 bytes hold 1000 INT32 values.
    let props = WriterProperties::builder()
        .set_data_page_size_limit(4000)
        .set_max_row_group_bytes(Some(100_000))
        .build();

    let file = check_roundtrip(&schema, &batches, Some(props));
    let (_, metadata) = read(&file);
    assert!(metadata.num_row_groups() > 1);

    for rg in metadata.row_groups() {
        assert!(rg.compressed_size() < 110_000, "{}", rg.compressed_size());
    }

    let pages = metadata
        .page_index_for_row_group(0)
        .offset_index(0)
        .unwrap()
        .page_locations
        .len();

    assert!(pages > 1);
}

#[test]
fn float_specials() {
    let values = [
        f64::NAN,
        -0.0,
        0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -f64::NAN,
        1.5,
    ];
    let schema = schema_of(&DataType::Float64, true);
    let array = Float64Array::from_iter(values.iter().map(|v| Some(*v)).chain([None]));
    let file = check_roundtrip(&schema, &[batch(&schema, Arc::new(array))], None);
    let (_, metadata) = read(&file);
    let Some(Statistics::Double(stats)) = metadata.row_group(0).column(0).statistics() else {
        panic!("expected double statistics");
    };

    assert_eq!(stats.min_opt(), Some(&f64::NEG_INFINITY));
    assert_eq!(stats.max_opt(), Some(&f64::INFINITY));
    assert_eq!(stats.nan_count_opt(), Some(2));
    assert_eq!(stats.null_count_opt(), Some(1));

    let zeros = Float32Array::from(vec![0.0f32, 0.0]);
    let schema = schema_of(&DataType::Float32, false);
    let file = check_roundtrip(&schema, &[batch(&schema, Arc::new(zeros))], None);
    let (_, metadata) = read(&file);
    let Some(Statistics::Float(stats)) = metadata.row_group(0).column(0).statistics() else {
        panic!("expected float statistics");
    };

    assert_eq!(stats.min_opt().unwrap().to_bits(), 0.0f32.to_bits());

    let nans = Float32Array::from(vec![f32::NAN; 10]);
    let file = check_roundtrip(&schema, &[batch(&schema, Arc::new(nans))], None);
    let (_, metadata) = read(&file);
    let stats = metadata.row_group(0).column(0).statistics().unwrap();
    assert_eq!(stats.nan_count_opt(), Some(10));
}

#[test]
fn statistics_settings() {
    let mut rng = rng(5);
    let schema = schema_of(&DataType::UInt64, true);
    let batches = vec![batch_of(
        &schema,
        vec![random_array(&DataType::UInt64, 50_000, 0.1, &mut rng)],
    )];

    for level in [
        EnabledStatistics::None,
        EnabledStatistics::Chunk,
        EnabledStatistics::Page,
    ] {
        for offset_index_disabled in [false, true] {
            let props = WriterProperties::builder()
                .set_statistics_enabled(level)
                .set_offset_index_disabled(offset_index_disabled)
                .set_write_page_header_statistics(true)
                .build();

            let file = check_roundtrip(&schema, &batches, Some(props));
            let (_, metadata) = read(&file);
            let column = metadata.row_group(0).column(0);
            assert_eq!(
                column.statistics().is_some(),
                level != EnabledStatistics::None
            );
            assert_eq!(
                column.definition_level_histogram().is_some(),
                level != EnabledStatistics::None
            );
            let page_index = metadata.page_index_for_row_group(0);
            assert_eq!(
                page_index.column_index(0).is_some(),
                level == EnabledStatistics::Page
            );
            let has_offsets = !offset_index_disabled || level == EnabledStatistics::Page;
            assert_eq!(page_index.offset_index(0).is_some(), has_offsets);
        }
    }
}

#[test]
fn offset_index_supports_row_selection() {
    let mut rng = rng(6);
    let schema = schema_of(&DataType::Int64, true);
    let array = random_array(&DataType::Int64, 20_000, 0.2, &mut rng);
    let file = write_new(
        &schema,
        &[batch(&schema, Arc::clone(&array))],
        Some(small_pages()),
    );

    let selection = RowSelection::from(vec![
        RowSelector::skip(1500),
        RowSelector::select(10),
        RowSelector::skip(3000),
        RowSelector::select(2000),
    ]);

    let options = parquet::arrow::arrow_reader::ArrowReaderOptions::new()
        .with_page_index_policy(parquet::file::metadata::PageIndexPolicy::Required);
    let reader = ParquetRecordBatchReaderBuilder::try_new_with_options(file, options)
        .unwrap()
        .with_row_selection(selection)
        .build()
        .unwrap();

    let batches: Vec<_> = reader.collect::<Result<_, _>>().unwrap();
    let actual = concat(&schema, &batches);
    let expected =
        arrow::compute::concat(&[&*array.slice(1500, 10), &*array.slice(4510, 2000)]).unwrap();
    assert_eq!(actual.column(0), &expected);
}

#[test]
fn coerced_date64() {
    let schema = schema_of(&DataType::Date64, true);
    let days = Date64Array::from_iter([
        Some(0i64),
        None,
        Some(-86_400_000),
        Some(86_400_000 * 20_000),
    ]);

    let props = WriterProperties::builder().set_coerce_types(true).build();
    let file = check_roundtrip(
        &schema,
        &[batch(&schema, Arc::new(days))],
        Some(props.clone()),
    );

    let (_, metadata) = read(&file);
    let descr = metadata.file_metadata().schema_descr().column(0);
    assert_eq!(descr.physical_type(), parquet::basic::Type::INT32);
    let old = write_old(&schema, &[read(&file).0], Some(props));
    assert_eq!(summarize(&read(&old).1), summarize(&metadata));
}

fn nyi(result: Result<ArrowWriter<Vec<u8>>, ParquetError>) {
    match result {
        Err(ParquetError::NYI(_)) => {}
        other => panic!("expected NYI, got {other:?}"),
    }
}

#[test]
fn unsupported_returns_nyi() {
    for data_type in [
        DataType::Interval(IntervalUnit::MonthDayNano),
        DataType::FixedSizeBinary(0),
    ] {
        nyi(ArrowWriter::try_new(
            Vec::new(),
            schema_of(&data_type, true),
            None,
        ));
    }

    let schema = schema_of(&DataType::Int32, true);
    let props = [WriterProperties::builder()
        .set_compression(Compression::LZO)
        .build()];

    for props in props {
        nyi(ArrowWriter::try_new(
            Vec::new(),
            Arc::clone(&schema),
            Some(props),
        ));
    }

    let alp = WriterProperties::builder()
        .set_encoding(Encoding::ALP)
        .build();

    let doubles = schema_of(&DataType::Float64, true);
    nyi(ArrowWriter::try_new(Vec::new(), doubles, Some(alp)));
    let plain = WriterProperties::builder()
        .set_encoding(Encoding::PLAIN)
        .set_dictionary_enabled(false)
        .build();

    ArrowWriter::try_new(Vec::new(), schema, Some(plain)).unwrap();
}

#[test]
fn invalid_input_is_an_error() {
    let schema = schema_of(&DataType::Int32, false);
    let mut writer = ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), None).unwrap();
    let nulls = RecordBatch::try_new(
        schema_of(&DataType::Int32, true),
        vec![Arc::new(Int32Array::from(vec![Some(1), None]))],
    )
    .unwrap();

    assert!(writer.write(&nulls).is_err());
    let wrong_type = RecordBatch::try_new(
        schema_of(&DataType::Int64, false),
        vec![Arc::new(Int64Array::from(vec![1]))],
    )
    .unwrap();

    assert!(writer.write(&wrong_type).is_err());
    let ok = batch(&schema, Arc::new(Int32Array::from(vec![7])));
    writer.write(&ok).unwrap();
    let mut out = Vec::new();
    let mut writer2 = ArrowWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    writer2.write(&ok).unwrap();
    writer2.close().unwrap();
    let (data, _) = read(&Bytes::from(out));
    assert_eq!(data, ok);
}

/// The lower-level API: one encoder per column on its own thread.
#[test]
fn parallel_column_encoders() {
    let mut rng = rng(7);
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Float64, false),
        Field::new("c", DataType::Timestamp(TimeUnit::Microsecond, None), true),
    ]));

    let row_groups: Vec<Vec<RecordBatch>> = (0..3)
        .map(|_| {
            (0..4)
                .map(|_| {
                    let columns = schema
                        .fields()
                        .iter()
                        .map(|f| {
                            random_array(
                                f.data_type(),
                                3000,
                                0.25 * f.is_nullable() as u8 as f64,
                                &mut rng,
                            )
                        })
                        .collect();

                    batch_of(&schema, columns)
                })
                .collect()
        })
        .collect();

    let mut props = WriterProperties::default();
    let parquet = ArrowSchemaConverter::new().convert(&schema).unwrap();
    let mut encoders = ColumnEncoder::try_new_for_schema(&schema, &parquet, &props).unwrap();
    parquet::arrow::add_encoded_arrow_schema_to_metadata(&schema, &mut props);
    let mut out = Vec::new();
    let mut writer =
        SerializedFileWriter::new(&mut out, parquet.root_schema_ptr(), Arc::new(props)).unwrap();

    for batches in &row_groups {
        let chunks = std::thread::scope(|s| {
            let handles: Vec<_> = encoders
                .iter_mut()
                .enumerate()
                .map(|(i, encoder)| {
                    let field = schema.field(i);
                    s.spawn(move || {
                        for batch in batches {
                            for leaf in LeafColumn::compute(field, batch.column(i)).unwrap() {
                                encoder.write(&leaf).unwrap();
                            }
                        }

                        encoder.finish_chunk().unwrap()
                    })
                })
                .collect();

            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });

        let mut row_group = writer.next_row_group().unwrap();
        for (encoder, mut chunk) in encoders.iter_mut().zip(chunks) {
            chunk.append_to_row_group(&mut row_group).unwrap();
            assert!(chunk.append_to_row_group(&mut row_group).is_err());
            encoder.recycle(chunk);
        }

        row_group.close().unwrap();
    }

    writer.close().unwrap();

    let all: Vec<RecordBatch> = row_groups.into_iter().flatten().collect();
    let (actual, metadata) = read(&Bytes::from(out));
    assert_eq!(actual, concat(&schema, &all));
    assert_eq!(metadata.num_row_groups(), 3);
    check_page_index(&metadata);

    // The same rows through `ArrowWriter` give the same file.
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(12_000))
        .build();

    let via_writer = write_new(&schema, &all, Some(props));
    assert_eq!(summarize(&read(&via_writer).1), summarize(&metadata));
}

fn strings(values: impl IntoIterator<Item = Option<String>>) -> ArrayRef {
    Arc::new(StringArray::from_iter(values))
}

fn repeated(n: usize, repeat: usize) -> Vec<Option<String>> {
    (0..n * repeat)
        .map(|i| Some(format!("value-{:014}", i / repeat)))
        .collect()
}

#[test]
fn byte_types_sliced_and_split() {
    let mut rng = rng(20);
    for data_type in byte_types() {
        let schema = schema_of(&data_type, true);
        let values = random_byte_values(10_000, 0.3, is_utf8(&data_type), &mut rng);
        let array = byte_array(&data_type, &values);
        let batches: Vec<_> = [(3, 5000), (13, 1), (5001, 4990), (8, 64), (0, 9999)]
            .into_iter()
            .map(|(offset, len)| batch(&schema, array.slice(offset, len)))
            .collect();

        for props in [None, Some(small_pages())] {
            check_roundtrip(&schema, &batches, props);
        }

        let whole = batch(&schema, array);
        check_roundtrip(&schema, &[whole.slice(77, 9000)], Some(small_pages()));
    }
}

#[test]
fn empty_strings_empty_input_and_all_null() {
    for data_type in byte_types() {
        let schema = schema_of(&data_type, true);
        let empty: Vec<Option<Vec<u8>>> = vec![Some(vec![]), None, Some(vec![]), Some(vec![])];

        for props in [
            None,
            Some(
                WriterProperties::builder()
                    .set_dictionary_enabled(false)
                    .build(),
            ),
        ] {
            let file = check_roundtrip(
                &schema,
                &[batch(&schema, byte_array(&data_type, &empty))],
                props.clone(),
            );

            let (_, metadata) = read(&file);
            let stats = metadata.row_group(0).column(0).statistics().unwrap();
            assert_eq!(stats.min_bytes_opt(), Some(&[][..]));
            assert_eq!(stats.max_bytes_opt(), Some(&[][..]));
            assert_eq!(stats.null_count_opt(), Some(1));

            let none: Vec<Option<Vec<u8>>> = vec![];
            let file = check_roundtrip(
                &schema,
                &[batch(&schema, byte_array(&data_type, &none))],
                props.clone(),
            );

            assert_eq!(read(&file).1.num_row_groups(), 0);

            let nulls = new_null_array(&data_type, 50_000);
            let file = check_roundtrip(&schema, &[batch(&schema, nulls)], props);
            let (_, metadata) = read(&file);
            let column = metadata.row_group(0).column(0);
            let stats = column.statistics().unwrap();
            assert_eq!(stats.null_count_opt(), Some(50_000));
            assert_eq!(stats.min_bytes_opt(), None);
            assert_eq!(column.unencoded_byte_array_data_bytes(), Some(0));
        }
    }
}

#[test]
fn values_longer_than_a_page() {
    let mut rng = rng(21);
    let values: Vec<Option<String>> = (0..40)
        .map(|i| {
            let len = [0, 10, 3000, 9000][rng.random_range(0..4)];
            (i % 7 != 3).then(|| "x".repeat(len) + &i.to_string())
        })
        .collect();

    let schema = schema_of(&DataType::Utf8, true);
    let batches = vec![batch(&schema, strings(values))];

    for dictionary in [false, true] {
        let props = WriterProperties::builder()
            .set_dictionary_enabled(dictionary)
            .set_data_page_size_limit(1000)
            .set_dictionary_page_size_limit(5000)
            .build();

        let file = check_roundtrip(&schema, &batches, Some(props));
        let (_, metadata) = read(&file);
        let pages = metadata
            .page_index_for_row_group(0)
            .offset_index(0)
            .unwrap()
            .page_locations
            .len();

        assert!(pages > 10, "{pages}");
    }
}

#[test]
fn chunk_keeps_its_dictionary() {
    let schema = schema_of(&DataType::Utf8, false);
    let values: Vec<Option<String>> = (0..100_000)
        .map(|i| Some(format!("v{}", (i * 7919) % 300)))
        .collect();

    let batches = vec![batch(&schema, strings(values))];
    let file = check_roundtrip(&schema, &batches, None);
    assert_eq!(has_dictionary(&file), vec![true]);
    let (encodings, pages) = shapes(&file).remove(0);
    assert_eq!(encodings, vec![Encoding::PLAIN, Encoding::RLE_DICTIONARY]);
    assert_eq!(
        pages,
        vec![
            (PageType::DICTIONARY_PAGE, Encoding::PLAIN),
            (PageType::DATA_PAGE, Encoding::RLE_DICTIONARY)
        ]
    );
    let old = write_old(&schema, &batches, None);
    assert_eq!(shapes(&old), shapes(&file));

    assert!(
        file.len() < old.len() + 1024,
        "{} vs {}",
        file.len(),
        old.len()
    );
}

#[test]
fn chunk_abandons_dictionary_before_any_page() {
    let mut rng = rng(22);
    for nullable in [false, true] {
        let schema = schema_of(&DataType::Utf8, nullable);
        let values: Vec<Option<String>> = (0..60_000)
            .map(|i| (!nullable || i % 5 != 0).then(|| format!("{:016x}", rng.random::<u64>())))
            .collect();

        let batches = vec![batch(&schema, strings(values))];
        let file = check_roundtrip(&schema, &batches, None);
        assert_eq!(has_dictionary(&file), vec![false]);
        let (encodings, pages) = shapes(&file).remove(0);
        let mut expected = vec![Encoding::PLAIN];

        if nullable {
            expected.push(Encoding::RLE);
        }

        assert_eq!(encodings, expected);
        assert_eq!(pages, vec![(PageType::DATA_PAGE, Encoding::PLAIN)]);
    }
}

#[test]
fn dictionary_page_limit_falls_back_to_plain() {
    // Distinct values repeat 4 times: kept by the cardinality check, but the
    // dictionary outgrows 10 kB within the first check interval
    let schema = schema_of(&DataType::Utf8, true);
    let values = repeated(5000, 4);
    let props = WriterProperties::builder()
        .set_dictionary_page_size_limit(10_000)
        .set_data_page_row_count_limit(1000)
        .build();

    let batches = vec![batch(&schema, strings(values))];
    let file = check_roundtrip(&schema, &batches, Some(props.clone()));
    let (encodings, pages) = shapes(&file).remove(0);
    assert_eq!(
        encodings,
        vec![Encoding::PLAIN, Encoding::RLE, Encoding::RLE_DICTIONARY]
    );
    assert_eq!(
        pages,
        vec![
            (PageType::DICTIONARY_PAGE, Encoding::PLAIN),
            (PageType::DATA_PAGE, Encoding::RLE_DICTIONARY),
            (PageType::DATA_PAGE, Encoding::PLAIN),
        ]
    );
    let old = write_old(&schema, &batches, Some(props));
    assert_eq!(shapes(&old), shapes(&file));
    let metadata = read_full_metadata(&file);
    let stats = metadata
        .row_group(0)
        .column(0)
        .page_encoding_stats()
        .unwrap();

    assert!(stats[1].count >= 1 && stats[2].count > 5, "{stats:?}");
}

#[test]
fn dictionary_decision_is_stateless_per_row_group() {
    // Row group 0 is unique and abandons; every following low-cardinality
    // row group decides independently and keeps its dictionary immediately.
    let mut rng = rng(23);
    let rows = 20_000;
    let schema = schema_of(&DataType::Utf8, false);
    let mut values: Vec<Option<String>> = (0..rows)
        .map(|_| Some(format!("{:016x}", rng.random::<u64>())))
        .collect();

    values.extend(repeated(100, 9 * rows / 100));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows))
        .build();

    let batches = vec![batch(&schema, strings(values))];
    let file = check_roundtrip(&schema, &batches, Some(props));
    let mut expected = vec![false];
    expected.extend([true; 9]);
    assert_eq!(has_dictionary(&file), expected);
}

#[test]
fn dictionary_disabled() {
    let schema = schema_of(&DataType::Binary, true);
    let values: Vec<Option<Vec<u8>>> = (0..30_000u32)
        .map(|i| (i % 3 != 0).then(|| vec![0xFF, (i % 5) as u8, 0x80]))
        .collect();

    let batches = vec![batch(&schema, byte_array(&DataType::Binary, &values))];
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();

    let file = check_roundtrip(&schema, &batches, Some(props));
    assert_eq!(has_dictionary(&file), vec![false]);
    let file = check_roundtrip(&schema, &batches, None);
    assert_eq!(has_dictionary(&file), vec![true]);
    let (_, metadata) = read(&file);
    let stats = metadata.row_group(0).column(0).statistics().unwrap();
    assert_eq!(stats.min_bytes_opt(), Some(&[0xFF, 0, 0x80][..]));
    assert_eq!(stats.max_bytes_opt(), Some(&[0xFF, 4, 0x80][..]));
}

#[test]
fn views_inline_out_of_line_and_many_buffers() {
    let mut rng = rng(24);
    let values: Vec<Option<String>> = (0..50_000)
        .map(|i| match i % 4 {
            0 => None,
            1 => Some(format!("s{}", rng.random_range(0..100))),
            2 => Some(format!("a longer value {}", rng.random_range(0..1000))),
            _ => Some(format!("{:0100}", rng.random::<u64>())),
        })
        .collect();

    let array = StringViewArray::from_iter(values.clone());
    assert!(array.data_buffers().len() > 1);
    let binary =
        BinaryViewArray::from_iter(values.iter().map(|v| v.as_ref().map(|v| v.as_bytes())));

    for array in [Arc::new(array) as ArrayRef, Arc::new(binary)] {
        let schema = schema_of(array.data_type(), true);
        let batches = vec![
            batch(&schema, array.slice(0, 30_000)),
            batch(&schema, array.slice(30_000, 20_000)),
        ];

        for props in [None, Some(small_pages())] {
            let file = check_roundtrip(&schema, &batches, props.clone());
            let offsets = check_roundtrip(
                &schema_of(&DataType::Utf8, true),
                &[batch(
                    &schema_of(&DataType::Utf8, true),
                    strings(values.clone()),
                )],
                props,
            );

            assert_eq!(summarize(&read(&file).1), summarize(&read(&offsets).1));
        }
    }
}

#[test]
fn byte_statistics_settings() {
    let mut rng = rng(25);
    let schema = schema_of(&DataType::Utf8, true);
    let values = random_byte_values(30_000, 0.1, true, &mut rng);
    let batches = vec![batch(&schema, byte_array(&DataType::Utf8, &values))];

    for dictionary in [false, true] {
        for level in [
            EnabledStatistics::None,
            EnabledStatistics::Chunk,
            EnabledStatistics::Page,
        ] {
            let props = WriterProperties::builder()
                .set_dictionary_enabled(dictionary)
                .set_statistics_enabled(level)
                .set_write_page_header_statistics(true)
                .set_data_page_row_count_limit(4000)
                .build();

            let file = check_roundtrip(&schema, &batches, Some(props.clone()));
            let (_, metadata) = read(&file);
            let column = metadata.row_group(0).column(0);
            assert_eq!(
                column.statistics().is_some(),
                level != EnabledStatistics::None
            );
            assert_eq!(
                column.unencoded_byte_array_data_bytes().is_some(),
                level != EnabledStatistics::None
            );
            let page_index = metadata.page_index_for_row_group(0);
            assert_eq!(
                page_index.column_index(0).is_some(),
                level == EnabledStatistics::Page
            );
            let old = write_old(&schema, &batches, Some(props));
            assert_eq!(summarize(&read(&old).1), summarize(&metadata));
        }
    }
}

/// With one page per chunk the column index must equal the old writer's,
/// including truncated min / max.
#[test]
fn column_index_matches_old_writer_on_single_pages() {
    let mut rng = rng(26);
    for data_type in byte_types() {
        let schema = schema_of(&data_type, true);

        for truncate in [None, Some(1), Some(5), Some(64)] {
            let props = WriterProperties::builder()
                .set_column_index_truncate_length(truncate)
                .set_statistics_truncate_length(truncate)
                .set_max_row_group_row_count(Some(300))
                .build();

            let batches: Vec<_> = (0..4)
                .map(|_| {
                    let values = random_byte_values(300, 0.2, is_utf8(&data_type), &mut rng);
                    batch(&schema, byte_array(&data_type, &values))
                })
                .collect();

            let (old, new) = both(&schema, &batches, props);
            let (_, new) = read(&new);
            let (_, old) = read(&old);

            assert_eq!(
                compare_page_indexes(&old, &new),
                4,
                "{data_type} {truncate:?}"
            );
        }
    }
}

#[test]
fn byte_row_groups_by_size() {
    let mut rng = rng(27);
    let schema = schema_of(&DataType::Utf8, true);
    let batches: Vec<_> = (0..4)
        .map(|_| {
            let values =
                (0..10_000).map(|i| (i % 10 != 9).then(|| format!("{:016x}", rng.random::<u64>())));
            batch(&schema, strings(values))
        })
        .collect();

    let props = WriterProperties::builder()
        .set_max_row_group_bytes(Some(100_000))
        .set_data_page_size_limit(10_000)
        .build();

    let file = check_roundtrip(&schema, &batches, Some(props.clone()));
    let (_, metadata) = read(&file);
    let old = write_old(&schema, &batches, Some(props));
    let (_, old) = read(&old);
    let sizes = |m: &parquet::file::metadata::ParquetMetaData| {
        m.row_groups()
            .iter()
            .map(|rg| (rg.num_rows(), rg.compressed_size()))
            .collect::<Vec<_>>()
    };

    assert!(metadata.num_row_groups() > 1);

    for (rows, size) in sizes(&metadata) {
        assert!(size < 130_000, "{rows} rows, {size} bytes");
    }

    let (new, old) = (sizes(&metadata), sizes(&old));
    assert!(new.len().abs_diff(old.len()) <= 1, "{new:?} vs {old:?}");
}
