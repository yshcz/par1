//! The same input through `parquet::arrow::ArrowWriter` and
//! `par1_compat::ArrowWriter` must give files with the same data, row
//! groups and column chunk statistics. Page boundaries and encodings may
//! differ, so they are not compared.

use crate::helpers;

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use helpers::*;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use rand::RngExt;

fn property_sets() -> Vec<WriterProperties> {
    vec![
        WriterProperties::default(),
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .build(),
        WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build(),
        WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::None)
            .build(),
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_data_page_row_count_limit(333)
            .set_max_row_group_row_count(Some(2500))
            .set_write_page_header_statistics(true)
            .build(),
    ]
}

fn compare(schema: &SchemaRef, batches: &[RecordBatch]) {
    compare_with(schema, batches, property_sets());
}

fn compare_with(schema: &SchemaRef, batches: &[RecordBatch], property_sets: Vec<WriterProperties>) {
    for props in property_sets {
        both(schema, batches, props);
    }
}

#[test]
fn every_type() {
    let mut rng = rng(11);
    for data_type in supported_types() {
        for (nullable, null_density) in [(false, 0.0), (true, 0.0), (true, 0.2), (true, 1.0)] {
            let schema = schema_of(&data_type, nullable);
            let batches: Vec<_> = [4000, 17, 2000]
                .into_iter()
                .map(|len| {
                    let column = random_array(&data_type, len, null_density, &mut rng);
                    batch(&schema, column)
                })
                .collect();

            compare(&schema, &batches);
        }
    }
}

#[test]
fn float_edge_cases() {
    let cases: Vec<Vec<Option<f64>>> = vec![
        vec![Some(f64::NAN); 5],
        vec![Some(f64::NAN), Some(-f64::NAN), None],
        vec![Some(-0.0), Some(0.0)],
        vec![Some(0.0), Some(0.0)],
        vec![Some(-0.0)],
        vec![
            Some(f64::NAN),
            Some(-0.0),
            Some(f64::INFINITY),
            None,
            Some(f64::NEG_INFINITY),
        ],
        vec![None, None],
    ];

    for values in cases {
        let schema = Arc::new(Schema::new(vec![
            Field::new("d", DataType::Float64, true),
            Field::new("f", DataType::Float32, true),
        ]));

        let d = Float64Array::from(values.clone());
        let f: Float32Array = values.iter().map(|v| v.map(|v| v as f32)).collect();
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(d), Arc::new(f)]).unwrap();
        compare(&schema, &[batch]);
    }
}

#[test]
fn integer_edge_cases() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("u32", DataType::UInt32, false),
        Field::new("u64", DataType::UInt64, false),
        Field::new("i32", DataType::Int32, false),
        Field::new("u8", DataType::UInt8, false),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(UInt32Array::from(vec![0, 1, u32::MAX, 1 << 31])),
            Arc::new(UInt64Array::from(vec![0, 1, u64::MAX, 1 << 63])),
            Arc::new(Int32Array::from(vec![0, -1, i32::MIN, i32::MAX])),
            Arc::new(UInt8Array::from(vec![0, 255, 128, 1])),
        ],
    )
    .unwrap();

    compare(&schema, &[batch]);
}

#[test]
fn row_groups_and_slices() {
    let mut rng = rng(12);
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Date32, false),
        Field::new("c", DataType::Float32, true),
    ]));

    let whole = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            random_array(&DataType::Int64, 9000, 0.5, &mut rng),
            random_array(&DataType::Date32, 9000, 0.0, &mut rng),
            random_array(&DataType::Float32, 9000, 0.05, &mut rng),
        ],
    )
    .unwrap();

    let batches = vec![
        whole.slice(5, 3001),
        whole.slice(3006, 1),
        whole.slice(3007, 5993),
    ];
    compare(&schema, &batches);
}

fn byte_property_sets() -> Vec<WriterProperties> {
    vec![
        WriterProperties::default(),
        WriterProperties::builder()
            .set_statistics_truncate_length(Some(3))
            .set_column_index_truncate_length(Some(2))
            .build(),
        WriterProperties::builder()
            .set_statistics_truncate_length(None)
            .set_column_index_truncate_length(None)
            .build(),
        WriterProperties::builder()
            .set_statistics_truncate_length(Some(1))
            .set_dictionary_page_size_limit(2000)
            .set_data_page_row_count_limit(500)
            .build(),
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_data_page_size_limit(3000)
            .build(),
        WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .set_max_row_group_row_count(Some(7000))
            .build(),
    ]
}

/// Byte arrays of every type, with enough rows per chunk for the dictionary
/// to be abandoned or to reach its page limit.
#[test]
fn byte_arrays() {
    let mut rng = rng(13);
    for data_type in byte_types() {
        for (nullable, null_density) in [(false, 0.0), (true, 0.3), (true, 1.0)] {
            let schema = schema_of(&data_type, nullable);
            let batches: Vec<_> = [17_000, 7, 3000]
                .into_iter()
                .map(|len| {
                    let column = random_array(&data_type, len, null_density, &mut rng);
                    batch(&schema, column)
                })
                .collect();

            compare_with(&schema, &batches, byte_property_sets());
        }
    }
}

#[test]
fn byte_edge_cases() {
    let long = "z".repeat(200);
    let cases: Vec<Vec<Option<&str>>> = vec![
        vec![Some(""), Some("")],
        vec![Some(""), None, Some("a")],
        vec![Some("\u{10ffff}\u{10ffff}\u{10ffff}"), Some("a")],
        vec![Some("\u{7f}\u{7f}\u{7f}\u{7f}"), Some("é")],
        vec![Some(&long), Some("zz"), None],
        vec![Some("ab"), Some("ab\0"), Some("a")],
        vec![None, None],
    ];

    for values in cases {
        let schema = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Utf8, true),
            Field::new("b", DataType::Binary, true),
        ]));

        let s = StringArray::from(values.clone());
        let b = BinaryArray::from_iter(values.iter().map(|v| v.map(str::as_bytes)));
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(s), Arc::new(b)]).unwrap();
        compare_with(&schema, &[batch], byte_property_sets());
    }

    let schema = Arc::new(Schema::new(vec![Field::new("b", DataType::Binary, false)]));
    let b = BinaryArray::from_iter_values([&[0xFFu8; 70][..], &[0xFF; 3], &[0, 0xFF]]);
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(b)]).unwrap();
    compare_with(&schema, &[batch], byte_property_sets());
}

/// Multi-page chunks whose pages descend, are unordered, ascend and
/// descend: the column index boundary order must be the old writer's.
#[test]
fn boundary_order_of_multi_page_chunks() {
    use parquet::basic::BoundaryOrder::*;
    let mut rng = rng(14);
    let rows = 10_000usize;
    let shapes = ["descending", "random", "ascending", "descending"];
    let position = |shape: &str, i: usize, rng: &mut rand::rngs::StdRng| -> i64 {
        match shape {
            "descending" => (rows - i) as i64,
            "ascending" => i as i64,
            _ => rng.random_range(0..rows as i64),
        }
    };

    let types = [
        DataType::Int32,
        DataType::Int64,
        DataType::UInt32,
        DataType::UInt64,
        DataType::Float64,
        DataType::Float32,
        DataType::Utf8,
    ];

    for data_type in types {
        for nullable in [false, true] {
            let schema = schema_of(&data_type, nullable);
            let batches: Vec<RecordBatch> = shapes
                .iter()
                .map(|shape| {
                    let values: Vec<Option<i64>> = (0..rows)
                        .map(|i| {
                            let v = position(shape, i, &mut rng);
                            (!nullable || i % 6 != 1).then_some(v)
                        })
                        .collect();

                    let column: ArrayRef = match &data_type {
                        // Above the signed maximum, so that only unsigned order is right
                        DataType::UInt32 => Arc::new(UInt32Array::from_iter(
                            values.iter().map(|v| v.map(|v| (1 << 31) + v as u32)),
                        )),
                        DataType::UInt64 => Arc::new(UInt64Array::from_iter(
                            values.iter().map(|v| v.map(|v| (1 << 63) + v as u64)),
                        )),
                        DataType::Utf8 => Arc::new(StringArray::from_iter(
                            values.iter().map(|v| v.map(|v| format!("{v:08}"))),
                        )),
                        t => numeric_array(t, &values),
                    };

                    batch(&schema, column)
                })
                .collect();

            for dictionary in [true, false] {
                let props = WriterProperties::builder()
                    .set_dictionary_enabled(dictionary)
                    .set_data_page_row_count_limit(1000)
                    .set_max_row_group_row_count(Some(rows))
                    .build();

                let order = |file: &bytes::Bytes| -> Vec<_> {
                    let (_, metadata) = read(file);
                    (0..metadata.num_row_groups())
                        .map(|rg| {
                            let index = metadata.page_index_for_row_group(rg);
                            let index = index.column_index(0).unwrap();
                            assert!(index.num_pages() > 5);
                            index.get_boundary_order().unwrap()
                        })
                        .collect()
                };

                let old = write_old(&schema, &batches, Some(props.clone()));
                let new = check_roundtrip(&schema, &batches, Some(props));
                let context = format!("{data_type} nullable={nullable} dictionary={dictionary}");
                assert_eq!(order(&new), order(&old), "{context}");

                assert_eq!(
                    order(&new),
                    vec![DESCENDING, UNORDERED, ASCENDING, DESCENDING],
                    "{context}"
                );
            }
        }
    }
}

/// Fixed-width types of varied cardinality, with enough rows per chunk for
/// the dictionary to be kept, abandoned or to reach its page limit.
#[test]
fn numeric_dictionaries() {
    let mut rng = rng(15);
    let property_sets = || {
        vec![
            WriterProperties::default(),
            WriterProperties::builder()
                .set_dictionary_page_size_limit(1000)
                .set_data_page_row_count_limit(500)
                .set_write_page_header_statistics(true)
                .build(),
            WriterProperties::builder()
                .set_statistics_enabled(EnabledStatistics::Chunk)
                .set_max_row_group_row_count(Some(7000))
                .build(),
        ]
    };

    // Each type and nullability under one property set in turn, or under
    // each of them with `full`
    let mut case = 0;
    for data_type in numeric_types() {
        for (nullable, null_density) in [(false, 0.0), (true, 0.3)] {
            case += 1;
            let schema = schema_of(&data_type, nullable);
            let cardinality = [1, 40, 3000, 50_000][rng.random_range(0..4)];
            let batches: Vec<_> = [17_000, 7, 3000]
                .into_iter()
                .map(|len| {
                    let column = drawn_array(&data_type, len, null_density, cardinality, &mut rng);
                    batch(&schema, column)
                })
                .collect();

            let mut sets = property_sets();

            if !full() {
                sets = vec![sets.swap_remove(case % sets.len())];
            }

            compare_with(&schema, &batches, sets);
        }
    }
}
