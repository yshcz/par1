//! Dictionary encoding of fixed-width columns: when chunks keep, abandon or
//! fall back from their dictionary, and that the values and statistics
//! survive it.

use crate::helpers;

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use helpers::*;
use par1_arrow::writer::{DataPageVersion, Encoding as NativeEncoding, WriteOptions};
use parquet::basic::{Encoding, PageType};
use parquet::column::page::Page;
use parquet::file::reader::{FileReader, SerializedFileReader};
use rand::RngExt;

#[test]
fn every_type_keeps_abandons_falls_back_or_disables() {
    let mut rng = rng(40);
    for data_type in numeric_types() {
        let narrow = matches!(data_type, DataType::Int8 | DataType::UInt8);

        for nullable in [false, true] {
            for scenario in DICTIONARY_SCENARIOS {
                let schema = schema_of(&data_type, nullable);
                let (ids, props) = scenario.input(nullable, &mut rng);
                let array = array_of(&data_type, &ids);
                let (old, new) = both(&schema, &[batch(&schema, array)], props);
                let context = format!("{data_type} nullable={nullable} {scenario:?}");
                let expected = match scenario {
                    Scenario::Kept => shape(nullable, &[DICTIONARY, KEYS]),
                    // 256 distinct values at most: the dictionary pays off
                    Scenario::Abandoned if narrow => shape(nullable, &[DICTIONARY, KEYS]),
                    Scenario::Abandoned | Scenario::Disabled => shape(nullable, &[PLAIN]),
                    Scenario::Fallback => shape(nullable, &[DICTIONARY, KEYS, PLAIN]),
                    Scenario::SinglePage => unreachable!(),
                };
                assert_eq!(shapes(&new), vec![expected], "{context}");
                if scenario != Scenario::Abandoned {
                    assert_eq!(shapes(&old), shapes(&new), "{context}");
                }
                if scenario == Scenario::Kept {
                    assert!(new.len() <= old.len() + 512, "{context}");
                }
            }
        }
    }
}

/// The distinct values of `file`'s first column chunk dictionary page, as
/// its bytes and number of values.
fn dictionary_page(file: &Bytes) -> (Vec<u8>, u32) {
    let reader = SerializedFileReader::new(file.clone()).unwrap();
    let mut pages = reader
        .get_row_group(0)
        .unwrap()
        .get_column_page_reader(0)
        .unwrap();

    match pages.next().unwrap().unwrap() {
        Page::DictionaryPage {
            buf, num_values, ..
        } => (buf.to_vec(), num_values),
        p => panic!("expected a dictionary page, got {:?}", p.page_type()),
    }
}

#[test]
fn float_bit_patterns_round_trip_through_the_dictionary() {
    let f64s = [
        f64::NAN,
        f64::from_bits(f64::NAN.to_bits() | 1),
        -f64::NAN,
        f64::from_bits(0x7FF0_0000_0000_0001),
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1.5,
        -1.5,
    ];
    let f32s = f64s.map(|v| {
        if v.is_nan() {
            f32::from_bits((v.to_bits() >> 32) as u32 | (v.to_bits() as u32 & 1))
        } else {
            v as f32
        }
    });

    let pick = |i: usize| (i * 7 + i / 13) % f64s.len();

    for nullable in [false, true] {
        let valid = |i: usize| !nullable || i % 3 != 1;
        let d = Float64Array::from_iter((0..30_000).map(|i| valid(i).then(|| f64s[pick(i)])));
        let f = Float32Array::from_iter((0..30_000).map(|i| valid(i).then(|| f32s[pick(i)])));

        for (array, distinct) in [
            (Arc::new(d) as ArrayRef, f64s.map(f64::to_bits).to_vec()),
            (
                Arc::new(f) as ArrayRef,
                f32s.map(|v| u64::from(v.to_bits())).to_vec(),
            ),
        ] {
            let schema = schema_of(array.data_type(), nullable);
            let (_, new) = both(
                &schema,
                &[batch(&schema, Arc::clone(&array))],
                WriteOptions::default(),
            );

            let (actual, _) = read(&new);
            let bits = |a: &ArrayRef| -> Vec<Option<u64>> {
                match a.data_type() {
                    DataType::Float64 => a
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .unwrap()
                        .iter()
                        .map(|v| v.map(f64::to_bits))
                        .collect(),
                    _ => a
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .unwrap()
                        .iter()
                        .map(|v| v.map(|v| u64::from(v.to_bits())))
                        .collect(),
                }
            };

            assert_eq!(bits(actual.column(0)), bits(&array));

            let (page, num_values) = dictionary_page(&new);
            assert_eq!(num_values as usize, distinct.len());
            let width = page.len() / distinct.len();
            let mut first_seen = vec![];
            for i in (0..30_000).filter(|&i| valid(i)) {
                let b = distinct[pick(i)];
                if !first_seen.contains(&b) {
                    first_seen.push(b);
                }
            }

            let expected: Vec<u8> = first_seen
                .iter()
                .flat_map(|b| b.to_le_bytes()[..width].to_vec())
                .collect();

            assert_eq!(page, expected);
        }
    }
}

#[test]
fn negative_and_unsigned_extremes() {
    let mut rng = rng(41);
    let half = 1u64 << 63;
    let columns: Vec<(DataType, Vec<i128>)> = vec![
        (
            DataType::Int32,
            vec![
                i32::MIN as i128,
                i32::MIN as i128 + 1,
                -1,
                0,
                1,
                i32::MAX as i128,
            ],
        ),
        (DataType::Int32, (-50..=50).collect()),
        (DataType::Int64, (-1000..-900).collect()),
        (
            DataType::Int64,
            vec![i64::MIN as i128, -1, 0, i64::MAX as i128],
        ),
        (
            DataType::UInt32,
            (0..=100).map(|i| (1i128 << 31) - 50 + i).collect(),
        ),
        (
            DataType::UInt32,
            vec![0, 1, u32::MAX as i128, 1 << 31, u32::MAX as i128 - 1],
        ),
        (
            DataType::UInt64,
            (0..=100).map(|i| half as i128 - 50 + i).collect(),
        ),
        (
            DataType::UInt64,
            vec![0, 1, u64::MAX as i128, half as i128, u64::MAX as i128 - 1],
        ),
        (DataType::UInt8, vec![0, 255, 128, 127]),
        (DataType::UInt16, vec![0, 65535, 32768, 32767]),
        (DataType::Int8, vec![-128, 127, 0, -1]),
        (DataType::Int16, vec![-32768, 32767, 0, -1]),
    ];

    for (data_type, pool) in columns {
        for nullable in [false, true] {
            let values: Vec<Option<i128>> = (0..30_000)
                .map(|_| {
                    let v = pool[rng.random_range(0..pool.len())];
                    (!nullable || rng.random_bool(0.9)).then_some(v)
                })
                .collect();

            let array: ArrayRef = match data_type {
                DataType::Int8 => Arc::new(Int8Array::from_iter(
                    values.iter().map(|v| v.map(|v| v as i8)),
                )),
                DataType::Int16 => Arc::new(Int16Array::from_iter(
                    values.iter().map(|v| v.map(|v| v as i16)),
                )),
                DataType::Int32 => Arc::new(Int32Array::from_iter(
                    values.iter().map(|v| v.map(|v| v as i32)),
                )),
                DataType::Int64 => Arc::new(Int64Array::from_iter(
                    values.iter().map(|v| v.map(|v| v as i64)),
                )),
                DataType::UInt8 => Arc::new(UInt8Array::from_iter(
                    values.iter().map(|v| v.map(|v| v as u8)),
                )),
                DataType::UInt16 => Arc::new(UInt16Array::from_iter(
                    values.iter().map(|v| v.map(|v| v as u16)),
                )),
                DataType::UInt32 => Arc::new(UInt32Array::from_iter(
                    values.iter().map(|v| v.map(|v| v as u32)),
                )),
                _ => Arc::new(UInt64Array::from_iter(
                    values.iter().map(|v| v.map(|v| v as u64)),
                )),
            };

            let schema = schema_of(&data_type, nullable);
            let options = WriteOptions::new().with_data_page_rows(4000);

            let (old, new) = both(&schema, &[batch(&schema, array)], options);
            assert_eq!(has_dictionary(&new), vec![true], "{data_type}");
            assert_eq!(shapes(&old), shapes(&new), "{data_type}");
        }
    }
}

#[test]
fn range_widens_across_pages_and_row_groups() {
    // Per column: a direct table that grows, one that switches to hashing
    // within a chunk, and chunks that start direct again
    let rows = 120_000i64;
    let options = WriteOptions::new()
        .with_data_page_rows(5000)
        .with_max_row_group_rows(Some(50_000));

    let schema = Arc::new(Schema::new(vec![
        Field::new("grows", DataType::Int64, false),
        Field::new("jumps", DataType::Int64, true),
        Field::new("spreads", DataType::Int32, false),
        Field::new("drifts", DataType::UInt32, true),
    ]));

    let grows = Int64Array::from_iter_values((0..rows).map(|i| i / 4));
    let jumps = Int64Array::from_iter((0..rows).map(|i| {
        let v = match (i / 10_000) % 3 {
            0 => i % 1000,
            1 => 1_000_000 + i % 1000,
            _ => -(i % 777),
        };

        (i % 11 != 3).then_some(v)
    }));

    let spreads = Int32Array::from_iter_values((0..rows).map(|i| ((i / 4) * 1000) as i32));
    let drifts = UInt32Array::from_iter((0..rows).map(|i| {
        let v = (u32::MAX - 20_000).wrapping_add((i as u32 / 3) % 40_000);
        (i % 7 != 0).then_some(v)
    }));

    let whole = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(grows),
            Arc::new(jumps),
            Arc::new(spreads),
            Arc::new(drifts),
        ],
    )
    .unwrap();

    let batches: Vec<_> = (0..rows as usize)
        .step_by(7_001)
        .map(|o| whole.slice(o, 7_001.min(rows as usize - o)))
        .collect();

    let (_, new) = both(&schema, &batches, options.clone());
    let metadata = read_full_metadata(&new);
    assert_eq!(metadata.num_row_groups(), 3);

    for rg in metadata.row_groups() {
        for column in rg.columns() {
            assert!(column.dictionary_page_offset().is_some());
        }
    }

    let single = write_new(&schema, std::slice::from_ref(&whole), Some(options));
    assert_eq!(single, new);
}

#[test]
fn dictionary_decision_is_stateless_per_row_group() {
    // Row group 0 is distinct and abandons; every following low-cardinality
    // row group decides independently and keeps its dictionary immediately.
    let mut rng = rng(42);
    let rows = 20_000;

    for (data_type, nullable) in [(DataType::Int64, false), (DataType::Float32, true)] {
        let schema = schema_of(&data_type, nullable);
        let distinct: Vec<Option<i64>> = (0..rows as i64)
            .map(|i| (!nullable || i % 9 != 0).then_some(i * 31 + 7))
            .collect();

        let low = drawn_array(
            &data_type,
            9 * rows,
            if nullable { 0.1 } else { 0.0 },
            100,
            &mut rng,
        );

        let options = WriteOptions::new().with_max_row_group_rows(Some(rows));

        let batches = vec![
            batch(&schema, numeric_array(&data_type, &distinct)),
            batch(&schema, low),
        ];
        let new = check_roundtrip(&schema, &batches, Some(options.clone()));
        let mut expected = vec![false];
        expected.extend([true; 9]);
        assert_eq!(has_dictionary(&new), expected, "{data_type}");

        // Reusing an encoder across an abandoned row group matches fresh encoders.
        let rgs = split_lens(&concat(&schema, &batches), &[rows]);
        let reused = write_row_groups(&schema, &rgs, &options, Reuse::Recycle);
        let fresh = write_row_groups(&schema, &rgs, &options, Reuse::Fresh);
        assert!(reused == fresh, "{data_type}: reused differed from fresh");
    }
}

#[test]
fn early_4k_restart_avoids_partial_dictionary_before_5k_page() {
    // With a 5,000-row page limit, unique values are abandoned at 4K rows
    // before page 0 flushes, leaving no dictionary page at all.
    let rows = 20_000;
    let schema = schema_of(&DataType::Int64, false);
    let values = Int64Array::from_iter_values((0..rows as i64).map(|i| i * 31 + 7));
    let options = WriteOptions::new().with_data_page_rows(5000);

    let file = check_roundtrip(&schema, &[batch(&schema, Arc::new(values))], Some(options));
    assert_eq!(has_dictionary(&file), vec![false]);
    assert_eq!(shapes(&file), vec![shape(false, &[PLAIN])]);
}

#[test]
fn v2_typed_flba_abandons_dictionary_to_configured_fallback() {
    // 20,000 distinct Decimal128(30, 2) values (13 bytes each = 260 KiB < 1 MiB):
    // - V1 default (PLAIN): abandons early at 4K -> DATA_PAGE + PLAIN
    // - V2 default (orthogonal PLAIN fallback): abandons early at 4K -> DATA_PAGE_V2 + PLAIN
    // - V2 explicit DELTA_BYTE_ARRAY: abandons early at 4K -> DATA_PAGE_V2 + DELTA_BYTE_ARRAY
    let rows = 20_000;
    let data_type = DataType::Decimal128(30, 2);
    let schema = schema_of(&data_type, false);
    let array = Arc::new(
        Decimal128Array::from_iter_values((0..rows as i128).map(|i| i * 1_000_003 + 7))
            .with_precision_and_scale(30, 2)
            .unwrap(),
    );
    let batches = [batch(&schema, array)];

    let v1 = check_roundtrip(
        &schema,
        &batches,
        Some(WriteOptions::new().with_data_page_version(DataPageVersion::V1)),
    );
    assert_eq!(has_dictionary(&v1), vec![false]);
    assert_eq!(
        shapes(&v1),
        vec![(
            vec![Encoding::PLAIN],
            vec![(PageType::DATA_PAGE, Encoding::PLAIN)]
        )]
    );

    let v2 = check_roundtrip(
        &schema,
        &batches,
        Some(WriteOptions::new().with_data_page_version(DataPageVersion::V2)),
    );
    assert_eq!(has_dictionary(&v2), vec![false]);
    assert_eq!(
        shapes(&v2),
        vec![(
            vec![Encoding::PLAIN],
            vec![(PageType::DATA_PAGE_V2, Encoding::PLAIN)]
        )]
    );

    let v2_explicit = check_roundtrip(
        &schema,
        &batches,
        Some(
            WriteOptions::new()
                .with_data_page_version(DataPageVersion::V2)
                .with_encoding(NativeEncoding::DELTA_BYTE_ARRAY),
        ),
    );
    assert_eq!(has_dictionary(&v2_explicit), vec![false]);
    assert_eq!(
        shapes(&v2_explicit),
        vec![(
            vec![Encoding::DELTA_BYTE_ARRAY],
            vec![(PageType::DATA_PAGE_V2, Encoding::DELTA_BYTE_ARRAY)]
        )]
    );
}

#[test]
fn single_value_all_null_and_empty() {
    for data_type in [DataType::Int64, DataType::Float32, DataType::UInt16] {
        for nullable in [false, true] {
            let schema = schema_of(&data_type, nullable);
            let values: Vec<Option<i64>> = (0..50_000)
                .map(|i| (!nullable || i % 4 != 0).then_some(7))
                .collect();

            let empty = numeric_array(&data_type, &[]);
            let batches = vec![
                batch(&schema, Arc::clone(&empty)),
                batch(&schema, numeric_array(&data_type, &values)),
                batch(&schema, empty),
            ];
            let (old, new) = both(&schema, &batches, WriteOptions::default());
            assert_eq!(shapes(&old), shapes(&new));
            assert_eq!(dictionary_page(&new).1, 1);
            assert!(
                new.len() <= old.len() + 64,
                "{} vs {}",
                new.len(),
                old.len()
            );

            if !nullable {
                // One RLE run of bit width 0
                let reader = SerializedFileReader::new(new.clone()).unwrap();
                let mut pages = reader
                    .get_row_group(0)
                    .unwrap()
                    .get_column_page_reader(0)
                    .unwrap();

                pages.next();
                let page = pages.next().unwrap().unwrap();
                assert_eq!(page.encoding(), Encoding::RLE_DICTIONARY);
                assert_eq!(page.buffer()[0], 0);
            }

            if nullable {
                let nulls = new_null_array(&data_type, 30_000);
                let (old, new) = both(&schema, &[batch(&schema, nulls)], WriteOptions::default());

                assert_eq!(shapes(&old), shapes(&new));
                assert_eq!(new.len(), old.len());
            }
        }
    }
}

/// With one page per chunk the column index must equal the old writer's.
#[test]
fn column_index_matches_old_writer_on_single_pages() {
    let mut rng = rng(43);
    for data_type in numeric_types() {
        let schema = schema_of(&data_type, true);
        let options = WriteOptions::new()
            .with_max_row_group_rows(Some(300))
            .with_page_header_statistics(true);

        let batches: Vec<_> = (0..4)
            .map(|i| {
                batch(
                    &schema,
                    drawn_array(&data_type, 300, 0.2, [1, 5, 40, 300][i], &mut rng),
                )
            })
            .collect();

        let (old, new) = both(&schema, &batches, options);
        let (_, new) = read(&new);
        let (_, old) = read(&old);
        assert_eq!(compare_page_indexes(&old, &new), 4, "{data_type}");
    }
}

#[test]
fn reused_encoders_match_fresh_ones() {
    let mut rng = rng(44);
    let schema = Arc::new(Schema::new(vec![
        Field::new("sparse", DataType::Int64, true),
        Field::new("dense", DataType::Int32, false),
        Field::new("f", DataType::Float64, true),
    ]));

    let row_groups: Vec<_> = [30_000, 10, 50_000, 1, 20_000]
        .into_iter()
        .map(|rows| {
            let dense = Int32Array::from_iter_values((0..rows).map(|_| rng.random_range(0..3000)));

            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    drawn_array(&DataType::Int64, rows, 0.3, 5000, &mut rng),
                    Arc::new(dense),
                    drawn_array(&DataType::Float64, rows, 0.1, 40, &mut rng),
                ],
            )
            .unwrap()
        })
        .collect();

    for options in [
        WriteOptions::default(),
        WriteOptions::new().with_data_page_rows(700),
    ] {
        let reused = write_row_groups(&schema, &row_groups, &options, Reuse::Recycle);
        let fresh = write_row_groups(&schema, &row_groups, &options, Reuse::Fresh);
        assert!(reused == fresh, "a reused encoder differs from fresh ones");
        assert!(has_dictionary(&reused).iter().all(|&d| d));
        let (actual, metadata) = read(&reused);
        assert_eq!(actual, concat(&schema, &row_groups));
        check_page_index(&metadata);
    }
}
