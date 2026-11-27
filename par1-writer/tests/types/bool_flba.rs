//! `BOOLEAN` and `FIXED_LEN_BYTE_ARRAY` columns, against
//! `parquet::arrow::ArrowWriter`: the data read back, the chunk statistics,
//! the encodings and the page index.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::datatypes::*;
use helpers::flba::*;
use helpers::*;
use invariants::reference::{compare_with_reference, not_info, run_seeds};
use parquet::basic::{BoundaryOrder, Encoding, Type as PhysicalType};
use parquet::file::metadata::ParquetMetaData;
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;

/// How many column indexes of `metadata` have more than one non-null page.
/// `check_roundtrip` checks their boundary orders.
fn multi_page_indexes(metadata: &ParquetMetaData) -> usize {
    (0..metadata.num_row_groups())
        .filter_map(|rg| {
            let page_index = metadata.page_index_for_row_group(rg);
            let index = page_index.column_index(0)?;
            let non_null = (0..index.num_pages() as usize)
                .filter(|&p| !index.is_null_page(p))
                .count();

            (non_null > 1).then_some(())
        })
        .count()
}

/// Types with few enough distinct values that a dictionary always pays off.
fn narrow(data_type: &DataType) -> bool {
    matches!(data_type, DataType::FixedSizeBinary(1))
}

#[test]
fn every_type_keeps_abandons_falls_back_or_disables() {
    let mut rng = rng(50);
    for data_type in flba_types() {
        for nullable in [false, true] {
            for scenario in DICTIONARY_SCENARIOS {
                let schema = schema_of(&data_type, nullable);
                let (ids, props) = scenario.input(nullable, &mut rng);
                let whole = batch(&schema, flba_array(&data_type, &ids));
                let batches = split_lens(&whole, &[7001, 2, 12_345]);
                let (old, new) = both(&schema, &batches, props.clone());
                let context = format!("{data_type} nullable={nullable} {scenario:?}");
                let expected = match scenario {
                    Scenario::Kept => shape(nullable, &[DICTIONARY, KEYS]),
                    Scenario::Abandoned if narrow(&data_type) => {
                        shape(nullable, &[DICTIONARY, KEYS])
                    }
                    Scenario::Abandoned | Scenario::Disabled => shape(nullable, &[PLAIN]),
                    Scenario::Fallback if narrow(&data_type) => {
                        shape(nullable, &[DICTIONARY, KEYS])
                    }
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
                // Batch-split invariance
                let single = write_new(&schema, std::slice::from_ref(&whole), Some(props));
                assert!(single == new, "{context}: batch split changed the file");
            }
        }
    }
}

fn property_sets() -> Vec<(&'static str, WriterProperties)> {
    vec![
        ("default", WriterProperties::default()),
        (
            "small pages",
            WriterProperties::builder()
                .set_data_page_size_limit(200)
                .set_data_page_row_count_limit(37)
                .set_write_page_header_statistics(true)
                .build(),
        ),
        (
            "small pages, no dictionary",
            WriterProperties::builder()
                .set_dictionary_enabled(false)
                .set_data_page_row_count_limit(333)
                .set_max_row_group_row_count(Some(2500))
                .set_write_page_header_statistics(true)
                .build(),
        ),
        (
            "chunk statistics",
            WriterProperties::builder()
                .set_statistics_enabled(EnabledStatistics::Chunk)
                .build(),
        ),
        (
            "no statistics",
            WriterProperties::builder()
                .set_statistics_enabled(EnabledStatistics::None)
                .build(),
        ),
        (
            "truncated",
            WriterProperties::builder()
                .set_statistics_truncate_length(Some(3))
                .set_column_index_truncate_length(Some(2))
                .set_data_page_row_count_limit(500)
                .set_write_page_header_statistics(true)
                .build(),
        ),
    ]
}

/// Every type, nullability and property set, at one of the cardinalities
/// in turn, or at each of them with [`full`].
#[test]
fn every_type_under_every_property_set() {
    let mut rng = rng(51);
    let mut case = 0usize;
    for data_type in flba_types() {
        for nullable in [false, true] {
            for (name, props) in property_sets() {
                for (i, cardinality) in [3, 200, usize::MAX].into_iter().enumerate() {
                    case += usize::from(i == 0);

                    if !full() && case % 3 != i {
                        continue;
                    }

                    let len = 6000;
                    let ids = if cardinality == usize::MAX {
                        (0..len)
                            .map(|_| {
                                (!nullable || rng.random_bool(0.7))
                                    .then(|| rng.random::<u64>() >> 20)
                            })
                            .collect()
                    } else {
                        drawn_ids(len, if nullable { 0.3 } else { 0.0 }, cardinality, &mut rng)
                    };

                    let schema = schema_of(&data_type, nullable);
                    let whole = batch(&schema, flba_array(&data_type, &ids));
                    let batches = split_lens(&whole, &[1000, 777, 3]);
                    let (old, new) = both(&schema, &batches, props.clone());
                    let (_, old_meta) = read(&old);
                    let (_, new_meta) = read(&new);
                    let _ = compare_page_indexes(&old_meta, &new_meta);
                    let context = format!("{data_type} nullable={nullable} {name} c={cardinality}");
                    let single =
                        write_new(&schema, std::slice::from_ref(&whole), Some(props.clone()));
                    assert!(single == new, "{context}: batch split changed the file");
                    let column = new_meta.row_group(0).column(0);
                    assert_eq!(column.column_type(), PhysicalType::FIXED_LEN_BYTE_ARRAY);
                    let has_index = new_meta
                        .page_index_for_row_group(0)
                        .column_index(0)
                        .is_some();

                    let expect_index = props.statistics_enabled(column.column_path())
                        == EnabledStatistics::Page
                        && !matches!(data_type, DataType::Interval(_));

                    assert_eq!(has_index, expect_index, "{context}");
                }
            }
        }
    }
}

/// With one page per chunk the column index must equal the old writer's.
#[test]
fn column_index_matches_old_writer_on_single_pages() {
    let mut rng = rng(52);
    let mut types = flba_types();
    types.push(DataType::Boolean);

    for data_type in types {
        for nullable in [false, true] {
            let schema = schema_of(&data_type, nullable);
            let props = WriterProperties::builder()
                .set_max_row_group_row_count(Some(300))
                .set_write_page_header_statistics(true)
                .build();

            let batches: Vec<_> = (0..5)
                .map(|i| {
                    let null_density = if !nullable {
                        0.0
                    } else if i == 4 {
                        1.0
                    } else {
                        0.2
                    };

                    let column = if data_type == DataType::Boolean {
                        Arc::new(BooleanArray::from_iter((0..300).map(|_| {
                            (!rng.random_bool(null_density))
                                .then(|| rng.random_bool([0.0, 0.5, 1.0][i % 3]))
                        }))) as ArrayRef
                    } else {
                        let ids = drawn_ids(300, null_density, [1, 5, 40, 300, 2][i], &mut rng);
                        flba_array(&data_type, &ids)
                    };

                    batch(&schema, column)
                })
                .collect();

            let (old, new) = both(&schema, &batches, props);
            let (_, old) = read(&old);
            let (_, new) = read(&new);
            assert_eq!(compare_page_indexes(&old, &new), 5, "{data_type}");
        }
    }
}

#[test]
fn boundary_orders_over_many_pages() {
    for data_type in flba_types().into_iter().chain([DataType::Boolean]) {
        if matches!(data_type, DataType::Interval(_)) {
            continue;
        }

        let schema = schema_of(&data_type, true);
        let props = WriterProperties::builder()
            .set_data_page_row_count_limit(100)
            .set_dictionary_enabled(false)
            .build();

        let n = 2000u64;

        for order in ["ascending", "descending", "unordered"] {
            let column = if data_type == DataType::Boolean {
                let v = |i: u64| match order {
                    "ascending" => i >= n / 2,
                    "descending" => i < n / 2,
                    _ => (i / 100).is_multiple_of(2),
                };
                Arc::new(BooleanArray::from_iter(
                    (0..n).map(|i| (i % 7 != 3).then(|| v(i))),
                )) as ArrayRef
            } else {
                // Sorted by value: sort the ids by the values they map to
                let ids: Vec<Option<u64>> = (0..n)
                    .map(|i| {
                        Some(if order == "unordered" {
                            mix(i) >> 20
                        } else {
                            i * 13 + 5
                        })
                    })
                    .collect();

                let array = flba_array(&data_type, &ids);
                let sorted = match order {
                    "unordered" => array,
                    _ => {
                        let options = arrow::compute::SortOptions {
                            descending: order == "descending",
                            nulls_first: false,
                        };

                        let sorted = arrow::compute::sort(&array, Some(options)).unwrap();
                        let float16 = data_type == DataType::Float16;

                        if float16 {
                            // NaN sorts last either way; keep finite values only
                            let f = sorted.as_any().downcast_ref::<Float16Array>().unwrap();
                            Arc::new(Float16Array::from_iter(
                                f.iter().filter(|v| v.is_some_and(|v| !v.is_nan())),
                            ))
                        } else {
                            sorted
                        }
                    }
                };

                let nulls = NullBuffer::from_iter((0..sorted.len()).map(|i| i % 7 != 3));
                let data = sorted
                    .to_data()
                    .into_builder()
                    .nulls(Some(nulls))
                    .build()
                    .unwrap();

                make_array(data)
            };

            let (_, new) = both(&schema, &[batch(&schema, column)], props.clone());
            let (_, meta) = read(&new);
            assert!(multi_page_indexes(&meta) > 0);
            let actual = meta
                .page_index_for_row_group(0)
                .column_index(0)
                .unwrap()
                .get_boundary_order();

            let expected = match order {
                // Arrow sorts fixed-size binary as unsigned bytes too
                "ascending" => BoundaryOrder::ASCENDING,
                "descending" => BoundaryOrder::DESCENDING,
                _ => BoundaryOrder::UNORDERED,
            };

            assert_eq!(actual, Some(expected), "{data_type} {order}");
        }
    }
}

#[test]
fn decimals_at_the_limits_of_their_precision() {
    for (data_type, values) in [
        (
            DataType::Decimal128(19, 0),
            vec![decimal_bound(19), -decimal_bound(19), 0, -1, 1, 255, -256],
        ),
        (
            DataType::Decimal128(38, 38),
            vec![i128::MAX / 2, decimal_bound(38), -decimal_bound(38), 0, -1],
        ),
        (
            DataType::Decimal128(20, 0),
            vec![-(1 << 64), 1 << 64, -(1 << 63), (1 << 63) - 1],
        ),
    ] {
        for nullable in [false, true] {
            let schema = schema_of(&data_type, nullable);
            let DataType::Decimal128(p, s) = data_type else {
                unreachable!()
            };

            let array = Decimal128Array::from_iter(
                (0..5000).map(|i| (!nullable || i % 3 != 0).then(|| values[i % values.len()])),
            )
            .with_precision_and_scale(p, s)
            .unwrap();

            for props in [
                WriterProperties::default(),
                WriterProperties::builder()
                    .set_dictionary_enabled(false)
                    .set_data_page_row_count_limit(7)
                    .build(),
            ] {
                both(&schema, &[batch(&schema, Arc::new(array.clone()))], props);
            }
        }
    }

    for p in [39, 50, 76] {
        let bound = decimal_of(SPECIAL, p);
        let values = [
            bound,
            bound.wrapping_neg(),
            i256::ZERO,
            i256::MINUS_ONE,
            i256::from_i128(i128::MIN),
        ];
        let data_type = DataType::Decimal256(p, 0);
        let schema = schema_of(&data_type, true);
        let array = Decimal256Array::from_iter(
            (0..3000).map(|i| (i % 4 != 1).then(|| values[i % values.len()])),
        )
        .with_precision_and_scale(p, 0)
        .unwrap();

        both(
            &schema,
            &[batch(&schema, Arc::new(array))],
            WriterProperties::default(),
        );
    }
}

#[test]
fn float16_specials() {
    let bits: [u16; 12] = [
        0x7E00, 0xFE00, 0x7C01, 0x7FFF, 0x0000, 0x8000, 0x7C00, 0xFC00, 0x3C00, 0xBC00, 0x0001,
        0x8001,
    ];
    let schema = schema_of(&DataType::Float16, true);
    let cases: Vec<Vec<u16>> = vec![
        bits.to_vec(),
        // Only NaN
        vec![0x7E00, 0xFE00, 0x7C01, 0xFFFF],
        // Zeros of both signs
        vec![0x8000, 0x0000],
        vec![0x0000, 0x8000, 0x7E00],
    ];

    for values in cases {
        for props in [
            WriterProperties::default(),
            WriterProperties::builder()
                .set_dictionary_enabled(false)
                .set_data_page_row_count_limit(3)
                .set_write_page_header_statistics(true)
                .build(),
        ] {
            let array = Float16Array::from_iter(
                (0..1000).map(|i| (i % 5 != 4).then(|| F16::from_bits(values[i % values.len()]))),
            );

            let (_, new) = both(&schema, &[batch(&schema, Arc::new(array))], props);
            let (actual, _) = read(&new);
            let actual = actual.column(0).as_primitive::<Float16Type>();

            for (i, v) in actual.iter().enumerate() {
                assert_eq!(
                    v.map(|v| v.to_bits()),
                    (i % 5 != 4).then(|| values[i % values.len()])
                );
            }
        }
    }
}

#[test]
fn all_null_and_empty_inputs() {
    let mut types = flba_types();
    types.push(DataType::Boolean);

    for data_type in types {
        for nullable in [false, true] {
            let schema = schema_of(&data_type, nullable);
            let empty = new_empty_array(&data_type);
            let column = if nullable {
                new_null_array(&data_type, 30_000)
            } else if data_type == DataType::Boolean {
                Arc::new(BooleanArray::from(vec![true; 3])) as ArrayRef
            } else {
                flba_array(&data_type, &[Some(1), Some(1), Some(2)])
            };

            let batches = vec![
                batch(&schema, Arc::clone(&empty)),
                batch(&schema, column),
                batch(&schema, empty),
            ];
            let (old, new) = both(&schema, &batches, WriterProperties::default());
            assert_eq!(shapes(&old), shapes(&new), "{data_type}");
            let (_, old) = read(&old);
            let (_, new) = read(&new);
            assert_eq!(compare_page_indexes(&old, &new), 1, "{data_type}");

            // No rows at all
            let (old, new) = both(
                &schema,
                &[batch(&schema, new_empty_array(&data_type))],
                WriterProperties::default(),
            );

            assert_eq!(read(&old).0.num_rows(), read(&new).0.num_rows());
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Pattern {
    AllTrue,
    AllFalse,
    Alternating,
    Runs,
    Random,
}

fn bools(pattern: Pattern, len: usize, rng: &mut StdRng) -> Vec<bool> {
    let mut run = (false, 0);

    (0..len)
        .map(|i| match pattern {
            Pattern::AllTrue => true,
            Pattern::AllFalse => false,
            Pattern::Alternating => i % 2 == 0,
            Pattern::Runs => {
                if run.1 == 0 {
                    run = (!run.0, rng.random_range(1..500));
                }
                run.1 -= 1;
                run.0
            }
            Pattern::Random => rng.random(),
        })
        .collect()
}

/// A boolean array of `values` with validity `valid`, whose value and
/// validity buffers start at the bit offsets `value_offset` and
/// `valid_offset`.
fn bool_array(
    values: &[bool],
    valid: Option<&[bool]>,
    value_offset: usize,
    valid_offset: usize,
) -> ArrayRef {
    let len = values.len();
    let padded = |bits: &[bool], offset: usize| {
        let mut all = vec![true; offset];
        all.extend_from_slice(bits);
        all.extend([false, true, true]);
        BooleanBuffer::from(all).slice(offset, len)
    };

    let nulls = valid.map(|v| NullBuffer::new(padded(v, valid_offset)));
    Arc::new(BooleanArray::new(padded(values, value_offset), nulls))
}

#[test]
fn boolean_patterns_offsets_and_lengths() {
    let mut rng = rng(53);
    let props = [
        WriterProperties::default(),
        WriterProperties::builder()
            .set_data_page_row_count_limit(37)
            .set_write_page_header_statistics(true)
            .build(),
        WriterProperties::builder()
            .set_data_page_size_limit(3)
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build(),
        WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::None)
            .build(),
    ];
    let lens = [0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 1000, 20_001];
    let mut compared = 0;
    for pattern in [
        Pattern::AllTrue,
        Pattern::AllFalse,
        Pattern::Alternating,
        Pattern::Runs,
        Pattern::Random,
    ] {
        for len in lens {
            for null_density in [
                None,
                Some(0.0),
                Some(0.01),
                Some(0.5),
                Some(0.99),
                Some(1.0),
            ] {
                let values = bools(pattern, len, &mut rng);
                let valid: Option<Vec<bool>> =
                    null_density.map(|d| (0..len).map(|_| !rng.random_bool(d)).collect());
                let offsets = [(0, 0), (1, 3), (8, 13), (67, 64)][rng.random_range(0..4)];
                let array = bool_array(&values, valid.as_deref(), offsets.0, offsets.1);
                let schema = schema_of(&DataType::Boolean, valid.is_some());
                let props = props[rng.random_range(0..props.len())].clone();
                let whole = batch(&schema, array);
                let (old, new) = both(&schema, std::slice::from_ref(&whole), props.clone());
                let context = format!("{pattern:?} {len} {null_density:?} {offsets:?}");
                assert_eq!(shapes(&old), shapes(&new), "{context}");
                let (_, old_meta) = read(&old);
                let (_, new_meta) = read(&new);
                compared += compare_page_indexes(&old_meta, &new_meta);
                let split_batches = split_lens(&whole, &[5, 64, 1, 999]);
                let split_file = write_new(&schema, &split_batches, Some(props));
                assert!(split_file == new, "{context}: batch split changed the file");

                for rg in new_meta.row_groups() {
                    assert!(
                        !rg.column(0)
                            .encodings()
                            .any(|e| e == Encoding::RLE_DICTIONARY)
                    );
                }
            }
        }
    }

    assert!(compared > 100, "{compared}");
}

#[test]
fn boolean_pages_cut_at_unaligned_rows() {
    let mut rng = rng(54);
    let values = bools(Pattern::Random, 10_000, &mut rng);
    let valid: Vec<bool> = (0..10_000).map(|_| rng.random_bool(0.8)).collect();

    for nullable in [false, true] {
        let array = bool_array(&values, nullable.then_some(valid.as_slice()), 5, 11);
        let schema = schema_of(&DataType::Boolean, nullable);

        for rows in [1, 3, 13, 61, 999] {
            let props = WriterProperties::builder()
                .set_data_page_row_count_limit(rows)
                .set_max_row_group_row_count(Some(4321))
                .build();

            let whole = batch(&schema, Arc::clone(&array));

            // `ArrowWriter` cuts boolean pages per batch instead, so only the
            // data and chunk statistics are compared
            let (_, new) = both(
                &schema,
                split_lens(&whole, &[17, 1000]).as_slice(),
                props.clone(),
            );

            let (_, new) = read(&new);
            let page_index = new.page_index_for_row_group(0);
            let pages = page_index.offset_index(0).unwrap().page_locations.len();
            assert_eq!(pages, 4321usize.div_ceil(rows), "{rows}");
        }
    }
}

#[test]
fn mixed_columns_in_one_file() {
    let mut rng = rng(55);
    let schema = Arc::new(Schema::new(vec![
        Field::new("b", DataType::Boolean, true),
        Field::new("d", DataType::Decimal128(25, 3), true),
        Field::new("f", DataType::FixedSizeBinary(16), false),
        Field::new("h", DataType::Float16, true),
        Field::new("i", DataType::Int64, false),
    ]));

    let n = 50_000;
    let valid: Vec<bool> = (0..n).map(|i| i % 9 != 0).collect();
    let flba = |dt: &DataType, c: usize, density: f64, rng: &mut StdRng| {
        flba_array(dt, &drawn_ids(n, density, c, rng))
    };

    let columns: Vec<ArrayRef> = vec![
        bool_array(&bools(Pattern::Runs, n, &mut rng), Some(&valid), 0, 0),
        flba(&DataType::Decimal128(25, 3), 1000, 0.1, &mut rng),
        flba(&DataType::FixedSizeBinary(16), 10 * n, 0.0, &mut rng),
        flba(&DataType::Float16, 30, 0.3, &mut rng),
        Arc::new(Int64Array::from_iter_values((0..n as i64).map(|i| i * 3))),
    ];
    let whole = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(20_000))
        .build();

    let batches = split_lens(&whole, &[4096, 10_000, 1]);
    let (_, new) = both(&schema, &batches, props.clone());
    let single = write_new(&schema, std::slice::from_ref(&whole), Some(props));
    assert!(single == new);
}

// Edge values against the reference: decimals beyond their precision (whose
// sign the truncation to the column's width changes) and at the bounds of
// every width, fixed-size binary values that are prefixes of all-0xFF, under
// truncated column indexes and dictionary or PLAIN pages of every row count;
// and booleans whose pages end mid-byte.

fn edge_props(rng: &mut StdRng) -> WriterProperties {
    let mut b = WriterProperties::builder()
        .set_dictionary_enabled(rng.random_bool(0.5))
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_write_page_header_statistics(rng.random_bool(0.5))
        .set_data_page_row_count_limit([1, 3, 7, 8, 9, 63, 64, 65, 1000][rng.random_range(0..9)]);

    if rng.random_bool(0.5) {
        b = b.set_column_index_truncate_length(Some([1, 2, 3, 5][rng.random_range(0..4)]));
    }

    if rng.random_bool(0.5) {
        b = b.set_statistics_truncate_length(Some([1, 2, 3, 5][rng.random_range(0..4)]));
    }

    if rng.random_bool(0.3) {
        b = b.set_dictionary_page_size_limit([1, 50, 500][rng.random_range(0..3)]);
    }

    if rng.random_bool(0.4) {
        b = b.set_writer_version(WriterVersion::PARQUET_2_0);
    }

    b.build()
}

fn edge_case(seed: u64) -> Vec<String> {
    let mut rng = StdRng::seed_from_u64(seed);
    let n = [1usize, 2, 9, 64, 65, 300, 2000][rng.random_range(0..7)];
    let order = rng.random_range(0..3);
    let mut ranks: Vec<usize> = (0..n).map(|_| rng.random_range(0..n.max(2))).collect();

    match order {
        0 => ranks.sort_unstable(),
        1 => ranks.sort_by(|a, b| b.cmp(a)),
        _ => {}
    }

    let nulls: Vec<bool> = (0..n)
        .map(|i| !(rng.random_bool(0.1) || (i / 7) % 9 == 4))
        .collect();

    // Decimals: around zero, around the precision bound and past it, and
    // the i128 extremes
    let p128 = [19u8, 20, 25, 33, 38][rng.random_range(0..5)];
    let bound = 10i128.pow(p128 as u32) - 1;
    let specials = [
        i128::MIN,
        i128::MAX,
        bound,
        -bound,
        bound + 1,
        -bound - 1,
        0,
        -1,
        1,
        1 << 72,
        -(1 << 72),
    ];
    let dec: Decimal128Array = ranks
        .iter()
        .zip(&nulls)
        .map(|(&r, &v)| {
            v.then(|| {
                if r % 5 == 0 {
                    specials[r % specials.len()]
                } else {
                    (r as i128 - n as i128 / 2) * (bound / n.max(1) as i128)
                }
            })
        })
        .collect::<Decimal128Array>()
        .with_precision_and_scale(p128, 0)
        .unwrap();

    let p256 = [39u8, 40, 60, 76][rng.random_range(0..4)];
    let big = i256::from_i128(10).pow_wrapping(p256 as u32);
    let dec256: Decimal256Array = ranks
        .iter()
        .zip(&nulls)
        .map(|(&r, &v)| {
            v.then(|| match r % 4 {
                0 => i256::MAX.wrapping_sub(i256::from_i128(r as i128)),
                1 => i256::MIN.wrapping_add(i256::from_i128(r as i128)),
                2 => big.wrapping_mul(i256::from_i128(r as i128 - 3)),
                _ => i256::from_i128(r as i128 - n as i128 / 2),
            })
        })
        .collect::<Decimal256Array>()
        .with_precision_and_scale(p256, 0)
        .unwrap();

    // FixedSizeBinary(5): 0xFF prefixes that a truncated max cannot increment
    let fsb = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
        ranks.iter().zip(&nulls).map(|(&r, &v)| {
            v.then(|| {
                let mut b = [0xFFu8; 5];

                match r % 4 {
                    0 => b[4] = r as u8,
                    1 => b[1] = r as u8,
                    2 => b[0] = (r >> 4) as u8,
                    _ => b[2..].copy_from_slice(&(r as u32).to_be_bytes()[1..]),
                }

                b
            })
        }),
        5,
    )
    .unwrap();

    let bools: BooleanArray = ranks
        .iter()
        .zip(&nulls)
        .map(|(&r, &v)| v.then_some(r * 2 >= n))
        .collect();

    let f16: Float16Array = ranks
        .iter()
        .zip(&nulls)
        .map(|(&r, &v)| {
            v.then(|| match r % 9 {
                0 => helpers::flba::F16::from_bits(0x8000),
                1 => helpers::flba::F16::from_bits(0x0000),
                2 => helpers::flba::F16::from_bits(0x7E00),
                3 => helpers::flba::F16::from_bits(0xFE01),
                _ => helpers::flba::F16::from_f32(r as f32 - n as f32 / 2.0),
            })
        })
        .collect();

    let cols: Vec<ArrayRef> = vec![
        Arc::new(dec),
        Arc::new(dec256),
        Arc::new(fsb),
        Arc::new(bools),
        Arc::new(f16),
    ];
    let pre = rng.random_range(0..3.min(n));
    let cols: Vec<ArrayRef> = cols.iter().map(|c| c.slice(pre, n - pre)).collect();
    let schema = Arc::new(Schema::new(
        cols.iter()
            .enumerate()
            .map(|(i, c)| Field::new(format!("c{i}"), c.data_type().clone(), true))
            .collect::<Vec<_>>(),
    ));

    let batch = RecordBatch::try_new(Arc::clone(&schema), cols).unwrap();
    let p = edge_props(&mut rng);
    let errs = compare_with_reference(&schema, &[batch], &p);

    if not_info(&errs).is_empty() {
        errs
    } else {
        let mut e = vec![format!(
            "p128 {p128} p256 {p256} n {n} order {order} props {p:?}"
        )];
        e.extend(errs);
        e
    }
}

/// `PAR1_CASES` seeds from `PAR1_SEED`, default 150 from 0.
#[test]
fn fixed_len_and_boolean_edges_match_the_reference() {
    run_seeds(helpers::seed(0), helpers::num_cases(150), edge_case);
}
