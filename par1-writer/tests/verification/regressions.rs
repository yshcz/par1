//! Targeted inputs from verifying the writer: past bugs, extreme values and
//! sizes, misuse, and properties whose behaviour is easy to get wrong.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use helpers::{concat, full, numeric_array, read, single, summarize, write_new, write_old};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};

/// Checks that `file` reads back as `expected` and holds its invariants.
fn check(file: &Bytes, expected: &RecordBatch) {
    let (data, _) = read(file);
    assert_eq!(data.columns(), expected.columns(), "data mismatch");
    let real = invariants::failures(file, None);
    assert!(real.is_empty(), "{real:#?}");
}

/// Values of 9 to 15 bytes are hashed with the short hash but stored like
/// long values. Long values sharing their first and last 16 bytes make the
/// byte dictionary hash long values in full, which once re-hashed the
/// stored medium values with the long hash: a panic, and entries that
/// lookups could no longer find.
#[test]
fn full_hash_switch_with_medium_values() {
    let medium = |i: usize| format!("medium-{i:04}");
    let mut values: Vec<String> = (0..100).map(medium).collect();
    values
        .extend((0..5000u32).map(|i| format!("https://example.com/api/{i:08}/details/index.html")));
    values.extend((0..100).map(medium));
    let strings = StringArray::from(values);
    let props = [
        WriterProperties::default(),
        // A row group per call of the dictionary: reuse after the switch
        WriterProperties::builder()
            .set_max_row_group_row_count(Some(2600))
            .set_data_page_row_count_limit(700)
            .build(),
    ];

    for data_type in helpers::byte_types() {
        let column = arrow::compute::cast(&strings, &data_type).unwrap();
        let batch = single("s", column);

        for p in &props {
            let file = write_new(
                &batch.schema(),
                std::slice::from_ref(&batch),
                Some(p.clone()),
            );

            check(&file, &batch);
        }
    }
}

/// The column index boundary order describes the min and max values as
/// stored, truncated. Truncating at a character boundary can reorder
/// values: `"\u{ffff}\u{ffff}"` truncated to at most 4 bytes is
/// `"\u{ffff}"`, which sorts before the untruncated `"\u{ffff}a"`, so pages
/// that descend before truncation do not descend in the index.
#[test]
fn boundary_order_describes_truncated_column_index_values() {
    let column: ArrayRef = Arc::new(StringArray::from(vec!["\u{ffff}\u{ffff}", "\u{ffff}a"]));
    let batch = single("s", column);
    let props = WriterProperties::builder()
        .set_data_page_row_count_limit(1)
        .set_write_batch_size(1)
        .set_column_index_truncate_length(Some(4))
        .set_dictionary_enabled(false)
        .build();

    let file = write_new(&batch.schema(), std::slice::from_ref(&batch), Some(props));
    let (_, metadata) = read(&file);
    let page_index = metadata.page_index_for_row_group(0);
    let index = page_index.column_index(0).unwrap();
    assert_ne!(
        index.get_boundary_order().unwrap(),
        parquet::basic::BoundaryOrder::DESCENDING
    );
    check(&file, &batch);
}

/// As for byte arrays, the boundary order of a fixed-size binary column
/// index describes the truncated values it stores: these pages descend, but
/// truncated to 2 bytes their min and max are equal, which is ascending.
#[test]
fn flba_boundary_order_describes_truncated_column_index_values() {
    let values: [&[u8]; 3] = [b"\x01\x02\x09", b"\x01\x02\x05", b"\x01\x02\x01"];
    let column: ArrayRef =
        Arc::new(FixedSizeBinaryArray::try_from_iter(values.into_iter()).unwrap());
    let batch = single("f", column);
    let props = WriterProperties::builder()
        .set_data_page_row_count_limit(1)
        .set_write_batch_size(1)
        .set_column_index_truncate_length(Some(2))
        .set_dictionary_enabled(false)
        .build();

    let file = write_new(&batch.schema(), std::slice::from_ref(&batch), Some(props));
    let (_, metadata) = read(&file);
    let page_index = metadata.page_index_for_row_group(0);
    let index = page_index.column_index(0).unwrap();
    assert_eq!(index.num_pages(), 3);
    assert_eq!(
        index.get_boundary_order().unwrap(),
        parquet::basic::BoundaryOrder::ASCENDING
    );
    check(&file, &batch);
}

/// Dictionaries with more than 2^16 and 2^17 keys, bit widths growing
/// mid-page, and dictionaries abandoned in early row groups and probed
/// again later.
#[test]
fn big_dictionaries_and_reprobe() {
    let n = 300_000;
    let values: Vec<Option<String>> = (0..n)
        .map(|i| {
            let v = (i as u64).wrapping_mul(0x9e3779b97f4a7c15) % 200_000;
            (i % 97 != 0).then(|| format!("{v:x}"))
        })
        .collect();

    let batch = single("s", Arc::new(StringArray::from(values)));

    for props in [
        WriterProperties::builder()
            .set_dictionary_page_size_limit(100 << 20)
            .build(),
        WriterProperties::builder()
            .set_dictionary_page_size_limit(100 << 20)
            .set_data_page_row_count_limit(65_537)
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build(),
        WriterProperties::builder()
            .set_max_row_group_row_count(Some(20_000))
            .build(),
    ] {
        let file = write_new(&batch.schema(), std::slice::from_ref(&batch), Some(props));
        check(&file, &batch);
    }

    let values: Vec<String> = (0..400_000)
        .map(|i| {
            if i < 200_000 {
                format!("u{i}")
            } else {
                format!("l{}", i % 7)
            }
        })
        .collect();

    let batch = single("s", Arc::new(StringArray::from(values)));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(17_000))
        .build();

    let file = write_new(&batch.schema(), std::slice::from_ref(&batch), Some(props));
    check(&file, &batch);
}

/// Numeric dictionaries of every physical type: dense and sparse ranges,
/// ranges that widen past the direct table, and float bit patterns that
/// compare equal as numbers but are distinct values.
#[test]
fn numeric_dictionaries_hold_their_invariants() {
    let n = 50_000i64;
    let shapes: Vec<(&str, Vec<Option<i64>>)> = vec![
        (
            "dense",
            (0..n).map(|i| Some((i * 7919) % 300 - 150)).collect(),
        ),
        (
            "sparse",
            (0..n)
                .map(|i| Some((i % 100) * 1_000_000_007 - 49_000_000_000))
                .collect(),
        ),
        // Within the direct table's span at first, then far beyond it
        (
            "widening",
            (0..n).map(|i| Some((i % 50) << (2 * (i / 5000)))).collect(),
        ),
        (
            "nulls",
            (0..n).map(|i| (i % 3 == 0).then_some(i % 40)).collect(),
        ),
    ];
    let props = [
        WriterProperties::default(),
        WriterProperties::builder()
            .set_data_page_row_count_limit(3000)
            .set_max_row_group_row_count(Some(20_000))
            .set_write_page_header_statistics(true)
            .build(),
        WriterProperties::builder()
            .set_dictionary_page_size_limit(2000)
            .build(),
    ];

    // One type per physical type and sort order, and a narrow conversion,
    // or all with `full`
    let types = if full() {
        helpers::numeric_types()
    } else {
        use DataType::*;
        vec![Int8, Int32, UInt32, Int64, UInt64, Float32, Float64]
    };

    for data_type in types {
        for (shape, values) in &shapes {
            let batch = single("n", numeric_array(&data_type, values));

            for p in &props {
                let file = write_new(
                    &batch.schema(),
                    std::slice::from_ref(&batch),
                    Some(p.clone()),
                );

                let (_, metadata) = read(&file);
                assert!(
                    metadata
                        .row_group(0)
                        .column(0)
                        .dictionary_page_offset()
                        .is_some(),
                    "{data_type} {shape}"
                );
                check(&file, &batch);
            }
        }
    }

    let nan = f64::NAN.to_bits();
    let floats: Vec<f64> = [
        f64::NAN,
        f64::from_bits(nan | 1),
        f64::from_bits(nan | 0xdead),
        -f64::NAN,
        f64::from_bits(0x7ff0_0000_0000_0001),
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(1),
        1.5,
    ]
    .repeat(3000);

    let float32: Vec<f32> = floats
        .iter()
        .map(|&v| v as f32)
        .chain([f32::from_bits(0x7fc0_0001)])
        .collect();

    for column in [
        Arc::new(Float64Array::from(floats)) as ArrayRef,
        Arc::new(Float32Array::from(float32)),
    ] {
        let batch = single("f", column);

        for p in &props {
            let file = write_new(
                &batch.schema(),
                std::slice::from_ref(&batch),
                Some(p.clone()),
            );

            check(&file, &batch);
            let old = write_old(
                &batch.schema(),
                std::slice::from_ref(&batch),
                Some(p.clone()),
            );

            assert_eq!(summarize(&read(&old).1), summarize(&read(&file).1));
        }
    }
}

/// One value larger than the page and dictionary limits, with page header
/// statistics and no truncation, so that the header outgrows its gap.
#[test]
fn huge_single_values() {
    let big = "\u{10ffff}".repeat(3 << 20);
    let mid = "z".repeat(70);
    let values = vec![
        Some(big.as_str()),
        None,
        Some(mid.as_str()),
        Some(""),
        Some(big.as_str()),
    ];
    let strings = StringArray::from(values);

    for data_type in [
        DataType::Utf8,
        DataType::Binary,
        DataType::BinaryView,
        DataType::LargeUtf8,
    ] {
        let batch = single("s", arrow::compute::cast(&strings, &data_type).unwrap());

        for props in [
            WriterProperties::builder()
                .set_write_page_header_statistics(true)
                .set_statistics_truncate_length(None)
                .set_column_index_truncate_length(None)
                .build(),
            WriterProperties::builder()
                .set_write_page_header_statistics(true)
                .set_statistics_truncate_length(Some(1))
                .set_dictionary_enabled(false)
                .build(),
            WriterProperties::builder()
                .set_write_page_header_statistics(true)
                .set_data_page_row_count_limit(1)
                .build(),
        ] {
            let file = write_new(
                &batch.schema(),
                std::slice::from_ref(&batch),
                Some(props.clone()),
            );

            check(&file, &batch);
            let old = write_old(&batch.schema(), std::slice::from_ref(&batch), Some(props));

            assert_eq!(
                summarize(&read(&old).1),
                summarize(&read(&file).1),
                "{data_type}"
            );
        }
    }
}

/// LargeBinary values at offsets beyond `u32::MAX`, in a sparse zeroed
/// allocation.
#[test]
fn large_offsets_beyond_u32() {
    let base: usize = (4usize << 30) + 123;
    let mut data = vec![0u8; base + 4096];
    for (i, b) in data[base..].iter_mut().enumerate() {
        *b = b'a' + (i % 7) as u8;
    }

    let offsets: Vec<i64> = (0..=200)
        .map(|i| (base + i * 10 + (i % 3)) as i64)
        .collect();

    let array = LargeBinaryArray::new(
        arrow::buffer::OffsetBuffer::new(offsets.into()),
        arrow::buffer::Buffer::from_vec(data),
        None,
    );

    let array = array.slice(3, 190);
    let expected: Vec<Vec<u8>> = array.iter().map(|v| v.unwrap().to_vec()).collect();
    let batch = single("b", Arc::new(array));

    for dictionary in [true, false] {
        let props = WriterProperties::builder()
            .set_dictionary_enabled(dictionary)
            .build();

        let file = write_new(&batch.schema(), std::slice::from_ref(&batch), Some(props));
        let (data, _) = read(&file);
        let got: Vec<Vec<u8>> = data
            .column(0)
            .as_binary::<i64>()
            .iter()
            .map(|v| v.unwrap().to_vec())
            .collect();

        assert_eq!(got, expected);
        assert_eq!(invariants::check_file(&file), Vec::<String>::new());
    }
}

/// Unsupported types are an error from `try_new`, never a panic.
#[test]
fn unsupported_types_are_errors() {
    use DataType::*;
    let types = vec![
        FixedSizeBinary(0),
        Interval(IntervalUnit::MonthDayNano),
        // Nested types with unsupported leaves or layouts; structs without
        // fields, which `parquet`'s schema conversion rejects
        Struct(Fields::empty()),
        List(Arc::new(Field::new("i", Struct(Fields::empty()), true))),
        LargeList(Arc::new(Field::new("i", FixedSizeBinary(0), true))),
        FixedSizeList(
            Arc::new(Field::new("i", Interval(IntervalUnit::MonthDayNano), true)),
            2,
        ),
        Map(
            Arc::new(Field::new(
                "entries",
                Struct(
                    vec![
                        Field::new("k", Utf8, false),
                        Field::new(
                            "v",
                            ListView(Arc::new(Field::new("i", FixedSizeBinary(0), true))),
                            true,
                        ),
                    ]
                    .into(),
                ),
                false,
            )),
            false,
        ),
        ListView(Arc::new(Field::new("i", FixedSizeBinary(0), true))),
        LargeListView(Arc::new(Field::new(
            "i",
            Interval(IntervalUnit::MonthDayNano),
            true,
        ))),
    ];

    for dt in types {
        for coerce in [false, true] {
            let schema = Arc::new(Schema::new(vec![Field::new("c", dt.clone(), true)]));
            let props = WriterProperties::builder().set_coerce_types(coerce).build();
            let r = std::panic::catch_unwind(|| {
                par1_compat::ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), Some(props))
                    .map(|_| ())
            });

            match r {
                Ok(Ok(())) => panic!("{dt} accepted"),
                Ok(Err(_)) => {}
                Err(payload) => panic!("{dt} panicked: {:?}", payload.downcast_ref::<String>()),
            }
        }
    }
}

/// After a rejected batch, the writer keeps working and the file is valid.
#[test]
fn errors_leave_writer_usable() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("s", DataType::Utf8, false),
    ]));

    let good = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
        ],
    )
    .unwrap();

    let nullable = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("s", DataType::Utf8, true),
    ]));

    let bad_nulls = RecordBatch::try_new(
        nullable,
        vec![
            Arc::new(Int32Array::from(vec![Some(9), Some(9)])),
            Arc::new(StringArray::from(vec![Some("x"), None])),
        ],
    )
    .unwrap();

    // Strings of other offset widths are accepted, as by the reference
    let wrong_type = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("s", DataType::Binary, false),
    ]));

    let bad_type = RecordBatch::try_new(
        wrong_type,
        vec![
            Arc::new(Int32Array::from(vec![7])),
            Arc::new(BinaryArray::from(vec![&b"y"[..]])),
        ],
    )
    .unwrap();

    let mut out = Vec::new();
    let mut w = par1_compat::ArrowWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    w.write(&good).unwrap();
    assert!(w.write(&bad_nulls).is_err());
    assert!(w.write(&bad_type).is_err());
    w.flush().unwrap();
    w.flush().unwrap();
    w.write(&good).unwrap();
    w.close().unwrap();
    let file = Bytes::from(out);
    check(&file, &concat(&schema, &[good.clone(), good]));
}

fn row_group_rows(file: &Bytes) -> Vec<i64> {
    let metadata = invariants::read_metadata(file);
    metadata.row_groups().iter().map(|r| r.num_rows()).collect()
}

/// With only a row count limit the row groups are the reference's, whatever
/// the batches; with a byte limit they follow this writer's own size
/// estimate, so only the files' validity is checked.
#[test]
fn row_group_layout() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("s", DataType::Utf8, true),
    ]));

    let n = 60_000;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..n as i64)),
            Arc::new(StringArray::from_iter(
                (0..n).map(|i| (i % 3 != 0).then(|| format!("v{}", i % 5000))),
            )),
        ],
    )
    .unwrap();

    let even: Vec<_> = (0..20).map(|i| batch.slice(i * 3000, 3000)).collect();
    let mut uneven = vec![];
    let mut at = 0;
    for (i, len) in [0, 1, 7, 13_333, 0, 29_999].into_iter().cycle().enumerate() {
        let len = (len + i).min(n - at);
        uneven.push(batch.slice(at, len));
        at += len;

        if at == n {
            break;
        }
    }

    for batches in [&even, &uneven] {
        for rows in [1, 999, 10_000, 65_536] {
            let props = WriterProperties::builder()
                .set_max_row_group_row_count(Some(rows))
                .build();

            // A row group per row: fewer rows
            let batches = if rows == 1 {
                &batches[..2]
            } else {
                &batches[..]
            };

            let new = write_new(&schema, batches, Some(props.clone()));
            let old = write_old(&schema, batches, Some(props));
            assert_eq!(row_group_rows(&new), row_group_rows(&old), "{rows} rows");
        }
    }

    for limit in [1usize, 100, 64 << 10, 1 << 20] {
        let props = WriterProperties::builder()
            .set_max_row_group_bytes(Some(limit))
            .build();

        let batches = if limit < 1000 { &even[..1] } else { &even[..] };
        let new = write_new(&schema, batches, Some(props));
        let rows = row_group_rows(&new);
        let expected: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows.iter().sum::<i64>(), expected as i64);

        if limit >= 64 << 10 {
            check(&new, &batch);
        }
    }
}

/// `max_row_group_bytes` extrapolates from the rows buffered so far; a
/// leading null makes the first estimate about 0 bytes per row. Row groups
/// may then overshoot the limit, but no more than the reference's do.
#[test]
fn max_row_group_bytes_after_leading_null() {
    let n = 200_000;
    let values = StringArray::from_iter((0..n).map(|i| (i != 0).then(|| format!("{i:0100}"))));
    let batch = single("s", Arc::new(values));
    let props = WriterProperties::builder()
        .set_max_row_group_bytes(Some(1 << 20))
        .set_dictionary_enabled(false)
        .build();

    let largest = |file: &Bytes| {
        let metadata = invariants::read_metadata(file);
        metadata
            .row_groups()
            .iter()
            .map(|r| r.compressed_size())
            .max()
            .unwrap()
    };

    let schema = batch.schema();
    let new = write_new(&schema, std::slice::from_ref(&batch), Some(props.clone()));
    let old = write_old(&schema, std::slice::from_ref(&batch), Some(props));
    check(&new, &batch);

    assert!(
        largest(&new) <= largest(&old).max(1 << 20) * 2,
        "{} vs {}",
        largest(&new),
        largest(&old)
    );
}

/// Page header statistics and column index entries equal the reference's
/// when both writers cut the same pages.
#[test]
fn page_level_metadata_matches_reference() {
    use parquet::column::page::Page;
    use parquet::file::reader::{FileReader, SerializedFileReader};
    let page_stats =
        |file: &Bytes| -> Vec<Vec<(u32, Option<parquet::file::statistics::Statistics>)>> {
            let r = SerializedFileReader::new(file.clone()).unwrap();
            let rg = r.get_row_group(0).unwrap();

            (0..rg.num_columns())
                .map(|c| {
                    let mut pages = rg.get_column_page_reader(c).unwrap();
                    let mut out = vec![];
                    while let Some(p) = pages.get_next_page().unwrap() {
                        if let Page::DataPage {
                            num_values,
                            statistics,
                            ..
                        } = p
                        {
                            out.push((num_values, statistics));
                        }
                    }

                    out
                })
                .collect()
        };

    let n = 1000;
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int32, true),
        Field::new("u", DataType::UInt32, false),
        Field::new("u64", DataType::UInt64, true),
        Field::new("f", DataType::Float64, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("b", DataType::Binary, true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter(
                (0..n).map(|i| (i % 7 != 0).then_some((i * 7919 % 2000) - 1000)),
            )),
            Arc::new(UInt32Array::from_iter_values(
                (0..n).map(|i| (i as u32).wrapping_mul(2654435761)),
            )),
            Arc::new(UInt64Array::from_iter((0..n).map(|i| {
                (i % 3 != 0).then_some((i as u64).wrapping_mul(0x9e3779b97f4a7c15))
            }))),
            Arc::new(Float64Array::from_iter((0..n).map(|i| match i % 11 {
                0 => None,
                1 => Some(f64::NAN),
                2 => Some(-0.0),
                _ => Some(i as f64 - 500.0),
            }))),
            Arc::new(StringArray::from_iter((0..n).map(|i| {
                let s = format!(
                    "{}{}",
                    "\u{10ffff}".repeat(i as usize % 3),
                    "x".repeat(i as usize % 90)
                );

                (i % 5 != 0).then_some(s)
            }))),
            Arc::new(BinaryArray::from_iter(
                (0..n).map(|i| (i % 4 != 0).then(|| vec![0xffu8; i as usize % 80])),
            )),
        ],
    )
    .unwrap();

    let base = || {
        WriterProperties::builder()
            .set_data_page_row_count_limit(100)
            .set_write_batch_size(100)
            .set_write_page_header_statistics(true)
    };

    for props in [
        base().set_dictionary_enabled(false).build(),
        base()
            .set_dictionary_enabled(false)
            .set_statistics_truncate_length(Some(3))
            .set_column_index_truncate_length(Some(2))
            .build(),
        base().build(),
    ] {
        let old = write_old(&schema, std::slice::from_ref(&batch), Some(props.clone()));
        let new = write_new(&schema, std::slice::from_ref(&batch), Some(props));
        check(&new, &batch);
        let (pages_old, pages_new) = (page_stats(&old), page_stats(&new));

        for c in 0..schema.fields().len() {
            assert_eq!(pages_old[c].len(), pages_new[c].len(), "col {c} page count");
            for (p, (a, b)) in pages_old[c].iter().zip(&pages_new[c]).enumerate() {
                assert_eq!(a, b, "col {c} page {p} header");
            }
        }

        let (mo, mn) = (read(&old).1, read(&new).1);
        let (io, inew) = (
            mo.page_index_for_row_group(0),
            mn.page_index_for_row_group(0),
        );

        for c in 0..schema.fields().len() {
            assert_eq!(io.column_index(c), inew.column_index(c), "col {c}");
            let (oo, on) = (io.offset_index(c).unwrap(), inew.offset_index(c).unwrap());
            assert_eq!(
                oo.unencoded_byte_array_data_bytes, on.unencoded_byte_array_data_bytes,
                "col {c}"
            );
        }
    }
}

/// A schema without columns is accepted or rejected, but does not panic.
#[test]
fn empty_schema() {
    let schema = Arc::new(Schema::empty());
    let options = RecordBatchOptions::new().with_row_count(Some(5));
    let batch = RecordBatch::try_new_with_options(Arc::clone(&schema), vec![], &options).unwrap();

    if let Ok(mut w) = par1_compat::ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), None) {
        let _ = w.write(&batch);
        let _ = w.close();
    }
}

/// All-null and single-value columns of every kind (empty dictionaries, keys
/// of bit width 0) in one file, in both page versions.
#[test]
fn all_null_and_single_value_columns() {
    let n = 5000;
    let nulls = |i: usize| i % 1000 == 999;
    let cols: Vec<(&str, ArrayRef)> = vec![
        ("i32_null", Arc::new(Int32Array::from(vec![None::<i32>; n]))),
        (
            "str_null",
            Arc::new(StringArray::from(vec![None::<&str>; n])),
        ),
        (
            "fsb_null",
            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    std::iter::repeat_n(None::<[u8; 4]>, n),
                    4,
                )
                .unwrap(),
            ),
        ),
        (
            "dec_null",
            Arc::new(
                Decimal128Array::from(vec![None::<i128>; n])
                    .with_precision_and_scale(30, 2)
                    .unwrap(),
            ),
        ),
        (
            "f16_null",
            Arc::new(Float16Array::from(vec![None::<helpers::flba::F16>; n])),
        ),
        (
            "bool_null",
            Arc::new(BooleanArray::from(vec![None::<bool>; n])),
        ),
        (
            "i64_one",
            Arc::new(
                (0..n)
                    .map(|i| (!nulls(i)).then_some(-7i64))
                    .collect::<Int64Array>(),
            ),
        ),
        (
            "str_one",
            Arc::new(
                (0..n)
                    .map(|i| (!nulls(i)).then_some("only"))
                    .collect::<StringArray>(),
            ),
        ),
        (
            "view_one",
            Arc::new(
                (0..n)
                    .map(|i| (!nulls(i)).then_some("a value longer than twelve"))
                    .collect::<StringViewArray>(),
            ),
        ),
        (
            "fsb_one",
            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    (0..n).map(|i| (!nulls(i)).then_some([0xFFu8; 20])),
                    20,
                )
                .unwrap(),
            ),
        ),
        (
            "f64_nan",
            Arc::new(
                (0..n)
                    .map(|i| (!nulls(i)).then_some(f64::NAN))
                    .collect::<Float64Array>(),
            ),
        ),
    ];
    let schema = Arc::new(Schema::new(
        cols.iter()
            .map(|(n, a)| Field::new(*n, a.data_type().clone(), true))
            .collect::<Vec<_>>(),
    ));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        cols.into_iter().map(|(_, a)| a).collect(),
    )
    .unwrap();

    for v2 in [false, true] {
        let props = WriterProperties::builder()
            .set_data_page_row_count_limit(700)
            .set_writer_version(if v2 {
                WriterVersion::PARQUET_2_0
            } else {
                WriterVersion::PARQUET_1_0
            })
            .build();

        let new = write_new(&schema, std::slice::from_ref(&batch), Some(props.clone()));
        check(&new, &batch);
        let old = write_old(&schema, std::slice::from_ref(&batch), Some(props));
        let (_, old_meta) = read(&old);
        let (_, new_meta) = read(&new);
        assert_eq!(summarize(&old_meta), summarize(&new_meta));
    }
}
