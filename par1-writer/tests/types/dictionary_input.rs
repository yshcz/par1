//! `DictionaryArray` input, and run-end encoded and `Null` arrays, which this
//! writer takes as dictionaries and null `Int32` values: every key width, values of each type family,
//! dictionaries with duplicate entries, entries no row refers to, null
//! entries, dictionaries that change between batches and sliced arrays, flat
//! and as the items of lists, with the Parquet dictionary kept, abandoned,
//! falling back and disabled. Each file is checked against its invariants
//! (which include that the dictionary page holds exactly the values of the
//! dictionary-encoded pages) and against the reference, down to the levels,
//! values and statistics of each leaf.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::*;
use helpers::{array_of, full, read_full_metadata, rng};
use invariants::reference::{compare_levels, compare_with_reference, not_info};
use parquet::basic::Compression;
use parquet::file::properties::{WriterProperties, WriterVersion};
use rand::RngExt;
use rand::rngs::StdRng;

fn key_types() -> Vec<DataType> {
    use DataType::*;
    vec![Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64]
}

fn value_types() -> Vec<DataType> {
    use DataType::*;

    vec![
        Int32,
        Int8,
        UInt32,
        Int64,
        UInt64,
        Timestamp(TimeUnit::Millisecond, None),
        Decimal64(18, 3),
        Float32,
        Float64,
        Utf8,
        LargeUtf8,
        Binary,
        LargeBinary,
        Utf8View,
        BinaryView,
        FixedSizeBinary(5),
        Decimal128(30, 0),
        Float16,
    ]
}

/// The most entries a dictionary of keys of `key` can have.
fn max_entries(key: &DataType) -> usize {
    match key {
        DataType::Int8 => 127,
        DataType::UInt8 => 255,
        _ => 5000,
    }
}

/// A dictionary of `entries` values of `value_type`: ids drawn from
/// `distinct` ones, so with duplicates when `entries > distinct`, and some
/// null entries if `null_entries`.
fn entries(
    value_type: &DataType,
    entries: usize,
    distinct: u64,
    null_entries: bool,
    rng: &mut StdRng,
) -> ArrayRef {
    let ids: Vec<Option<u64>> = (0..entries)
        .map(|_| (!null_entries || !rng.random_bool(0.1)).then(|| rng.random_range(0..distinct)))
        .collect();
    array_of(value_type, &ids)
}

/// A dictionary array of `len` rows with keys of `key` into `values`, some
/// rows null, referring only to the first `used` entries.
fn keyed(
    key: &DataType,
    values: &ArrayRef,
    len: usize,
    used: usize,
    nulls: f64,
    rng: &mut StdRng,
) -> ArrayRef {
    let used = used.clamp(1, values.len());
    let keys: Vec<Option<u64>> = (0..len)
        .map(|_| (!rng.random_bool(nulls)).then(|| rng.random_range(0..used as u64)))
        .collect();

    let keys: ArrayRef = match key {
        DataType::Int8 => Arc::new(Int8Array::from_iter(
            keys.iter().map(|k| k.map(|k| k as i8)),
        )),
        DataType::Int16 => Arc::new(Int16Array::from_iter(
            keys.iter().map(|k| k.map(|k| k as i16)),
        )),
        DataType::Int32 => Arc::new(Int32Array::from_iter(
            keys.iter().map(|k| k.map(|k| k as i32)),
        )),
        DataType::Int64 => Arc::new(Int64Array::from_iter(
            keys.iter().map(|k| k.map(|k| k as i64)),
        )),
        DataType::UInt8 => Arc::new(UInt8Array::from_iter(
            keys.iter().map(|k| k.map(|k| k as u8)),
        )),
        DataType::UInt16 => Arc::new(UInt16Array::from_iter(
            keys.iter().map(|k| k.map(|k| k as u16)),
        )),
        DataType::UInt32 => Arc::new(UInt32Array::from_iter(
            keys.iter().map(|k| k.map(|k| k as u32)),
        )),
        DataType::UInt64 => Arc::new(UInt64Array::from_iter(keys.iter().copied())),
        k => panic!("{k}"),
    };

    let data_type =
        DataType::Dictionary(Box::new(key.clone()), Box::new(values.data_type().clone()));
    let data = keys
        .to_data()
        .into_builder()
        .data_type(data_type)
        .child_data(vec![values.to_data()]);

    make_array(data.build().unwrap())
}

/// `values` as the items of lists of 0 to 3 items, some of them null.
fn listed(values: ArrayRef, rng: &mut StdRng) -> ArrayRef {
    let mut offsets = vec![0i32];
    let mut valid = vec![];
    let n = values.len() as i32;

    while *offsets.last().unwrap() < n {
        let last = *offsets.last().unwrap();
        let is_null = rng.random_bool(0.1);
        let len = if is_null { 0 } else { rng.random_range(0..4) };
        offsets.push((last + len).min(n));
        valid.push(!is_null);
    }

    let field = Arc::new(Field::new_list_field(values.data_type().clone(), true));

    Arc::new(ListArray::new(
        field,
        OffsetBuffer::new(offsets.into()),
        values,
        Some(NullBuffer::from(valid)),
    ))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    /// One dictionary, sliced into batches.
    Shared,
    /// Another dictionary in every batch.
    Changing,
    /// Many distinct values, which abandon the Parquet dictionary.
    Distinct,
}

/// The batches of one case and their schema.
fn batches(
    key: &DataType,
    value_type: &DataType,
    shape: Shape,
    nested: bool,
    rng: &mut StdRng,
) -> (SchemaRef, Vec<RecordBatch>) {
    let max = max_entries(key);

    // A file read back as dictionaries of 8-bit keys holds few distinct
    // values, in one batch of the reader
    let narrow = max <= 255;
    let (scale, distinct) = if narrow { (3, 60) } else { (1, 120) };
    let mut columns: Vec<ArrayRef> = vec![];

    match shape {
        Shape::Shared => {
            let values = entries(value_type, max.min(300), distinct, true, rng);
            let all = keyed(key, &values, 9000 / scale, values.len() - 20, 0.15, rng);

            // Slices of one array share its dictionary
            let mut at = 0;
            for len in [1, 2999 / scale, 5000 / scale, 1000 / scale] {
                columns.push(all.slice(at, len));
                at += len;
            }
        }
        Shape::Changing => {
            for (i, len) in [3000, 1, 4000, 2500].into_iter().enumerate() {
                // Concatenated, the batches hold every dictionary
                let n = if narrow { 30 } else { 50 + 100 * i };
                let pool = if narrow { distinct } else { 80 + 40 * i as u64 };
                let values = entries(value_type, n, pool, i % 2 == 1, rng);
                columns.push(keyed(key, &values, len / scale, n * 3 / 4, 0.1, rng));
            }
        }
        Shape::Distinct => {
            let n = if narrow { distinct as usize } else { 5000 };
            let ids: Vec<Option<u64>> = (0..n as u64).map(Some).collect();
            let values = array_of(value_type, &ids);

            for len in [8000, 12_000] {
                columns.push(keyed(key, &values, len / scale / scale, n, 0.05, rng));
            }
        }
    }

    if nested {
        columns = columns.into_iter().map(|c| listed(c, rng)).collect();
    }

    let field = Field::new("c", columns[0].data_type().clone(), true);
    let schema = Arc::new(Schema::new(vec![field]));
    let batches = columns
        .into_iter()
        .map(|c| RecordBatch::try_new(Arc::clone(&schema), vec![c]).unwrap())
        .collect();

    (schema, batches)
}

/// The writer properties of the `i`-th case.
fn props(i: usize, dictionary: &str) -> WriterProperties {
    let mut b = WriterProperties::builder()
        .set_data_page_row_count_limit([20_000, 1000, 333][i % 3])
        .set_writer_version(match i % 2 {
            0 => WriterVersion::PARQUET_1_0,
            _ => WriterVersion::PARQUET_2_0,
        });

    if i % 4 == 3 {
        b = b.set_compression(Compression::SNAPPY);
    }

    b = match dictionary {
        "disabled" => b.set_dictionary_enabled(false),
        "fallback" => b.set_dictionary_page_size_limit(300),
        _ => b,
    };

    b.build()
}

/// The checks of [`compare_with_reference`] that do not read the files
/// back as Arrow arrays: the invariants, and the levels, values and chunk
/// summaries of both writers.
fn compare_physical(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    props: &WriterProperties,
) -> Vec<String> {
    let new = helpers::write_new(schema, batches, Some(props.clone()));
    let old = helpers::write_old(schema, batches, Some(props.clone()));
    let mut errs = invariants::check_file_with(&new, Some(props));
    errs.extend(compare_levels(&old, &new));
    let (mo, mn) = (read_full_metadata(&old), read_full_metadata(&new));
    let (so, sn) = (helpers::summarize(&mo), helpers::summarize(&mn));

    if so.iter().map(|r| r.0).eq(sn.iter().map(|r| r.0)) {
        for (rg, (a, b)) in so.iter().zip(&sn).enumerate() {
            if a.1 != b.1 {
                errs.push(format!("rg {rg}: summary old {:?}\n new {:?}", a.1, b.1));
            }
        }
    }

    errs
}

#[test]
fn dictionary_arrays_match_the_reference() {
    let mut rng = rng(5);
    let mut failures = vec![];
    let mut cases = 0;
    let mut i = 0usize;
    for value_type in value_types() {
        for key in key_types() {
            for shape in [Shape::Shared, Shape::Changing, Shape::Distinct] {
                for dictionary in ["kept", "fallback", "disabled"] {
                    for nested in [false, true] {
                        i += 1;

                        if !full() && !i.is_multiple_of(3) && key != DataType::Int32 {
                            continue;
                        }

                        cases += 1;
                        let (schema, batches) = batches(&key, &value_type, shape, nested, &mut rng);
                        let props = props(i, dictionary);
                        let ctx = format!(
                            "{key} {value_type} {shape:?} {dictionary} nested={nested} {:?}",
                            props.writer_version()
                        );

                        // `parquet`'s reader cannot read these as dictionaries
                        let readable =
                            !matches!(value_type, DataType::Decimal128(..) | DataType::Float16);
                        let errs = match readable {
                            true => compare_with_reference(&schema, &batches, &props),
                            false => compare_physical(&schema, &batches, &props),
                        };

                        failures.extend(not_info(&errs).into_iter().map(|e| format!("{ctx}: {e}")));
                    }
                }
            }
        }
    }

    for f in failures.iter().take(30) {
        eprintln!("{f}");
    }

    assert!(
        failures.is_empty(),
        "{} failures in {cases} cases",
        failures.len()
    );
}

/// The dictionary page holds the entries that rows refer to, each once,
/// whatever duplicate, unused and null entries the Arrow dictionaries have.
#[test]
fn only_referenced_entries_reach_the_dictionary() {
    let values: ArrayRef = Arc::new(StringArray::from(vec![
        Some("unused-0"),
        Some("b"),
        None,
        Some("a"),
        Some("b"),
        Some("unused-1"),
        Some("a"),
    ]));

    let keys = Int16Array::from(vec![
        Some(1),
        Some(2),
        None,
        Some(3),
        Some(4),
        Some(6),
        Some(1),
    ]);

    let array: ArrayRef = Arc::new(DictionaryArray::try_new(keys, values).unwrap());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        array.data_type().clone(),
        true,
    )]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![array]).unwrap();
    let file = helpers::write_new(&schema, std::slice::from_ref(&batch), None);
    let metadata = read_full_metadata(&file);
    let column = metadata.row_group(0).column(0);
    let reader = parquet::file::reader::SerializedFileReader::new(file.clone()).unwrap();
    let pages = invariants::pages(&reader, 0, 0);
    let (dictionary, _) = pages[0].dictionary.as_ref().unwrap();
    let entries = invariants::dictionary_entries(column.column_descr(), dictionary).unwrap();
    assert_eq!(entries.len(), 2);
    let stats = column.statistics().unwrap();
    assert_eq!(stats.min_bytes_opt(), Some(&b"a"[..]));
    assert_eq!(stats.max_bytes_opt(), Some(&b"b"[..]));
    assert_eq!(stats.null_count_opt(), Some(2));
    let errs = compare_with_reference(&schema, &[batch], &WriterProperties::default());
    assert!(not_info(&errs).is_empty(), "{errs:?}");
}

/// `values` as runs of 1 to 20 rows each, with run ends of `R`.
fn runs<R: RunEndIndexType>(values: &ArrayRef, rng: &mut StdRng) -> ArrayRef
where
    R::Native: TryFrom<usize>,
{
    let mut ends: Vec<R::Native> = vec![];
    let mut end = 0usize;
    for _ in 0..values.len() {
        end += rng.random_range(1..20);
        ends.push(R::Native::try_from(end).ok().unwrap());
    }

    let ends = PrimitiveArray::<R>::from_iter_values(ends);
    Arc::new(RunArray::<R>::try_new(&ends, values.as_ref()).unwrap())
}

#[test]
fn run_end_encoded_arrays_match_the_reference() {
    let mut rng = rng(7);
    let mut failures = vec![];
    for (i, value_type) in value_types().into_iter().enumerate() {
        // `parquet`'s reader reads run-end encoded columns back as their
        // values, so only what both writers store is compared
        let values = entries(&value_type, 400, 150, true, &mut rng);
        let array = match i % 3 {
            0 => runs::<Int16Type>(&values, &mut rng),
            1 => runs::<Int32Type>(&values, &mut rng),
            _ => runs::<Int64Type>(&values, &mut rng),
        };

        for nested in [false, true] {
            let column = match nested {
                true => listed(array.slice(3, array.len() - 10), &mut rng),
                false => array.slice(3, array.len() - 10),
            };

            let schema = Arc::new(Schema::new(vec![Field::new(
                "c",
                column.data_type().clone(),
                true,
            )]));

            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();
            let batches = helpers::split_lens(&batch, &[700, 1, 2000]);

            for dictionary in ["kept", "fallback", "disabled"] {
                let props = props(i, dictionary);
                let ctx = format!("{value_type} nested={nested} {dictionary}");
                let errs = compare_physical(&schema, &batches, &props);
                failures.extend(not_info(&errs).into_iter().map(|e| format!("{ctx}: {e}")));
            }
        }
    }

    for f in failures.iter().take(30) {
        eprintln!("{f}");
    }

    assert!(failures.is_empty(), "{} failures", failures.len());
}

#[test]
fn null_columns_match_the_reference() {
    let mut rng = rng(8);
    let nulls: ArrayRef = Arc::new(NullArray::new(5000));

    for nested in [false, true] {
        let column = match nested {
            true => listed(Arc::clone(&nulls), &mut rng),
            false => Arc::clone(&nulls),
        };

        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            column.data_type().clone(),
            true,
        )]));

        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();
        let batches = helpers::split_lens(&batch, &[999, 1, 3000]);

        for i in 0..4 {
            let props = props(i, "kept");
            let errs = compare_with_reference(&schema, &batches, &props);
            assert!(not_info(&errs).is_empty(), "nested={nested} {i}: {errs:?}");
        }
    }
}

/// What differs between the par1 files `a` and `b` in their column
/// chunks: the bytes of each chunk (its pages, their headers and so their
/// boundaries), its statistics and its page index.
fn chunk_differences(a: &bytes::Bytes, b: &bytes::Bytes) -> Vec<String> {
    use parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataReader};

    let meta = |f: &bytes::Bytes| {
        ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Optional)
            .parse_and_finish(f)
            .unwrap()
    };

    let (ma, mb) = (meta(a), meta(b));
    let mut errs = vec![];

    if ma.num_row_groups() != mb.num_row_groups() {
        return vec![format!(
            "{} vs {} row groups",
            ma.num_row_groups(),
            mb.num_row_groups()
        )];
    }

    for rg in 0..ma.num_row_groups() {
        let (ra, rb) = (ma.row_group(rg), mb.row_group(rg));

        for c in 0..ra.num_columns() {
            let (ca, cb) = (ra.column(c), rb.column(c));
            let bytes = |f: &bytes::Bytes, (start, len): (u64, u64)| {
                f.slice(start as usize..(start + len) as usize)
            };

            if bytes(a, ca.byte_range()) != bytes(b, cb.byte_range()) {
                errs.push(format!("rg {rg} column {c}: chunk bytes differ"));
            }

            if ca.statistics() != cb.statistics() {
                errs.push(format!(
                    "rg {rg} column {c}: statistics {:?} vs {:?}",
                    ca.statistics(),
                    cb.statistics()
                ));
            }

            let index = |m: &parquet::file::metadata::ParquetMetaData| {
                let index = m.page_index_for_row_group(rg);
                format!("{:?} {:?}", index.column_index(c), index.offset_index(c))
            };

            if index(&ma) != index(&mb) {
                errs.push(format!("rg {rg} column {c}: page indexes differ"));
            }
        }
    }

    errs
}

/// The differences between writing `batches` and writing their values cast
/// to the types without dictionaries, both with this writer.
fn differences_from_plain(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    props: &WriterProperties,
) -> Vec<String> {
    let plain = helpers::schema_without_dictionaries(schema);
    let cast: Vec<RecordBatch> = batches
        .iter()
        .map(|b| helpers::cast_batch(b, &plain))
        .collect();
    let keyed = helpers::write_new(schema, batches, Some(props.clone()));
    let values = helpers::write_new(&plain, &cast, Some(props.clone()));
    chunk_differences(&keyed, &values)
}

/// Dictionary input writes the pages, statistics and page index of its
/// values written as they are: for every key type, with null keys, null and
/// unreferenced entries, slices of one dictionary and dictionaries that
/// change between batches and within a page, as the Parquet dictionary is
/// kept, falls back or is disabled.
#[test]
fn dictionary_arrays_write_what_their_values_write() {
    let mut rng = rng(9);
    let mut failures = vec![];
    let mut i = 0usize;

    for value_type in value_types() {
        for key in key_types() {
            for shape in [Shape::Shared, Shape::Changing, Shape::Distinct] {
                for dictionary in ["kept", "fallback", "disabled"] {
                    for nested in [false, true] {
                        i += 1;

                        if !full() && !i.is_multiple_of(3) && key != DataType::Int32 {
                            continue;
                        }

                        let (schema, batches) = batches(&key, &value_type, shape, nested, &mut rng);
                        let props = props(i, dictionary)
                            .into_builder()
                            .set_write_page_header_statistics(i.is_multiple_of(2))
                            .build();
                        let ctx = format!("{key} {value_type} {shape:?} {dictionary} {nested}");
                        let errs = differences_from_plain(&schema, &batches, &props);
                        failures.extend(errs.into_iter().map(|e| format!("{ctx}: {e}")));
                    }
                }
            }
        }
    }

    for f in failures.iter().take(30) {
        eprintln!("{f}");
    }

    assert!(failures.is_empty(), "{} failures", failures.len());
}

/// Entries no row refers to, here the extremes of their type, reach neither
/// the page nor the chunk statistics.
#[test]
fn unreferenced_entries_reach_no_statistics() {
    let entries: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![i64::MIN, 5, -3, i64::MAX, 7])),
        Arc::new(Int8Array::from(vec![i8::MIN, 5, -3, i8::MAX, 7])),
        Arc::new(UInt32Array::from(vec![0, 5, 3, u32::MAX, 1 << 31])),
        Arc::new(UInt64Array::from(vec![0, 5, 3, u64::MAX, 1 << 63])),
        Arc::new(
            Decimal128Array::from(vec![-(10i128.pow(37)), 5, -3, 10i128.pow(37), 7])
                .with_precision_and_scale(38, 0)
                .unwrap(),
        ),
        Arc::new(
            FixedSizeBinaryArray::try_from_iter(
                [[0u8; 3], [1, 2, 3], [0, 9, 9], [255; 3], [7, 0, 0]].iter(),
            )
            .unwrap(),
        ),
        Arc::new(StringArray::from(vec!["", "m", "c", "\u{10FFFF}", "q"])),
        Arc::new(Float64Array::from(vec![
            f64::NEG_INFINITY,
            5.0,
            f64::NAN,
            -3.0,
            7.0,
        ])),
    ];

    for values in entries {
        for key in key_types() {
            // Rows refer to the entries 1, 2 and 4, some through null keys
            let ids = [Some(1), None, Some(2), Some(4), Some(1), None, Some(4)];
            let keys: Vec<Option<u64>> = (0..3000).map(|r| ids[r % ids.len()]).collect();
            let keys = array_of(&key, &keys);
            let data_type =
                DataType::Dictionary(Box::new(key.clone()), Box::new(values.data_type().clone()));
            let data = keys
                .to_data()
                .into_builder()
                .data_type(data_type)
                .child_data(vec![values.to_data()]);
            let array = make_array(data.build().unwrap());
            let field = Field::new("c", array.data_type().clone(), true);
            let schema = Arc::new(Schema::new(vec![field]));
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![array]).unwrap();
            let batches = helpers::split_lens(&batch, &[1000, 7, 1500]);

            for rows in [20_000, 100] {
                let props = WriterProperties::builder()
                    .set_data_page_row_count_limit(rows)
                    .set_write_page_header_statistics(true)
                    .build();
                let errs = differences_from_plain(&schema, &batches, &props);
                assert!(errs.is_empty(), "{key} {}: {errs:?}", values.data_type());
            }
        }
    }
}

/// `values` as runs of 1 to 20 rows with run ends of `R`, and the values of
/// its rows.
fn runs_and_rows<R: RunEndIndexType>(values: &ArrayRef, rng: &mut StdRng) -> (ArrayRef, ArrayRef)
where
    R::Native: TryFrom<usize>,
{
    let mut ends: Vec<R::Native> = vec![];
    let mut rows: Vec<u32> = vec![];

    for i in 0..values.len() {
        rows.extend(std::iter::repeat_n(i as u32, rng.random_range(1..20)));
        ends.push(R::Native::try_from(rows.len()).ok().unwrap());
    }

    let ends = PrimitiveArray::<R>::from_iter_values(ends);
    let runs = RunArray::<R>::try_new(&ends, values.as_ref()).unwrap();
    let rows = arrow::compute::take(values.as_ref(), &UInt32Array::from(rows), None).unwrap();
    (Arc::new(runs), rows)
}

/// Run-end encoded input, which is written as a dictionary of its values,
/// writes what its values write.
#[test]
fn run_end_encoded_arrays_write_what_their_values_write() {
    let mut rng = rng(10);

    for (i, value_type) in value_types().into_iter().enumerate() {
        let values = entries(&value_type, 400, 150, true, &mut rng);
        let (runs, rows) = match i % 3 {
            0 => runs_and_rows::<Int16Type>(&values, &mut rng),
            1 => runs_and_rows::<Int32Type>(&values, &mut rng),
            _ => runs_and_rows::<Int64Type>(&values, &mut rng),
        };

        let len = runs.len() - 10;
        let one = |column: ArrayRef| {
            let field = Field::new("c", column.data_type().clone(), true);
            let schema = Arc::new(Schema::new(vec![field]));
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();
            (schema, helpers::split_lens(&batch, &[700, 1, 2000]))
        };

        let (schema, batches) = one(runs.slice(3, len));
        let (plain, plain_batches) = one(rows.slice(3, len));

        for dictionary in ["kept", "fallback", "disabled"] {
            let props = props(i, dictionary);
            let keyed = helpers::write_new(&schema, &batches, Some(props.clone()));
            let values = helpers::write_new(&plain, &plain_batches, Some(props));
            let errs = chunk_differences(&keyed, &values);
            assert!(errs.is_empty(), "{value_type} {dictionary}: {errs:?}");
        }
    }
}
