//! Nested columns: structs, lists and maps, in any nesting, with leaves of
//! every kind, written by both writers. Each file must read back to the
//! input and to the reference's data and Arrow schema, have the levels and
//! values of the reference's file, the same chunk statistics, null counts
//! and level histograms, and hold its invariants (see `invariants`).

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::*;
use bytes::Bytes;
use helpers::flba::drawn_ids;
use helpers::nested::{LeafGen, Shape, random_array, random_type};
use helpers::*;
use invariants::reference::{compare_with_reference, not_info, run_seeds};
use par1_compat::{ColumnEncoder, FileWriter, LeafColumn};
use parquet::basic::{Compression, Encoding};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use rand::RngExt;
use rand::rngs::StdRng;

/// The leaf types of the shape tests: every kind of value encoder.
fn leaf_types() -> Vec<DataType> {
    use DataType::*;

    vec![
        Int32,
        Int64,
        Int8,
        UInt64,
        Float64,
        Date64,
        Decimal128(9, 2),
        Utf8,
        LargeBinary,
        Utf8View,
        BinaryView,
        Boolean,
        Decimal128(38, 10),
        FixedSizeBinary(16),
        Float16,
    ]
}

fn item(data_type: DataType, nullable: bool) -> FieldRef {
    Arc::new(Field::new_list_field(data_type, nullable))
}

fn fields(f: Vec<Field>) -> Fields {
    f.into()
}

fn map_of(key: DataType, value: DataType, value_nullable: bool) -> DataType {
    let entries = Field::new(
        "entries",
        DataType::Struct(fields(vec![
            Field::new("keys", key, false),
            Field::new("values", value, value_nullable),
        ])),
        false,
    );

    DataType::Map(Arc::new(entries), false)
}

/// Nested types around the leaf type `t`, each with whether its field is
/// nullable.
fn shapes(t: &DataType) -> Vec<(&'static str, DataType, bool)> {
    use DataType::*;
    let t = || t.clone();
    let st = || {
        Struct(fields(vec![
            Field::new("a", t(), false),
            Field::new("b", t(), true),
        ]))
    };

    vec![
        ("struct_req", st(), false),
        ("struct_opt", st(), true),
        (
            "struct_nested",
            Struct(fields(vec![
                Field::new("s", Struct(fields(vec![Field::new("x", t(), true)])), true),
                Field::new("y", t(), false),
            ])),
            true,
        ),
        ("list_opt", List(item(t(), true)), true),
        ("list_req", List(item(t(), false)), false),
        ("large_list", LargeList(item(t(), true)), true),
        ("fixed_list", FixedSizeList(item(t(), true), 3), true),
        (
            "list_struct",
            List(item(
                Struct(fields(vec![
                    Field::new("a", t(), true),
                    Field::new("n", Int32, false),
                ])),
                true,
            )),
            true,
        ),
        (
            "struct_list",
            Struct(fields(vec![
                Field::new("l", List(item(t(), true)), true),
                Field::new("x", Int64, true),
            ])),
            true,
        ),
        (
            "list3",
            List(item(List(item(List(item(t(), true)), true)), false)),
            true,
        ),
        ("map", map_of(Utf8, t(), true), true),
        ("map_key", map_of(t(), Int64, false), true),
    ]
}

/// Leaves of `cardinality` distinct values (unique if `None`), with
/// `null_density` nulls where nullable.
fn leaves(
    cardinality: Option<usize>,
    null_density: f64,
) -> impl FnMut(&mut StdRng, &DataType, usize, bool) -> ArrayRef {
    move |rng, dt, len, nullable| {
        let density = if nullable { null_density } else { 0.0 };
        let ids: Vec<Option<u64>> = match cardinality {
            Some(c) => drawn_ids(len, density, c, rng),
            None => (0..len)
                .map(|_| {
                    let id = rng.random::<u64>() >> 8;
                    (!rng.random_bool(density)).then_some(id)
                })
                .collect(),
        };

        array_of(dt, &ids)
    }
}

fn schema1(name: &str, data_type: DataType, nullable: bool) -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new(name, data_type, nullable)]))
}

/// The failures of writing `batches` with both writers, see the module
/// documentation.
fn check(schema: &SchemaRef, batches: &[RecordBatch], props: &WriterProperties) -> Vec<String> {
    compare_with_reference(schema, batches, props)
        .into_iter()
        .filter(|e| !e.contains("INFO"))
        .collect()
}

fn assert_ok(ctx: &str, errs: Vec<String>) {
    assert!(errs.is_empty(), "{ctx}: {errs:#?}");
}

fn random_batches(
    rng: &mut StdRng,
    schema: &SchemaRef,
    rows: usize,
    shape: &Shape,
    leaf: &mut LeafGen<'_>,
) -> Vec<RecordBatch> {
    let columns = schema
        .fields()
        .iter()
        .map(|f| random_array(rng, f, rows, shape, leaf))
        .collect();

    let batch = RecordBatch::try_new(Arc::clone(schema), columns).unwrap();

    // Uneven batches, which pages and row groups span
    split_lens(&batch, &[rows / 3 + 1, 7, rows])
}

fn property_sets() -> Vec<(&'static str, WriterProperties)> {
    vec![
        ("default", WriterProperties::default()),
        (
            "v2_snappy_small",
            WriterProperties::builder()
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .set_compression(Compression::SNAPPY)
                .set_data_page_row_count_limit(100)
                .set_data_page_size_limit(1000)
                .set_max_row_group_row_count(Some(700))
                .set_write_page_header_statistics(true)
                .build(),
        ),
        (
            "plain_snappy",
            WriterProperties::builder()
                .set_dictionary_enabled(false)
                .set_compression(Compression::SNAPPY)
                .set_statistics_enabled(EnabledStatistics::Chunk)
                .build(),
        ),
        (
            "fallback",
            WriterProperties::builder()
                .set_dictionary_page_size_limit(200)
                .set_data_page_row_count_limit(333)
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .build(),
        ),
    ]
}

#[test]
fn shapes_of_every_leaf_kind_match_the_reference() {
    let mut rng = rng(1);
    for leaf_type in leaf_types() {
        for (name, data_type, nullable) in shapes(&leaf_type) {
            let schema = schema1("c", data_type, nullable);

            for (pname, props) in property_sets() {
                let shape = Shape::default();
                let mut leaf = leaves(Some(40), 0.2);
                let batches = random_batches(&mut rng, &schema, 1500, &shape, &mut leaf);
                let ctx = format!("{name} of {leaf_type}, {pname}");
                assert_ok(&ctx, check(&schema, &batches, &props));
            }
        }
    }
}

/// The encodings of the first column of each row group.
fn encodings(file: &Bytes) -> Vec<Vec<Encoding>> {
    read_full_metadata(file)
        .row_groups()
        .iter()
        .map(|rg| {
            let mut e: Vec<Encoding> = rg.column(0).encodings().collect();
            e.sort_by_key(|e| *e as i32);
            e
        })
        .collect()
}

#[test]
fn dictionary_outcomes_match_the_reference() {
    use DataType::*;
    let mut rng = rng(2);
    let types = [
        ("list_i64", List(item(Int64, true)), true),
        ("list_str", List(item(Utf8, true)), false),
        ("map_str_i64", map_of(Utf8, Int64, true), true),
        (
            "list_struct",
            List(item(
                Struct(fields(vec![
                    Field::new("f", FixedSizeBinary(16), true),
                    Field::new("b", Boolean, true),
                    Field::new("v", BinaryView, false),
                ])),
                true,
            )),
            true,
        ),
    ];

    for (name, data_type, nullable) in types {
        let schema = schema1("c", data_type, nullable);

        for scenario in DICTIONARY_SCENARIOS {
            for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
                for codec in [Compression::UNCOMPRESSED, Compression::SNAPPY] {
                    let (cardinality, rows, mut b) = match scenario {
                        Scenario::Kept => (Some(50), 4000, WriterProperties::builder()),
                        Scenario::Disabled => (
                            Some(50),
                            4000,
                            WriterProperties::builder().set_dictionary_enabled(false),
                        ),
                        Scenario::Abandoned => (None, 12_000, WriterProperties::builder()),
                        _ => (
                            Some(3000),
                            4000,
                            WriterProperties::builder()
                                .set_dictionary_page_size_limit(400)
                                .set_data_page_row_count_limit(1000),
                        ),
                    };
                    b = b.set_writer_version(version).set_compression(codec);
                    let props = b.build();
                    let shape = Shape {
                        gaps: 0.0,
                        long: 0.0,
                        null_density: Some(0.1),
                        ..Shape::default()
                    };
                    let mut leaf = leaves(cardinality, 0.1);
                    let batches = random_batches(&mut rng, &schema, rows, &shape, &mut leaf);
                    let ctx = format!("{name} {scenario:?} {version:?} {codec}");
                    assert_ok(&ctx, check(&schema, &batches, &props));
                    let new = write_new(&schema, &batches, Some(props.clone()));
                    let old = write_old(&schema, &batches, Some(props.clone()));
                    // Booleans have no dictionary
                    let has_dict = |f: &Bytes| {
                        read_full_metadata(f).row_groups().iter().all(|rg| {
                            rg.columns().iter().all(|c| {
                                c.column_type() == parquet::basic::Type::BOOLEAN
                                    || c.dictionary_page_offset().is_some()
                            })
                        })
                    };
                    match scenario {
                        Scenario::Kept => {
                            assert!(has_dict(&new), "{ctx}");
                            assert_eq!(encodings(&old), encodings(&new), "{ctx}");
                        }
                        Scenario::Disabled => {
                            assert!(has_dictionary(&new).iter().all(|d| !d), "{ctx}");
                            assert_eq!(encodings(&old), encodings(&new), "{ctx}");
                        }
                        // The reference keeps its dictionary, which this writer
                        // abandons for mostly distinct values
                        Scenario::Abandoned => {
                            let meta = read_full_metadata(&new);
                            let c = meta.row_group(0).column(0);
                            assert!(
                                c.dictionary_page_offset().is_none(),
                                "{ctx}: {:?}",
                                c.page_encoding_stats()
                            );
                        }
                        _ => {
                            let meta = read_full_metadata(&new);
                            let c = meta.row_group(0).column(0);
                            let pages = c.page_encoding_stats().unwrap();
                            let kinds: Vec<Encoding> = pages.iter().map(|p| p.encoding).collect();
                            let fallback = match (version, c.column_type()) {
                                (WriterVersion::PARQUET_1_0, _) => Encoding::PLAIN,
                                (_, parquet::basic::Type::INT64) => Encoding::DELTA_BINARY_PACKED,
                                _ => Encoding::DELTA_BYTE_ARRAY,
                            };
                            assert_eq!(kinds[0], Encoding::PLAIN, "{ctx}");
                            assert!(
                                kinds.contains(&Encoding::RLE_DICTIONARY),
                                "{ctx}: {kinds:?}"
                            );
                            assert!(kinds[1..].contains(&fallback), "{ctx}: {kinds:?}");
                        }
                    }
                }
            }
        }
    }
}

/// Writes `batches` with this writer, or the error.
fn try_new(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    props: &WriterProperties,
) -> Result<Bytes, String> {
    invariants::reference::try_write_new(schema, batches, props.clone())
}

#[test]
fn files_do_not_depend_on_batch_splits() {
    let mut rng = rng(3);
    let leaves_of = [
        DataType::Int64,
        DataType::Utf8,
        DataType::Boolean,
        DataType::FixedSizeBinary(5),
    ];

    for case in 0..120 {
        let data_type = random_type(&mut rng, 3, &leaves_of);
        let schema = schema1("c", data_type, rng.random_bool(0.7));
        let props = WriterProperties::builder()
            .set_data_page_row_count_limit(pick(&mut rng, &[1, 3, 50, 20_000]))
            .set_data_page_size_limit(pick(&mut rng, &[1, 100, 2000, 1 << 20]))
            .set_dictionary_page_size_limit(pick(&mut rng, &[10, 1000, 1 << 20]))
            .set_dictionary_enabled(rng.random_bool(0.7))
            .set_writer_version(pick(
                &mut rng,
                &[WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0],
            ))
            .set_max_row_group_row_count(pick(&mut rng, &[None, Some(400)]))
            .build();

        let mut leaf = leaves(pick(&mut rng, &[Some(5), Some(500), None]), 0.2);
        let shape = Shape::default();
        let rows = rng.random_range(0..2500);
        let column = random_array(&mut rng, schema.field(0), rows, &shape, &mut leaf);
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();
        let one = try_new(&schema, std::slice::from_ref(&batch), &props).unwrap();

        for lens in [&[1][..], &[7, 1, 300], &[rows / 2 + 1]] {
            let split = split_lens(&batch, lens);
            let file = try_new(&schema, &split, &props).unwrap();

            if one != file {
                let pages = |f: &Bytes| {
                    let meta = invariants::read_metadata(f);

                    (0..meta.num_row_groups())
                        .map(|rg| {
                            let pi = meta.page_index_for_row_group(rg);

                            (0..meta.row_group(rg).num_columns())
                                .map(|c| {
                                    let col = meta.row_group(rg).column(c);
                                    let locs = pi.offset_index(c).map(|o| {
                                        o.page_locations
                                            .iter()
                                            .map(|l| l.first_row_index)
                                            .collect::<Vec<_>>()
                                    });

                                    (col.dictionary_page_offset().is_some(), locs)
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                };

                let (a, b) = (pages(&one), pages(&file));
                let mut diffs = vec![];
                for (rg, (x, y)) in a.iter().zip(&b).enumerate() {
                    for (c, (p, q)) in x.iter().zip(y).enumerate() {
                        if p != q {
                            let (p1, q1) = (
                                p.1.clone().unwrap_or_default(),
                                q.1.clone().unwrap_or_default(),
                            );

                            let i = (0..p1.len().min(q1.len()))
                                .find(|&i| p1[i] != q1[i])
                                .unwrap_or(0);

                            let lo = i.saturating_sub(2);

                            diffs.push(format!(
                                "rg {rg} col {c}: dict {} {}; at page {i}: {:?} vs {:?}",
                                p.0,
                                q.0,
                                &p1[lo..(i + 3).min(p1.len())],
                                &q1[lo..(i + 3).min(q1.len())]
                            ));
                        }
                    }
                }

                panic!(
                    "case {case}: {schema:?} split {lens:?} page limit {:?} dict {}\n{diffs:#?}",
                    props.data_page_size_limit(),
                    props.dictionary_page_size_limit()
                );
            }
        }

        assert_ok(&format!("case {case}"), check(&schema, &[batch], &props));
    }
}

/// `List<Int64>` with `rows` lists of `len(i)` elements, null where
/// `null(i)`.
fn list_i64(rows: usize, len: impl Fn(usize) -> usize, null: impl Fn(usize) -> bool) -> ArrayRef {
    let mut b = ListBuilder::new(Int64Builder::new());
    for i in 0..rows {
        if null(i) {
            b.append_null();
            continue;
        }

        for j in 0..len(i) {
            b.values()
                .append_option((j % 7 != 3).then_some((i * 31 + j) as i64));
        }

        b.append(true);
    }

    Arc::new(b.finish())
}

#[test]
fn rows_larger_than_a_page_are_written_whole() {
    let column = list_i64(
        50,
        |i| if i == 20 { 200_000 } else { i % 4 },
        |i| i % 9 == 1,
    );

    let schema = schema1("l", column.data_type().clone(), true);
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();

    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        for dictionary in [false, true] {
            let props = WriterProperties::builder()
                .set_writer_version(version)
                .set_dictionary_enabled(dictionary)
                .set_data_page_size_limit(1000)
                .set_data_page_row_count_limit(10)
                .build();

            assert_ok(
                "huge row",
                check(&schema, std::slice::from_ref(&batch), &props),
            );
            let file = write_new(&schema, std::slice::from_ref(&batch), Some(props));
            let meta = invariants::read_metadata(&file);
            let index = meta.page_index_for_row_group(0);
            let rows: Vec<i64> = index
                .offset_index(0)
                .unwrap()
                .page_locations
                .iter()
                .map(|l| l.first_row_index)
                .collect();

            // The page with the huge row ends right after it
            assert!(rows.contains(&21), "{rows:?}");
        }
    }
}

#[test]
fn deep_nesting() {
    use DataType::*;
    let mut rng = rng(4);
    let mut t = Int32;
    for depth in 0..6 {
        t = match depth % 3 {
            0 => List(item(t, true)),
            1 => Struct(fields(vec![
                Field::new("x", t, true),
                Field::new("y", Utf8, depth % 2 == 0),
            ])),
            _ => LargeList(item(t, false)),
        };

        let schema = schema1("deep", t.clone(), true);
        let shape = Shape {
            max_len: 3,
            ..Shape::default()
        };

        let mut leaf = leaves(Some(100), 0.3);
        let batches = random_batches(&mut rng, &schema, 600, &shape, &mut leaf);

        for (pname, props) in property_sets() {
            assert_ok(
                &format!("depth {depth} {pname}"),
                check(&schema, &batches, &props),
            );
        }
    }

    // Lists of lists of lists, every level nullable or not
    for bits in 0..16u32 {
        let n = |b: u32| bits & (1 << b) != 0;
        let t = List(item(List(item(List(item(Int32, n(0))), n(1))), n(2)));
        let schema = schema1("l3", t, n(3));
        let mut leaf = leaves(Some(10), 0.3);
        let batches = random_batches(&mut rng, &schema, 500, &Shape::default(), &mut leaf);
        assert_ok(
            &format!("list3 {bits:04b}"),
            check(&schema, &batches, &WriterProperties::default()),
        );
    }
}

/// A nullable struct of a required and a nullable `Int32`, null at odd
/// rows, whose children have values there.
fn struct_over_values() -> (SchemaRef, ArrayRef) {
    let a = Int32Array::from_iter_values(0..100);
    let b = Int32Array::from_iter((0..100).map(|i| (i % 3 != 0).then_some(i)));
    let f = fields(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, true),
    ]);

    let nulls = NullBuffer::from_iter((0..100).map(|i| i % 2 == 0));
    let s = StructArray::new(f.clone(), vec![Arc::new(a), Arc::new(b)], Some(nulls));
    (schema1("s", DataType::Struct(f), true), Arc::new(s))
}

#[test]
fn null_structs_over_values() {
    let (schema, column) = struct_over_values();
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();
    for (pname, props) in property_sets() {
        assert_ok(pname, check(&schema, std::slice::from_ref(&batch), &props));
    }
}

#[test]
fn nulls_in_required_fields() {
    use DataType::*;
    let props = WriterProperties::default();

    // A required child null where its struct is null is fine
    let f = fields(vec![Field::new("a", Int32, false)]);
    let masked = StructArray::new(
        f.clone(),
        vec![Arc::new(Int32Array::from(vec![Some(1), None, Some(3)]))],
        Some(NullBuffer::from(vec![true, false, true])),
    );

    let schema = schema1("s", Struct(f.clone()), true);
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(masked)]).unwrap();
    assert_ok("masked", check(&schema, &[batch], &props));

    // Under a valid struct it is not: the leaf is rejected when written
    let child: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None, Some(3)]));
    let lenient = fields(vec![Field::new("a", Int32, true)]);
    let array: ArrayRef = Arc::new(StructArray::new(lenient, vec![child], None));
    let strict = Field::new("s", Struct(f.clone()), true);
    let leaves = LeafColumn::compute(&strict, &array).unwrap();
    let mut encoders = writer_encoders(&schema1("s", Struct(f), true), &props);
    let err = encoders[0].write(&leaves[0]).unwrap_err();
    assert!(err.to_string().contains("required field 'a'"), "{err}");

    // A null list where the list is required
    let list = ListArray::new(
        item(Int32, true),
        OffsetBuffer::new(ScalarBuffer::from(vec![0, 1, 1, 2])),
        Arc::new(Int32Array::from(vec![1, 2])),
        Some(NullBuffer::from(vec![true, false, true])),
    );

    let schema = schema1("l", list.data_type().clone(), false);
    let batch = RecordBatch::try_new_with_options(
        Arc::clone(&schema),
        vec![Arc::new(list)],
        &RecordBatchOptions::new(),
    );

    if let Ok(batch) = batch {
        assert!(try_new(&schema, &[batch], &props).is_err());
    }
}

#[test]
fn lists_with_unreferenced_slots_and_offsets() {
    // Child slots before, between (under null lists) and after the lists,
    // and a list array sliced out of a longer one
    let values = Int64Array::from_iter_values(0..40);
    let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![3, 5, 9, 9, 12, 20, 21, 30]));
    let nulls = NullBuffer::from(vec![true, false, true, true, false, true, true]);
    let list = ListArray::new(
        item(DataType::Int64, false),
        offsets,
        Arc::new(values),
        Some(nulls),
    );

    let schema = schema1("l", list.data_type().clone(), true);

    for (start, len) in [(0, 7), (1, 5), (3, 2), (6, 1), (2, 0)] {
        let column: ArrayRef = Arc::new(list.slice(start, len));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();

        for (pname, props) in property_sets() {
            assert_ok(
                &format!("{start}+{len} {pname}"),
                check(&schema, std::slice::from_ref(&batch), &props),
            );
        }
    }
}

#[test]
fn empty_and_all_null_columns() {
    use DataType::*;
    let types = [
        List(item(Int32, true)),
        map_of(Utf8, Float64, true),
        Struct(fields(vec![Field::new("x", List(item(Utf8, true)), true)])),
        FixedSizeList(item(Boolean, true), 0),
    ];

    for t in types {
        let schema = schema1("c", t.clone(), true);

        for rows in [0, 1, 5000] {
            let column = new_null_array(&t, rows);
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();

            for (pname, props) in property_sets() {
                assert_ok(
                    &format!("{t} {rows} {pname}"),
                    check(&schema, std::slice::from_ref(&batch), &props),
                );
            }
        }

        let empty = list_i64(300, |_| 0, |_| false);
        let schema = schema1("e", empty.data_type().clone(), false);
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![empty]).unwrap();

        assert_ok(
            "empty lists",
            check(&schema, &[batch], &WriterProperties::default()),
        );
    }
}

#[test]
fn several_columns_and_row_groups() {
    use DataType::*;
    let mut rng = rng(5);
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", Int64, true),
        Field::new("l", List(item(Utf8, true)), true),
        Field::new(
            "s",
            Struct(fields(vec![
                Field::new("a", Int32, true),
                Field::new("m", map_of(Utf8, Int64, true), true),
            ])),
            true,
        ),
        Field::new("f", FixedSizeList(item(Float32, true), 2), false),
    ]));

    let mut leaf = leaves(Some(300), 0.1);
    let batches = random_batches(&mut rng, &schema, 6000, &Shape::default(), &mut leaf);

    for max_rows in [None, Some(1), Some(999)] {
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(max_rows)
            .set_data_page_row_count_limit(512)
            .build();

        let batches = if max_rows == Some(1) {
            &batches[..1]
        } else {
            &batches[..]
        };

        assert_ok(&format!("{max_rows:?}"), check(&schema, batches, &props));
    }
}

#[test]
fn column_encoders_write_nested_leaves() {
    use DataType::*;
    let mut rng = rng(6);
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "l",
            List(item(
                Struct(fields(vec![
                    Field::new("a", Int32, true),
                    Field::new("b", Utf8, true),
                ])),
                true,
            )),
            true,
        ),
        Field::new("m", map_of(Utf8, Int64, true), true),
    ]));

    let mut leaf = leaves(Some(30), 0.1);
    let batch = random_batches(&mut rng, &schema, 3000, &Shape::default(), &mut leaf);
    let batch = concat(&schema, &batch);
    let props = WriterProperties::builder()
        .set_data_page_row_count_limit(100)
        .build();

    let mut out = Vec::new();
    let mut writer =
        FileWriter::try_new(&mut out, Arc::clone(&schema), Some(props.clone())).unwrap();
    let mut encoders: Vec<ColumnEncoder> = writer.column_encoders().unwrap();
    assert_eq!(encoders.len(), 4);

    for rows in [0..1000, 1000..3000] {
        let part = batch.slice(rows.start, rows.len());
        let leaves: Vec<LeafColumn> = schema
            .fields()
            .iter()
            .zip(part.columns())
            .flat_map(|(f, c)| LeafColumn::compute(f, c).unwrap())
            .collect();

        assert_eq!(leaves.len(), 4);
        assert!(leaves.iter().all(|l| l.len() == rows.len()));
        writer.start_row_group().unwrap();

        for (encoder, leaf) in encoders.iter_mut().zip(&leaves) {
            encoder.write(leaf).unwrap();
            let mut chunk = encoder.finish_chunk().unwrap();
            writer.append_chunk(&mut chunk).unwrap();
            encoder.recycle(chunk);
        }

        writer.close_row_group().unwrap();
    }

    writer.close().unwrap();
    let file = Bytes::from(out);
    let (data, _) = read(&file);
    assert_eq!(data, batch);
    assert_eq!(
        invariants::failures(&file, Some(&props)),
        Vec::<String>::new()
    );

    // A leaf of another column is rejected
    let leaves = LeafColumn::compute(schema.field(1), batch.column(1)).unwrap();
    let mut encoders = writer_encoders(&schema, &props);
    assert!(encoders[0].write(&leaves[0]).is_err());
}

fn writer_encoders(schema: &SchemaRef, props: &WriterProperties) -> Vec<ColumnEncoder> {
    FileWriter::try_new(Vec::new(), Arc::clone(schema), Some(props.clone()))
        .unwrap()
        .column_encoders()
        .unwrap()
}

/// Random nested schemas and properties, as the fuzz test runs them, with
/// shorter cases.
#[test]
fn random_nested_files() {
    let start = helpers::seed(0);

    run_seeds(start, helpers::num_cases(30), |seed| {
        let mut rng = rng(1000 + seed);
        let leaves_of = leaf_types();
        let ncols = rng.random_range(1..3);
        let fields: Vec<Field> = (0..ncols)
            .map(|i| {
                Field::new(
                    format!("c{i}"),
                    random_type(&mut rng, 3, &leaves_of),
                    rng.random_bool(0.6),
                )
            })
            .collect();

        let schema = Arc::new(Schema::new(fields));
        let (_, props) = property_sets().swap_remove(rng.random_range(0..4));
        let mut leaf = leaves(pick(&mut rng, &[Some(3), Some(200), None]), 0.2);
        let rows = rng.random_range(0..2000);
        let batches = random_batches(&mut rng, &schema, rows, &Shape::default(), &mut leaf);
        let errs = compare_with_reference(&schema, &batches, &props);
        not_info(&errs).into_iter().cloned().collect()
    });
}

/// `n` list views of `values`, in any order and overlapping, some null with
/// slots of their own, of offsets `O`.
fn list_views<O: OffsetSizeTrait>(
    rng: &mut StdRng,
    item: FieldRef,
    values: ArrayRef,
    n: usize,
) -> ArrayRef {
    let m = values.len();
    let mut offsets = Vec::with_capacity(n);
    let mut sizes = Vec::with_capacity(n);
    let mut valid = Vec::with_capacity(n);
    for _ in 0..n {
        let start = rng.random_range(0..=m);
        let size = rng.random_range(0..=(m - start).min(5));
        offsets.push(O::usize_as(start));
        sizes.push(O::usize_as(size));
        valid.push(!rng.random_bool(0.1));
    }

    Arc::new(
        GenericListViewArray::<O>::try_new(
            item,
            offsets.into(),
            sizes.into(),
            values,
            Some(NullBuffer::from(valid)),
        )
        .unwrap(),
    )
}

/// List views, of every kind of leaf, as columns and nested in lists and
/// structs, read back alike from both writers' files.
#[test]
fn list_views_match_the_reference() {
    use DataType::*;
    let mut rng = rng(41);
    let mut errs = vec![];
    for t in leaf_types() {
        for nullable in [true, false] {
            let mut leaf = leaves(Some(30), 0.2);
            let values = leaf(&mut rng, &t, 3000, nullable);
            let views = list_views::<i32>(
                &mut rng,
                item(t.clone(), nullable),
                Arc::clone(&values),
                2000,
            );

            let large = list_views::<i64>(&mut rng, item(t.clone(), nullable), values, 2000);
            let structs: ArrayRef = Arc::new(StructArray::new(
                fields(vec![Field::new("l", large.data_type().clone(), true)]),
                vec![Arc::clone(&large)],
                None,
            ));

            let outer: ArrayRef = Arc::new(ListArray::new(
                item(views.data_type().clone(), true),
                OffsetBuffer::from_lengths((0..500).map(|i| i % 5)),
                views.slice(0, 1000),
                None,
            ));

            let inner_struct = Struct(fields(vec![Field::new("a", t.clone(), nullable)]));
            let child: ArrayRef = Arc::new(StructArray::new(
                fields(vec![Field::new("a", t.clone(), nullable)]),
                vec![leaf(&mut rng, &t, 800, nullable)],
                None,
            ));

            let view_structs = list_views::<i32>(&mut rng, item(inner_struct, true), child, 1500);

            for (name, column) in [
                ("view", views.slice(7, 1900)),
                ("large", large),
                ("struct", structs),
                ("list_of_views", outer),
                ("view_of_structs", view_structs),
            ] {
                let schema = schema1("c", column.data_type().clone(), true);
                let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();
                for props in [
                    WriterProperties::builder()
                        .set_data_page_row_count_limit(300)
                        .build(),
                    WriterProperties::builder()
                        .set_dictionary_enabled(false)
                        .set_writer_version(WriterVersion::PARQUET_2_0)
                        .build(),
                ] {
                    let half = batch.num_rows() / 2;
                    let batches = [
                        batch.slice(0, half),
                        batch.slice(half, batch.num_rows() - half),
                    ];
                    for e in check(&schema, &batches, &props) {
                        errs.push(format!("{t} {nullable} {name}: {e}"));
                    }
                }
            }
        }
    }

    assert!(
        errs.is_empty(),
        "{} errors:\n{}",
        errs.len(),
        errs[..errs.len().min(20)].join("\n")
    );
}
