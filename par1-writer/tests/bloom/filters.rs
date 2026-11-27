//! Bloom filters: for every type family, flat and nested, required and
//! nullable, under each dictionary outcome, writer version and filter
//! position, the filters hold every value of their chunk, mostly reject
//! other values, pass the invariant checks (which rebuild each filter from
//! the chunk's values as `parquet` does) and have the bitsets of the
//! reference writer's filters for the same rows.

use crate::helpers;
use crate::helpers::invariants;

use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use helpers::cases::{DICTIONARY_SCENARIOS, Scenario, array_of, schema_of, split_lens};
use helpers::compare::{Reuse, write_row_groups};
use helpers::flba::flba_types;
use helpers::nested::{Shape, random_array};
use helpers::{rng, supported_types, write_new, write_old};
use invariants::reference::{bloom_filters as filters, compare_bloom_filters};
use invariants::{bitset, chunk_plain_values, failures};
use parquet::file::properties::{
    BloomFilterPosition, BloomFilterProperties, WriterProperties, WriterVersion,
};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::schema::types::ColumnPath;
use rand::RngExt;
use rand::rngs::StdRng;

/// Every flat type the writer supports, booleans and fixed-length byte
/// arrays included.
fn types() -> Vec<DataType> {
    let mut types = supported_types();
    types.push(DataType::Boolean);
    types.extend(flba_types());
    types
}

/// The bloom filter settings of a case.
#[derive(Debug, Clone, Copy)]
struct Bloom {
    ndv: Option<u64>,
    fpp: f64,
    position: BloomFilterPosition,
    for_dictionary_chunks: bool,
    /// Distinct counts too.
    distinct: bool,
}

impl Bloom {
    fn apply(self, props: WriterProperties) -> WriterProperties {
        let mut b = props
            .into_builder()
            .set_bloom_filter_enabled(true)
            .set_bloom_filter_fpp(self.fpp)
            .set_bloom_filter_position(self.position)
            .set_bloom_filter_for_dictionary_encoded_chunks(self.for_dictionary_chunks)
            .set_write_row_group_number_distinct_values(self.distinct);

        if let Some(ndv) = self.ndv {
            b = b.set_bloom_filter_max_ndv(ndv);
        }

        b.build()
    }

    fn of(i: usize) -> Self {
        Self {
            ndv: [None, Some(1000), Some(50_000), Some(3)][i % 4],
            fpp: [0.05, 0.01, 0.2][i % 3],
            position: match i % 2 {
                0 => BloomFilterPosition::AfterRowGroup,
                _ => BloomFilterPosition::End,
            },
            for_dictionary_chunks: i % 5 != 3,
            distinct: i % 3 != 1,
        }
    }
}

/// [`compare_bloom_filters`], where other row groups are an error.
fn compare_filters(old: &Bytes, new: &Bytes, props: &WriterProperties) -> Vec<String> {
    let mut errs = compare_bloom_filters(old, new, props);
    errs.retain(|e| !e.starts_with("INFO rg"));
    errs
}

/// The PLAIN values of the leaf column `col` of `file`, over all row groups.
fn plain_values(file: &Bytes, col: usize) -> Vec<Vec<u8>> {
    let reader = SerializedFileReader::new(file.clone()).unwrap();
    (0..reader.num_row_groups())
        .flat_map(|rg| {
            let rows = reader.metadata().row_group(rg).num_rows() as usize;
            chunk_plain_values(&reader, rg, col, rows)
        })
        .collect()
}

/// Checks that the filters of `file`, of one leaf column, reject most of
/// the values of `probes` that the column does not hold (the PLAIN values
/// of a file of other rows of the same type), returning an error if
/// noticeably more than the target `fpp` pass.
fn check_rejects(file: &Bytes, probes: &Bytes, fpp: f64) -> Option<String> {
    let held: HashSet<Vec<u8>> = plain_values(file, 0).into_iter().collect();
    let absent: HashSet<Vec<u8>> = plain_values(probes, 0)
        .into_iter()
        .filter(|v| !held.contains(v))
        .collect();

    if absent.len() < 200 {
        return None;
    }

    for (rg, row_group) in filters(file).iter().enumerate() {
        let Some(filter) = &row_group[0] else {
            continue;
        };

        let passed = absent.iter().filter(|v| filter.check(v.as_slice())).count();
        let rate = passed as f64 / absent.len() as f64;

        if rate > 2.0 * fpp + 0.05 {
            return Some(format!(
                "rg {rg}: {passed} of {} absent values pass, fpp {fpp}",
                absent.len()
            ));
        }
    }

    None
}

/// Writes one case with both writers and checks the new file and its
/// filters against the reference's.
fn check_case(
    ctx: &str,
    schema: &SchemaRef,
    batches: &[RecordBatch],
    props: &WriterProperties,
) -> Vec<String> {
    // `parquet` counts `Date64` milliseconds where the file holds days
    let props = &match format!("{schema:?}").contains("Date64") {
        true => props
            .clone()
            .into_builder()
            .set_write_row_group_number_distinct_values(false)
            .build(),
        false => props.clone(),
    };

    let new = write_new(schema, batches, Some(props.clone()));
    let old = write_old(schema, batches, Some(props.clone()));
    let mut errs: Vec<String> = failures(&new, Some(props));
    errs.extend(compare_filters(&old, &new, props));
    let counts = |f: &Bytes| -> Vec<Option<u64>> {
        let m = invariants::read_metadata(f);
        let chunks = m.row_groups().iter().flat_map(|rg| rg.columns().iter());
        chunks
            .map(|c| c.statistics()?.distinct_count_opt())
            .collect()
    };

    if counts(&new) != counts(&old) {
        errs.push(format!(
            "distinct counts {:?} vs {:?}",
            counts(&new),
            counts(&old)
        ));
    }

    errs.iter_mut().for_each(|e| *e = format!("{ctx}: {e}"));
    errs
}

/// The ids of a probe column: values a scenario's column does not hold.
fn probe_ids(n: usize) -> Vec<Option<u64>> {
    (0..n as u64).map(|i| Some(1_000_003 + i * 7)).collect()
}

#[test]
fn flat_filters_match_the_reference() {
    let mut rng = rng(21);
    let mut errs = vec![];
    let mut case = 0;
    for data_type in types() {
        for nullable in [false, true] {
            for scenario in DICTIONARY_SCENARIOS {
                let (ids, props) = scenario.input(nullable, &mut rng);
                let schema = schema_of(&data_type, nullable);
                let batch = helpers::cases::batch(&schema, array_of(&data_type, &ids));
                let probes = helpers::cases::batch(&schema, array_of(&data_type, &probe_ids(3000)));
                for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
                    let bloom = Bloom::of(case);
                    case += 1;
                    let props = bloom.apply(
                        props
                            .clone()
                            .into_builder()
                            .set_writer_version(version)
                            .set_max_row_group_row_count(Some(7000))
                            .build(),
                    );
                    let ctx = format!(
                        "{data_type} nullable {nullable} {scenario:?} {version:?} {bloom:?}"
                    );
                    let lens = [rng.random_range(1..5000), 3000, rng.random_range(1..100)];
                    let batches = split_lens(&batch, &lens);
                    errs.extend(check_case(&ctx, &schema, &batches, &props));
                    // Filters sized for fewer values are full
                    if data_type != DataType::Boolean && bloom.ndv.is_none_or(|n| n > 1000) {
                        let file = write_new(&schema, &batches, Some(props.clone()));
                        let probes = write_new(&schema, std::slice::from_ref(&probes), None);
                        errs.extend(
                            check_rejects(&file, &probes, bloom.fpp).map(|e| format!("{ctx}: {e}")),
                        );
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

/// Dictionary arrays are hashed as their values.
#[test]
fn dictionary_input_filters_match_the_reference() {
    let mut rng = rng(22);
    let mut errs = vec![];
    let values: Vec<DataType> = [
        DataType::Utf8,
        DataType::Binary,
        DataType::LargeUtf8,
        DataType::Utf8View,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt16,
        DataType::Float64,
        DataType::Date64,
        DataType::Decimal128(10, 2),
        DataType::FixedSizeBinary(5),
        DataType::Decimal128(30, 3),
    ]
    .into();

    for (i, value) in values.iter().enumerate() {
        for nullable in [false, true] {
            for scenario in DICTIONARY_SCENARIOS {
                let (ids, props) = scenario.input(nullable, &mut rng);
                let plain = array_of(value, &ids);
                let key = [DataType::Int32, DataType::UInt16, DataType::Int64][i % 3].clone();
                let dt = DataType::Dictionary(Box::new(key), Box::new(value.clone()));
                let Ok(array) = arrow::compute::cast(&plain, &dt) else {
                    continue;
                };
                let schema = schema_of(&dt, nullable);
                let batch = helpers::cases::batch(&schema, array);
                let bloom = Bloom::of(i * 8 + usize::from(nullable) * 4 + scenario as usize);
                let props = bloom.apply(props);
                let ctx = format!("{dt} nullable {nullable} {scenario:?} {bloom:?}");
                let batches = split_lens(&batch, &[rng.random_range(1..3000), 2000]);
                errs.extend(check_case(&ctx, &schema, &batches, &props));
                // The same filters as for the values themselves
                let plain_schema = schema_of(value, nullable);
                let plain_batch = helpers::cases::batch(&plain_schema, plain);
                let a = write_new(&plain_schema, &[plain_batch], Some(props.clone()));
                let b = write_new(&schema, &batches, Some(props.clone()));
                let (fa, fb) = (filters(&a), filters(&b));
                let same = fa.len() == fb.len()
                    && fa
                        .iter()
                        .flatten()
                        .zip(fb.iter().flatten())
                        .all(|(x, y)| x.as_ref().map(bitset) == y.as_ref().map(bitset));
                if !same && props.bloom_filter_for_dictionary_encoded_chunks() {
                    errs.push(format!("{ctx}: filters differ from those of the values"));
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

/// The ids of `len` values of a scenario's pattern.
fn scenario_ids(
    scenario: Scenario,
    rng: &mut StdRng,
    len: usize,
    nullable: bool,
) -> Vec<Option<u64>> {
    let mut base = rng.random_range(0..1_000_000u64);

    (0..len)
        .map(|_| {
            base += 1;
            let valid = !nullable || !rng.random_bool(0.2);
            valid.then(|| match scenario {
                Scenario::Kept | Scenario::Disabled => rng.random_range(0..50),
                Scenario::Abandoned => base * 7919 % 10_000_000,
                _ => base / 4,
            })
        })
        .collect()
}

#[test]
fn nested_filters_match_the_reference() {
    let mut rng = rng(23);
    let mut errs = vec![];
    let leaves = [
        DataType::Int32,
        DataType::Int64,
        DataType::Float32,
        DataType::Utf8,
        DataType::BinaryView,
        DataType::Boolean,
        DataType::FixedSizeBinary(7),
        DataType::Decimal128(25, 2),
        DataType::Float16,
    ];
    let mut case = 0;
    for leaf_type in &leaves {
        for nullable in [false, true] {
            for scenario in DICTIONARY_SCENARIOS {
                for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
                    let item = Arc::new(Field::new("item", leaf_type.clone(), nullable));
                    let data_type = match case % 3 {
                        0 => DataType::List(item),
                        1 => DataType::Struct(vec![item].into()),
                        _ => DataType::LargeList(Arc::new(Field::new(
                            "item",
                            DataType::Struct(vec![item].into()),
                            nullable,
                        ))),
                    };
                    let field = Field::new("c", data_type, nullable);
                    let shape = Shape {
                        null_density: nullable.then_some(0.1),
                        ..Shape::default()
                    };
                    let mut leaf = |rng: &mut StdRng, dt: &DataType, len: usize, nullable: bool| {
                        array_of(dt, &scenario_ids(scenario, rng, len, nullable))
                    };
                    let array = random_array(&mut rng, &field, 6000, &shape, &mut leaf);
                    let schema = Arc::new(Schema::new(vec![field]));
                    let batch = helpers::cases::batch(&schema, array);
                    let (_, props) = scenario.input(nullable, &mut rng);
                    let bloom = Bloom::of(case);
                    case += 1;
                    let props =
                        bloom.apply(props.into_builder().set_writer_version(version).build());
                    let ctx = format!("{} {scenario:?} {version:?} {bloom:?}", schema.field(0));
                    let batches = split_lens(&batch, &[rng.random_range(1..3000), 2500]);
                    errs.extend(check_case(&ctx, &schema, &batches, &props));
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

/// Columns with and without filters, of other settings, through
/// [`par1_compat::FileWriter`] with encoders reused across row groups,
/// fresh encoders and through `parquet`'s `SerializedFileWriter`.
#[test]
fn encoders_reused_across_row_groups_keep_filters_apart() {
    let mut rng = rng(24);
    let n = 9000;
    let ints: ArrayRef = Arc::new(Int64Array::from_iter_values((0..n).map(|i| i * 31 % 5000)));
    let strings = array_of(
        &DataType::Utf8,
        &scenario_ids(Scenario::Abandoned, &mut rng, n as usize, true),
    );

    let fixed = array_of(
        &DataType::FixedSizeBinary(4),
        &scenario_ids(Scenario::Fallback, &mut rng, n as usize, false),
    );

    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int64, false),
        Field::new("s", DataType::Utf8, true),
        Field::new("f", DataType::FixedSizeBinary(4), false),
    ]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![ints, strings, fixed]).unwrap();
    let props = WriterProperties::builder()
        .set_column_bloom_filter_enabled(ColumnPath::from("i"), true)
        .set_column_bloom_filter_properties(
            ColumnPath::from("f"),
            BloomFilterProperties::builder()
                .with_fpp(0.01)
                .with_max_ndv(4000)
                .build(),
        )
        .set_column_bloom_filter_max_ndv(ColumnPath::from("s"), 10_000)
        .set_dictionary_page_size_limit(2000)
        .set_bloom_filter_position(BloomFilterPosition::End)
        .build();

    let row_groups: Vec<RecordBatch> = [0, 1000, 4000, 4001, 9000]
        .windows(2)
        .map(|w| batch.slice(w[0], w[1] - w[0]))
        .collect();

    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(props.clone()))
            .unwrap();

    for batch in &row_groups {
        writer.write(batch).unwrap();
        writer.flush().unwrap();
    }

    writer.close().unwrap();
    let old = Bytes::from(out);
    let mut errs = vec![];
    for reuse in [Reuse::Recycle, Reuse::Drop, Reuse::Fresh] {
        let new = write_row_groups(&schema, &row_groups, &props, reuse);
        errs.extend(failures(&new, Some(&props)));
        errs.extend(compare_filters(&old, &new, &props));
        let present: Vec<Vec<bool>> = filters(&new)
            .iter()
            .map(|rg| rg.iter().map(Option::is_some).collect())
            .collect();

        assert_eq!(present, vec![vec![true, true, true]; 4], "{reuse:?}");
    }

    // Through `SerializedFileWriter`, appending the chunks of this writer
    let mut out = Vec::new();
    let parquet = parquet::arrow::ArrowSchemaConverter::new()
        .convert(&schema)
        .unwrap();

    let mut file = parquet::file::writer::SerializedFileWriter::new(
        &mut out,
        parquet.root_schema_ptr(),
        Arc::new(props.clone()),
    )
    .unwrap();

    let mut encoders =
        par1_compat::ColumnEncoder::try_new_for_schema(&schema, &parquet, &props).unwrap();

    for batch in &row_groups {
        let chunks = helpers::compare::encode(&mut encoders, batch);
        let mut row_group = file.next_row_group().unwrap();
        for mut chunk in chunks {
            chunk.append_to_row_group(&mut row_group).unwrap();
        }

        row_group.close().unwrap();
    }

    file.close().unwrap();
    let new = Bytes::from(out);
    errs.extend(failures(&new, Some(&props)));
    let (fo, fnew) = (filters(&old), filters(&new));

    for (a, b) in fo.iter().flatten().zip(fnew.iter().flatten()) {
        if a.as_ref().map(bitset) != b.as_ref().map(bitset) {
            errs.push("SerializedFileWriter: bitsets differ".to_string());
        }
    }

    assert!(errs.is_empty(), "{errs:#?}");
}

/// The filter of a chunk with only nulls, or with no rows, is one empty
/// block, as `parquet` writes it, or none for dictionary-only chunks
/// without filters for them.
#[test]
fn null_and_empty_chunks() {
    for data_type in [
        DataType::Int32,
        DataType::Utf8,
        DataType::Boolean,
        DataType::Float16,
    ] {
        for for_dictionary_chunks in [true, false] {
            let schema = schema_of(&data_type, true);
            let nulls = helpers::cases::batch(&schema, new_null_array(&data_type, 100));
            let empty = helpers::cases::batch(&schema, new_empty_array(&data_type));
            let props = WriterProperties::builder()
                .set_bloom_filter_enabled(true)
                .set_bloom_filter_for_dictionary_encoded_chunks(for_dictionary_chunks)
                .build();

            for batches in [vec![nulls.clone()], vec![empty.clone()], vec![]] {
                let new = write_new(&schema, &batches, Some(props.clone()));
                let old = write_old(&schema, &batches, Some(props.clone()));
                let errs = failures(&new, Some(&props));
                assert!(
                    errs.is_empty(),
                    "{data_type} {for_dictionary_chunks}: {errs:?}"
                );
                let errs = compare_filters(&old, &new, &props);
                assert!(
                    errs.is_empty(),
                    "{data_type} {for_dictionary_chunks}: {errs:?}"
                );

                assert_eq!(
                    filters(&old)
                        .iter()
                        .flatten()
                        .map(Option::is_some)
                        .collect::<Vec<_>>(),
                    filters(&new)
                        .iter()
                        .flatten()
                        .map(Option::is_some)
                        .collect::<Vec<_>>(),
                    "{data_type} {for_dictionary_chunks}"
                );
            }
        }
    }
}

/// Decimals whose values exceed their precision, which Arrow does not check
/// on construction, are stored truncated to the physical width; the
/// distinct count is that of the stored values.
#[test]
fn distinct_count_of_out_of_precision_decimals() {
    let cases: Vec<ArrayRef> = vec![
        Arc::new(
            Decimal128Array::from(vec![1i128, 1 + (1 << 32), 7])
                .with_precision_and_scale(5, 2)
                .unwrap(),
        ),
        Arc::new(
            Decimal128Array::from(vec![1i128, 1 + (1 << 64), 7, 7 + (3 << 64)])
                .with_precision_and_scale(15, 2)
                .unwrap(),
        ),
        Arc::new(
            Decimal64Array::from(vec![1i64, 1 + (1 << 32), 7])
                .with_precision_and_scale(5, 2)
                .unwrap(),
        ),
        Arc::new(
            Decimal256Array::from(vec![
                i256::from_i128(1),
                i256::from_i128(1 + (1 << 32)),
                i256::from_i128(7),
            ])
            .with_precision_and_scale(5, 2)
            .unwrap(),
        ),
    ];

    for array in cases {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            array.data_type().clone(),
            false,
        )]));

        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(&array)]).unwrap();
        let props = WriterProperties::builder()
            .set_write_row_group_number_distinct_values(true)
            .build();

        let new = helpers::write_new(&schema, std::slice::from_ref(&batch), Some(props.clone()));
        let old = helpers::write_old(&schema, &[batch], Some(props));
        let (read, metadata) = helpers::read(&new);
        assert_eq!(
            read,
            helpers::read(&old).0,
            "{array:?}: stored values differ"
        );
        let stored: HashSet<String> = (0..read.num_rows())
            .map(|i| arrow::util::display::array_value_to_string(read.column(0), i).unwrap())
            .collect();

        let count = metadata.row_group(0).column(0).statistics();

        assert_eq!(
            count.and_then(|s| s.distinct_count_opt()),
            Some(stored.len() as u64),
            "{array:?}"
        );
    }
}
