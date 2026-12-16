//! nested leaves normalized over the reached window and given the write
//! mask through `build_unchecked`: every leaf kind (primitives, booleans, strings,
//! views, FSB, decimals, dictionaries, run-end encoded with nullable values) under
//! structs, lists, fixed-size lists and maps, with sliced arrays and unreferenced
//! child slots, against the reference. `PAR1_SEED` / `PAR1_CASES` set the seeds.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use helpers::nested::{Shape, random_array, random_type};
use helpers::pick;
use invariants::reference::{compare_with_reference, run_seeds};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn ree(values: DataType) -> DataType {
    DataType::RunEndEncoded(
        Arc::new(Field::new("run_ends", DataType::Int32, false)),
        Arc::new(Field::new("values", values, true)),
    )
}

fn leaf_types() -> Vec<DataType> {
    use DataType::*;

    vec![
        Int32,
        Int64,
        Boolean,
        Float64,
        Utf8,
        Utf8View,
        BinaryView,
        LargeBinary,
        FixedSizeBinary(5),
        Decimal128(30, 2),
        Dictionary(Box::new(Int16), Box::new(Utf8)),
        Dictionary(Box::new(UInt32), Box::new(Int64)),
        Dictionary(Box::new(Int8), Box::new(Utf8View)),
        ree(Utf8),
        ree(Int64),
    ]
}

/// Whether `dt` puts a run-end encoded leaf in a required field or a map key, which
/// the generator cannot mask.
fn unmaskable(dt: &DataType, nullable: bool) -> bool {
    match dt {
        DataType::RunEndEncoded(..) => !nullable,
        DataType::Struct(fs) => fs
            .iter()
            .any(|f| unmaskable(f.data_type(), f.is_nullable())),
        DataType::List(f) | DataType::LargeList(f) | DataType::FixedSizeList(f, _) => {
            unmaskable(f.data_type(), f.is_nullable())
        }
        DataType::Map(f, _) => {
            let DataType::Struct(kv) = f.data_type() else {
                unreachable!()
            };
            matches!(kv[0].data_type(), DataType::RunEndEncoded(..))
                || unmaskable(kv[1].data_type(), kv[1].is_nullable())
        }
        _ => false,
    }
}

fn leaf(rng: &mut StdRng, dt: &DataType, len: usize, nullable: bool) -> ArrayRef {
    let density = if nullable {
        pick(rng, &[0.0, 0.2, 0.7])
    } else {
        0.0
    };

    match dt {
        DataType::Dictionary(key, values) => {
            let d = pick(rng, &[1usize, 3, 50]);
            let entries = leaf(rng, values, d, false);
            let keys: Vec<Option<i64>> = (0..len)
                .map(|_| (!rng.random_bool(density)).then(|| rng.random_range(0..d as i64)))
                .collect();

            let keys: ArrayRef = match key.as_ref() {
                DataType::Int8 => Arc::new(Int8Array::from_iter(
                    keys.iter().map(|k| k.map(|k| k as i8)),
                )),
                DataType::Int16 => Arc::new(Int16Array::from_iter(
                    keys.iter().map(|k| k.map(|k| k as i16)),
                )),
                _ => Arc::new(UInt32Array::from_iter(
                    keys.iter().map(|k| k.map(|k| k as u32)),
                )),
            };

            let data = keys
                .to_data()
                .into_builder()
                .data_type(dt.clone())
                .child_data(vec![entries.to_data()]);

            let a = make_array(data.build().unwrap());

            // sometimes a slice of a longer one
            a
        }
        DataType::RunEndEncoded(_, values) => {
            let mut ends = vec![];
            let mut at = 0;
            while at < len + 4 {
                at += rng.random_range(1..5);
                ends.push(at as i32);
            }

            let vals = leaf(rng, values.data_type(), ends.len(), density > 0.0);
            let full: ArrayRef =
                Arc::new(RunArray::<Int32Type>::try_new(&Int32Array::from(ends), &vals).unwrap());
            let pre = rng.random_range(0..3);
            full.slice(pre, len)
        }
        dt => {
            let pre = rng.random_range(0..3);
            let total = len + pre + 2;
            let full: ArrayRef = match dt {
                DataType::Boolean => {
                    Arc::new(BooleanArray::from_iter((0..total).map(|_| {
                        (!rng.random_bool(density)).then(|| rng.random_bool(0.5))
                    })))
                }
                DataType::FixedSizeBinary(_) | DataType::Decimal128(..) => {
                    let ids: Vec<Option<u64>> = (0..total)
                        .map(|_| (!rng.random_bool(density)).then(|| rng.random_range(0..1000u64)))
                        .collect();
                    helpers::flba::flba_array(dt, &ids)
                }
                dt => helpers::random_array(dt, total, density, rng),
            };

            full.slice(pre, len)
        }
    }
}

fn case(seed: u64) -> Vec<String> {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x6e35);
    let n = pick(&mut rng, &[1usize, 2, 5, 40, 300, 2000]);
    let types = leaf_types();
    let shape = Shape {
        null_density: pick(&mut rng, &[None, Some(0.0), Some(0.3), Some(0.9)]),
        max_len: pick(&mut rng, &[0, 1, 3, 6]),
        long: 0.0,
        long_len: 10,
        gaps: pick(&mut rng, &[0.0, 0.5, 0.95]),
        slice: pick(&mut rng, &[0.0, 0.5, 0.95]),
    };

    let ncols = rng.random_range(1..3);
    let mut fields = vec![];
    let mut cols = vec![];
    let mut gen_leaf =
        |rng: &mut StdRng, dt: &DataType, len: usize, nullable: bool| leaf(rng, dt, len, nullable);

    for c in 0..ncols {
        let (dt, nullable) = loop {
            let l = types[rng.random_range(0..types.len())].clone();
            let depth = pick(&mut rng, &[1, 2, 3]);
            let dt = random_type(&mut rng, depth, std::slice::from_ref(&l));
            let nullable = rng.random_bool(0.7);

            if !unmaskable(&dt, nullable) {
                break (dt, nullable);
            }
        };

        let field = Field::new(format!("c{c}"), dt, nullable);
        cols.push(random_array(&mut rng, &field, n, &shape, &mut gen_leaf));
        fields.push(field);
    }

    let mut b = WriterProperties::builder().set_statistics_enabled(pick(
        &mut rng,
        &[EnabledStatistics::Page, EnabledStatistics::Chunk],
    ));

    if rng.random_bool(0.3) {
        b = b.set_dictionary_enabled(false);
    }

    if rng.random_bool(0.5) {
        b = b.set_data_page_row_count_limit(pick(&mut rng, &[1, 3, 50]));
    }

    if rng.random_bool(0.3) {
        b = b.set_dictionary_page_size_limit(pick(&mut rng, &[1, 100]));
    }

    if rng.random_bool(0.4) {
        b = b.set_writer_version(WriterVersion::PARQUET_2_0);
    }

    if rng.random_bool(0.3) {
        b = b.set_write_batch_size(pick(&mut rng, &[1, 7]));
    }

    let p = b.build();
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), cols).unwrap();
    let mut batches = vec![];
    let mut at = 0;
    while at < n {
        let take = pick(&mut rng, &[1, 3, 100, n]).min(n - at);
        batches.push(batch.slice(at, take));
        at += take;
    }

    compare_with_reference(&schema, &batches, &p)
}

#[test]
fn nested_leaves_match_reference() {
    run_seeds(helpers::seed(0), helpers::num_cases(300), case);
}
