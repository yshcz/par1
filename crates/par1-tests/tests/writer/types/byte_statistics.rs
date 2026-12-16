//! byte-array statistics end to end (page and chunk statistics, column index,
//! dictionary-page statistics, every byte input representation, flat and nested), on
//! values built to hit `Extremes`' corners, against the reference writer and the
//! invariants checker. `PAR1_SEED` / `PAR1_CASES` set the seeds.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use helpers::nested::{Shape, random_array, random_type};
use helpers::{env, pick};
use invariants::reference::{compare_with_reference, run_seeds};
use parquet::basic::Encoding;
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use parquet::schema::types::ColumnPath;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn adversarial_pool(rng: &mut StdRng, utf8: bool, distinct: usize, max_len: usize) -> Vec<Vec<u8>> {
    let alpha: &[u8] = if utf8 {
        &[b'a', b'b', 0x00, 0x7F]
    } else {
        pick(
            rng,
            &[
                &[0x00u8, 0xFF][..],
                &[0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF][..],
                &b"ab"[..],
            ],
        )
    };

    let base: Vec<u8> = (0..96)
        .map(|_| alpha[rng.random_range(0..alpha.len())])
        .collect();

    let mut out = Vec::with_capacity(distinct);
    for _ in 0..distinct {
        let plen = pick(
            rng,
            &[
                0usize, 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 40, 48, 56, 63, 64, 65, 72,
                80,
            ],
        );

        let mut v = base[..plen].to_vec();

        if plen > 0 && rng.random_bool(0.15) {
            let at = rng.random_range(0..plen);
            v[at] = alpha[rng.random_range(0..alpha.len())];
        }

        let tail = rng.random_range(0..20);
        v.extend((0..tail).map(|_| alpha[rng.random_range(0..alpha.len())]));
        v.truncate(max_len);
        out.push(v);
    }

    out
}

fn draw(rng: &mut StdRng, n: usize, pool: &[Vec<u8>]) -> Vec<Vec<u8>> {
    match rng.random_range(0..4) {
        // Sorted runs, so that the head-key fast path and the run skipping hit
        0 => {
            let mut v: Vec<Vec<u8>> = (0..n)
                .map(|_| pool[rng.random_range(0..pool.len())].clone())
                .collect();

            v.sort();

            if rng.random_bool(0.5) {
                v.reverse();
            }

            v
        }
        _ => (0..n)
            .map(|_| pool[rng.random_range(0..pool.len())].clone())
            .collect(),
    }
}

fn nulls(rng: &mut StdRng, n: usize, nullable: bool) -> Option<Vec<bool>> {
    if !nullable || rng.random_bool(0.4) {
        return None;
    }
    let d = pick(rng, &[0.05, 0.5, 0.95]);
    Some((0..n).map(|_| !rng.random_bool(d)).collect())
}

fn byte_leaf(rng: &mut StdRng, dt: &DataType, n: usize, nullable: bool) -> ArrayRef {
    match dt {
        DataType::FixedSizeBinary(w) => {
            let w = *w as usize;
            let distinct = pick(rng, &[1, 2, 5, 50, 2000]);
            let pool: Vec<Vec<u8>> = adversarial_pool(rng, false, distinct, w)
                .into_iter()
                .map(|mut v| {
                    let pad = if v.len() % 2 == 0 { 0u8 } else { 0xFF };
                    v.resize(w, pad);
                    v
                })
                .collect();

            let values = draw(rng, n, &pool);
            let mask = nulls(rng, n, nullable);
            let it = values
                .iter()
                .enumerate()
                .map(|(i, v)| mask.as_ref().is_none_or(|m| m[i]).then_some(v.as_slice()));

            Arc::new(FixedSizeBinaryArray::try_from_sparse_iter_with_size(it, w as i32).unwrap())
        }
        DataType::Dictionary(key, values_type) => {
            let utf8 = helpers::is_utf8(values_type);
            let distinct = pick(rng, &[1, 2, 5, 50, 120]);
            let pool = adversarial_pool(rng, utf8, distinct, usize::MAX);
            let entries = helpers::byte_array(
                values_type,
                &pool.iter().cloned().map(Some).collect::<Vec<_>>(),
            );

            let mask = nulls(rng, n, nullable);
            let keys: Vec<Option<i64>> = (0..n)
                .map(|i| {
                    mask.as_ref()
                        .is_none_or(|m| m[i])
                        .then(|| rng.random_range(0..distinct) as i64)
                })
                .collect();

            let keys = match key.as_ref() {
                DataType::Int8 => Arc::new(Int8Array::from_iter(
                    keys.iter().map(|k| k.map(|k| k as i8)),
                )) as ArrayRef,
                DataType::UInt32 => Arc::new(UInt32Array::from_iter(
                    keys.iter().map(|k| k.map(|k| k as u32)),
                )),
                _ => Arc::new(Int32Array::from_iter(
                    keys.iter().map(|k| k.map(|k| k as i32)),
                )),
            };

            arrow::array::make_array(
                ArrayData::try_new(
                    dt.clone(),
                    n,
                    keys.nulls().map(|n| n.inner().sliced()),
                    0,
                    vec![keys.to_data().buffers()[0].clone()],
                    vec![entries.to_data()],
                )
                .unwrap(),
            )
        }
        DataType::RunEndEncoded(_, values) => {
            let utf8 = helpers::is_utf8(values.data_type());
            let d = pick(rng, &[1, 3, 40]);
            let pool = adversarial_pool(rng, utf8, d, usize::MAX);
            let mut ends = vec![];
            let mut vals = vec![];
            let mut at = 0;
            while at < n {
                at += rng.random_range(1..6).min(n - at);
                ends.push(at as i32);
                let null = nullable && values.is_nullable() && rng.random_bool(0.2);
                vals.push((!null).then(|| pool[rng.random_range(0..pool.len())].clone()));
            }

            let vals = helpers::byte_array(values.data_type(), &vals);
            Arc::new(RunArray::<Int32Type>::try_new(&Int32Array::from(ends), &vals).unwrap())
        }
        dt => {
            let utf8 = helpers::is_utf8(dt);
            let distinct = pick(rng, &[1, 2, 5, 50, 2000]);
            let pool = adversarial_pool(rng, utf8, distinct, usize::MAX);
            let values = draw(rng, n, &pool);
            let mask = nulls(rng, n, nullable);
            let values: Vec<Option<Vec<u8>>> = values
                .into_iter()
                .enumerate()
                .map(|(i, v)| mask.as_ref().is_none_or(|m| m[i]).then_some(v))
                .collect();

            let a = helpers::byte_array(dt, &values);

            // Sometimes a slice of a longer array, so that offsets do not start at 0
            if rng.random_bool(0.3) && n > 2 {
                let pre = rng.random_range(0..3);
                let mut longer = vec![Some(b"zz".to_vec()); pre];
                longer.extend(values.iter().cloned());
                return helpers::byte_array(dt, &longer).slice(pre, n);
            }

            a
        }
    }
}

fn leaf_types() -> Vec<DataType> {
    use DataType::*;

    vec![
        Utf8,
        LargeUtf8,
        Utf8View,
        Binary,
        LargeBinary,
        BinaryView,
        FixedSizeBinary(1),
        FixedSizeBinary(7),
        FixedSizeBinary(9),
        FixedSizeBinary(16),
        FixedSizeBinary(17),
        FixedSizeBinary(33),
        FixedSizeBinary(40),
        FixedSizeBinary(64),
        FixedSizeBinary(65),
        Dictionary(Box::new(Int8), Box::new(Utf8)),
        Dictionary(Box::new(UInt32), Box::new(Binary)),
        Dictionary(Box::new(Int32), Box::new(Utf8View)),
        RunEndEncoded(
            Arc::new(Field::new("run_ends", Int32, false)),
            Arc::new(Field::new("values", Utf8, true)),
        ),
    ]
}

fn props(rng: &mut StdRng, names: &[String]) -> WriterProperties {
    let mut b = WriterProperties::builder().set_statistics_enabled(pick(
        rng,
        &[
            EnabledStatistics::Page,
            EnabledStatistics::Page,
            EnabledStatistics::Chunk,
        ],
    ));

    if rng.random_bool(0.3) {
        b = b.set_dictionary_enabled(false);
    }

    if rng.random_bool(0.5) {
        b = b.set_data_page_row_count_limit(pick(rng, &[1, 2, 3, 7, 50, 500]));
    }

    if rng.random_bool(0.4) {
        b = b.set_dictionary_page_size_limit(pick(rng, &[1, 40, 300, 2000]));
    }

    if rng.random_bool(0.3) {
        b = b.set_data_page_size_limit(pick(rng, &[1, 100, 1000]));
    }

    if rng.random_bool(0.5) {
        b = b.set_write_page_header_statistics(true);
    }

    if rng.random_bool(0.5) {
        b = b.set_statistics_truncate_length(pick(
            rng,
            &[None, Some(1), Some(7), Some(8), Some(9), Some(16), Some(17)],
        ));
    }

    if rng.random_bool(0.5) {
        b = b.set_column_index_truncate_length(pick(
            rng,
            &[None, Some(1), Some(8), Some(9), Some(16), Some(33)],
        ));
    }

    if rng.random_bool(0.4) {
        b = b.set_writer_version(WriterVersion::PARQUET_2_0);
    }

    if rng.random_bool(0.3) {
        b = b.set_max_row_group_row_count(Some(pick(rng, &[3, 100, 1000])));
    }

    for name in names {
        if rng.random_bool(0.3) {
            let enc = pick(
                rng,
                &[
                    Encoding::PLAIN,
                    Encoding::DELTA_LENGTH_BYTE_ARRAY,
                    Encoding::DELTA_BYTE_ARRAY,
                ],
            );

            b = b.set_column_encoding(ColumnPath::from(name.as_str()), enc);
        }
    }

    b.build()
}

fn case(seed: u64) -> Vec<String> {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x7635);
    let n = pick(&mut rng, &[1usize, 2, 3, 9, 40, 300, 2500]);
    let types = leaf_types();
    let ncols = rng.random_range(1..4);
    let names: Vec<String> = (0..ncols).map(|i| format!("c{i}")).collect();
    let nested = rng.random_bool(0.5);
    let shape = Shape {
        null_density: pick(&mut rng, &[None, Some(0.0), Some(0.3)]),
        max_len: pick(&mut rng, &[1, 3, 6]),
        long: 0.0,
        long_len: 10,
        gaps: pick(&mut rng, &[0.0, 0.5]),
        slice: pick(&mut rng, &[0.0, 0.5]),
    };

    let mut leaf = |rng: &mut StdRng, dt: &DataType, len: usize, nullable: bool| {
        byte_leaf(rng, dt, len, nullable)
    };

    let mut fields = vec![];
    let mut cols = vec![];
    for name in &names {
        let mut leaf_dt = types[rng.random_range(0..types.len())].clone();
        while nested && matches!(leaf_dt, DataType::RunEndEncoded(..)) {
            leaf_dt = types[rng.random_range(0..types.len())].clone();
        }

        // Encodings other than PLAIN / dictionary only for BYTE_ARRAY columns
        let dt = if nested {
            random_type(&mut rng, 2, std::slice::from_ref(&leaf_dt))
        } else {
            leaf_dt
        };

        let field = Field::new(name, dt, rng.random_bool(0.7));
        cols.push(random_array(&mut rng, &field, n, &shape, &mut leaf));
        fields.push(field);
    }

    let mut p = props(&mut rng, &names);

    // Delta encodings do not apply to FIXED_LEN_BYTE_ARRAY in the reference
    let has_fsb = fields
        .iter()
        .any(|f| format!("{}", f.data_type()).contains("FixedSizeBinary"));

    if has_fsb || nested {
        let mut b = p.into_builder();
        for name in &names {
            b = b.set_column_encoding(ColumnPath::from(name.as_str()), Encoding::PLAIN);
        }

        p = b.build();

        if nested {
            // per-leaf paths unknown: drop per-column encodings
            p = WriterProperties::builder()
                .set_statistics_enabled(p.statistics_enabled(&ColumnPath::from("x")))
                .set_dictionary_enabled(p.dictionary_enabled(&ColumnPath::from("x")))
                .set_data_page_row_count_limit(p.data_page_row_count_limit())
                .set_dictionary_page_size_limit(p.dictionary_page_size_limit())
                .set_write_page_header_statistics(
                    p.write_page_header_statistics(&ColumnPath::from("x")),
                )
                .set_statistics_truncate_length(p.statistics_truncate_length())
                .set_column_index_truncate_length(p.column_index_truncate_length())
                .set_writer_version(p.writer_version())
                .build();
        }
    }

    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), cols).unwrap();
    let mut batches = vec![];
    let mut at = 0;
    while at < n {
        let take = pick(&mut rng, &[1, 5, 100, n]).min(n - at);
        batches.push(batch.slice(at, take));
        at += take;
    }

    compare_with_reference(&schema, &batches, &p)
}

#[test]
fn byte_statistics_match_reference_and_values() {
    run_seeds(helpers::seed(0), helpers::num_cases(300), case);
}

/// One seed, many times: the dictionary's hash seed differs per run.
#[test]
fn repeat_one_seed() {
    let seed = helpers::seed(101255);
    let times = env("PAR1_REPEAT", 0);
    let mut failed = 0;
    for i in 0..times {
        let errs = case(seed);
        let bad: Vec<_> = errs.iter().filter(|e| !e.contains("INFO")).collect();

        if !bad.is_empty() {
            failed += 1;
            if failed <= 3 {
                eprintln!("run {i}: {bad:?}");
            }
        }
    }

    assert_eq!(failed, 0, "{failed} of {times} runs failed");
}
