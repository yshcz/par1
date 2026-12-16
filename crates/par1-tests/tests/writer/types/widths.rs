//! Every FLBA width and every decimal precision under
//! BYTE_STREAM_SPLIT / DELTA_BYTE_ARRAY / PLAIN, multi-page, flat and in a
//! list, plain and as a dictionary; and huge values alone over the page
//! limit under each byte array encoding. Against the reference.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::*;
use invariants::reference::{compare_with_reference, not_info};
use parquet::basic::Encoding;
use parquet::file::properties::{WriterProperties, WriterVersion};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn listed(values: ArrayRef) -> ArrayRef {
    let n = values.len() as i32;
    let offsets: Vec<i32> = (0..=n)
        .step_by(3)
        .chain((n % 3 != 0).then_some(n))
        .collect();

    let k = offsets.len() - 1;
    let field = Arc::new(Field::new_list_field(values.data_type().clone(), true));

    Arc::new(ListArray::new(
        field,
        OffsetBuffer::new(offsets.into()),
        values,
        Some(NullBuffer::from(
            (0..k).map(|i| i % 11 != 3).collect::<Vec<_>>(),
        )),
    ))
}

fn dictionaried(a: &ArrayRef) -> ArrayRef {
    // every row its own key into a dictionary of the array's values (reversed, plus an unused extreme)
    let n = a.len();
    let rev: Vec<u32> = (0..n as u32).rev().collect();
    let values = arrow::compute::take(a.as_ref(), &UInt32Array::from(rev), None).unwrap();
    let keys = Int32Array::from_iter((0..n).map(|i| a.is_valid(i).then_some((n - 1 - i) as i32)));
    Arc::new(DictionaryArray::<Int32Type>::try_new(keys, values).unwrap())
}

fn compare_physical(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    props: &WriterProperties,
) -> Vec<String> {
    let new = helpers::write_new(schema, batches, Some(props.clone()));
    let old = helpers::write_old(schema, batches, Some(props.clone()));
    let mut errs = invariants::check_file_with(&new, Some(props));
    errs.extend(invariants::reference::compare_levels(&old, &new));
    errs
}

fn run(name: &str, column: ArrayRef, failures: &mut Vec<String>) {
    for nested in [false, true] {
        for dict in [false, true] {
            let leaf = if dict {
                dictionaried(&column)
            } else {
                Arc::clone(&column)
            };

            let col = if nested { listed(leaf) } else { leaf };
            let schema = Arc::new(Schema::new(vec![Field::new(
                "c",
                col.data_type().clone(),
                true,
            )]));

            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![col]).unwrap();
            let batches = helpers::split_lens(&batch, &[1, 1000, 1023, 1025, 2049]);
            let delta = match column.data_type() {
                DataType::Decimal128(p, _) if *p <= 18 => Encoding::DELTA_BINARY_PACKED,
                _ => Encoding::DELTA_BYTE_ARRAY,
            };

            for enc in [Encoding::PLAIN, Encoding::BYTE_STREAM_SPLIT, delta] {
                for v2 in [false, true] {
                    let mut b = WriterProperties::builder()
                        .set_encoding(enc)
                        .set_data_page_size_limit(2000)
                        .set_dictionary_page_size_limit(1500);

                    if v2 {
                        b = b.set_writer_version(WriterVersion::PARQUET_2_0);
                    }

                    let props = b.build();
                    let errs = if dict {
                        compare_physical(&schema, &batches, &props)
                    } else {
                        compare_with_reference(&schema, &batches, &props)
                    };

                    for e in not_info(&errs) {
                        failures.push(format!(
                            "{name} nested={nested} dict={dict} {enc} v2={v2}: {e}"
                        ));
                    }
                }
            }
        }
    }
}

#[test]
fn every_width_and_precision() {
    let mut rng = StdRng::seed_from_u64(44);
    let n = 6000;
    let mut failures = vec![];
    for w in 1..=33i32 {
        let vals: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 7 != 0).then(|| {
                    (0..w)
                        .map(|_| {
                            if rng.random_bool(0.5) {
                                rng.random_range(0..4)
                            } else {
                                255
                            }
                        })
                        .collect()
                })
            })
            .collect();

        let a: ArrayRef = Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(vals.into_iter(), w).unwrap(),
        );

        run(&format!("fsb{w}"), a, &mut failures);
    }

    for p in [1u8, 2, 4, 9, 10, 17, 18, 19, 20, 27, 38] {
        let bound = 10i128.pow(p as u32) - 1;
        let a: ArrayRef = Arc::new(
            Decimal128Array::from_iter((0..n).map(|i| {
                (i % 5 != 0).then(|| match i % 13 {
                    0 => bound,
                    1 => -bound,
                    _ => rng.random_range(-bound..=bound),
                })
            }))
            .with_precision_and_scale(p, 0)
            .unwrap(),
        );

        run(&format!("dec128({p})"), a, &mut failures);
    }

    for p in [39u8, 40, 50, 76] {
        let a: ArrayRef = Arc::new(
            Decimal256Array::from_iter((0..n).map(|i| {
                (i % 5 != 0).then(|| {
                    i256::from_i128(rng.random_range(-(10i128.pow(37))..10i128.pow(37)))
                        .wrapping_mul(i256::from_i128(if i % 2 == 0 { -1 } else { 1 }))
                })
            }))
            .with_precision_and_scale(p, 2)
            .unwrap(),
        );

        run(&format!("dec256({p})"), a, &mut failures);
    }

    for f in failures.iter().take(40) {
        eprintln!("{f}");
    }

    assert!(failures.is_empty(), "{} failures", failures.len());
}

#[test]
fn huge_values_alone_over_the_page_limit() {
    let mut failures = vec![];
    let big = |k: usize| "x".repeat(k);
    let vals: Vec<Option<String>> = (0..300)
        .map(|i| match i % 10 {
            0 => Some(big(50_000 + i)),
            3 => None,
            5 => Some(String::new()),
            7 => Some(format!("{}{}", big(3000), i)),
            _ => Some(format!("v{i}")),
        })
        .collect();

    for layout in ["utf8", "large", "view", "dict"] {
        let a: ArrayRef = match layout {
            "utf8" => Arc::new(StringArray::from(vals.clone())),
            "large" => Arc::new(LargeStringArray::from(vals.clone())),
            "view" => Arc::new(StringViewArray::from(vals.clone())),
            _ => dictionaried(&(Arc::new(StringArray::from(vals.clone())) as ArrayRef)),
        };

        for nested in [false, true] {
            let col = if nested {
                listed(Arc::clone(&a))
            } else {
                Arc::clone(&a)
            };

            let schema = Arc::new(Schema::new(vec![Field::new(
                "c",
                col.data_type().clone(),
                true,
            )]));

            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![col]).unwrap();
            let batches = helpers::split_lens(&batch, &[1, 17, 50]);

            for enc in [
                None,
                Some(Encoding::PLAIN),
                Some(Encoding::DELTA_LENGTH_BYTE_ARRAY),
                Some(Encoding::DELTA_BYTE_ARRAY),
            ] {
                for dict in [false, true] {
                    let mut b = WriterProperties::builder()
                        .set_dictionary_enabled(dict)
                        .set_data_page_size_limit(1024)
                        .set_dictionary_page_size_limit(4096)
                        .set_writer_version(WriterVersion::PARQUET_2_0);

                    if let Some(e) = enc {
                        b = b.set_encoding(e);
                    }

                    let props = b.build();
                    let errs = compare_with_reference(&schema, &batches, &props);

                    for e in not_info(&errs) {
                        failures.push(format!("{layout} nested={nested} {enc:?} dict={dict}: {e}"));
                    }
                }
            }
        }
    }

    for f in failures.iter().take(40) {
        eprintln!("{f}");
    }

    assert!(failures.is_empty(), "{} failures", failures.len());
}
