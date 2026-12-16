//! `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY` pages, of variable and
//! fixed length.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BinaryArray, FixedSizeBinaryArray, LargeBinaryArray, StringArray,
};
use par1_kernel::delta::{DeltaByteArrayEncoder, DeltaLayout, DeltaLengthEncoder};
use parquet::basic::Encoding;
use parquet::file::properties::{DeltaBinaryPackedEncoderOptions, WriterVersion};

use super::*;

pub(super) fn byte_datasets(n: usize, rng: &mut Rng) -> Vec<(&'static str, Vec<Vec<u8>>)> {
    let mut urls: Vec<Vec<u8>> = (0..n)
        .map(|i| {
            format!(
                "https://example.com/catalog/section-{:03}/item/{:08}?ref={}",
                i % 7,
                rng.below(100_000_000),
                rng.below(10)
            )
            .into_bytes()
        })
        .collect();

    urls.sort();
    let chain: Vec<Vec<u8>> = (0..n)
        .map(|i| {
            let k = i % 40;
            let len = if k < 20 { k } else { 40 - k };
            b"abcdefghijklmnopqrstuvwxyz"[..len.min(26)].to_vec()
        })
        .collect();

    let long_base = rng.bytes(4000);

    vec![
        ("empty", vec![vec![]; n]),
        (
            "random",
            (0..n)
                .map(|_| {
                    let len = rng.below(40);
                    rng.bytes(len)
                })
                .collect(),
        ),
        ("urls", urls),
        ("prefix_chain", chain),
        ("duplicates", vec![b"the same value".to_vec(); n]),
        (
            "long",
            (0..n)
                .map(|_| {
                    let shared = rng.below(3000);
                    let mut v = long_base[..shared].to_vec();
                    let extra = rng.below(1500);
                    v.extend(rng.bytes(extra));
                    v
                })
                .collect(),
        ),
        (
            "alternating_lengths",
            (0..n)
                .map(|i| if i % 2 == 0 { vec![] } else { vec![0xFF; 1000] })
                .collect(),
        ),
        (
            "zero_bytes",
            (0..n)
                .map(|_| {
                    let len = rng.below(24);
                    (0..len).map(|_| [0u8, 0xFF, 1][rng.below(3)]).collect()
                })
                .collect(),
        ),
    ]
}

pub(super) fn byte_sizes() -> Vec<usize> {
    vec![1, 2, 3, 31, 32, 33, 128, 129, 130, 300, 2049]
}

pub(super) fn binary(values: &[Vec<u8>]) -> BinaryArray {
    BinaryArray::from_iter_values(values.iter())
}

pub(super) fn pairs(array: &BinaryArray) -> Vec<[u32; 2]> {
    array
        .value_offsets()
        .windows(2)
        .map(|w| [w[0] as u32, w[1] as u32])
        .collect()
}

/// `DELTA_LENGTH_BYTE_ARRAY` of `array`'s values, through offsets windows or
/// pairs of runs of `chunking`.
pub(super) fn encode_dlba(array: &BinaryArray, chunking: Chunking, with_pairs: bool) -> Vec<u8> {
    let mut encoder = DeltaLengthEncoder::new(DeltaLayout::default_for::<i32>());
    let (offsets, data) = (array.value_offsets(), array.value_data());
    let pairs = pairs(array);
    let n = array.len();
    let runs = chunks(n, chunking);
    let mut out = vec![];
    encoder.begin(n);

    for r in &runs {
        if with_pairs {
            encoder
                .put_lengths_pairs(&mut out, &pairs[r.clone()], data)
                .unwrap();
        } else {
            encoder
                .put_lengths(&mut out, &offsets[r.start..=r.end], data)
                .unwrap();
        }
    }

    let lengths_estimate = encoder.estimated_len();

    for r in &runs {
        if with_pairs {
            encoder
                .put_bytes_pairs(&mut out, &pairs[r.clone()], data)
                .unwrap();
        } else {
            encoder
                .put_bytes(&mut out, &offsets[r.start..=r.end], data)
                .unwrap();
        }
    }

    encoder.finish(&mut out).unwrap();
    assert!(out.len() <= lengths_estimate);
    assert!(out.len() <= encoder.max_encoded_len(n, data.len()));
    out
}

pub(super) fn encode_dba(array: &BinaryArray, chunking: Chunking, with_pairs: bool) -> Vec<u8> {
    let mut encoder = DeltaByteArrayEncoder::new(DeltaLayout::default_for::<i32>());
    let (offsets, data) = (array.value_offsets(), array.value_data());
    let pairs = pairs(array);
    let n = array.len();
    let mut out = vec![];
    encoder.begin(n);

    for r in chunks(n, chunking) {
        if with_pairs {
            encoder.put_pairs(&mut out, &pairs[r], data).unwrap();
        } else {
            encoder
                .put(&mut out, &offsets[r.start..=r.end], data)
                .unwrap();
        }
    }

    let estimate = encoder.estimated_len();
    encoder.finish(&mut out).unwrap();
    assert!(out.len() <= estimate);
    assert!(out.len() <= encoder.max_encoded_len(n, data.len()));
    out
}

#[test]
fn byte_array_encodings_match_reference() {
    let mut differences = vec![];
    let mut rng = Rng::new(3);
    for n in byte_sizes() {
        for (name, values) in byte_datasets(n, &mut rng) {
            let array = binary(&values);
            let arrow: ArrayRef = Arc::new(array.clone());

            for encoding in [
                Encoding::DELTA_LENGTH_BYTE_ARRAY,
                Encoding::DELTA_BYTE_ARRAY,
            ] {
                let (e, expected) =
                    reference_values(&arrow, false, props(encoding, WriterVersion::PARQUET_1_0));
                assert_eq!(e, encoding);

                for (i, chunking) in CHUNKINGS.into_iter().enumerate() {
                    let with_pairs = i == 2;
                    let ours = match encoding {
                        Encoding::DELTA_LENGTH_BYTE_ARRAY => {
                            encode_dlba(&array, chunking, with_pairs)
                        }
                        _ => encode_dba(&array, chunking, with_pairs),
                    };

                    if ours != expected {
                        differences.push(format!("{encoding} {name} n={n} {chunking:?}"));
                    }
                }
            }
        }
    }

    assert!(
        differences.is_empty(),
        "differ from ArrowWriter: {differences:#?}"
    );
}

/// Large offsets and `String` columns are the same pages.
#[test]
fn large_offsets_and_strings() {
    let mut rng = Rng::new(4);
    let values: Vec<String> = (0..1500)
        .map(|i| format!("{}-{}", i / 10, rng.below(5)))
        .collect();

    let strings: ArrayRef = Arc::new(StringArray::from_iter_values(&values));
    let large = LargeBinaryArray::from_iter_values(values.iter().map(String::as_bytes));

    for encoding in [
        Encoding::DELTA_LENGTH_BYTE_ARRAY,
        Encoding::DELTA_BYTE_ARRAY,
    ] {
        let (_, expected) =
            reference_values(&strings, false, props(encoding, WriterVersion::PARQUET_2_0));
        let (offsets, data) = (large.value_offsets(), large.value_data());
        let mut out = vec![];

        if encoding == Encoding::DELTA_BYTE_ARRAY {
            DeltaByteArrayEncoder::new(DeltaLayout::default_for::<i32>())
                .encode(&mut out, offsets, data)
                .unwrap();
        } else {
            DeltaLengthEncoder::new(DeltaLayout::default_for::<i32>())
                .encode(&mut out, offsets, data)
                .unwrap();
        }

        assert_eq!(out, expected, "{encoding}");
    }
}

/// Values given as slices, such as those of view arrays, make the same pages.
#[test]
fn slices_match_offsets() {
    let mut rng = Rng::new(12);
    for n in [0, 1, 300, 2049] {
        for (name, values) in byte_datasets(n, &mut rng) {
            let array = binary(&values);
            let layout = DeltaLayout::default_for::<i32>();

            for chunking in CHUNKINGS {
                let runs = chunks(n, chunking);
                let mut dlba = DeltaLengthEncoder::new(layout);
                let mut out = vec![];
                dlba.begin(n);
                for r in &runs {
                    dlba.put_lengths_slices(&mut out, values[r.clone()].iter().map(Vec::as_slice))
                        .unwrap();
                }
                for r in &runs {
                    dlba.put_bytes_slices(&mut out, values[r.clone()].iter().map(Vec::as_slice))
                        .unwrap();
                }
                dlba.finish(&mut out).unwrap();
                assert!(
                    out == encode_dlba(&array, Chunking::Whole, false),
                    "{name} {n} {chunking:?}"
                );

                let mut dba = DeltaByteArrayEncoder::new(layout);
                let mut out = vec![];
                dba.begin(n);
                for r in &runs {
                    dba.put_slices(&mut out, values[r.clone()].iter().map(Vec::as_slice))
                        .unwrap();
                }
                dba.finish(&mut out).unwrap();
                assert!(
                    out == encode_dba(&array, Chunking::Whole, false),
                    "{name} {n} {chunking:?}"
                );
            }
        }
    }
}

/// `ArrowWriter` ignores the `DELTA_BINARY_PACKED` options for the lengths of
/// byte array columns, but not of fixed-length byte arrays.
#[test]
fn byte_array_lengths_ignore_delta_options() {
    let options = DeltaBinaryPackedEncoderOptions::try_new(256, 8).unwrap();
    let strings: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..1000).map(|i| format!("{i}")),
    ));

    let default = reference_values(
        &strings,
        false,
        props(Encoding::DELTA_BYTE_ARRAY, WriterVersion::PARQUET_2_0),
    );

    let with_options = reference_values(
        &strings,
        false,
        base_props(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::DELTA_BYTE_ARRAY)
            .set_delta_binary_packed_encoder_options(options)
            .build(),
    );

    assert_eq!(default, with_options);
}

pub(super) fn flba_datasets(width: usize, n: usize, rng: &mut Rng) -> Vec<(&'static str, Vec<u8>)> {
    let counter: Vec<u8> = (0..n as u64)
        .flat_map(|i| {
            let be = (i * 3).to_be_bytes();
            let mut v = vec![0u8; width];
            let k = width.min(8);
            v[width - k..].copy_from_slice(&be[8 - k..]);
            v
        })
        .collect();

    vec![
        ("random", rng.bytes(n * width)),
        ("counter", counter),
        ("constant", vec![7; n * width]),
        (
            "few",
            (0..n)
                .flat_map(|_| vec![rng.below(3) as u8; width])
                .collect(),
        ),
    ]
}

pub(super) const FLBA_WIDTHS: [usize; 10] = [1, 2, 3, 4, 7, 8, 12, 16, 17, 33];

pub(super) fn flba_array(values: &[u8], width: usize) -> ArrayRef {
    Arc::new(FixedSizeBinaryArray::try_from_iter(values.chunks(width)).unwrap())
}

#[test]
fn fixed_len_delta_byte_array_matches_reference() {
    let mut differences = vec![];
    let mut rng = Rng::new(5);
    let options = DeltaBinaryPackedEncoderOptions::try_new(256, 8).unwrap();

    for width in FLBA_WIDTHS {
        for n in [1, 2, 129, 1000] {
            for (name, values) in flba_datasets(width, n, &mut rng) {
                let array = flba_array(&values, width);
                for options in [None, Some(options)] {
                    let mut builder = base_props(WriterVersion::PARQUET_2_0)
                        .set_encoding(Encoding::DELTA_BYTE_ARRAY);
                    let layout = match options {
                        Some(o) => {
                            builder = builder.set_delta_binary_packed_encoder_options(o);
                            DeltaLayout::try_new(o.block_size(), o.mini_blocks_per_block()).unwrap()
                        }
                        None => DeltaLayout::default_for::<i32>(),
                    };
                    let (_, expected) = reference_values(&array, false, builder.build());
                    for chunking in CHUNKINGS {
                        let mut encoder = DeltaByteArrayEncoder::new(layout);
                        let mut out = vec![];
                        encoder.begin(n);
                        for r in chunks(n, chunking) {
                            encoder
                                .put_fixed(&mut out, &values[r.start * width..r.end * width], width)
                                .unwrap();
                        }
                        encoder.finish(&mut out).unwrap();
                        if out != expected {
                            differences
                                .push(format!("{width} {name} n={n} {options:?} {chunking:?}"));
                        }
                    }
                }
            }
        }
    }

    assert!(
        differences.is_empty(),
        "differ from ArrowWriter: {differences:#?}"
    );
}
