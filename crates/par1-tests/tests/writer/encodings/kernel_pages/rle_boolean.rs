//! `RLE` boolean pages.

use std::sync::Arc;

use arrow::array::{ArrayRef, BooleanArray};
use par1_kernel::rle::RleBoolEncoder;
use parquet::basic::Encoding;
use parquet::file::properties::WriterVersion;

use super::*;

pub(super) fn bool_datasets(n: usize, rng: &mut Rng) -> Vec<(&'static str, Vec<bool>)> {
    let mut runs = |max: usize| {
        let mut v = Vec::with_capacity(n);
        let mut b = rng.bool(0.5);
        while v.len() < n {
            let len = 1 + rng.below(max);
            v.extend(std::iter::repeat_n(b, len.min(n - v.len())));
            b = !b;
        }

        v
    };

    let short_runs = runs(6);
    let runs_20 = runs(20);
    let long_runs = runs(3000);

    vec![
        ("all_true", vec![true; n]),
        ("all_false", vec![false; n]),
        ("alternating", (0..n).map(|i| i % 2 == 0).collect()),
        ("random", (0..n).map(|_| rng.bool(0.5)).collect()),
        ("sparse", (0..n).map(|_| rng.bool(0.02)).collect()),
        ("short_runs", short_runs),
        ("runs_20", runs_20),
        ("long_runs", long_runs),
        ("runs_of_7", (0..n).map(|i| (i / 7) % 2 == 0).collect()),
        ("runs_of_8", (0..n).map(|i| (i / 8) % 2 == 0).collect()),
        ("runs_of_9", (0..n).map(|i| (i / 9) % 2 == 0).collect()),
        ("runs_of_15", (0..n).map(|i| (i / 15) % 3 == 0).collect()),
        ("one_true", (0..n).map(|i| i == n / 2).collect()),
    ]
}

fn bool_sizes() -> Vec<usize> {
    let mut sizes: Vec<usize> = (1..=70).collect();
    sizes.extend([
        127, 128, 129, 503, 504, 505, 511, 512, 513, 1000, 1017, 10_000,
    ]);
    sizes
}

pub(super) fn bitmap(bits: &[bool], offset: usize) -> Vec<u8> {
    let mut out = vec![0u8; (offset + bits.len()).div_ceil(8)];
    for (i, &b) in bits.iter().enumerate() {
        out[(offset + i) / 8] |= u8::from(b) << ((offset + i) % 8);
    }
    out
}

/// Encodes `bits` in runs of `chunking`, each pushed as a bitmap at an odd
/// offset, as words, or as constants.
pub(super) fn encode_bools(bits: &[bool], chunking: Chunking) -> Vec<u8> {
    let mut encoder = RleBoolEncoder::new();
    let mut out = vec![];
    encoder.begin(&mut out);

    for (k, r) in chunks(bits.len(), chunking).into_iter().enumerate() {
        let run = &bits[r];

        if !run.is_empty() && run.iter().all(|&b| b == run[0]) && k % 2 == 0 {
            encoder.push_constant(&mut out, run[0], run.len());
        } else if run.len() <= 64 && k % 3 == 1 {
            let word = run.iter().rev().fold(0u64, |w, &b| (w << 1) | u64::from(b));
            encoder.push_bits(&mut out, word, run.len() as u32);
        } else {
            let offset = k % 13;
            encoder.push_bitmap(&mut out, &bitmap(run, offset), offset, run.len());
        }
    }

    assert_eq!(encoder.len(), bits.len());
    let estimate = encoder.estimated_len(out.len());
    encoder.finish(&mut out);
    assert!(out.len() <= estimate && estimate <= out.len() + 1);
    assert!(out.len() <= RleBoolEncoder::max_encoded_len(bits.len()));
    out
}

#[test]
fn rle_booleans_match_reference() {
    let mut differences = vec![];
    let mut rng = Rng::new(6);
    for n in bool_sizes() {
        for (name, bits) in bool_datasets(n, &mut rng) {
            let array: ArrayRef = Arc::new(BooleanArray::from(bits.clone()));

            for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
                let (encoding, expected) =
                    reference_values(&array, false, props(Encoding::RLE, version));
                assert_eq!(encoding, Encoding::RLE);

                for chunking in CHUNKINGS {
                    if encode_bools(&bits, chunking) != expected {
                        differences.push(format!("{name} n={n} {version:?} {chunking:?}"));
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
