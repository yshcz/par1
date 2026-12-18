//! Nullable columns: the values of pages with levels.

use std::sync::Arc;

use arrow::array::{ArrayRef, BooleanArray, Float32Array, Int64Array, StringArray};
use par1_arrow::writer::{DataPageVersion, Encoding};
use par1_kernel::delta::DeltaLayout;

use super::byte_array::{binary, encode_dba, encode_dlba};
use super::byte_stream_split::encode_bss;
use super::delta::encode_dbp;
use super::rle_boolean::encode_bools;
use super::*;

#[test]
fn nullable_pages_match_reference() {
    let mut rng = Rng::new(9);
    let mut differences = vec![];
    for n in [5, 300, 3000] {
        for p_valid in [0.0, 0.1, 0.9] {
            let valid: Vec<bool> = (0..n).map(|_| rng.bool(p_valid)).collect();
            let ints: Vec<Option<i64>> = valid
                .iter()
                .map(|&v| v.then(|| rng.next() as i64 >> rng.below(64)))
                .collect();

            let present: Vec<i64> = ints.iter().flatten().copied().collect();
            let strings: Vec<Option<String>> = valid
                .iter()
                .map(|&v| v.then(|| format!("key-{:05}", rng.below(2000))))
                .collect();

            let present_strings: Vec<Vec<u8>> = strings
                .iter()
                .flatten()
                .map(|s| s.clone().into_bytes())
                .collect();

            let bools: Vec<Option<bool>> =
                valid.iter().map(|&v| v.then(|| rng.bool(0.7))).collect();
            let present_bools: Vec<bool> = bools.iter().flatten().copied().collect();
            let floats: Vec<Option<f32>> = valid
                .iter()
                .map(|&v| v.then(|| rng.next() as f32))
                .collect();

            let present_floats: Vec<f32> = floats.iter().flatten().copied().collect();

            for version in [DataPageVersion::V1, DataPageVersion::V2] {
                let label = |e: Encoding| format!("{e} n={n} valid={p_valid} {version:?}");
                let array: ArrayRef = Arc::new(Int64Array::from(ints.clone()));
                let (_, expected) = reference_values(
                    &array,
                    true,
                    &options(Encoding::DELTA_BINARY_PACKED, version),
                );

                if encode_dbp(
                    &present,
                    DeltaLayout::default_for::<i64>(),
                    Chunking::Random(1),
                ) != expected
                {
                    differences.push(label(Encoding::DELTA_BINARY_PACKED));
                }

                let array: ArrayRef = Arc::new(StringArray::from(strings.clone()));
                let present = binary(&present_strings);
                let (_, expected) = reference_values(
                    &array,
                    true,
                    &options(Encoding::DELTA_LENGTH_BYTE_ARRAY, version),
                );

                if encode_dlba(&present, Chunking::Random(2), false) != expected {
                    differences.push(label(Encoding::DELTA_LENGTH_BYTE_ARRAY));
                }

                let (_, expected) =
                    reference_values(&array, true, &options(Encoding::DELTA_BYTE_ARRAY, version));

                if encode_dba(&present, Chunking::Random(3), true) != expected {
                    differences.push(label(Encoding::DELTA_BYTE_ARRAY));
                }

                let array: ArrayRef = Arc::new(BooleanArray::from(bools.clone()));
                let (_, expected) =
                    reference_values(&array, true, &options(Encoding::RLE, version));

                if encode_bools(&present_bools, Chunking::Random(4)) != expected {
                    differences.push(label(Encoding::RLE));
                }

                let array: ArrayRef = Arc::new(Float32Array::from(floats.clone()));
                let (_, expected) =
                    reference_values(&array, true, &options(Encoding::BYTE_STREAM_SPLIT, version));
                let bytes: Vec<u8> = present_floats
                    .iter()
                    .flat_map(|f| f.to_le_bytes())
                    .collect();

                if encode_bss(&bytes, 4, Chunking::Random(5)) != expected {
                    differences.push(label(Encoding::BYTE_STREAM_SPLIT));
                }
            }
        }
    }

    assert!(
        differences.is_empty(),
        "differ from ArrowWriter: {differences:#?}"
    );
}
