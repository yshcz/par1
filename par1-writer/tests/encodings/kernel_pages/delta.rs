//! `DELTA_BINARY_PACKED` pages and layouts.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, FixedSizeBinaryArray, Int32Array, Int64Array, StringArray,
};
use par1_kernel::delta::{DeltaBitPackEncoder, DeltaInt, DeltaLayout};
use parquet::basic::Encoding;
use parquet::file::properties::{DeltaBinaryPackedEncoderOptions, WriterVersion};

use super::*;

pub(super) fn dbp_sizes() -> Vec<usize> {
    let mut sizes = vec![1, 2, 3, 5, 17, 1000, 4097];
    for b in [32, 64, 128, 256, 512, 1024] {
        sizes.extend([b - 1, b, b + 1, b + 2]);
    }

    sizes.push(65_537);
    sizes
}

pub(super) fn encode_dbp<T: DeltaInt>(
    values: &[T],
    layout: DeltaLayout,
    chunking: Chunking,
) -> Vec<u8> {
    let mut encoder = DeltaBitPackEncoder::<T>::new(layout);
    let mut out = vec![];
    encoder.begin(values.len());

    for r in chunks(values.len(), chunking) {
        encoder.put(&mut out, &values[r]);
    }

    encoder.finish(&mut out).unwrap();
    assert!(out.len() <= encoder.max_encoded_len(values.len()));
    out
}

/// Differences of the pages of `values` from those of `ArrowWriter`.
fn check_dbp<T: DeltaInt>(
    label: &str,
    values: &[T],
    array: &ArrayRef,
    options: Option<DeltaBinaryPackedEncoderOptions>,
    differences: &mut Vec<String>,
) {
    let mut builder =
        base_props(WriterVersion::PARQUET_2_0).set_encoding(Encoding::DELTA_BINARY_PACKED);
    let layout = match options {
        Some(o) => {
            builder = builder.set_delta_binary_packed_encoder_options(o);
            DeltaLayout::try_new(o.block_size(), o.mini_blocks_per_block()).unwrap()
        }
        None => DeltaLayout::default_for::<T>(),
    };

    let (encoding, expected) = reference_values(array, false, builder.build());
    assert_eq!(encoding, Encoding::DELTA_BINARY_PACKED);
    let chunking = Chunking::Random(values.len() as u64);
    let ours = encode_dbp(values, layout, chunking);

    if ours != expected {
        differences.push(format!(
            "{label} n={} layout={layout:?}: {} vs {} bytes",
            values.len(),
            ours.len(),
            expected.len()
        ));
    }
}

#[test]
fn delta_binary_packed_matches_reference() {
    let mut differences = vec![];
    let mut rng = Rng::new(1);
    for n in dbp_sizes() {
        for (name, values) in int_patterns!(i32, n, &mut rng) {
            let array: ArrayRef = Arc::new(Int32Array::from(values.clone()));
            check_dbp(
                &format!("i32 {name}"),
                &values,
                &array,
                None,
                &mut differences,
            );
        }

        for (name, values) in int_patterns!(i64, n, &mut rng) {
            let array: ArrayRef = Arc::new(Int64Array::from(values.clone()));
            check_dbp(
                &format!("i64 {name}"),
                &values,
                &array,
                None,
                &mut differences,
            );
        }
    }

    assert!(
        differences.is_empty(),
        "differ from ArrowWriter: {differences:#?}"
    );
}

#[test]
fn delta_binary_packed_layouts_match_reference() {
    let layouts = [(128, 1), (128, 4), (256, 8), (512, 4), (1024, 32)];
    let mut differences = vec![];
    let mut rng = Rng::new(2);
    for (block, miniblocks) in layouts {
        let options = DeltaBinaryPackedEncoderOptions::try_new(block, miniblocks).unwrap();
        assert_eq!(
            DeltaLayout::try_new(options.block_size(), options.mini_blocks_per_block()).unwrap(),
            DeltaLayout::try_new(block, miniblocks).unwrap()
        );

        for n in [1, 2, 33, 129, block, block + 1, block + 2, 3 * block + 77] {
            for (name, values) in int_patterns!(i32, n, &mut rng) {
                let array: ArrayRef = Arc::new(Int32Array::from(values.clone()));
                check_dbp(
                    &format!("i32 {name}"),
                    &values,
                    &array,
                    Some(options),
                    &mut differences,
                );
            }

            for (name, values) in int_patterns!(i64, n, &mut rng) {
                let array: ArrayRef = Arc::new(Int64Array::from(values.clone()));
                check_dbp(
                    &format!("i64 {name}"),
                    &values,
                    &array,
                    Some(options),
                    &mut differences,
                );
            }
        }
    }

    assert!(
        differences.is_empty(),
        "differ from ArrowWriter: {differences:#?}"
    );
}

#[test]
fn delta_layouts_are_validated() {
    for (block, miniblocks) in [(0, 1), (64, 2), (128, 0), (128, 3), (128, 8), (384, 3)] {
        assert_eq!(
            DeltaLayout::try_new(block, miniblocks).is_ok(),
            DeltaBinaryPackedEncoderOptions::try_new(block, miniblocks).is_ok(),
            "{block} {miniblocks}"
        );
    }

    assert!(DeltaLayout::try_new(384, 3).is_ok());
    assert!(DeltaLayout::try_new(128, 8).is_err());
}

/// Version 2 pages of columns without a dictionary default to the encodings
/// of the kernels, which `ArrowWriter` writes as when asked for them.
#[test]
fn version_2_defaults() {
    let ints: ArrayRef = Arc::new(Int64Array::from_iter_values((0..5000).map(|i| i * 7)));
    let strings: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..3000).map(|i| format!("value {}", i / 3)),
    ));

    let flba: ArrayRef = Arc::new(
        FixedSizeBinaryArray::try_from_iter((0..2000u32).map(|i| i.to_be_bytes())).unwrap(),
    );

    let bools: ArrayRef = Arc::new(BooleanArray::from_iter(
        (0..3000).map(|i| Some(i % 50 < 30)),
    ));

    for (array, encoding) in [
        (ints, Encoding::DELTA_BINARY_PACKED),
        (strings, Encoding::DELTA_BYTE_ARRAY),
        (flba, Encoding::DELTA_BYTE_ARRAY),
        (bools, Encoding::RLE),
    ] {
        let default = reference_values(
            &array,
            false,
            base_props(WriterVersion::PARQUET_2_0).build(),
        );

        let explicit = reference_values(&array, false, props(encoding, WriterVersion::PARQUET_2_0));
        assert_eq!(default.0, encoding);
        assert_eq!(default, explicit);

        // Version 1 pages default to PLAIN
        let v1 = reference_values(
            &array,
            false,
            base_props(WriterVersion::PARQUET_1_0).build(),
        );

        assert_eq!(v1.0, Encoding::PLAIN);
    }
}
