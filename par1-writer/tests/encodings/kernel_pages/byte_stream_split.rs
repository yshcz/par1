//! `BYTE_STREAM_SPLIT` pages.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Float32Array, Float64Array, Int32Array, Int64Array};
use par1_kernel::byte_stream_split::ByteStreamSplitEncoder;
use parquet::basic::Encoding;
use parquet::file::properties::WriterVersion;

use super::byte_array::{FLBA_WIDTHS, flba_array};
use super::*;

pub(super) fn encode_bss(values: &[u8], width: usize, chunking: Chunking) -> Vec<u8> {
    let mut encoder = ByteStreamSplitEncoder::try_new(width).unwrap();
    let n = values.len() / width;
    let mut out = b"prefix".to_vec();
    encoder.begin(&mut out, n);

    for r in chunks(n, chunking) {
        encoder
            .put(&mut out, &values[r.start * width..r.end * width])
            .unwrap();
    }

    encoder.finish().unwrap();
    assert_eq!(out.len() - 6, encoder.max_encoded_len(n));
    out.split_off(6)
}

#[test]
fn byte_stream_split_matches_reference() {
    let mut differences = vec![];
    let mut rng = Rng::new(8);
    for n in [1, 2, 15, 16, 17, 100, 1000, 65_537] {
        let bits: Vec<u64> = (0..n).map(|_| rng.next()).collect();
        let sensor: Vec<f64> = (0..n)
            .map(|i| 20.0 + (i as f64 / 50.0).sin() * 3.0)
            .collect();

        let arrays: Vec<(&str, ArrayRef, usize)> = vec![
            (
                "f32",
                Arc::new(Float32Array::from_iter_values(
                    bits.iter().map(|&b| f32::from_bits(b as u32)),
                )),
                4,
            ),
            (
                "f64",
                Arc::new(Float64Array::from_iter_values(
                    bits.iter().map(|&b| f64::from_bits(b)),
                )),
                8,
            ),
            ("f64 sensor", Arc::new(Float64Array::from(sensor)), 8),
            (
                "i32",
                Arc::new(Int32Array::from_iter_values(bits.iter().map(|&b| b as i32))),
                4,
            ),
            (
                "i64",
                Arc::new(Int64Array::from_iter_values(bits.iter().map(|&b| b as i64))),
                8,
            ),
        ];

        for (name, array, width) in arrays {
            let (encoding, expected) = reference_values(
                &array,
                false,
                props(Encoding::BYTE_STREAM_SPLIT, WriterVersion::PARQUET_1_0),
            );

            assert_eq!(encoding, Encoding::BYTE_STREAM_SPLIT);
            let values = array.to_data().buffers()[0].as_slice()[..n * width].to_vec();

            for chunking in CHUNKINGS {
                if encode_bss(&values, width, chunking) != expected {
                    differences.push(format!("{name} n={n} {chunking:?}"));
                }
            }

            // Typed input
            let mut encoder = ByteStreamSplitEncoder::try_new(width).unwrap();
            let mut out = vec![];
            encoder.begin(&mut out, n);

            match name {
                "f32" => encoder.put_values(
                    &mut out,
                    array
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .unwrap()
                        .values(),
                ),
                "i32" => encoder.put_values(
                    &mut out,
                    array
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .unwrap()
                        .values(),
                ),
                "i64" => encoder.put_map(
                    &mut out,
                    array
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .values(),
                    |v: i64| v.to_le_bytes(),
                ),
                _ => encoder.put_values(
                    &mut out,
                    array
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .unwrap()
                        .values(),
                ),
            }
            .unwrap();
            encoder.finish().unwrap();

            if out != expected {
                differences.push(format!("{name} n={n} typed"));
            }
        }

        for width in FLBA_WIDTHS {
            let values = rng.bytes(n * width);
            let array = flba_array(&values, width);
            let (_, expected) = reference_values(
                &array,
                false,
                props(Encoding::BYTE_STREAM_SPLIT, WriterVersion::PARQUET_2_0),
            );
            for chunking in CHUNKINGS {
                if encode_bss(&values, width, chunking) != expected {
                    differences.push(format!("flba({width}) n={n} {chunking:?}"));
                }
            }
        }
    }

    assert!(
        differences.is_empty(),
        "differ from ArrowWriter: {differences:#?}"
    );
}

#[test]
fn byte_stream_split_rejects_misuse() {
    assert!(ByteStreamSplitEncoder::try_new(0).is_err());
    let mut encoder = ByteStreamSplitEncoder::try_new(4).unwrap();
    let mut out = vec![];
    encoder.begin(&mut out, 2);
    assert!(encoder.put(&mut out, &[1, 2, 3]).is_err());
    assert!(encoder.put_values(&mut out, &[1i64]).is_err());
    assert!(encoder.put(&mut out, &[0; 12]).is_err());
    encoder.put(&mut out, &[0; 4]).unwrap();
    assert!(encoder.finish().is_err());
}
