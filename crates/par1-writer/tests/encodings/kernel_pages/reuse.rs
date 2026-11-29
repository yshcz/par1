//! Encoders reused across pages, their size bounds and their estimates.

use par1_kernel::byte_stream_split::ByteStreamSplitEncoder;
use par1_kernel::delta::{
    DeltaBitPackEncoder, DeltaByteArrayEncoder, DeltaInt, DeltaLayout, DeltaLengthEncoder,
};
use par1_kernel::rle::RleBoolEncoder;

use super::byte_array::{binary, byte_datasets};
use super::byte_stream_split::encode_bss;
use super::delta::encode_dbp;
use super::rle_boolean::{bitmap, bool_datasets, encode_bools};
use super::*;

/// One encoder of each kind writes 1,000 pages of varying sizes and contents
/// into one reserved segment, each equal to the page of a new encoder, and
/// within the bound reserved for it.
#[test]
fn reused_for_1000_pages() {
    let mut rng = Rng::new(10);
    let layout64 = DeltaLayout::default_for::<i64>();
    let layout32 = DeltaLayout::default_for::<i32>();
    let mut dbp = DeltaBitPackEncoder::<i64>::new(layout64);
    let mut dlba = DeltaLengthEncoder::new(layout32);
    let mut dba = DeltaByteArrayEncoder::new(layout32);
    let mut rle = RleBoolEncoder::new();
    let mut bss = ByteStreamSplitEncoder::try_new(8).unwrap();
    let mut segment: Vec<u8> = vec![];
    for page in 0..1000 {
        let n = match page % 50 {
            0 => 5000 + rng.below(3000),
            1 => 0,
            _ => rng.below(400),
        };

        let kind = page % 5;
        let ints = &int_patterns!(i64, n, &mut rng)[rng.below(10)].1;
        let bound;
        let start = segment.len();
        let fresh = match kind {
            0 => {
                bound = dbp.max_encoded_len(n);
                segment.reserve(bound);
                let capacity = segment.capacity();
                dbp.begin(n);

                for r in chunks(n, Chunking::Random(page)) {
                    dbp.put(&mut segment, &ints[r]);
                }

                dbp.finish(&mut segment).unwrap();
                assert_eq!(segment.capacity(), capacity, "page {page}");
                encode_dbp(ints, layout64, Chunking::Whole)
            }
            1 | 2 => {
                let values = &byte_datasets(n, &mut rng)[rng.below(8)].1;
                let array = binary(values);
                let (offsets, data) = (array.value_offsets(), array.value_data());
                let mut new = vec![];

                if kind == 1 {
                    bound = dlba.max_encoded_len(n, data.len());
                    segment.reserve(bound);
                    let capacity = segment.capacity();
                    dlba.encode(&mut segment, offsets, data).unwrap();
                    assert_eq!(segment.capacity(), capacity, "page {page}");
                    DeltaLengthEncoder::new(layout32)
                        .encode(&mut new, offsets, data)
                        .unwrap();
                } else {
                    bound = dba.max_encoded_len(n, data.len());
                    segment.reserve(bound);
                    let capacity = segment.capacity();
                    dba.encode(&mut segment, offsets, data).unwrap();
                    assert_eq!(segment.capacity(), capacity, "page {page}");
                    DeltaByteArrayEncoder::new(layout32)
                        .encode(&mut new, offsets, data)
                        .unwrap();
                }

                new
            }
            3 => {
                let bits = &bool_datasets(n, &mut rng)[rng.below(13)].1;
                bound = RleBoolEncoder::max_encoded_len(n);
                segment.reserve(bound);
                let capacity = segment.capacity();
                rle.begin(&mut segment);
                let map = bitmap(bits, 3);
                rle.push_bitmap(&mut segment, &map, 3, n);
                rle.finish(&mut segment);
                assert_eq!(segment.capacity(), capacity, "page {page}");
                encode_bools(bits, Chunking::Whole)
            }
            _ => {
                bound = bss.max_encoded_len(n);
                segment.reserve(bound);
                let capacity = segment.capacity();
                bss.begin(&mut segment, n);

                for r in chunks(n, Chunking::Random(page)) {
                    bss.put_values(&mut segment, &ints[r]).unwrap();
                }

                bss.finish().unwrap();
                assert_eq!(segment.capacity(), capacity, "page {page}");
                let bytes: Vec<u8> = ints.iter().flat_map(|v| v.to_le_bytes()).collect();
                encode_bss(&bytes, 8, Chunking::Whole)
            }
        };

        assert!(
            segment.len() - start <= bound,
            "page {page} exceeds its bound"
        );

        assert!(
            segment[start..] == fresh[..],
            "page {page} (kind {kind}) differs"
        );
    }
}

/// The running estimates never under-report the size of the page if it
/// ended there, and over-report by at most the documented margins.
#[test]
fn running_estimates() {
    let mut rng = Rng::new(11);
    fn check_dbp_estimates<T: DeltaInt>(values: &[T], layout: DeltaLayout, chunking: Chunking) {
        let mut encoder = DeltaBitPackEncoder::<T>::new(layout);
        let mut out = vec![];
        encoder.begin(values.len());
        let margin = layout.estimate_margin::<T>();

        for r in chunks(values.len(), chunking) {
            encoder.put(&mut out, &values[r]);
            let estimate = encoder.estimated_len();
            let mut ended = out.clone();

            // The count of the header differs, which is an error but not a
            // difference in size
            let _ = encoder.clone().finish(&mut ended);
            assert!(estimate >= ended.len(), "{} < {}", estimate, ended.len());

            assert!(
                estimate - ended.len() < margin,
                "{} - {} >= {margin}",
                estimate,
                ended.len()
            );
        }
    }

    for n in [0, 1, 2, 100, 3000] {
        for (_, values) in int_patterns!(i32, n, &mut rng) {
            check_dbp_estimates(
                &values,
                DeltaLayout::default_for::<i32>(),
                Chunking::Random(3),
            );

            check_dbp_estimates(
                &values,
                DeltaLayout::try_new(512, 2).unwrap(),
                Chunking::Random(4),
            );
        }

        for (_, values) in int_patterns!(i64, n, &mut rng) {
            check_dbp_estimates(
                &values,
                DeltaLayout::default_for::<i64>(),
                Chunking::Random(5),
            );
        }

        for (_, values) in byte_datasets(n, &mut rng) {
            let array = binary(&values);
            let (offsets, data) = (array.value_offsets(), array.value_data());
            let margin = 2 * DeltaLayout::default_for::<i32>().estimate_margin::<i32>();
            let mut encoder = DeltaByteArrayEncoder::new(DeltaLayout::default_for::<i32>());
            let mut out = vec![];
            encoder.begin(n);

            for r in chunks(n, Chunking::Random(6)) {
                encoder
                    .put(&mut out, &offsets[r.start..=r.end], data)
                    .unwrap();
                let estimate = encoder.estimated_len();
                let mut ended = out.clone();
                let _ = encoder.clone().finish(&mut ended);
                assert!(estimate >= ended.len() && estimate - ended.len() < margin);
            }
        }

        for (_, bits) in bool_datasets(n, &mut rng) {
            let mut encoder = RleBoolEncoder::new();
            let mut out = vec![];
            encoder.begin(&mut out);

            for r in chunks(n, Chunking::Random(7)) {
                encoder.push_bitmap(&mut out, &bitmap(&bits[r.clone()], 0), 0, r.len());
                let estimate = encoder.estimated_len(out.len());
                let mut ended = out.clone();
                encoder.clone().finish(&mut ended);
                assert!(estimate >= ended.len() && estimate - ended.len() <= 1);
            }
        }
    }
}
