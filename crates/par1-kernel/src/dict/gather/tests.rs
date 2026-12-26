use super::*;
use crate::plain::decode_bytes::decode_views;
use crate::rle::{HybridDecoder, encode_hybrid, foreign_stream, key_bit_width};
use crate::spread::tests::random_validity;
use crate::test_sizes::{StdRng, lengths, or_miri, random_bytes};
use arrow_array::{Array, BinaryArray, BinaryViewArray};
use arrow_buffer::{Buffer, OffsetBuffer};
use par1_ir::Offset;
use rand::prelude::*;

fn random_indices(rng: &mut StdRng, n: usize, dict: usize) -> Vec<u32> {
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let i = match rng.random_range(0..10) {
            0 => (dict as u32).saturating_sub(1),
            _ => rng.random_range(0..dict.max(1) as u32),
        };
        // Runs, so that the encoder writes RLE runs too
        let len = if rng.random_bool(0.3) {
            rng.random_range(1..40)
        } else {
            1
        };
        v.extend(std::iter::repeat_n(i, len.min(n - v.len())));
    }
    v
}

/// The hybrid encoding of `indices` at the bit width of `dict` values.
fn encoded(rng: &mut StdRng, indices: &[u32], dict: usize) -> (Vec<u8>, u8) {
    let bit_width = key_bit_width(dict).max(rng.random_range(0..3));
    let mut out = Vec::new();
    encode_hybrid(indices, bit_width, &mut out).unwrap();
    (out, bit_width)
}

fn model<T: Copy + Default>(dict: &[T], indices: &[u32], valid: Option<&[bool]>) -> Vec<T> {
    match valid {
        None => indices.iter().map(|&i| dict[i as usize]).collect(),
        Some(valid) => {
            let mut it = indices.iter();
            valid
                .iter()
                .map(|&v| {
                    if v {
                        dict[*it.next().unwrap() as usize]
                    } else {
                        T::default()
                    }
                })
                .collect()
        }
    }
}

#[test]
fn narrow_u8_u16_short_and_unaligned_runs_match_model() {
    fn check<T: Pod + Default + PartialEq + std::fmt::Debug>(dict_fn: impl Fn(usize) -> T) {
        let mut rng = StdRng::seed_from_u64(0x5eed_1616);
        let ns: &[usize] = or_miri(
            &[0, 1, 7, 8, 9, 15, 16, 23, 24, 31, 32, 40, 73],
            &[0, 1, 8, 33],
        );
        for bw in 1u8..=8 {
            let full = 1usize << bw;
            let dict_lens = if cfg!(miri) && !matches!(bw, 1 | 4 | 8) {
                vec![(full - 1).max(1)]
            } else {
                vec![full, (full - 1).max(1)]
            };
            for dict_len in dict_lens {
                let dict: Vec<T> = (0..dict_len).map(&dict_fn).collect();
                for &n in ns {
                    let indices: Vec<u32> = (0..n)
                        .map(|_| rng.random_range(0..dict_len as u32))
                        .collect();
                    let want = model(&dict, &indices, None);
                    let mut stream = Vec::new();
                    encode_hybrid(&indices, bw, &mut stream).unwrap();
                    let splits = or_miri(vec![0usize, 1, 3, 7, 8, 16, 24, n], vec![0usize, 3, n]);
                    for split in splits {
                        let split = split.min(n);
                        let mut dec = HybridDecoder::new(&stream, bw).unwrap();
                        let mut out = Vec::new();
                        decode_dict(&mut dec.as_bound(), &dict, split, &mut out).unwrap();
                        decode_dict(&mut dec.as_bound(), &dict, n - split, &mut out).unwrap();
                        assert_eq!(out, want, "bw={bw} dict_len={dict_len} n={n} split={split}");
                    }
                    if dict_len < full && n > 0 {
                        let mut bad = indices;
                        bad[n - 1] = dict_len as u32;
                        let mut stream = Vec::new();
                        encode_hybrid(&bad, bw, &mut stream).unwrap();
                        let mut dec = HybridDecoder::new(&stream, bw).unwrap();
                        let mut out = Vec::new();
                        assert!(decode_dict(&mut dec.as_bound(), &dict, n, &mut out).is_err());
                    }
                }
            }
        }
    }
    check(|i| (i as u8).wrapping_mul(37).wrapping_add(5));
    check(|i| (i as u16).wrapping_mul(1009).wrapping_add(17));
}

#[test]
fn narrow_wide_units_cover_rle_fill_lengths_and_two_byte_headers() {
    fn check<T: Pod + Default + PartialEq + std::fmt::Debug>(dict_fn: impl Fn(usize) -> T) {
        let run_lens: &[usize] = or_miri(
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 64, 130],
            &[1, 8, 130],
        );
        for bw in 1u8..=8 {
            let full = 1usize << bw;
            let dict_lens = if cfg!(miri) && !matches!(bw, 1 | 4 | 8) {
                vec![(full - 1).max(1)]
            } else {
                vec![full, (full - 1).max(1)]
            };
            for dict_len in dict_lens {
                let dict: Vec<T> = (0..dict_len).map(&dict_fn).collect();
                let mut indices = Vec::new();
                for (r, &run_len) in run_lens.iter().enumerate() {
                    let val = (r % dict_len) as u32;
                    indices.extend(std::iter::repeat_n(val, run_len));
                    for k in 0..8usize {
                        indices.push(((r + k) % dict_len) as u32);
                    }
                }
                let want = model(&dict, &indices, None);
                let mut stream = Vec::new();
                encode_hybrid(&indices, bw, &mut stream).unwrap();
                let chunks = or_miri(
                    vec![1usize, 3, 7, 13, 64, 129, indices.len()],
                    vec![7usize, indices.len()],
                );
                for chunk in chunks {
                    let mut dec = HybridDecoder::new(&stream, bw).unwrap();
                    let mut out = Vec::new();
                    let mut pos = 0;
                    while pos < indices.len() {
                        let take = chunk.min(indices.len() - pos);
                        decode_dict(&mut dec.as_bound(), &dict, take, &mut out).unwrap();
                        pos += take;
                    }
                    assert_eq!(out, want, "bw={bw} dict_len={dict_len} chunk={chunk}");
                }
            }
        }
    }
    check(|i| (i as u32).wrapping_mul(2654435761));
    check(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    check(|i| u128::from(i as u64).wrapping_mul(0x0123_4567_89ab_cdef_fedc_ba98_7654_3211));
}

#[test]
fn fixed_matches_model() {
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..or_miri(400, 5) {
        let dict_len = rng.random_range(1..or_miri(300, 64));
        let dict: Vec<i64> = (0..dict_len).map(|_| rng.random()).collect();
        let n = rng.random_range(0..or_miri(700, 140));
        let indices = random_indices(&mut rng, n, dict_len);
        let want = model(&dict, &indices, None);

        let mut out = vec![1i64];
        gather(&dict, &indices, &mut out).unwrap();
        assert_eq!(out[1..], want);

        let (stream, bit_width) = encoded(&mut rng, &indices, dict_len);
        let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
        let split = rng.random_range(0..=n);
        let mut out = vec![1i64];
        decode_dict(&mut dec.as_bound(), &dict, split, &mut out).unwrap();
        decode_dict(&mut dec.as_bound(), &dict, n - split, &mut out).unwrap();
        assert_eq!(out[1..], want);

        if n > 0 {
            let mut bad = indices.clone();
            let at = rng.random_range(0..n);
            bad[at] = rng.random_range(dict_len as u32..=u32::MAX);
            let mut out = vec![1i64];
            assert!(gather(&dict, &bad, &mut out).is_err());
            assert_eq!(out, [1]);
            assert!(gather(&dict[..0], &indices, &mut out).is_err());
            let short = &dict[..*indices.iter().max().unwrap() as usize];
            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            assert!(decode_dict(&mut dec.as_bound(), short, n, &mut out).is_err());
            assert_eq!(out, [1]);
        }
    }
    assert!(gather::<u8>(&[], &[], &mut Vec::new()).is_ok());
    assert_eq!(max_index(&[]), 0);
    assert_eq!(max_index(&[3, u32::MAX, 0]), u32::MAX);
}

#[test]
fn spaced_matches_model() {
    let mut rng = StdRng::seed_from_u64(2);
    for _ in 0..or_miri(400, 4) {
        let n = rng.random_range(0..or_miri(1500, 260));
        let (bits, shift, valid) = random_validity(&mut rng, n);
        let validity = BitSlice::try_new(&bits, shift, n).unwrap();
        let dict: Vec<u128> = (0..rng.random_range(1..50)).map(|_| rng.random()).collect();
        let indices = random_indices(&mut rng, validity.valid_count(), dict.len());
        let want = model(&dict, &indices, Some(&valid));
        let mut out = vec![9];
        gather_spaced(&dict, &indices, &validity, &mut out).unwrap();
        assert_eq!(out[0], 9);
        assert_eq!(out[1..], want);

        let (stream, bit_width) = encoded(&mut rng, &indices, dict.len());
        let mut out = vec![9];
        let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
        decode_dict_spaced(&mut dec.as_bound(), &dict, &validity, &mut out).unwrap();
        assert_eq!(out[1..], want);

        if !indices.is_empty() {
            assert!(gather_spaced(&dict, &indices[1..], &validity, &mut out).is_err());
            let mut bad = indices.clone();
            bad[0] = dict.len() as u32;
            assert!(gather_spaced(&dict, &bad, &validity, &mut out).is_err());
            let short = &dict[..*indices.iter().max().unwrap() as usize];
            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            let mut out = vec![9];
            assert!(decode_dict_spaced(&mut dec.as_bound(), short, &validity, &mut out).is_err());
            assert_eq!(out, [9]);
        }
    }
}

fn random_dict(rng: &mut StdRng) -> Vec<Vec<u8>> {
    (0..rng.random_range(1..40))
        .map(|_| {
            let len = [0, 1, 4, 11, 12, 13, 16, 17, 30][rng.random_range(0..9)];
            (0..len).map(|_| rng.random()).collect()
        })
        .collect()
}

/// The values of a view array.
fn view_values(views: &[u128], buffers: &[impl AsRef<[u8]>]) -> Vec<Vec<u8>> {
    views
        .iter()
        .map(|&v| {
            let len = v as u32 as usize;
            if len <= 12 {
                v.to_le_bytes()[4..4 + len].to_vec()
            } else {
                let (b, at) = ((v >> 64) as u32 as usize, (v >> 96) as u32 as usize);
                buffers[b].as_ref()[at..at + len].to_vec()
            }
        })
        .collect()
}

fn offset_values<O: Offset>(offsets: &[O], values: &[u8]) -> Vec<Vec<u8>> {
    offsets
        .windows(2)
        .map(|w| values[w[0].as_usize()..w[1].as_usize()].to_vec())
        .collect()
}

fn offset_dict(dict: &[Vec<u8>], lead: usize) -> OffsetDictionary<i64> {
    let mut values = vec![0xaa; lead];
    let mut offsets = vec![lead as i64];
    for v in dict {
        values.extend_from_slice(v);
        offsets.push(values.len() as i64);
    }
    OffsetDictionary::try_new(offsets, values).unwrap()
}

/// The AVX2 build of the byte gather and the portable one agree, limits
/// and bad indices alike.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_bytes_match_portable() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut rng = StdRng::seed_from_u64(17);
    for _ in 0..or_miri(300, 6) {
        let dict = random_dict(&mut rng);
        let offsets_dict = offset_dict(&dict, rng.random_range(0..3));
        let n = rng.random_range(0..or_miri(400, 120));
        let mut indices = random_indices(&mut rng, n, dict.len());
        if n > 0 && rng.random_bool(0.2) {
            indices[rng.random_range(0..n)] = dict.len() as u32;
        }
        let (stream, bit_width) = encoded(&mut rng, &indices, dict.len() + 1);
        let limit = rng.random_range(0..2000);
        let (mut o1, mut v1) = (vec![0i32], Vec::new());
        let (mut o2, mut v2) = (vec![0i32], Vec::new());
        let mut d1 = HybridDecoder::new(&stream, bit_width).unwrap();
        let mut d2 = HybridDecoder::new(&stream, bit_width).unwrap();
        let parts = bytes::Parts::from_dict(&offsets_dict);
        let a = bytes::gather_dict_bytes(&mut d1.as_bound(), parts, n, limit, &mut o1, &mut v1);
        #[expect(
            unsafe_code,
            reason = "test invokes AVX2 gather directly after detection"
        )]
        // SAFETY: [cpu-feature] AVX2 was checked above.
        let b = unsafe {
            bytes::gather_dict_bytes_avx2(&mut d2.as_bound(), parts, n, limit, &mut o2, &mut v2)
        };
        assert_eq!(a.ok(), b.ok());
        assert_eq!((o1, v1), (o2, v2));
    }
}

/// Dictionaries whose values all have the same length, gathered with
/// the fixed-width arrays or not, against the model: limits that stop
/// the batch, offsets that start past values already there, and a bad
/// index at any position, which changes nothing.
#[test]
fn equal_width_bytes_match_model() {
    let mut rng = StdRng::seed_from_u64(31);
    // Under Miri the widths of the arrays and their neighbours
    let widths = or_miri(
        (1..=40).chain([64]).collect(),
        vec![1, 2, 4, 8, 12, 16, 17, 32, 64],
    );
    for width in widths {
        for _ in 0..or_miri(12, 1) {
            let entries = rng.random_range(1..or_miri(70, 32));
            let dict: Vec<Vec<u8>> = (0..entries)
                .map(|_| (0..width).map(|_| rng.random()).collect())
                .collect();
            let offsets_dict = offset_dict(&dict, rng.random_range(0..3));
            assert_eq!(offsets_dict.width(), Some(width));
            let n = rng.random_range(0..or_miri(500, 80));
            let indices = random_indices(&mut rng, n, dict.len());
            let want: Vec<Vec<u8>> = indices.iter().map(|&i| dict[i as usize].clone()).collect();
            let (stream, bit_width) = encoded(&mut rng, &indices, dict.len());

            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            let split = rng.random_range(0..=n);
            let (mut offsets, mut values) = (vec![0i32, 3], vec![1u8, 2, 3]);
            for k in [split, n - split] {
                let taken = decode_dict_bytes(
                    &mut dec.as_bound(),
                    &offsets_dict,
                    k,
                    usize::MAX,
                    &mut offsets,
                    &mut values,
                )
                .unwrap();
                assert_eq!(taken, k);
            }
            assert_eq!(offset_values(&offsets[1..], &values), want);

            // A limit takes the values that fit, and leaves the rest
            let limit = rng.random_range(0..=n * width + 1);
            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            let (mut offsets, mut values) = (Vec::<i64>::new(), Vec::new());
            let taken = decode_dict_bytes(
                &mut dec.as_bound(),
                &offsets_dict,
                n,
                limit,
                &mut offsets,
                &mut values,
            )
            .unwrap();
            assert_eq!(taken, n.min(limit / width));
            let rest = decode_dict_bytes(
                &mut dec.as_bound(),
                &offsets_dict,
                n - taken,
                usize::MAX,
                &mut offsets,
                &mut values,
            )
            .unwrap();
            assert_eq!(rest, n - taken);
            assert_eq!(offset_values(&offsets, &values), want);

            if n > 0 {
                let mut bad = indices.clone();
                bad[rng.random_range(0..n)] = entries as u32;
                let (stream, bit_width) = encoded(&mut rng, &bad, entries + 1);
                let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
                let (mut offsets, mut values) = (vec![0i32, 3], vec![1u8, 2, 3]);
                let r = decode_dict_bytes(
                    &mut dec.as_bound(),
                    &offsets_dict,
                    n,
                    usize::MAX,
                    &mut offsets,
                    &mut values,
                );
                assert!(r.is_err());
                assert_eq!((offsets, values), (vec![0, 3], vec![1, 2, 3]));
            }
        }
    }
    // Not of one width: empty values, or values of two lengths
    let dict = offset_dict(&[vec![], vec![]], 0);
    assert_eq!(dict.width(), None);
    let dict = offset_dict(&[vec![1], vec![2, 3]], 1);
    assert_eq!(dict.width(), None);
}

#[test]
fn bytes_match_model() {
    let mut rng = StdRng::seed_from_u64(3);
    for _ in 0..or_miri(300, 4) {
        let dict = random_dict(&mut rng);
        let offsets_dict = offset_dict(&dict, rng.random_range(0..3));
        let views_dict = offsets_dict.to_views().unwrap();
        assert_eq!(view_values(views_dict.views(), views_dict.buffers()), dict);
        let n = rng.random_range(0..or_miri(400, 120));
        let indices = random_indices(&mut rng, n, dict.len());
        let want: Vec<Vec<u8>> = indices.iter().map(|&i| dict[i as usize].clone()).collect();
        let (stream, bit_width) = encoded(&mut rng, &indices, dict.len());

        // Offsets to offsets, appending to some values already there
        let mut offsets = vec![0i32, 2];
        let mut values = vec![5u8, 6];
        let taken = gather_bytes(
            &offsets_dict,
            &indices,
            usize::MAX,
            &mut offsets,
            &mut values,
        )
        .unwrap();
        assert_eq!(taken, n);
        assert_eq!(offset_values(&offsets[1..], &values), want);
        if !cfg!(miri) {
            let array =
                BinaryArray::try_new(OffsetBuffer::new(offsets.into()), values.into(), None)
                    .unwrap();
            assert_eq!(array.len(), n + 1);
        }

        let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
        let split = rng.random_range(0..=n);
        let (mut offsets, mut values) = (Vec::<i64>::new(), Vec::new());
        for k in [split, n - split] {
            let taken = decode_dict_bytes(
                &mut dec.as_bound(),
                &offsets_dict,
                k,
                usize::MAX,
                &mut offsets,
                &mut values,
            )
            .unwrap();
            assert_eq!(taken, k);
        }
        assert_eq!(offset_values(&offsets, &values), want);

        // Views to views, shifted past other buffers of the output
        let shift = rng.random_range(0..3);
        let mut buffers = vec![Buffer::from_vec(vec![0u8; 3]); shift as usize];
        buffers.extend(views_dict.buffers().iter().map(|b| Buffer::from(b.bytes())));
        let mut views = Vec::new();
        gather_views(&views_dict, &indices, shift, &mut views).unwrap();
        assert_eq!(view_values(&views, &buffers), want);
        if !cfg!(miri) {
            BinaryViewArray::try_new(views.into(), buffers.clone(), None).unwrap();
        }

        let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
        let mut views = vec![0];
        decode_dict_views(&mut dec.as_bound(), &views_dict, shift, split, &mut views).unwrap();
        decode_dict_views(
            &mut dec.as_bound(),
            &views_dict,
            shift,
            n - split,
            &mut views,
        )
        .unwrap();
        assert_eq!(view_values(&views[1..], &buffers), want);

        let len = rng.random_range(0..or_miri(600, 150));
        let (bits, off, valid) = random_validity(&mut rng, len);
        let validity = BitSlice::try_new(&bits, off, len).unwrap();
        let indices = random_indices(&mut rng, validity.valid_count(), dict.len());
        let (stream, bit_width) = encoded(&mut rng, &indices, dict.len());
        let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
        let mut views = Vec::new();
        decode_dict_views_spaced(
            &mut dec.as_bound(),
            &views_dict,
            shift,
            &validity,
            &mut views,
        )
        .unwrap();
        let mut it = indices.iter();
        let want: Vec<Vec<u8>> = valid
            .iter()
            .map(|&v| {
                if v {
                    dict[*it.next().unwrap() as usize].clone()
                } else {
                    vec![]
                }
            })
            .collect();
        assert_eq!(view_values(&views, &buffers), want);
        if !cfg!(miri) {
            BinaryViewArray::try_new(views.into(), buffers, None).unwrap();
        }

        // Out of range indices
        let bad = [dict.len() as u32];
        let (mut offsets, mut values) = (Vec::<i32>::new(), Vec::new());
        assert!(gather_bytes(&offsets_dict, &bad, usize::MAX, &mut offsets, &mut values).is_err());
        assert!(gather_views(&views_dict, &bad, 1, &mut Vec::new()).is_err());
        assert!(offsets.is_empty() && values.is_empty());
    }
}

/// Byte gathers take as many values as fit the limit, and leave the rest
/// for the next call.
#[test]
fn byte_limits() {
    let mut rng = StdRng::seed_from_u64(4);
    for _ in 0..or_miri(300, 4) {
        let dict = random_dict(&mut rng);
        let offsets_dict = offset_dict(&dict, 0);
        let n = rng.random_range(0..or_miri(300, 100));
        let indices = random_indices(&mut rng, n, dict.len());
        let (stream, bit_width) = encoded(&mut rng, &indices, dict.len());
        let limit = rng.random_range(0..200);

        for fused in [false, true] {
            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            let (mut offsets, mut values) = (Vec::<i32>::new(), Vec::new());
            let mut got = 0;
            while got < n {
                let before = values.len();
                let taken = if fused {
                    decode_dict_bytes(
                        &mut dec.as_bound(),
                        &offsets_dict,
                        n - got,
                        limit,
                        &mut offsets,
                        &mut values,
                    )
                } else {
                    gather_bytes(
                        &offsets_dict,
                        &indices[got..],
                        limit,
                        &mut offsets,
                        &mut values,
                    )
                }
                .unwrap();
                let size = |i: &u32| dict[*i as usize].len();
                let sum: usize = indices[got..got + taken].iter().map(size).sum();
                assert_eq!(values.len() - before, sum);
                assert!(sum <= limit);
                if got + taken < n {
                    assert!(sum + size(&indices[got + taken]) > limit);
                }
                if taken == 0 {
                    break;
                }
                got += taken;
            }
            let want: Vec<Vec<u8>> = indices[..got]
                .iter()
                .map(|&i| dict[i as usize].clone())
                .collect();
            assert_eq!(offset_values(&offsets, &values), want);
        }
    }
}

/// Every operation of a decoder over the index streams of other writers,
/// interleaved with the fused kernels at random split points, against the
/// values of the stream.
#[test]
fn foreign_streams_interleaved() {
    let mut rng = StdRng::seed_from_u64(5);
    for _ in 0..or_miri(300, 4) {
        let bit_width = rng.random_range(0..=32u8);
        let n = rng.random_range(0..or_miri(2500, 120));
        let top = match rng.random_range(0..3) {
            0 => u32::MAX,
            _ => rng.random_range(0..or_miri(2000, 80)),
        };
        let (stream, values) = foreign_stream(&mut rng, n, bit_width, top);
        let top = values.iter().copied().max().unwrap_or(0) as usize;
        let dict_len = rng.random_range(1..=top.saturating_add(2).min(or_miri(3000, 100)));
        let fixed: Vec<u32> = (0..dict_len as u32)
            .map(|i| i.wrapping_mul(2_654_435_761))
            .collect();
        let bytes: Vec<Vec<u8>> = (0..dict_len).map(|i| vec![i as u8; i % 19]).collect();
        let offsets_dict = offset_dict(&bytes, 1);
        let views_dict = offsets_dict.to_views().unwrap();

        let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
        let mut pos = 0;
        while pos < n {
            let k = rng.random_range(1..300).min(n - pos);
            let window = &values[pos..pos + k];
            let fits = window.iter().all(|&v| (v as usize) < dict_len);
            let mut probe = dec.clone();
            // Whether the operation succeeded, and whether it reads the
            // dictionary, so that it fails exactly when an index is out of it
            let (ok, reads) = match rng.random_range(0..7) {
                0 => {
                    let mut out = vec![7];
                    let r = decode_dict(&mut probe.as_bound(), &fixed, k, &mut out);
                    if r.is_ok() {
                        assert_eq!(out[1..], model(&fixed, window, None));
                    } else {
                        assert_eq!(out, [7]);
                    }
                    (r.is_ok(), true)
                }
                1 => {
                    let mut out = Vec::new();
                    let r = decode_dict_views(&mut probe.as_bound(), &views_dict, 0, k, &mut out);
                    if r.is_ok() {
                        let want: Vec<Vec<u8>> =
                            window.iter().map(|&i| bytes[i as usize].clone()).collect();
                        assert_eq!(view_values(&out, views_dict.buffers()), want);
                    } else {
                        assert!(out.is_empty());
                    }
                    (r.is_ok(), true)
                }
                2 => {
                    let (mut offsets, mut out) = (vec![0i32], Vec::new());
                    let r = decode_dict_bytes(
                        &mut probe.as_bound(),
                        &offsets_dict,
                        k,
                        usize::MAX,
                        &mut offsets,
                        &mut out,
                    );
                    if let Ok(taken) = r {
                        assert_eq!(taken, k);
                        let want: Vec<Vec<u8>> =
                            window.iter().map(|&i| bytes[i as usize].clone()).collect();
                        assert_eq!(offset_values(&offsets, &out), want);
                    } else {
                        assert_eq!((offsets, out), (vec![0], vec![]));
                    }
                    (r.is_ok(), true)
                }
                3 => {
                    // At most `k <= n - pos` valid slots
                    let (vbits, voff, valid) = random_validity(&mut rng, k);
                    let validity = BitSlice::try_new(&vbits, voff, k).unwrap();
                    let k = validity.valid_count();
                    let window = &values[pos..pos + k];
                    let mut out = Vec::new();
                    let r = decode_dict_spaced(&mut probe.as_bound(), &fixed, &validity, &mut out);
                    if r.is_ok() {
                        assert_eq!(out, model(&fixed, window, Some(&valid)));
                    } else {
                        assert!(out.is_empty());
                    }
                    assert_eq!(r.is_ok(), window.iter().all(|&v| (v as usize) < dict_len));
                    dec = probe;
                    pos += k;
                    if r.is_err() {
                        break;
                    }
                    continue;
                }
                4 => {
                    let mut out = Vec::new();
                    probe.decode_max(k, &mut out).unwrap();
                    assert_eq!(out, window);
                    (true, false)
                }
                5 => {
                    probe.skip(k).unwrap();
                    (true, false)
                }
                _ => {
                    let mut out = Vec::new();
                    let r = probe.decode_checked(k, dict_len as u32, &mut out);
                    assert!(r.is_ok() || out.is_empty());
                    (r.is_ok(), true)
                }
            };
            if reads {
                assert_eq!(ok, fits, "w={bit_width} pos={pos} k={k}");
            }
            if !ok {
                break;
            }
            dec = probe;
            pos += k;
        }
    }
}

/// Long bit-packed runs at every bit width, which gather whole groups of
/// 32 indices from a block or from registers, with an index out of the
/// dictionary anywhere in them.
#[test]
fn every_bit_width_and_bad_index_position() {
    let mut rng = StdRng::seed_from_u64(6);
    for bit_width in 1..=32u8 {
        // Under Miri one run of each width, of a few blocks
        for _ in 0..or_miri(12, 1) {
            let dict_len = rng.random_range(1..=(1usize << bit_width.min(13)));
            let dict: Vec<u64> = (0..dict_len as u64).map(|i| i * 3 + 1).collect();
            let n = rng.random_range(or_miri(1, 65)..or_miri(1500, 100));
            // No runs of equal indices, so that the stream is bit-packed
            let mut indices: Vec<u32> = (0..n)
                .map(|i| (i as u32 ^ rng.random_range(0..4)) % dict_len as u32)
                .collect();
            // An index out of the dictionary that the bit width holds
            let top = u32::try_from((1u64 << bit_width) - 1).unwrap_or(u32::MAX);
            let bad =
                (rng.random_bool(0.5) && top as usize >= dict_len).then(|| rng.random_range(0..n));
            if let Some(at) = bad {
                indices[at] = rng.random_range(dict_len as u32..=top);
            }
            let mut stream = Vec::new();
            encode_hybrid(&indices, bit_width, &mut stream).unwrap();
            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            // A split point, so that a run starts at any offset
            let split = rng.random_range(0..=n);
            let mut out = vec![5u64];
            let mut bound = dec.as_bound();
            let r = decode_dict(&mut bound, &dict, split, &mut out)
                .and_then(|()| decode_dict(&mut bound, &dict, n - split, &mut out));
            match bad {
                None => {
                    r.unwrap();
                    assert_eq!(out[1..], model(&dict, &indices, None), "w={bit_width}");
                }
                Some(_) => assert!(r.is_err(), "w={bit_width}"),
            }
        }
    }
}

/// The fixed-size binary gather of every width, the usual ones as arrays,
/// against the values it selects; and its errors.
#[test]
fn fixed_size_binaries() {
    let mut rng = StdRng::seed_from_u64(7);
    // Under Miri the widths of the arrays and their neighbours
    let widths = or_miri(
        (1..=40).chain([64, 100]).collect(),
        vec![1, 2, 3, 4, 8, 12, 16, 17, 32, 33, 64, 100],
    );
    for width in widths {
        for _ in 0..or_miri(8, 1) {
            let dict_len = rng.random_range(1..or_miri(300, 40));
            let dict = random_bytes(&mut rng, dict_len * width);
            let n = rng.random_range(0..or_miri(900, 100));
            let indices = random_indices(&mut rng, n, dict_len);
            let want: Vec<u8> = indices
                .iter()
                .flat_map(|&i| &dict[i as usize * width..(i as usize + 1) * width])
                .copied()
                .collect();
            let (stream, bit_width) = encoded(&mut rng, &indices, dict_len);
            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            let split = rng.random_range(0..=n);
            let mut out = vec![9u8; 3];
            decode_dict_fixed(&mut dec.as_bound(), &dict, width, split, &mut out).unwrap();
            decode_dict_fixed(&mut dec.as_bound(), &dict, width, n - split, &mut out).unwrap();
            assert_eq!(out[..3], [9; 3]);
            assert_eq!(out[3..], want, "width {width}");

            // An index out of the dictionary, or too few indices, and
            // the output is as it was
            if n > 0 {
                let short = &dict[..(*indices.iter().max().unwrap() as usize) * width];
                let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
                let mut out = vec![1u8];
                assert!(decode_dict_fixed(&mut dec.as_bound(), short, width, n, &mut out).is_err());
                assert_eq!(out, [1]);
            }
            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            let mut out = vec![1u8];
            assert!(decode_dict_fixed(&mut dec.as_bound(), &dict, width, n + 9, &mut out).is_err());
            assert_eq!(out, [1]);
        }
    }
    let mut dec = HybridDecoder::new(&[2, 0], 1).unwrap();
    let mut out = Vec::new();
    assert!(decode_dict_fixed(&mut dec.as_bound(), &[1, 2], 0, 1, &mut out).is_err());
    // A size that overflows, not an end of the indices
    for n in [usize::MAX / 2, usize::MAX] {
        for width in [15, 16] {
            let mut dec = HybridDecoder::new(&[2, 0], 1).unwrap();
            let e =
                decode_dict_fixed(&mut dec.as_bound(), &[0; 32], width, n, &mut out).unwrap_err();
            assert!(
                matches!(e.kind(), par1_format::errors::ParquetErrorKind::General(_)),
                "{e}"
            );
        }
    }
    assert!(out.is_empty());
}

/// Hostile index streams: truncated at every prefix and with bits flipped,
/// decode to the values they select or fail, and never panic.
#[test]
fn fixed_size_binaries_from_hostile_streams() {
    let mut rng = StdRng::seed_from_u64(8);
    for round in 0..or_miri(40, 4) {
        // Under Miri each width in turn
        let width = [3, 12, 16, 17][or_miri(rng.random_range(0..4), round % 4)];
        let bit_width = rng.random_range(0..=32u8);
        let n = rng.random_range(0..or_miri(400, 96));
        let (stream, _) = foreign_stream(&mut rng, n, bit_width, or_miri(3000, 100));
        let dict_len = rng.random_range(0..or_miri(2000, 64)) * width;
        let dict = random_bytes(&mut rng, dict_len);
        let mut flipped = stream.clone();
        if !flipped.is_empty() {
            let at = rng.random_range(0..flipped.len());
            flipped[at] ^= 1 << rng.random_range(0..8);
        }
        let entries = dict.len() / width;
        for cut in lengths(0..=stream.len()) {
            for s in [&stream[..cut], &flipped[..cut]] {
                let Ok(mut dec) = HybridDecoder::new(s, bit_width) else {
                    continue;
                };
                // The reference: the indices decoded on their own, each
                // in the dictionary, select their values
                let mut idx = Vec::new();
                let want = dec
                    .clone()
                    .decode(n, &mut idx)
                    .ok()
                    .filter(|()| idx.iter().all(|&i| (i as usize) < entries))
                    .map(|()| {
                        idx.iter()
                            .flat_map(|&i| &dict[i as usize * width..(i as usize + 1) * width])
                            .copied()
                            .collect::<Vec<u8>>()
                    });
                let mut out = vec![5u8];
                let r = decode_dict_fixed(&mut dec.as_bound(), &dict, width, n, &mut out);
                match want {
                    Some(want) => {
                        r.unwrap();
                        assert_eq!(out[1..], want, "width {width}, cut {cut}");
                    }
                    None => {
                        assert!(r.is_err(), "width {width}, cut {cut}");
                        assert_eq!(out, [5]);
                    }
                }
            }
        }
    }
}

#[test]
fn hostile_dictionaries() {
    let values = b"abcdefghijklmnopqrstuvwxyz";
    // Descending, past the end, negative and no offsets
    for offsets in [
        vec![0i32, 5, 3],
        vec![0, 30],
        vec![-1, 2],
        vec![0, i32::MAX],
        vec![],
    ] {
        assert!(OffsetDictionary::try_new(offsets, values.to_vec()).is_err());
    }
    let dict = OffsetDictionary::try_new(vec![0i32], values.to_vec()).unwrap();
    assert!(dict.is_empty());
    let (mut o, mut v) = (Vec::<i32>::new(), Vec::new());
    assert!(gather_bytes(&dict, &[0], usize::MAX, &mut o, &mut v).is_err());
    assert_eq!(
        gather_bytes(&dict, &[], usize::MAX, &mut o, &mut v).unwrap(),
        0
    );
    let mut dec = HybridDecoder::new(&[2, 0], 1).unwrap();
    assert!(decode_dict_bytes(&mut dec.as_bound(), &dict, 1, usize::MAX, &mut o, &mut v).is_err());

    // Views out of their buffers, with a wrong prefix or padding, and buffer
    // indices that overflow
    let buffer = IrBuf::from_vec(values.to_vec());
    let long = |len: u128, b: u128, at: u128, head: &[u8; 4]| {
        len | (u128::from(u32::from_le_bytes(*head)) << 32) | (b << 64) | (at << 96)
    };
    for view in [
        long(13, 1, 0, b"abcd"),
        long(13, 0, 20, b"uvwx"),
        long(30, 0, 0, b"abcd"),
        long(13, 0, u32::MAX as u128, b"abcd"),
        long(13, 0, 0, b"abce"),
        3 | (1 << 70),
    ] {
        assert!(ViewDictionary::try_new(vec![view], vec![buffer.clone()]).is_err());
    }
    let ok = ViewDictionary::try_new(
        vec![long(13, 0, 1, b"bcde"), 0xC | (u128::MAX << 32)],
        vec![buffer.clone(), buffer.clone()],
    )
    .unwrap();
    let mut out = vec![1];
    assert!(gather_views(&ok, &[0], u32::MAX, &mut out).is_err());
    let mut dec = HybridDecoder::new(&[2, 0], 1).unwrap();
    assert!(decode_dict_views(&mut dec.as_bound(), &ok, u32::MAX, 1, &mut out).is_err());
    assert_eq!(out, [1]);
    gather_views(&ok, &[1, 0], u32::MAX - 1, &mut out).unwrap();
    assert_eq!(
        (out[2] >> 64) & u128::from(u32::MAX),
        u128::from(u32::MAX - 1)
    );
    let inline = ViewDictionary::try_new(vec![5u128], vec![]).unwrap();
    gather_views(&inline, &[0], u32::MAX, &mut out).unwrap();
    assert_eq!(out[3], 5);
}

#[test]
fn dictionary_parts_keep_their_allocations() {
    let values = vec![b'x'; 13];
    let offsets = vec![0i32, 13];
    let (values_ptr, offsets_ptr) = (values.as_ptr(), offsets.as_ptr());
    let dict = OffsetDictionary::try_new(offsets, values).unwrap();
    let views = dict.to_views().unwrap();
    let views_ptr = views.views().as_ptr();
    let (views, buffers) = views.into_parts();
    let (offsets, values) = dict.into_parts();
    assert_eq!(offsets_ptr, offsets.as_ptr());
    assert_eq!(values_ptr, values.bytes().as_ptr());
    assert_eq!(views_ptr, views.as_ptr());
    assert_eq!(values_ptr, buffers[0].bytes().as_ptr());
}

#[test]
fn page_dictionary_to_views() {
    let dict = [b"short".to_vec(), b"a much longer value".to_vec(), vec![]];
    let mut page = Vec::new();
    for v in &dict {
        page.extend((v.len() as u32).to_le_bytes());
        page.extend_from_slice(v);
    }
    let mut dict_views = Vec::new();
    decode_views(&page, 3, true, 0, 0, &mut dict_views).unwrap();
    let page = Buffer::from(page);
    let dict_views =
        ViewDictionary::try_new(dict_views, vec![IrBuf::from_vec(page.to_vec())]).unwrap();
    let mut views = Vec::new();
    gather_views(&dict_views, &[1, 0, 2, 1], 4, &mut views).unwrap();
    let empty = Buffer::from_vec(Vec::<u8>::new());
    let buffers = vec![empty.clone(), empty.clone(), empty.clone(), empty, page];
    let got = view_values(&views, &buffers);
    assert_eq!(
        got,
        [
            dict[1].clone(),
            dict[0].clone(),
            dict[2].clone(),
            dict[1].clone()
        ]
    );
}

/// The decoding contract: on every error the outputs are as they were, and no count
/// panics.
#[test]
fn errors_leave_outputs_unchanged() {
    let fixed = [10u64, 20, 30];
    let bytes = offset_dict(&[b"x".to_vec(), vec![b'y'; 20], vec![]], 2);
    let views = bytes.to_views().unwrap();
    let mut stream = Vec::new();
    encode_hybrid(
        &[0, 1, 2, 1, 0, 3, 2, 1, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        2,
        &mut stream,
    )
    .unwrap();
    let validity_bits = [0xffu8; 300];
    let fresh = || HybridDecoder::new(&stream, 2).unwrap();
    for n in [6, 19, 100, usize::MAX / 32, usize::MAX] {
        // 2^62 bytes of `u64` values or `i64` offsets
        let huge_fails = crate::buffers::HUGE_RESERVATIONS_FAIL || n != usize::MAX / 32;
        let validity = BitSlice::try_new(&validity_bits, 0, n.min(2000)).unwrap();
        let mut a = vec![1u64];
        if huge_fails {
            assert!(decode_dict(&mut fresh().as_bound(), &fixed, n, &mut a).is_err());
        }
        assert!(decode_dict_spaced(&mut fresh().as_bound(), &fixed, &validity, &mut a).is_err());
        assert_eq!(a, [1]);
        let mut v = vec![1u128];
        assert!(decode_dict_views(&mut fresh().as_bound(), &views, 0, n, &mut v).is_err());
        assert!(
            decode_dict_views_spaced(&mut fresh().as_bound(), &views, 0, &validity, &mut v)
                .is_err()
        );
        assert_eq!(v, [1]);
        let (mut o, mut b) = (vec![0i64, 1], vec![9u8]);
        if huge_fails {
            let r = decode_dict_bytes(
                &mut fresh().as_bound(),
                &bytes,
                n,
                usize::MAX,
                &mut o,
                &mut b,
            );
            assert!(r.is_err());
        }
        assert_eq!((o, b), (vec![0, 1], vec![9]));
    }
    let bad = [0u32, 2, 3];
    let mut a = vec![1u64];
    assert!(gather(&fixed, &bad, &mut a).is_err());
    let validity = BitSlice::try_new(&validity_bits, 0, 3).unwrap();
    assert!(gather_spaced(&fixed, &bad, &validity, &mut a).is_err());
    assert!(gather_spaced(&fixed, &bad[..2], &validity, &mut a).is_err());
    assert_eq!(a, [1]);
    let mut v = vec![1u128];
    assert!(gather_views(&views, &bad, 0, &mut v).is_err());
    assert_eq!(v, [1]);
    let (mut o, mut b) = (vec![0i32, 1], vec![9u8]);
    assert!(gather_bytes(&bytes, &bad, usize::MAX, &mut o, &mut b).is_err());
    let mut stale = vec![0i32, 5];
    assert!(gather_bytes(&bytes, &[0], usize::MAX, &mut stale, &mut b).is_err());
    assert_eq!((o, b, stale), (vec![0, 1], vec![9], vec![0, 5]));

    let mut sel_out = vec![99u64];
    let mask = [u64::MAX; 4];
    assert!(
        select_dict_dense(&mut fresh().as_bound(), &fixed, &mask, 0, 18, &mut sel_out).is_err()
    );
    assert!(
        select_dict_dense(
            &mut fresh().as_bound(),
            &fixed,
            &mask,
            250,
            20,
            &mut sel_out
        )
        .is_err()
    );
    assert!(
        select_dict_dense(&mut fresh().as_bound(), &fixed, &mask, 0, 100, &mut sel_out).is_err()
    );
    assert_eq!(sel_out, [99]);

    let mut sel_views = vec![7u128];
    assert!(
        select_dict_views_dense(
            &mut fresh().as_bound(),
            &views,
            3,
            &mask,
            0,
            18,
            &mut sel_views
        )
        .is_err()
    );
    assert_eq!(sel_views, [7]);
}

/// Reference mask-driven dictionary selection for differential testing.
fn reference_select<T: Copy>(
    keys: &[u32],
    dict: &[T],
    mask_words: &[u64],
    bit_offset: usize,
    len: usize,
) -> Vec<T> {
    let mut out = Vec::new();
    for i in 0..len {
        let bit = bit_offset + i;
        if (mask_words[bit / 64] >> (bit % 64)) & 1 != 0 {
            out.push(dict[keys[i] as usize]);
        }
    }
    out
}

fn make_mask(rng: &mut StdRng, bits: usize, density_pct: u8, pad_words: usize) -> Vec<u64> {
    let mut words = vec![0u64; bits.div_ceil(64) + pad_words];
    for i in 0..bits {
        let set = match density_pct {
            0 => false,
            100 => true,
            p => rng.random_range(0..100) < p,
        };
        if set {
            words[i / 64] |= 1u64 << (i % 64);
        }
    }
    words
}

#[test]
fn select_dict_dense_matches_reference_across_widths_densities_and_offsets() {
    let mut rng = StdRng::seed_from_u64(0x5e1e_c700_d1c7);

    // Cover every bit width 0..=32, mixed RLE + bit-packed runs, sparse/dense
    // transitions, tail slop (exact end of stream with 0 slop), and unaligned offsets.
    let widths = or_miri(
        (0u8..=32).collect::<Vec<_>>(),
        vec![0, 1, 4, 8, 9, 16, 24, 32],
    );
    let densities = or_miri(&[0u8, 2, 10, 25, 55, 100][..], &[0u8, 10, 55, 100][..]);
    let offsets = or_miri(&[0usize, 1, 7, 19, 63, 64, 71][..], &[0usize, 7, 63][..]);
    for bit_width in widths {
        let dict_len = if bit_width == 0 {
            1usize
        } else {
            (1usize << bit_width.min(9)).min(512)
        };
        let dict: Vec<u64> = (0..dict_len).map(|i| (i as u64) * 37 + 11).collect();
        let mut keys = Vec::with_capacity(or_miri(600, 160));
        // Leading RLE run
        keys.extend(std::iter::repeat_n(0u32, or_miri(37, 17)));
        // Bit-packed random region
        for _ in 0..or_miri(271, 67) {
            keys.push(rng.random_range(0..dict_len as u32));
        }
        // Middle RLE run
        let rle_val = (dict_len - 1) as u32;
        keys.extend(std::iter::repeat_n(rle_val, or_miri(83, 33)));
        // Trailing bit-packed region reaching exact stream end (0 tail slop)
        for _ in 0..or_miri(149, 37) {
            keys.push(rng.random_range(0..dict_len as u32));
        }

        let mut encoded = Vec::new();
        encode_hybrid(&keys, bit_width, &mut encoded).unwrap();

        for &density in densities {
            for &bit_offset in offsets {
                let mask_words = make_mask(&mut rng, bit_offset + keys.len(), density, 1);
                let expected = reference_select(&keys, &dict, &mask_words, bit_offset, keys.len());
                let mut dec = HybridDecoder::new(&encoded, bit_width).unwrap();
                let mut out = Vec::new();
                let n = select_dict_dense(
                    &mut dec.as_bound(),
                    &dict,
                    &mask_words,
                    bit_offset,
                    keys.len(),
                    &mut out,
                )
                .unwrap();
                assert_eq!(n, expected.len());
                assert_eq!(
                    out, expected,
                    "mismatch width={bit_width} density={density} offset={bit_offset}"
                );
            }
        }
    }
}

#[test]
fn select_dict_dense_mixed_sparse_dense_words_and_large_dict_prefetch() {
    let mut rng = StdRng::seed_from_u64(0x1a9e_d1c7);
    // Large dictionary (> 128 KiB) to exercise distance-8 prefetching.
    let dict_len = or_miri(24_000usize, 17_000usize);
    let dict: Vec<u64> = (0..dict_len)
        .map(|i| (i as u64).wrapping_mul(0x9e37_79b9))
        .collect();
    let bit_width = crate::rle::key_bit_width(dict_len);
    let len = or_miri(4096usize, 320usize);
    let keys: Vec<u32> = (0..len)
        .map(|i| {
            if (or_miri(512, 80)..or_miri(700, 140)).contains(&i) {
                12_345
            } else {
                rng.random_range(0..dict_len as u32)
            }
        })
        .collect();
    let mut encoded = Vec::new();
    encode_hybrid(&keys, bit_width, &mut encoded).unwrap();

    // Construct a mask alternating 0-words, sparse words (1..=12), dense words
    // (13..=63), and all-1 words across 64 words.
    let mut mask_words = vec![0u64; len / 64 + 1];
    for (wi, slot) in mask_words.iter_mut().take(len / 64).enumerate() {
        *slot = match wi % 5 {
            0 => 0,
            1 => 0x0001_0008_0020_0005, // 5 bits (sparse)
            2 => 0x0FFF_0000_0000_0000, // 12 bits (sparse boundary)
            3 => 0x00FF_FFFF_0000_000F, // 28 bits (dense)
            _ => u64::MAX,              // 64 bits (all-1 dense)
        };
    }

    let bit_offsets: &[usize] = or_miri(&[0, 5, 37], &[0, 5]);
    for &bit_offset in bit_offsets {
        let expected = reference_select(&keys, &dict, &mask_words, bit_offset, len);
        let mut dec = HybridDecoder::new(&encoded, bit_width).unwrap();
        let mut out = Vec::new();
        let written = select_dict_dense(
            &mut dec.as_bound(),
            &dict,
            &mask_words,
            bit_offset,
            len,
            &mut out,
        )
        .unwrap();
        assert_eq!(written, expected.len());
        assert_eq!(out, expected);
    }

    // Verify ViewDictionary both unshifted (shift=0) and shifted (shift=5).
    let values: Vec<Vec<u8>> = (0..or_miri(300, 64))
        .map(|i| {
            if i % 3 == 0 {
                format!("s{i}").into_bytes()
            } else {
                format!("longer_string_entry_{i:06}_payload").into_bytes()
            }
        })
        .collect();
    let views = offset_dict(&values, 0).to_views().unwrap();
    let v_bw = crate::rle::key_bit_width(views.len());
    let v_len = or_miri(1024usize, 160usize);
    let v_keys: Vec<u32> = (0..v_len)
        .map(|i| {
            if (or_miri(100, 40)..or_miri(220, 90)).contains(&i) {
                7
            } else {
                rng.random_range(0..views.len() as u32)
            }
        })
        .collect();
    let mut v_enc = Vec::new();
    encode_hybrid(&v_keys, v_bw, &mut v_enc).unwrap();
    for shift in [0u32, 5] {
        let mut dec = HybridDecoder::new(&v_enc, v_bw).unwrap();
        let mut out = Vec::new();
        let n = select_dict_views_dense(
            &mut dec.as_bound(),
            &views,
            shift,
            &mask_words,
            3,
            v_len,
            &mut out,
        )
        .unwrap();
        let expected_raw = reference_select(&v_keys, views.views(), &mask_words, 3, v_len);
        let expected: Vec<u128> = expected_raw
            .into_iter()
            .map(|v| {
                if v as u32 > 12 {
                    v + (u128::from(shift) << 64)
                } else {
                    v
                }
            })
            .collect();
        assert_eq!(n, expected.len());
        assert_eq!(out, expected);
    }
}

#[test]
fn select_dict_dense_ignores_unselected_oob_and_errors_on_selected_oob() {
    let dict = [100u32, 200, 300];
    // Index 3 is out of range for `dict` (len 3), placed in both RLE and
    // bit-packed regions.
    let mut keys = vec![0u32; 256];
    for (i, k) in keys.iter_mut().enumerate() {
        *k = (i % 3) as u32;
    }
    // Unselected OOB in a dense word (word 0) and sparse word (word 1) and RLE tail.
    keys[5] = 3;
    keys[70] = 3;
    keys.extend(std::iter::repeat_n(3u32, 32)); // RLE run of OOB index 3

    let mut encoded = Vec::new();
    encode_hybrid(&keys, 2, &mut encoded).unwrap();

    // Word 0: dense (30 bits set, bit 5 CLEAR).
    // Word 1: sparse (4 bits set, bit 6 CLEAR -> global 70 CLEAR).
    // Word 2..4: dense, all valid. Word 4 bits 0..32 (RLE OOB): all CLEAR.
    let mask_ok = [
        0x0000_0000_FFFF_FFDF_u64, // 31 bits set, bit 5 clear (dense)
        0x0000_0000_0000_000F_u64, // 4 bits set, bit 6 clear (sparse)
        u64::MAX,
        u64::MAX,
        0u64, // RLE OOB unselected
    ];
    let mut dec = HybridDecoder::new(&encoded, 2).unwrap();
    let mut out = Vec::new();
    let got = select_dict_dense(
        &mut dec.as_bound(),
        &dict,
        &mask_ok,
        0,
        keys.len(),
        &mut out,
    )
    .unwrap();
    assert_eq!(got, 31 + 4 + 64 + 64);
    assert_eq!(out.len(), got);

    // Selecting OOB in dense word, sparse word, or RLE run MUST error and leave `out` untouched.
    for bad_bit in [5usize, 70, 260] {
        let mut bad_mask = mask_ok;
        bad_mask[bad_bit / 64] |= 1u64 << (bad_bit % 64);
        let mut dec = HybridDecoder::new(&encoded, 2).unwrap();
        let mut buf = vec![42u32];
        assert!(
            select_dict_dense(
                &mut dec.as_bound(),
                &dict,
                &bad_mask,
                0,
                keys.len(),
                &mut buf
            )
            .is_err(),
            "expected error when OOB bit {bad_bit} is selected"
        );
        assert_eq!(buf, [42]);
    }
}

#[test]
fn small_lut_gather_and_fused_bounds_differential() {
    fn check_type<T: par1_ir::Pod + PartialEq + std::fmt::Debug>(
        dict_len: usize,
        make_entry: impl Fn(usize) -> T,
        to_bits: impl Fn(T) -> u128,
        rng: &mut StdRng,
    ) {
        let dict: Vec<T> = (0..dict_len).map(&make_entry).collect();
        let min_bw = if dict_len <= 1 {
            0u8
        } else {
            (usize::BITS - (dict_len - 1).leading_zeros()) as u8
        };
        // Test both exact bit width (guaranteed in-bounds when dict_len == 2^bw)
        // and +1 bit width (requires runtime bounds check). Under Miri, skip
        // the redundant +1 width when `min_bw` already exercises bounds checks.
        let both_widths = [min_bw, (min_bw + 1).min(16)];
        let widths = if cfg!(miri) && !dict_len.is_power_of_two() {
            &both_widths[..1]
        } else {
            &both_widths[..]
        };
        let lens = or_miri(
            &[
                0usize, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 131, 259, 512,
            ][..],
            &[0usize, 1, 33, 65][..],
        );
        let oob_n = or_miri(300usize, 68usize);
        let bad_positions = or_miri(&[0usize, 17, 128, 255, 299][..], &[0usize, 67][..]);
        for &bw in widths {
            for &n in lens {
                let keys: Vec<u32> = (0..n)
                    .map(|_| {
                        if dict_len == 0 {
                            0
                        } else {
                            rng.random_range(0..dict_len as u32)
                        }
                    })
                    .collect();
                let mut encoded = Vec::new();
                encode_hybrid(&keys, bw, &mut encoded).unwrap();

                // 1. Dense `decode_dict` (zero trailing slack bytes past run!).
                let mut dec = HybridDecoder::new(&encoded, bw).unwrap();
                let mut got = Vec::new();
                decode_dict(&mut dec.as_bound(), &dict, n, &mut got).unwrap();
                let exp: Vec<u128> = keys.iter().map(|&k| to_bits(dict[k as usize])).collect();
                let got_bits: Vec<u128> = got.iter().map(|&v| to_bits(v)).collect();
                assert_eq!(got_bits, exp, "decode_dict dlen={dict_len} bw={bw} n={n}");

                // 2. Direct `gather` (tests `lut::try_gather_small_lut` across arbitrary lengths).
                let mut gathered = Vec::new();
                gather(&dict, &keys, &mut gathered).unwrap();
                let g_bits: Vec<u128> = gathered.iter().map(|&v| to_bits(v)).collect();
                assert_eq!(g_bits, exp, "gather dlen={dict_len} bw={bw} n={n}");

                // 3. `select_dict_dense` with ~75% dense mask (exercises LUT path inside select_packed).
                if n > 0 {
                    let words_len = n.div_ceil(64) + 1;
                    let mut mask = vec![0u64; words_len];
                    let mut exp_sel = Vec::new();
                    for (i, &k) in keys.iter().enumerate() {
                        if i % 4 != 1 {
                            mask[(i + 3) / 64] |= 1u64 << ((i + 3) % 64);
                            exp_sel.push(to_bits(dict[k as usize]));
                        }
                    }
                    let mut dec = HybridDecoder::new(&encoded, bw).unwrap();
                    let mut sel_out = Vec::new();
                    let got_n =
                        select_dict_dense(&mut dec.as_bound(), &dict, &mask, 3, n, &mut sel_out)
                            .unwrap();
                    assert_eq!(got_n, exp_sel.len());
                    let sel_bits: Vec<u128> = sel_out.iter().map(|&v| to_bits(v)).collect();
                    assert_eq!(sel_bits, exp_sel, "select dlen={dict_len} bw={bw} n={n}");
                }
            }

            // 4. Out-of-bounds key detection when 2^bw > dict_len (first, middle, last slots).
            if bw > 0 && (1usize << bw) > dict_len {
                for &bad_pos in bad_positions {
                    let mut keys: Vec<u32> = (0..oob_n).map(|i| (i % dict_len) as u32).collect();
                    keys[bad_pos] = dict_len as u32;
                    let mut encoded = Vec::new();
                    encode_hybrid(&keys, bw, &mut encoded).unwrap();
                    let mut dec = HybridDecoder::new(&encoded, bw).unwrap();
                    let mut out = Vec::new();
                    assert!(
                        decode_dict(&mut dec.as_bound(), &dict, oob_n, &mut out).is_err(),
                        "expected OOB error dlen={dict_len} bw={bw} bad_pos={bad_pos}"
                    );
                }
            }
        }
    }

    let mut rng = StdRng::seed_from_u64(0xA3_51BD_D1C7);
    let dict_lens = or_miri(
        &[
            1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257,
        ][..],
        &[1usize, 4, 5, 16, 65][..],
    );
    for &dlen in dict_lens {
        check_type(
            dlen,
            |i| (i.wrapping_mul(37) ^ 0xA5) as u8,
            u128::from,
            &mut rng,
        );
        if !cfg!(miri) || matches!(dlen, 4 | 5 | 65) {
            check_type(
                dlen,
                |i| (i as i16).wrapping_mul(257) ^ -0x1234,
                |v| u128::from(v as u16),
                &mut rng,
            );
        }
        check_type(
            dlen,
            |i| (i as i32).wrapping_mul(7919) ^ 0x5A5A_1234,
            |v| u128::from(v as u32),
            &mut rng,
        );
        if !cfg!(miri) || dlen == 4 {
            check_type(
                dlen,
                |i| match i % 5 {
                    0 => -0.0f32,
                    1 => 0.0f32,
                    2 => f32::from_bits(0x7FC0_0001 + i as u32), // distinct quiet NaN payloads
                    3 => f32::NEG_INFINITY,
                    _ => (i as f32) * 1.25 - 17.5,
                },
                |v| u128::from(v.to_bits()),
                &mut rng,
            );
        }
        check_type(
            dlen,
            |i| (i as i64).wrapping_mul(1_000_003) ^ -0x1357_9BDF_2468_ACE0,
            |v| u128::from(v as u64),
            &mut rng,
        );
        if !cfg!(miri) || dlen == 4 {
            check_type(
                dlen,
                |i| match i % 5 {
                    0 => -0.0f64,
                    1 => 0.0f64,
                    2 => f64::from_bits(0x7FF8_0000_0000_0001 + i as u64),
                    3 => f64::INFINITY,
                    _ => (i as f64) * 0.375 - 42.125,
                },
                |v| u128::from(v.to_bits()),
                &mut rng,
            );
        }
        if !cfg!(miri) || matches!(dlen, 4 | 5 | 65) {
            check_type(
                dlen,
                |i| ((i as u128) << 64) | (i as u128).wrapping_mul(0xDEAD_BEEF_CAFE_BABE),
                |v| v,
                &mut rng,
            );
        }
    }
}

#[test]
fn view_dictionary_from_plain_buffer_matches_try_new() {
    let encode_plain = |entries: &[&[u8]]| {
        let mut out = Vec::new();
        for e in entries {
            out.extend_from_slice(&(e.len() as u32).to_le_bytes());
            out.extend_from_slice(e);
        }
        out
    };

    // 1. Empty dictionary.
    let empty = ViewDictionary::from_plain_buffer(IrBuf::from_vec(Vec::new()), 0, true).unwrap();
    assert!(empty.is_empty());
    assert!(empty.buffers().is_empty());

    // 2. Inline-only dictionary drops its backing buffer.
    let inline_raw = encode_plain(&[b"", b"a", b"123456789012"]);
    let inline_fast =
        ViewDictionary::from_plain_buffer(IrBuf::from_vec(inline_raw.clone()), 3, true).unwrap();
    assert!(inline_fast.buffers().is_empty());
    let mut ref_views = Vec::new();
    let (_, long) =
        crate::plain::decode_bytes::decode_views_long(&inline_raw, 3, true, 0, 0, &mut ref_views)
            .unwrap();
    assert!(!long);
    let inline_ref = ViewDictionary::try_new(ref_views, Vec::new()).unwrap();
    assert_eq!(inline_fast.views(), inline_ref.views());

    // 3. Mixed inline + long UTF-8 dictionary retains exactly one backing buffer
    // and matches `try_new` bit-for-bit.
    let mixed_raw = encode_plain(&[
        b"short",
        "héllo_world_longer_than_twelve_bytes".as_bytes(),
        b"",
        b"0123456789abcdef0123456789abcdef0123",
    ]);
    let mixed_fast =
        ViewDictionary::from_plain_buffer(IrBuf::from_vec(mixed_raw.clone()), 4, true).unwrap();
    assert_eq!(mixed_fast.buffers().len(), 1);
    let mut ref_views = Vec::new();
    let (_, long) =
        crate::plain::decode_bytes::decode_views_long(&mixed_raw, 4, true, 0, 0, &mut ref_views)
            .unwrap();
    assert!(long);
    let mixed_ref =
        ViewDictionary::try_new(ref_views, vec![IrBuf::from_vec(mixed_raw.clone())]).unwrap();
    assert_eq!(mixed_fast.views(), mixed_ref.views());
    // Also verify `from_plain_buffer` passes `try_new` validation.
    let (v, b) = mixed_fast.into_parts();
    assert!(ViewDictionary::try_new(v, b).is_ok());

    // 4. Truncated input errors.
    let mut trunc = mixed_raw.clone();
    trunc.pop();
    assert!(ViewDictionary::from_plain_buffer(IrBuf::from_vec(trunc), 4, false).is_err());

    // 5. Invalid UTF-8 errors when `utf8 == true`, succeeds when `utf8 == false`.
    let bad_utf8 = encode_plain(&[b"ok", b"\xff\xfe_invalid_utf8_long_payload"]);
    assert!(ViewDictionary::from_plain_buffer(IrBuf::from_vec(bad_utf8.clone()), 2, true).is_err());
    assert!(ViewDictionary::from_plain_buffer(IrBuf::from_vec(bad_utf8), 2, false).is_ok());
}

/// Under-aligned buffers (`Vec<u8>`, `[u8; N]`, `DayTime`, `MonthDayNano`)
/// erased into wider scalar units (`u16`, `u32`, `u64`, `u128`, `[u128; 2]`)
/// must stay sound even when their runtime addresses happen to be multiples
/// of the wider unit's alignment.
#[test]
fn under_aligned_erased_buffers_match_reference() {
    use par1_ir::column::{DayTime, MonthDayNano};

    let entries = 300usize;
    let bit_width = 9u8; // > 8 so `decode_to_unit` enters `decode_to_scalar`
    let indices: Vec<u32> = (0..40).map(|i| ((i * 73 + 11) % entries) as u32).collect();
    let mut stream = Vec::new();
    encode_hybrid(&indices, bit_width, &mut stream).unwrap();

    // Force both `dict` and `out.spare_capacity_mut()` in alignment-1 `Vec<u8>`
    // buffers onto 16-byte-aligned addresses so symbolic alignment checks catch
    // any runtime `is_aligned()` cast to `&[U]` / `&mut [MaybeUninit<U>]`.
    for width in [2usize, 4, 8, 16, 32] {
        let raw_dict: Vec<u8> = (0..entries * width + 32)
            .map(|i| ((i * 31 + width) & 0xff) as u8)
            .collect();
        let align = align_of::<u128>();
        let dict_off = (0..align)
            .find(|&o| raw_dict[o..].as_ptr().addr().is_multiple_of(align))
            .expect("some offset in 0..align_of::<u128>() is aligned");
        let dict = &raw_dict[dict_off..dict_off + entries * width];

        let mut out = Vec::<u8>::with_capacity(indices.len() * width + 32);
        let pad = (0..align)
            .find(|&o| out.as_ptr().wrapping_add(o).addr().is_multiple_of(align))
            .expect("some prefix in 0..align_of::<u128>() aligns the spare pointer");
        out.resize(pad, 0xA5);

        let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
        decode_dict_fixed(&mut dec.as_bound(), dict, width, indices.len(), &mut out).unwrap();

        assert!(out[..pad].iter().all(|&b| b == 0xA5));
        let expected: Vec<u8> = indices
            .iter()
            .flat_map(|&k| &dict[k as usize * width..(k as usize + 1) * width])
            .copied()
            .collect();
        assert_eq!(&out[pad..], expected.as_slice(), "width={width}");
    }

    fn check_under_aligned<T: Pod + Default + PartialEq + std::fmt::Debug>(
        indices: &[u32],
        stream: &[u8],
        bit_width: u8,
        make: impl Fn(usize) -> T,
    ) {
        let dict: Vec<T> = (0..300).map(&make).collect();
        let expected: Vec<T> = indices.iter().map(|&k| dict[k as usize]).collect();

        let mut out = Vec::new();
        gather(&dict, indices, &mut out).unwrap();
        assert_eq!(out, expected);

        let mut dec = HybridDecoder::new(stream, bit_width).unwrap();
        let mut out = Vec::new();
        decode_dict(&mut dec.as_bound(), &dict, indices.len(), &mut out).unwrap();
        assert_eq!(out, expected);

        let valid_bits = [0xAAu8; 10]; // 80 slots, 40 valid
        let validity = BitSlice::try_new(&valid_bits, 0, 80).unwrap();
        let mut dec = HybridDecoder::new(stream, bit_width).unwrap();
        let mut out = Vec::new();
        decode_dict_spaced(&mut dec.as_bound(), &dict, &validity, &mut out).unwrap();
        let mut it = expected.iter().copied();
        let spaced_expected: Vec<T> = (0..80)
            .map(|i| {
                if (valid_bits[i / 8] >> (i % 8)) & 1 != 0 {
                    it.next().unwrap()
                } else {
                    T::default()
                }
            })
            .collect();
        assert_eq!(out, spaced_expected);

        let mask_words = [0xAAAA_AAAA_AAAA_AAAAu64];
        let mut dec = HybridDecoder::new(stream, bit_width).unwrap();
        let mut sel = Vec::new();
        let got = select_dict_dense(
            &mut dec.as_bound(),
            &dict,
            &mask_words,
            0,
            indices.len(),
            &mut sel,
        )
        .unwrap();
        let sel_expected: Vec<T> = expected
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| ((mask_words[0] >> i) & 1 != 0).then_some(v))
            .collect();
        assert_eq!(got, sel_expected.len());
        assert_eq!(sel, sel_expected);
    }

    check_under_aligned(&indices, &stream, bit_width, |i| [i as u8, (i >> 8) as u8]);
    check_under_aligned(&indices, &stream, bit_width, |i| (i as u32).to_le_bytes());
    check_under_aligned(&indices, &stream, bit_width, |i| (i as u64).to_le_bytes());
    check_under_aligned(&indices, &stream, bit_width, |i| (i as u128).to_le_bytes());
    check_under_aligned(&indices, &stream, bit_width, |i| {
        let mut b = [0u8; 32];
        b[..16].copy_from_slice(&(i as u128).to_le_bytes());
        b[16..].copy_from_slice(&((i as u128) ^ 0x55AA).to_le_bytes());
        b
    });
    check_under_aligned(&indices, &stream, bit_width, |i| DayTime {
        days: i as i32,
        milliseconds: (i * 17) as i32,
    });
    check_under_aligned(&indices, &stream, bit_width, |i| MonthDayNano {
        months: i as i32,
        days: (i * 3) as i32,
        nanoseconds: (i as i64) * 1000,
    });
}

#[test]
fn select_dict_dense_mask_and_views_mask_match_reference() {
    let dict = [11i32, 22, 33, 44];
    let keys: Vec<u32> = (0..140)
        .map(|i| {
            if (20..60).contains(&i) {
                2
            } else {
                (i % 4) as u32
            }
        })
        .collect();
    let mut stream = Vec::new();
    encode_hybrid(&keys, 2, &mut stream).unwrap();
    let mask_words = [0x0F0F_0011_AAAA_5555u64, 0xFFFF_0000_1234_5678, 0x00FF];
    let offset = 3usize;
    let expected = reference_select(&keys, &dict, &mask_words, offset, keys.len());
    let mask = WordMask::try_new(&mask_words, offset, keys.len()).unwrap();
    assert_eq!(mask.valid_count(), expected.len());

    {
        let mut dec = HybridDecoder::new(&stream, 2).unwrap();
        let mut out = vec![-1i32];
        let written = select_dict_dense_mask(&mut dec.as_bound(), &dict, mask, &mut out).unwrap();
        assert_eq!(written, expected.len());
        assert_eq!(out[0], -1);
        assert_eq!(&out[1..], expected);
    }

    let empty = WordMask::try_new(&mask_words, offset, 0).unwrap();
    let mut dec = HybridDecoder::new(&stream, 2).unwrap();
    let mut out = vec![9i32];
    assert_eq!(
        select_dict_dense_mask(&mut dec.as_bound(), &dict, empty, &mut out).unwrap(),
        0
    );
    assert_eq!(out, [9]);

    let zeros = [0u64; 3];
    let zero_mask = WordMask::try_new(&zeros, 0, keys.len()).unwrap();
    let mut dec = HybridDecoder::new(&stream, 2).unwrap();
    assert_eq!(
        select_dict_dense_mask(&mut dec.as_bound(), &dict, zero_mask, &mut out).unwrap(),
        0
    );
    assert_eq!(out, [9]);

    // Selected out-of-range key leaves `out` unchanged.
    let mut dec = HybridDecoder::new(&stream, 2).unwrap();
    assert!(select_dict_dense_mask(&mut dec.as_bound(), &dict[..3], mask, &mut out).is_err());
    assert_eq!(out, [9]);

    let raw_views = [
        b"short".to_vec(),
        b"entry_longer_than_twelve_bytes_a".to_vec(),
        b"".to_vec(),
        b"entry_longer_than_twelve_bytes_b".to_vec(),
    ];
    let view_dict = offset_dict(&raw_views, 0).to_views().unwrap();
    let shift = 3u32;
    let expected_views: Vec<u128> =
        reference_select(&keys, view_dict.views(), &mask_words, offset, keys.len())
            .into_iter()
            .map(|v| {
                if v as u32 > 12 {
                    v + (u128::from(shift) << 64)
                } else {
                    v
                }
            })
            .collect();
    {
        let mut dec = HybridDecoder::new(&stream, 2).unwrap();
        let mut views = vec![5u128];
        let written =
            select_dict_views_dense_mask(&mut dec.as_bound(), &view_dict, shift, mask, &mut views)
                .unwrap();
        assert_eq!(written, expected_views.len());
        assert_eq!(views[0], 5);
        assert_eq!(&views[1..], expected_views);
    }
}

#[test]
fn view_dictionary_try_new_utf8_validates_entries() {
    use crate::plain::decode_bytes::view_of;

    let long_valid = b"valid-utf8-long-dictionary-entry";
    let long_bad = b"invalid-utf8-\xff-long-dictionary-entry";
    let buf_ok = IrBuf::from_vec(long_valid.to_vec());
    let buf_bad = IrBuf::from_vec(long_bad.to_vec());

    let ok = ViewDictionary::try_new_utf8(
        vec![view_of(b"abc", 0, 0), view_of(long_valid, 0, 0)],
        vec![buf_ok.clone()],
    )
    .unwrap();
    assert!(ok.is_utf8());
    assert_eq!(ok.len(), 2);

    // Invalid inline UTF-8 is rejected.
    assert!(ViewDictionary::try_new_utf8(vec![view_of(b"a\xffc", 0, 0)], vec![]).is_err());

    // Invalid out-of-line UTF-8 is rejected.
    assert!(ViewDictionary::try_new_utf8(vec![view_of(long_bad, 0, 0)], vec![buf_bad]).is_err());

    // Non-zero inline trailing padding is rejected.
    let bad_pad = view_of(b"abc", 0, 0) | (1u128 << 120);
    assert!(ViewDictionary::try_new_utf8(vec![bad_pad], vec![]).is_err());

    // Out-of-bounds buffer index and prefix mismatch are rejected.
    assert!(
        ViewDictionary::try_new_utf8(vec![view_of(long_valid, 1, 0)], vec![buf_ok.clone()])
            .is_err()
    );
    let bad_prefix = view_of(long_valid, 0, 0) ^ (1u128 << 32);
    assert!(ViewDictionary::try_new_utf8(vec![bad_prefix], vec![buf_ok]).is_err());
}
