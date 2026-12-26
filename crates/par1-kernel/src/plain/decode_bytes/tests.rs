use super::*;
use crate::plain::bytes::encode;
use crate::test_sizes::{StdRng, lengths, or_miri, random_bytes};
use arrow_array::{StringArray, StringViewArray};
use arrow_buffer::{Buffer, OffsetBuffer, ScalarBuffer, i256};
use rand::prelude::*;

pub(crate) fn page_of(values: &[Vec<u8>]) -> Vec<u8> {
    let mut offsets = vec![0i64];
    let mut data = Vec::new();
    for v in values {
        data.extend_from_slice(v);
        offsets.push(data.len() as i64);
    }
    let mut page = Vec::new();
    encode(&offsets, &data, &mut page).unwrap();
    page
}

/// The value of view `v` in `buffer`.
fn view_value(v: u128, buffer: &[u8], index: u32, base: usize) -> Vec<u8> {
    let len = v as u32 as usize;
    if len <= 12 {
        let bytes = v.to_le_bytes();
        assert!(bytes[4 + len..].iter().all(|&b| b == 0));
        bytes[4..4 + len].to_vec()
    } else {
        assert_eq!((v >> 64) as u32, index);
        let at = (v >> 96) as u32 as usize - base;
        let value = buffer[at..at + len].to_vec();
        assert_eq!(((v >> 32) as u32).to_le_bytes(), value[..4]);
        value
    }
}

fn random_value(rng: &mut StdRng, ascii: bool) -> Vec<u8> {
    let len = match rng.random_range(0..5) {
        0 => rng.random_range(0..3),
        1 => rng.random_range(11..15),
        2 => rng.random_range(120..140),
        _ => rng.random_range(0..40),
    };
    match (ascii, rng.random_range(0..3)) {
        (true, _) => (0..len).map(|_| rng.random_range(0..128)).collect(),
        (false, 0) => random_bytes(rng, len),
        _ => {
            let s: String = (0..len / 2)
                .map(|_| char::from_u32(rng.random_range(0..0x11_0000)).unwrap_or('é'))
                .collect();
            s.into_bytes()
        }
    }
}

/// Decodes `values` from their page with both kernels, in two calls, and
/// checks them against the model: an error with `utf8` exactly when a
/// value is not UTF-8, and arrays that the validating Arrow constructors
/// accept.
fn check(values: &[Vec<u8>], rng: &mut StdRng) {
    let n = values.len();
    let page = page_of(values);
    let mut buffer = vec![0xeeu8; rng.random_range(0..5)];
    let base = buffer.len();
    buffer.extend_from_slice(&page);
    let input = &buffer[base..];
    let all_utf8 = values.iter().all(|v| std::str::from_utf8(v).is_ok());
    assert_eq!(skip(input, n).unwrap(), page.len());

    for utf8 in [false, true] {
        let split = rng.random_range(0..=n);
        let mut offsets: Vec<i32> = Vec::new();
        let mut bytes = Vec::new();
        let a = decode_offsets(input, split, utf8, usize::MAX, &mut offsets, &mut bytes);
        let b = a.as_ref().ok().map(|a| {
            decode_offsets(
                &input[a.bytes..],
                n - split,
                utf8,
                usize::MAX,
                &mut offsets,
                &mut bytes,
            )
        });
        let ok_offsets = match (a, b) {
            (Ok(a), Some(Ok(b))) => {
                assert_eq!((a.values, b.values), (split, n - split));
                assert_eq!(a.bytes + b.bytes, page.len());
                assert_eq!(offsets.len(), n + 1);
                let got: Vec<Vec<u8>> = offsets
                    .windows(2)
                    .map(|w| bytes[w[0] as usize..w[1] as usize].to_vec())
                    .collect();
                assert_eq!(got, values);
                if utf8 && !cfg!(miri) {
                    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
                    StringArray::try_new(offsets, Buffer::from_vec(bytes), None).unwrap();
                }
                true
            }
            _ => false,
        };

        let mut views = vec![7u128];
        let ok_views = match decode_views(input, split, utf8, 3, base, &mut views) {
            Ok(a) => match decode_views(&input[a..], n - split, utf8, 3, base + a, &mut views) {
                Ok(b) => {
                    assert_eq!(a + b, page.len());
                    assert_eq!(views[0], 7);
                    let got: Vec<Vec<u8>> = views[1..]
                        .iter()
                        .map(|&v| view_value(v, &buffer, 3, 0))
                        .collect();
                    assert_eq!(got, values);
                    if utf8 && !cfg!(miri) {
                        let data = Buffer::from(buffer.clone());
                        let buffers = vec![data.clone(), data.clone(), data.clone(), data];
                        let views = ScalarBuffer::from(views[1..].to_vec());
                        StringViewArray::try_new(views, buffers, None).unwrap();
                    }
                    true
                }
                Err(_) => false,
            },
            Err(_) => false,
        };

        let want = !utf8 || all_utf8;
        assert_eq!(ok_offsets, want, "{values:?}");
        assert_eq!(ok_views, want, "{values:?}");
    }
}

/// [`decode_views_long`] tells whether a view points into the buffer:
/// whether a value of more than 12 bytes was decoded.
#[test]
fn views_tell_a_long_value() {
    let mut rng = StdRng::seed_from_u64(9);
    for _ in 0..or_miri(300, 12) {
        let n = rng.random_range(0..40);
        let values: Vec<Vec<u8>> = (0..n).map(|_| random_value(&mut rng, true)).collect();
        let page = page_of(&values);
        let k = rng.random_range(0..=n);
        let mut views = Vec::new();
        let (bytes, long) = decode_views_long(&page, k, true, 0, 0, &mut views).unwrap();
        assert_eq!(bytes, skip(&page, k).unwrap());
        assert_eq!(long, values[..k].iter().any(|v| v.len() > 12));
        assert_eq!(long, views.iter().any(|&v| v as u32 > 12));
    }
}

#[test]
fn round_trips() {
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..or_miri(400, 8) {
        let n = rng.random_range(0..60);
        let ascii = rng.random_bool(0.4);
        let values: Vec<Vec<u8>> = (0..n).map(|_| random_value(&mut rng, ascii)).collect();
        check(&values, &mut rng);
    }
}

/// Bytes that make UTF-8 hard: continuation bytes, overlong forms,
/// surrogates, truncated sequences, the bytes that never occur, and the
/// pieces of valid characters of every length.
fn hostile_value(rng: &mut StdRng) -> Vec<u8> {
    const PIECES: &[&[u8]] = &[
        b"a",
        b"\x7f",
        b"\x80",
        b"\xbf",
        b"\xc0\x80",
        b"\xc1\xbf",
        b"\xe0\x80\x80",
        b"\xf0\x80\x80\x80",
        b"\xed\xa0\x80",
        b"\xed\xbf\xbf",
        b"\xf4\x90\x80\x80",
        b"\xf5",
        b"\xff",
        b"\xc3",
        b"\xe2\x82",
        b"\xf0\x9f\x98",
        "é".as_bytes(),
        "€".as_bytes(),
        "😀".as_bytes(),
        "\u{10FFFF}".as_bytes(),
    ];
    let len = match rng.random_range(0..4) {
        0 => rng.random_range(0..4),
        1 => rng.random_range(10..15),
        2 => rng.random_range(125..132),
        _ => rng.random_range(0..30),
    };
    let mut v = Vec::new();
    while v.len() < len {
        if rng.random_bool(0.6) {
            v.extend_from_slice("é€😀a".as_bytes());
        } else {
            v.extend_from_slice(PIECES[rng.random_range(0..PIECES.len())]);
        }
    }
    // Cut at any byte, through characters too
    v.truncate(len);
    v
}

/// UTF-8 acceptance of both kernels against a per-value model, on values
/// that are mostly valid with hostile bytes at their boundaries.
#[test]
fn hostile_utf8() {
    let mut rng = StdRng::seed_from_u64(7);
    for _ in 0..or_miri(1500, 30) {
        let n = rng.random_range(1..12);
        let values: Vec<Vec<u8>> = (0..n)
            .map(|_| match rng.random_range(0..3) {
                0 => random_value(&mut rng, false),
                _ => hostile_value(&mut rng),
            })
            .collect();
        check(&values, &mut rng);
    }
}

/// Runs of values across the chunks that [`decode_views_long`]
/// validates in one pass, whose lengths of 128 bytes and more have
/// prefixes with bytes of 128 or more (the masked prefixes of the pass): valid
/// runs, and one invalid value placed before, at and after a chunk
/// boundary, or split by a long value's prefix.
#[test]
fn utf8_chunks_with_long_values() {
    let mut rng = StdRng::seed_from_u64(13);
    const LENGTHS: &[usize] = if cfg!(miri) {
        &[0, 12, 13, 127, 128, 192, 255]
    } else {
        &[0, 12, 13, 127, 128, 191, 192, 255, 384]
    };
    let text = "é€😀a".repeat(120);
    let valid = |rng: &mut StdRng| {
        let len = if cfg!(miri) && rng.random_ratio(3, 4) {
            [0, 12, 13][rng.random_range(0..3)]
        } else {
            LENGTHS[rng.random_range(0..LENGTHS.len())]
        };
        let bytes = &text.as_bytes()[..len];
        // Replace a character cut at the end with ASCII
        let whole = std::str::from_utf8(bytes).map_or_else(|e| e.valid_up_to(), |_| len);
        let mut v = bytes[..whole].to_vec();
        v.resize(len, b'a');
        v
    };
    let counts: &[usize] = or_miri(&[1, 255, 256, 257, 600], &[1, 257]);
    for &n in counts {
        for _ in 0..or_miri(6, 1) {
            let mut values: Vec<Vec<u8>> = (0..n).map(|_| valid(&mut rng)).collect();
            check(&values, &mut rng);
            let mut bad_positions = if cfg!(miri) {
                if n == 1 { vec![0] } else { vec![255, 256] }
            } else {
                vec![0, n / 2, 254, 255, 256, n - 1]
            };
            if cfg!(miri) {
                bad_positions.retain(|&p| p < n);
                bad_positions.sort_unstable();
                bad_positions.dedup();
            }
            for at in bad_positions {
                let Some(v) = values.get_mut(at) else {
                    continue;
                };
                let keep = v.clone();
                // A lead with nothing after it, at the end of the value,
                // before the next prefix
                v.push(0xe2);
                check(&values, &mut rng);
                // A stray continuation at the start of the value
                let mut stray = vec![0xac];
                stray.extend_from_slice(&keep);
                values[at] = stray;
                check(&values, &mut rng);
                values[at] = keep;
            }
        }
    }
}

/// Runs of values of one length, which [`decode_offsets`] takes a block
/// at a time: of every short length and a few long ones, valid or not,
/// broken by a value of another length, and stopped by a limit.
#[test]
fn equal_length_blocks() {
    let mut rng = StdRng::seed_from_u64(11);
    // Under Miri the lengths around word, inline view (12), vector, and
    // strided copy (40) boundaries.
    let widths = or_miri(
        (0..=40).chain([64, 67, 96, 129, 300]).collect::<Vec<_>>(),
        vec![0, 1, 12, 13, 16, 40, 64, 129],
    );
    for w in widths {
        for _ in 0..or_miri(6, 1) {
            // Under Miri a strided block plus tail: enough to enter
            // the strided copy path and read past it.
            let miri = if w <= MAX_STRIDED { 34..37 } else { 10..12 };
            let n = rng.random_range(or_miri(0..150, miri));
            let ascii = rng.random_bool(0.5);
            let mut values: Vec<Vec<u8>> = (0..n)
                .map(|_| match ascii {
                    true => (0..w).map(|_| rng.random_range(0..128)).collect(),
                    false => "é"
                        .repeat(w / 2)
                        .into_bytes()
                        .into_iter()
                        .chain([b'x'; 1])
                        .take(w)
                        .collect(),
                })
                .collect();
            if n > 0 && rng.random_bool(0.3) {
                let at = rng.random_range(0..n);
                values[at] = vec![b'q'; w + 1];
            }
            if n > 0 && rng.random_bool(0.3) {
                let at = rng.random_range(0..n);
                if let Some(b) = values[at].first_mut() {
                    *b = 0xff;
                }
            }
            check(&values, &mut rng);

            let page = page_of(&values);
            let limit = rng.random_range(0..=n * w + 2);
            let (mut offsets, mut bytes) = (Vec::<i32>::new(), Vec::new());
            let taken = decode_offsets(&page, n, false, limit, &mut offsets, &mut bytes);
            let mut fit = 0;
            let mut sum = 0;
            for v in &values {
                if sum + v.len() > limit {
                    break;
                }
                sum += v.len();
                fit += 1;
            }
            let taken = taken.unwrap();
            assert_eq!(taken.values, fit, "{w} {limit}");
            assert_eq!(taken.bytes, skip(&page, fit).unwrap());
            assert_eq!(bytes.len(), sum);
        }
    }
}

/// The AVX2 build of [`decode_offsets`] and the portable one agree,
/// values, limits and UTF-8 errors alike.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_offsets_match_portable() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut rng = StdRng::seed_from_u64(13);
    for _ in 0..or_miri(2000, 15) {
        let n = rng.random_range(0..120);
        let values: Vec<Vec<u8>> = (0..n)
            .map(|_| match rng.random_range(0..3) {
                0 => hostile_value(&mut rng),
                _ => {
                    let ascii = rng.random_bool(0.5);
                    random_value(&mut rng, ascii)
                }
            })
            .collect();
        let page = page_of(&values);
        let limit = rng.random_range(0..page.len() + 2);
        for utf8 in [false, true] {
            let (mut o1, mut v1) = (vec![0i32], Vec::new());
            let (mut o2, mut v2) = (vec![0i32], Vec::new());
            let a = decode_offsets_with(&page, n, utf8, limit, &mut o1, &mut v1);
            #[expect(
                unsafe_code,
                reason = "test invokes AVX2 decoder directly after detection"
            )]
            // SAFETY: [cpu-feature] AVX2 was checked above.
            let b = unsafe { decode_offsets_avx2(&page, n, utf8, limit, &mut o2, &mut v2) };
            assert_eq!(a.ok(), b.ok());
            assert_eq!((o1, v1), (o2, v2));
        }
    }
}

#[test]
fn hand_made_values() {
    let mut rng = StdRng::seed_from_u64(2);
    let e = "é".as_bytes();
    let euro = "€".as_bytes();
    let cases: Vec<Vec<Vec<u8>>> = vec![
        vec![],
        vec![vec![]],
        vec![vec![], vec![], vec![]],
        // The inline boundary
        vec![vec![b'a'; 12], vec![b'b'; 13], vec![b'c'; 11], vec![]],
        vec![vec![b'x'; 16], vec![b'y'; 17], vec![b'z'; 4]],
        // Valid multi-byte characters
        vec![e.to_vec(), euro.repeat(5), "😀".repeat(4).into_bytes()],
        // A character split by a value boundary: the concatenation is
        // valid, the values are not
        vec![e[..1].to_vec(), e[1..].to_vec()],
        vec![
            [&[b'q'; 31][..], &euro[..1]].concat(),
            [&euro[1..], &[b'r'; 95][..]].concat(),
        ],
        vec![
            b"ab".to_vec(),
            [b"cd".as_slice(), &euro[..2]].concat(),
            euro[2..].to_vec(),
        ],
        vec![
            [&[b'q'; 12][..], &euro[..1]].concat(),
            [&euro[1..], &[b'r'; 13][..]].concat(),
        ],
        // A value that starts with a continuation byte
        vec![b"ok".to_vec(), vec![0x80]],
        vec![vec![0x80, b'a']],
        // Invalid inside a value
        vec![vec![b'a', 0xff, b'b']],
        vec![vec![0xc0, 0x80]],
        vec![vec![0xed, 0xa0, 0x80]],
        // An incomplete character at the end of the last value
        vec![b"fine".to_vec(), vec![0xe2, 0x82]],
        // Long values, whose prefixes are not ASCII
        vec![vec![b'l'; 200], e[..1].to_vec(), e[1..].to_vec()],
        vec![[vec![b'l'; 199], e[..1].to_vec()].concat(), e[1..].to_vec()],
        vec![e.repeat(100), vec![b'k'; 300], euro.repeat(50)],
        vec![vec![b'm'; 40_000], e.to_vec()],
    ];
    for values in &cases {
        check(values, &mut rng);
    }
}

#[test]
fn inline_views_at_the_end_of_the_input() {
    for len in 0..=12 {
        let page = page_of(&[vec![b'v'; len]]);
        let mut views = Vec::new();
        decode_views(&page, 1, true, 0, 0, &mut views).unwrap();
        let mut want = [0u8; 16];
        want[..4].copy_from_slice(&(len as u32).to_le_bytes());
        want[4..4 + len].fill(b'v');
        assert_eq!(views, [u128::from_le_bytes(want)]);
    }
}

#[test]
fn view_offsets_overflow() {
    let page = page_of(&[vec![1; 20], vec![2; 3]]);
    let mut views = Vec::new();
    assert!(decode_views(&page, 2, false, 0, u32::MAX as usize - 3, &mut views).is_err());
    assert!(decode_views(&page, 2, false, 0, usize::MAX, &mut views).is_err());
    assert!(views.is_empty());
    decode_views(&page, 2, false, 0, u32::MAX as usize - 4, &mut views).unwrap();
    assert_eq!((views[0] >> 96) as u32, u32::MAX);
}

/// Values taken up to a byte limit, and the rest by the next call.
#[test]
fn byte_limits() {
    let mut rng = StdRng::seed_from_u64(8);
    for _ in 0..or_miri(300, 12) {
        let n = rng.random_range(0..40);
        let values: Vec<Vec<u8>> = (0..n).map(|_| random_value(&mut rng, true)).collect();
        let page = page_of(&values);
        let limit = rng.random_range(0..300);
        let mut offsets: Vec<i64> = Vec::new();
        let mut bytes = Vec::new();
        let mut input = &page[..];
        let mut got = 0;
        while got < n {
            let before = bytes.len();
            let t = decode_offsets(input, n - got, false, limit, &mut offsets, &mut bytes).unwrap();
            // As many as fit, and the next would not
            let sizes: Vec<usize> = values[got..got + t.values].iter().map(Vec::len).collect();
            assert_eq!(bytes.len() - before, sizes.iter().sum::<usize>());
            assert!(bytes.len() - before <= limit);
            if got + t.values < n {
                assert!(bytes.len() - before + values[got + t.values].len() > limit);
            }
            if t.values == 0 {
                assert!(values[got].len() > limit);
                break;
            }
            input = &input[t.bytes..];
            got += t.values;
        }
        let decoded: Vec<Vec<u8>> = offsets
            .windows(2)
            .map(|w| bytes[w[0] as usize..w[1] as usize].to_vec())
            .collect();
        assert_eq!(decoded, values[..decoded.len()]);
    }

    let mut stale = vec![0i32, 5];
    let page = page_of(&[vec![1; 20], vec![2; 3]]);
    assert!(decode_offsets(&page, 2, false, usize::MAX, &mut stale, &mut Vec::new()).is_err());
    assert_eq!(stale, [0, 5]);
}

#[test]
fn hostile_lengths() {
    let mut page = Vec::new();
    for len in [u32::MAX, u32::MAX - 3, i32::MAX as u32 + 1, 1 << 20, 5] {
        page.clear();
        page.extend(len.to_le_bytes());
        page.extend([b'a'; 4]);
        let mut offsets: Vec<i64> = Vec::new();
        let mut values = Vec::new();
        let mut views = Vec::new();
        let mut decimals: Vec<i128> = Vec::new();
        assert!(skip(&page, 1).is_err());
        assert!(decode_offsets(&page, 1, false, usize::MAX, &mut offsets, &mut values).is_err());
        assert!(decode_views(&page, 1, false, 0, 0, &mut views).is_err());
        assert!(decode_decimals(&page, 1, &mut decimals).is_err());
        assert!(offsets.is_empty() && values.is_empty() && views.is_empty());
    }
    // Huge counts fail before reserving for them
    let page = page_of(&[vec![1; 3]]);
    assert!(skip(&page, usize::MAX).is_err());
    assert!(decode_views(&page, usize::MAX, false, 0, 0, &mut Vec::new()).is_err());
    assert!(decode_decimals::<i32>(&page, 1 << 40, &mut Vec::new()).is_err());
    let mut offsets: Vec<i32> = Vec::new();
    let r = decode_offsets(
        &page,
        usize::MAX,
        false,
        usize::MAX,
        &mut offsets,
        &mut Vec::new(),
    );
    assert!(r.is_err());
    assert!(offsets.is_empty());
}

#[test]
fn truncation_at_every_prefix() {
    let mut rng = StdRng::seed_from_u64(3);
    let values: Vec<Vec<u8>> = (0..12).map(|_| random_value(&mut rng, true)).collect();
    let page = page_of(&values);
    let mut ends = vec![0];
    for v in &values {
        ends.push(ends.last().unwrap() + 4 + v.len());
    }
    for cut in lengths(0..page.len()) {
        let input = &page[..cut];
        let whole = ends.iter().rposition(|&e| e <= cut).unwrap();
        assert_eq!(skip(input, whole).unwrap(), ends[whole]);
        assert!(skip(input, whole + 1).is_err());
        let mut offsets: Vec<i32> = Vec::new();
        let mut bytes = Vec::new();
        let r = decode_offsets(input, whole + 1, true, usize::MAX, &mut offsets, &mut bytes);
        assert!(r.is_err());
        assert!(offsets.is_empty() && bytes.is_empty());
        assert_eq!(
            decode_offsets(input, whole, true, usize::MAX, &mut offsets, &mut bytes)
                .unwrap()
                .bytes,
            ends[whole]
        );
        let mut views = Vec::new();
        assert!(decode_views(input, whole + 1, true, 0, 0, &mut views).is_err());
        assert!(views.is_empty());
        assert_eq!(
            decode_views(input, whole, true, 0, 0, &mut views).unwrap(),
            ends[whole]
        );
        let mut decimals: Vec<[u8; 32]> = Vec::new();
        assert!(decode_decimals(input, whole + 1, &mut decimals).is_err());
        assert!(decimals.is_empty());
    }
}

#[test]
fn random_bytes_do_not_panic() {
    let mut rng = StdRng::seed_from_u64(4);
    for _ in 0..or_miri(2000, 60) {
        let len = rng.random_range(0..64);
        let mut page = random_bytes(&mut rng, len);
        // Mostly small lengths, so that some values decode
        for chunk in page.chunks_mut(7) {
            if rng.random_bool(0.7) {
                chunk[0] = rng.random_range(0..8);
                for b in chunk.iter_mut().skip(1).take(3) {
                    *b = 0;
                }
            }
        }
        let n = rng.random_range(0..12);
        let utf8 = rng.random();
        let mut offsets: Vec<i32> = Vec::new();
        let mut bytes = Vec::new();
        let a = decode_offsets(&page, n, utf8, usize::MAX, &mut offsets, &mut bytes);
        let b = decode_views(&page, n, utf8, 0, 0, &mut Vec::new());
        assert_eq!(a.is_ok(), b.is_ok());
        let m = skip(&page, n);
        if !utf8 {
            assert_eq!(m.is_ok(), a.is_ok());
        } else if a.is_ok() {
            assert!(m.is_ok());
        }
        let _ = decode_decimals::<i64>(&page, n, &mut Vec::new());
    }
}

#[test]
fn bit_flips() {
    let mut rng = StdRng::seed_from_u64(6);
    for _ in 0..or_miri(1000, 20) {
        let n = rng.random_range(1..20);
        let values: Vec<Vec<u8>> = (0..n).map(|_| random_value(&mut rng, false)).collect();
        let mut page = page_of(&values);
        for _ in 0..rng.random_range(1..4) {
            let bit = rng.random_range(0..page.len() * 8);
            page[bit / 8] ^= 1 << (bit % 8);
        }
        let mut offsets: Vec<i32> = Vec::new();
        let mut bytes = Vec::new();
        if decode_offsets(&page, n, true, usize::MAX, &mut offsets, &mut bytes).is_ok() {
            for w in offsets.windows(2) {
                assert!(std::str::from_utf8(&bytes[w[0] as usize..w[1] as usize]).is_ok());
            }
        }
        let mut views = Vec::new();
        if decode_views(&page, n, true, 0, 0, &mut views).is_ok() {
            for &v in &views {
                assert!(std::str::from_utf8(&view_value(v, &page, 0, 0)).is_ok());
            }
        }
        assert_eq!(views.is_empty(), offsets.is_empty());
    }
}

#[test]
fn decimals() {
    let mut rng = StdRng::seed_from_u64(5);
    let mut values = Vec::new();
    let mut want128: Vec<Option<i128>> = Vec::new();
    for _ in 0..or_miri(300, 60) {
        let w = rng.random_range(0..40usize);
        let v: i128 = match w {
            0 => 0,
            1..=16 => {
                let r: i128 = rng.random();
                (r << (8 * (16 - w))) >> (8 * (16 - w))
            }
            _ => rng.random::<i64>() as i128,
        };
        let bytes = match w {
            0 => vec![],
            1..=16 => v.to_be_bytes()[16 - w..].to_vec(),
            _ => {
                let fill = if v < 0 { 0xff } else { 0 };
                let mut b = vec![fill; w - 16];
                b.extend(v.to_be_bytes());
                if rng.random_bool(0.2) {
                    // A bad sign extension
                    b[0] ^= 1;
                    want128.push(None);
                    values.push(b);
                    continue;
                }
                b
            }
        };
        want128.push(Some(v));
        values.push(bytes);
    }
    for (v, want) in values.iter().zip(&want128) {
        let page = page_of(std::slice::from_ref(v));
        let mut out: Vec<i128> = Vec::new();
        match want {
            Some(w) => {
                assert_eq!(decode_decimals(&page, 1, &mut out).unwrap(), page.len());
                assert_eq!(out, [*w]);
                let mut wide: Vec<[u8; 32]> = Vec::new();
                decode_decimals(&page, 1, &mut wide).unwrap();
                assert_eq!(wide, [i256::from_i128(*w).to_be_bytes()]);
                // Into `i64` and `i32` exactly when the value fits
                let mut small: Vec<i64> = vec![3];
                match i64::try_from(*w) {
                    Ok(x) => {
                        decode_decimals(&page, 1, &mut small).unwrap();
                        assert_eq!(small, [3, x]);
                    }
                    Err(_) => {
                        assert!(decode_decimals(&page, 1, &mut small).is_err());
                        assert_eq!(small, [3]);
                    }
                }
                let mut small: Vec<i32> = vec![3];
                match i32::try_from(*w) {
                    Ok(x) => {
                        decode_decimals(&page, 1, &mut small).unwrap();
                        assert_eq!(small, [3, x]);
                    }
                    Err(_) => {
                        assert!(decode_decimals(&page, 1, &mut small).is_err());
                        assert_eq!(small, [3]);
                    }
                }
            }
            None => assert!(decode_decimals(&page, 1, &mut out).is_err()),
        }
    }
    let good: Vec<Vec<u8>> = values
        .iter()
        .zip(&want128)
        .filter(|(_, w)| w.is_some())
        .map(|(v, _)| v.clone())
        .collect();
    let page = page_of(&good);
    let mut out: Vec<i128> = vec![1];
    assert_eq!(
        decode_decimals(&page, good.len(), &mut out).unwrap(),
        page.len()
    );
    let want: Vec<i128> = want128.iter().flatten().copied().collect();
    assert_eq!(&out[1..], want);

    // Small values in `i32` and `i64`, of any length
    let values: Vec<Vec<u8>> = vec![vec![], vec![0x80], vec![0xff; 9], vec![0, 0, 0, 0, 0, 0x7f]];
    let page = page_of(&values);
    let mut out: Vec<i32> = Vec::new();
    decode_decimals(&page, 4, &mut out).unwrap();
    assert_eq!(out, [0, -128, -1, 127]);
    let mut out: Vec<i64> = Vec::new();
    decode_decimals(&page, 4, &mut out).unwrap();
    assert_eq!(out, [0, -128, -1, 127]);
}

/// The decoding contract: on every error the outputs are as they were, and no count
/// panics.
#[test]
fn errors_leave_outputs_unchanged() {
    // A value that is neither UTF-8 nor a decimal that fits
    let bad = [vec![1; 3], vec![0xff; 17]].concat();
    let page = page_of(&[b"abc".to_vec(), bad, b"def".to_vec()]);
    for n in [2, 4, 1000, usize::MAX / 2, usize::MAX] {
        for utf8 in [false, true] {
            let (mut offsets, mut values) = (vec![0i32, 1], vec![b'x']);
            let r = decode_offsets(&page, n, utf8, usize::MAX, &mut offsets, &mut values);
            if r.is_err() {
                assert_eq!((offsets, values), (vec![0, 1], vec![b'x']));
            }
            let mut views = vec![5u128];
            if decode_views(&page, n, utf8, 0, 0, &mut views).is_err() {
                assert_eq!(views, [5]);
            }
        }
        let mut out = vec![5i32];
        assert!(decode_decimals(&page, n, &mut out).is_err());
        assert_eq!(out, [5]);
    }
    let (mut offsets, mut values) = (Vec::<i32>::new(), Vec::new());
    assert!(decode_offsets(&page, 2, true, usize::MAX, &mut offsets, &mut values).is_err());
    assert!(offsets.is_empty() && values.is_empty());
}

#[test]
fn decode_views_available_matches_decode_views_long_across_tile_cuts() {
    let mut vals: Vec<Vec<u8>> = Vec::new();
    // Equal-length inline block (hits `inline_blocks`), mixed short/long
    // ASCII + multi-byte UTF-8, and a > 4 KiB value straddling tiles.
    for _ in 0..or_miri(40, 34) {
        vals.push(b"abc12345".to_vec());
    }
    for i in 0..or_miri(400usize, 40usize) {
        let s = match i % 5 {
            0 => String::new(),
            1 => format!("s{i}"),
            2 => format!("https://example.com/item/{i}?q=caf\u{00E9}"),
            3 => "tile-boundary-segment-".repeat(12),
            _ => format!("utf8-\u{1F600}-{i}-long-view-value"),
        };
        vals.push(s.into_bytes());
    }
    vals.push("huge-value-".repeat(or_miri(500, 400)).into_bytes());

    let page = page_of(&vals);
    let base = 128usize;
    let buf_idx = 3u32;

    let steps: &[usize] = or_miri(&[1, 7, 16, 63, 64, 512, 4096], &[7, 64, 4096]);
    for utf8 in [false, true] {
        let mut expected = Vec::new();
        let (exp_bytes, exp_long) =
            decode_views_long(&page, vals.len(), utf8, buf_idx, base, &mut expected).unwrap();
        assert_eq!(exp_bytes, page.len());

        for &step in steps {
            let mut got = Vec::new();
            let mut pos = 0usize;
            let mut avail_end = 0usize;
            let mut rem = vals.len();
            let mut any_long = false;
            while rem > 0 {
                if avail_end <= pos {
                    avail_end = (avail_end + step).min(page.len());
                }
                let avail = decode_views_available(
                    &page[pos..avail_end],
                    rem,
                    utf8,
                    buf_idx,
                    base + pos,
                    &mut got,
                )
                .unwrap();
                pos += avail.bytes;
                any_long |= avail.any_long;
                rem -= avail.values;
                if rem > 0 {
                    let abs_need = pos + avail.next_needed;
                    assert!(abs_need <= page.len());
                    avail_end = abs_need.max(avail_end + step).min(page.len());
                } else {
                    assert_eq!(avail.next_needed, 0);
                }
            }
            assert_eq!(pos, page.len());
            assert_eq!(any_long, exp_long);
            assert_eq!(got, expected, "utf8={utf8} step={step}");
        }
    }

    // Invalid UTF-8 leaves `views` unchanged.
    let bad = page_of(&[b"valid".to_vec(), vec![0xFF, 0xFE], b"tail".to_vec()]);
    let mut views = vec![99u128];
    assert!(decode_views_available(&bad, 3, true, 0, 0, &mut views).is_err());
    assert_eq!(views, [99u128]);
}

#[test]
fn utf8_error_precedes_truncation_and_offset_overflow() {
    fn assert_utf8_err(err: ParquetError) {
        match err.kind() {
            par1_format::errors::ParquetErrorKind::General(msg) => {
                assert_eq!(msg.as_ref(), "invalid UTF-8 in a byte array value");
            }
            other => panic!("expected invalid UTF-8 error, got {other:?}"),
        }
    }

    // 1. `decode_views_long` when `n > input.len() / 4`: invalid UTF-8 in
    //    value 0 (or after a valid value) must precede `EOF`.
    let bad_first = page_of(&[b"bad-\xff-utf8".to_vec()]);
    let mut views = Vec::new();
    assert_utf8_err(decode_views_long(&bad_first, 100, true, 0, 0, &mut views).unwrap_err());
    assert!(views.is_empty());

    let bad_second = page_of(&[b"valid-first-value".to_vec(), b"second-\xfe".to_vec()]);
    assert_utf8_err(decode_views_long(&bad_second, 50, true, 0, 0, &mut views).unwrap_err());
    assert!(views.is_empty());

    // When all complete values before truncation are valid UTF-8, `EOF` wins.
    let good_short = page_of(&[b"valid-only".to_vec()]);
    assert!(matches!(
        (decode_views_long(&good_short, 50, true, 0, 0, &mut views))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::EOF(_))
    ));

    // 2. Invalid UTF-8 before a `u32` view-offset overflow must precede the
    //    overflow error in both `decode_views_long` and `decode_views_available`.
    let bad_then_long = page_of(&[b"bad\xff".to_vec(), b"0123456789abcdef".to_vec()]);
    let overflow_base = u32::MAX as usize - 6;
    assert_utf8_err(
        decode_views_long(&bad_then_long, 2, true, 0, overflow_base, &mut views).unwrap_err(),
    );
    assert_utf8_err(
        decode_views_available(&bad_then_long, 2, true, 0, overflow_base, &mut views).unwrap_err(),
    );

    // 3. Invalid UTF-8 on the `u32`-overflowing value itself must also
    //    precede the offset-overflow error.
    let overflow_bad = page_of(&[b"0123456789abc\xffef".to_vec()]);
    assert_utf8_err(
        decode_views_long(&overflow_bad, 1, true, 0, u32::MAX as usize, &mut views).unwrap_err(),
    );
    assert_utf8_err(
        decode_views_available(&overflow_bad, 1, true, 0, u32::MAX as usize, &mut views)
            .unwrap_err(),
    );

    // 4. `decode_offsets` must also report invalid UTF-8 in already-buffered
    //    values before returning `EOF` on a truncated page.
    for bad in [&bad_first, &bad_second] {
        let mut offsets = Vec::<i32>::new();
        let mut values = Vec::new();
        assert_utf8_err(
            decode_offsets(bad, 50, true, usize::MAX, &mut offsets, &mut values).unwrap_err(),
        );
    }
    let mut offsets = Vec::<i32>::new();
    let mut values = Vec::new();
    assert!(matches!(
        (decode_offsets(&good_short, 50, true, usize::MAX, &mut offsets, &mut values))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::EOF(_))
    ));
}

#[test]
fn fixed_stride_long_blocks_match_view_of_and_validate_utf8() {
    // Exercise boundary widths 13, 20 (timestamps), 36 (UUIDs), and 64 across
    // multiple EQUAL_BLOCK=32 blocks plus tail, with non-zero base and buffer id.
    for width in [13usize, 20, 36, 64] {
        let count = EQUAL_BLOCK * 2 + 7;
        let values: Vec<Vec<u8>> = (0..count)
            .map(|i| {
                let mut v = vec![b'a' + (i % 26) as u8; width];
                v[0] = b'0' + (i % 10) as u8;
                v[width - 1] = b'A' + ((i / 10) % 26) as u8;
                v
            })
            .collect();
        let page = page_of(&values);
        let base = 128usize;
        let buf_id = 5u32;

        let mut want = Vec::with_capacity(count);
        let mut off = base;
        for v in &values {
            want.push(view_of(v, buf_id, (off + 4) as u32));
            off += 4 + v.len();
        }

        for utf8 in [false, true] {
            let mut got = Vec::new();
            let (consumed, any_long) =
                decode_views_long(&page, count, utf8, buf_id, base, &mut got).unwrap();
            assert_eq!(consumed, page.len());
            assert!(any_long);
            assert_eq!(got, want, "decode_views_long width={width} utf8={utf8}");

            let mut avail = Vec::new();
            let summary =
                decode_views_available(&page, count, utf8, buf_id, base, &mut avail).unwrap();
            assert_eq!(summary.values, count);
            assert_eq!(summary.bytes, page.len());
            assert!(summary.any_long);
            assert_eq!(summary.next_needed, 0);
            assert_eq!(
                avail, want,
                "decode_views_available width={width} utf8={utf8}"
            );
        }

        // Exact multiple of EQUAL_BLOCK with invalid UTF-8 inside block 1 must fail
        // with invalid UTF-8 (even if a subsequent value is truncated).
        let mut bad_vals = values[..EQUAL_BLOCK + 1].to_vec();
        bad_vals[17][5] = 0xFF;
        let mut bad_page = page_of(&bad_vals);
        bad_page.pop(); // truncate last value
        let mut views = Vec::new();
        let err = decode_views_long(&bad_page, EQUAL_BLOCK + 1, true, buf_id, base, &mut views)
            .unwrap_err();
        assert!(
            matches!(err.kind(), par1_format::errors::ParquetErrorKind::General(m) if m == "invalid UTF-8 in a byte array value"),
            "expected UTF-8 error before EOF, got {err:?}"
        );
        assert!(views.is_empty());

        let err =
            decode_views_available(&bad_page, EQUAL_BLOCK + 1, true, buf_id, base, &mut views)
                .unwrap_err();
        assert!(
            matches!(err.kind(), par1_format::errors::ParquetErrorKind::General(m) if m == "invalid UTF-8 in a byte array value"),
            "expected UTF-8 error in decode_views_available, got {err:?}"
        );
        assert!(views.is_empty());
    }

    // Boundary check: `base + page.len() == u32::MAX` (and within 3 bytes)
    // must not overflow on the final post-increment inside `long_blocks`.
    let values: Vec<Vec<u8>> = (0..EQUAL_BLOCK)
        .map(|i| vec![b'a' + (i % 26) as u8; 16])
        .collect();
    let page = page_of(&values);
    for slack in [0usize, 1, 3, 4] {
        let base = u32::MAX as usize - page.len() - slack;
        let mut want = Vec::with_capacity(EQUAL_BLOCK);
        let mut off = base;
        for v in &values {
            want.push(view_of(v, 2, (off + 4) as u32));
            off += 4 + v.len();
        }
        for utf8 in [false, true] {
            let mut got = Vec::new();
            let (consumed, any_long) =
                decode_views_long(&page, EQUAL_BLOCK, utf8, 2, base, &mut got).unwrap();
            assert_eq!(consumed, page.len());
            assert!(any_long);
            assert_eq!(got, want, "slack={slack} utf8={utf8}");

            let mut avail = Vec::new();
            let summary =
                decode_views_available(&page, EQUAL_BLOCK, utf8, 2, base, &mut avail).unwrap();
            assert_eq!(summary.values, EQUAL_BLOCK);
            assert_eq!(summary.bytes, page.len());
            assert!(summary.any_long);
            assert_eq!(summary.next_needed, 0);
            assert_eq!(avail, want, "avail slack={slack} utf8={utf8}");
        }
    }
}

#[test]
fn fused_ascii_check_catches_non_ascii_at_every_offset_in_blocks_and_chunks() {
    // 1. `long_blocks` (width 36 UUID-like): valid UTF-8 and invalid UTF-8 at
    //    every byte position 0..36 inside the 2nd EQUAL_BLOCK.
    let base_vals: Vec<Vec<u8>> = (0..EQUAL_BLOCK * 2)
        .map(|i| vec![b'a' + (i % 26) as u8; 36])
        .collect();
    let bad_long_offs = or_miri((0..36usize).collect::<Vec<_>>(), vec![0, 4, 16, 32, 35]);
    for bad_off in bad_long_offs {
        let mut vals = base_vals.clone();
        vals[EQUAL_BLOCK + 5][bad_off] = 0x80; // lone continuation byte
        let page = page_of(&vals);
        let mut views = Vec::new();
        assert!(
            decode_views_long(&page, vals.len(), true, 0, 0, &mut views).is_err(),
            "long_blocks failed to reject invalid UTF-8 at offset {bad_off}"
        );
        assert!(
            decode_views_available(&page, vals.len(), true, 0, 0, &mut views).is_err(),
            "decode_views_available failed to reject invalid UTF-8 at offset {bad_off}"
        );
        // Binary mode must still accept the same bytes.
        assert!(decode_views_long(&page, vals.len(), false, 0, 0, &mut views).is_ok());
    }
    // Valid multi-byte UTF-8 inside `long_blocks` must succeed.
    let mut valid_utf8_long = base_vals;
    valid_utf8_long[EQUAL_BLOCK + 3][10] = 0xC3;
    valid_utf8_long[EQUAL_BLOCK + 3][11] = 0xA9; // 'é'
    let page = page_of(&valid_utf8_long);
    let mut views = Vec::new();
    assert!(decode_views_long(&page, valid_utf8_long.len(), true, 0, 0, &mut views).is_ok());

    // 2. `inline_blocks` (width 8): invalid UTF-8 at every byte offset 0..8
    //    must be rejected; valid UTF-8 accepted.
    let inline_base: Vec<Vec<u8>> = (0..EQUAL_BLOCK + 16)
        .map(|_| b"abcdefgh".to_vec())
        .collect();
    let bad_inline_offs = or_miri((0..8usize).collect::<Vec<_>>(), vec![0, 3, 7]);
    for bad_off in bad_inline_offs {
        let mut vals = inline_base.clone();
        vals[19][bad_off] = 0xFF;
        let page = page_of(&vals);
        let mut views = Vec::new();
        assert!(
            decode_views_long(&page, vals.len(), true, 0, 0, &mut views).is_err(),
            "inline_blocks failed to reject invalid UTF-8 at offset {bad_off}"
        );
    }
    let mut valid_inline = inline_base;
    valid_inline[19][6] = 0xC3;
    valid_inline[19][7] = 0xA9;
    let page = page_of(&valid_inline);
    let mut views = Vec::new();
    assert!(decode_views_long(&page, valid_inline.len(), true, 0, 0, &mut views).is_ok());

    // 3. Inline-only variable-length UTF8_CHUNK (no `inline_blocks` / `long_blocks`
    //    prefix): pure ASCII skips full UTF-8 scan; a single invalid byte in
    //    any length 1..=12 must be rejected, and valid multi-byte UTF-8 accepted.
    let short_vals: Vec<Vec<u8>> = (0..UTF8_CHUNK + or_miri(30, 4))
        .map(|i| vec![b'a' + (i % 26) as u8; (i % 12) + 1])
        .collect();
    let ascii_page = page_of(&short_vals);
    let mut views = Vec::new();
    assert!(decode_views_long(&ascii_page, short_vals.len(), true, 0, 0, &mut views).is_ok());

    let bad_indices: &[usize] = or_miri(
        &[0, 11, UTF8_CHUNK - 1, UTF8_CHUNK, UTF8_CHUNK + 29],
        &[UTF8_CHUNK - 1, UTF8_CHUNK],
    );
    for &bad_idx in bad_indices {
        let mut bad_vals = short_vals.clone();
        let last = bad_vals[bad_idx].len() - 1;
        bad_vals[bad_idx][last] = 0xFE;
        let page = page_of(&bad_vals);
        let mut v = Vec::new();
        assert!(
            decode_views_long(&page, bad_vals.len(), true, 0, 0, &mut v).is_err(),
            "inline chunk failed to reject invalid UTF-8 at index {bad_idx}"
        );
        assert!(
            decode_views_available(&page, bad_vals.len(), true, 0, 0, &mut v).is_err(),
            "available inline chunk failed to reject invalid UTF-8 at index {bad_idx}"
        );
    }
}
