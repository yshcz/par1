//! PLAIN decoding of byte arrays: each value a little-endian `u32` length
//! followed by its bytes.
//!
//! Every length is checked against the input left before it is used, so a
//! length near `u32::MAX` is an error, never an overflow or a large
//! allocation. On an error nothing is appended to the outputs.
//!
//! UTF-8 is validated per call, never per value, in one of two ways:
//!
//! - [`decode_offsets`] copies the values into one contiguous buffer, then
//!   checks it with an ASCII fast path (`is_ascii`), falling back to one
//!   `std::str::from_utf8` over the whole buffer and a pass over the offsets
//!   that checks each value starts at a character boundary. A valid buffer
//!   cut at character boundaries is a sequence of valid strings.
//! - [`decode_views`] does not copy, so it validates the page itself: the
//!   values with the length prefixes between them, as long as every byte of
//!   a prefix is ASCII (a length below 128, for short strings). A valid run
//!   whose separators are ASCII characters is a sequence of valid values, as
//!   an ASCII byte can neither continue nor start a multi-byte character
//!   that spans it, so no boundary checks are needed. A prefix with a byte of
//!   128 or more ends the run; such a value is long anyway.

use arrow_array::OffsetSizeTrait;
use par1_format::errors::{ParquetError, Result};

use super::decode::DecimalNative;

/// Bytes past the values that [`decode_offsets`] may reserve and write, to
/// copy short values in one 16-byte move.
const SLACK: usize = 16;

/// The extent of some PLAIN byte array values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent {
    /// The bytes of the encoding, prefixes included.
    pub bytes: usize,
    /// The bytes of the values, prefixes excluded.
    pub data: usize,
}

fn eof(n: usize, len: usize) -> ParquetError {
    ParquetError::EOF(format!("{n} PLAIN byte array values in {len} bytes"))
}

/// The length prefix at `pos` of `input`, if the 4 bytes are there.
#[inline(always)]
fn prefix(input: &[u8], pos: usize) -> Option<u32> {
    let b = input.get(pos..pos.checked_add(4)?)?;
    Some(u32::from_le_bytes(b.try_into().unwrap()))
}

/// Returns the extent of the `n` PLAIN byte array values at the front of
/// `input`, after checking every length against the bytes present: to skip
/// them, or to reserve exactly for them.
pub fn measure(input: &[u8], n: usize) -> Result<Extent> {
    let mut pos = 0usize;
    for _ in 0..n {
        let len = prefix(input, pos).ok_or_else(|| eof(n, input.len()))? as usize;
        // `pos + 4 <= input.len()`
        if len > input.len() - pos - 4 {
            return Err(eof(n, input.len()));
        }
        pos += 4 + len;
    }
    Ok(Extent {
        bytes: pos,
        data: pos - 4 * n,
    })
}

/// Returns the number of bytes of the `n` PLAIN byte array values at the
/// front of `input`, to skip them.
pub fn skip(input: &[u8], n: usize) -> Result<usize> {
    Ok(measure(input, n)?.bytes)
}

/// An error for invalid UTF-8.
fn invalid_utf8() -> ParquetError {
    ParquetError::General("invalid UTF-8 in a byte array value".to_string())
}

/// Whether `b` is valid UTF-8, with an ASCII fast path.
#[inline]
fn is_utf8(b: &[u8]) -> bool {
    b.is_ascii() || std::str::from_utf8(b).is_ok()
}

/// Appends the `n` PLAIN byte array values at the front of `input` to an
/// Arrow offsets buffer and values buffer (`Binary`, `Utf8`, and their
/// `Large` forms), and returns the number of bytes consumed. With `utf8`,
/// returns an error unless every value is valid UTF-8.
///
/// `offsets` ends with `values.len()`, or is empty, and then gets that
/// offset first. Returns an error if an offset would not fit `O`.
pub fn decode_offsets<O: OffsetSizeTrait>(
    input: &[u8],
    n: usize,
    utf8: bool,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<usize> {
    let extent = measure(input, n)?;
    let base = values.len();
    if offsets.last().is_some_and(|o| o.as_usize() != base) {
        return Err(ParquetError::InvalidInput(format!(
            "offsets end at {:?}, not at the {base} bytes of values",
            offsets.last()
        )));
    }
    let end = end_offset::<O>(base, extent.data)?;

    let first = offsets.is_empty();
    offsets.reserve(n + first as usize);
    values.reserve(extent.data + SLACK);
    let src = input.as_ptr();
    let src_len = input.len();
    let dst = values.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    // From the start of the buffer, so that the offset before the new ones
    // can be read through it
    let had = offsets.len();
    let off = offsets.as_mut_ptr();

    // SAFETY: `measure` checked that the `n` values lie within `input`, so
    // every prefix and value read is in it; the values take `extent.data`
    // bytes of `dst`, and a 16-byte copy of a shorter value ends within the
    // `SLACK` past them; `off` holds `had` offsets, at least one unless
    // `first`, and has room for `n + first` more, which fit `O` as they are
    // at most `end`
    unsafe {
        if first {
            off.write(O::usize_as(base));
        }
        // The offset of the start of the first value, then one per value
        let starts = off.add((had + first as usize) - 1);
        let off = starts.add(1);
        let (mut pos, mut o) = (0usize, 0usize);
        for i in 0..n {
            let len = u32::from_le(src.add(pos).cast::<u32>().read_unaligned()) as usize;
            let s = pos + 4;
            if len <= 16 && s + 16 <= src_len {
                dst.add(o)
                    .cast::<[u8; 16]>()
                    .write_unaligned(src.add(s).cast::<[u8; 16]>().read_unaligned());
            } else {
                std::ptr::copy_nonoverlapping(src.add(s), dst.add(o), len);
            }
            o += len;
            off.add(i).write(O::usize_as(base + o));
            pos = s + len;
        }
        debug_assert_eq!(base + o, end);

        if utf8 {
            let data = std::slice::from_raw_parts(dst, extent.data);
            if !data.is_ascii() {
                let starts = std::slice::from_raw_parts(starts, n);
                if std::str::from_utf8(data).is_err() || !starts_at_boundaries(data, base, starts) {
                    return Err(invalid_utf8());
                }
            }
        }

        offsets.set_len(had + first as usize + n);
        values.set_len(end);
    }
    Ok(extent.bytes)
}

/// The offset after `data` bytes more than `base`, or an error if it does
/// not fit `O`.
fn end_offset<O: OffsetSizeTrait>(base: usize, data: usize) -> Result<usize> {
    base.checked_add(data)
        .filter(|&e| O::from_usize(e).is_some())
        .ok_or_else(|| {
            ParquetError::General(format!(
                "{data} bytes of byte array values after {base} overflow {}-bit offsets",
                8 * size_of::<O>()
            ))
        })
}

/// Whether every value of `data`, the values from offset `base`, starts at a
/// character boundary, given the offsets of the value starts.
#[inline(never)]
fn starts_at_boundaries<O: OffsetSizeTrait>(data: &[u8], base: usize, starts: &[O]) -> bool {
    starts.iter().fold(true, |ok, &s| {
        // A start at the end is that of an empty value
        let b = data
            .get(s.as_usize().wrapping_sub(base))
            .copied()
            .unwrap_or(0);
        ok & ((b as i8) >= -0x40)
    })
}

/// The 16-byte Arrow view of a value of at most 12 bytes, whose prefix is at
/// `pos` of `input`.
#[inline(always)]
fn inline_view(input: &[u8], pos: usize, len: usize) -> u128 {
    debug_assert!(len <= 12);
    match input.get(pos..pos + 16) {
        // The prefix and value in place are the view, masked past the value
        Some(block) => {
            let v = u128::from_le_bytes(block.try_into().unwrap());
            v & (u128::MAX >> (128 - 8 * (4 + len)))
        }
        None => {
            let mut block = [0u8; 16];
            block[..4 + len].copy_from_slice(&input[pos..pos + 4 + len]);
            u128::from_le_bytes(block)
        }
    }
}

/// Appends the Arrow views (`BinaryView`, `Utf8View`) of the `n` PLAIN byte
/// array values at the front of `input` to `views`, and returns the number of
/// bytes consumed. With `utf8`, returns an error unless every value is valid
/// UTF-8.
///
/// `input` is the bytes from offset `base` of the data buffer `buffer` of the
/// array: values of more than 12 bytes point there, and shorter ones are
/// inlined. Returns an error if such a value starts past `u32::MAX`.
pub fn decode_views(
    input: &[u8],
    n: usize,
    utf8: bool,
    buffer: u32,
    base: usize,
    views: &mut Vec<u128>,
) -> Result<usize> {
    if n > input.len() / 4 {
        return Err(eof(n, input.len()));
    }
    views.reserve(n);
    let dst = &mut views.spare_capacity_mut()[..n];
    let (mut pos, mut run) = (0usize, 0usize);
    for d in dst.iter_mut() {
        let word = prefix(input, pos).ok_or_else(|| eof(n, input.len()))?;
        let len = word as usize;
        let s = pos + 4;
        if len > input.len() - s {
            return Err(eof(n, input.len()));
        }
        let view = if len <= 12 {
            inline_view(input, pos, len)
        } else {
            let at = base
                .checked_add(s)
                .and_then(|a| u32::try_from(a).ok())
                .ok_or_else(|| {
                    ParquetError::General(format!(
                        "byte array value at {base} + {s} past the u32 offsets of views"
                    ))
                })?;
            let head = u32::from_le_bytes(input[s..s + 4].try_into().unwrap());
            (len as u128) | ((head as u128) << 32) | ((buffer as u128) << 64) | ((at as u128) << 96)
        };
        d.write(view);
        if utf8 && word & 0x8080_8080 != 0 {
            if !is_utf8(&input[run..pos]) {
                return Err(invalid_utf8());
            }
            run = s;
        }
        pos = s + len;
    }
    if utf8 && !is_utf8(&input[run..pos]) {
        return Err(invalid_utf8());
    }
    // SAFETY: the loop initialized `n` views after the length
    unsafe { views.set_len(views.len() + n) };
    Ok(pos)
}

/// Appends the `n` PLAIN `BYTE_ARRAY` decimals at the front of `input`,
/// big-endian two's complement of any length, to `out` as `T`, and returns
/// the number of bytes consumed.
///
/// An empty value is zero, as in the arrow-rs reader. A value longer than `T`
/// is accepted when its extra leading bytes only repeat the sign, and is an
/// error otherwise.
pub fn decode_decimals<T: DecimalNative>(
    input: &[u8],
    n: usize,
    out: &mut Vec<T>,
) -> Result<usize> {
    if n > input.len() / 4 {
        return Err(eof(n, input.len()));
    }
    let size = size_of::<T>();
    out.reserve(n);
    let dst = &mut out.spare_capacity_mut()[..n];
    let mut pos = 0usize;
    for d in dst.iter_mut() {
        let len = prefix(input, pos).ok_or_else(|| eof(n, input.len()))? as usize;
        let s = pos + 4;
        if len > input.len() - s {
            return Err(eof(n, input.len()));
        }
        let b = &input[s..s + len];
        let v = if b.is_empty() {
            T::default()
        } else if len <= size {
            T::from_be_slice(b)
        } else {
            let (extra, rest) = b.split_at(len - size);
            let sign = if rest[0] & 0x80 != 0 { 0xff } else { 0 };
            if extra.iter().any(|&e| e != sign) {
                return Err(ParquetError::General(format!(
                    "decimal of {len} bytes overflows {size} bytes"
                )));
            }
            T::from_be_slice(rest)
        };
        d.write(v);
        pos = s + len;
    }
    // SAFETY: the loop initialized `n` values after the length
    unsafe { out.set_len(out.len() + n) };
    Ok(pos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plain::bytes::encode;
    use arrow_buffer::i256;
    use rand::prelude::*;

    fn page_of(values: &[Vec<u8>]) -> Vec<u8> {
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
            (false, 0) => (0..len).map(|_| rng.random()).collect(),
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
    /// value is not UTF-8.
    fn check(values: &[Vec<u8>], rng: &mut StdRng) {
        let n = values.len();
        let page = page_of(values);
        let mut buffer = vec![0xeeu8; rng.random_range(0..5)];
        let base = buffer.len();
        buffer.extend_from_slice(&page);
        let input = &buffer[base..];
        let all_utf8 = values.iter().all(|v| std::str::from_utf8(v).is_ok());
        let data: usize = values.iter().map(Vec::len).sum();
        assert_eq!(
            measure(input, n).unwrap(),
            Extent {
                bytes: page.len(),
                data
            }
        );
        assert_eq!(skip(input, n).unwrap(), page.len());

        for utf8 in [false, true] {
            let split = rng.random_range(0..=n);
            let mut offsets: Vec<i32> = Vec::new();
            let mut bytes = Vec::new();
            let a = decode_offsets(input, split, utf8, &mut offsets, &mut bytes);
            let b = a
                .as_ref()
                .ok()
                .map(|&a| decode_offsets(&input[a..], n - split, utf8, &mut offsets, &mut bytes));
            let ok_offsets = match (a, b) {
                (Ok(a), Some(Ok(b))) => {
                    assert_eq!(a + b, page.len());
                    assert_eq!(offsets.len(), n + 1);
                    let got: Vec<Vec<u8>> = offsets
                        .windows(2)
                        .map(|w| bytes[w[0] as usize..w[1] as usize].to_vec())
                        .collect();
                    assert_eq!(got, values);
                    true
                }
                _ => false,
            };

            let mut views = vec![7u128];
            let ok_views = match decode_views(input, split, utf8, 3, base, &mut views) {
                Ok(a) => {
                    match decode_views(&input[a..], n - split, utf8, 3, base + a, &mut views) {
                        Ok(b) => {
                            assert_eq!(a + b, page.len());
                            assert_eq!(views[0], 7);
                            let got: Vec<Vec<u8>> = views[1..]
                                .iter()
                                .map(|&v| view_value(v, &buffer, 3, 0))
                                .collect();
                            assert_eq!(got, values);
                            true
                        }
                        Err(_) => false,
                    }
                }
                Err(_) => false,
            };

            let want = !utf8 || all_utf8;
            assert_eq!(ok_offsets, want, "{values:?}");
            assert_eq!(ok_views, want, "{values:?}");
        }
    }

    #[test]
    fn round_trips() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..400 {
            let n = rng.random_range(0..60);
            let ascii = rng.random_bool(0.4);
            let values: Vec<Vec<u8>> = (0..n).map(|_| random_value(&mut rng, ascii)).collect();
            check(&values, &mut rng);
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

    #[test]
    fn offsets_overflow() {
        let page = page_of(&[vec![1; 20], vec![2; 3]]);
        let mut offsets = vec![0i32];
        let mut values = Vec::new();
        decode_offsets(&page, 2, false, &mut offsets, &mut values).unwrap();
        assert_eq!(offsets, [0, 20, 23]);

        let mut stale = vec![0i32, 5];
        assert!(decode_offsets(&page, 2, false, &mut stale, &mut values).is_err());
        assert_eq!(stale, [0, 5]);

        let max = i32::MAX as usize;
        assert_eq!(end_offset::<i32>(max - 23, 23).unwrap(), max);
        assert!(end_offset::<i32>(max - 22, 23).is_err());
        assert!(end_offset::<i32>(0, max + 1).is_err());
        assert!(end_offset::<i64>(usize::MAX, 1).is_err());
        assert_eq!(end_offset::<i64>(max, 23).unwrap(), max + 23);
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
            assert!(measure(&page, 1).is_err());
            assert!(decode_offsets(&page, 1, false, &mut offsets, &mut values).is_err());
            assert!(decode_views(&page, 1, false, 0, 0, &mut views).is_err());
            assert!(decode_decimals(&page, 1, &mut decimals).is_err());
            assert!(offsets.is_empty() && values.is_empty() && views.is_empty());
        }
        // Huge counts fail before reserving for them
        let page = page_of(&[vec![1; 3]]);
        assert!(measure(&page, usize::MAX).is_err());
        assert!(decode_views(&page, usize::MAX, false, 0, 0, &mut Vec::new()).is_err());
        assert!(decode_decimals::<i32>(&page, 1 << 40, &mut Vec::new()).is_err());
        let mut offsets: Vec<i32> = Vec::new();
        assert!(decode_offsets(&page, usize::MAX, false, &mut offsets, &mut Vec::new()).is_err());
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
        for cut in 0..page.len() {
            let input = &page[..cut];
            let whole = ends.iter().rposition(|&e| e <= cut).unwrap();
            assert_eq!(skip(input, whole).unwrap(), ends[whole]);
            assert!(skip(input, whole + 1).is_err());
            let mut offsets: Vec<i32> = Vec::new();
            let mut bytes = Vec::new();
            assert!(decode_offsets(input, whole + 1, true, &mut offsets, &mut bytes).is_err());
            assert!(offsets.is_empty() && bytes.is_empty());
            assert_eq!(
                decode_offsets(input, whole, true, &mut offsets, &mut bytes).unwrap(),
                ends[whole]
            );
            let mut views = Vec::new();
            assert!(decode_views(input, whole + 1, true, 0, 0, &mut views).is_err());
            assert!(views.is_empty());
            assert_eq!(
                decode_views(input, whole, true, 0, 0, &mut views).unwrap(),
                ends[whole]
            );
            let mut decimals: Vec<i256> = Vec::new();
            assert!(decode_decimals(input, whole + 1, &mut decimals).is_err());
        }
    }

    #[test]
    fn random_bytes_do_not_panic() {
        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..2000 {
            let len = rng.random_range(0..64);
            let mut page: Vec<u8> = (0..len).map(|_| rng.random()).collect();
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
            let a = decode_offsets(&page, n, utf8, &mut offsets, &mut bytes);
            let b = decode_views(&page, n, utf8, 0, 0, &mut Vec::new());
            assert_eq!(a.is_ok(), b.is_ok());
            let m = measure(&page, n);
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
        for _ in 0..1000 {
            let n = rng.random_range(1..20);
            let values: Vec<Vec<u8>> = (0..n).map(|_| random_value(&mut rng, false)).collect();
            let mut page = page_of(&values);
            for _ in 0..rng.random_range(1..4) {
                let bit = rng.random_range(0..page.len() * 8);
                page[bit / 8] ^= 1 << (bit % 8);
            }
            let mut offsets: Vec<i32> = Vec::new();
            let mut bytes = Vec::new();
            if decode_offsets(&page, n, true, &mut offsets, &mut bytes).is_ok() {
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
        for _ in 0..300 {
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
                    let mut wide: Vec<i256> = Vec::new();
                    decode_decimals(&page, 1, &mut wide).unwrap();
                    assert_eq!(wide, [i256::from_i128(*w)]);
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
    }
}
