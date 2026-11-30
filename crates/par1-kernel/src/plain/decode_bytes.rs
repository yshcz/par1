//! PLAIN decoding of byte arrays, each value a little-endian `u32` length
//! followed by its bytes, under the [decoding contract](crate#decoding-contract).
//!
//! Every length is checked against the input left before it is used, so a
//! length near `u32::MAX` is an error, never an overflow or a large
//! allocation.
//!
//! UTF-8 is validated per call, never per value, in one of two ways:
//!
//! - [`decode_offsets`] copies the values into one contiguous buffer, and
//!   folds the bytes its copies move into an ASCII check of them (which
//!   bytes read past a value can only fail), falling back to a pass of
//!   `is_ascii`, then one bulk UTF-8 check over the whole buffer and a
//!   pass over the offsets that checks each value starts at a character
//!   boundary. A valid buffer cut at character boundaries is a sequence of
//!   valid strings.
//! - [`decode_views`] does not copy, so it validates the page itself: the
//!   values with the length prefixes between them, as long as every byte of
//!   a prefix is ASCII (a length below 128, for short strings). A valid run
//!   whose separators are ASCII characters is a sequence of valid values, as
//!   an ASCII byte can neither continue nor start a multi-byte character
//!   that spans it, so no boundary checks are needed. A prefix with a byte of
//!   128 or more ends the run; such a value is long anyway.

use std::mem::MaybeUninit;

use arrow_array::OffsetSizeTrait;
use par1_format::errors::{ParquetError, Result};

use super::decode::{DecimalNative, decimal_error, decimal_from_be};
use crate::buffers::{ByteOut, reserve};
use crate::utf8;

/// The values a call decoded, and the bytes of the input they took.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Taken {
    /// Number of values decoded.
    pub values: usize,
    /// The bytes of the input, length prefixes included.
    pub bytes: usize,
}

fn eof(n: usize, len: usize) -> ParquetError {
    ParquetError::EOF(format!("{n} PLAIN byte array values in {len} bytes"))
}

/// The PLAIN byte array values at the front of a page, one at a time.
struct Values<'a> {
    input: &'a [u8],
    /// The position of the next length prefix.
    pos: usize,
}

impl<'a> Values<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self { input, pos: 0 }
    }

    /// The position and length of the next value, which are within the input,
    /// or `None` if the input ends before the value does.
    #[inline(always)]
    fn next(&mut self) -> Option<(usize, usize)> {
        let prefix = self.input.get(self.pos..)?.first_chunk::<4>()?;
        let len = u32::from_le_bytes(*prefix) as usize;
        let start = self.pos + 4;
        if len > self.input.len() - start {
            return None;
        }
        self.pos = start + len;
        Some((start, len))
    }
}

/// Returns the number of bytes of the `n` PLAIN byte array values at the
/// front of `input`, to skip them.
pub fn skip(input: &[u8], n: usize) -> Result<usize> {
    let mut values = Values::new(input);
    for _ in 0..n {
        values.next().ok_or_else(|| eof(n, input.len()))?;
    }
    Ok(values.pos)
}

/// An error for invalid UTF-8.
pub(crate) fn invalid_utf8() -> ParquetError {
    ParquetError::General("invalid UTF-8 in a byte array value".to_string())
}

/// Whether `b` is valid UTF-8, with an ASCII fast path.
#[inline]
pub(crate) fn is_utf8(b: &[u8]) -> bool {
    b.is_ascii() || std::str::from_utf8(b).is_ok()
}

/// Appends the next of the `n` PLAIN byte array values at the front of
/// `input` to an Arrow offsets buffer and values buffer (`Binary`, `Utf8`,
/// and their `Large` forms), as many as fit: at most `max_bytes` bytes of
/// values in all, and offsets that fit `O`. Returns the number of values
/// taken, fewer than `n` only if the next one does not fit, and the bytes of
/// `input` they took. With `utf8`, returns an error unless every value taken
/// is valid UTF-8.
///
/// `offsets` ends with `values.len()`, or is empty, and then gets that
/// offset first.
pub fn decode_offsets<O: OffsetSizeTrait>(
    input: &[u8],
    n: usize,
    utf8: bool,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<Taken> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2
        return unsafe { decode_offsets_avx2(input, n, utf8, max_bytes, offsets, values) };
    }
    decode_offsets_with(input, n, utf8, max_bytes, offsets, values)
}

/// [`decode_offsets_with`] compiled for AVX2, whose 32-byte moves copy a
/// value of more than 16 bytes in half the moves of SSE2.
///
/// # Safety
///
/// The CPU has AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_offsets_avx2<O: OffsetSizeTrait>(
    input: &[u8],
    n: usize,
    utf8: bool,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<Taken> {
    decode_offsets_with(input, n, utf8, max_bytes, offsets, values)
}

/// [`decode_offsets`], for any target features.
#[inline(always)]
fn decode_offsets_with<O: OffsetSizeTrait>(
    input: &[u8],
    n: usize,
    utf8: bool,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<Taken> {
    let mut out = ByteOut::new(offsets, values, n.min(input.len() / 4), max_bytes)?;
    let mut page = Values::new(input);
    // The position of the value that does not fit, if one does not
    let mut stop = None;
    let mut left = n;
    'values: while left > 0 {
        // A block of values of one length at a fixed stride, if the next
        // are, else a block one at a time
        if left >= EQUAL_BLOCK
            && let Some(w) = equal_lengths(input, page.pos, EQUAL_BLOCK, MAX_STRIDED)
            && out.push_strided(&input[page.pos + 4..], EQUAL_BLOCK, w, w + 4)
        {
            page.pos += EQUAL_BLOCK * (w + 4);
            left -= EQUAL_BLOCK;
            continue;
        }
        let k = left.min(EQUAL_BLOCK);
        for _ in 0..k {
            let (start, len) = page.next().ok_or_else(|| eof(n, input.len()))?;
            if !out.push(&input[start..], len)? {
                stop = Some(start - 4);
                break 'values;
            }
        }
        left -= k;
    }
    let bytes = stop.unwrap_or(page.pos);

    // The copies read every byte of the values: no pass of its own for ASCII
    if utf8 && !out.surely_ascii() {
        let (base, data, starts) = out.appended();
        if !data.is_ascii() && (!utf8::validate(data) || !starts_at_boundaries(data, base, starts))
        {
            return Err(invalid_utf8());
        }
    }

    let values = out.finish();
    Ok(Taken { values, bytes })
}

/// The values [`decode_offsets`] and [`decode_views`] try to take at a
/// fixed stride at once.
const EQUAL_BLOCK: usize = 32;

/// The longest values [`decode_offsets`] takes at a fixed stride: the check
/// of a block of longer ones, which reads ahead of the copies, cost more
/// than it saved when measured.
const MAX_STRIDED: usize = 40;

/// The length of each of the `k` PLAIN byte array values from `pos` of
/// `input`, if they all have the same, of at most `max` bytes, and are in
/// `input`.
#[inline(always)]
fn equal_lengths(input: &[u8], pos: usize, k: usize, max: usize) -> Option<usize> {
    let prefix = |at: usize| {
        input
            .get(at..)
            .and_then(|b| b.first_chunk::<4>())
            .map(|p| u32::from_le_bytes(*p) as usize)
    };
    let w = prefix(pos).filter(|&w| w <= max)?;
    let stride = w.checked_add(4)?;
    let end = stride.checked_mul(k).and_then(|b| b.checked_add(pos))?;
    if end > input.len() {
        return None;
    }
    // Within `input`, as `end` is
    (1..k)
        .all(|j| prefix(pos + j * stride) == Some(w))
        .then_some(w)
}

/// Whether every value of `data`, the values from offset `base`, starts at a
/// character boundary, given the offsets of the value starts.
#[inline(never)]
pub(crate) fn starts_at_boundaries<O: OffsetSizeTrait>(
    data: &[u8],
    base: usize,
    starts: &[O],
) -> bool {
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
    match input.get(pos..).and_then(|b| b.first_chunk::<16>()) {
        // The prefix and value in place are the view, masked past the value
        Some(block) => {
            let v = u128::from_le_bytes(*block);
            v & (u128::MAX >> (128 - 8 * (4 + len)))
        }
        None => {
            let mut block = [0u8; 16];
            let value = input.get(pos..pos + 4 + len).unwrap_or_default();
            block[..value.len()].copy_from_slice(value);
            u128::from_le_bytes(block)
        }
    }
}

/// The 16-byte Arrow view of a value of more than 12 bytes, `value`, at
/// offset `at` of buffer `buffer`.
#[inline(always)]
pub(crate) fn long_view(value: &[u8], buffer: u32, at: u32) -> u128 {
    let head = value.first_chunk::<4>().copied().unwrap_or_default();
    (value.len() as u32 as u128)
        | ((u32::from_le_bytes(head) as u128) << 32)
        | ((buffer as u128) << 64)
        | ((at as u128) << 96)
}

/// The Arrow view (`BinaryView`, `Utf8View`) of `value`: inline if it has
/// at most 12 bytes, else pointing at offset `at` of buffer `buffer`, where
/// the caller keeps its bytes. A value of more than `u32::MAX` bytes has no
/// view: the caller checks the length.
pub fn view_of(value: &[u8], buffer: u32, at: u32) -> u128 {
    match value.len() {
        0..=12 => {
            let mut b = [0u8; 16];
            b[..4].copy_from_slice(&(value.len() as u32).to_le_bytes());
            b[4..4 + value.len()].copy_from_slice(value);
            u128::from_le_bytes(b)
        }
        _ => long_view(value, buffer, at),
    }
}

/// Calls `f` with each of the next PLAIN byte array values at the front of
/// `input`, `n` of them or fewer, and the position of its bytes in `input`,
/// until `f` returns `false`. Returns the number of values `f` took and the
/// bytes of `input` they took, length prefixes included; an error if the
/// input ends before the values `f` takes.
pub fn each(
    input: &[u8],
    n: usize,
    mut f: impl FnMut(usize, &[u8]) -> Result<bool>,
) -> Result<Taken> {
    let mut page = Values::new(input);
    let mut taken = Taken {
        values: 0,
        bytes: 0,
    };
    while taken.values < n {
        let (start, len) = page.next().ok_or_else(|| eof(n, input.len()))?;
        if !f(start, &input[start..start + len])? {
            break;
        }
        taken = Taken {
            values: taken.values + 1,
            bytes: page.pos,
        };
    }
    Ok(taken)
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
    decode_views_long(input, n, utf8, buffer, base, views).map(|(bytes, _)| bytes)
}

/// [`decode_views`], which also returns whether a value of more than 12
/// bytes was among the values, that is whether a view points into `buffer`.
pub fn decode_views_long(
    input: &[u8],
    n: usize,
    utf8: bool,
    buffer: u32,
    base: usize,
    views: &mut Vec<u128>,
) -> Result<(usize, bool)> {
    if n > input.len() / 4 {
        return Err(eof(n, input.len()));
    }
    reserve(views, n)?;
    let dst = &mut views.spare_capacity_mut()[..n];
    let mut page = Values::new(input);
    let mut run = 0;
    let mut long = false;
    // Blocks of short values of one length first, then the rest one at a
    // time
    let (k, pos) = inline_blocks(input, page.pos, dst);
    page.pos = pos;
    for d in &mut dst[k..] {
        let pos = page.pos;
        let (start, len) = page.next().ok_or_else(|| eof(n, input.len()))?;
        long |= len > 12;
        let view = if len <= 12 {
            inline_view(input, pos, len)
        } else {
            let at = base
                .checked_add(start)
                .and_then(|a| u32::try_from(a).ok())
                .ok_or_else(|| {
                    ParquetError::General(format!(
                        "byte array value at {base} + {start} past the u32 offsets of views"
                    ))
                })?;
            long_view(&input[start..start + len], buffer, at)
        };
        d.write(view);
        if utf8 && (len as u32) & 0x8080_8080 != 0 {
            if !utf8::validate_run(&input[run..pos]) {
                return Err(invalid_utf8());
            }
            run = start;
        }
    }
    if utf8 && !utf8::validate_run(&input[run..page.pos]) {
        return Err(invalid_utf8());
    }
    // SAFETY: the loop initialized `n` views after the length
    unsafe { views.set_len(views.len() + n) };
    Ok((page.pos, long))
}

/// Writes the inline views of the values from `pos` of `input` to `dst`,
/// blocks of [`EQUAL_BLOCK`] values of one length of at most 12 bytes at a
/// fixed stride (whose prefixes are ASCII, for UTF-8) as long as the next
/// are. Returns the number of views written and the position after them.
///
/// Kept out of the loop of [`decode_views_long`], which was slower for
/// values of more than 12 bytes with the blocks inlined into it.
#[inline(never)]
fn inline_blocks(input: &[u8], mut pos: usize, dst: &mut [MaybeUninit<u128>]) -> (usize, usize) {
    let mut k = 0;
    while dst.len() - k >= EQUAL_BLOCK
        && let Some(w) = equal_lengths(input, pos, EQUAL_BLOCK, 12)
        && pos + EQUAL_BLOCK * (w + 4) + 12 <= input.len()
    {
        let (stride, mask) = (w + 4, u128::MAX >> (128 - 8 * (4 + w)));
        let block = &input[pos..pos + EQUAL_BLOCK * stride + 12];
        for (j, d) in dst[k..k + EQUAL_BLOCK].iter_mut().enumerate() {
            // Within `block`: `31 * stride + 16 <= 32 * stride + 12`
            let at = j * stride;
            let v = block[at..at + 16]
                .first_chunk::<16>()
                .map_or(0, |b| u128::from_le_bytes(*b));
            d.write(v & mask);
        }
        pos += EQUAL_BLOCK * stride;
        k += EQUAL_BLOCK;
    }
    (k, pos)
}

/// Appends the `n` PLAIN `BYTE_ARRAY` decimals at the front of `input`,
/// big-endian two's complement of any length, to `out` as `T`, and returns
/// the number of bytes consumed.
///
/// An empty value is zero, as in the arrow-rs reader. A value longer than `T`
/// is accepted when its extra leading bytes only repeat the sign, and is an
/// error otherwise, and so is a value longer than
/// [`super::decode::MAX_DECIMAL_LEN`] bytes.
pub fn decode_decimals<T: DecimalNative>(
    input: &[u8],
    n: usize,
    out: &mut Vec<T>,
) -> Result<usize> {
    if n > input.len() / 4 {
        return Err(eof(n, input.len()));
    }
    reserve(out, n)?;
    let dst = &mut out.spare_capacity_mut()[..n];
    let mut page = Values::new(input);
    for d in dst.iter_mut() {
        let (start, len) = page.next().ok_or_else(|| eof(n, input.len()))?;
        let v =
            decimal_from_be(&input[start..start + len]).ok_or_else(|| decimal_error::<T>(len))?;
        d.write(v);
    }
    // SAFETY: the loop initialized `n` values after the length
    unsafe { out.set_len(out.len() + n) };
    Ok(page.pos)
}

#[cfg(test)]
mod tests {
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
                    if utf8 {
                        let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
                        StringArray::try_new(offsets, Buffer::from_vec(bytes), None).unwrap();
                    }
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
                            if utf8 {
                                let data = Buffer::from(buffer.clone());
                                let buffers = vec![data.clone(), data.clone(), data.clone(), data];
                                let views = ScalarBuffer::from(views[1..].to_vec());
                                StringViewArray::try_new(views, buffers, None).unwrap();
                            }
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

    /// Runs of values of one length, which [`decode_offsets`] takes a block
    /// at a time: of every short length and a few long ones, valid or not,
    /// broken by a value of another length, and stopped by a limit.
    #[test]
    fn equal_length_blocks() {
        let mut rng = StdRng::seed_from_u64(11);
        // Under Miri the lengths around powers of two, of inline views (12) and
        // of strided copies (40)
        let short = or_miri(
            (0..=40).collect(),
            [lengths(0..=40), vec![12, 13, 39]].concat(),
        );
        for w in short.into_iter().chain([64, 67, 96, 129, 300]) {
            for _ in 0..or_miri(6, 1) {
                // Under Miri three blocks or nearly for the lengths that are
                // strided: a call strides a block once the values have grown
                // for one, and reads past it
                let miri = if w <= MAX_STRIDED { 100..108 } else { 32..36 };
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
                // SAFETY: the CPU has AVX2, checked above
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
                let t =
                    decode_offsets(input, n - got, false, limit, &mut offsets, &mut bytes).unwrap();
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
            assert!(
                decode_offsets(&page, 1, false, usize::MAX, &mut offsets, &mut values).is_err()
            );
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
            let mut decimals: Vec<i256> = Vec::new();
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
                    let mut wide: Vec<i256> = Vec::new();
                    decode_decimals(&page, 1, &mut wide).unwrap();
                    assert_eq!(wide, [i256::from_i128(*w)]);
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
        let values: Vec<Vec<u8>> =
            vec![vec![], vec![0x80], vec![0xff; 9], vec![0, 0, 0, 0, 0, 0x7f]];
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
}
