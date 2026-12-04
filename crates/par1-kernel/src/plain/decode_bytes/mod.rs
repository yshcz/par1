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

use par1_format::errors::{ParquetError, Result};
use par1_ir::Offset;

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
/// `input` to offsets and a values buffer, up to `max_bytes` bytes of
/// values and the largest offset `O` holds. Returns the values taken
/// (fewer than `n` if the next does not fit) and the bytes consumed.
/// With `utf8`, errors unless each value taken is valid UTF-8.
///
/// `offsets` ends with `values.len()`, or is empty, and then gets that
/// offset first.
pub fn decode_offsets<O: Offset>(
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
unsafe fn decode_offsets_avx2<O: Offset>(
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
fn decode_offsets_with<O: Offset>(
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
pub(crate) fn starts_at_boundaries<O: Offset>(data: &[u8], base: usize, starts: &[O]) -> bool {
    starts.iter().fold(true, |ok, &s| {
        // A start at the end is that of an empty value
        let b = data
            .get(s.as_usize().wrapping_sub(base))
            .copied()
            .unwrap_or(0);
        ok & ((b as i8) >= -0x40)
    })
}

/// The 16-byte inline view of a value of at most 12 bytes, whose length
/// prefix is at `pos` of `input`.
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

/// The 16-byte view of a value of more than 12 bytes, `value`, at
/// offset `at` of buffer `buffer`.
#[inline(always)]
pub(crate) fn long_view(value: &[u8], buffer: u32, at: u32) -> u128 {
    let head = value.first_chunk::<4>().copied().unwrap_or_default();
    (value.len() as u32 as u128)
        | ((u32::from_le_bytes(head) as u128) << 32)
        | ((buffer as u128) << 64)
        | ((at as u128) << 96)
}

/// The byte view of `value`: inline up to 12 bytes, otherwise pointing
/// to offset `at` of `buffer`, where the caller keeps the bytes. The
/// caller checks that the length fits in `u32`.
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

/// Appends byte views of the first `n` PLAIN byte array values in
/// `input` to `views` and returns the bytes consumed. With `utf8`,
/// errors unless every value is valid UTF-8.
///
/// `input` starts at offset `base` of the data buffer `buffer`. Views
/// refer to values longer than 12 bytes there. Returns an error if one
/// starts past `u32::MAX`.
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
mod tests;
