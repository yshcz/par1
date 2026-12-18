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
//!   128 or more (of a value of at least 128 bytes) is masked out as ASCII
//!   ([`utf8::validate_masked_u32`]), so that a run is validated in one pass
//!   per `UTF8_CHUNK` values rather than one per such value, which a URL
//!   column has every few values.

use par1_format::errors::{ParquetError, Result};
use par1_ir::Offset;

use super::decode::{DecimalNative, decimal_error, decimal_from_be};
use crate::buffers::{ByteOut, InitCursor, try_extend_with};
use crate::utf8;

#[cfg(test)]
mod tests;

/// The values a call decoded, and the bytes of the input they took.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Taken {
    /// Number of values decoded.
    pub values: usize,
    /// The bytes of the input, length prefixes included.
    pub bytes: usize,
}

/// Summary of decoding all complete PLAIN byte-array views available in an
/// input buffer prefix via [`decode_views_available`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvailableViews {
    /// Number of complete values decoded.
    pub values: usize,
    /// Input bytes consumed (length prefixes included).
    pub bytes: usize,
    /// Whether any decoded value exceeded 12 bytes (referencing the page buffer).
    pub any_long: bool,
    /// Bytes needed starting at `bytes` to complete the next value (`4`, `4 + len`,
    /// or `usize::MAX` on overflow), or `0` if all requested values were decoded.
    pub next_needed: usize,
}

fn eof(n: usize, len: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!("{n} PLAIN byte array values in {len} bytes"))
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
    ParquetError::general("invalid UTF-8 in a byte array value")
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
    if crate::dispatch::has_avx2_popcnt() {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] `has_avx2()` confirmed AVX2 support.
        return unsafe { decode_offsets_avx2(input, n, utf8, max_bytes, offsets, values) };
    }
    decode_offsets_with(input, n, utf8, max_bytes, offsets, values)
}

/// [`decode_offsets_with`] compiled for AVX2, whose 32-byte moves copy a
/// value of more than 16 bytes in half the moves of SSE2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn decode_offsets_avx2<O: Offset>(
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
            let Some((start, len)) = page.next() else {
                if utf8 && !out.surely_ascii() {
                    let (base, data, starts) = out.appended();
                    if !data.is_ascii()
                        && (!utf8::validate(data) || !starts_at_boundaries(data, base, starts))
                    {
                        return Err(invalid_utf8());
                    }
                }
                return Err(eof(n, input.len()));
            };
            match out.push(&input[start..], len) {
                Ok(true) => {}
                Ok(false) => {
                    stop = Some(start - 4);
                    break 'values;
                }
                Err(err) => {
                    if utf8 {
                        if !out.surely_ascii() {
                            let (base, data, starts) = out.appended();
                            if !data.is_ascii()
                                && (!utf8::validate(data)
                                    || !starts_at_boundaries(data, base, starts))
                            {
                                return Err(invalid_utf8());
                            }
                        }
                        if !utf8::validate_run(&input[start..start + len]) {
                            return Err(invalid_utf8());
                        }
                    }
                    return Err(err);
                }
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

/// The 16-byte inline view of a value of at most 12 bytes, whose 4-byte
/// little-endian length prefix starts at `pos` of `input`.
#[inline(always)]
pub fn inline_view(input: &[u8], pos: usize, len: usize) -> u128 {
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
pub fn long_view(value: &[u8], buffer: u32, at: u32) -> u128 {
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

/// On a truncated PLAIN `BYTE_ARRAY` page (`n > input.len() / 4`), validates
/// UTF-8 of all complete values before the truncation point so an earlier
/// invalid UTF-8 value takes precedence over `EOF` without reserving `n` slots.
#[cold]
#[inline(never)]
pub fn check_truncated_plain_utf8(input: &[u8], n: usize) -> Result<()> {
    let mut cur = 0usize;
    for _ in 0..n {
        let Some(hdr) = input.get(cur..cur + 4) else {
            break;
        };
        let len = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        let start = cur + 4;
        let Some(end) = start.checked_add(len).filter(|&e| e <= input.len()) else {
            break;
        };
        if !utf8::validate_run(&input[start..end]) {
            return Err(invalid_utf8());
        }
        cur = end;
    }
    Ok(())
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
        if utf8 {
            check_truncated_plain_utf8(input, n)?;
        }
        return Err(eof(n, input.len()));
    }
    try_extend_with(views, n, |cursor| {
        let mut page = Values::new(input);
        let mut long = false;
        let base_u32 = base
            .checked_add(input.len())
            .and_then(|e| u32::try_from(e).ok())
            .map(|_| base as u32);
        // Blocks of short values of one length first, then fixed-stride long
        // blocks (13..=64 bytes), then the rest one at a time
        let (pos, inline_ascii) = inline_blocks(input, page.pos, cursor);
        page.pos = pos;
        let mut prefix_all_ascii = inline_ascii;
        if let Some(b32) = base_u32
            && cursor.remaining_len() >= EQUAL_BLOCK
        {
            let before = cursor.len();
            let (pos_long, long_ascii) = if utf8 {
                long_blocks::<true>(input, page.pos, buffer, b32, cursor)
            } else {
                long_blocks::<false>(input, page.pos, buffer, b32, cursor)
            };
            if cursor.len() > before {
                page.pos = pos_long;
                long = true;
                prefix_all_ascii &= long_ascii;
            }
        }
        let rem = cursor.remaining_len();
        if !utf8 {
            if let Some(b32) = base_u32 {
                cursor.try_fill::<ParquetError>(rem, || {
                    let pos = page.pos;
                    let (start, len) = page.next().ok_or_else(|| eof(n, input.len()))?;
                    long |= len > 12;
                    Ok(view_from_plain_u32(input, pos, start, len, buffer, b32))
                })?;
            } else {
                cursor.try_fill::<ParquetError>(rem, || {
                    let (view, len) = next_view(&mut page, input, n, buffer, base)?;
                    long |= len > 12;
                    Ok(view)
                })?;
            }
        } else {
            if page.pos > 0 && !prefix_all_ascii && !utf8::validate_run(&input[..page.pos]) {
                return Err(invalid_utf8());
            }
            // The values from `run` on, up to `UTF8_CHUNK` at a time, are
            // validated in one pass, masking out length prefixes that have a byte
            // of 128 or more: sorted offsets from `run`. When every value in a
            // chunk is inline (`len <= 12`) and pure ASCII, the OR of the views
            // already proves UTF-8 without a second scan.
            let mut masked_prefixes = [0usize; UTF8_CHUNK];
            let mut run = page.pos;
            if let Some(b32) = base_u32 {
                while cursor.remaining_len() > 0 {
                    let chunk_len = cursor.remaining_len().min(UTF8_CHUNK);
                    let mut nm = 0;
                    let mut chunk_has_long = false;
                    let mut ascii_or = 0u128;
                    cursor.try_fill(chunk_len, || {
                        let pos = page.pos;
                        let Some((start, len)) = page.next() else {
                            if (chunk_has_long || (ascii_or & HIGH_BITS_U128) != 0)
                                && !utf8::validate_masked_u32(
                                    &input[run..pos],
                                    &masked_prefixes[..nm],
                                )
                            {
                                return Err(invalid_utf8());
                            }
                            return Err(eof(n, input.len()));
                        };
                        let view = if len <= 12 {
                            let v = inline_view(input, pos, len);
                            ascii_or |= v;
                            v
                        } else {
                            long = true;
                            chunk_has_long = true;
                            masked_prefixes[nm] = pos - run;
                            nm += usize::from((len as u32) & 0x8080_8080 != 0);
                            long_view_from_plain(input, pos, buffer, b32 + start as u32)
                        };
                        Ok(view)
                    })?;
                    if (chunk_has_long || (ascii_or & HIGH_BITS_U128) != 0)
                        && !utf8::validate_masked_u32(&input[run..page.pos], &masked_prefixes[..nm])
                    {
                        return Err(invalid_utf8());
                    }
                    run = page.pos;
                }
            } else {
                while cursor.remaining_len() > 0 {
                    let chunk_len = cursor.remaining_len().min(UTF8_CHUNK);
                    let mut nm = 0;
                    let mut chunk_has_long = false;
                    let mut ascii_or = 0u128;
                    cursor.try_fill(chunk_len, || {
                        let pos = page.pos;
                        let (view, len) = match next_view(&mut page, input, n, buffer, base) {
                            Ok(v) => v,
                            // An invalid value before cannot hide behind a later
                            // framing error
                            Err(e) => {
                                let prev_needs_check =
                                    chunk_has_long || (ascii_or & HIGH_BITS_U128) != 0;
                                if (prev_needs_check
                                    && !utf8::validate_masked_u32(
                                        &input[run..pos],
                                        &masked_prefixes[..nm],
                                    ))
                                    || (page.pos > pos
                                        && !utf8::validate_run(&input[pos + 4..page.pos]))
                                {
                                    return Err(invalid_utf8());
                                }
                                return Err(e);
                            }
                        };
                        if len <= 12 {
                            ascii_or |= view;
                        } else {
                            long = true;
                            chunk_has_long = true;
                            masked_prefixes[nm] = pos - run;
                            nm += usize::from((len as u32) & 0x8080_8080 != 0);
                        }
                        Ok(view)
                    })?;
                    if (chunk_has_long || (ascii_or & HIGH_BITS_U128) != 0)
                        && !utf8::validate_masked_u32(&input[run..page.pos], &masked_prefixes[..nm])
                    {
                        return Err(invalid_utf8());
                    }
                    run = page.pos;
                }
            }
        }
        Ok((page.pos, long))
    })
}

/// Decodes as many complete PLAIN byte-array values as fit in `input`, up to
/// `max_values`, appending their views to `views` and returning an
/// [`AvailableViews`] summary.
///
/// `input` starts at offset `base` of data buffer `buffer`. On any error
/// (`invalid_utf8` or `u32` view offset overflow), `views` is left unchanged.
pub fn decode_views_available(
    input: &[u8],
    max_values: usize,
    utf8: bool,
    buffer: u32,
    base: usize,
    views: &mut Vec<u128>,
) -> Result<AvailableViews> {
    if max_values == 0 {
        return Ok(AvailableViews {
            values: 0,
            bytes: 0,
            any_long: false,
            next_needed: 0,
        });
    }
    let cap = max_values.min(input.len() / 4);
    if cap == 0 {
        return Ok(AvailableViews {
            values: 0,
            bytes: 0,
            any_long: false,
            next_needed: 4,
        });
    }
    try_extend_with(views, cap, |cursor| {
        let base_u32 = base
            .checked_add(input.len())
            .and_then(|e| u32::try_from(e).ok())
            .map(|_| base as u32);
        let (mut pos, inline_ascii) = inline_blocks(input, 0, cursor);
        let mut prefix_all_ascii = inline_ascii;
        let mut long = false;
        if let Some(b32) = base_u32
            && cursor.remaining_len() >= EQUAL_BLOCK
        {
            let before = cursor.len();
            let (pos_long, long_ascii) = if utf8 {
                long_blocks::<true>(input, pos, buffer, b32, cursor)
            } else {
                long_blocks::<false>(input, pos, buffer, b32, cursor)
            };
            if cursor.len() > before {
                pos = pos_long;
                long = true;
                prefix_all_ascii &= long_ascii;
            }
        }
        let mut next_needed = 0usize;

        if !utf8 {
            let rem = cursor.remaining_len();
            cursor.try_fill_some::<ParquetError>(rem, || {
                let Some(prefix) = input.get(pos..).and_then(<[u8]>::first_chunk::<4>) else {
                    next_needed = 4;
                    return Ok(None);
                };
                let len = u32::from_le_bytes(*prefix) as usize;
                let start = pos + 4;
                let Some(end) = start.checked_add(len) else {
                    next_needed = usize::MAX;
                    return Ok(None);
                };
                if end > input.len() {
                    next_needed = 4usize.saturating_add(len);
                    return Ok(None);
                }
                let view = match base_u32 {
                    Some(b32) => view_from_plain_u32(input, pos, start, len, buffer, b32),
                    None => view_from_plain(input, pos, start, len, buffer, base)?,
                };
                long |= len > 12;
                pos = end;
                Ok(Some(view))
            })?;
        } else {
            if pos > 0 && !prefix_all_ascii && !utf8::validate_run(&input[..pos]) {
                return Err(invalid_utf8());
            }
            let mut masked_prefixes = [0usize; UTF8_CHUNK];
            let mut run = pos;
            while cursor.remaining_len() > 0 {
                let chunk_len = cursor.remaining_len().min(UTF8_CHUNK);
                let mut nm = 0usize;
                let mut chunk_has_long = false;
                let mut ascii_or = 0u128;
                let full = cursor.try_fill_some(chunk_len, || {
                    let Some(prefix) = input.get(pos..).and_then(<[u8]>::first_chunk::<4>) else {
                        next_needed = 4;
                        if (chunk_has_long || (ascii_or & HIGH_BITS_U128) != 0)
                            && !utf8::validate_masked_u32(&input[run..pos], &masked_prefixes[..nm])
                        {
                            return Err(invalid_utf8());
                        }
                        run = pos;
                        return Ok(None);
                    };
                    let len_u32 = u32::from_le_bytes(*prefix);
                    let len = len_u32 as usize;
                    let start = pos + 4;
                    let Some(end) = start.checked_add(len) else {
                        if (chunk_has_long || (ascii_or & HIGH_BITS_U128) != 0)
                            && !utf8::validate_masked_u32(&input[run..pos], &masked_prefixes[..nm])
                        {
                            return Err(invalid_utf8());
                        }
                        run = pos;
                        next_needed = usize::MAX;
                        return Ok(None);
                    };
                    if end > input.len() {
                        if (chunk_has_long || (ascii_or & HIGH_BITS_U128) != 0)
                            && !utf8::validate_masked_u32(&input[run..pos], &masked_prefixes[..nm])
                        {
                            return Err(invalid_utf8());
                        }
                        run = pos;
                        next_needed = 4usize.saturating_add(len);
                        return Ok(None);
                    }
                    let view = match base_u32 {
                        Some(b32) => view_from_plain_u32(input, pos, start, len, buffer, b32),
                        None => match view_from_plain(input, pos, start, len, buffer, base) {
                            Ok(v) => v,
                            Err(err) => {
                                let prev_needs_check =
                                    chunk_has_long || (ascii_or & HIGH_BITS_U128) != 0;
                                if (prev_needs_check
                                    && !utf8::validate_masked_u32(
                                        &input[run..pos],
                                        &masked_prefixes[..nm],
                                    ))
                                    || !utf8::validate_run(&input[start..end])
                                {
                                    return Err(invalid_utf8());
                                }
                                return Err(err);
                            }
                        },
                    };
                    if len <= 12 {
                        ascii_or |= view;
                    } else {
                        long = true;
                        chunk_has_long = true;
                        masked_prefixes[nm] = pos - run;
                        nm += usize::from(len_u32 & 0x8080_8080 != 0);
                    }
                    pos = end;
                    Ok(Some(view))
                })?;
                if !full {
                    break;
                }
                if (chunk_has_long || (ascii_or & HIGH_BITS_U128) != 0)
                    && !utf8::validate_masked_u32(&input[run..pos], &masked_prefixes[..nm])
                {
                    return Err(invalid_utf8());
                }
                run = pos;
            }
            if run < pos && !utf8::validate_run(&input[run..pos]) {
                return Err(invalid_utf8());
            }
        }

        let written = cursor.len();
        if written < max_values && next_needed == 0 {
            next_needed = 4;
        }
        Ok(AvailableViews {
            values: written,
            bytes: pos,
            any_long: long,
            next_needed,
        })
    })
}

/// Values of [`decode_views_long`] validated as UTF-8 in one pass: about
/// 24 KiB of values of 90 bytes, which stay in the L1 cache between the
/// views and the check.
const UTF8_CHUNK: usize = 256;

/// High bit of every byte in a 16-byte inline view: zero after OR-ing views
/// proves every byte of every prefix (`<= 12`) and payload is pure ASCII.
const HIGH_BITS_U128: u128 = 0x8080_8080_8080_8080_8080_8080_8080_8080;

/// Checks whether every byte in an L1-hot fixed-stride block has its high bit
/// clear, using an auto-vectorizable 32-byte OR reduction.
#[inline(always)]
fn block_is_ascii(block: &[u8]) -> bool {
    let (chunks, rest) = block.as_chunks::<32>();
    let mut acc = [0u8; 32];
    for c in chunks {
        for i in 0..32 {
            acc[i] |= c[i];
        }
    }
    let mut or = 0u8;
    for b in acc {
        or |= b;
    }
    for &b in rest {
        or |= b;
    }
    (or & 0x80) == 0
}

/// Builds a long view (`len > 12`) directly from the 8 contiguous bytes
/// `[len: u32, prefix: [u8; 4]]` starting at `input[pos..]`.
#[inline(always)]
fn long_view_from_plain(input: &[u8], pos: usize, buffer: u32, at: u32) -> u128 {
    let low = input
        .get(pos..)
        .and_then(<[u8]>::first_chunk::<8>)
        .map_or(0, |b| u64::from_le_bytes(*b));
    u128::from(low) | ((buffer as u128) << 64) | ((at as u128) << 96)
}

/// Builds a view for one already-framed PLAIN value at `input[start..start + len]`
/// whose 4-byte prefix starts at `pos`, when `base + input.len()` already fits in `u32`.
#[inline(always)]
fn view_from_plain_u32(
    input: &[u8],
    pos: usize,
    start: usize,
    len: usize,
    buffer: u32,
    base: u32,
) -> u128 {
    if len <= 12 {
        inline_view(input, pos, len)
    } else {
        long_view_from_plain(input, pos, buffer, base + start as u32)
    }
}

/// Builds a view for one already-framed PLAIN value at `input[start..start + len]`
/// whose 4-byte prefix starts at `pos`.
#[inline(always)]
fn view_from_plain(
    input: &[u8],
    pos: usize,
    start: usize,
    len: usize,
    buffer: u32,
    base: usize,
) -> Result<u128> {
    if len <= 12 {
        Ok(inline_view(input, pos, len))
    } else {
        let at = base
            .checked_add(start)
            .and_then(|a| u32::try_from(a).ok())
            .ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "byte array value at {base} + {start} past the u32 offsets of views"
                ))
            })?;
        Ok(long_view_from_plain(input, pos, buffer, at))
    }
}

/// The view of the next of `n` values of `page`, and its length.
#[inline(always)]
fn next_view(
    page: &mut Values<'_>,
    input: &[u8],
    n: usize,
    buffer: u32,
    base: usize,
) -> Result<(u128, usize)> {
    let pos = page.pos;
    let (start, len) = page.next().ok_or_else(|| eof(n, input.len()))?;
    let view = view_from_plain(input, pos, start, len, buffer, base)?;
    Ok((view, len))
}

/// Returns the shared length `w` in `13..=64` of the next `k` PLAIN values
/// starting at `pos` if all `k` fit in `input` and share the same length.
#[inline(always)]
fn equal_long_lengths(input: &[u8], pos: usize, k: usize) -> Option<usize> {
    let prefix = |at: usize| {
        input
            .get(at..)
            .and_then(|b| b.first_chunk::<4>())
            .map(|p| u32::from_le_bytes(*p) as usize)
    };
    let w = prefix(pos).filter(|&w| (13..=64).contains(&w))?;
    let stride = w + 4;
    let end = stride.checked_mul(k).and_then(|b| b.checked_add(pos))?;
    if end > input.len() {
        return None;
    }
    (1..k)
        .all(|j| prefix(pos + j * stride) == Some(w))
        .then_some(w)
}

/// Writes the inline views of the values from `pos` of `input` to `dst`,
/// blocks of [`EQUAL_BLOCK`] values of one length of at most 12 bytes at a
/// fixed stride (whose prefixes are ASCII, for UTF-8) as long as the next
/// are. Returns the number of views written, the position after them, and
/// whether every written value was pure ASCII.
///
/// Kept out of the loop of [`decode_views_long`], which was slower for
/// values of more than 12 bytes with the blocks inlined into it.
#[inline(never)]
fn inline_blocks(input: &[u8], mut pos: usize, dst: &mut InitCursor<'_, u128>) -> (usize, bool) {
    let mut ascii_or = 0u128;
    while dst.remaining_len() >= EQUAL_BLOCK
        && let Some(w) = equal_lengths(input, pos, EQUAL_BLOCK, 12)
        && pos + EQUAL_BLOCK * (w + 4) + 12 <= input.len()
    {
        let (stride, mask) = (w + 4, u128::MAX >> (128 - 8 * (4 + w)));
        let block = &input[pos..pos + EQUAL_BLOCK * stride + 12];
        dst.write_array_with::<EQUAL_BLOCK>(|j| {
            // Within `block`: `31 * stride + 16 <= 32 * stride + 12`
            let at = j * stride;
            let v = block[at..at + 16]
                .first_chunk::<16>()
                .map_or(0, |b| u128::from_le_bytes(*b));
            let view = v & mask;
            ascii_or |= view;
            view
        });
        pos += EQUAL_BLOCK * stride;
    }
    (pos, (ascii_or & HIGH_BITS_U128) == 0)
}

/// Writes long views of blocks of [`EQUAL_BLOCK`] fixed-stride values whose
/// length is in `13..=64` bytes (all prefixes ASCII, for UTF-8) when
/// `base + input.len()` fits in `u32`.
///
/// When `CHECK_ASCII` is true, checks each L1-resident block for pure ASCII
/// while building its views so purely ASCII inputs (such as UUIDs) skip a
/// second DRAM pass over the page.
#[inline(never)]
fn long_blocks<const CHECK_ASCII: bool>(
    input: &[u8],
    pos: usize,
    buffer: u32,
    base: u32,
    dst: &mut InitCursor<'_, u128>,
) -> (usize, bool) {
    #[cfg(target_arch = "x86_64")]
    if CHECK_ASCII && crate::dispatch::has_avx2_popcnt() {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] `has_avx2()` confirmed AVX2 support.
        return unsafe { long_blocks_avx2(input, pos, buffer, base, dst) };
    }
    long_blocks_inner::<CHECK_ASCII>(input, pos, buffer, base, dst)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn long_blocks_avx2(
    input: &[u8],
    pos: usize,
    buffer: u32,
    base: u32,
    dst: &mut InitCursor<'_, u128>,
) -> (usize, bool) {
    long_blocks_inner::<true>(input, pos, buffer, base, dst)
}

#[inline(always)]
fn long_blocks_inner<const CHECK_ASCII: bool>(
    input: &[u8],
    mut pos: usize,
    buffer: u32,
    base: u32,
    dst: &mut InitCursor<'_, u128>,
) -> (usize, bool) {
    let mut all_ascii = true;
    let buf_hi = (buffer as u128) << 64;
    while dst.remaining_len() >= EQUAL_BLOCK
        && let Some(w) = equal_long_lengths(input, pos, EQUAL_BLOCK)
    {
        let stride = w + 4;
        let block = &input[pos..pos + EQUAL_BLOCK * stride];
        let mut off = base + (pos as u32) + 4;
        dst.write_array_with::<EQUAL_BLOCK>(|j| {
            let at = j * stride;
            let low = block[at..at + 8]
                .first_chunk::<8>()
                .map_or(0, |b| u64::from_le_bytes(*b));
            let view = u128::from(low) | buf_hi | (u128::from(off) << 96);
            off = off.wrapping_add(stride as u32);
            view
        });
        if CHECK_ASCII && all_ascii {
            all_ascii = block_is_ascii(block);
        }
        pos += EQUAL_BLOCK * stride;
    }
    (pos, all_ascii)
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
    try_extend_with(out, n, |cursor| {
        let mut page = Values::new(input);
        cursor.try_fill(n, || {
            let (start, len) = page.next().ok_or_else(|| eof(n, input.len()))?;
            decimal_from_be(&input[start..start + len]).ok_or_else(|| decimal_error::<T>(len))
        })?;
        Ok(page.pos)
    })
}
