//! Safe Snappy raw-block decompression driver and exact tail decoder built on
//! [`MatchWindow`] and the sealed wild-copy fast loop in [`fast`].

#[cfg(any(test, feature = "test-utils"))]
use std::mem::MaybeUninit;

use super::MatchCopyError;
use super::isa::SimdToken;
use super::window::{Dst, MatchCursor, MatchWindow};

mod fast;
#[cfg(test)]
#[expect(
    unsafe_code,
    reason = "snappy unit tests exercise raw fast-loop and Dst invariants"
)]
mod tests;

/// Reads the preamble of a raw Snappy block, the uncompressed length as a
/// varint, returning it and the bytes it takes.
///
/// As `snap` reads it: at most 5 bytes, a value of at most `u32::MAX`, and
/// a varint that is longer than it needs to be is accepted.
fn read_preamble(input: &[u8]) -> Result<(usize, usize), String> {
    let mut len = 0u64;
    for (i, &byte) in input.iter().take(5).enumerate() {
        len |= u64::from(byte & 0x7F) << (7 * i);
        if byte < 0x80 {
            if len > u64::from(u32::MAX) {
                return Err(format!("the preamble claims {len} bytes"));
            }
            return Ok((len as usize, i + 1));
        }
    }

    Err("the preamble is not a varint of at most 5 bytes".to_string())
}

/// Validates that the Snappy preamble records `expected` uncompressed bytes
/// and returns the byte length of the preamble.
pub(super) fn check_len(input: &[u8], expected: usize) -> Result<usize, String> {
    let (len, preamble) = read_preamble(input)?;
    if len != expected {
        return Err(format!("the stream holds {len} bytes"));
    }

    Ok(preamble)
}

/// Default deferred-move setting for Snappy decompression.
///
/// `aarch64` provides 31 general-purpose registers so deferring the `move64`
/// store overlaps address computation without spilling; `x86_64` has only 15
/// usable general-purpose registers, where `DEFER = false` keeps the unrolled
/// AVX2 fast loop free of register spills and avoids flushing before short
/// overlapping copies.
const DEFAULT_DEFER: bool = cfg!(target_arch = "aarch64");

/// Decompresses the raw Snappy block `input` into all of `dst`, whose
/// length its preamble must record.
pub(super) fn decompress_dst(input: &[u8], dst: &mut Dst<'_>) -> Result<(), String> {
    let len = dst.len();
    let preamble = check_len(input, len)?;

    dst.with_match_window(|win| {
        let mut r = 0;
        fill_with::<2, DEFAULT_DEFER>(&input[preamble..], &mut r, win, len)
    })
}

/// Decompresses the raw Snappy block `input` into all of `dst`.
#[cfg(test)]
pub(super) fn decompress(input: &[u8], dst: &mut [MaybeUninit<u8>]) -> Result<(), String> {
    decompress_with::<2, DEFAULT_DEFER>(input, dst)
}

/// Decompresses a raw Snappy block with a choice of fast-loop parameters:
/// `UNROLL` elements per bounds check, and whether each element's move is
/// deferred to the next element.
#[cfg(any(test, feature = "test-utils"))]
pub(super) fn decompress_with<const UNROLL: usize, const DEFER: bool>(
    input: &[u8],
    dst: &mut [MaybeUninit<u8>],
) -> Result<(), String> {
    let len = dst.len();
    let preamble = check_len(input, len)?;

    let mut dst = Dst::uninit(dst);
    dst.with_match_window(|win| {
        let mut r = 0;
        fill_with::<UNROLL, DEFER>(&input[preamble..], &mut r, win, len)
    })
}

/// Resumably decodes raw Snappy tokens from `src` (already past the preamble)
/// into `win` until at least `target` bytes are written (`win.written() >= target`)
/// or `src` is exhausted.
pub(super) fn fill(
    src: &[u8],
    r: &mut usize,
    win: &mut MatchWindow<'_>,
    target: usize,
) -> Result<(), String> {
    fill_with::<2, DEFAULT_DEFER>(src, r, win, target)
}

#[inline(always)]
fn fill_with<const UNROLL: usize, const DEFER: bool>(
    src: &[u8],
    r: &mut usize,
    win: &mut MatchWindow<'_>,
    target: usize,
) -> Result<(), String> {
    const { assert!(UNROLL > 0) };
    let dst_len = win.len();
    let target = target.min(dst_len);
    let simd = SimdToken::detect();
    while win.written() < target && *r < src.len() {
        if let Some(next_r) = fast::run_fast_loop::<UNROLL, DEFER>(simd, src, *r, win, target) {
            *r = next_r;
            if win.written() >= target {
                break;
            }
        }
        if *r < src.len() {
            *r = win.step(|sub| slow_tag(src, *r, sub))?;
        }
    }

    if *r == src.len() && win.written() != dst_len {
        return Err(format!("decompresses to {} bytes", win.written()));
    }
    if win.written() == dst_len && *r < src.len() {
        return Err("trailing bytes past the end of the block".to_string());
    }
    Ok(())
}

/// Decodes the element at the tag at `r` into `win`, writing exactly its bytes,
/// and returns the next input tag offset and updated window cursor.
#[cold]
#[inline(never)]
fn slow_tag<'w>(
    src: &[u8],
    r: usize,
    mut win: MatchWindow<'w>,
) -> Result<(usize, MatchCursor<'w>), String> {
    let tag = src[r];
    let mut r = r + 1;
    let c = usize::from(tag >> 2);
    let room = win.remaining();

    if tag & 3 == 0 {
        let len = if c < 60 {
            c as u64 + 1
        } else {
            let n = c - 59;
            let Some(bytes) = src.get(r..r + n) else {
                return Err(format!("a literal length of {n} bytes past the end"));
            };
            r += n;
            bytes
                .iter()
                .rev()
                .fold(0u64, |len, &b| (len << 8) | u64::from(b))
                + 1
        };

        if len > (src.len() - r) as u64 || len > room as u64 {
            return Err(format!("a literal of {len} bytes past the end"));
        }

        let len = len as usize;
        let ok = win.write_literal(&src[r..r + len]);
        debug_assert!(ok);
        return Ok((r + len, win.into_cursor()));
    }

    let (len, offset, n) = match tag & 3 {
        1 => (
            4 + (c & 7),
            src.get(r)
                .map(|&b| (usize::from(tag >> 5) << 8) | usize::from(b)),
            1,
        ),
        2 => (
            c + 1,
            src.get(r..r + 2)
                .map(|b| usize::from(u16::from_le_bytes([b[0], b[1]]))),
            2,
        ),
        _ => (
            c + 1,
            src.get(r..r + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize),
            4,
        ),
    };
    let Some(offset) = offset else {
        return Err("a copy offset past the end".to_string());
    };
    r += n;

    match win.copy_match(offset, len) {
        Ok(()) => Ok((r, win.into_cursor())),
        Err(MatchCopyError::InvalidOffset) => Err(format!(
            "a copy from {offset} bytes back at byte {}",
            win.written()
        )),
        Err(MatchCopyError::OutputOverflow) => Err(format!("a copy of {len} bytes past the end")),
    }
}
