//! Parquet `LZ4_RAW` and deprecated `LZ4` page decompression.
//!
//! Safe sequence parsing, exact boundary fallback, and streaming/one-shot
//! drivers built on [`MatchWindow`] and the sealed wild-copy fast loop in
//! [`fast`].

mod fast;
mod framing;

use super::MatchCopyError;
use super::isa::SimdToken;
use super::window::{Dst, MatchCursor, MatchWindow};
pub(super) use framing::{check_len, decompress_deprecated};
#[cfg(test)]
pub(super) use framing::{lz4_block_len, xxh32};

/// Reads the length-extension bytes following a nibble of `15` in an LZ4
/// sequence token, adding them to `base`.
#[inline(always)]
fn read_ext(src: &[u8], r: &mut usize, mut base: usize) -> Result<usize, String> {
    loop {
        let &byte = src
            .get(*r)
            .ok_or_else(|| "truncated LZ4 length extension".to_string())?;
        *r += 1;
        base = base
            .checked_add(usize::from(byte))
            .ok_or_else(|| "LZ4 length overflow".to_string())?;
        if byte != 0xFF {
            return Ok(base);
        }
    }
}

/// One-shot `LZ4_RAW` block decompression directly into `dst`, eliminating
/// output zero-fill by sharing the resumable engine through [`MatchWindow`].
pub(super) fn decompress_raw_dst(input: &[u8], dst: &mut Dst<'_>) -> Result<(), String> {
    let total = dst.len();
    dst.with_match_window(|win| {
        let mut r = 0;
        fill_raw(input, &mut r, win, total)?;
        if r != input.len() || win.written() != total {
            return Err(format!("decompresses to {} bytes", win.written()));
        }
        Ok(())
    })
}

/// Decodes exactly one LZ4 sequence into `win` with exact bounds checks and
/// error reporting (used at block boundaries, early low-offset matches, and
/// errors).
#[cold]
#[inline(never)]
fn slow_sequence<'w>(
    src: &[u8],
    mut r: usize,
    mut win: MatchWindow<'w>,
) -> Result<(usize, MatchCursor<'w>), String> {
    let total = win.len();
    let token = src[r];
    r += 1;

    let mut lit_len = usize::from(token >> 4);
    if lit_len == 15 {
        lit_len = read_ext(src, &mut r, lit_len)?;
    }

    let lit_end_r = r
        .checked_add(lit_len)
        .filter(|&e| e <= src.len())
        .ok_or_else(|| format!("a literal of {lit_len} bytes past the end"))?;
    if lit_len > win.remaining() {
        return Err(format!("a literal of {lit_len} bytes past the output"));
    }
    if lit_len > 0 {
        let ok = win.write_literal(&src[r..lit_end_r]);
        debug_assert!(ok);
        r = lit_end_r;
    }

    // The last sequence of an LZ4 block has literals only.
    if r == src.len() {
        if win.written() != total {
            return Err(format!("decompresses to {} bytes", win.written()));
        }
        return Ok((r, win.into_cursor()));
    }

    let off_bytes = src
        .get(r..r + 2)
        .ok_or_else(|| "truncated LZ4 match offset".to_string())?;
    r += 2;
    let offset = usize::from(u16::from_le_bytes([off_bytes[0], off_bytes[1]]));
    if offset == 0 || offset > win.written() {
        return Err(format!(
            "a copy from {offset} bytes back at byte {}",
            win.written()
        ));
    }

    let mut match_len = usize::from(token & 0xF) + 4;
    if token & 0xF == 0xF {
        match_len = read_ext(src, &mut r, match_len)?;
    }
    if r == src.len() {
        return Err("the block ends with a match".to_string());
    }

    match win.copy_match(offset, match_len) {
        Ok(()) => Ok((r, win.into_cursor())),
        Err(MatchCopyError::InvalidOffset) => Err(format!(
            "a copy from {offset} bytes back at byte {}",
            win.written()
        )),
        Err(MatchCopyError::OutputOverflow) => {
            Err(format!("a match of {match_len} bytes past the output"))
        }
    }
}

/// Resumable raw LZ4 block decompressor writing directly into uninitialized
/// `win` memory via [`fast::run_fast_loop`] with exact boundary fallback.
#[inline]
pub(super) fn fill_raw(
    src: &[u8],
    r: &mut usize,
    win: &mut MatchWindow<'_>,
    target: usize,
) -> Result<(), String> {
    let total = win.len();
    let target = target.min(total);
    let simd = SimdToken::detect();

    while (win.written() < target || (win.written() == total && *r < src.len())) && *r < src.len() {
        if win.written() < target
            && let Some(next_r) = fast::run_fast_loop(simd, src, *r, win, target)
        {
            *r = next_r;
            if win.written() >= target && win.written() < total {
                break;
            }
        }
        if *r < src.len() && (win.written() < target || win.written() == total) {
            *r = win.step(|sub| slow_sequence(src, *r, sub))?;
        }
    }

    if *r == src.len() && win.written() != total {
        return Err(format!("decompresses to {} bytes", win.written()));
    }
    Ok(())
}

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
pub(super) mod tests {
    use super::*;

    pub(in super::super) fn assert_fast_loop_avx2_matches_portable(block: &[u8], expected: &[u8]) {
        let Some(avx2) = SimdToken::detect().avx2() else {
            return;
        };
        let portable = SimdToken::detect().portable();
        let run_loop = |use_avx2: bool, target: usize| -> Vec<u8> {
            let total = expected.len();
            let mut dst = vec![0u8; total];
            let mut written = 0usize;
            Dst::init(&mut dst)
                .with_match_window(|win| {
                    let mut r = 0usize;
                    while (win.written() < target || (win.written() == total && r < block.len()))
                        && r < block.len()
                    {
                        if win.written() < target
                            && fast::fast_room(block.len() - r, win.remaining())
                        {
                            let rem_left = if use_avx2 {
                                fast::run_avx2(avx2, &block[r..], win, target)
                            } else {
                                fast::fast_loop_portable(portable, &block[r..], win, target)
                            };
                            r = block.len() - rem_left;
                            if win.written() >= target && win.written() < total {
                                break;
                            }
                        }
                        if r < block.len() && (win.written() < target || win.written() == total) {
                            r = win.step(|sub| slow_sequence(block, r, sub))?;
                        }
                    }
                    written = win.written();
                    Ok(())
                })
                .unwrap();
            dst.truncate(written);
            dst
        };
        for target in [expected.len() / 3, expected.len() * 2 / 3, expected.len()] {
            let avx2 = run_loop(true, target);
            let portable = run_loop(false, target);
            assert_eq!(avx2, portable, "lz4 avx2 vs portable target={target}");
            assert_eq!(&avx2[..target], &expected[..target]);
        }
    }
}
