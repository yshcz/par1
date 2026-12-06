//! Parquet `LZ4_RAW` and deprecated `LZ4` page decompression.
//!
//! Parquet defines two distinct LZ4 codecs:
//!
//! - **`LZ4_RAW`**: a single raw LZ4 block with no outer framing. Decoded by a
//!   custom wild-copy engine directly into uninitialized memory
//!   (`&mut [MaybeUninit<u8>]`), shared between one-shot whole-page
//!   decompression and resumable prefix streaming. Away from the buffer
//!   margins (`FAST_SRC_MARGIN` / `FAST_DST_MARGIN`), the hot loop copies
//!   literals and matches with wide unaligned moves (using `pattern32` for
//!   short overlapping offsets); near buffer ends or on invalid input it
//!   rewinds to the sequence boundary and hands off to `slow_sequence` for
//!   exact bounds checking and error reporting.
//! - **Deprecated `LZ4`**: legacy files that wrap blocks in Hadoop framing,
//!   standard LZ4 frames, or raw blocks, decoded via `lz4_flex` into an
//!   initialized slice.

use std::mem::MaybeUninit;
use std::ptr;

use super::pattern::{PATTERN_PERIOD_32, pattern32};
use super::{Dst, decompress_lz4_raw_dst, take, take_array};

/// Minimum remaining compressed input bytes required to enter the LZ4 wild-copy
/// fast loop (1 token + up to 14 short literals + 2 offset + 15 wild-read slop).
const FAST_SRC_MARGIN: usize = 32;

/// Minimum remaining destination bytes required to enter the LZ4 wild-copy
/// fast loop (up to 14 short literals + 18 short match + 32 wild-write slop).
const FAST_DST_MARGIN: usize = 64;

#[inline(always)]
pub(super) fn lz4_fast_room(src_rem: usize, dst_rem: usize) -> bool {
    src_rem >= FAST_SRC_MARGIN && dst_rem >= FAST_DST_MARGIN
}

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

/// One-shot `LZ4_RAW` block decompression directly into uninitialized memory,
/// eliminating output zero-fill by sharing the wild-copy resumable engine.
pub(super) fn decompress_lz4_raw_uninit(
    input: &[u8],
    dst: &mut [MaybeUninit<u8>],
) -> Result<(), String> {
    let (mut r, mut w) = (0, 0);
    fill_lz4_raw(input, &mut r, &mut w, dst, dst.len())?;
    if r != input.len() || w != dst.len() {
        return Err(format!("decompresses to {w} bytes"));
    }
    Ok(())
}

/// Core wild-copy inner loop for raw LZ4 blocks, parameterized by `AVX2`.
///
/// Rewinds `(ip, op)` to the start of the current sequence before returning
/// whenever bounds are tight or an error condition is encountered so
/// [`slow_sequence`] handles tail sequences and reports exact errors.
///
/// # Safety
///
/// `r <= src.len()`, `w <= dst_len`, `target <= dst_len`, `dst[..w]` is
/// initialized, `dst` is valid for writing `dst_len` bytes, and
/// [`lz4_fast_room`] holds for `(src.len() - r, dst_len - w)`. When `AVX2` is
/// true on `x86_64`, the CPU must support AVX2.
#[inline(always)]
unsafe fn lz4_fast_loop_body<const AVX2: bool>(
    src: &[u8],
    r: usize,
    dst: *mut MaybeUninit<u8>,
    dst_len: usize,
    w: usize,
    target: usize,
) -> (usize, usize) {
    let base = src.as_ptr();
    // SAFETY: `lz4_fast_room` guarantees `src.len() >= FAST_SRC_MARGIN`.
    let src_end = unsafe { base.add(src.len()) };
    let ip_limit = unsafe { src_end.sub(FAST_SRC_MARGIN) };
    let op_limit = (dst_len - FAST_DST_MARGIN).min(target);
    // SAFETY: `r <= src.len()`.
    let mut ip = unsafe { base.add(r) };
    let mut op = w;

    'fast: while ip <= ip_limit && op < op_limit {
        let seq_ip = ip;
        let seq_op = op;

        // SAFETY: `ip <= ip_limit = src_end - FAST_SRC_MARGIN` (`>= 32` bytes).
        let token = unsafe { *ip };
        ip = unsafe { ip.add(1) };

        let mut lit_len = usize::from(token >> 4);
        if lit_len < 15 {
            // SAFETY: at least 31 source bytes and 64 destination bytes remain;
            // `src` and `dst` are disjoint.
            unsafe {
                ptr::copy_nonoverlapping(ip.cast::<MaybeUninit<u8>>(), dst.add(op), 16);
                ip = ip.add(lit_len);
            }
        } else {
            loop {
                if ip >= src_end {
                    ip = seq_ip;
                    op = seq_op;
                    break 'fast;
                }
                // SAFETY: `ip < src_end`.
                let b = unsafe { *ip };
                ip = unsafe { ip.add(1) };
                let Some(next) = lit_len.checked_add(usize::from(b)) else {
                    ip = seq_ip;
                    op = seq_op;
                    break 'fast;
                };
                lit_len = next;
                if b != 0xFF {
                    break;
                }
            }
            // SAFETY: `ip <= src_end`.
            let src_rem = unsafe { src_end.offset_from_unsigned(ip) };
            let dst_rem = dst_len - op;
            if lit_len > src_rem.saturating_sub(FAST_SRC_MARGIN)
                || lit_len > dst_rem.saturating_sub(FAST_DST_MARGIN)
            {
                ip = seq_ip;
                op = seq_op;
                break 'fast;
            }
            // SAFETY: `lit_len + FAST_SRC_MARGIN <= src_rem` (`32`) keeps every
            // 32-byte wild read inside `src`; `lit_len + FAST_DST_MARGIN <=
            // dst_rem` (`64 >= 32`) keeps every 32-byte store inside `dst`;
            // `src` and `dst` do not overlap.
            unsafe {
                let lit_src = ip.cast::<MaybeUninit<u8>>();
                let mut copied = 0usize;
                while copied < lit_len {
                    ptr::copy_nonoverlapping(lit_src.add(copied), dst.add(op + copied), 32);
                    copied += 32;
                }
                ip = ip.add(lit_len);
            }
        }
        op += lit_len;

        // At least 17 source bytes and 50 destination bytes remain after literals.
        // SAFETY: `ip + 2 < src_end`.
        let offset = usize::from(u16::from_le(unsafe {
            ptr::read_unaligned(ip.cast::<u16>())
        }));
        // SAFETY: `ip + 2 < src_end`.
        ip = unsafe { ip.add(2) };
        if offset == 0 || offset > op {
            ip = seq_ip;
            op = seq_op;
            break 'fast;
        }

        let ml_code = usize::from(token & 0x0F);
        let mut match_len = ml_code + 4;
        if ml_code < 15 {
            // `match_len` is in `4..=18`, `dst_len - op >= 50 >= 32`, and at
            // least 15 bytes remain in `src` (so the block cannot end here).
            if offset >= 16 {
                // SAFETY: `16 <= offset <= op` and `dst_len - op >= 50 >= 32`.
                // First copy reads `dst[op - offset .. op + 16 - offset]` (all
                // `<= op`, strictly initialized) into `dst[op .. op + 16]`. If
                // `match_len > 16` (`17` or `18`), the second copy reads from
                // `op + 16 - offset <= op`, whose first two bytes are already
                // initialized before `op` or by the first copy.
                unsafe {
                    ptr::copy(dst.cast_const().add(op - offset), dst.add(op), 16);
                    if match_len > 16 {
                        ptr::copy(dst.cast_const().add(op + 16 - offset), dst.add(op + 16), 16);
                    }
                }
            } else {
                if op < 16 {
                    ip = seq_ip;
                    op = seq_op;
                    break 'fast;
                }
                // SAFETY: `1 <= offset < 16`, `op >= 16` (16 initialized bytes
                // before `op`), and `dst_len - op >= 50 >= 32`.
                unsafe { pattern32::<AVX2>(dst.add(op), offset) };
            }
        } else {
            loop {
                if ip >= src_end {
                    ip = seq_ip;
                    op = seq_op;
                    break 'fast;
                }
                // SAFETY: `ip < src_end`.
                let b = unsafe { *ip };
                ip = unsafe { ip.add(1) };
                let Some(next) = match_len.checked_add(usize::from(b)) else {
                    ip = seq_ip;
                    op = seq_op;
                    break 'fast;
                };
                match_len = next;
                if b != 0xFF {
                    break;
                }
            }
            // Reject blocks ending on a match via `slow_sequence`, and reserve
            // 32 bytes of destination tail room for wild copies.
            let dst_rem = dst_len - op;
            if ip >= src_end || match_len > dst_rem.saturating_sub(32) {
                ip = seq_ip;
                op = seq_op;
                break 'fast;
            }
            if offset >= 32 {
                // SAFETY: `32 <= offset <= op` and `match_len + 32 <= dst_rem`;
                // every 32-byte chunk reads strictly below `m_dst` and writes
                // within `dst[..op + match_len + 31] < dst_len`.
                unsafe {
                    let mut m_src = dst.cast_const().add(op - offset);
                    let mut m_dst = dst.add(op);
                    let mut rem = match_len;
                    while rem > 0 {
                        ptr::copy(m_src, m_dst, 32);
                        m_src = m_src.add(32);
                        m_dst = m_dst.add(32);
                        rem = rem.saturating_sub(32);
                    }
                }
            } else if offset >= 16 {
                // SAFETY: `16 <= offset < 32`, `offset <= op`, and
                // `match_len + 32 <= dst_rem`; every 16-byte chunk reads ending
                // at or before `m_dst` and writes within `dst_len`.
                unsafe {
                    let mut m_src = dst.cast_const().add(op - offset);
                    let mut m_dst = dst.add(op);
                    let mut rem = match_len;
                    while rem > 0 {
                        ptr::copy(m_src, m_dst, 16);
                        m_src = m_src.add(16);
                        m_dst = m_dst.add(16);
                        rem = rem.saturating_sub(16);
                    }
                }
            } else {
                if op < 16 {
                    ip = seq_ip;
                    op = seq_op;
                    break 'fast;
                }
                // SAFETY: `1 <= offset < 16`, `op >= 16`, and
                // `match_len + 32 <= dst_rem`. `pattern32` initializes 32
                // repeating bytes; `period` is a multiple of `offset` in
                // `22..=32`, so every 16-byte step reads strictly initialized
                // bytes at `written - period` (`<= written - 6`) and writes
                // within `dst_len`.
                unsafe {
                    pattern32::<AVX2>(dst.add(op), offset);
                    let period = usize::from(PATTERN_PERIOD_32[offset]);
                    let mut written = period;
                    while written < match_len {
                        ptr::copy(
                            dst.cast_const().add(op + written - period),
                            dst.add(op + written),
                            16,
                        );
                        written += 16;
                    }
                }
            }
        }
        op += match_len;
    }

    // SAFETY: `ip` lies within `src`.
    let new_r = unsafe { ip.offset_from_unsigned(base) };
    (new_r, op)
}

#[inline(never)]
pub(super) unsafe fn lz4_fast_loop_portable(
    src: &[u8],
    r: usize,
    dst: *mut MaybeUninit<u8>,
    dst_len: usize,
    w: usize,
    target: usize,
) -> (usize, usize) {
    // SAFETY: forwarded from caller.
    unsafe { lz4_fast_loop_body::<false>(src, r, dst, dst_len, w, target) }
}

/// AVX2-compiled specialization of [`lz4_fast_loop_body`].
///
/// # Safety
///
/// The CPU must support AVX2, and all [`lz4_fast_loop_body`] preconditions must
/// hold.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn lz4_fast_loop_avx2(
    src: &[u8],
    r: usize,
    dst: *mut MaybeUninit<u8>,
    dst_len: usize,
    w: usize,
    target: usize,
) -> (usize, usize) {
    // SAFETY: AVX2 is enabled and caller guarantees `lz4_fast_loop_body` preconditions.
    unsafe { lz4_fast_loop_body::<true>(src, r, dst, dst_len, w, target) }
}

/// Decodes exactly one LZ4 sequence with exact bounds checks and error
/// reporting (used at block boundaries, early low-offset matches, and errors).
#[cold]
#[inline(never)]
pub(super) fn slow_sequence(
    src: &[u8],
    r: &mut usize,
    w: &mut usize,
    dst: &mut [MaybeUninit<u8>],
) -> Result<(), String> {
    let total = dst.len();
    let token = src[*r];
    *r += 1;

    let mut lit_len = usize::from(token >> 4);
    if lit_len == 15 {
        lit_len = read_ext(src, r, lit_len)?;
    }

    let lit_end_r = r
        .checked_add(lit_len)
        .filter(|&e| e <= src.len())
        .ok_or_else(|| format!("a literal of {lit_len} bytes past the end"))?;
    let lit_end_w = w
        .checked_add(lit_len)
        .filter(|&e| e <= total)
        .ok_or_else(|| format!("a literal of {lit_len} bytes past the output"))?;
    if lit_len > 0 {
        let from = &src[*r..lit_end_r];
        let to = &mut dst[*w..lit_end_w];
        // SAFETY: `from` and `to` are both `lit_len` bytes long and disjoint.
        unsafe { ptr::copy_nonoverlapping(from.as_ptr(), to.as_mut_ptr().cast::<u8>(), lit_len) };
        *r = lit_end_r;
        *w = lit_end_w;
    }

    // The last sequence of an LZ4 block has literals only.
    if *r == src.len() {
        if *w != total {
            return Err(format!("decompresses to {} bytes", *w));
        }
        return Ok(());
    }

    let off_bytes = src
        .get(*r..*r + 2)
        .ok_or_else(|| "truncated LZ4 match offset".to_string())?;
    *r += 2;
    let offset = usize::from(u16::from_le_bytes([off_bytes[0], off_bytes[1]]));
    if offset == 0 || offset > *w {
        return Err(format!("a copy from {offset} bytes back at byte {}", *w));
    }

    let mut match_len = usize::from(token & 0xF) + 4;
    if token & 0xF == 0xF {
        match_len = read_ext(src, r, match_len)?;
    }
    if *r == src.len() {
        return Err("the block ends with a match".to_string());
    }

    let match_end_w = w
        .checked_add(match_len)
        .filter(|&e| e <= total)
        .ok_or_else(|| format!("a match of {match_len} bytes past the output"))?;

    let start = *w - offset;
    if offset >= match_len {
        dst.copy_within(start..start + match_len, *w);
    } else if offset == 1 {
        let val = dst[*w - 1];
        dst[*w..match_end_w].fill(val);
    } else {
        dst.copy_within(start..start + offset, *w);
        let mut copied = offset;
        while copied < match_len {
            let step = copied.min(match_len - copied);
            dst.copy_within(*w..*w + step, *w + copied);
            copied += step;
        }
    }
    *w = match_end_w;
    Ok(())
}

#[inline(always)]
unsafe fn dispatch_lz4_fast(
    #[cfg(target_arch = "x86_64")] use_avx2: bool,
    src: &[u8],
    r: usize,
    dst: *mut MaybeUninit<u8>,
    dst_len: usize,
    w: usize,
    target: usize,
) -> (usize, usize) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2 support and `lz4_fast_room` preconditions.
        return unsafe { lz4_fast_loop_avx2(src, r, dst, dst_len, w, target) };
    }
    // SAFETY: caller verified `lz4_fast_room` preconditions.
    unsafe { lz4_fast_loop_portable(src, r, dst, dst_len, w, target) }
}

/// Resumable, zero-zero-fill raw LZ4 block decompressor writing directly into
/// uninitialized memory via a wild-copy fast loop with exact boundary fallback.
pub(super) fn fill_lz4_raw(
    src: &[u8],
    r: &mut usize,
    w: &mut usize,
    dst: &mut [MaybeUninit<u8>],
    target: usize,
) -> Result<(), String> {
    let total = dst.len();
    let target = target.min(total);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");

    while (*w < target || (*w == total && *r < src.len())) && *r < src.len() {
        if *w < target && lz4_fast_room(src.len() - *r, total - *w) {
            // SAFETY: `lz4_fast_room` guarantees safe margins in `src` and `dst`,
            // and `dst[..*w]` is initialized.
            (*r, *w) = unsafe {
                dispatch_lz4_fast(
                    #[cfg(target_arch = "x86_64")]
                    use_avx2,
                    src,
                    *r,
                    dst.as_mut_ptr(),
                    total,
                    *w,
                    target,
                )
            };
            if *w >= target && *w < total {
                break;
            }
        }
        if *r < src.len() && (*w < target || *w == total) {
            slow_sequence(src, r, w, dst)?;
        }
    }

    if *r == src.len() && *w != total {
        return Err(format!("decompresses to {} bytes", *w));
    }
    Ok(())
}

/// The deprecated `LZ4` codec: Hadoop framing, else LZ4 frames, else a raw
/// block. Each variant is decompressed only if the sizes it records, read
/// without output, add up to the page, so the page is zero-filled only for
/// a claim that some variant backs.
pub(super) fn decompress_lz4(input: &[u8], dst: &mut Dst<'_>) -> Result<(), String> {
    let len = dst.len();
    let hadoop = match check_lz4_hadoop(input, len) {
        Ok(()) => match decompress_lz4_hadoop(input, dst.init_to(len)) {
            Ok(()) => return Ok(()),
            Err(e) => e,
        },
        Err(e) => e,
    };

    let frame = if is_lz4_frame(input) {
        let decoded = lz4_frames_len(input)
            .and_then(|n| holds(n, len, "the frames"))
            .and_then(|()| decompress_lz4_frames(input, dst.init_to(len)));
        match decoded {
            Ok(()) => return Ok(()),
            Err(e) => e,
        }
    } else {
        "no frame magic".to_string()
    };

    lz4_block_len(input)
        .and_then(|n| holds(n, len, "the block"))
        .and_then(|()| decompress_lz4_raw_dst(input, dst))
        .map_err(|raw| {
            format!(
                "not Hadoop-framed ({hadoop}), not LZ4 frames ({frame}), not a raw LZ4 block ({raw})"
            )
        })
}

/// Checks that some variant of the deprecated `LZ4` codec that
/// [`decompress_lz4`] tries records sizes that hold `len` bytes.
pub(super) fn check_lz4_len(input: &[u8], len: usize) -> Result<(), String> {
    let hadoop = match check_lz4_hadoop(input, len) {
        Ok(()) => return Ok(()),
        Err(e) => e,
    };

    let frame = if is_lz4_frame(input) {
        match lz4_frames_len(input).and_then(|n| holds(n, len, "the frames")) {
            Ok(()) => return Ok(()),
            Err(e) => e,
        }
    } else {
        "no frame magic".to_string()
    };

    lz4_block_len(input)
        .and_then(|n| holds(n, len, "the block"))
        .map_err(|raw| {
            format!(
                "not Hadoop-framed ({hadoop}), not LZ4 frames ({frame}), not a raw LZ4 block ({raw})"
            )
        })
}

fn holds(n: usize, len: usize, what: &str) -> Result<(), String> {
    if n != len {
        return Err(format!("{what} hold {n} bytes"));
    }

    Ok(())
}

/// The length a raw LZ4 block decompresses to, read from its sequences
/// without decompressing it. It fails where `lz4_flex` fails for want of
/// bytes; match offsets are left to `lz4_flex`.
pub(super) fn lz4_block_len(input: &[u8]) -> Result<usize, String> {
    let mut r = 0usize;
    let mut len = 0usize;
    loop {
        let &token = input
            .get(r)
            .ok_or_else(|| format!("1 bytes expected, {} left", input.len() - r))?;
        r += 1;

        let mut literals = usize::from(token >> 4);
        if literals == 15 {
            literals = read_ext(input, &mut r, literals)?;
        }

        let lit_end = r
            .checked_add(literals)
            .filter(|&e| e <= input.len())
            .ok_or_else(|| format!("{literals} bytes expected, {} left", input.len() - r))?;
        r = lit_end;
        len = len.saturating_add(literals);

        // The last sequence has literals only.
        if r == input.len() {
            return Ok(len);
        }

        if input.len() - r < 2 {
            return Err(format!("2 bytes expected, {} left", input.len() - r));
        }
        r += 2;
        let mut matched = usize::from(token & 0xF) + 4;
        if token & 0xF == 0xF {
            matched = read_ext(input, &mut r, matched)?;
        }

        len = len.saturating_add(matched);
        if r == input.len() {
            return Err("the block ends with a match".to_string());
        }
    }
}

fn be_u32(input: &mut &[u8]) -> Result<usize, String> {
    Ok(u32::from_be_bytes(take_array(input)?) as usize)
}

/// Splits one Hadoop chunk off `input`: its compressed bytes.
fn hadoop_chunk<'a>(input: &mut &'a [u8]) -> Result<&'a [u8], String> {
    let compressed = be_u32(input)?;
    take(input, compressed).map_err(|_| format!("a chunk of {compressed} bytes is truncated"))
}

/// Checks that the Hadoop framing of `input` holds exactly `len` bytes,
/// without decompressing it: as blocks of one chunk each, by their
/// uncompressed lengths, else as blocks of several chunks, whose lengths
/// are read from their sequences.
fn check_lz4_hadoop(input: &[u8], len: usize) -> Result<(), String> {
    let mut rest = input;
    let mut total = 0usize;
    let one_chunk_each = loop {
        if rest.is_empty() {
            break true;
        }

        let Ok(block_len) = be_u32(&mut rest) else {
            break false;
        };
        if hadoop_chunk(&mut rest).is_err() {
            break false;
        }

        total = total.saturating_add(block_len);
    };

    if one_chunk_each && total == len {
        return Ok(());
    }

    let mut rest = input;
    let mut total = 0usize;
    while !rest.is_empty() {
        let block_len = be_u32(&mut rest)?;
        let mut left = block_len;
        loop {
            let chunk = hadoop_chunk(&mut rest)?;
            let n = if chunk.is_empty() {
                0
            } else {
                lz4_block_len(chunk)?
            };

            left = left
                .checked_sub(n)
                .ok_or_else(|| format!("a block of {block_len} bytes has more in its chunks"))?;
            if left == 0 {
                break;
            }

            if n == 0 {
                return Err("an empty chunk in a block".to_string());
            }
        }

        total = total.saturating_add(block_len);
        if total > len {
            return Err(format!("the blocks hold at least {total} bytes"));
        }
    }

    holds(total, len, "the blocks")
}

/// Called after [`check_lz4_hadoop`].
fn decompress_lz4_hadoop(input: &[u8], dst: &mut [u8]) -> Result<(), String> {
    let mut rest = input;
    let mut pos = 0usize;
    while !rest.is_empty() {
        let block_len = be_u32(&mut rest)?;
        let end = pos
            .checked_add(block_len)
            .filter(|&end| end <= dst.len())
            .ok_or("the blocks hold more than the page")?;

        loop {
            let chunk = hadoop_chunk(&mut rest)?;
            let out = dst.get_mut(pos..end).ok_or("a chunk overran its block")?;

            // Hadoop writes an empty input as an empty chunk, which
            // `lz4_flex` rejects.
            let written = if chunk.is_empty() {
                0
            } else {
                lz4_flex::block::decompress_into(chunk, out).map_err(|e| e.to_string())?
            };

            pos += written.min(out.len());
            if pos == end {
                break;
            }

            if written == 0 {
                return Err("an empty chunk in a block".to_string());
            }
        }
    }

    holds(pos, dst.len(), "the blocks")
}

const LZ4_FRAME_MAGIC: u32 = 0x184D_2204;

/// The magic of skippable frames, whose low 4 bits are free.
const LZ4_SKIPPABLE_MAGIC: u32 = 0x184D_2A50;

/// The window of linked LZ4 blocks.
const LZ4_WINDOW: usize = 64 << 10;

fn is_lz4_frame(input: &[u8]) -> bool {
    input
        .first_chunk::<4>()
        .map(|magic| u32::from_le_bytes(*magic))
        .is_some_and(|magic| magic == LZ4_FRAME_MAGIC || magic & !0xF == LZ4_SKIPPABLE_MAGIC)
}

/// The descriptor of an LZ4 frame.
struct Lz4Frame {
    linked: bool,
    block_max: usize,
    content_size: Option<u64>,
}

/// What [`walk_lz4_frames`] finds, in order.
enum Lz4Item<'a> {
    Frame(Lz4Frame),
    /// A block, stored uncompressed or not.
    Block {
        data: &'a [u8],
        stored: bool,
    },
    /// The end of a frame, with its content checksum if it has one.
    End(Option<u32>),
}

/// Walks a sequence of LZ4 frames (the format of `lz4 -c`), skippable ones
/// included, checking the header checksums and, with `verify_blocks`, the
/// block checksums (xxHash32 of the stored block).
fn walk_lz4_frames<'a>(
    mut input: &'a [u8],
    verify_blocks: bool,
    mut visit: impl FnMut(Lz4Item<'a>) -> Result<(), String>,
) -> Result<(), String> {
    let u32_le = |b: [u8; 4]| u32::from_le_bytes(b);

    while !input.is_empty() {
        let magic = u32_le(take_array(&mut input)?);
        if magic & !0xF == LZ4_SKIPPABLE_MAGIC {
            let size = u32_le(take_array(&mut input)?) as usize;
            take(&mut input, size)?;
            continue;
        }

        if magic != LZ4_FRAME_MAGIC {
            return Err(format!("unknown frame magic {magic:#010x}"));
        }

        let descriptor = input;
        let [flags, block_descriptor] = take_array(&mut input)?;
        if flags >> 6 != 1 || flags & 0x02 != 0 || block_descriptor & 0x8F != 0 {
            return Err(format!(
                "unsupported frame descriptor {flags:#04x} {block_descriptor:#04x}"
            ));
        }

        let block_max = match (block_descriptor >> 4) & 7 {
            4 => 64 << 10,
            5 => 256 << 10,
            6 => 1 << 20,
            7 => 4 << 20,
            code => return Err(format!("invalid block maximum size code {code}")),
        };

        if flags & 0x01 != 0 {
            return Err("the frame needs a dictionary".to_string());
        }

        let content_size = if flags & 0x08 != 0 {
            Some(u64::from_le_bytes(take_array(&mut input)?))
        } else {
            None
        };

        let descriptor = &descriptor[..descriptor.len() - input.len()];
        let [header_checksum] = take_array(&mut input)?;
        if (xxh32(descriptor, 0) >> 8) as u8 != header_checksum {
            return Err("frame header checksum mismatch".to_string());
        }

        let block_checksums = flags & 0x10 != 0;
        let content_checksum = flags & 0x04 != 0;
        visit(Lz4Item::Frame(Lz4Frame {
            linked: flags & 0x20 == 0,
            block_max,
            content_size,
        }))?;

        loop {
            let word = u32_le(take_array(&mut input)?);
            if word == 0 {
                break;
            }

            let size = (word & 0x7FFF_FFFF) as usize;
            if size > block_max {
                return Err(format!(
                    "a block of {size} bytes exceeds the frame's maximum of {block_max}"
                ));
            }

            let data = take(&mut input, size)?;
            if block_checksums {
                let checksum = u32_le(take_array(&mut input)?);
                if verify_blocks && xxh32(data, 0) != checksum {
                    return Err("block checksum mismatch".to_string());
                }
            }

            visit(Lz4Item::Block {
                data,
                stored: word & 0x8000_0000 != 0,
            })?;
        }

        let checksum = if content_checksum {
            Some(u32_le(take_array(&mut input)?))
        } else {
            None
        };

        visit(Lz4Item::End(checksum))?;
    }

    Ok(())
}

/// The length a sequence of LZ4 frames decompresses to, read from the
/// lengths of their blocks' sequences and checked against the content sizes
/// they record, with their header and block checksums verified.
fn lz4_frames_len(input: &[u8]) -> Result<usize, String> {
    let mut total = 0usize;
    let mut frame_len = 0usize;
    let mut frame = None;
    walk_lz4_frames(input, true, |item| {
        match item {
            Lz4Item::Frame(descriptor) => {
                frame_len = 0;
                frame = Some(descriptor);
            }
            Lz4Item::Block { data, stored } => {
                let block_max = frame.as_ref().map_or(0, |f| f.block_max);
                let n = if stored {
                    data.len()
                } else {
                    lz4_block_len(data)?
                };
                if n > block_max {
                    return Err(format!(
                        "a block of {n} bytes exceeds the frame's maximum of {block_max}"
                    ));
                }

                frame_len = frame_len.saturating_add(n);
            }
            Lz4Item::End(_) => {
                if let Some(size) = frame.as_ref().and_then(|f| f.content_size)
                    && size != frame_len as u64
                {
                    return Err(format!("a frame of {size} bytes holds {frame_len}"));
                }

                total = total.saturating_add(frame_len);
            }
        }

        Ok(())
    })?;

    Ok(total)
}

/// Called after [`lz4_frames_len`] (which verifies the block checksums);
/// verifies the content checksums.
fn decompress_lz4_frames(input: &[u8], dst: &mut [u8]) -> Result<(), String> {
    let mut pos = 0;
    let mut frame_start = 0;
    let mut frame = None;

    walk_lz4_frames(input, false, |item| {
        match item {
            Lz4Item::Frame(descriptor) => {
                frame_start = pos;
                frame = Some(descriptor);
            }
            Lz4Item::Block { data, stored } => {
                let (linked, block_max) = frame
                    .as_ref()
                    .map_or((false, 0), |f| (f.linked, f.block_max));
                let (before, after) = dst.split_at_mut(pos);
                let limit = after.len().min(block_max);
                let out = &mut after[..limit];
                let written = if stored {
                    out.get_mut(..data.len())
                        .ok_or("the frames hold more than the page")?
                        .copy_from_slice(data);
                    data.len()
                } else if linked {
                    let dict = &before[pos.saturating_sub(LZ4_WINDOW).max(frame_start)..];
                    lz4_flex::block::decompress_into_with_dict(data, out, dict)
                        .map_err(|e| e.to_string())?
                } else {
                    lz4_flex::block::decompress_into(data, out).map_err(|e| e.to_string())?
                };

                pos = pos
                    .checked_add(written)
                    .filter(|&end| end <= dst.len())
                    .ok_or("lz4_flex reported more than it was given")?;
            }
            Lz4Item::End(checksum) => {
                let content = &dst[frame_start..pos];
                if let Some(size) = frame.as_ref().and_then(|f| f.content_size)
                    && size != content.len() as u64
                {
                    return Err(format!(
                        "a frame of {size} bytes decompresses to {}",
                        content.len()
                    ));
                }

                if checksum.is_some_and(|checksum| xxh32(content, 0) != checksum) {
                    return Err("content checksum mismatch".to_string());
                }
            }
        }

        Ok(())
    })?;

    holds(pos, dst.len(), "the frames")
}

/// xxHash32 of `input`, the checksum of LZ4 frames.
pub(super) fn xxh32(input: &[u8], seed: u32) -> u32 {
    const P1: u32 = 0x9E37_79B1;
    const P2: u32 = 0x85EB_CA77;
    const P3: u32 = 0xC2B2_AE3D;
    const P4: u32 = 0x27D4_EB2F;
    const P5: u32 = 0x1656_67B1;

    let round = |acc: u32, lane: &[u8; 4]| {
        acc.wrapping_add(u32::from_le_bytes(*lane).wrapping_mul(P2))
            .rotate_left(13)
            .wrapping_mul(P1)
    };

    let (stripes, tail) = input.as_chunks::<16>();
    let mut h = if stripes.is_empty() {
        seed.wrapping_add(P5)
    } else {
        let mut v = [
            seed.wrapping_add(P1).wrapping_add(P2),
            seed.wrapping_add(P2),
            seed,
            seed.wrapping_sub(P1),
        ];
        for stripe in stripes {
            let (lanes, _) = stripe.as_chunks::<4>();
            for (v, lane) in v.iter_mut().zip(lanes) {
                *v = round(*v, lane);
            }
        }

        let [v1, v2, v3, v4] = v;
        v1.rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18))
    };

    // The length is added modulo 2^32.
    h = h.wrapping_add(input.len() as u32);

    let (words, bytes) = tail.as_chunks::<4>();
    for word in words {
        h = h
            .wrapping_add(u32::from_le_bytes(*word).wrapping_mul(P3))
            .rotate_left(17)
            .wrapping_mul(P4);
    }

    for &byte in bytes {
        h = h
            .wrapping_add(u32::from(byte).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
    }

    h ^= h >> 15;
    h = h.wrapping_mul(P2);
    h ^= h >> 13;
    h = h.wrapping_mul(P3);
    h ^ (h >> 16)
}
