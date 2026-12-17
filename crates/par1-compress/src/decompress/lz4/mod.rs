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
mod framing;

use std::ptr;

use super::pattern::{PATTERN_PERIOD_32, pattern32};
pub(super) use framing::{check_lz4_len, decompress_lz4};
#[cfg(test)]
pub(super) use framing::{lz4_block_len, xxh32};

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
#[expect(unsafe_code, reason = "wild-copy raw LZ4 decompression fast loop")]
unsafe fn lz4_fast_loop_body<const AVX2: bool>(
    src: &[u8],
    r: usize,
    dst: *mut MaybeUninit<u8>,
    dst_len: usize,
    w: usize,
    target: usize,
) -> (usize, usize) {
    let base = src.as_ptr();
    // SAFETY: [caller] `lz4_fast_room` guarantees `src.len() >= FAST_SRC_MARGIN`.
    let src_end = unsafe { base.add(src.len()) };
    // SAFETY: [caller] `src.len() >= FAST_SRC_MARGIN`.
    let ip_limit = unsafe { src_end.sub(FAST_SRC_MARGIN) };
    let op_limit = (dst_len - FAST_DST_MARGIN).min(target);
    // SAFETY: [caller] `r <= src.len()`.
    let mut ip = unsafe { base.add(r) };
    let mut op = w;

    'fast: while ip <= ip_limit && op < op_limit {
        let seq_ip = ip;
        let seq_op = op;

        // SAFETY: [local] `ip <= ip_limit = src_end - FAST_SRC_MARGIN` (`>= 32` bytes).
        let token = unsafe { *ip };
        // SAFETY: [local] `ip < src_end`.
        ip = unsafe { ip.add(1) };

        let mut lit_len = usize::from(token >> 4);
        if lit_len < 15 {
            // SAFETY: [local] at least 31 source bytes and 64 destination bytes remain;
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
                // SAFETY: [local] `ip < src_end`.
                let b = unsafe { *ip };
                // SAFETY: [local] `ip < src_end`.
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
            // SAFETY: [local] `ip <= src_end`.
            let src_rem = unsafe { src_end.offset_from_unsigned(ip) };
            let dst_rem = dst_len - op;
            if lit_len > src_rem.saturating_sub(FAST_SRC_MARGIN)
                || lit_len > dst_rem.saturating_sub(FAST_DST_MARGIN)
            {
                ip = seq_ip;
                op = seq_op;
                break 'fast;
            }
            // SAFETY: [local] `lit_len + FAST_SRC_MARGIN <= src_rem` (`32`) keeps every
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
        // SAFETY: [local] `ip + 2 < src_end`.
        let offset = usize::from(u16::from_le(unsafe {
            ptr::read_unaligned(ip.cast::<u16>())
        }));
        // SAFETY: [local] `ip + 2 < src_end`.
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
                // SAFETY: [local] `16 <= offset <= op` and `dst_len - op >= 50 >= 32`.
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
                // SAFETY: [caller] `1 <= offset < 16`, `op >= 16` (16 initialized bytes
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
                // SAFETY: [local] `ip < src_end`.
                let b = unsafe { *ip };
                // SAFETY: [local] `ip < src_end`.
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
                // SAFETY: [local] `32 <= offset <= op` and `match_len + 32 <= dst_rem`;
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
                // SAFETY: [local] `16 <= offset < 32`, `offset <= op`, and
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
                // SAFETY: [caller] `1 <= offset < 16`, `op >= 16`, and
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

    // SAFETY: [local] `ip` lies within `src`.
    let new_r = unsafe { ip.offset_from_unsigned(base) };
    (new_r, op)
}

#[inline(never)]
#[expect(
    unsafe_code,
    reason = "portable specialization of wild-copy LZ4 fast loop"
)]
unsafe fn lz4_fast_loop_portable(
    src: &[u8],
    r: usize,
    dst: *mut MaybeUninit<u8>,
    dst_len: usize,
    w: usize,
    target: usize,
) -> (usize, usize) {
    // SAFETY: [caller] forwarded from caller.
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
#[expect(unsafe_code, reason = "AVX2 specialization of wild-copy LZ4 fast loop")]
unsafe fn lz4_fast_loop_avx2(
    src: &[u8],
    r: usize,
    dst: *mut MaybeUninit<u8>,
    dst_len: usize,
    w: usize,
    target: usize,
) -> (usize, usize) {
    // SAFETY: [caller] AVX2 is enabled and caller guarantees `lz4_fast_loop_body` preconditions.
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
        for (d, &b) in to.iter_mut().zip(from) {
            d.write(b);
        }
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
#[expect(unsafe_code, reason = "dispatches raw-pointer LZ4 fast loop")]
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
        // SAFETY: [caller] caller verified AVX2 support and `lz4_fast_room` preconditions.
        return unsafe { lz4_fast_loop_avx2(src, r, dst, dst_len, w, target) };
    }
    // SAFETY: [caller] caller verified `lz4_fast_room` preconditions.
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
            #[expect(unsafe_code, reason = "enters margin-checked LZ4 fast loop")]
            {
                // SAFETY: [local] `lz4_fast_room` guarantees safe margins in `src` and `dst`,
                // and `dst[..*w]` is initialized; `use_avx2` comes from `is_x86_feature_detected!`.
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
            }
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

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
#[expect(
    unsafe_code,
    reason = "differential test comparing AVX2 and portable LZ4 fast loops"
)]
pub(super) mod tests {
    use super::*;

    pub(in super::super) fn assert_fast_loop_avx2_matches_portable(block: &[u8], expected: &[u8]) {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let run_loop = |use_avx2: bool, target: usize| -> Vec<u8> {
            let total = expected.len();
            let mut dst = vec![MaybeUninit::<u8>::uninit(); total];
            let (mut r, mut w) = (0, 0);
            while (w < target || (w == total && r < block.len())) && r < block.len() {
                if w < target && lz4_fast_room(block.len() - r, total - w) {
                    // SAFETY: `lz4_fast_room` holds and AVX2 was checked above.
                    let (next_r, next_w) = unsafe {
                        if use_avx2 {
                            lz4_fast_loop_avx2(block, r, dst.as_mut_ptr(), total, w, target)
                        } else {
                            lz4_fast_loop_portable(block, r, dst.as_mut_ptr(), total, w, target)
                        }
                    };
                    r = next_r;
                    w = next_w;
                    if w >= target && w < total {
                        break;
                    }
                }
                if r < block.len() && (w < target || w == total) {
                    slow_sequence(block, &mut r, &mut w, &mut dst).unwrap();
                }
            }
            // SAFETY: `dst[..w]` is strictly initialized.
            unsafe { std::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), w) }.to_vec()
        };
        for target in [expected.len() / 3, expected.len() * 2 / 3, expected.len()] {
            let avx2 = run_loop(true, target);
            let portable = run_loop(false, target);
            assert_eq!(avx2, portable, "lz4 avx2 vs portable target={target}");
            assert_eq!(&avx2[..target], &expected[..target]);
        }
    }
}
