//! Snappy raw-block decompression into uninitialised memory.
//!
//! `snap` decodes into an initialized `&mut [u8]` only, so every page it
//! decodes is zero-filled first, and its tag loop branches on the tag type,
//! on the length and on the offset of every element. This decoder writes
//! into `&mut [MaybeUninit<u8>]` and, away from the ends of the stream, runs
//! the main loop of Google's Snappy (`DecompressBranchless` in `snappy.cc`):
//!
//! * One table entry per tag holds `length - (offset >> 8 << 8)`; with the
//!   low offset bits taken from the next bytes, a single comparison finds
//!   every element the loop does not handle: a copy that overlaps its own
//!   output (offset below length), an offset of 0, a literal longer than
//!   60 bytes and a copy with a 4-byte offset. A literal gets an entry
//!   below zero, so it never takes that branch.
//! * A literal is a copy from the input, so both copy from a selected
//!   source with the same unconditional 32-byte move (and a second one past
//!   32 bytes); the bytes moved past the element's length are overwritten
//!   by the elements after it.
//! * The next tag is selected from two loads, not branched to.
//!
//! The loop only runs while every byte it may read or write is in bounds:
//! [`STEP_READ`] input bytes from each tag and [`STEP_WRITE`] output bytes
//! from each element. An element it does not handle ends it, at that tag;
//! [`slow_tag`] then decodes that one element with exact bounds and every
//! check, and reports errors. Near the ends of the input and the output,
//! [`slow_tag`] decodes the rest.
//!
//! # Uninitialised bytes
//!
//! The bytes past the decoded prefix `[0, op)` are scratch: the wide moves
//! write there, and a move from the output may read there, including bytes
//! never written, which it then stores further on. All such moves are
//! untyped copies of `MaybeUninit<u8>`; no integer is formed from output
//! bytes other than those of the decoded prefix. A successful decode has
//! written every byte of the destination with a decoded byte. A failed one
//! may leave copied uninitialised bytes in the scratch area, which may lie
//! within a prefix the caller had initialized before: see
//! [`super::decompress_snappy`].

use std::hint::select_unpredictable;
use std::mem::MaybeUninit;
use std::ptr;

#[cfg(test)]
mod tests;

/// The input bytes a step of [`fast_loop`] may read from its tag on: the
/// tag, then at most 64 bytes of a literal (a literal of 60 bytes moves 64)
/// or, for a long literal, the 64 bytes after a tag that would follow it.
const STEP_READ: usize = 66;

/// The output bytes a step of [`fast_loop`] may write from where its
/// element starts: two 32-byte moves, or the 64 bytes of a pattern.
const STEP_WRITE: usize = 64;

/// The masks of the offset bits that follow each tag type in the next 4
/// input bytes, 16 bits per type: none for a literal, 8 for a
/// 1-byte-offset copy, 16 for a 2-byte-offset copy, and none for a
/// 4-byte-offset copy, which the loop does not handle. Shifted rather than
/// indexed, so that it needs no load.
const OFFSET_MASKS: u64 = 0x0000_FFFF_00FF_0000;

/// Per tag byte: the length of the element minus the bits of the offset
/// that the tag itself holds (bits 8..10 of a 1-byte-offset copy). The low
/// byte is the length. A literal of at most 60 bytes takes 256 more off, so
/// its entry is below zero; a longer literal and a 4-byte-offset copy have
/// 255, which is above any offset bits they would be compared with.
static LENGTH_MINUS_OFFSET: [i16; 256] = length_minus_offset();

const fn length_minus_offset() -> [i16; 256] {
    let mut table = [0; 256];
    let mut tag = 0;
    while tag < 256 {
        let c = (tag >> 2) as i16;
        table[tag] = match tag & 3 {
            0 if c < 60 => c + 1 - 256,
            1 => (c & 7) + 4 - ((c >> 3) << 8),
            2 => c + 1,
            _ => 0xFF,
        };
        tag += 1;
    }
    table
}

/// The source of a deferred move of no bytes.
static ZEROS: [MaybeUninit<u8>; 64] = [MaybeUninit::new(0); 64];

/// Reads the preamble of a raw Snappy block, the uncompressed length as a
/// varint, returning it and the bytes it takes.
///
/// As `snap` reads it: at most 5 bytes, a value of at most `u32::MAX`, and
/// a varint that is longer than it needs to be is accepted.
pub(super) fn read_preamble(input: &[u8]) -> Result<(usize, usize), String> {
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

/// Decompresses the raw Snappy block `input` into all of `dst`, whose
/// length its preamble must record. On success every byte of `dst` is
/// initialized; on an error any byte of it may be uninitialised.
pub(super) fn decompress(input: &[u8], dst: &mut [MaybeUninit<u8>]) -> Result<(), String> {
    decompress_with::<2, false>(input, dst)
}

/// [`decompress`] with a choice of [`fast_loop_body`]: `UNROLL` elements per
/// bounds check, and whether each element's move is deferred to the next
/// element, as Google's Snappy does.
pub(super) fn decompress_with<const UNROLL: usize, const DEFER: bool>(
    input: &[u8],
    dst: &mut [MaybeUninit<u8>],
) -> Result<(), String> {
    let (len, preamble) = read_preamble(input)?;
    if len != dst.len() {
        return Err(format!("the stream holds {len} bytes"));
    }

    let (mut r, mut w) = (0, 0);
    fill_with::<UNROLL, DEFER>(&input[preamble..], &mut r, &mut w, dst, dst.len())
}

/// Resumably decodes raw Snappy tokens from `src` (already past the preamble)
/// into `dst` until at least `target` bytes are written (`*w >= target`) or
/// `src` is exhausted.
///
/// On return, `dst[..*w]` holds decoded, initialized bytes. On error, any byte
/// past `*w` (or within previously initialized scratch) may be uninitialized.
pub(super) fn fill(
    src: &[u8],
    r: &mut usize,
    w: &mut usize,
    dst: &mut [MaybeUninit<u8>],
    target: usize,
) -> Result<(), String> {
    fill_with::<2, false>(src, r, w, dst, target)
}

#[inline(always)]
fn fill_with<const UNROLL: usize, const DEFER: bool>(
    src: &[u8],
    r: &mut usize,
    w: &mut usize,
    dst: &mut [MaybeUninit<u8>],
    target: usize,
) -> Result<(), String> {
    const { assert!(UNROLL > 0) };
    let target = target.min(dst.len());
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    while *w < target && *r < src.len() {
        if fast_room::<UNROLL>(src.len() - *r, dst.len() - *w) {
            // SAFETY: `fast_room` holds at the tag at `*r`, which is in
            // bounds, with the first `*w` bytes of `dst` decoded.
            (*r, *w) = unsafe {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    fast_loop_avx2::<UNROLL, DEFER>(
                        src,
                        *r,
                        dst.as_mut_ptr(),
                        dst.len(),
                        *w,
                        target,
                    )
                } else {
                    fast_loop_portable::<UNROLL, DEFER>(
                        src,
                        *r,
                        dst.as_mut_ptr(),
                        dst.len(),
                        *w,
                        target,
                    )
                }
                #[cfg(not(target_arch = "x86_64"))]
                fast_loop_portable::<UNROLL, DEFER>(
                    src,
                    *r,
                    dst.as_mut_ptr(),
                    dst.len(),
                    *w,
                    target,
                )
            };
            if *w >= target {
                break;
            }
        }
        if *r < src.len() {
            (*r, *w) = slow_tag(src, dst, *r, *w)?;
        }
    }

    if *r == src.len() && *w != dst.len() {
        return Err(format!("decompresses to {} bytes", *w));
    }
    if *w == dst.len() && *r < src.len() {
        return Err("trailing bytes past the end of the block".to_string());
    }
    Ok(())
}

/// Whether [`fast_loop`] may decode `UNROLL` elements from a tag with
/// `input` bytes from it on and `output` bytes from where its element
/// starts on.
#[inline(always)]
fn fast_room<const UNROLL: usize>(input: usize, output: usize) -> bool {
    // The tags of a round are at most 61 bytes apart, and the elements at
    // most 64 bytes.
    input >= UNROLL * STEP_READ && output >= UNROLL * STEP_WRITE
}

/// Moves `len` bytes, at most 64, from `src` to `dst`, writing 32 or 64
/// bytes: all 32 or 64 are read before any is written.
///
/// # Safety
///
/// `src` must be valid for reading, and `dst` for writing, 32 bytes, or 64
/// if `len` is over 32. The first `len` bytes at `src` must not be among
/// the first `len` at `dst` or after them.
#[inline(always)]
unsafe fn move64(dst: *mut MaybeUninit<u8>, src: *const MaybeUninit<u8>, len: usize) {
    // SAFETY: as the caller promises. `ptr::copy` allows overlap: a copy of
    // `len` bytes from at least `len` bytes back reads its own output only
    // past `len`, where it writes scratch.
    unsafe {
        ptr::copy(src, dst, 32);
        if len > 32 {
            ptr::copy(src.add(32), dst.add(32), 32);
        }
    }
}

/// Writes 64 bytes at `d` that repeat the `offset` bytes before it.
///
/// Out of line: it is rare in text, and inlined its registers would
/// crowd those of [`fast_loop`].
///
/// # Safety
///
/// `offset` is in `1..64`; the `max(offset, 16)` bytes before `d` are
/// initialized, and `d` and the 64 bytes after it are valid for writing.
#[inline(never)]
unsafe fn pattern64(d: *mut MaybeUninit<u8>, offset: usize) {
    if offset >= 16 {
        for k in 0..4 {
            // SAFETY: each move reads 16 bytes that end at or before the
            // 16 it writes: the `offset` initialized bytes before `d`, or
            // bytes an earlier move wrote.
            unsafe { ptr::copy(d.add(16 * k).sub(offset), d.add(16 * k), 16) };
        }
        return;
    }

    // SAFETY: the 16 bytes before `d` are initialized.
    let history = u128::from_le(unsafe { ptr::read_unaligned(d.sub(16).cast::<u128>()) });

    // The first 16 bytes: the last `offset` bytes before `d`, doubled
    // until they fill 16 (each doubling past that repeats the same bytes).
    let mut pattern = history >> (8 * (16 - offset));
    let mut width = offset as u32;
    for _ in 0..4 {
        pattern |= pattern.checked_shl(8 * width).unwrap_or(0);
        width *= 2;
    }

    // Each next 16 bytes start `16 % offset` bytes further into the
    // pattern: rotate it by that much within its period.
    let shift = 16 % offset;
    for k in 0..4 {
        // SAFETY: the 64 bytes from `d` are valid for writing.
        unsafe { ptr::write_unaligned(d.add(16 * k).cast::<u128>(), pattern.to_le()) };
        pattern = (pattern >> (8 * shift)) | (pattern << (8 * (offset - shift)));
    }
}

/// Decodes the elements of `src` from the tag at `p` into the space at
/// `dst`, of which the first `op` bytes are decoded, while
/// [`fast_room`] holds before each round of `UNROLL` elements and
/// `op < op_target`, returning the next tag and the decoded length. It stops
/// before an element it does not handle (see the module documentation): one
/// that may be malformed, or that may lie past what the round may read or
/// write.
///
/// # Safety
///
/// `p < src.len()`, `dst` is valid for writing `dst_len` bytes, of which
/// the first `op` are initialized, and [`fast_room`] holds for
/// `src.len() - p` and `dst_len - op`.
#[inline(always)]
unsafe fn fast_loop_body<const UNROLL: usize, const DEFER: bool>(
    src: &[u8],
    p: usize,
    dst: *mut MaybeUninit<u8>,
    dst_len: usize,
    mut op: usize,
    op_target: usize,
) -> (usize, usize) {
    let base = src.as_ptr();
    let table = &LENGTH_MINUS_OFFSET;

    // A round may start while the pointer past its first tag is at most
    // this, and while its first element starts at most at `op_limit`.
    // SAFETY: `fast_room` holds, so `src.len() >= UNROLL * STEP_READ`.
    let ip_limit = unsafe { base.add(src.len() + 1 - UNROLL * STEP_READ) };
    let op_limit = (dst_len - UNROLL * STEP_WRITE).min(op_target);

    // The move of the last element, done at the next one (if `DEFER`): it
    // starts at `op`, and the element after it at `op + deferred_len`.
    let mut deferred_src: *const MaybeUninit<u8> = ZEROS.as_ptr();
    let mut deferred_len = 0;

    // Past the current tag.
    // SAFETY: `p < src.len()`.
    let mut ip = unsafe { base.add(p + 1) };
    // SAFETY: as above.
    let mut tag = usize::from(unsafe { *base.add(p) });

    'run: loop {
        for _ in 0..UNROLL {
            let old_ip = ip;
            let entry = isize::from(table[tag & 0xFF]);
            let kind = tag & 3;
            let literal_len = tag >> 2;
            let is_literal = kind == 0;

            // SAFETY: at most 65 bytes past the tag at `old_ip - 1`, where
            // `fast_room` holds for this round: its tags are at most
            // `61 * (UNROLL - 1)` bytes after the round's first.
            let (next_literal, next_copy, offset_bytes, past_literal, past_copy) = unsafe {
                (
                    *old_ip.add(1 + literal_len),
                    *old_ip.add(kind),
                    ptr::read_unaligned(old_ip.cast::<u32>()),
                    old_ip.add(2 + literal_len),
                    old_ip.add(1 + kind),
                )
            };
            tag = usize::from(select_unpredictable(is_literal, next_literal, next_copy));
            ip = select_unpredictable(is_literal, past_literal, past_copy);

            let mask = (OFFSET_MASKS >> (16 * kind)) as u32 & 0xFFFF;
            let extracted = (u32::from_le(offset_bytes) & mask) as isize;
            let len = (entry & 0xFF) as usize;
            let len_minus_offset = entry - extracted;

            if entry > extracted {
                // A long literal or a copy with a 4-byte offset.
                if len & 0x80 != 0 {
                    ip = old_ip;
                    break 'run;
                }

                // A copy that overlaps its output, or with offset 0.
                if DEFER {
                    // SAFETY: as in the move below, one element earlier.
                    unsafe { move64(dst.add(op), deferred_src, deferred_len) };
                    op += deferred_len;
                    deferred_src = ZEROS.as_ptr();
                    deferred_len = 0;
                }

                // `pattern64` reads the 16 bytes before `op` for an offset
                // below 16: the first few such copies of a block take the
                // exact path.
                let offset = (len as isize - len_minus_offset) as usize;
                if offset == 0 || offset > op || op < 16 {
                    ip = old_ip;
                    break 'run;
                }

                // SAFETY: `0 < offset < len <= 64`, and `offset <= op` and
                // `16 <= op`: the bytes before `op` that `pattern64` reads
                // are decoded, and `fast_room` covers 64 bytes from `op`.
                unsafe { pattern64(dst.add(op), offset) };
                op += len;
                continue;
            }

            // Where the element's source starts: the decoded output, for a
            // copy (a literal's is 256 bytes before it, and unused). Only a
            // copy's start may not be below zero. The sign is tested first,
            // as it is only negative within 256 bytes of the block's start
            // or for a malformed copy; the element type, which mispredicts
            // as a branch, only then.
            let at = op + deferred_len;
            let from = at as isize + len_minus_offset - len as isize;
            if from < 0 && is_copy_before_start(is_literal) {
                ip = old_ip;
                break 'run;
            }

            let from = select_unpredictable(
                is_literal,
                old_ip.cast::<MaybeUninit<u8>>(),
                dst.cast_const().wrapping_offset(from),
            );

            // SAFETY: `fast_room` covers 64 bytes from `op` and from `at`.
            // A literal reads at most 64 input bytes after its tag. A copy
            // reads from `from >= 0`, at least `len` bytes before `at`, so
            // at most 63 bytes past `at`, and its first `len` bytes are
            // decoded: if deferred, the element before it is moved first.
            unsafe {
                if DEFER {
                    move64(dst.add(op), deferred_src, deferred_len);
                    op += deferred_len;
                    deferred_src = from;
                    deferred_len = len;
                } else {
                    move64(dst.add(op), from, len);
                    op += len;
                }
            }
        }

        if ip > ip_limit || op + deferred_len > op_limit {
            break;
        }
    }

    if DEFER {
        // SAFETY: as in the loop.
        unsafe { move64(dst.add(op), deferred_src, deferred_len) };
        op += deferred_len;
    }

    // SAFETY: `ip` is past a tag of `src`.
    let past = unsafe { ip.offset_from_unsigned(base) };
    (past - 1, op)
}

#[inline(never)]
unsafe fn fast_loop_portable<const UNROLL: usize, const DEFER: bool>(
    src: &[u8],
    p: usize,
    dst: *mut MaybeUninit<u8>,
    dst_len: usize,
    op: usize,
    op_target: usize,
) -> (usize, usize) {
    // SAFETY: forwarded from caller.
    unsafe { fast_loop_body::<UNROLL, DEFER>(src, p, dst, dst_len, op, op_target) }
}

/// AVX2-compiled specialization of [`fast_loop_body`] so 32-byte moves emit
/// single `vmovdqu ymm` operations and VEX shifts.
///
/// # Safety
/// The CPU must support AVX2, and all [`fast_loop_body`] preconditions must hold.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn fast_loop_avx2<const UNROLL: usize, const DEFER: bool>(
    src: &[u8],
    p: usize,
    dst: *mut MaybeUninit<u8>,
    dst_len: usize,
    op: usize,
    op_target: usize,
) -> (usize, usize) {
    // SAFETY: AVX2 is active and caller guarantees `fast_loop_body` preconditions.
    unsafe { fast_loop_body::<UNROLL, DEFER>(src, p, dst, dst_len, op, op_target) }
}

/// Whether an element whose source would start before the output is a
/// copy, which [`fast_loop`] does not handle. Out of line and cold, so
/// that the compiler cannot test the element type before the sign.
#[cold]
#[inline(never)]
fn is_copy_before_start(is_literal: bool) -> bool {
    !is_literal
}

/// Decodes the element at the tag at `r` into `dst`, of which the first
/// `w` bytes are decoded, writing exactly its bytes, and returns the next
/// tag and the decoded length.
#[cold]
#[inline(never)]
fn slow_tag(
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    r: usize,
    w: usize,
) -> Result<(usize, usize), String> {
    let tag = src[r];
    let mut r = r + 1;
    let c = usize::from(tag >> 2);
    let room = dst.len() - w;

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
        let from = &src[r..r + len];
        let to = &mut dst[w..w + len];
        // SAFETY: both are `len` bytes long; `src` is borrowed shared and
        // `dst` exclusively, so they do not overlap.
        unsafe { ptr::copy_nonoverlapping(from.as_ptr(), to.as_mut_ptr().cast::<u8>(), len) };
        return Ok((r + len, w + len));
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

    if offset == 0 || offset > w {
        return Err(format!("a copy from {offset} bytes back at byte {w}"));
    }

    if len > room {
        return Err(format!("a copy of {len} bytes past the end"));
    }

    if offset >= len {
        dst.copy_within(w - offset..w - offset + len, w);
    } else {
        for i in w..w + len {
            dst[i] = dst[i - offset];
        }
    }

    Ok((r, w + len))
}
