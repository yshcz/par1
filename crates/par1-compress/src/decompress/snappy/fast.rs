//! Branchless wild-copy Snappy decompression fast loop.
//!
//! Runs Google Snappy's `DecompressBranchless` inner loop away from buffer ends
//! (guarded by [`fast_room`]), keeping the unrolled `aarch64` deferred-move
//! path and `x86_64` AVX2 register budget intact. Handles short literals
//! (`1..=60` bytes), inline 1-byte-extra literals (`1..=256` bytes), and 1- or
//! 2-byte-offset copies (including overlapping copies via `pattern64` once
//! `op >= 16`); longer literals, 4-byte-offset copies, early overlapping
//! copies, boundary elements, and malformed inputs exit to [`super::slow_tag`].

use std::hint::select_unpredictable;
use std::mem::MaybeUninit;
use std::ptr;

use super::super::isa::SimdToken;
use super::super::pattern::pattern64;
use super::super::window::MatchWindow;

/// The input bytes a step of [`fast_loop_body`] may read from its tag on: the
/// tag, then at most 64 bytes of a literal (a literal of 60 bytes moves 64)
/// or, for a long literal, the 64 bytes after a tag that would follow it.
const STEP_READ: usize = 66;

/// The output bytes a step of [`fast_loop_body`] may write from where its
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

/// Whether [`fast_loop_body`] may decode `UNROLL` elements from a tag with
/// `input` bytes from it on and `output` bytes from where its element
/// starts on.
#[inline(always)]
pub(super) fn fast_room<const UNROLL: usize>(input: usize, output: usize) -> bool {
    // The tags of a round are at most 61 bytes apart, and the elements at
    // most 64 bytes.
    input >= UNROLL * STEP_READ && output >= UNROLL * STEP_WRITE
}

/// Runs the margin-checked Snappy fast loop into `win` when sufficient input
/// and output slack remain, returning the updated input offset `r` or `None`
/// when `fast_room` does not hold.
#[inline(always)]
pub(super) fn run_fast_loop<const UNROLL: usize, const DEFER: bool>(
    simd: SimdToken,
    src: &[u8],
    r: usize,
    win: &mut MatchWindow<'_>,
    target: usize,
) -> Option<usize> {
    const { assert!(UNROLL > 0) };
    let src_rem = src.len().checked_sub(r)?;
    if !fast_room::<UNROLL>(src_rem, win.remaining()) {
        return None;
    }
    let target = target.min(win.len());
    // SAFETY: [local] `fast_room` holds at `r < src.len()` and `win.remaining()`,
    // `win` guarantees `dst[..w]` is initialized, `simd` witnessed runtime AVX2
    // detection, and `fast_loop_body` writes strictly at offsets `>= w` and
    // returns `w <= next_w <= dst_len` with `dst[..next_w]` initialized.
    #[expect(unsafe_code, reason = "enters margin-checked Snappy fast loop")]
    let next_r = unsafe {
        win.with_raw_tail(|dst, dst_len, w| {
            #[cfg(target_arch = "x86_64")]
            let (next_r, next_w) = if simd.has_avx2() {
                fast_loop_avx2::<UNROLL, DEFER>(src, r, dst, dst_len, w, target)
            } else {
                fast_loop_portable::<UNROLL, DEFER>(src, r, dst, dst_len, w, target)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let (next_r, next_w) = {
                let _ = simd;
                fast_loop_portable::<UNROLL, DEFER>(src, r, dst, dst_len, w, target)
            };
            (next_w, next_r)
        })
    };
    Some(next_r)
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
#[expect(unsafe_code, reason = "wild 32/64-byte move inside Snappy fast loop")]
unsafe fn move64(dst: *mut MaybeUninit<u8>, src: *const MaybeUninit<u8>, len: usize) {
    // SAFETY: [caller] as the caller promises. `ptr::copy` allows overlap: a
    // copy of `len` bytes from at least `len` bytes back reads its own output
    // only past `len`, where it writes scratch.
    unsafe {
        ptr::copy(src, dst, 32);
        if len > 32 {
            ptr::copy(src.add(32), dst.add(32), 32);
        }
    }
}

/// Portable specialization copying a `1..=256`-byte inline Snappy literal in
/// 32-byte wild chunks.
///
/// Kept out of line (`#[inline(never)]`) so `fast_loop_body`'s outer `'run`
/// loop has loop depth 1; nesting a `while` loop directly inside `'run` causes
/// LLVM's greedy register allocator to weight the inner loop 10x higher and
/// spill `'run`'s hot registers (`op`, `deferred_src`, `deferred_len`) on
/// x86_64.
///
/// # Safety
///
/// `1 <= lit_len <= 256`, `lit_u8` has `lit_len + 32` readable initialized
/// bytes, `dst` has `lit_len + 32` writable bytes, and `lit_u8` and `dst` do
/// not overlap.
#[inline(never)]
#[expect(
    unsafe_code,
    reason = "portable specialization of wild Snappy literal copy"
)]
unsafe fn copy_long_literal_portable(lit_u8: *const u8, dst: *mut MaybeUninit<u8>, lit_len: usize) {
    // SAFETY: [caller] forwarded from caller.
    unsafe { copy_long_literal_body(lit_u8, dst, lit_len) }
}

/// AVX2 specialization copying a `1..=256`-byte inline Snappy literal in
/// 32-byte wild chunks.
///
/// # Safety
///
/// The CPU must support AVX2, `1 <= lit_len <= 256`, `lit_u8` has
/// `lit_len + 32` readable initialized bytes, `dst` has `lit_len + 32`
/// writable bytes, and `lit_u8` and `dst` do not overlap.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[expect(
    unsafe_code,
    reason = "AVX2 specialization of wild Snappy literal copy"
)]
unsafe fn copy_long_literal_avx2(lit_u8: *const u8, dst: *mut MaybeUninit<u8>, lit_len: usize) {
    // SAFETY: [caller] AVX2 is active and caller guarantees preconditions.
    unsafe { copy_long_literal_body(lit_u8, dst, lit_len) }
}

#[inline(always)]
#[expect(
    unsafe_code,
    reason = "wild 32-byte non-overlapping Snappy literal copy"
)]
unsafe fn copy_long_literal_body(lit_u8: *const u8, dst: *mut MaybeUninit<u8>, lit_len: usize) {
    let lit_src = lit_u8.cast::<MaybeUninit<u8>>();
    let mut copied = 0usize;
    while copied < lit_len {
        // SAFETY: [caller] caller guarantees `lit_len + 32` readable bytes at
        // `lit_u8` and `lit_len + 32` writable bytes at `dst`, non-overlapping.
        unsafe {
            ptr::copy_nonoverlapping(lit_src.add(copied), dst.add(copied), 32);
        }
        copied += 32;
    }
}

/// Dispatches wild 32-byte-chunk copy of a `1..=256`-byte inline Snappy
/// literal.
///
/// # Safety
///
/// `1 <= lit_len <= 256`, `lit_u8` has `lit_len + 32` readable initialized
/// bytes, `dst` has `lit_len + 32` writable bytes, `lit_u8` and `dst` do not
/// overlap, and AVX2 is supported when `AVX2 == true` on `x86_64`.
#[inline(always)]
#[expect(unsafe_code, reason = "dispatches wild Snappy literal copy")]
unsafe fn copy_long_literal<const AVX2: bool>(
    lit_u8: *const u8,
    dst: *mut MaybeUninit<u8>,
    lit_len: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if AVX2 {
        // SAFETY: [caller] forwarded from caller.
        return unsafe { copy_long_literal_avx2(lit_u8, dst, lit_len) };
    }
    // SAFETY: [caller] forwarded from caller.
    unsafe { copy_long_literal_portable(lit_u8, dst, lit_len) }
}

/// Decodes the elements of `src` from the tag at `p` into the space at
/// `dst`, of which the first `op` bytes are decoded, while
/// [`fast_room`] holds before each round of `UNROLL` elements and
/// `op < op_target`, returning the next tag and the decoded length. It stops
/// before any element it does not handle (2..=4-byte-extra literals,
/// 4-byte-offset copies, early overlapping copies with `op < 16`, malformed
/// offsets, or elements that would exceed the round's read/write margins).
///
/// # Safety
///
/// `p < src.len()`, `dst` is valid for writing `dst_len` bytes, of which
/// the first `op` are initialized, and [`fast_room`] holds for
/// `src.len() - p` and `dst_len - op`. When `AVX2` is true on `x86_64`, the
/// CPU must support AVX2.
#[inline(always)]
#[expect(unsafe_code, reason = "wild-copy Snappy decompression fast loop")]
unsafe fn fast_loop_body<const UNROLL: usize, const DEFER: bool, const AVX2: bool>(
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
    // SAFETY: [caller] `fast_room` holds, so `src.len() >= UNROLL * STEP_READ`.
    let ip_limit = unsafe { base.add(src.len() + 1 - UNROLL * STEP_READ) };
    let op_limit = (dst_len - UNROLL * STEP_WRITE).min(op_target);

    // The move of the last element, done at the next one (if `DEFER`): it
    // starts at `op`, and the element after it at `op + deferred_len`.
    let mut deferred_src: *const MaybeUninit<u8> = ZEROS.as_ptr();
    let mut deferred_len = 0;

    // Past the current tag.
    // SAFETY: [caller] `p < src.len()`.
    let mut ip = unsafe { base.add(p + 1) };
    // SAFETY: [caller] as above.
    let mut tag = usize::from(unsafe { *base.add(p) });

    'run: loop {
        // When `entry > extracted` fires in any unroll lane, exit `'unroll`
        // into a single shared handler below so neither the inline 61..=256B
        // literal loop nor `pattern64` is duplicated `UNROLL` times inside the
        // hot loop (preventing x86_64 register spills and uop-cache bloat).
        let (slow_ip, slow_len, slow_lmo) = 'unroll: {
            for _ in 0..UNROLL {
                let old_ip = ip;
                let entry = isize::from(table[tag & 0xFF]);
                let kind = tag & 3;
                let literal_len = tag >> 2;
                let is_literal = kind == 0;

                // SAFETY: [local] at most 65 bytes past the tag at `old_ip - 1`, where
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
                    break 'unroll (old_ip, len, len_minus_offset);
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

                // SAFETY: [local] `fast_room` covers 64 bytes from `op` and from `at`.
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
                break 'run;
            }
            continue 'run;
        };

        // Shared handler for `entry > extracted`: long literals, 4-byte-offset
        // copies, malformed offset-0 copies, and short overlapping copies.
        if slow_len & 0x80 != 0 {
            // Inline 1-byte-extra literals (`tag == 60 << 2`, length `1..=256`,
            // covering `61..=256B` string literals) using only `ip_limit` and
            // `op_limit` so `base`, `src.len()`, and `dst_len` stay dead inside
            // `'run`.
            // SAFETY: [local] `slow_ip` is one byte past the current element's tag byte,
            // and `fast_room` guarantees `STEP_READ` bytes remain from that tag.
            let cur_tag = unsafe { *slow_ip.sub(1) };
            if cur_tag == (60 << 2) {
                // SAFETY: [local] `slow_ip` lies within `STEP_READ` of the tag.
                let lit_len = usize::from(unsafe { *slow_ip }) + 1;
                let at = op + deferred_len;
                // SAFETY: [local] both `slow_ip` and `ip_limit` lie within `src`.
                let ip_room = unsafe { ip_limit.offset_from(slow_ip) };
                if ip_room >= (lit_len + 2) as isize && op_limit.saturating_sub(at) >= lit_len {
                    if DEFER {
                        // SAFETY: [local] `fast_room` covers 64 bytes from `op`.
                        unsafe { move64(dst.add(op), deferred_src, deferred_len) };
                        op += deferred_len;
                        deferred_src = ZEROS.as_ptr();
                        deferred_len = 0;
                    }
                    // SAFETY: [caller] `ip_room >= lit_len + 2` implies
                    // `(slow_ip - base) + 1 + lit_len + UNROLL * STEP_READ <= src.len()`,
                    // keeping every 32-byte wild read in `src`; `op + lit_len <= op_limit <=
                    // dst_len - UNROLL * STEP_WRITE` keeps every 32-byte wild store in
                    // `dst`. `src` and `dst` do not overlap.
                    unsafe { copy_long_literal::<AVX2>(slow_ip.add(1), dst.add(op), lit_len) };
                    op += lit_len;
                    // SAFETY: [local] `ip_room >= lit_len + 2`, so `next_tag_ptr + 1 <= ip_limit`
                    // (both valid inside `src` and satisfying `fast_room`).
                    let next_tag_ptr = unsafe { slow_ip.add(1 + lit_len) };
                    // SAFETY: [local] `next_tag_ptr < ip_limit <= src_end`.
                    tag = usize::from(unsafe { *next_tag_ptr });
                    // SAFETY: [local] `next_tag_ptr + 1 <= ip_limit <= src_end`.
                    ip = unsafe { next_tag_ptr.add(1) };
                    if op >= op_limit {
                        break 'run;
                    }
                    continue 'run;
                }
            }
            ip = slow_ip;
            break 'run;
        }

        // A copy that overlaps its output, or with offset 0.
        if DEFER {
            // SAFETY: [local] as in the move above, one element earlier.
            unsafe { move64(dst.add(op), deferred_src, deferred_len) };
            op += deferred_len;
            deferred_src = ZEROS.as_ptr();
            deferred_len = 0;
        }

        // `pattern64` reads the 16 bytes before `op` for an offset below 16:
        // the first few such copies of a block take the exact path.
        let offset = (slow_len as isize - slow_lmo) as usize;
        if offset == 0 || offset > op || op < 16 {
            ip = slow_ip;
            break 'run;
        }

        // SAFETY: [caller] `0 < offset < slow_len <= 64`, `offset <= op`, `16 <= op`,
        // and `fast_room` covers 64 bytes from `op`.
        unsafe { pattern64::<AVX2>(dst.add(op), offset) };
        op += slow_len;
        if ip > ip_limit || op > op_limit {
            break 'run;
        }
    }

    if DEFER && deferred_len > 0 {
        // SAFETY: [local] as in the loop.
        unsafe { move64(dst.add(op), deferred_src, deferred_len) };
        op += deferred_len;
    }

    // SAFETY: [local] `ip` is past a tag of `src`.
    let past = unsafe { ip.offset_from_unsigned(base) };
    (past - 1, op)
}

#[inline(never)]
#[expect(
    unsafe_code,
    reason = "portable specialization of wild-copy Snappy fast loop"
)]
pub(super) unsafe fn fast_loop_portable<const UNROLL: usize, const DEFER: bool>(
    src: &[u8],
    p: usize,
    dst: *mut MaybeUninit<u8>,
    dst_len: usize,
    op: usize,
    op_target: usize,
) -> (usize, usize) {
    // SAFETY: [caller] forwarded from caller.
    unsafe { fast_loop_body::<UNROLL, DEFER, false>(src, p, dst, dst_len, op, op_target) }
}

/// AVX2-compiled specialization of [`fast_loop_body`] with minimal 6-argument
/// ABI matching the two-register `(usize, usize)` return convention on x86_64.
///
/// # Safety
/// The CPU must support AVX2, and all [`fast_loop_body`] preconditions must hold.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[expect(
    unsafe_code,
    reason = "AVX2 specialization of wild-copy Snappy fast loop"
)]
pub(super) unsafe fn fast_loop_avx2<const UNROLL: usize, const DEFER: bool>(
    src: &[u8],
    p: usize,
    dst: *mut MaybeUninit<u8>,
    dst_len: usize,
    op: usize,
    op_target: usize,
) -> (usize, usize) {
    // SAFETY: [caller] AVX2 is active and caller guarantees `fast_loop_body` preconditions.
    unsafe { fast_loop_body::<UNROLL, DEFER, true>(src, p, dst, dst_len, op, op_target) }
}

/// Whether an element whose source would start before the output is a
/// copy, which [`fast_loop_body`] does not handle. Out of line and cold, so
/// that the compiler cannot test the element type before the sign.
#[cold]
#[inline(never)]
fn is_copy_before_start(is_literal: bool) -> bool {
    !is_literal
}
