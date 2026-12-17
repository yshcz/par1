//! `ZSTD` one-shot and resumable streaming decompression directly into
//! uninitialized memory.

use std::mem::MaybeUninit;

use super::Dst;

/// Standard ZSTD frame magic number (little-endian).
const ZSTD_FRAME_MAGIC: u32 = 0xFD2F_B528;

/// Uninitialised output space for zstd.
struct ZstdOut<'a> {
    buf: &'a mut [MaybeUninit<u8>],
    filled: usize,
}

// SAFETY: the pointer and capacity are those of `buf`, which is borrowed
// mutably for the life of `self` and never changes; `as_slice` covers only
// the first `filled` bytes, which `filled_until` is promised are
// initialized.
#[expect(
    unsafe_code,
    reason = "implements zstd_safe::WriteBuf for zero-copy decompression into MaybeUninit"
)]
unsafe impl zstd::zstd_safe::WriteBuf for ZstdOut<'_> {
    fn as_slice(&self) -> &[u8] {
        let filled = self.filled.min(self.buf.len());

        // SAFETY: [invariant] the first `filled` bytes are initialized.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast::<u8>(), filled) }
    }

    fn capacity(&self) -> usize {
        self.buf.len()
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.buf.as_mut_ptr().cast::<u8>()
    }

    unsafe fn filled_until(&mut self, n: usize) {
        self.filled = n;
    }
}

/// Summary extracted by a single pass over all ZSTD frame headers in a page.
pub(super) struct ZstdFrames {
    /// Whether any ZSTD frame in the input sets `Content_Checksum_flag`.
    pub(super) has_content_checksum: bool,
}

/// Validates that the content sizes recorded in ZSTD frame headers add up to
/// `len` (or at most to it, if a frame records none) and detects whether any
/// frame carries a content checksum, in one frame-header walk.
pub(super) fn check_frames(input: &[u8], len: usize) -> Result<ZstdFrames, String> {
    let mut rest = input;
    let mut recorded = 0u64;
    let mut all_recorded = true;
    let mut has_content_checksum = false;
    while !rest.is_empty() {
        if rest.len() >= 5
            && u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]) == ZSTD_FRAME_MAGIC
            && (rest[4] & 0x04 != 0)
        {
            has_content_checksum = true;
        }
        let size = zstd::zstd_safe::get_frame_content_size(rest)
            .map_err(|_| "invalid zstd frame header".to_string())?;
        let frame_len = zstd::zstd_safe::find_frame_compressed_size(rest)
            .map_err(|e| format!("invalid zstd frame: {}", zstd::zstd_safe::get_error_name(e)))?;
        match size {
            Some(size) => recorded = recorded.saturating_add(size),
            None => all_recorded = false,
        }

        if recorded > len as u64 {
            return Err(format!("the frames hold at least {recorded} bytes"));
        }

        rest = rest
            .get(frame_len.max(1)..)
            .ok_or("invalid zstd frame length")?;
    }

    if all_recorded && recorded != len as u64 {
        return Err(format!("the frames hold {recorded} bytes"));
    }

    Ok(ZstdFrames {
        has_content_checksum,
    })
}

/// Called after [`check_frames`].
pub(super) fn decompress_zstd(
    context: &mut zstd::zstd_safe::DCtx<'static>,
    input: &[u8],
    dst: &mut Dst<'_>,
) -> Result<(), String> {
    let len = dst.len();
    let mut out = ZstdOut {
        buf: dst.uninit_mut(),
        filled: 0,
    };

    context
        .reset(zstd::zstd_safe::ResetDirective::SessionAndParameters)
        .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;
    let written = context
        .decompress(&mut out, input)
        .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;

    let filled = out.filled;

    // SAFETY: [local] zstd marked the first `filled` bytes written.
    #[expect(
        unsafe_code,
        reason = "commits byte count initialized by zstd decompression"
    )]
    unsafe {
        dst.assume_init(filled);
    }

    if written != len || filled != len {
        return Err(format!("decompresses to {written} bytes"));
    }

    Ok(())
}

/// Resumable ZSTD streaming decompression directly into pinned uninitialized
/// memory using `ZSTD_d_stableOutBuffer` (`DParameter::StableOutBuffer(true)`).
///
/// # Caller Invariants
///
/// `dst.as_mut_ptr()` and `dst.len()` MUST remain identical across every call
/// for the lifetime of the stream, and bytes in `dst[..*w]` MUST never be
/// modified by the caller (`DecompressStream` enforces both via exclusive
/// ownership of its backing `SegmentBuf`). Passing the full stable buffer with
/// `pos = *w` allows libzstd to reference `dst[..*w]` directly as its sliding
/// history window, eliminating internal output ring-buffer allocation and
/// double-copying on multi-block pages while `next_hint`-driven input stepping
/// preserves single-block incremental streaming when `target < total`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal zstd stream helper updating state fields in place"
)]
pub(super) fn fill_zstd(
    dctx: &mut zstd::zstd_safe::DCtx<'static>,
    started: &mut bool,
    next_hint: &mut usize,
    input: &[u8],
    r: &mut usize,
    w: &mut usize,
    done: &mut bool,
    dst: &mut [MaybeUninit<u8>],
    target: usize,
) -> Result<(), String> {
    if !*started {
        dctx.reset(zstd::zstd_safe::ResetDirective::SessionAndParameters)
            .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;
        dctx.set_parameter(zstd::zstd_safe::DParameter::StableOutBuffer(true))
            .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;
        *started = true;
        *next_hint = 0;
    }

    let total = dst.len();
    let target = target.min(total);

    while !*done && (*w < target || target == total) {
        let rem_in = input.len() - *r;
        let step_in = if target == total {
            rem_in
        } else if *next_hint > 0 {
            (*next_hint).min(rem_in)
        } else {
            // Frame start: 5 bytes suffice for libzstd to parse the 4-byte
            // magic + frame header descriptor and return the exact remaining
            // frame header plus first 3-byte block header size.
            5usize.min(rem_in)
        };
        let mut zout = ZstdOut {
            buf: dst,
            filled: *w,
        };
        let mut out_buf = zstd::zstd_safe::OutBuffer::around_pos(&mut zout, *w);
        let mut in_buf = zstd::zstd_safe::InBuffer::around(&input[*r..*r + step_in]);

        let hint = dctx
            .decompress_stream(&mut out_buf, &mut in_buf)
            .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;
        let new_w = out_buf.pos();
        let produced = new_w - *w;
        let consumed = in_buf.pos();
        *r += consumed;
        *w = new_w;
        *next_hint = hint;

        if *r == input.len() {
            if hint == 0 {
                if *w != total {
                    return Err(format!("decompresses to {} bytes", *w));
                }
                *done = true;
                break;
            }
            if produced == 0 && consumed == 0 {
                if *w >= target && target < total {
                    break;
                }
                return Err(if *w == total {
                    format!("decompresses to more than {total} bytes")
                } else {
                    "truncated zstd frame".to_string()
                });
            }
        } else if produced == 0 && consumed == 0 {
            if *w >= target && target < total {
                break;
            }
            return Err(format!("decompresses to more than {total} bytes"));
        }
    }

    Ok(())
}
