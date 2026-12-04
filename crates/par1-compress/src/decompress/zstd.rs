//! `ZSTD` one-shot and resumable streaming decompression directly into
//! uninitialized memory.

use std::mem::MaybeUninit;

use super::Dst;
use super::stream::ZSTD_TILE_BYTES;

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
unsafe impl zstd::zstd_safe::WriteBuf for ZstdOut<'_> {
    fn as_slice(&self) -> &[u8] {
        let filled = self.filled.min(self.buf.len());

        // SAFETY: the first `filled` bytes are initialized.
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
        .reset(zstd::zstd_safe::ResetDirective::SessionOnly)
        .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;
    let written = context
        .decompress(&mut out, input)
        .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;

    let filled = out.filled;

    // SAFETY: zstd marked the first `filled` bytes written.
    unsafe { dst.assume_init(filled) };

    if written != len || filled != len {
        return Err(format!("decompresses to {written} bytes"));
    }

    Ok(())
}

/// Resumable ZSTD streaming decompression directly into uninitialized memory.
#[expect(
    clippy::too_many_arguments,
    reason = "internal zstd stream helper updating state fields in place"
)]
pub(super) fn fill_zstd(
    dctx: &mut zstd::zstd_safe::DCtx<'static>,
    started: &mut bool,
    input: &[u8],
    r: &mut usize,
    w: &mut usize,
    done: &mut bool,
    dst: &mut [MaybeUninit<u8>],
    target: usize,
) -> Result<(), String> {
    if !*started {
        dctx.reset(zstd::zstd_safe::ResetDirective::SessionOnly)
            .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;
        *started = true;
    }

    let total = dst.len();
    let target = target.min(total);

    while !*done && (*w < target || target == total) {
        // Offer at least one full ZSTD block (128 KiB) of output space so
        // libzstd can write directly into `dst` instead of copying through its
        // internal ring buffer, while still stopping after the block covering
        // `target`.
        let out_limit = target.max((*w).saturating_add(ZSTD_TILE_BYTES)).min(total);
        let mut zout = ZstdOut {
            buf: &mut dst[*w..out_limit],
            filled: 0,
        };
        let mut out_buf = zstd::zstd_safe::OutBuffer::around(&mut zout);
        let mut in_buf = zstd::zstd_safe::InBuffer::around(&input[*r..]);

        let hint = dctx
            .decompress_stream(&mut out_buf, &mut in_buf)
            .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;
        let produced = out_buf.pos();
        let consumed = in_buf.pos();
        *r += consumed;
        *w += produced;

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
