//! Safe `ZSTD` frame-header validation, one-shot driver, and resumable
//! streaming driver built on [`Dst`] and [`ZstdStreamBuf`].

use super::window::{Dst, ZstdCtx, ZstdStreamBuf};

/// Standard ZSTD frame magic number (little-endian).
const ZSTD_FRAME_MAGIC: u32 = 0xFD2F_B528;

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
pub(super) fn decompress(
    context: &mut ZstdCtx,
    input: &[u8],
    dst: &mut Dst<'_>,
) -> Result<(), String> {
    let len = dst.len();
    let written = dst
        .decompress_zstd(context, input)
        .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;

    if written != len {
        return Err(format!("decompresses to {written} bytes"));
    }
    if !dst.is_init() {
        return Err("the page was not filled".to_string());
    }

    Ok(())
}

/// Resumable ZSTD streaming decompression driving [`ZstdStreamBuf`] with
/// `next_hint`-sized input steps so partial prefix reads stop after decoding
/// the required blocks.
pub(super) fn fill(
    ctx: &mut ZstdCtx,
    next_hint: &mut usize,
    input: &[u8],
    r: &mut usize,
    done: &mut bool,
    buf: &mut ZstdStreamBuf<'_>,
    target: usize,
) -> Result<(), String> {
    let total = buf.values_len();
    let target = target.min(total);

    while !*done && (buf.written() < target || target == total) {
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

        let (consumed, produced, hint) = buf.step(ctx, &input[*r..*r + step_in])?;
        *r += consumed;
        *next_hint = hint;
        let w = buf.written();

        if *r == input.len() {
            if hint == 0 {
                if w != total {
                    return Err(format!("decompresses to {w} bytes"));
                }
                *done = true;
                break;
            }
            if produced == 0 && consumed == 0 {
                if w >= target && target < total {
                    break;
                }
                return Err(if w == total {
                    format!("decompresses to more than {total} bytes")
                } else {
                    "truncated zstd frame".to_string()
                });
            }
        } else if produced == 0 && consumed == 0 {
            if w >= target && target < total {
                break;
            }
            return Err(format!("decompresses to more than {total} bytes"));
        }
    }

    Ok(())
}
