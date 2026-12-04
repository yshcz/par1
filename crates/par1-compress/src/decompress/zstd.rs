//! `ZSTD` one-shot decompression directly into uninitialized memory.

use std::mem::MaybeUninit;

use super::Dst;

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

/// The content sizes the frames record in their headers must add up to
/// `len` (or at most to it, if a frame records none). Finding each next
/// frame walks the block headers of the one before.
pub(super) fn check_zstd_len(input: &[u8], len: usize) -> Result<(), String> {
    let mut rest = input;
    let mut recorded = 0u64;
    let mut all_recorded = true;
    while !rest.is_empty() {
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

    Ok(())
}

/// Called after [`check_zstd_len`].
pub(super) fn decompress_zstd(
    context: &mut zstd::bulk::Decompressor<'static>,
    input: &[u8],
    dst: &mut Dst<'_>,
) -> Result<(), String> {
    let len = dst.len();
    let mut out = ZstdOut {
        buf: dst.uninit_mut(),
        filled: 0,
    };

    let written = context
        .decompress_to_buffer(input, &mut out)
        .map_err(|e| e.to_string())?;

    let filled = out.filled;

    // SAFETY: zstd marked the first `filled` bytes written.
    unsafe { dst.assume_init(filled) };

    if written != len || filled != len {
        return Err(format!("decompresses to {written} bytes"));
    }

    Ok(())
}
