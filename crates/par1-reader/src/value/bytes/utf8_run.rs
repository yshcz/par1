//! Staged scattered UTF-8 validation with Conditional-NUL Boundary Isolation
//! ([`StagedUtf8`]).
//!
//! Concatenating scattered strings into a contiguous L1-resident staging buffer
//! (or a `DirectPack` output arena) and appending a `0x00` separator byte only
//! when a string ends with a non-ASCII byte (`>= 0x80`) mathematically
//! guarantees that no incomplete multi-byte UTF-8 sequence can ever heal across
//! adjacent string boundaries, while incurring zero separator overhead on
//! ASCII-ending strings and enabling bulk SIMD validation across gaps.

use std::mem::MaybeUninit;
use std::ptr;

use par1_format::errors::{ParquetError, Result};
use par1_kernel::plain::decode_bytes::view_of;
use par1_kernel::utf8::validate_run;

use crate::value::reserve;

/// High-bit mask covering the 12 inline byte positions (`bits 32..128`) of a
/// `BinaryView` / `Utf8View` `u128` whose length is `<= 12`.
///
/// `(view & INLINE_HIGH_MASK) == 0` holds if and only if every byte of the
/// inline string is 7-bit ASCII (`< 0x80`).
pub(super) const INLINE_HIGH_MASK: u128 = 0x8080_8080_8080_8080_8080_8080_0000_0000;

/// Error returned when strict UTF-8 validation fails on a string column.
pub(crate) fn invalid_utf8() -> ParquetError {
    ParquetError::general("invalid UTF-8 in string column")
}

/// Error returned when replacing invalid UTF-8 with `U+FFFD` expands a value
/// past the array offset limit named by `of`.
#[cold]
pub(super) fn utf8_replace_overflow(bytes: usize, of: &str) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "replacing invalid UTF-8 makes a value of {bytes} bytes, past the {of}"
    ))
}

/// Feeds the valid slices of `value` with every maximal invalid UTF-8 subpart
/// substituted by `U+FFFD` in order to `put`, matching `String::from_utf8_lossy`.
fn replaced(value: &[u8], mut put: impl FnMut(&[u8])) {
    let mut repl = [0u8; 4];
    let repl = char::REPLACEMENT_CHARACTER
        .encode_utf8(&mut repl)
        .as_bytes();
    for chunk in value.utf8_chunks() {
        put(chunk.valid().as_bytes());
        if !chunk.invalid().is_empty() {
            put(repl);
        }
    }
}

/// Byte length of `value` after replacing invalid UTF-8 sequences with `U+FFFD`.
#[cold]
pub(super) fn replaced_len(value: &[u8]) -> usize {
    let mut len = 0;
    replaced(value, |piece| len += piece.len());
    len
}

/// Appends the `len` UTF-8-repaired bytes of `value` to `out`.
#[cold]
pub(super) fn write_replaced(value: &[u8], len: usize, out: &mut Vec<u8>) -> Result<()> {
    reserve(out, len)?;
    replaced(value, |piece| out.extend_from_slice(piece));
    Ok(())
}

/// Builds an inline 16-byte view word for `value`, whose repaired UTF-8 length
/// is at most 12 bytes.
#[cold]
pub(super) fn inline_replaced(value: &[u8]) -> u128 {
    let (mut buf, mut len) = ([0u8; 12], 0);
    replaced(value, |piece| {
        buf[len..len + piece.len()].copy_from_slice(piece);
        len += piece.len();
    });
    view_of(&buf[..len], 0, 0)
}

/// 4 KiB L1-resident staging buffer batching scattered non-ASCII strings with
/// Conditional-NUL Boundary Isolation so [`validate_run`] runs in bulk SIMD
/// chunks across unselected gaps.
///
/// Strings of at least [`Self::DIRECT_THRESHOLD`] bytes flush any prior staged
/// bytes and validate directly in place without copying.
pub(crate) struct StagedUtf8 {
    buf: [MaybeUninit<u8>; Self::CAP],
    len: usize,
}

impl Default for StagedUtf8 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl StagedUtf8 {
    /// Staging buffer capacity in bytes (fits inside L1D cache).
    pub(crate) const CAP: usize = 4096;

    /// Strings at least this long already amortize SIMD [`validate_run`]
    /// directly without copying into the staging buffer.
    const DIRECT_THRESHOLD: usize = 1024;

    /// Creates an empty staging buffer without zero-initializing its 4 KiB
    /// backing array.
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            buf: [MaybeUninit::uninit(); Self::CAP],
            len: 0,
        }
    }

    /// Runs `f` with a fresh staging buffer, flushing when `enabled` even if
    /// `f` returned `Err` so an earlier invalid UTF-8 value takes precedence
    /// over a later framing, level, decompression, or emit error.
    #[inline]
    pub(crate) fn scope<R>(enabled: bool, f: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        let mut staged = Self::new();
        let result = f(&mut staged);
        if enabled {
            staged.flush()?;
        }
        result
    }

    /// Validates and clears any accumulated staged bytes.
    #[inline]
    pub(crate) fn flush(&mut self) -> Result<()> {
        if self.len > 0 {
            let len = std::mem::replace(&mut self.len, 0);
            // SAFETY: `self.buf[..len]` was strictly initialized by `push`
            // writes before `self.len` was advanced.
            let slice = unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast::<u8>(), len) };
            if !validate_run(slice) {
                return Err(invalid_utf8());
            }
        }
        Ok(())
    }

    /// Appends `slice` for strict UTF-8 validation using Conditional-NUL
    /// Boundary Isolation, flushing automatically when full or when `slice` is
    /// large enough to validate directly in place.
    #[inline]
    pub(crate) fn push(&mut self, slice: &[u8]) -> Result<()> {
        let n = slice.len();
        if n == 0 {
            return Ok(());
        }
        if n >= Self::DIRECT_THRESHOLD {
            self.flush()?;
            if !validate_run(slice) {
                return Err(invalid_utf8());
            }
            return Ok(());
        }
        let need_nul = slice[n - 1] >= 0x80;
        let need = n + usize::from(need_nul);
        if self.len + need > Self::CAP {
            self.flush()?;
        }
        // SAFETY: `need <= DIRECT_THRESHOLD < Self::CAP`, and after the flush
        // check above `self.len + need <= Self::CAP`. `slice` and `self.buf`
        // are non-overlapping because `&mut self` grants unique access.
        unsafe {
            ptr::copy_nonoverlapping(
                slice.as_ptr(),
                self.buf.as_mut_ptr().add(self.len).cast::<u8>(),
                n,
            );
        }
        self.len += n;
        if need_nul {
            self.buf[self.len].write(0);
            self.len += 1;
        }
        Ok(())
    }
}

#[cfg(debug_assertions)]
impl Drop for StagedUtf8 {
    fn drop(&mut self) {
        debug_assert!(
            self.len == 0 || std::thread::panicking(),
            "StagedUtf8 dropped with unflushed UTF-8 bytes"
        );
    }
}
