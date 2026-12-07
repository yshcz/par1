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
use par1_kernel::utf8::{validate_masked_u32, validate_run};

/// High-bit mask covering the 12 inline byte positions (`bits 32..128`) of a
/// `BinaryView` / `Utf8View` `u128` whose length is `<= 12`.
///
/// `(view & INLINE_HIGH_MASK) == 0` holds if and only if every byte of the
/// inline string is 7-bit ASCII (`< 0x80`).
pub(super) const INLINE_HIGH_MASK: u128 = 0x8080_8080_8080_8080_8080_8080_0000_0000;

/// Error returned when strict UTF-8 validation fails on a string column.
pub(crate) fn invalid_utf8() -> ParquetError {
    ParquetError::General("invalid UTF-8 in string column".to_string())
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

/// Accumulates physically contiguous PLAIN byte-array values for batched UTF-8
/// validation without ever touching unselected gaps.
pub(crate) struct Utf8Run<const N: usize = 64> {
    span: Option<(usize, usize)>,
    masked_prefixes: [usize; N],
    num_masked_prefixes: usize,
}

impl<const N: usize> Default for Utf8Run<N> {
    #[inline]
    fn default() -> Self {
        Self {
            span: None,
            masked_prefixes: [0; N],
            num_masked_prefixes: 0,
        }
    }
}

impl<const N: usize> Utf8Run<N> {
    #[inline]
    pub(crate) fn flush(&mut self, data: &[u8]) -> Result<()> {
        if let Some((start, end)) = self.span.take() {
            let nm = std::mem::take(&mut self.num_masked_prefixes);
            let ok = if nm == 0 {
                validate_run(&data[start..end])
            } else {
                validate_masked_u32(&data[start..end], &self.masked_prefixes[..nm])
            };
            if !ok {
                return Err(invalid_utf8());
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn push(
        &mut self,
        data: &[u8],
        prefix_pos: usize,
        val_start: usize,
        val_end: usize,
        high_prefix: bool,
    ) -> Result<()> {
        if let Some((run_start, run_end)) = self.span
            && prefix_pos == run_end
        {
            if high_prefix {
                if self.num_masked_prefixes == N {
                    self.flush(data)?;
                    self.span = Some((val_start, val_end));
                    return Ok(());
                }
                self.masked_prefixes[self.num_masked_prefixes] = prefix_pos - run_start;
                self.num_masked_prefixes += 1;
            }
            self.span = Some((run_start, val_end));
            return Ok(());
        }
        self.flush(data)?;
        self.span = Some((val_start, val_end));
        Ok(())
    }
}

#[cfg(debug_assertions)]
impl<const N: usize> Drop for Utf8Run<N> {
    fn drop(&mut self) {
        debug_assert!(
            self.span.is_none() || std::thread::panicking(),
            "Utf8Run dropped with unflushed UTF-8 span"
        );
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
