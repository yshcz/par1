//! Lazily initialized 4 KiB staging buffer for batching scattered UTF-8
//! validation into bulk SIMD passes.

use par1_format::errors::Result;

use super::errors::check_utf8_run;

const STAGED_UTF8_CAP: usize = 4096;

#[cold]
#[inline(never)]
fn init_staged_buf(slot: &mut Option<[u8; STAGED_UTF8_CAP]>) -> &mut [u8; STAGED_UTF8_CAP] {
    slot.insert([0; STAGED_UTF8_CAP])
}

/// 4 KiB L1-resident staging buffer that batches scattered non-ASCII strings
/// so bulk SIMD UTF-8 validation runs across multiple values at once.
///
/// Whenever a staged string ends with a non-ASCII byte (`>= 0x80`), a `0x00`
/// separator byte is appended after it so a truncated multi-byte sequence at
/// the end of one value cannot combine with leading continuation bytes of the
/// next value. Strings of at least `DIRECT_THRESHOLD` bytes flush any prior
/// staged bytes and validate directly in place without copying.
///
/// Uses `#[repr(C)]` so `len` stays ahead of the lazily initialized
/// `Option<[u8; 4096]>` buffer, keeping empty-check fast paths in the first
/// cache line and avoiding zeroing the 4 KiB array on entry when unused.
#[repr(C)]
pub struct StagedUtf8 {
    len: usize,
    buf: Option<[u8; STAGED_UTF8_CAP]>,
}

impl Default for StagedUtf8 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl StagedUtf8 {
    /// Staging buffer capacity in bytes (fits inside L1D cache).
    pub const CAP: usize = STAGED_UTF8_CAP;

    /// Strings at least this long already amortize SIMD UTF-8 validation
    /// directly without copying into the staging buffer.
    const DIRECT_THRESHOLD: usize = 1024;

    /// Creates an empty staging buffer without allocating or zeroing the 4 KiB
    /// backing array until the first short string is staged.
    #[inline(always)]
    pub const fn new() -> Self {
        Self { len: 0, buf: None }
    }

    /// Runs `f` with a fresh staging buffer, flushing when `enabled` even if
    /// `f` returned `Err` so an earlier invalid UTF-8 value takes precedence
    /// over a later framing, level, decompression, or emit error.
    #[inline]
    pub fn scope<R>(enabled: bool, f: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        let mut staged = Self::new();
        let result = f(&mut staged);
        if enabled {
            staged.flush()?;
        }
        result
    }

    /// Validates and clears any accumulated staged bytes.
    #[inline]
    pub fn flush(&mut self) -> Result<()> {
        if self.len > 0 {
            let len = std::mem::replace(&mut self.len, 0);
            check_utf8_run(&self.buf.as_ref().unwrap()[..len])?;
        }
        Ok(())
    }

    /// Appends `slice` for strict UTF-8 validation, inserting a `0x00`
    /// separator byte after values ending in a non-ASCII byte so adjacent
    /// incomplete sequences cannot merge across value boundaries. Flushes
    /// automatically when full or when `slice` is large enough to validate
    /// directly in place.
    #[inline]
    pub fn push(&mut self, slice: &[u8]) -> Result<()> {
        let n = slice.len();
        if n == 0 {
            return Ok(());
        }
        if n >= Self::DIRECT_THRESHOLD {
            self.flush()?;
            return check_utf8_run(slice);
        }
        let need_nul = slice[n - 1] >= 0x80;
        let need = n + usize::from(need_nul);
        if self.len + need > Self::CAP {
            self.flush()?;
        }
        let buf = match &mut self.buf {
            Some(b) => b,
            None => init_staged_buf(&mut self.buf),
        };
        buf[self.len..self.len + n].copy_from_slice(slice);
        self.len += n;
        if need_nul {
            buf[self.len] = 0;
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
