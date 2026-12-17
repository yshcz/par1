//! Sealed high-water-mark invariant core for [`SegmentBuf`].

use std::mem::MaybeUninit;

/// A byte buffer whose internal `Vec` length tracks the high-water mark of
/// initialized bytes (`len <= buf.len() <= buf.capacity()`), so reusing or
/// writing within previously initialized bytes needs no zero-fill.
#[derive(Debug, Default)]
pub struct SegmentBuf {
    buf: Vec<u8>,
    len: usize,
}

struct SyncLenGuard<'a>(&'a mut SegmentBuf);

impl Drop for SyncLenGuard<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.len = self.0.buf.len();
    }
}

impl SegmentBuf {
    /// Creates an empty buffer with at least `capacity` bytes allocated.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
            len: 0,
        }
    }

    /// Reuses `buf`, keeping its initialized bytes as the high-water mark.
    pub fn from_vec(buf: Vec<u8>) -> Self {
        Self { buf, len: 0 }
    }

    /// Consumes the buffer and returns its backing `Vec<u8>` with its
    /// high-water mark length preserved for later reuse.
    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }

    /// Logical length in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Allocated capacity of the backing buffer.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Pointer to the start of the backing buffer.
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.buf.as_ptr()
    }

    /// Logical bytes written so far.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// Mutable slice within `0..self.len()`.
    #[inline]
    pub fn slice_mut(&mut self, range: std::ops::Range<usize>) -> &mut [u8] {
        assert!(
            range.end <= self.len,
            "slice end {} exceeds logical length {}",
            range.end,
            self.len
        );
        &mut self.buf[range]
    }

    /// High-water length of the initialized prefix (`self.len() <= self.init_len() <= self.capacity()`).
    #[inline]
    #[must_use]
    pub fn init_len(&self) -> usize {
        self.buf.len()
    }

    /// Resets the logical length to zero while keeping the high-water mark.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Resets both the logical length and initialized high-water mark to zero,
    /// retaining allocated capacity.
    #[inline]
    pub fn reset_init(&mut self) {
        self.len = 0;
        self.buf.clear();
    }

    /// Shortens the logical length to `len` without lowering the high-water mark.
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        assert!(
            len <= self.len,
            "truncate length {len} exceeds logical length {}",
            self.len
        );
        self.len = len;
    }

    /// Ensures room for `additional` bytes past `self.len()`.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        let need = self.len.saturating_add(additional);
        if need > self.buf.capacity() {
            self.buf.reserve(need - self.buf.len());
        }
    }

    /// [`Self::reserve`] that reports an allocation failure or a capacity
    /// overflow instead of aborting. An empty buffer grows to exactly
    /// `additional` bytes, one that holds bytes as `Vec::reserve` does
    /// (amortized), so that appending many pages does not reallocate for
    /// each.
    pub(crate) fn try_reserve(
        &mut self,
        additional: usize,
    ) -> Result<(), std::collections::TryReserveError> {
        let need = self.len.saturating_add(additional);
        if need > self.buf.capacity() {
            let missing = need - self.buf.len();
            if self.len == 0 {
                self.buf.try_reserve_exact(missing)?;
            } else {
                self.buf.try_reserve(missing)?;
            }
        }

        Ok(())
    }

    /// Exposes `start..start + len` within allocated capacity as a mutable
    /// `MaybeUninit<u8>` slice alongside how many leading bytes of that slice
    /// lie below the initialized high-water mark, committing `written` bytes
    /// past `start` when `f` returns `Ok((written, out))`.
    ///
    /// # Safety
    ///
    /// `f` must not write uninitialized bytes into the first `initialized`
    /// bytes of the yielded slice unless the caller resets or restores the
    /// high-water mark before reading those bytes through `self`. On
    /// `Ok((written, _))`, `written <= len` must hold and every byte in
    /// `0..start + written` must be initialized.
    #[inline]
    #[expect(
        unsafe_code,
        reason = "scoped uninitialized slice projection for decompression without redundant zero-fill"
    )]
    pub(crate) unsafe fn write_range_uninit<T, E>(
        &mut self,
        start: usize,
        len: usize,
        f: impl FnOnce(&mut [MaybeUninit<u8>], usize) -> Result<(usize, T), E>,
    ) -> Result<T, E> {
        let end = start
            .checked_add(len)
            .expect("segment buffer range overflow");
        assert!(
            end <= self.buf.capacity(),
            "range {start}..+{len} exceeds capacity {}",
            self.buf.capacity()
        );
        let initialized = self.buf.len().saturating_sub(start).min(len);
        // SAFETY: [local] `start + len <= self.buf.capacity()`, `&mut self`
        // grants exclusive access, and `MaybeUninit<u8>` matches the layout of `u8`.
        let slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.buf.as_mut_ptr().add(start).cast::<MaybeUninit<u8>>(),
                len,
            )
        };
        let (written, out) = f(slice, initialized)?;
        assert!(
            written <= len,
            "written length {written} exceeds requested range {len}"
        );
        let new_len = start + written;
        if new_len > self.buf.len() {
            // SAFETY: [caller] `f` guarantees `0..new_len` is initialized and
            // `new_len <= end <= self.buf.capacity()`.
            unsafe { self.buf.set_len(new_len) };
        }
        self.len = new_len;
        Ok(out)
    }

    /// Returns a writable slice of `len` bytes starting at `self.len()`,
    /// zero-filling only bytes past the previous high-water mark.
    #[inline]
    pub fn tail_mut(&mut self, len: usize) -> &mut [u8] {
        let start = self.len;
        let end = start + len;

        if end > self.buf.len() {
            self.buf.resize(end, 0);
        }

        &mut self.buf[start..end]
    }

    /// Advances the logical length by `n` bytes already written through
    /// [`Self::tail_mut`].
    #[inline]
    pub fn advance(&mut self, n: usize) {
        let new_len = self
            .len
            .checked_add(n)
            .expect("segment buffer length overflow");
        assert!(
            new_len <= self.buf.len(),
            "advance length {new_len} exceeds initialized length {}",
            self.buf.len()
        );
        self.len = new_len;
    }

    /// Appends `src` at `self.len()`.
    #[inline]
    pub fn extend_from_slice(&mut self, src: &[u8]) {
        let start = self.len;
        let end = start + src.len();

        if end <= self.buf.len() {
            self.buf[start..end].copy_from_slice(src);
        } else if start == self.buf.len() {
            self.buf.extend_from_slice(src);
        } else {
            let overlap = self.buf.len() - start;
            self.buf[start..].copy_from_slice(&src[..overlap]);
            self.buf.extend_from_slice(&src[overlap..]);
        }

        self.len = end;
    }

    /// Moves `src_start..self.len()` to `dst_start`, updating the logical
    /// length without lowering the high-water mark.
    #[inline]
    pub fn copy_within(&mut self, src_start: usize, dst_start: usize) {
        let body_len = self.len - src_start;
        self.buf.copy_within(src_start..self.len, dst_start);
        self.len = dst_start + body_len;
    }

    /// Exposes the underlying `Vec<u8>` truncated to `self.len()` for writers
    /// that append directly to a `Vec<u8>`, syncing the logical length on
    /// return or unwind.
    #[inline(always)]
    pub fn with_vec_mut<R>(&mut self, f: impl FnOnce(&mut Vec<u8>) -> R) -> R {
        self.buf.truncate(self.len);
        let guard = SyncLenGuard(self);
        f(&mut guard.0.buf)
    }
}
