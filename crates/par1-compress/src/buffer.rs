//! Reusable byte buffer that tracks its high-water mark of initialized bytes.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result as ParquetResult};

use crate::decompress::reserve_failed;

/// A byte buffer whose internal `Vec` length tracks the high-water mark of
/// initialized bytes (`len <= buf.len() <= buf.capacity()`), so reusing or
/// writing within previously initialized bytes needs no zero-fill.
#[derive(Debug, Default)]
pub struct SegmentBuf {
    buf: Vec<u8>,
    len: usize,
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

    /// Returns `true` if the logical length is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Allocated capacity of the backing buffer.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Remaining capacity past [`Self::len`].
    #[inline]
    pub fn spare_capacity(&self) -> usize {
        self.buf.capacity() - self.len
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

    /// The `len` bytes past `self.len()`, which must be within the capacity,
    /// and how many of them, from the start, are initialized.
    ///
    /// # Safety
    ///
    /// Callers must keep the first `initialized` returned bytes initialized
    /// before exposing them through `self`, unless [`Self::reset_init`] clears
    /// the high-water mark first.
    pub(crate) unsafe fn spare_mut(&mut self, len: usize) -> (&mut [MaybeUninit<u8>], usize) {
        assert!(len <= self.spare_capacity());
        let initialized = (self.buf.len() - self.len).min(len);

        // SAFETY: `self.len + len` is at most the capacity, so the range is
        // inside the allocation, and `MaybeUninit<u8>` may view initialized
        // bytes. The borrow of `self` keeps the `Vec` from reallocating.
        let spare = unsafe {
            std::slice::from_raw_parts_mut(
                self.buf
                    .as_mut_ptr()
                    .add(self.len)
                    .cast::<MaybeUninit<u8>>(),
                len,
            )
        };

        (spare, initialized)
    }

    /// Prepares capacity for `prefix.len() + values_len` bytes, copying
    /// `prefix` to the front and setting logical length to `prefix.len()`.
    ///
    /// Returns `Ok(true)` when the entire `prefix.len() + values_len` span was
    /// already initialized in `self`, preserving the high-water mark across
    /// reuse. Otherwise truncates the initialized prefix to `prefix.len()` and
    /// returns `Ok(false)`.
    pub(crate) fn prepare_with_prefix(
        &mut self,
        prefix: &[u8],
        values_len: usize,
    ) -> ParquetResult<bool> {
        let total = prefix
            .len()
            .checked_add(values_len)
            .ok_or_else(|| ParquetError::general("stream buffer length overflow"))?;
        let wholly_init = if total <= self.buf.capacity() {
            if self.buf.len() >= total {
                self.buf[..prefix.len()].copy_from_slice(prefix);
                true
            } else {
                self.buf.clear();
                self.buf.extend_from_slice(prefix);
                false
            }
        } else {
            self.len = 0;
            self.buf = Vec::new();
            self.buf
                .try_reserve_exact(total)
                .map_err(|e| reserve_failed(total, &e))?;
            self.buf.extend_from_slice(prefix);
            false
        };
        self.len = prefix.len();
        Ok(wholly_init)
    }

    /// Mutable uninitialized view over `[start..start + len]` inside allocated
    /// capacity.
    ///
    /// # Safety
    ///
    /// Callers must never write `MaybeUninit::uninit()` into bytes below
    /// `self.init_len()` unless [`Self::reset_init`] clears the high-water mark
    /// before those bytes are read through `self`.
    #[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
    pub(crate) unsafe fn range_uninit_mut(
        &mut self,
        start: usize,
        len: usize,
    ) -> &mut [MaybeUninit<u8>] {
        assert!(
            start
                .checked_add(len)
                .is_some_and(|end| end <= self.buf.capacity()),
            "range {start}..+{len} exceeds capacity {}",
            self.buf.capacity()
        );
        // SAFETY: `start + len <= self.buf.capacity()`, `&mut self` provides
        // exclusive access, and `MaybeUninit<u8>` matches the layout of `u8`.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.buf.as_mut_ptr().add(start).cast::<MaybeUninit<u8>>(),
                len,
            )
        }
    }

    /// Sets the logical length to `len`, updating the `Vec` high-water length
    /// unless `preserve_init` indicates the backing buffer is already
    /// initialized past `len`.
    ///
    /// # Safety
    ///
    /// `len <= self.capacity()`, all bytes in `[0..len]` must be initialized,
    /// and when `preserve_init` is `true`, `len <= self.init_len()` must hold.
    #[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
    pub(crate) unsafe fn set_logical_len(&mut self, len: usize, preserve_init: bool) {
        debug_assert!(len <= self.buf.capacity());
        if preserve_init {
            debug_assert!(len <= self.buf.len());
        } else {
            // SAFETY: caller guarantees `buf[..len]` is initialized and within capacity.
            unsafe { self.buf.set_len(len) };
        }
        self.len = len;
    }

    /// Advances the logical length by `n` bytes written through
    /// [`Self::spare_mut`], raising the high-water mark if they pass it.
    ///
    /// # Safety
    ///
    /// The `n` bytes past `self.len()` must be initialized and within the
    /// capacity.
    pub(crate) unsafe fn assume_appended(&mut self, n: usize) {
        let new_len = self
            .len
            .checked_add(n)
            .expect("segment buffer length overflow");
        assert!(
            new_len <= self.buf.capacity(),
            "appended length {new_len} exceeds capacity {}",
            self.buf.capacity()
        );
        self.len = new_len;
        if self.len > self.buf.len() {
            // SAFETY: the caller guarantees the bytes up to `self.len` are
            // initialized and within the capacity.
            unsafe { self.buf.set_len(self.len) };
        }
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

    /// Advances the logical length by `gap` bytes for a header to be filled in
    /// later, zero-filling only past the high-water mark.
    #[inline]
    pub fn skip_gap(&mut self, gap: usize) {
        let end = self.len + gap;
        if end > self.buf.len() {
            self.buf.resize(end, 0);
        }
        self.len = end;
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

    /// Exposes the underlying `Vec<u8>` truncated to `self.len()`, for writers
    /// that append directly to a `Vec<u8>`. Call [`Self::sync_len`] afterwards.
    #[inline]
    pub fn as_vec_mut(&mut self) -> &mut Vec<u8> {
        self.buf.truncate(self.len);
        &mut self.buf
    }

    /// Updates the logical length from the underlying `Vec<u8>` after a write
    /// through [`Self::as_vec_mut`].
    #[inline]
    pub fn sync_len(&mut self) {
        self.len = self.buf.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_buf_keeps_high_water_mark_across_reuse() {
        let mut buf = SegmentBuf::with_capacity(64);
        buf.tail_mut(32).fill(0xAA);
        buf.advance(10);
        assert_eq!(buf.len(), 10);
        assert_eq!(buf.buf.len(), 32);
        buf.truncate(4);
        assert_eq!(buf.buf.len(), 32);

        // Previously written bytes in the tail remain initialized without re-zeroing
        assert_eq!(&buf.tail_mut(6), &[0xAA; 6]);
        buf.clear();
        let recycled = SegmentBuf::from_vec(buf.into_vec());
        assert_eq!(recycled.len(), 0);
        assert_eq!(recycled.buf.len(), 32);
    }

    #[test]
    #[should_panic(expected = "exceeds initialized length")]
    fn advance_past_init_len_panics() {
        let mut buf = SegmentBuf::with_capacity(32);
        buf.advance(1);
    }

    #[test]
    #[should_panic(expected = "length overflow")]
    fn advance_overflow_panics() {
        let mut buf = SegmentBuf::with_capacity(32);
        buf.extend_from_slice(b"ab");
        buf.advance(usize::MAX);
    }

    #[test]
    #[should_panic(expected = "exceeds logical length")]
    fn truncate_past_len_panics() {
        let mut buf = SegmentBuf::with_capacity(32);
        buf.tail_mut(16);
        buf.truncate(1);
    }

    #[test]
    #[should_panic(expected = "exceeds logical length")]
    fn slice_mut_past_len_panics() {
        let mut buf = SegmentBuf::with_capacity(32);
        buf.tail_mut(16);
        let _ = buf.slice_mut(0..1);
    }
}
