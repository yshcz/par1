//! Reusable byte buffer that tracks its high-water mark of initialized bytes.

use std::collections::TryReserveError;

/// A reusable byte buffer that tracks its high-water mark of initialized
/// bytes (`len() <= init_len() <= capacity()`).
///
/// Reusing a `SegmentBuf` across pages lets codecs that write into `&mut [u8]`
/// slices overwrite previously initialized bytes without repeating zero-fills.
/// Pass it to [`crate::Compressor::compress_buf`],
/// [`crate::Decompressor::decompress_buf`], or [`crate::DecompressStream`], or
/// write directly via [`Self::tail_mut`] and [`Self::advance`].
///
/// Call [`Self::clear`] between pages to reset the logical length to `0` while
/// keeping [`Self::init_len`] intact; call [`Self::reset_init`] to drop the
/// initialized high-water mark back to `0` while retaining allocated capacity.
///
/// # Example
///
/// ```
/// use par1_compress::SegmentBuf;
///
/// let mut buf = SegmentBuf::with_capacity(64);
/// buf.tail_mut(16).fill(b'a');
/// buf.advance(5);
/// assert_eq!(buf.as_slice(), b"aaaaa");
/// assert_eq!(buf.init_len(), 16);
///
/// // `clear` resets logical length while keeping the initialized prefix.
/// buf.clear();
/// assert!(buf.is_empty());
/// assert_eq!(buf.init_len(), 16);
///
/// // `reset_init` clears both logical length and high-water mark, keeping capacity.
/// buf.reset_init();
/// assert_eq!(buf.init_len(), 0);
/// assert!(buf.capacity() >= 64);
/// ```
#[derive(Debug, Default)]
pub struct SegmentBuf {
    buf: Vec<u8>,
    len: usize,
}

struct RestoreVecGuard<'a> {
    seg: &'a mut SegmentBuf,
    vec: Vec<u8>,
}

impl Drop for RestoreVecGuard<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        let vec = std::mem::take(&mut self.vec);
        self.seg.len = vec.len();
        self.seg.buf = vec;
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

    /// Returns `true` if the logical length is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Allocated capacity of the backing buffer.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Remaining capacity past [`Self::len`].
    #[inline]
    pub fn spare_capacity(&self) -> usize {
        self.capacity() - self.len()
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

    /// Removes the backing `Vec<u8>`, resetting logical length to `0`.
    #[inline]
    pub(crate) fn take_vec(&mut self) -> Vec<u8> {
        self.len = 0;
        std::mem::take(&mut self.buf)
    }

    /// Restores a backing `Vec<u8>` alongside its logical length (`len <= buf.len()`).
    #[inline]
    pub(crate) fn replace_vec(&mut self, buf: Vec<u8>, len: usize) {
        assert!(
            len <= buf.len(),
            "logical length {len} exceeds initialized length {}",
            buf.len()
        );
        self.buf = buf;
        self.len = len;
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
        let _ = self.tail_mut(gap);
        self.advance(gap);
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
    /// that append directly to a `Vec<u8>`, restoring it and syncing the
    /// logical length on return or unwind.
    #[inline(always)]
    pub fn with_vec_mut<R>(&mut self, f: impl FnOnce(&mut Vec<u8>) -> R) -> R {
        self.buf.truncate(self.len);
        let vec = std::mem::take(&mut self.buf);
        self.len = 0;
        let mut guard = RestoreVecGuard { seg: self, vec };
        f(&mut guard.vec)
    }

    /// Prepares capacity for `prefix.len() + values_len` bytes, copying
    /// `prefix` to the front and setting logical length to `prefix.len()`.
    ///
    /// Returns `Ok(true)` when the entire `prefix.len() + values_len` span was
    /// already initialized in `self`, preserving the high-water mark across
    /// reuse. Otherwise truncates the initialized prefix to `prefix.len()` and
    /// returns `Ok(false)`. Returns `Err(None)` on length overflow or
    /// `Err(Some((total, err)))` on reservation failure.
    pub(crate) fn prepare_with_prefix(
        &mut self,
        prefix: &[u8],
        values_len: usize,
    ) -> std::result::Result<bool, Option<(usize, TryReserveError)>> {
        let total = prefix.len().checked_add(values_len).ok_or(None)?;
        let wholly_init = if total <= self.capacity() {
            if self.init_len() >= total {
                self.clear();
                true
            } else {
                self.reset_init();
                false
            }
        } else {
            *self = Self::default();
            self.try_reserve(total).map_err(|e| Some((total, e)))?;
            false
        };
        self.extend_from_slice(prefix);
        Ok(wholly_init)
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
        assert_eq!(buf.init_len(), 32);
        buf.truncate(4);
        assert_eq!(buf.init_len(), 32);

        // Previously written bytes in the tail remain initialized without re-zeroing
        assert_eq!(&buf.tail_mut(6), &[0xAA; 6]);
        buf.clear();
        let recycled = SegmentBuf::from_vec(buf.into_vec());
        assert_eq!(recycled.len(), 0);
        assert_eq!(recycled.init_len(), 32);
    }

    #[test]
    fn with_vec_mut_syncs_len_on_return_and_unwind() {
        let mut buf = SegmentBuf::with_capacity(64);
        buf.tail_mut(24).fill(0xAA);
        buf.advance(10);
        assert_eq!(buf.init_len(), 24);

        let seen = buf.with_vec_mut(|v| {
            assert_eq!(v.len(), 10);
            v.extend_from_slice(b"hello");
            v.len()
        });
        assert_eq!(seen, 15);
        assert_eq!(buf.len(), 15);
        assert_eq!(buf.init_len(), 15);
        assert_eq!(&buf.as_slice()[10..], b"hello");

        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            buf.with_vec_mut(|v| {
                v.truncate(3);
                panic!("simulated writer panic");
            });
        }));
        assert!(unwound.is_err());
        assert_eq!(buf.len(), 3);
        assert_eq!(buf.init_len(), 3);
        assert_eq!(buf.as_slice(), &[0xAA; 3]);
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
