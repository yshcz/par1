//! Reusable byte buffer that tracks its high-water mark of initialized bytes.

mod core;

use par1_format::errors::{ParquetError, Result as ParquetResult};

use crate::decompress::reserve_failed;

pub use core::SegmentBuf;

impl SegmentBuf {
    /// Returns `true` if the logical length is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Remaining capacity past [`Self::len`].
    #[inline]
    pub fn spare_capacity(&self) -> usize {
        self.capacity() - self.len()
    }

    /// Advances the logical length by `gap` bytes for a header to be filled in
    /// later, zero-filling only past the high-water mark.
    #[inline]
    pub fn skip_gap(&mut self, gap: usize) {
        let _ = self.tail_mut(gap);
        self.advance(gap);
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
        let wholly_init = if total <= self.capacity() {
            if self.init_len() >= total {
                self.clear();
                self.extend_from_slice(prefix);
                true
            } else {
                self.reset_init();
                self.extend_from_slice(prefix);
                false
            }
        } else {
            *self = Self::default();
            self.try_reserve(total)
                .map_err(|e| reserve_failed(total, &e))?;
            self.extend_from_slice(prefix);
            false
        };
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
