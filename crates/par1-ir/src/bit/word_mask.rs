//! Private-field invariant core for [`WordMask`].

use super::BitCount;
use crate::error::{IrError, Result};

/// Borrowed LSB-first bit window backed by packed `u64` words with a sound
/// optional cached set-bit count.
#[derive(Debug, Clone, Copy)]
pub struct WordMask<'a> {
    words: &'a [u64],
    bit_offset: usize,
    len: usize,
    count: BitCount,
}

impl<'a> WordMask<'a> {
    /// Creates a bounds-checked bit window covering `len` bits of `words`
    /// starting at `bit_offset`.
    ///
    /// # Errors
    ///
    /// Returns an error if `bit_offset + len` overflows or exceeds
    /// `words.len() * 64`.
    #[inline]
    pub fn try_new(words: &'a [u64], bit_offset: usize, len: usize) -> Result<Self> {
        let total_bits = words.len().saturating_mul(64);
        match bit_offset.checked_add(len) {
            Some(end) if end <= total_bits => Ok(Self {
                words,
                bit_offset,
                len,
                count: if len == 0 {
                    BitCount::new_verified(0)
                } else {
                    BitCount::unknown()
                },
            }),
            _ => Err(IrError::bit_range("word_mask", bit_offset, len, total_bits)),
        }
    }

    /// Ensures the cached set-bit count is verified, returning `self` unchanged
    /// in O(1) when already verified or counting the window once otherwise.
    #[inline]
    #[must_use]
    pub fn verify(self) -> Self {
        if self.count.is_verified() {
            return self;
        }
        let valid = self.count_range(0, self.len);
        Self {
            count: BitCount::new_verified(valid),
            ..self
        }
    }

    /// Returns the verified set-bit count if already cached.
    #[inline(always)]
    #[must_use]
    pub const fn known_valid_count(&self) -> Option<usize> {
        self.count.verified()
    }

    /// Backing `u64` word slice.
    #[inline(always)]
    #[must_use]
    pub const fn words(&self) -> &'a [u64] {
        self.words
    }

    /// Starting bit index within [`Self::words`].
    #[inline(always)]
    #[must_use]
    pub const fn bit_offset(&self) -> usize {
        self.bit_offset
    }

    /// Logical length of the mask in bits.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns the sub-window covering `start..start + len`.
    ///
    /// # Errors
    ///
    /// Returns an error if `start + len` overflows or exceeds [`Self::len`].
    #[inline]
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        match start.checked_add(len) {
            Some(end) if end <= self.len => Ok(Self {
                words: self.words,
                bit_offset: self.bit_offset + start,
                len,
                count: if len == 0 {
                    BitCount::new_verified(0)
                } else if start == 0 && len == self.len {
                    self.count
                } else {
                    BitCount::unknown()
                },
            }),
            _ => Err(IrError::window(start, len, self.len)),
        }
    }
}
