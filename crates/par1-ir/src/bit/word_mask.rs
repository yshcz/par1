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

    /// Attaches a caller-verified count of set (`1`) bits for this window
    /// without recounting in release builds.
    ///
    /// # Safety
    ///
    /// `valid` must equal the exact number of set (`1`) bits in this window
    /// (`self.count_range(0, self.len())`).
    #[inline]
    #[must_use]
    #[expect(
        unsafe_code,
        reason = "attaches a caller-verified popcount without rescanning the mask window"
    )]
    pub unsafe fn with_valid_unchecked(self, valid: usize) -> Self {
        #[cfg(debug_assertions)]
        {
            let actual = (0..self.len)
                .filter(|&i| {
                    let bit = self.bit_offset + i;
                    (self.words[bit / 64] >> (bit % 64)) & 1 != 0
                })
                .count();
            assert_eq!(valid, actual);
        }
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
