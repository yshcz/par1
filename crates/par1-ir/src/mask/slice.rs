//! Private-field invariant core for [`BitSlice`].

use crate::bit::{BitCount, count_set_bits};
use crate::error::{IrError, Result};

/// A borrowed LSB-first window of a packed bitmap with a sound optional set-bit
/// count.
///
/// Row `index` of the slice is bit `offset + index` of [`Self::bytes`]. Every
/// row lies within the backing slice, and whenever [`Self::known_valid_count`]
/// returns `Some(n)`, `n` equals the exact number of set bits in the window.
#[derive(Debug, Clone, Copy)]
pub struct BitSlice<'a> {
    bits: &'a [u8],
    offset: usize,
    len: usize,
    count: BitCount,
}

impl<'a> BitSlice<'a> {
    /// Borrows `len` bits of `bits` starting at bit `offset` without counting
    /// set bits (empty windows carry a verified count of `0`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if `offset + len` overflows or
    /// exceeds `bits.len() * 8`.
    #[inline]
    pub fn try_new(bits: &'a [u8], offset: usize, len: usize) -> Result<Self> {
        let available = bits.len().saturating_mul(8);
        match offset.checked_add(len) {
            Some(end) if end <= available => Ok(Self {
                bits,
                offset,
                len,
                count: if len == 0 {
                    BitCount::new_verified(0)
                } else {
                    BitCount::unknown()
                },
            }),
            _ => Err(IrError::bit_range("mask", offset, len, available)),
        }
    }

    /// Borrows `len` bits of `bits` starting at bit `offset`, attaching a
    /// caller-verified set-bit count without recounting in release builds.
    ///
    /// # Safety
    ///
    /// `valid` must equal the exact number of set (`1`) bits in
    /// `offset..offset + len` of `bits`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if the range exceeds `bits`, or
    /// [`crate::IrErrorKind::Count`] if `valid > len`.
    #[inline]
    #[expect(
        unsafe_code,
        reason = "attaches a caller-verified popcount without rescanning the bitmap"
    )]
    pub unsafe fn with_valid_unchecked(
        bits: &'a [u8],
        offset: usize,
        len: usize,
        valid: usize,
    ) -> Result<Self> {
        let slice = Self::try_new(bits, offset, len)?;
        if valid > len {
            return Err(IrError::count("mask valid rows", valid, len));
        }
        debug_assert_eq!(
            count_set_bits(bits, offset, len),
            valid,
            "verified BitSlice count did not match bitmap"
        );
        Ok(Self {
            count: BitCount::new_verified(valid),
            ..slice
        })
    }

    #[inline]
    pub(crate) fn from_checked(bits: &'a [u8], offset: usize, len: usize, count: BitCount) -> Self {
        debug_assert!(
            offset
                .checked_add(len)
                .is_some_and(|end| end <= bits.len().saturating_mul(8))
        );
        if let Some(valid) = count.verified() {
            debug_assert_eq!(count_set_bits(bits, offset, len), valid);
        }
        Self {
            bits,
            offset,
            len,
            count,
        }
    }

    /// Ensures the cached set-bit count is verified, returning `self` unchanged
    /// in O(1) when already verified or popcounting the window once otherwise.
    #[inline]
    #[must_use]
    pub fn verify(self) -> Self {
        if self.count.is_verified() {
            return self;
        }
        let valid = count_set_bits(self.bits, self.offset, self.len);
        Self {
            count: BitCount::new_verified(valid),
            ..self
        }
    }

    /// The `len` rows of this slice from row `start` on.
    ///
    /// A full window preserves the slice's verified count and an empty window
    /// yields a verified count of `0`. Strict non-empty subwindows clear the
    /// cached count to unknown.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Window`] if `start + len` overflows or
    /// exceeds `self.len()`.
    #[inline]
    pub fn window(&self, start: usize, len: usize) -> Result<Self> {
        if start == 0 && len == self.len {
            return Ok(*self);
        }
        match start.checked_add(len) {
            Some(end) if end <= self.len => Ok(Self {
                bits: self.bits,
                offset: self.offset + start,
                len,
                count: if len == 0 {
                    BitCount::new_verified(0)
                } else {
                    BitCount::unknown()
                },
            }),
            _ => Err(IrError::window(start, len, self.len)),
        }
    }

    /// As [`Self::window`], attaching a caller-verified valid-row count without
    /// recounting in release builds.
    ///
    /// # Safety
    ///
    /// `valid` must equal the exact number of set (`1`) bits in row range
    /// `start..start + len` of `self`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Window`] if `start + len` exceeds
    /// `self.len()`, or [`crate::IrErrorKind::Count`] if `valid > len`.
    #[inline]
    #[expect(
        unsafe_code,
        reason = "attaches a caller-verified window popcount without rescanning"
    )]
    pub unsafe fn window_with_valid_unchecked(
        &self,
        start: usize,
        len: usize,
        valid: usize,
    ) -> Result<Self> {
        let slice = self.window(start, len)?;
        if valid > len {
            return Err(IrError::count("mask valid rows", valid, len));
        }
        debug_assert_eq!(
            count_set_bits(slice.bits, slice.offset, slice.len),
            valid,
            "verified BitSlice window count did not match bitmap"
        );
        Ok(Self {
            count: BitCount::new_verified(valid),
            ..slice
        })
    }

    /// The number of rows.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// The bit of the bitmap that the first row uses.
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// The backing byte slice.
    #[inline]
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bits
    }

    /// The cached [`BitCount`] attached to this slice.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> BitCount {
        self.count
    }
}
