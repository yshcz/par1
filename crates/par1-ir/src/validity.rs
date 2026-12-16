//! Compact, immutable column null bitmaps with exact non-zero null counts.
//!
//! [`Validity`] wraps a packed LSB-first [`RawBuf`] together with an
//! independent bit offset, logical row count, and exact null count. Zero-null
//! bitmaps normalize to `None` on construction so callers can test
//! `validity.is_none()` in one branch without scanning or carrying a separate
//! sentinel. Strict lazy slicing clears the cached count to stay O(1) without
//! atomics; [`Validity::into_normalized`] restores the exact non-zero invariant
//! when sealing a column into a batch.

use std::num::NonZeroUsize;

use crate::bit::{BitChunks, bytes_for_bits, count_set_bits, get_bit, low_bits};
use crate::bitmap::{BitBufferBuilder, Bitmap};
use crate::buffer::RawBuf;
use crate::error::{IrError, Result};
use crate::mask::Mask;

/// Validates that `[bit_offset, bit_offset + len)` fits inside both `usize`
/// bit coordinates and `byte_len` backing bytes.
#[inline]
pub(crate) fn check_bit_range(
    what: &'static str,
    byte_len: usize,
    bit_offset: usize,
    len: usize,
) -> Result<()> {
    match bit_offset.checked_add(len) {
        Some(end) if end.div_ceil(8) <= byte_len => Ok(()),
        _ => Err(IrError::bit_range(
            what,
            bit_offset,
            len,
            byte_len.saturating_mul(8),
        )),
    }
}

/// An immutable LSB-first validity bitmap slice with an independent bit offset.
///
/// Construct via [`Self::try_new`] (which counts set bits and normalizes an
/// all-valid bitmap to `None`) or [`Self::with_null_count_unchecked`] when
/// the exact null count was just computed during encoding or decoding.
///
/// Every unsliced `Validity`—and every normalized non-nullable `Validity`
/// checked outside shared dictionary value tables—is guaranteed to carry
/// `Some(non_zero_count)` (or be stripped to `None` when non-nullable and
/// all-valid). Calling [`Self::slice_lazy`] or [`Self::into_slice_lazy`] on a
/// strict non-empty subrange avoids popcounting by clearing the cached count to
/// `None` until queried or normalized.
#[derive(Clone, Debug)]
pub struct Validity {
    bits: RawBuf,
    bit_offset: usize,
    len: usize,
    null_count: Option<NonZeroUsize>,
}

impl Validity {
    /// Validates bit bounds, counts nulls in `[bit_offset, bit_offset + len)`,
    /// and returns `Ok(None)` when every row is valid (including `len == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if `len == usize::MAX` or
    /// `[bit_offset, bit_offset + len)` extends past `bits`.
    pub fn try_new(bits: RawBuf, bit_offset: usize, len: usize) -> Result<Option<Self>> {
        check_bit_range("validity", bits.len(), bit_offset, len)?;
        if len == 0 {
            return Ok(None);
        }
        let valid = count_set_bits(bits.as_bytes(), bit_offset, len);
        let nulls = len - valid;
        Ok(NonZeroUsize::new(nulls).map(|null_count| Self {
            bits,
            bit_offset,
            len,
            null_count: Some(null_count),
        }))
    }

    /// Validates bit bounds and accepts a caller-supplied exact `null_count`,
    /// normalizing `0` to `Ok(None)`.
    ///
    /// Under `debug_assertions`, the bitmap is recounted and mismatched counts
    /// trigger a debug assertion failure.
    ///
    /// # Safety
    ///
    /// `null_count` must equal the exact number of cleared (`0`) bits in
    /// `[bit_offset, bit_offset + len)` of `bits`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if `len == usize::MAX` or the
    /// range exceeds `bits`, or [`crate::IrErrorKind::Count`] if
    /// `null_count > len`.
    pub unsafe fn with_null_count_unchecked(
        bits: RawBuf,
        bit_offset: usize,
        len: usize,
        null_count: usize,
    ) -> Result<Option<Self>> {
        check_bit_range("validity", bits.len(), bit_offset, len)?;
        if null_count > len {
            return Err(IrError::count("null count", null_count, len));
        }
        debug_assert_eq!(
            len - count_set_bits(bits.as_bytes(), bit_offset, len),
            null_count,
            "trusted validity null_count did not match bitmap"
        );
        Ok(NonZeroUsize::new(null_count).map(|nz| Self {
            bits,
            bit_offset,
            len,
            null_count: Some(nz),
        }))
    }

    /// Converts an owned [`Bitmap`] into a [`Validity`], returning
    /// `None` if every bit is set.
    #[must_use]
    pub fn from_bitmap(bitmap: Bitmap) -> Option<Self> {
        let (bits, bit_offset, len) = bitmap.into_parts();
        Self::try_new(bits.into_raw(), bit_offset, len).expect("bitmap window is always in bounds")
    }

    /// Creates an all-null validity bitmap for `len` rows, or `None` when
    /// `len == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if `len == usize::MAX`, or
    /// [`crate::IrErrorKind::Count`] if reserving the backing byte buffer fails.
    pub fn all_null(len: usize) -> Result<Option<Self>> {
        if len == usize::MAX {
            return Err(IrError::bit_range("validity", 0, len, 0));
        }
        let Some(nz) = NonZeroUsize::new(len) else {
            return Ok(None);
        };
        let byte_len = bytes_for_bits(len);
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(byte_len)
            .map_err(|_| IrError::count("validity bytes", byte_len, isize::MAX as usize))?;
        bytes.resize(byte_len, 0_u8);
        Ok(Some(Self {
            bits: RawBuf::from_vec(bytes),
            bit_offset: 0,
            len,
            null_count: Some(nz),
        }))
    }

    /// Copies the packed bytes backing `mask`, recounts set bits (ignoring any
    /// cached count on `mask`), and normalizes an all-valid window to `None`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if `mask.len() == usize::MAX`
    /// or its bit window exceeds its backing slice, or
    /// [`crate::IrErrorKind::Count`] if reserving the copy fails.
    pub fn from_mask(mask: Mask<'_>) -> Result<Option<Self>> {
        if mask.is_empty() {
            return Ok(None);
        }
        check_bit_range("validity", mask.bytes().len(), mask.offset(), mask.len())?;
        let start_byte = mask.offset() / 8;
        let bit_off = mask.offset() % 8;
        let byte_len = bytes_for_bits(bit_off + mask.len());
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(byte_len)
            .map_err(|_| IrError::count("validity bytes", byte_len, isize::MAX as usize))?;
        bytes.extend_from_slice(&mask.bytes()[start_byte..start_byte + byte_len]);
        Self::try_new(RawBuf::from_vec(bytes), bit_off, mask.len())
    }

    pub(crate) fn and_mask_opt(existing: Option<Self>, mask: Mask<'_>) -> Result<Option<Self>> {
        match existing {
            Some(existing) => existing.intersect_mask(mask),
            None => Self::from_mask(mask),
        }
    }

    /// Number of logical rows covered by this validity window.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this validity window spans zero rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// First bit position inside [`Self::bits`].
    #[inline]
    #[must_use]
    pub const fn bit_offset(&self) -> usize {
        self.bit_offset
    }

    /// The underlying packed bitmap buffer before applying [`Self::bit_offset`].
    #[inline]
    #[must_use]
    pub const fn bits(&self) -> &RawBuf {
        &self.bits
    }

    /// The cached exact non-zero null count, or `None` after a strict lazy slice.
    #[inline]
    #[must_use]
    pub const fn known_null_count(&self) -> Option<NonZeroUsize> {
        self.null_count
    }

    /// Exact number of null rows in this window.
    #[inline]
    #[must_use]
    pub fn null_count(&self) -> usize {
        match self.null_count {
            Some(nz) => nz.get(),
            None => self.len - count_set_bits(self.bits.as_bytes(), self.bit_offset, self.len),
        }
    }

    /// Whether row `index` is valid (`1`), or `false` if out of bounds.
    #[inline]
    #[must_use]
    pub fn is_valid(&self, index: usize) -> bool {
        index < self.len && get_bit(self.bits.as_bytes(), self.bit_offset + index)
    }

    /// Borrows this window as a [`Mask`], carrying the exact valid count when
    /// already cached.
    #[inline]
    #[must_use]
    pub fn mask(&self) -> Mask<'_> {
        match self.null_count {
            Some(nz) => Mask::with_valid(
                self.bits.as_bytes(),
                self.bit_offset,
                self.len,
                self.len - nz.get(),
            ),
            None => Mask::try_new(self.bits.as_bytes(), self.bit_offset, self.len),
        }
        .expect("validity bit range was checked")
    }

    /// Borrows a subwindow `[start, start + len)` as a [`Mask`], reusing the
    /// cached exact count only when the full window is requested.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Window`] if `[start, start + len)` exceeds
    /// `self.len()`.
    #[inline]
    pub fn mask_window(&self, start: usize, len: usize) -> Result<Mask<'_>> {
        self.mask().window(start, len)
    }

    /// Narrows the window by value in O(1) without popcounting strict slices.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Window`] if `[start, start + len)` exceeds
    /// `self.len()`.
    #[inline]
    pub fn into_slice_lazy(mut self, start: usize, len: usize) -> Result<Option<Self>> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::window(start, len, self.len));
        }
        if len == 0 {
            return Ok(None);
        }
        if start != 0 || len != self.len {
            self.bit_offset += start;
            self.len = len;
            self.null_count = None;
        }
        Ok(Some(self))
    }

    /// Clones and narrows the window in O(1) without popcounting strict slices.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Window`] if `[start, start + len)` exceeds
    /// `self.len()`.
    #[inline]
    pub fn slice_lazy(&self, start: usize, len: usize) -> Result<Option<Self>> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::window(start, len, self.len));
        }
        if len == 0 {
            return Ok(None);
        }
        if start == 0 && len == self.len {
            return Ok(Some(self.clone()));
        }
        Ok(Some(Self {
            bits: self.bits.clone(),
            bit_offset: self.bit_offset + start,
            len,
            null_count: None,
        }))
    }

    /// Ensures the cached null count is populated, collapsing an all-valid
    /// lazily sliced window to `None`.
    ///
    /// Unsliced instances return in O(1) without reading bitmap bytes.
    #[inline]
    #[must_use]
    pub fn into_normalized(mut self) -> Option<Self> {
        if self.null_count.is_some() {
            return Some(self);
        }
        let nulls = self.len - count_set_bits(self.bits.as_bytes(), self.bit_offset, self.len);
        let nz = NonZeroUsize::new(nulls)?;
        self.null_count = Some(nz);
        Some(self)
    }

    /// Intersects `self` bitwise with `other`, ignoring any unverified count
    /// cached on `other`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::LengthMismatch`] if `other.len() != self.len()`.
    pub fn intersect_mask(&self, other: Mask<'_>) -> Result<Option<Self>> {
        if other.len() != self.len {
            return Err(IrError::length_mismatch("validity", self.len, other.len()));
        }
        let len = self.len;
        if len == 0 {
            return Ok(None);
        }
        let mut bits = BitBufferBuilder::try_with_capacity(len)?;
        let mut valid = 0_usize;
        let left_words = BitChunks::new(self.bits.as_bytes(), self.bit_offset, len);
        let right_words = BitChunks::new(other.bytes(), other.offset(), len);
        for (at, (left, right)) in (0..len)
            .step_by(64)
            .zip(left_words.iter_padded().zip(right_words.iter_padded()))
        {
            let width = (len - at).min(64);
            let kept = left & right & low_bits(width as u32);
            valid += kept.count_ones() as usize;
            bits.append_word(kept, width);
        }
        let nulls = len - valid;
        // SAFETY: `valid` counted the exact number of set bits written to `bits`.
        unsafe { Self::with_null_count_unchecked(RawBuf::from_vec(bits.into_vec()), 0, len, nulls) }
    }

    /// Intersects `self` bitwise with another [`Validity`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::LengthMismatch`] if lengths differ.
    pub fn and(&self, other: &Self) -> Result<Option<Self>> {
        self.intersect_mask(other.mask())
    }

    /// Decomposes this validity into its raw buffer, bit offset, length, and
    /// cached exact non-zero null count.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (RawBuf, usize, usize, Option<NonZeroUsize>) {
        (self.bits, self.bit_offset, self.len, self.null_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validity_size_and_niche() {
        assert_eq!(size_of::<Option<Validity>>(), size_of::<Validity>());
    }

    #[test]
    fn normalizes_all_valid_and_rejects_overflow() {
        let all_one = RawBuf::from_vec(vec![0b1111_1111_u8]);
        assert!(Validity::try_new(all_one.clone(), 0, 5).unwrap().is_none());
        assert!(Validity::try_new(all_one.clone(), 3, 0).unwrap().is_none());
        assert!(Validity::try_new(all_one.clone(), usize::MAX, 1).is_err());
        assert!(Validity::try_new(all_one.clone(), 0, usize::MAX).is_err());
        assert!(Validity::try_new(all_one, 5, 4).is_err());
    }

    #[test]
    fn lazy_slice_and_normalization_track_nulls() {
        // bits 0..8: 1, 1, 0, 1, 1, 1, 0, 1
        let buf = RawBuf::from_vec(vec![0b1011_1011_u8]);
        let v = Validity::try_new(buf, 0, 8).unwrap().unwrap();
        assert_eq!(v.null_count(), 2);
        assert_eq!(v.known_null_count().map(NonZeroUsize::get), Some(2));

        let same = v.slice_lazy(0, 8).unwrap().unwrap();
        assert_eq!(same.known_null_count().map(NonZeroUsize::get), Some(2));

        let clean_slice = v.slice_lazy(3, 3).unwrap().unwrap();
        assert_eq!(clean_slice.known_null_count(), None);
        assert_eq!(clean_slice.null_count(), 0);
        assert!(clean_slice.into_normalized().is_none());

        let dirty_slice = v.into_slice_lazy(1, 3).unwrap().unwrap();
        assert_eq!(dirty_slice.known_null_count(), None);
        let norm = dirty_slice.into_normalized().unwrap();
        assert_eq!(norm.known_null_count().map(NonZeroUsize::get), Some(1));
        assert!(norm.is_valid(0));
        assert!(!norm.is_valid(1));
        assert!(norm.is_valid(2));
    }

    #[test]
    fn intersect_ignores_forged_mask_count() {
        let left = Validity::try_new(RawBuf::from_vec(vec![0b1101_u8]), 0, 4)
            .unwrap()
            .unwrap();
        // Deliberately supply a bogus valid count claiming all 4 rows are valid.
        let forged = Mask::with_valid(&[0b0111_u8], 0, 4, 4).unwrap();
        let combined = left.intersect_mask(forged).unwrap().unwrap();
        assert_eq!(combined.null_count(), 2);
        assert!(combined.is_valid(0));
        assert!(!combined.is_valid(1));
        assert!(combined.is_valid(2));
        assert!(!combined.is_valid(3));

        // Unaligned bit offsets exercise the bit-by-bit path.
        let unaligned_left = Validity::try_new(RawBuf::from_vec(vec![0b1_1010_u8]), 1, 4)
            .unwrap()
            .unwrap();
        let unaligned_right = Mask::try_new(&[0b01_1100_u8], 2, 4).unwrap();
        let combined = unaligned_left
            .intersect_mask(unaligned_right)
            .unwrap()
            .unwrap();
        assert_eq!(combined.null_count(), 2);
        assert!(combined.is_valid(0));
        assert!(!combined.is_valid(1));
        assert!(combined.is_valid(2));
        assert!(!combined.is_valid(3));
    }

    #[test]
    fn intersect_matches_bitwise_across_word_boundaries() {
        let left_bytes: Vec<u8> = (0_u8..24).map(|i| i.wrapping_mul(73) ^ 0x5a).collect();
        let right_bytes: Vec<u8> = (0_u8..24).map(|i| i.wrapping_mul(41) ^ 0xa3).collect();
        for (left_off, right_off) in [(0, 0), (0, 5), (3, 11), (7, 1)] {
            for len in [1, 7, 63, 64, 65, 128, 137] {
                let Some(left) =
                    Validity::try_new(RawBuf::from_vec(left_bytes.clone()), left_off, len).unwrap()
                else {
                    continue;
                };
                let right = Mask::try_new(&right_bytes, right_off, len).unwrap();
                let combined = left.intersect_mask(right).unwrap().unwrap();
                let mut expected_valid = 0;
                for i in 0..len {
                    let want =
                        get_bit(&left_bytes, left_off + i) && get_bit(&right_bytes, right_off + i);
                    assert_eq!(
                        combined.is_valid(i),
                        want,
                        "offsets ({left_off},{right_off}) len {len} bit {i}"
                    );
                    expected_valid += usize::from(want);
                }
                assert_eq!(combined.null_count(), len - expected_valid);
            }
        }
    }
}
