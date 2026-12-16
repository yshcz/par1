//! Compact, immutable column null bitmaps backed by [`BitBuf`].
//!
//! [`Validity`] wraps a non-empty [`BitBuf`] whose verified count is strictly
//! less than its length (`1..=len` nulls). All-valid and zero-row bitmaps
//! normalize to `None` on construction so callers can test `validity.is_none()`
//! in one branch without scanning.
//!
//! Strict non-empty slicing via [`Validity::slice_lazy`] or
//! [`Validity::into_slice_lazy`] stays O(1) without atomics by clearing the
//! inner [`BitCount`] to unknown (`known_null_count() == None`, so a lazy slice
//! may temporarily cover zero nulls). Calling [`Validity::into_normalized`]
//! recounts a lazy slice and collapses an all-valid window to `None`.

use std::num::NonZeroUsize;

use crate::bit::{BitChunks, BitCount, bytes_for_bits, low_bits};
use crate::bitmap::{BitBuf, BitBuilder};
use crate::buffer::RawBuf;
use crate::error::{IrError, Result};
use crate::mask::BitSlice;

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

/// An immutable, non-empty LSB-first validity bitmap slice wrapping [`BitBuf`].
///
/// Every non-lazy constructor normalizes an all-valid (or zero-row) bitmap to
/// `None` and stores a verified null count strictly in `1..=self.len()`.
/// Calling [`Self::slice_lazy`] or [`Self::into_slice_lazy`] on a strict
/// non-empty subrange leaves the count unverified (`known_null_count() == None`)
/// until queried with [`Self::null_count`] or restored to the strictly positive
/// invariant via [`Self::into_normalized`].
#[derive(Clone, Debug)]
pub struct Validity {
    buf: BitBuf,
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
        if len == usize::MAX {
            return Err(IrError::bit_range(
                "validity",
                bit_offset,
                len,
                bits.len().saturating_mul(8),
            ));
        }
        check_bit_range("validity", bits.len(), bit_offset, len)?;
        let buf = BitBuf::try_new(bits, bit_offset, len)?;
        Ok(Self::from_bit_buf(buf))
    }

    /// Validates bit bounds and attaches a caller-verified `valid_count`,
    /// normalizing all-valid and empty windows to `Ok(None)` without rescanning
    /// when `valid_count` is already verified.
    ///
    /// # Safety
    ///
    /// If `valid_count.verified()` is `Some(valid)`, `valid` must equal the
    /// exact number of set (`1`) bits in `[bit_offset, bit_offset + len)` of
    /// `bits`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if `len == usize::MAX` or the
    /// range exceeds `bits`, or [`crate::IrErrorKind::Count`] if a verified
    /// count exceeds `len`.
    pub unsafe fn with_count(
        bits: RawBuf,
        bit_offset: usize,
        len: usize,
        valid_count: BitCount,
    ) -> Result<Option<Self>> {
        if len == usize::MAX {
            return Err(IrError::bit_range(
                "validity",
                bit_offset,
                len,
                bits.len().saturating_mul(8),
            ));
        }
        check_bit_range("validity", bits.len(), bit_offset, len)?;
        // SAFETY: caller guarantees `valid_count` matches `bits[bit_offset..bit_offset + len]`.
        let buf = unsafe { BitBuf::with_count(bits, bit_offset, len, valid_count)? };
        Ok(Self::from_bit_buf(buf))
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
        if null_count > len {
            return Err(IrError::count("null count", null_count, len));
        }
        // SAFETY: `null_count <= len` and caller guarantees it equals cleared bits,
        // so `len - null_count` equals the exact set-bit count.
        let valid = unsafe { BitCount::assume_verified(len - null_count) };
        // SAFETY: forwarded from caller.
        unsafe { Self::with_count(bits, bit_offset, len, valid) }
    }

    /// Converts an owned [`BitBuf`] into a normalized [`Validity`], reusing any
    /// already-verified [`BitCount`] without rescanning and returning `None`
    /// when every bit is set (or `buf` is empty).
    #[inline]
    #[must_use]
    pub fn from_bit_buf(mut buf: BitBuf) -> Option<Self> {
        if buf.is_empty() {
            return None;
        }
        let valid = buf.count_set();
        if valid == buf.len() {
            return None;
        }
        buf.count = BitCount::new_verified(valid);
        Some(Self { buf })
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
        if len == 0 {
            return Ok(None);
        }
        let byte_len = bytes_for_bits(len);
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(byte_len)
            .map_err(|_| IrError::count("validity bytes", byte_len, isize::MAX as usize))?;
        bytes.resize(byte_len, 0_u8);
        Ok(Some(Self {
            buf: BitBuf {
                bits: RawBuf::from_vec(bytes),
                offset: 0,
                len,
                count: BitCount::new_verified(0),
            },
        }))
    }

    /// Copies the packed bytes backing `mask`, reusing its verified count if
    /// present (or counting set bits once), and normalizes an all-valid window
    /// to `None` without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if `mask.len() == usize::MAX`,
    /// or [`crate::IrErrorKind::Count`] if reserving the copy fails.
    pub fn from_mask(mask: BitSlice<'_>) -> Result<Option<Self>> {
        if mask.is_empty() {
            return Ok(None);
        }
        if mask.len() == usize::MAX {
            return Err(IrError::bit_range(
                "validity",
                mask.offset(),
                mask.len(),
                mask.bytes().len().saturating_mul(8),
            ));
        }
        let valid = mask.valid_count();
        if valid == mask.len() {
            return Ok(None);
        }
        let start_byte = mask.offset() / 8;
        let bit_off = mask.offset() % 8;
        let byte_len = bytes_for_bits(bit_off + mask.len());
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(byte_len)
            .map_err(|_| IrError::count("validity bytes", byte_len, isize::MAX as usize))?;
        bytes.extend_from_slice(&mask.bytes()[start_byte..start_byte + byte_len]);
        Ok(Some(Self {
            buf: BitBuf {
                bits: RawBuf::from_vec(bytes),
                offset: bit_off,
                len: mask.len(),
                count: BitCount::new_verified(valid),
            },
        }))
    }

    pub(crate) fn and_mask_opt(existing: Option<Self>, mask: BitSlice<'_>) -> Result<Option<Self>> {
        match existing {
            Some(existing) => existing.intersect_mask(mask),
            None => Self::from_mask(mask),
        }
    }

    /// Borrows the underlying [`BitBuf`].
    #[inline]
    #[must_use]
    pub const fn as_bit_buf(&self) -> &BitBuf {
        &self.buf
    }

    /// Number of logical rows covered by this validity window.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.buf.len
    }

    /// Whether this validity window spans zero rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.buf.len == 0
    }

    /// First bit position inside [`Self::bits`].
    #[inline]
    #[must_use]
    pub const fn bit_offset(&self) -> usize {
        self.buf.offset
    }

    /// The underlying packed bitmap buffer before applying [`Self::bit_offset`].
    #[inline]
    #[must_use]
    pub const fn bits(&self) -> &RawBuf {
        &self.buf.bits
    }

    /// The cached exact non-zero null count, or `None` after a strict lazy
    /// slice whose nulls have not yet been recounted.
    #[inline]
    #[must_use]
    pub const fn known_null_count(&self) -> Option<NonZeroUsize> {
        match self.buf.count.verified() {
            Some(valid) => NonZeroUsize::new(self.buf.len - valid),
            None => None,
        }
    }

    /// Exact number of null rows in this window.
    #[inline]
    #[must_use]
    pub fn null_count(&self) -> usize {
        self.buf.len - self.buf.count_set()
    }

    /// Whether row `index` is valid (`1`), or `false` if out of bounds.
    #[inline]
    #[must_use]
    pub fn is_valid(&self, index: usize) -> bool {
        self.buf.is_valid(index)
    }

    /// Borrows this window as a [`BitSlice`], carrying the verified valid count
    /// when already cached.
    #[inline]
    #[must_use]
    pub fn mask(&self) -> BitSlice<'_> {
        self.buf.mask()
    }

    /// Borrows a subwindow `[start, start + len)` as a [`BitSlice`], reusing
    /// the verified count only when the full window (or an empty window) is
    /// requested.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Window`] if `[start, start + len)` exceeds
    /// `self.len()`.
    #[inline]
    pub fn mask_window(&self, start: usize, len: usize) -> Result<BitSlice<'_>> {
        self.buf.mask().window(start, len)
    }

    /// Narrows the window by value in O(1) without popcounting strict slices.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Window`] if `[start, start + len)` exceeds
    /// `self.len()`.
    #[inline]
    pub fn into_slice_lazy(self, start: usize, len: usize) -> Result<Option<Self>> {
        let buf = self.buf.slice(start, len)?;
        if buf.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self { buf }))
    }

    /// Clones and narrows the window in O(1) without popcounting strict slices.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Window`] if `[start, start + len)` exceeds
    /// `self.len()`.
    #[inline]
    pub fn slice_lazy(&self, start: usize, len: usize) -> Result<Option<Self>> {
        let buf = self.buf.slice_ref(start, len)?;
        if buf.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self { buf }))
    }

    /// Ensures the cached null count is populated, collapsing an all-valid
    /// lazily sliced window to `None`.
    ///
    /// Normalized instances return in O(1) without reading bitmap bytes.
    #[inline]
    #[must_use]
    pub fn into_normalized(self) -> Option<Self> {
        Self::from_bit_buf(self.buf)
    }

    /// Intersects `self` bitwise with `other`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::LengthMismatch`] if
    /// `other.len() != self.len()`.
    pub fn intersect_mask(&self, other: BitSlice<'_>) -> Result<Option<Self>> {
        if other.len() != self.len() {
            return Err(IrError::length_mismatch(
                "validity",
                self.len(),
                other.len(),
            ));
        }
        let len = self.len();
        if len == 0 {
            return Ok(None);
        }
        let mut bits = BitBuilder::try_with_capacity(len)?;
        let left_words = BitChunks::new(self.bits().as_bytes(), self.bit_offset(), len);
        let right_words = BitChunks::new(other.bytes(), other.offset(), len);
        for (at, (left, right)) in (0..len)
            .step_by(64)
            .zip(left_words.iter_padded().zip(right_words.iter_padded()))
        {
            let width = (len - at).min(64);
            let kept = left & right & low_bits(width as u32);
            bits.append_word(kept, width);
        }
        Ok(bits.finish_validity())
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
        let null_count = self.known_null_count();
        (self.buf.bits, self.buf.offset, self.buf.len, null_count)
    }
}

impl BitBuilder {
    /// Finishes the bitmap and converts it into a [`Validity`], reusing the
    /// verified count without rescanning and returning `None` when every bit is
    /// set.
    #[must_use]
    pub fn finish_validity(self) -> Option<Validity> {
        Validity::from_bit_buf(self.finish_bit_buf())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bit::get_bit;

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
    fn bit_builder_and_from_bit_buf_preserve_verified_count() {
        let mut builder = BitBuilder::new(8);
        builder.append_word(0b1011_0101, 8);
        assert_eq!(builder.known_ones(), Some(5));
        let bit_buf = builder.finish_bit_buf();
        assert_eq!(bit_buf.known_set_count(), Some(5));
        let validity = Validity::from_bit_buf(bit_buf).unwrap();
        assert_eq!(validity.known_null_count().map(NonZeroUsize::get), Some(3));

        let mut all_valid = BitBuilder::new(5);
        all_valid.append_n(5, true);
        assert_eq!(all_valid.known_ones(), Some(5));
        assert!(all_valid.finish_validity().is_none());

        let mut raw_mut = BitBuilder::new(8);
        raw_mut.append_word(0b1111_0000, 8);
        assert_eq!(raw_mut.known_ones(), Some(4));
        raw_mut.as_slice_mut()[0] = 0b0000_0011;
        assert_eq!(raw_mut.known_ones(), None);
        let validity = raw_mut.finish_validity().unwrap();
        assert_eq!(validity.null_count(), 6);
    }

    #[test]
    fn intersect_handles_aligned_and_unaligned_slices() {
        let left = Validity::try_new(RawBuf::from_vec(vec![0b1101_u8]), 0, 4)
            .unwrap()
            .unwrap();
        let right = BitSlice::try_new(&[0b0111_u8], 0, 4).unwrap().verify();
        let combined = left.intersect_mask(right).unwrap().unwrap();
        assert_eq!(combined.known_null_count().map(NonZeroUsize::get), Some(2));
        assert!(combined.is_valid(0));
        assert!(!combined.is_valid(1));
        assert!(combined.is_valid(2));
        assert!(!combined.is_valid(3));

        let unaligned_left = Validity::try_new(RawBuf::from_vec(vec![0b1_1010_u8]), 1, 4)
            .unwrap()
            .unwrap();
        let unaligned_right = BitSlice::try_new(&[0b01_1100_u8], 2, 4).unwrap();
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
                let right = BitSlice::try_new(&right_bytes, right_off, len).unwrap();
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
