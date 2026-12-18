//! Private-field invariant core for [`BitBuf`].

use crate::bit::{BitCount, bytes_for_bits, count_set_bits};
use crate::buffer::RawBuf;
use crate::error::{IrError, Result};
use crate::mask::BitSlice;

/// An owned immutable window of packed bits, numbered least significant bit
/// first in each byte, paired with a sound cached [`BitCount`].
///
/// Build a `BitBuf` from an existing [`RawBuf`] with [`Self::try_new`] or from
/// a [`super::BitBuilder`] with [`super::BitBuilder::finish_bit_buf`]. Borrow
/// it as a [`BitSlice`] via [`Self::mask`], narrow it in O(1) with
/// [`Self::slice`] or [`Self::into_slice`], and query or materialize the
/// set-bit count with [`Self::count_set`] and [`Self::verify`]. For column
/// nullability that normalizes all-valid windows to `None`, convert via
/// [`crate::Validity::from_bit_buf`].
#[derive(Debug, Clone)]
pub struct BitBuf {
    bits: RawBuf,
    offset: usize,
    len: usize,
    count: BitCount,
}

impl BitBuf {
    /// Creates a bitmap over `len` bits starting at bit `offset` without
    /// counting set bits (empty windows carry a verified count of `0`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if the window exceeds `bits`.
    pub fn try_new(bits: RawBuf, offset: usize, len: usize) -> Result<Self> {
        let slice = BitSlice::try_new(bits.as_bytes(), offset, len)?;
        let count = slice.count();
        Ok(Self {
            bits,
            offset,
            len,
            count,
        })
    }

    /// Constructs a [`BitBuf`] from a finished [`super::BitBuilder`] payload.
    #[inline]
    pub(super) fn from_builder(bits: RawBuf, len: usize, count: BitCount) -> Self {
        debug_assert!(len <= bits.len().saturating_mul(8));
        if let Some(ones) = count.verified() {
            debug_assert_eq!(count_set_bits(bits.as_bytes(), 0, len), ones);
        }
        Self {
            bits,
            offset: 0,
            len,
            count,
        }
    }

    /// Allocates an all-zero bitmap of `len` bits with verified set count `0`.
    pub(crate) fn try_zeroed(len: usize) -> Result<Self> {
        let byte_len = bytes_for_bits(len);
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(byte_len)
            .map_err(|_| IrError::count("validity bytes", byte_len, isize::MAX as usize))?;
        bytes.resize(byte_len, 0_u8);
        Ok(Self {
            bits: RawBuf::from_vec(bytes),
            offset: 0,
            len,
            count: BitCount::new_verified(0),
        })
    }

    /// Copies the packed bytes backing `mask`, preserving its cached [`BitCount`].
    pub(crate) fn try_from_mask(mask: BitSlice<'_>) -> Result<Self> {
        let start_byte = mask.offset() / 8;
        let bit_off = mask.offset() % 8;
        let byte_len = bytes_for_bits(bit_off + mask.len());
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(byte_len)
            .map_err(|_| IrError::count("validity bytes", byte_len, isize::MAX as usize))?;
        bytes.extend_from_slice(&mask.bytes()[start_byte..start_byte + byte_len]);
        Ok(Self {
            bits: RawBuf::from_vec(bytes),
            offset: bit_off,
            len: mask.len(),
            count: mask.count(),
        })
    }

    /// Validates bit bounds and constructs a [`BitBuf`], reusing `mask`'s
    /// verified set-bit count without rescanning when `raw` and `offset` refer
    /// to the exact same immutable backing bytes and offset as `mask`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if `[offset, offset +
    /// mask.len())` overflows or exceeds `raw`.
    pub(crate) fn try_from_raw_matching(
        raw: RawBuf,
        offset: usize,
        mask: BitSlice<'_>,
    ) -> Result<Self> {
        let len = mask.len();
        let mut buf = Self::try_new(raw, offset, len)?;
        let same_backing = offset == mask.offset()
            && buf
                .bits
                .as_bytes()
                .get(..mask.bytes().len())
                .is_some_and(|prefix| std::ptr::eq(prefix, mask.bytes()));
        if same_backing && let Some(valid) = mask.known_valid_count() {
            debug_assert_eq!(count_set_bits(buf.bits.as_bytes(), offset, len), valid);
            buf.count = BitCount::new_verified(valid);
        }
        Ok(buf)
    }

    /// Ensures the cached set-bit count is verified, returning `self` unchanged
    /// in O(1) when already verified or popcounting the window once otherwise.
    #[inline]
    #[must_use]
    pub fn verify(mut self) -> Self {
        if !self.count.is_verified() {
            let valid = count_set_bits(self.bits.as_bytes(), self.offset, self.len);
            self.count = BitCount::new_verified(valid);
        }
        self
    }

    /// Borrows this bitmap as a [`BitSlice`] with its verified count, if any.
    #[inline]
    #[must_use]
    pub fn mask(&self) -> BitSlice<'_> {
        BitSlice::from_checked(self.bits.as_bytes(), self.offset, self.len, self.count)
    }

    /// Underlying backing buffer before applying [`Self::offset`].
    #[inline]
    #[must_use]
    pub const fn bits(&self) -> &RawBuf {
        &self.bits
    }

    /// Starting bit index within [`Self::bits`].
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// The number of bits in this window, set or unset.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Cached [`BitCount`] for this window.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> BitCount {
        self.count
    }

    /// Moves out the backing buffer, bit offset, and bit length.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (RawBuf, usize, usize) {
        (self.bits, self.offset, self.len)
    }

    /// Narrows this bitmap to a window relative to its start without copying.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Window`] if the window exceeds `self.len()`.
    #[inline]
    pub fn slice(&self, offset: usize, len: usize) -> Result<Self> {
        let window = self.mask().window(offset, len)?;
        Ok(Self {
            bits: self.bits.clone(),
            offset: window.offset(),
            len,
            count: window.count(),
        })
    }

    /// Narrows this bitmap by value in O(1) without promoting the underlying
    /// buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Window`] if the window exceeds `self.len()`.
    #[inline]
    pub fn into_slice(mut self, offset: usize, len: usize) -> Result<Self> {
        let window = self.mask().window(offset, len)?;
        let (new_offset, new_count) = (window.offset(), window.count());
        self.offset = new_offset;
        self.count = new_count;
        self.len = len;
        Ok(self)
    }
}
