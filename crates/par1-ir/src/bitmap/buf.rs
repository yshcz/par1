//! Private-field invariant core for [`BitBuf`] and [`Validity`].

use crate::bit::{BitCount, bytes_for_bits, check_bit_range, count_set_bits};
use crate::buffer::RawBuf;
use crate::error::{IrError, Result};
use crate::mask::BitSlice;

/// An owned immutable window of packed bits, numbered least significant bit
/// first in each byte, paired with a sound cached [`BitCount`].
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
    pub fn slice(mut self, offset: usize, len: usize) -> Result<Self> {
        let window = self.mask().window(offset, len)?;
        let (new_offset, new_count) = (window.offset(), window.count());
        self.offset = new_offset;
        self.count = new_count;
        self.len = len;
        Ok(self)
    }

    #[inline]
    pub(crate) fn slice_ref(&self, offset: usize, len: usize) -> Result<Self> {
        let window = self.mask().window(offset, len)?;
        Ok(Self {
            bits: self.bits.clone(),
            offset: window.offset(),
            len,
            count: window.count(),
        })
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
    #[expect(
        unsafe_code,
        reason = "attaches a caller-verified null count without rescanning the bitmap"
    )]
    pub unsafe fn with_null_count_unchecked(
        bits: RawBuf,
        bit_offset: usize,
        len: usize,
        null_count: usize,
    ) -> Result<Option<Self>> {
        if null_count > len {
            return Err(IrError::count("null count", null_count, len));
        }
        if len == usize::MAX {
            return Err(IrError::bit_range(
                "validity",
                bit_offset,
                len,
                bits.len().saturating_mul(8),
            ));
        }
        check_bit_range("validity", bits.len(), bit_offset, len)?;
        let mut buf = BitBuf::try_new(bits, bit_offset, len)?;
        let valid = len - null_count;
        debug_assert_eq!(
            count_set_bits(buf.bits.as_bytes(), bit_offset, len),
            valid,
            "verified Validity count did not match bitmap"
        );
        buf.count = BitCount::new_verified(valid);
        Ok(Self::from_bit_buf(buf))
    }

    /// Validates bit bounds and constructs a normalized [`Validity`], reusing
    /// `mask`'s verified set-bit count without rescanning when `raw` and
    /// `bit_offset` refer to the exact same immutable backing bytes and offset
    /// as `mask`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if `[bit_offset, bit_offset +
    /// mask.len())` overflows or exceeds `raw`.
    pub fn try_from_raw_matching(
        raw: RawBuf,
        bit_offset: usize,
        mask: BitSlice<'_>,
    ) -> Result<Option<Self>> {
        let len = mask.len();
        let mut buf = BitBuf::try_new(raw, bit_offset, len)?;
        let same_backing = bit_offset == mask.offset()
            && buf
                .bits
                .as_bytes()
                .get(..mask.bytes().len())
                .is_some_and(|prefix| std::ptr::eq(prefix, mask.bytes()));
        if same_backing && let Some(valid) = mask.known_valid_count() {
            debug_assert_eq!(count_set_bits(buf.bits.as_bytes(), bit_offset, len), valid);
            buf.count = BitCount::new_verified(valid);
        }
        Ok(Self::from_bit_buf(buf))
    }

    /// Converts an owned [`BitBuf`] into a normalized [`Validity`], reusing any
    /// already-verified [`BitCount`] without rescanning and returning `None`
    /// when every bit is set (or `buf` is empty).
    #[inline]
    #[must_use]
    pub fn from_bit_buf(buf: BitBuf) -> Option<Self> {
        if buf.len == 0 {
            return None;
        }
        let buf = buf.verify();
        if buf.count.verified() == Some(buf.len) {
            return None;
        }
        Some(Self { buf })
    }

    /// Borrows the underlying [`BitBuf`].
    #[inline]
    #[must_use]
    pub const fn as_bit_buf(&self) -> &BitBuf {
        &self.buf
    }

    /// Consumes this validity and returns its underlying [`BitBuf`].
    #[inline]
    #[must_use]
    pub(crate) fn into_bit_buf(self) -> BitBuf {
        self.buf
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
        if buf.len == 0 {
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
        if buf.len == 0 {
            return Ok(None);
        }
        Ok(Some(Self { buf }))
    }
}
