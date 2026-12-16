//! Arrow-free offsets.
//!
//! A list or a byte array stores `i32` or `i64` offsets into its child or its
//! values. [`Offset`] is the sealed trait that the two types implement, with
//! the operations the kernels, the reader, and the writer need, and the same
//! constants as `arrow_array::OffsetSizeTrait` (`IS_LARGE`, `MAX_OFFSET`), so
//! that a generic function can move from one to the other without changing
//! its arithmetic.

use crate::error::IrError;

mod sealed {
    pub trait Sealed {}

    impl Sealed for i32 {}
    impl Sealed for i64 {}
}

/// An `i32` or an `i64` offset.
///
/// The crate builds only non-negative offsets. [`Self::usize_as`] casts
/// without a check; use [`Self::try_from_usize`] for untrusted lengths.
pub trait Offset: sealed::Sealed + Copy + Ord + Default + Send + Sync + 'static {
    /// Whether the offset is 64 bits wide.
    const IS_LARGE: bool;
    /// The width of the offset in bytes.
    const BYTES: usize;
    /// The largest offset the type holds.
    const MAX_OFFSET: usize;
    /// The offset zero.
    const ZERO: Self;

    /// `value` as an offset, wrapping like an `as` cast.
    #[must_use]
    fn usize_as(value: usize) -> Self;

    /// `value` as an offset, or `None` when it does not fit.
    #[must_use]
    fn from_usize(value: usize) -> Option<Self>;

    /// `value` as an offset, or an error when it does not fit.
    fn try_from_usize(value: usize) -> Result<Self, IrError> {
        Self::from_usize(value)
            .ok_or_else(|| IrError::offset_overflow(value, 8 * Self::BYTES as u32))
    }

    /// The offset as a `usize`.
    #[must_use]
    fn as_usize(self) -> usize;

    /// The offset as a `usize`, returning `None` if it is negative or overflows
    /// `usize`.
    #[must_use]
    fn try_as_usize(self) -> Option<usize>;

    /// Checked addition within the offset's signed integer range.
    #[must_use]
    fn checked_add(self, rhs: Self) -> Option<Self>;

    /// The offset zero, as a function for generic contexts.
    #[inline]
    fn zero() -> Self {
        Self::ZERO
    }

    /// The little-endian bytes of the offset, in the first [`Self::BYTES`]
    /// bytes of the word; the rest are zero.
    #[must_use]
    fn to_le_bytes(self) -> [u8; 8];

    /// The offset of the first [`Self::BYTES`] of `bytes`, or an error when
    /// `bytes` is shorter.
    fn from_le_bytes(bytes: &[u8]) -> Result<Self, IrError>;
}

impl Offset for i32 {
    const IS_LARGE: bool = false;
    const BYTES: usize = 4;
    const MAX_OFFSET: usize = i32::MAX as usize;
    const ZERO: Self = 0;

    #[inline]
    fn usize_as(value: usize) -> Self {
        value as Self
    }

    #[inline]
    fn from_usize(value: usize) -> Option<Self> {
        Self::try_from(value).ok()
    }

    #[inline]
    fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    fn try_as_usize(self) -> Option<usize> {
        usize::try_from(self).ok()
    }

    #[inline]
    fn checked_add(self, rhs: Self) -> Option<Self> {
        Self::checked_add(self, rhs)
    }

    #[inline]
    fn to_le_bytes(self) -> [u8; 8] {
        let bytes = self.to_le_bytes();
        let mut out = [0u8; 8];
        out[..bytes.len()].copy_from_slice(&bytes);
        out
    }

    fn from_le_bytes(bytes: &[u8]) -> Result<Self, IrError> {
        let bytes = bytes
            .get(..4)
            .ok_or_else(|| IrError::length_mismatch("i32 offset", 4, bytes.len()))?;
        let mut buf = [0u8; 4];
        buf.copy_from_slice(bytes);
        Ok(Self::from_le_bytes(buf))
    }
}

impl Offset for i64 {
    const IS_LARGE: bool = true;
    const BYTES: usize = 8;
    const MAX_OFFSET: usize = i64::MAX as usize;
    const ZERO: Self = 0;

    #[inline]
    fn usize_as(value: usize) -> Self {
        value as Self
    }

    #[inline]
    fn from_usize(value: usize) -> Option<Self> {
        Self::try_from(value).ok()
    }

    #[inline]
    fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    fn try_as_usize(self) -> Option<usize> {
        usize::try_from(self).ok()
    }

    #[inline]
    fn checked_add(self, rhs: Self) -> Option<Self> {
        Self::checked_add(self, rhs)
    }

    #[inline]
    fn to_le_bytes(self) -> [u8; 8] {
        self.to_le_bytes()
    }

    fn from_le_bytes(bytes: &[u8]) -> Result<Self, IrError> {
        let bytes = bytes
            .get(..8)
            .ok_or_else(|| IrError::length_mismatch("i64 offset", 8, bytes.len()))?;
        let mut buf = [0u8; 8];
        buf.copy_from_slice(bytes);
        Ok(Self::from_le_bytes(buf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip<O: Offset + std::fmt::Debug>() {
        for value in [0, 1, 7, 255, 256, 65_537, O::MAX_OFFSET - 1, O::MAX_OFFSET] {
            let offset = O::try_from_usize(value).unwrap();
            assert_eq!(offset.as_usize(), value);
            assert_eq!(O::from_usize(value), Some(offset));
            assert_eq!(
                offset.to_le_bytes()[..O::BYTES],
                (value as u64).to_le_bytes()[..O::BYTES]
            );
            assert_eq!(O::from_le_bytes(&offset.to_le_bytes()).unwrap(), offset);
        }
        assert!(O::from_usize(usize::MAX).is_none());
        assert!(O::try_from_usize(usize::MAX).is_err());
        assert!(O::from_le_bytes(&[0; 3]).is_err());
        assert_eq!(O::zero(), O::ZERO);
    }

    #[test]
    fn both_widths_roundtrip() {
        roundtrip::<i32>();
        roundtrip::<i64>();
        const {
            assert!(!i32::IS_LARGE);
            assert!(i64::IS_LARGE);
        }
        assert_eq!(i32::MAX_OFFSET, i32::MAX as usize);
        assert_eq!(i64::MAX_OFFSET, i64::MAX as usize);
    }

    #[test]
    fn generic_arithmetic_keeps_the_width() {
        fn add<O: Offset>(a: O, b: usize) -> O {
            O::usize_as(a.as_usize() + b)
        }
        assert_eq!(add(3i32, 4), 7);
        assert_eq!(add(3i64, 4), 7);
    }
}
