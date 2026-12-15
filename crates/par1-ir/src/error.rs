//! Errors of the intermediate representation.
//!
//! Every fallible operation of [`crate::bitmap`], [`crate::buffer`],
//! [`crate::mask`], [`crate::column`], and [`crate::batch`] returns an
//! [`IrError`]. It converts into [`ParquetError`] without losing what failed,
//! so that the kernels, the reader, and the writer can keep returning their
//! own error type.

use std::collections::TryReserveError;
use std::error::Error;
use std::fmt;
use std::mem::ManuallyDrop;

use par1_format::errors::ParquetError;

/// A result with an [`IrError`].
pub type Result<T, E = IrError> = std::result::Result<T, E>;

/// What an [`IrError`] reports.
#[derive(Debug)]
#[non_exhaustive]
pub enum IrErrorKind {
    /// Invalid column data layout or levels.
    Invalid(&'static str),
    /// A bit range does not fit the bitmap it indexes.
    BitRange {
        /// The operation that failed.
        what: &'static str,
        /// The first bit of the range.
        offset: usize,
        /// The number of bits of the range.
        len: usize,
        /// The number of bits of the bitmap.
        available: usize,
    },
    /// A logical window does not fit the mask it is taken from.
    Window {
        /// The first row of the window.
        start: usize,
        /// The number of rows of the window.
        len: usize,
        /// The number of rows of the mask.
        mask_len: usize,
    },
    /// A starting row or a length is past the end of the data it indexes.
    RowRange {
        /// The operation that failed.
        what: &'static str,
        /// The first row.
        start: usize,
        /// The number of rows.
        len: usize,
        /// The number of rows available.
        available: usize,
    },
    /// A count of rows or values does not fit the data it describes.
    Count {
        /// The operation that failed.
        what: &'static str,
        /// The count that does not fit.
        count: usize,
        /// The largest count that fits.
        max: usize,
    },
    /// A value does not fit the offset type of a column.
    OffsetOverflow {
        /// The value that does not fit.
        value: usize,
        /// The width of the offset type in bits.
        bits: u32,
    },
    /// Two buffers that a column joins do not describe the same rows.
    LengthMismatch {
        /// The operation that failed.
        what: &'static str,
        /// The length that was expected.
        expected: usize,
        /// The length that was found.
        actual: usize,
    },
    /// An allocation failed.
    Allocation {
        /// The number of bytes or elements that were requested.
        requested: usize,
        /// The allocator's report.
        reason: TryReserveError,
    },
}

/// An error produced by the intermediate representation, boxed so that
/// `size_of::<Result<()>>() == size_of::<usize>()`.
pub struct IrError(ManuallyDrop<Box<IrErrorKind>>);

const _: () = {
    assert!(size_of::<IrError>() == size_of::<usize>());
    assert!(size_of::<Result<()>>() == size_of::<usize>());
};

impl IrError {
    #[cold]
    #[inline(never)]
    fn from_kind(kind: IrErrorKind) -> Self {
        Self(ManuallyDrop::new(Box::new(kind)))
    }

    /// Returns a reference to the underlying [`IrErrorKind`].
    #[inline]
    #[must_use]
    pub fn kind(&self) -> &IrErrorKind {
        &self.0
    }

    /// Consumes the error and returns its [`IrErrorKind`].
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn into_kind(self) -> IrErrorKind {
        let mut this = ManuallyDrop::new(self);
        // SAFETY: `this` is wrapped in `ManuallyDrop`, suppressing `Drop`.
        *unsafe { ManuallyDrop::take(&mut this.0) }
    }

    /// Invalid physical storage or levels.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn invalid(reason: &'static str) -> Self {
        Self::from_kind(IrErrorKind::Invalid(reason))
    }

    /// The error of a bit range `offset..offset + len` that does not fit a
    /// bitmap of `available` bits.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn bit_range(what: &'static str, offset: usize, len: usize, available: usize) -> Self {
        Self::from_kind(IrErrorKind::BitRange {
            what,
            offset,
            len,
            available,
        })
    }

    /// The error of a window `start..start + len` that does not fit a mask of
    /// `mask_len` rows.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn window(start: usize, len: usize, mask_len: usize) -> Self {
        Self::from_kind(IrErrorKind::Window {
            start,
            len,
            mask_len,
        })
    }

    /// The error of rows `start..start + len` past `available` rows.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn row_range(what: &'static str, start: usize, len: usize, available: usize) -> Self {
        Self::from_kind(IrErrorKind::RowRange {
            what,
            start,
            len,
            available,
        })
    }

    /// The error of a count that does not fit `max`.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn count(what: &'static str, count: usize, max: usize) -> Self {
        Self::from_kind(IrErrorKind::Count { what, count, max })
    }

    /// The error of a value past the largest offset of `bits` bits.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn offset_overflow(value: usize, bits: u32) -> Self {
        Self::from_kind(IrErrorKind::OffsetOverflow { value, bits })
    }

    /// The error of two lengths that should agree.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn length_mismatch(what: &'static str, expected: usize, actual: usize) -> Self {
        Self::from_kind(IrErrorKind::LengthMismatch {
            what,
            expected,
            actual,
        })
    }

    /// The error of a failed allocation of `requested` bytes or elements.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn allocation(requested: usize, reason: TryReserveError) -> Self {
        Self::from_kind(IrErrorKind::Allocation { requested, reason })
    }
}

impl Drop for IrError {
    #[inline(never)]
    fn drop(&mut self) {
        // SAFETY: `self.0` is initialized until dropped here or taken in `into_kind`.
        unsafe { ManuallyDrop::drop(&mut self.0) };
    }
}

impl fmt::Debug for IrError {
    #[inline(never)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.0, f)
    }
}

impl fmt::Display for IrError {
    #[inline(never)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind() {
            IrErrorKind::Invalid(reason) => f.write_str(reason),
            IrErrorKind::BitRange {
                what,
                offset,
                len,
                available,
            } => write!(
                f,
                "{what}: bits {offset}..{offset} + {len} are past the {available} bits of the bitmap"
            ),
            IrErrorKind::Window {
                start,
                len,
                mask_len,
            } => write!(
                f,
                "window {start}..{start} + {len} is past the {mask_len} rows of the mask"
            ),
            IrErrorKind::RowRange {
                what,
                start,
                len,
                available,
            } => write!(
                f,
                "{what}: rows {start}..{start} + {len} are past the {available} rows available"
            ),
            IrErrorKind::Count { what, count, max } => {
                write!(f, "{what}: {count} exceeds the maximum of {max}")
            }
            IrErrorKind::OffsetOverflow { value, bits } => {
                write!(f, "offset {value} exceeds the {bits}-bit offset type")
            }
            IrErrorKind::LengthMismatch {
                what,
                expected,
                actual,
            } => write!(f, "{what}: expected {expected} rows, found {actual}"),
            IrErrorKind::Allocation { requested, reason } => {
                write!(f, "cannot allocate {requested} values: {reason}")
            }
        }
    }
}

impl Error for IrError {
    #[inline(never)]
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self.kind() {
            IrErrorKind::Allocation { reason, .. } => Some(reason),
            _ => None,
        }
    }
}

impl From<IrError> for ParquetError {
    #[cold]
    #[inline(never)]
    fn from(e: IrError) -> Self {
        match e.kind() {
            IrErrorKind::Allocation { .. } => Self::general(e.to_string()),
            _ => Self::invalid_input(e.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use par1_format::errors::ParquetErrorKind;

    #[test]
    fn bounds_errors_name_the_range() {
        let e = IrError::bit_range("mask", 4, 8, 10);
        assert_eq!(
            e.to_string(),
            "mask: bits 4..4 + 8 are past the 10 bits of the bitmap"
        );
        assert!(matches!(
            ParquetError::from(e).kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
        assert!(matches!(
            ParquetError::from(IrError::allocation(8, overflow_error())).kind(),
            ParquetErrorKind::General(_)
        ));
    }

    fn overflow_error() -> TryReserveError {
        let mut v: Vec<u64> = Vec::new();
        v.try_reserve(usize::MAX / 4).unwrap_err()
    }

    #[test]
    fn window_and_row_errors_are_distinct() {
        assert_eq!(
            IrError::window(2, 9, 10).to_string(),
            "window 2..2 + 9 is past the 10 rows of the mask"
        );
        assert_eq!(
            IrError::row_range("column", 2, 9, 10).to_string(),
            "column: rows 2..2 + 9 are past the 10 rows available"
        );
    }
}
