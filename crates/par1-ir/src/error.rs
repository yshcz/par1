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

use par1_format::errors::ParquetError;

/// A result with an [`IrError`].
pub type Result<T, E = IrError> = std::result::Result<T, E>;

/// What an [`IrError`] reports.
#[derive(Debug)]
#[non_exhaustive]
pub enum IrError {
    /// Invalid physical storage or levels.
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

impl IrError {
    /// The error of a bit range `offset..offset + len` that does not fit a
    /// bitmap of `available` bits.
    #[cold]
    pub fn bit_range(what: &'static str, offset: usize, len: usize, available: usize) -> Self {
        Self::BitRange {
            what,
            offset,
            len,
            available,
        }
    }

    /// The error of a window `start..start + len` that does not fit a mask of
    /// `mask_len` rows.
    #[cold]
    pub fn window(start: usize, len: usize, mask_len: usize) -> Self {
        Self::Window {
            start,
            len,
            mask_len,
        }
    }

    /// The error of rows `start..start + len` past `available` rows.
    #[cold]
    pub fn row_range(what: &'static str, start: usize, len: usize, available: usize) -> Self {
        Self::RowRange {
            what,
            start,
            len,
            available,
        }
    }

    /// The error of a count that does not fit `max`.
    #[cold]
    pub fn count(what: &'static str, count: usize, max: usize) -> Self {
        Self::Count { what, count, max }
    }

    /// The error of a value past the largest offset of `bits` bits.
    #[cold]
    pub fn offset_overflow(value: usize, bits: u32) -> Self {
        Self::OffsetOverflow { value, bits }
    }

    /// The error of two lengths that should agree.
    #[cold]
    pub fn length_mismatch(what: &'static str, expected: usize, actual: usize) -> Self {
        Self::LengthMismatch {
            what,
            expected,
            actual,
        }
    }

    /// The error of a failed allocation of `requested` bytes or elements.
    #[cold]
    pub fn allocation(requested: usize, reason: TryReserveError) -> Self {
        Self::Allocation { requested, reason }
    }
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => f.write_str(reason),
            Self::BitRange {
                what,
                offset,
                len,
                available,
            } => write!(
                f,
                "{what}: bits {offset}..{offset} + {len} are past the {available} bits of the bitmap"
            ),
            Self::Window {
                start,
                len,
                mask_len,
            } => write!(
                f,
                "window {start}..{start} + {len} is past the {mask_len} rows of the mask"
            ),
            Self::RowRange {
                what,
                start,
                len,
                available,
            } => write!(
                f,
                "{what}: rows {start}..{start} + {len} are past the {available} rows available"
            ),
            Self::Count { what, count, max } => {
                write!(f, "{what}: {count} exceeds the maximum of {max}")
            }
            Self::OffsetOverflow { value, bits } => {
                write!(f, "offset {value} exceeds the {bits}-bit offset type")
            }
            Self::LengthMismatch {
                what,
                expected,
                actual,
            } => write!(f, "{what}: expected {expected} rows, found {actual}"),
            Self::Allocation { requested, reason } => {
                write!(f, "cannot allocate {requested} values: {reason}")
            }
        }
    }
}

impl Error for IrError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Allocation { reason, .. } => Some(reason),
            _ => None,
        }
    }
}

impl From<IrError> for ParquetError {
    fn from(e: IrError) -> Self {
        match e {
            IrError::Allocation { .. } => Self::General(e.to_string()),
            e => Self::InvalidInput(e.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_errors_name_the_range() {
        let e = IrError::bit_range("mask", 4, 8, 10);
        assert_eq!(
            e.to_string(),
            "mask: bits 4..4 + 8 are past the 10 bits of the bitmap"
        );
        assert!(matches!(
            ParquetError::from(e),
            ParquetError::InvalidInput(_)
        ));
        assert!(matches!(
            ParquetError::from(IrError::allocation(8, overflow_error())),
            ParquetError::General(_)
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
