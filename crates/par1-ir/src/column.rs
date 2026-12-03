//! Physical column storage and logical row windows.
//!
//! Owned buffers retain their typed vectors so an adapter can take over the
//! allocations. Shared buffers can refer to external input without copying.
//! The logical data type and child field metadata live in the schema.

use crate::buffer::SharedBuffer;
use crate::error::{IrError, Result};
use crate::mask::Mask;

/// Storage for contiguous values in native byte order.
#[derive(Debug)]
pub enum Values<T> {
    /// Values owned by the decoder.
    Owned(Vec<T>),
    /// Values kept alive by a shared byte allocation.
    Shared(SharedBuffer),
}

mod sealed {
    pub trait Sealed {}
}

/// Scalar representations with no padding or invalid bit patterns.
///
/// This trait is sealed so shared bytes can be reinterpreted as these values.
pub trait Scalar: sealed::Sealed + Copy + Send + Sync + 'static {}

macro_rules! scalars {
    ($($t:ty),+ $(,)?) => {$(
        impl sealed::Sealed for $t {}
        impl Scalar for $t {}
    )+};
}

/// A signed 256-bit integer, as a low unsigned and a high signed limb.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Int256 {
    /// Low 128 bits.
    pub low: u128,
    /// High 128 bits.
    pub high: i128,
}

/// A calendar interval of days and milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct DayTime {
    /// Days.
    pub days: i32,
    /// Milliseconds.
    pub milliseconds: i32,
}

/// A calendar interval of months, days, and nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct MonthDayNano {
    /// Months.
    pub months: i32,
    /// Days.
    pub days: i32,
    /// Nanoseconds.
    pub nanoseconds: i64,
}

scalars!(
    u8,
    i8,
    u16,
    i16,
    u32,
    i32,
    u64,
    i64,
    u128,
    i128,
    f32,
    f64,
    Int256,
    DayTime,
    MonthDayNano
);

impl<T: Scalar> Values<T> {
    /// Borrows the values, rejecting misaligned or partial shared scalars.
    #[inline]
    pub fn as_slice(&self) -> Result<&[T]> {
        match self {
            Self::Owned(values) => Ok(values),
            Self::Shared(buffer) if buffer.is_empty() => Ok(&[]),
            Self::Shared(buffer) => {
                // SAFETY: Scalar is sealed to types with no padding or
                // invalid bit patterns. align_to returns aligned values.
                let (head, values, tail) = unsafe { buffer.bytes().align_to::<T>() };
                if head.is_empty() && tail.is_empty() {
                    Ok(values)
                } else {
                    Err(IrError::Invalid("misaligned or partial shared scalars"))
                }
            }
        }
    }
}

impl Values<u8> {
    /// The bytes, regardless of their owner.
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::Owned(values) => values,
            Self::Shared(buffer) => buffer.bytes(),
        }
    }
}

/// A validity bitmap, with its own bit offset independent of the values.
#[derive(Debug)]
pub struct IrNulls {
    bits: Values<u8>,
    offset: usize,
    len: usize,
    null_count: Option<usize>,
}

impl IrNulls {
    /// Validates bitmap bounds and the range of a supplied null count.
    ///
    /// A supplied count must match the bitmap; it is not recomputed.
    pub fn new(
        bits: Values<u8>,
        offset: usize,
        len: usize,
        null_count: Option<usize>,
    ) -> Result<Self> {
        Mask::new(bits.bytes(), offset, len)?;
        if let Some(count) = null_count
            && count > len
        {
            return Err(IrError::count("null count", count, len));
        }
        Ok(Self {
            bits,
            offset,
            len,
            null_count,
        })
    }

    /// The borrowed validity window, with its known count if supplied.
    pub fn mask(&self) -> Mask<'_> {
        match self.null_count {
            Some(count) => {
                Mask::with_valid(self.bits.bytes(), self.offset, self.len, self.len - count)
            }
            None => Mask::new(self.bits.bytes(), self.offset, self.len),
        }
        .expect("validity window was checked")
    }

    /// The number of logical rows.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether this bitmap has no logical rows.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The number of null rows, counted on demand if not supplied.
    pub fn null_count(&self) -> usize {
        self.mask().nulls()
    }

    /// Moves out the bitmap, offset, length, and any known null count.
    pub fn into_parts(self) -> (Values<u8>, usize, usize, Option<usize>) {
        (self.bits, self.offset, self.len, self.null_count)
    }

    /// Narrows the logical window without copying the bitmap.
    pub fn slice(mut self, start: usize, len: usize) -> Result<Self> {
        self.mask().window(start, len)?;
        if start != 0 || len != self.len {
            self.null_count = None;
        }
        self.offset += start;
        self.len = len;
        Ok(self)
    }
}

/// Signed offset vectors for variable-width values and lists.
#[derive(Debug)]
pub enum Offsets {
    /// 32-bit offsets.
    I32(Values<i32>),
    /// 64-bit offsets.
    I64(Values<i64>),
}

impl Offsets {
    /// Returns an offset when the index is in bounds and the value fits `usize`.
    pub fn get(&self, index: usize) -> Result<Option<usize>> {
        Ok(match self {
            Self::I32(v) => v
                .as_slice()?
                .get(index)
                .and_then(|&v| usize::try_from(v).ok()),
            Self::I64(v) => v
                .as_slice()?
                .get(index)
                .and_then(|&v| usize::try_from(v).ok()),
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_bytes_require_aligned_complete_values() {
        let shared = SharedBuffer::from(vec![1; 9]);
        let values = Values::<i32>::Shared(shared.slice(0..3));
        assert!(values.as_slice().is_err());
        let nulls = IrNulls::new(Values::Shared(shared), 2, 6, Some(6))
            .unwrap()
            .slice(1, 2)
            .unwrap();
        assert_eq!(nulls.null_count(), 2);
    }
}
