//! Variable-length binary, UTF-8 string, and byte-view column payloads.
//!
//! Each type here enforces its buffer and element invariants on construction via
//! `try_new`, keeping internal buffers private and immutable. Safe gather and
//! compaction operations (`gather_runs`, `gather_spans`, `compact_runs`,
//! `compact_by_mask`, `compact_by_mask_runs`, `compact_buffers`, `take_u16`)
//! preserve those invariants without re-scanning UTF-8. Decoders that have just
//! established the invariants directly may construct values with
//! `unsafe fn new_unchecked`, which re-checks them when `debug_assertions` are
//! enabled.

use crate::buffer::{IrBuf, RawBuf};
use crate::error::{IrError, Result};
use crate::offset::{Offset, Offsets};
use crate::scalar::Scalar;

mod builder;
mod mode;
mod ops;
mod raw;
mod validate;

pub use mode::{Binary, ByteMode, Utf8};
pub use ops::{ByteSpan, ViewSpan};
pub use raw::{BinaryValues, BinaryViews, ByteValues, ByteViews, Utf8Values, Utf8Views};
use validate::view_bytes;
pub use validate::{
    MAX_VIEW_BUF_INDEX, MAX_VIEW_OFFSET, checked_view_buf_index, checked_view_offset,
};

impl<O: Offset + Scalar, M: ByteMode> ByteValues<O, M> {
    /// Creates `len` empty byte/UTF-8 entries backed by zero offsets and an
    /// empty payload buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] if `len + 1` overflows or
    /// allocation fails.
    pub fn zeros(len: usize) -> Result<Self> {
        Self::try_new(Offsets::zeros(len)?, RawBuf::empty())
    }

    /// Creates a zero-row payload backed by a single `0` offset entry.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] if allocation fails.
    pub fn empty() -> Result<Self> {
        Self::zeros(0)
    }

    /// Weakens this leaf into a [`BinaryValues`] in O(1) without copying or
    /// scanning payload bytes.
    #[inline]
    #[must_use]
    pub fn into_binary(self) -> BinaryValues<O> {
        let (offsets, values) = self.into_parts();
        BinaryValues::try_new(offsets, values)
            .expect("validated ByteValues offsets stay within values")
    }

    /// Narrows the active window in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len()) {
            return Err(IrError::row_range("offsets slice", start, len, self.len()));
        }
        self.clone().into_slice(start, len)
    }

    /// Number of logical entries.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.offsets().len()
    }

    /// Whether this leaf has zero entries.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.offsets().is_empty()
    }
}

impl<O: Offset + Scalar> ByteValues<O, Binary> {
    /// Promotes this leaf into a [`Utf8Values`] after verifying UTF-8 validity
    /// and character boundaries for every slot in the active window.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if the active byte span is not
    /// valid UTF-8 or any offset splits a multibyte scalar value.
    pub fn try_into_utf8(self) -> Result<Utf8Values<O>> {
        let (offsets, values) = self.into_parts();
        Utf8Values::try_new(offsets, values)
    }

    /// Returns entry `index` as raw bytes.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    pub fn value(&self, index: usize) -> &[u8] {
        let offs = self.offsets().as_slice();
        let start = offs[index].as_usize();
        let end = offs[index + 1].as_usize();
        &self.values().as_bytes()[start..end]
    }
}

impl<M: ByteMode> ByteViews<M> {
    /// Creates a zero-row byte-view payload with no allocations.
    #[inline]
    #[must_use]
    pub fn empty() -> Self {
        Self::try_new(IrBuf::empty(), Box::new([]), 0, 0).expect("empty ByteViews is valid")
    }

    /// Narrows the active window in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len()) {
            return Err(IrError::row_range(
                "byte views slice",
                start,
                len,
                self.len(),
            ));
        }
        self.clone().into_slice(start, len)
    }

    /// Active slice of raw 16-byte view headers.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u128] {
        &self.views_buffer().as_slice()[self.offset()..self.offset() + self.len()]
    }

    /// Whether the active window is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl ByteViews<Binary> {
    /// Promotes this leaf into a [`Utf8Views`] after checking UTF-8 on every
    /// active descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if any view payload is invalid UTF-8.
    pub fn try_into_utf8(self) -> Result<Utf8Views> {
        let (views, buffers, offset, len) = self.into_parts();
        Utf8Views::try_new(views, buffers, offset, len)
    }

    /// Returns entry `index` as raw bytes.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    pub fn value(&self, index: usize) -> &[u8] {
        assert!(index < self.len(), "byte view index out of bounds");
        view_bytes(self.views_buffer(), self.buffers(), self.offset() + index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::{IrBuf, RawBuf};
    use crate::offset::Offsets;

    #[test]
    fn utf8_payloads_borrow_as_binary_without_copying() {
        assert_eq!(size_of::<Utf8Values<i32>>(), size_of::<BinaryValues<i32>>());
        assert_eq!(size_of::<Utf8Values<i64>>(), size_of::<BinaryValues<i64>>());
        assert_eq!(size_of::<Utf8Views>(), size_of::<BinaryViews>());

        let offsets = Offsets::try_new(IrBuf::from_vec(vec![0_i32, 2, 5]), 0, 2).unwrap();
        let utf8 = Utf8Values::try_new(offsets, RawBuf::from_vec(b"hibye".to_vec())).unwrap();
        let bin = utf8.as_binary();
        assert_eq!(bin.value(0), b"hi");
        assert_eq!(bin.value(1), b"bye");
        assert!(std::ptr::eq(
            bin.values().as_bytes().as_ptr(),
            utf8.values().as_bytes().as_ptr()
        ));

        let mut raw = [0_u8; 16];
        raw[0..4].copy_from_slice(&2_u32.to_le_bytes());
        raw[4..6].copy_from_slice(b"ok");
        let views = Utf8Views::try_new(
            IrBuf::from_vec(vec![u128::from_le_bytes(raw)]),
            Box::new([]),
            0,
            1,
        )
        .unwrap();
        let bin_views = views.as_binary();
        assert_eq!(bin_views.value(0), b"ok");
        assert!(std::ptr::eq(
            bin_views.as_slice().as_ptr(),
            views.as_slice().as_ptr()
        ));
    }
}
