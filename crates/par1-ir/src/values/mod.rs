//! Variable-length binary, UTF-8 string, and byte-view column payloads.
//!
//! Each type here enforces its buffer and element invariants on construction via
//! `try_new`, keeping internal buffers private and immutable. Decoders and
//! compaction kernels that have just established those invariants may construct
//! values with `unsafe fn new_unchecked`, which re-checks them when
//! `debug_assertions` are enabled.

use crate::error::Result;
use crate::offset::Offset;
use crate::scalar::Scalar;

mod raw;

use raw::view_bytes;
pub use raw::{
    BinaryValues, BinaryViews, ByteMode, ByteValues, ByteViews, Bytes, Utf8, Utf8Values, Utf8Views,
};
/// Maximum byte-view backing buffer index accepted across view decoders,
/// compaction, and span remapping (matching Arrow's signed 32-bit index field).
pub const MAX_VIEW_BUF_INDEX: usize = i32::MAX as usize;

/// Maximum byte-view payload offset (and inclusive end offset `offset + len`)
/// within a single backing buffer (matching Arrow's signed 32-bit offset).
pub const MAX_VIEW_OFFSET: usize = i32::MAX as usize;

/// Converts a byte-view buffer index to its wire `u32` representation when it
/// does not exceed [`MAX_VIEW_BUF_INDEX`].
#[inline]
#[must_use]
pub const fn checked_view_buf_index(index: usize) -> Option<u32> {
    if index <= MAX_VIEW_BUF_INDEX {
        Some(index as u32)
    } else {
        None
    }
}

/// Converts the start of byte range `offset..offset + len` to its wire `u32`
/// representation when `offset + len` does not overflow or exceed
/// [`MAX_VIEW_OFFSET`].
#[inline]
#[must_use]
pub const fn checked_view_offset(offset: usize, len: usize) -> Option<u32> {
    match offset.checked_add(len) {
        Some(end) if end <= MAX_VIEW_OFFSET => Some(offset as u32),
        _ => None,
    }
}

impl<O: Offset + Scalar, M: ByteMode> ByteValues<O, M> {
    /// Creates a zero-row payload backed by a single `0` offset entry.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] if allocation fails.
    pub fn empty() -> Result<Self> {
        Self::zeros(0)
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

impl<O: Offset + Scalar> ByteValues<O, Bytes> {
    /// Promotes this leaf into a [`Utf8Values`] after verifying UTF-8 validity
    /// and character boundaries for every slot in the active window.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if the active byte span is not
    /// valid UTF-8 or any offset splits a multibyte scalar value.
    pub fn try_into_utf8(self) -> Result<Utf8Values<O>> {
        {
            let (offsets, values) = self.into_parts();
            Utf8Values::try_new(offsets, values)
        }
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

impl ByteViews<Bytes> {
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
