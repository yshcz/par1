//! Private-field invariant core for [`ByteValues`] and [`ByteViews`].

use std::marker::PhantomData;

use super::mode::{Binary, ByteMode, Utf8};
use super::validate::{validate_values, validate_views, view_bytes};
use crate::buffer::{IrBuf, RawBuf};
use crate::error::{IrError, Result};
use crate::offset::{Offset, Offsets, alloc_zero_typed};
use crate::scalar::Scalar;

#[derive(Debug, Clone)]
struct RawByteValues<O: Offset + Scalar> {
    offsets: Offsets<O>,
    values: RawBuf,
}

/// Offset-delimited byte payload parameterized by [`ByteMode`] (`offsets.last_usize() <= values.len()`).
///
/// When `M` is [`Utf8`], the entire active span `values[offsets[0]..offsets[len]]`
/// (including null slots) is guaranteed to be valid UTF-8 and every offset lies
/// on a UTF-8 character boundary.
#[derive(Debug, Clone)]
#[repr(transparent)]
pub struct ByteValues<O: Offset + Scalar, M: ByteMode> {
    inner: RawByteValues<O>,
    _mode: PhantomData<M>,
}

/// Offset-delimited binary payload (`offsets.last_usize() <= values.len()`).
pub type BinaryValues<O> = ByteValues<O, Binary>;

/// Offset-delimited UTF-8 string payload (`offsets.last_usize() <= values.len()`,
/// with valid UTF-8 and character-boundary offsets).
pub type Utf8Values<O> = ByteValues<O, Utf8>;

impl<O: Offset + Scalar, M: ByteMode> ByteValues<O, M> {
    /// Validates offset containment and, for [`Utf8`], UTF-8 validity and
    /// character boundaries across the full active span.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `offsets.last_usize() > values.len()`,
    /// or [`crate::IrErrorKind::Invalid`] if UTF-8 validation fails for [`Utf8`].
    pub fn try_new(offsets: Offsets<O>, values: RawBuf) -> Result<Self> {
        validate_values(&offsets, &values, M::IS_UTF8)?;
        Ok(Self {
            inner: RawByteValues { offsets, values },
            _mode: PhantomData,
        })
    }

    /// Constructs a `ByteValues` without checking invariants in release builds.
    ///
    /// # Safety
    ///
    /// `offsets.last_usize() <= values.len()` must hold. When `M` is [`Utf8`],
    /// `values.as_bytes()[offsets.first_usize()..offsets.last_usize()]` must
    /// also be valid UTF-8 with every offset in `offsets.as_slice()` on a UTF-8
    /// character boundary.
    #[inline]
    #[must_use]
    #[expect(
        unsafe_code,
        reason = "skips re-validating caller-checked byte value offsets and UTF-8"
    )]
    pub unsafe fn new_unchecked(offsets: Offsets<O>, values: RawBuf) -> Self {
        debug_assert!(
            validate_values(&offsets, &values, M::IS_UTF8).is_ok(),
            "ByteValues::new_unchecked precondition violated"
        );
        Self {
            inner: RawByteValues { offsets, values },
            _mode: PhantomData,
        }
    }

    /// Borrows this payload as raw [`BinaryValues`] without copying or scanning.
    #[inline]
    #[must_use]
    #[expect(
        unsafe_code,
        reason = "borrows repr(transparent) ByteValues with marker weakened to Binary"
    )]
    pub fn as_binary(&self) -> &BinaryValues<O> {
        // SAFETY: [invariant] `ByteValues<O, M>` is `#[repr(transparent)]` over
        // `RawByteValues<O>` for every `M: ByteMode`, and `Binary` imposes no
        // invariant beyond offset containment.
        unsafe { &*std::ptr::from_ref(&self.inner).cast::<BinaryValues<O>>() }
    }

    /// Byte offsets bounding each entry.
    #[inline]
    #[must_use]
    pub const fn offsets(&self) -> &Offsets<O> {
        &self.inner.offsets
    }

    /// Raw contiguous value bytes.
    #[inline]
    #[must_use]
    pub const fn values(&self) -> &RawBuf {
        &self.inner.values
    }

    /// Narrows the active window by value in O(1) without promoting buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn into_slice(mut self, start: usize, len: usize) -> Result<Self> {
        self.inner.offsets = self.inner.offsets.into_slice(start, len)?;
        Ok(self)
    }

    /// Unwraps the offset table and raw value buffer.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (Offsets<O>, RawBuf) {
        (self.inner.offsets, self.inner.values)
    }
}

impl<O: Offset + Scalar> ByteValues<O, Utf8> {
    /// Returns entry `index` as a UTF-8 string slice without re-scanning.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    #[expect(
        unsafe_code,
        reason = "Utf8Values preserves validated UTF-8 bytes and offset boundaries"
    )]
    pub fn value(&self, index: usize) -> &str {
        let offs = self.inner.offsets.as_slice();
        let start = offs[index].as_usize();
        let end = offs[index + 1].as_usize();
        let bytes = &self.inner.values.as_bytes()[start..end];
        // SAFETY: [invariant] `Utf8Values` guarantees the full active span is
        // valid UTF-8 and every offset sits on a UTF-8 character boundary.
        unsafe { std::str::from_utf8_unchecked(bytes) }
    }
}

#[derive(Debug, Clone)]
struct RawByteViews {
    views: IrBuf<u128>,
    buffers: Box<[RawBuf]>,
    offset: usize,
    len: usize,
}

/// 16-byte inline-or-referenced byte views parameterized by [`ByteMode`]
/// (including zeroed null slots).
#[derive(Debug, Clone)]
#[repr(transparent)]
pub struct ByteViews<M: ByteMode> {
    inner: RawByteViews,
    _mode: PhantomData<M>,
}

/// 16-byte inline-or-referenced binary views and their backing buffers
/// (including zeroed null slots).
pub type BinaryViews = ByteViews<Binary>;

/// 16-byte inline-or-referenced UTF-8 string views and their backing buffers
/// (including zeroed null slots).
pub type Utf8Views = ByteViews<Utf8>;

impl<M: ByteMode> ByteViews<M> {
    /// Creates `len` empty inline byte/UTF-8 views with no variadic backing
    /// buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] if allocation fails.
    pub fn zeros(len: usize) -> Result<Self> {
        let views = alloc_zero_typed::<u128>(len)?;
        Ok(Self {
            inner: RawByteViews {
                views,
                buffers: Box::new([]),
                offset: 0,
                len,
            },
            _mode: PhantomData,
        })
    }

    /// Validates every view descriptor (and its UTF-8 bytes when `M` is
    /// [`Utf8`]) in `views[offset..offset + len]`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] or [`crate::IrErrorKind::Invalid`].
    pub fn try_new(
        views: IrBuf<u128>,
        buffers: Box<[RawBuf]>,
        offset: usize,
        len: usize,
    ) -> Result<Self> {
        validate_views(&views, &buffers, offset, len, M::IS_UTF8)?;
        Ok(Self {
            inner: RawByteViews {
                views,
                buffers,
                offset,
                len,
            },
            _mode: PhantomData,
        })
    }

    /// Constructs a `ByteViews` without re-validating view descriptors in
    /// release builds.
    ///
    /// # Safety
    ///
    /// `offset.checked_add(len).is_some_and(|end| end <= views.len())` must
    /// hold, and every descriptor in `views[offset..offset + len]` must satisfy
    /// the Arrow binary view layout with `len <= i32::MAX`, zero-padded inline
    /// tails, non-negative in-bounds buffer index and `offset + len`, and
    /// matching 4-byte prefix for out-of-line views. When `M` is [`Utf8`],
    /// every active view payload must also be valid UTF-8.
    #[inline]
    #[must_use]
    #[expect(
        unsafe_code,
        reason = "skips re-validating caller-checked byte view descriptors and UTF-8"
    )]
    pub unsafe fn new_unchecked(
        views: IrBuf<u128>,
        buffers: Box<[RawBuf]>,
        offset: usize,
        len: usize,
    ) -> Self {
        debug_assert!(
            validate_views(&views, &buffers, offset, len, M::IS_UTF8).is_ok(),
            "ByteViews::new_unchecked precondition violated"
        );
        Self {
            inner: RawByteViews {
                views,
                buffers,
                offset,
                len,
            },
            _mode: PhantomData,
        }
    }

    /// Borrows this payload as raw [`BinaryViews`] without copying or scanning.
    #[inline]
    #[must_use]
    #[expect(
        unsafe_code,
        reason = "borrows repr(transparent) ByteViews with marker weakened to Binary"
    )]
    pub fn as_binary(&self) -> &BinaryViews {
        // SAFETY: [invariant] `ByteViews<M>` is `#[repr(transparent)]` over
        // `RawByteViews` for every `M: ByteMode`, and `Binary` imposes no UTF-8
        // invariant.
        unsafe { &*std::ptr::from_ref(&self.inner).cast::<BinaryViews>() }
    }

    /// Weakens this leaf into a [`BinaryViews`] without copying or scanning.
    #[inline]
    #[must_use]
    pub fn into_binary(self) -> BinaryViews {
        ByteViews {
            inner: self.inner,
            _mode: PhantomData,
        }
    }

    /// Underlying full views buffer before windowing.
    #[inline]
    #[must_use]
    pub const fn views_buffer(&self) -> &IrBuf<u128> {
        &self.inner.views
    }

    /// Variadic out-of-line data buffers indexed by long view entries.
    #[inline]
    #[must_use]
    pub fn buffers(&self) -> &[RawBuf] {
        &self.inner.buffers
    }

    /// Starting element index inside the underlying views buffer.
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.inner.offset
    }

    /// Number of view slots in the active window.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.inner.len
    }

    /// Narrows the active window by value in O(1) without promoting buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn into_slice(mut self, start: usize, len: usize) -> Result<Self> {
        if start
            .checked_add(len)
            .is_none_or(|end| end > self.inner.len)
        {
            return Err(IrError::row_range(
                "byte views slice",
                start,
                len,
                self.inner.len,
            ));
        }
        self.inner.offset += start;
        self.inner.len = len;
        Ok(self)
    }

    /// Unwraps the views buffer, variadic buffer slice, offset, and length.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (IrBuf<u128>, Box<[RawBuf]>, usize, usize) {
        (
            self.inner.views,
            self.inner.buffers,
            self.inner.offset,
            self.inner.len,
        )
    }
}

impl ByteViews<Utf8> {
    /// Returns entry `index` as a UTF-8 string slice without re-scanning.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    #[expect(
        unsafe_code,
        reason = "Utf8Views preserves validated UTF-8 bytes for every active view"
    )]
    pub fn value(&self, index: usize) -> &str {
        assert!(index < self.inner.len, "utf8 view index out of bounds");
        let bytes = view_bytes(
            &self.inner.views,
            &self.inner.buffers,
            self.inner.offset + index,
        );
        // SAFETY: [invariant] `Utf8Views` validates UTF-8 for every slot in the
        // active window.
        unsafe { std::str::from_utf8_unchecked(bytes) }
    }
}
