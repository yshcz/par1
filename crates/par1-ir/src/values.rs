//! Variable-length binary, UTF-8 string, byte-view, and dictionary column payloads.
//!
//! Each type here enforces its buffer and element invariants on construction via
//! `try_new`, keeping internal buffers private and immutable. Decoders and
//! compaction kernels that have just established those invariants may construct
//! values with `unsafe fn new_unchecked`, which re-checks them when
//! `debug_assertions` are enabled.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::bit::get_bit;
pub use crate::buffer::DictId;
use crate::buffer::{IrBuf, RawBuf};
use crate::column::{IrColumn, Scalar};
use crate::error::{IrError, Result};
use crate::offset::{Offset, Offsets, alloc_zero_typed};
use crate::schema::DictKey;
use crate::validity::Validity;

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

#[derive(Debug)]
struct DictBody {
    id: DictId,
    values: IrColumn,
}

/// An immutable, reference-counted dictionary values column paired with a
/// monotonic [`DictId`].
#[derive(Clone, Debug)]
pub struct SharedDict(Arc<DictBody>);

impl SharedDict {
    /// Wraps a column as a shared dictionary table with a fresh
    /// [`DictId`].
    #[must_use]
    pub fn new(values: IrColumn) -> Self {
        Self(Arc::new(DictBody {
            id: DictId::fresh(),
            values,
        }))
    }

    /// Monotonic identity unique to this dictionary instance.
    #[inline]
    #[must_use]
    pub fn id(&self) -> DictId {
        self.0.id
    }

    /// Number of entries in the dictionary table.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.values.len()
    }

    /// Whether the dictionary table holds zero entries.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.values.is_empty()
    }

    /// Whether two handles reference the same underlying dictionary table.
    #[inline]
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Borrows the dictionary values column.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &IrColumn {
        &self.0.values
    }

    #[inline]
    pub(crate) fn try_unwrap_values(self) -> Option<IrColumn> {
        Arc::into_inner(self.0).map(|body| body.values)
    }
}

mod sealed {
    use super::*;

    pub trait Sealed {
        fn validate_values<O: Offset + Scalar>(offsets: &Offsets<O>, values: &RawBuf)
        -> Result<()>;
        fn validate_views(
            views: &IrBuf<u128>,
            buffers: &[RawBuf],
            offset: usize,
            len: usize,
        ) -> Result<()>;
    }
}

/// Marker type for raw, unvalidated byte payloads in [`ByteValues`] and
/// [`ByteViews`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Bytes;

/// Marker type for UTF-8 validated payloads in [`ByteValues`] and
/// [`ByteViews`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Utf8;

/// Payload validation mode for [`ByteValues`] and [`ByteViews`], sealed to
/// [`Bytes`] and [`Utf8`].
pub trait ByteMode: sealed::Sealed + Copy + fmt::Debug + Send + Sync + 'static {}

fn validate_offset_bounds<O: Offset + Scalar>(offsets: &Offsets<O>, values: &RawBuf) -> Result<()> {
    let last = offsets.last_usize();
    if last > values.len() {
        return Err(IrError::row_range("binary values", 0, last, values.len()));
    }
    Ok(())
}

fn validate_utf8_values<O: Offset + Scalar>(offsets: &Offsets<O>, values: &RawBuf) -> Result<()> {
    validate_offset_bounds(offsets, values)?;
    let start = offsets.first_usize();
    let end = offsets.last_usize();
    let bytes = values.as_bytes();
    let span = std::str::from_utf8(&bytes[start..end])
        .map_err(|_| IrError::invalid("utf8 leaf contains invalid UTF-8 bytes"))?;
    for &raw in offsets.as_slice() {
        let rel = raw.as_usize() - start;
        if !span.is_char_boundary(rel) {
            return Err(IrError::invalid(
                "utf8 leaf offset does not lie on a character boundary",
            ));
        }
    }
    Ok(())
}

impl sealed::Sealed for Bytes {
    fn validate_values<O: Offset + Scalar>(offsets: &Offsets<O>, values: &RawBuf) -> Result<()> {
        validate_offset_bounds(offsets, values)
    }

    fn validate_views(
        views: &IrBuf<u128>,
        buffers: &[RawBuf],
        offset: usize,
        len: usize,
    ) -> Result<()> {
        validate_views::<false>(views, buffers, offset, len)
    }
}

impl ByteMode for Bytes {}

impl sealed::Sealed for Utf8 {
    fn validate_values<O: Offset + Scalar>(offsets: &Offsets<O>, values: &RawBuf) -> Result<()> {
        validate_utf8_values(offsets, values)
    }

    fn validate_views(
        views: &IrBuf<u128>,
        buffers: &[RawBuf],
        offset: usize,
        len: usize,
    ) -> Result<()> {
        validate_views::<true>(views, buffers, offset, len)
    }
}

impl ByteMode for Utf8 {}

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
pub type BinaryValues<O> = ByteValues<O, Bytes>;

/// Offset-delimited UTF-8 string payload (`offsets.last_usize() <= values.len()`,
/// with valid UTF-8 and character-boundary offsets).
pub type Utf8Values<O> = ByteValues<O, Utf8>;

impl<O: Offset + Scalar, M: ByteMode> ByteValues<O, M> {
    /// Creates `len` empty byte/UTF-8 entries backed by zero offsets and an
    /// empty payload buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] if `len + 1` overflows or
    /// allocation fails.
    pub fn zeros(len: usize) -> Result<Self> {
        Ok(Self {
            inner: RawByteValues {
                offsets: Offsets::zeros(len)?,
                values: RawBuf::empty(),
            },
            _mode: PhantomData,
        })
    }

    /// Creates a zero-row payload backed by a single `0` offset entry.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] if allocation fails.
    pub fn empty() -> Result<Self> {
        Self::zeros(0)
    }

    /// Validates offset containment and, for [`Utf8`], UTF-8 validity and
    /// character boundaries across the full active span.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `offsets.last_usize() > values.len()`,
    /// or [`crate::IrErrorKind::Invalid`] if UTF-8 validation fails for [`Utf8`].
    pub fn try_new(offsets: Offsets<O>, values: RawBuf) -> Result<Self> {
        M::validate_values(&offsets, &values)?;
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
    pub unsafe fn new_unchecked(offsets: Offsets<O>, values: RawBuf) -> Self {
        debug_assert!(
            M::validate_values(&offsets, &values).is_ok(),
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
    pub fn as_binary(&self) -> &BinaryValues<O> {
        // SAFETY: `ByteValues<O, M>` is `#[repr(transparent)]` over
        // `RawByteValues<O>` for every `M: ByteMode`, and `Bytes` imposes no
        // invariant beyond offset containment.
        unsafe { &*std::ptr::from_ref(&self.inner).cast::<BinaryValues<O>>() }
    }

    /// Weakens this leaf into a [`BinaryValues`] without copying or scanning.
    #[inline]
    #[must_use]
    pub fn into_binary(self) -> BinaryValues<O> {
        ByteValues {
            inner: self.inner,
            _mode: PhantomData,
        }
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

    /// Number of logical entries.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.inner.offsets.len()
    }

    /// Whether this leaf has zero entries.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.inner.offsets.is_empty()
    }

    /// Narrows the active window in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        Ok(Self {
            inner: RawByteValues {
                offsets: self.inner.offsets.slice(start, len)?,
                values: self.inner.values.clone(),
            },
            _mode: PhantomData,
        })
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

impl<O: Offset + Scalar> ByteValues<O, Bytes> {
    /// Promotes this leaf into a [`Utf8Values`] after verifying UTF-8 validity
    /// and character boundaries for every slot in the active window.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if the active byte span is not
    /// valid UTF-8 or any offset splits a multibyte scalar value.
    pub fn try_into_utf8(self) -> Result<Utf8Values<O>> {
        Utf8Values::try_new(self.inner.offsets, self.inner.values)
    }

    /// Returns entry `index` as raw bytes.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    pub fn value(&self, index: usize) -> &[u8] {
        let offs = self.inner.offsets.as_slice();
        let start = offs[index].as_usize();
        let end = offs[index + 1].as_usize();
        &self.inner.values.as_bytes()[start..end]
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
    pub fn value(&self, index: usize) -> &str {
        let bytes = self.as_binary().value(index);
        // SAFETY: `Utf8Values` guarantees the full active span is valid UTF-8
        // and every offset sits on a UTF-8 character boundary.
        unsafe { std::str::from_utf8_unchecked(bytes) }
    }
}

fn validate_views<const UTF8: bool>(
    views: &IrBuf<u128>,
    buffers: &[RawBuf],
    offset: usize,
    len: usize,
) -> Result<()> {
    let Some(end) = offset.checked_add(len) else {
        return Err(IrError::row_range("byte views", offset, len, views.len()));
    };
    if end > views.len() {
        return Err(IrError::row_range("byte views", offset, len, views.len()));
    }
    for &view in &views.as_slice()[offset..end] {
        let raw = view.to_le_bytes();
        let raw_len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if raw_len > i32::MAX as u32 {
            return Err(IrError::invalid("byte view length exceeds i32::MAX"));
        }
        let byte_len = usize::try_from(raw_len)
            .map_err(|_| IrError::invalid("byte view length exceeds usize"))?;
        let payload = if raw_len <= 12 {
            if raw[4 + byte_len..16].iter().any(|&b| b != 0) {
                return Err(IrError::invalid(
                    "inline byte view tail padding is non-zero",
                ));
            }
            &raw[4..4 + byte_len]
        } else {
            let buf_idx_raw = i32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
            let buf_idx = usize::try_from(buf_idx_raw)
                .map_err(|_| IrError::invalid("byte view buffer index is negative"))?;
            let buf = buffers
                .get(buf_idx)
                .ok_or_else(|| IrError::invalid("byte view buffer index out of bounds"))?
                .as_bytes();
            let buf_off_raw = i32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
            let buf_off = u64::try_from(buf_off_raw)
                .map_err(|_| IrError::invalid("byte view offset is negative"))?;
            let buf_end = buf_off
                .checked_add(u64::from(raw_len))
                .ok_or_else(|| IrError::invalid("byte view range overflows u64"))?;
            let start = usize::try_from(buf_off)
                .map_err(|_| IrError::invalid("byte view offset exceeds usize"))?;
            let stop = usize::try_from(buf_end)
                .map_err(|_| IrError::invalid("byte view end exceeds usize"))?;
            let slice = buf
                .get(start..stop)
                .ok_or_else(|| IrError::invalid("byte view range exceeds backing buffer"))?;
            if slice[..4] != raw[4..8] {
                return Err(IrError::invalid(
                    "byte view prefix does not match target bytes",
                ));
            }
            slice
        };
        if UTF8 && std::str::from_utf8(payload).is_err() {
            return Err(IrError::invalid("utf8 view contains invalid UTF-8 bytes"));
        }
    }
    Ok(())
}

#[inline]
fn view_bytes<'a>(views: &'a IrBuf<u128>, buffers: &'a [RawBuf], slot: usize) -> &'a [u8] {
    const {
        assert!(cfg!(target_endian = "little"));
    }
    let raw = views.as_slice()[slot].to_le_bytes();
    let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    if len <= 12 {
        let byte_start = slot * 16 + 4;
        &views.as_raw().as_bytes()[byte_start..byte_start + len]
    } else {
        let buf_idx = i32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let buf_off = i32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
        &buffers[buf_idx].as_bytes()[buf_off..buf_off + len]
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
pub type BinaryViews = ByteViews<Bytes>;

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

    /// Creates a zero-row byte-view payload with no allocations.
    #[inline]
    #[must_use]
    pub fn empty() -> Self {
        Self {
            inner: RawByteViews {
                views: IrBuf::empty(),
                buffers: Box::new([]),
                offset: 0,
                len: 0,
            },
            _mode: PhantomData,
        }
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
        M::validate_views(&views, &buffers, offset, len)?;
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
    pub unsafe fn new_unchecked(
        views: IrBuf<u128>,
        buffers: Box<[RawBuf]>,
        offset: usize,
        len: usize,
    ) -> Self {
        debug_assert!(
            M::validate_views(&views, &buffers, offset, len).is_ok(),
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
    pub fn as_binary(&self) -> &BinaryViews {
        // SAFETY: `ByteViews<M>` is `#[repr(transparent)]` over `RawByteViews`
        // for every `M: ByteMode`, and `Bytes` imposes no UTF-8 invariant.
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

    /// Active slice of raw 16-byte view headers.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u128] {
        &self.inner.views.as_slice()[self.inner.offset..self.inner.offset + self.inner.len]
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

    /// Whether the active window is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.inner.len == 0
    }

    /// Narrows the active window in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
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
        Ok(Self {
            inner: RawByteViews {
                views: self.inner.views.clone(),
                buffers: self.inner.buffers.clone(),
                offset: self.inner.offset + start,
                len,
            },
            _mode: PhantomData,
        })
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

impl ByteViews<Bytes> {
    /// Promotes this leaf into a [`Utf8Views`] after checking UTF-8 on every
    /// active descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if any view payload is invalid UTF-8.
    pub fn try_into_utf8(self) -> Result<Utf8Views> {
        Utf8Views::try_new(
            self.inner.views,
            self.inner.buffers,
            self.inner.offset,
            self.inner.len,
        )
    }

    /// Returns entry `index` as raw bytes.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    pub fn value(&self, index: usize) -> &[u8] {
        assert!(index < self.inner.len, "byte view index out of bounds");
        view_bytes(
            &self.inner.views,
            &self.inner.buffers,
            self.inner.offset + index,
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
    pub fn value(&self, index: usize) -> &str {
        assert!(index < self.inner.len, "utf8 view index out of bounds");
        let bytes = view_bytes(
            &self.inner.views,
            &self.inner.buffers,
            self.inner.offset + index,
        );
        // SAFETY: `Utf8Views` validates UTF-8 for every slot in the active window.
        unsafe { std::str::from_utf8_unchecked(bytes) }
    }
}

macro_rules! dispatch_dict_keys {
    ($enum:ident, $val:expr, |$inner:ident| $body:expr) => {
        match $val {
            $enum::I8($inner) => $body,
            $enum::I16($inner) => $body,
            $enum::I32($inner) => $body,
            $enum::I64($inner) => $body,
            $enum::U8($inner) => $body,
            $enum::U16($inner) => $body,
            $enum::U32($inner) => $body,
            $enum::U64($inner) => $body,
        }
    };
    (tag $from:ident => $to:ident, $val:expr, $body:expr) => {
        match $val {
            $from::I8 => $to::I8($body),
            $from::I16 => $to::I16($body),
            $from::I32 => $to::I32($body),
            $from::I64 => $to::I64($body),
            $from::U8 => $to::U8($body),
            $from::U16 => $to::U16($body),
            $from::U32 => $to::U32($body),
            $from::U64 => $to::U64($body),
        }
    };
    (to_tag $from:ident => $to:ident, $val:expr) => {
        match $val {
            $from::I8(_) => $to::I8,
            $from::I16(_) => $to::I16,
            $from::I32(_) => $to::I32,
            $from::I64(_) => $to::I64,
            $from::U8(_) => $to::U8,
            $from::U16(_) => $to::U16,
            $from::U32(_) => $to::U32,
            $from::U64(_) => $to::U64,
        }
    };
    (map $from:ident => $to:ident, $val:expr, |$inner:ident| $body:expr) => {
        match $val {
            $from::I8($inner) => $to::I8($body),
            $from::I16($inner) => $to::I16($body),
            $from::I32($inner) => $to::I32($body),
            $from::I64($inner) => $to::I64($body),
            $from::U8($inner) => $to::U8($body),
            $from::U16($inner) => $to::U16($body),
            $from::U32($inner) => $to::U32($body),
            $from::U64($inner) => $to::U64($body),
        }
    };
}

/// Borrowed active slice of typed dictionary keys.
#[derive(Debug, Clone, Copy)]
pub enum DictKeysRef<'a> {
    /// Signed 8-bit keys.
    I8(&'a [i8]),
    /// Signed 16-bit keys.
    I16(&'a [i16]),
    /// Signed 32-bit keys.
    I32(&'a [i32]),
    /// Signed 64-bit keys.
    I64(&'a [i64]),
    /// Unsigned 8-bit keys.
    U8(&'a [u8]),
    /// Unsigned 16-bit keys.
    U16(&'a [u16]),
    /// Unsigned 32-bit keys.
    U32(&'a [u32]),
    /// Unsigned 64-bit keys.
    U64(&'a [u64]),
}

impl DictKeysRef<'_> {
    /// Number of key entries in the slice.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        dispatch_dict_keys!(DictKeysRef, self, |s| s.len())
    }

    /// Whether the slice has zero entries.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Converts key `index` to `usize`, returning `None` if out of bounds,
    /// negative, or wider than `usize`.
    #[inline]
    #[must_use]
    #[expect(
        clippy::unnecessary_fallible_conversions,
        reason = "uniform dispatch across signed and unsigned integer key widths"
    )]
    pub fn get_usize(&self, index: usize) -> Option<usize> {
        dispatch_dict_keys!(DictKeysRef, self, |s| usize::try_from(*s.get(index)?).ok())
    }
}

/// Owned integer key buffer paired with its [`DictKey`] width.
#[derive(Debug, Clone)]
pub enum DictKeys {
    /// Signed 8-bit keys.
    I8(IrBuf<i8>),
    /// Signed 16-bit keys.
    I16(IrBuf<i16>),
    /// Signed 32-bit keys.
    I32(IrBuf<i32>),
    /// Signed 64-bit keys.
    I64(IrBuf<i64>),
    /// Unsigned 8-bit keys.
    U8(IrBuf<u8>),
    /// Unsigned 16-bit keys.
    U16(IrBuf<u16>),
    /// Unsigned 32-bit keys.
    U32(IrBuf<u32>),
    /// Unsigned 64-bit keys.
    U64(IrBuf<u64>),
}

impl DictKeys {
    /// Allocates `len` zeroed dictionary keys of width `key`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] if allocation fails.
    pub fn zeros(key: DictKey, len: usize) -> Result<Self> {
        Ok(dispatch_dict_keys!(
            tag DictKey => DictKeys,
            key,
            alloc_zero_typed(len)?
        ))
    }

    /// Wraps a raw buffer as typed dictionary keys matching `key`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] on alignment or stride mismatch.
    pub fn from_raw(key: DictKey, raw: RawBuf) -> Result<Self> {
        Ok(dispatch_dict_keys!(
            tag DictKey => DictKeys,
            key,
            raw.try_into_typed()?
        ))
    }

    /// Key integer tag.
    #[inline]
    #[must_use]
    pub const fn key_type(&self) -> DictKey {
        dispatch_dict_keys!(to_tag DictKeys => DictKey, self)
    }

    /// Number of key elements in the backing buffer.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        dispatch_dict_keys!(DictKeys, self, |b| b.len())
    }

    /// Whether the backing buffer contains zero keys.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows the backing [`RawBuf`] without copying or promoting.
    #[inline]
    #[must_use]
    pub const fn as_raw(&self) -> &RawBuf {
        dispatch_dict_keys!(DictKeys, self, |b| b.as_raw())
    }

    /// Unwraps the backing [`RawBuf`] without copying or promoting.
    #[inline]
    #[must_use]
    pub fn into_raw(self) -> RawBuf {
        dispatch_dict_keys!(DictKeys, self, |b| b.into_raw())
    }
}

fn check_key_slice<T: Copy>(keys: &[T], validity: Option<&Validity>, dict_len: usize) -> Result<()>
where
    usize: TryFrom<T>,
{
    match validity {
        None => {
            for &k in keys {
                let idx = usize::try_from(k)
                    .map_err(|_| IrError::invalid("dictionary key is negative or exceeds usize"))?;
                if idx >= dict_len {
                    return Err(IrError::invalid("dictionary key exceeds dictionary length"));
                }
            }
        }
        Some(v) => {
            let bits = v.bits().as_bytes();
            let bit_off = v.bit_offset();
            for (i, &k) in keys.iter().enumerate() {
                if get_bit(bits, bit_off + i) {
                    let idx = usize::try_from(k).map_err(|_| {
                        IrError::invalid("dictionary key is negative or exceeds usize")
                    })?;
                    if idx >= dict_len {
                        return Err(IrError::invalid("dictionary key exceeds dictionary length"));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Dictionary-encoded column payload pairing `keys`, shared `values`, and a
/// row window (`offset`, `len`).
///
/// Row-level validity lives on the enclosing [`IrColumn`], keeping a single
/// source of truth shared with every other non-`Null` column variant. Every
/// valid row's key converts cleanly via `usize::try_from` into
/// `0..values.len()`.
#[derive(Debug, Clone)]
pub struct Dictionary {
    keys: DictKeys,
    values: SharedDict,
    offset: usize,
    len: usize,
    all_keys_in_bounds: bool,
}

impl Dictionary {
    fn check_window(keys: &DictKeys, offset: usize, len: usize) -> Result<usize> {
        let Some(end) = offset.checked_add(len) else {
            return Err(IrError::row_range(
                "dictionary keys",
                offset,
                len,
                keys.len(),
            ));
        };
        if end > keys.len() {
            return Err(IrError::row_range(
                "dictionary keys",
                offset,
                len,
                keys.len(),
            ));
        }
        Ok(end)
    }

    fn validate(
        keys: &DictKeys,
        values: &SharedDict,
        offset: usize,
        len: usize,
        validity: Option<&Validity>,
    ) -> Result<()> {
        let end = Self::check_window(keys, offset, len)?;
        if let Some(v) = validity
            && v.len() != len
        {
            return Err(IrError::length_mismatch(
                "dictionary validity",
                len,
                v.len(),
            ));
        }
        let dict_len = values.len();
        dispatch_dict_keys!(DictKeys, keys, |b| {
            check_key_slice(&b.as_slice()[offset..end], validity, dict_len)
        })
    }

    /// Validates bounds and ensures every key in `offset..offset + len` indexes
    /// `values`. For nullable dictionary columns whose null slots may contain
    /// arbitrary keys, construct directly with [`IrColumn::try_new_dict`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] or [`crate::IrErrorKind::Invalid`].
    pub fn try_new(keys: DictKeys, values: SharedDict, offset: usize, len: usize) -> Result<Self> {
        Self::validate(&keys, &values, offset, len, None)?;
        Ok(Self {
            keys,
            values,
            offset,
            len,
            all_keys_in_bounds: true,
        })
    }

    pub(crate) fn try_new_for_column(
        keys: DictKeys,
        values: SharedDict,
        offset: usize,
        len: usize,
        validity: Option<&Validity>,
    ) -> Result<Self> {
        Self::validate(&keys, &values, offset, len, validity)?;
        Ok(Self {
            keys,
            values,
            offset,
            len,
            all_keys_in_bounds: validity.is_none() || len == 0,
        })
    }

    /// Seals dictionary parts without checking key bounds in release builds.
    ///
    /// Pair with [`IrColumn::from_dict_unchecked`] on trusted decoder paths
    /// when `validity` masks arbitrary null-slot keys.
    ///
    /// # Safety
    ///
    /// `offset + len <= keys.len()` must hold without overflow, and every valid
    /// row's key under the enclosing column's validity must satisfy
    /// `usize::try_from(k) < values.len()`.
    #[inline]
    #[must_use]
    pub unsafe fn new_unchecked(
        keys: DictKeys,
        values: SharedDict,
        offset: usize,
        len: usize,
    ) -> Self {
        debug_assert!(
            Self::check_window(&keys, offset, len).is_ok(),
            "Dictionary::new_unchecked window out of bounds"
        );
        Self {
            keys,
            values,
            offset,
            len,
            all_keys_in_bounds: len == 0,
        }
    }

    #[inline]
    pub(crate) unsafe fn new_for_column_unchecked(
        keys: DictKeys,
        values: SharedDict,
        offset: usize,
        len: usize,
        validity: Option<&Validity>,
    ) -> Self {
        debug_assert!(
            Self::validate(&keys, &values, offset, len, validity).is_ok(),
            "IrColumn::from_dict_unchecked precondition violated"
        );
        Self {
            keys,
            values,
            offset,
            len,
            all_keys_in_bounds: validity.is_none() || len == 0,
        }
    }

    pub(crate) fn zeros(
        key: DictKey,
        values: SharedDict,
        len: usize,
        all_null: bool,
    ) -> Result<Self> {
        let all_keys_in_bounds = len == 0 || !values.is_empty();
        if !all_null && !all_keys_in_bounds {
            return Err(IrError::invalid(
                "non-null zero-filled dictionary requires at least one dictionary entry",
            ));
        }
        let keys = DictKeys::zeros(key, len)?;
        Ok(Self {
            keys,
            values,
            offset: 0,
            len,
            all_keys_in_bounds,
        })
    }

    #[inline]
    pub(crate) fn ensure_keys_valid(&mut self, validity: Option<&Validity>) -> Result<()> {
        if self.all_keys_in_bounds {
            return Ok(());
        }
        Self::validate(&self.keys, &self.values, self.offset, self.len, validity)?;
        if validity.is_none() || self.len == 0 {
            self.all_keys_in_bounds = true;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn mark_all_keys_in_bounds(&mut self) {
        debug_assert!(
            Self::validate(&self.keys, &self.values, self.offset, self.len, None).is_ok()
        );
        self.all_keys_in_bounds = true;
    }

    /// Narrows the active key window in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `[start, start + len)` exceeds
    /// `self.len()`.
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("dictionary slice", start, len, self.len));
        }
        Ok(Self {
            keys: self.keys.clone(),
            values: self.values.clone(),
            offset: self.offset + start,
            len,
            all_keys_in_bounds: self.all_keys_in_bounds || len == 0,
        })
    }

    /// Narrows the active key window by value in O(1) without promoting buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `[start, start + len)` exceeds
    /// `self.len()`.
    pub fn into_slice(mut self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("dictionary slice", start, len, self.len));
        }
        self.offset += start;
        self.len = len;
        if len == 0 {
            self.all_keys_in_bounds = true;
        }
        Ok(self)
    }

    /// Integer key representation.
    #[inline]
    #[must_use]
    pub const fn key_type(&self) -> DictKey {
        self.keys.key_type()
    }

    /// Borrows the active window of typed dictionary keys.
    #[inline]
    #[must_use]
    pub fn keys_ref(&self) -> DictKeysRef<'_> {
        let range = self.offset..self.offset + self.len;
        dispatch_dict_keys!(map DictKeys => DictKeysRef, &self.keys, |b| &b.as_slice()[range])
    }

    /// Underlying typed keys buffer.
    #[inline]
    #[must_use]
    pub const fn keys(&self) -> &DictKeys {
        &self.keys
    }

    /// Shared dictionary values table.
    #[inline]
    #[must_use]
    pub const fn values(&self) -> &SharedDict {
        &self.values
    }

    /// Starting element index inside [`Self::keys`].
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Number of logical rows.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether there are zero logical rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Releases the keys, shared values, offset, and length.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (DictKeys, SharedDict, usize, usize) {
        (self.keys, self.values, self.offset, self.len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
