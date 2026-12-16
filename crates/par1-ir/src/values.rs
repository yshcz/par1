//! Variable-length binary, UTF-8 string, byte-view, and dictionary column payloads.
//!
//! Each type here enforces its buffer and element invariants on construction via
//! `try_new`, keeping internal buffers private and immutable. Decoders and
//! compaction kernels that have just established those invariants may construct
//! values with `unsafe fn new_unchecked`, which re-checks them when
//! `debug_assertions` are enabled.

use std::sync::Arc;

use crate::bit::get_bit;
pub use crate::buffer::DictId;
use crate::buffer::{IrBuf, RawBuf};
use crate::column::{IrColumn, Scalar};
use crate::error::{IrError, Result};
use crate::mask::Mask;
use crate::offset::{Offset, Offsets};
use crate::schema::DictKey;
use crate::validity::Validity;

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

/// Offset-delimited binary payload (`offsets.last_usize() <= values.len()`).
#[derive(Debug, Clone)]
pub struct BinaryValues<O: Offset + Scalar> {
    offsets: Offsets<O>,
    values: RawBuf,
}

impl<O: Offset + Scalar> BinaryValues<O> {
    fn validate(offsets: &Offsets<O>, values: &RawBuf) -> Result<()> {
        let last = offsets.last_usize();
        if last > values.len() {
            return Err(IrError::row_range("binary values", 0, last, values.len()));
        }
        Ok(())
    }

    /// Validates that the last active offset fits inside `values`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `offsets.last_usize() > values.len()`.
    pub fn try_new(offsets: Offsets<O>, values: RawBuf) -> Result<Self> {
        Self::validate(&offsets, &values)?;
        Ok(Self { offsets, values })
    }

    /// Constructs a `BinaryValues` without checking `offsets.last_usize() <= values.len()`
    /// in release builds.
    ///
    /// # Safety
    ///
    /// `offsets.last_usize() <= values.len()` must hold.
    #[inline]
    #[must_use]
    pub unsafe fn new_unchecked(offsets: Offsets<O>, values: RawBuf) -> Self {
        debug_assert!(
            Self::validate(&offsets, &values).is_ok(),
            "BinaryValues::new_unchecked precondition violated"
        );
        Self { offsets, values }
    }

    /// Promotes this leaf into a [`Utf8Values`] after verifying UTF-8 validity
    /// and character boundaries for every slot in the active window.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if the active byte span is not
    /// valid UTF-8 or any offset splits a multibyte scalar value.
    pub fn try_into_utf8(self) -> Result<Utf8Values<O>> {
        Utf8Values::try_new(self.offsets, self.values)
    }

    /// Returns entry `index` as raw bytes.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    pub fn value(&self, index: usize) -> &[u8] {
        let offs = self.offsets.as_slice();
        let start = offs[index].as_usize();
        let end = offs[index + 1].as_usize();
        &self.values.as_bytes()[start..end]
    }

    /// Byte offsets bounding each entry.
    #[inline]
    #[must_use]
    pub const fn offsets(&self) -> &Offsets<O> {
        &self.offsets
    }

    /// Raw contiguous value bytes.
    #[inline]
    #[must_use]
    pub const fn values(&self) -> &RawBuf {
        &self.values
    }

    /// Number of logical entries.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.offsets.len()
    }

    /// Whether this leaf has zero entries.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Narrows the active window in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        Ok(Self {
            offsets: self.offsets.slice(start, len)?,
            values: self.values.clone(),
        })
    }

    /// Narrows the active window by value in O(1) without promoting buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn into_slice(mut self, start: usize, len: usize) -> Result<Self> {
        self.offsets = self.offsets.into_slice(start, len)?;
        Ok(self)
    }

    /// Unwraps the offset table and raw value buffer.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (Offsets<O>, RawBuf) {
        (self.offsets, self.values)
    }
}

/// Offset-delimited UTF-8 string payload (`offsets.last_usize() <= values.len()`,
/// with valid UTF-8 and character-boundary offsets).
///
/// The entire active span `values[offsets[0]..offsets[len]]` (including null
/// slots) is valid UTF-8 and every offset falls on a UTF-8 character boundary.
#[derive(Debug, Clone)]
pub struct Utf8Values<O: Offset + Scalar> {
    offsets: Offsets<O>,
    values: RawBuf,
}

impl<O: Offset + Scalar> Utf8Values<O> {
    fn validate(offsets: &Offsets<O>, values: &RawBuf) -> Result<()> {
        BinaryValues::validate(offsets, values)?;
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

    /// Validates byte containment, UTF-8 validity over the full active span,
    /// and character boundaries for every offset.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] or [`crate::IrErrorKind::Invalid`].
    pub fn try_new(offsets: Offsets<O>, values: RawBuf) -> Result<Self> {
        Self::validate(&offsets, &values)?;
        Ok(Self { offsets, values })
    }

    /// Constructs a `Utf8Values` without re-checking UTF-8 in release builds.
    ///
    /// # Safety
    ///
    /// `offsets.last_usize() <= values.len()` must hold, the byte slice
    /// `values.as_bytes()[offsets.first_usize()..offsets.last_usize()]` must be
    /// valid UTF-8, and every offset in `offsets.as_slice()` must lie on a
    /// UTF-8 character boundary.
    #[inline]
    #[must_use]
    pub unsafe fn new_unchecked(offsets: Offsets<O>, values: RawBuf) -> Self {
        debug_assert!(
            Self::validate(&offsets, &values).is_ok(),
            "Utf8Values::new_unchecked precondition violated"
        );
        Self { offsets, values }
    }

    /// Weakens this leaf into a [`BinaryValues`] without copying or scanning.
    #[inline]
    #[must_use]
    pub fn into_binary(self) -> BinaryValues<O> {
        BinaryValues {
            offsets: self.offsets,
            values: self.values,
        }
    }

    /// Returns entry `index` as a UTF-8 string slice without
    /// re-scanning.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    pub fn value(&self, index: usize) -> &str {
        let offs = self.offsets.as_slice();
        let start = offs[index].as_usize();
        let end = offs[index + 1].as_usize();
        let bytes = &self.values.as_bytes()[start..end];
        // SAFETY: `Utf8Values` guarantees the full active span is valid UTF-8
        // and every offset sits on a UTF-8 character boundary.
        unsafe { std::str::from_utf8_unchecked(bytes) }
    }

    /// Byte offsets bounding each entry.
    #[inline]
    #[must_use]
    pub const fn offsets(&self) -> &Offsets<O> {
        &self.offsets
    }

    /// Raw contiguous UTF-8 bytes.
    #[inline]
    #[must_use]
    pub const fn values(&self) -> &RawBuf {
        &self.values
    }

    /// Number of logical entries.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.offsets.len()
    }

    /// Whether this leaf has zero entries.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Narrows the active window in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        Ok(Self {
            offsets: self.offsets.slice(start, len)?,
            values: self.values.clone(),
        })
    }

    /// Narrows the active window by value in O(1) without promoting buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn into_slice(mut self, start: usize, len: usize) -> Result<Self> {
        self.offsets = self.offsets.into_slice(start, len)?;
        Ok(self)
    }

    /// Unwraps the offset table and raw value buffer.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (Offsets<O>, RawBuf) {
        (self.offsets, self.values)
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

/// 16-byte inline-or-referenced binary views and their backing buffers
/// (including zeroed null slots).
#[derive(Debug, Clone)]
pub struct BinaryViews {
    views: IrBuf<u128>,
    buffers: Box<[RawBuf]>,
    offset: usize,
    len: usize,
}

impl BinaryViews {
    /// Validates every view descriptor in `views[offset..offset + len]`.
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
        validate_views::<false>(&views, &buffers, offset, len)?;
        Ok(Self {
            views,
            buffers,
            offset,
            len,
        })
    }

    /// Constructs a `BinaryViews` without re-validating view descriptors in
    /// release builds.
    ///
    /// # Safety
    ///
    /// `offset.checked_add(len).is_some_and(|end| end <= views.len())` must
    /// hold, and every descriptor in `views[offset..offset + len]` must satisfy
    /// the Arrow binary view layout with `len <= i32::MAX`, zero-padded inline
    /// tails, non-negative in-bounds buffer index and `offset + len`, and
    /// matching 4-byte prefix for out-of-line views.
    #[inline]
    #[must_use]
    pub unsafe fn new_unchecked(
        views: IrBuf<u128>,
        buffers: Box<[RawBuf]>,
        offset: usize,
        len: usize,
    ) -> Self {
        debug_assert!(
            validate_views::<false>(&views, &buffers, offset, len).is_ok(),
            "BinaryViews::new_unchecked precondition violated"
        );
        Self {
            views,
            buffers,
            offset,
            len,
        }
    }

    /// Promotes this leaf into a [`Utf8Views`] after checking UTF-8 on every
    /// active descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if any view payload is invalid UTF-8.
    pub fn try_into_utf8(self) -> Result<Utf8Views> {
        Utf8Views::try_new(self.views, self.buffers, self.offset, self.len)
    }

    /// Returns entry `index` as raw bytes.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    pub fn value(&self, index: usize) -> &[u8] {
        assert!(index < self.len, "byte view index out of bounds");
        view_bytes(&self.views, &self.buffers, self.offset + index)
    }

    /// Active slice of raw 16-byte view headers.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u128] {
        &self.views.as_slice()[self.offset..self.offset + self.len]
    }

    /// Underlying full views buffer before windowing.
    #[inline]
    #[must_use]
    pub const fn views_buffer(&self) -> &IrBuf<u128> {
        &self.views
    }

    /// Variadic out-of-line data buffers indexed by long view entries.
    #[inline]
    #[must_use]
    pub fn buffers(&self) -> &[RawBuf] {
        &self.buffers
    }

    /// Starting element index inside the underlying views buffer.
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Number of view slots in the active window.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the active window is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Narrows the active window in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("byte views slice", start, len, self.len));
        }
        Ok(Self {
            views: self.views.clone(),
            buffers: self.buffers.clone(),
            offset: self.offset + start,
            len,
        })
    }

    /// Narrows the active window by value in O(1) without promoting buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn into_slice(mut self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("byte views slice", start, len, self.len));
        }
        self.offset += start;
        self.len = len;
        Ok(self)
    }

    /// Unwraps the views buffer, variadic buffer slice, offset, and length.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (IrBuf<u128>, Box<[RawBuf]>, usize, usize) {
        (self.views, self.buffers, self.offset, self.len)
    }
}

/// 16-byte inline-or-referenced UTF-8 string views and their backing buffers
/// (including zeroed null slots).
#[derive(Debug, Clone)]
pub struct Utf8Views {
    views: IrBuf<u128>,
    buffers: Box<[RawBuf]>,
    offset: usize,
    len: usize,
}

impl Utf8Views {
    /// Validates every view descriptor and its UTF-8 bytes in
    /// `views[offset..offset + len]`.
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
        validate_views::<true>(&views, &buffers, offset, len)?;
        Ok(Self {
            views,
            buffers,
            offset,
            len,
        })
    }

    /// Constructs a `Utf8Views` without re-validating descriptors or UTF-8
    /// in release builds.
    ///
    /// # Safety
    ///
    /// Every precondition of [`BinaryViews::new_unchecked`] must hold, and
    /// every view payload in `views[offset..offset + len]` must be valid UTF-8.
    #[inline]
    #[must_use]
    pub unsafe fn new_unchecked(
        views: IrBuf<u128>,
        buffers: Box<[RawBuf]>,
        offset: usize,
        len: usize,
    ) -> Self {
        debug_assert!(
            validate_views::<true>(&views, &buffers, offset, len).is_ok(),
            "Utf8Views::new_unchecked precondition violated"
        );
        Self {
            views,
            buffers,
            offset,
            len,
        }
    }

    /// Weakens this leaf into a [`BinaryViews`] without copying or scanning.
    #[inline]
    #[must_use]
    pub fn into_binary(self) -> BinaryViews {
        BinaryViews {
            views: self.views,
            buffers: self.buffers,
            offset: self.offset,
            len: self.len,
        }
    }

    /// Returns entry `index` as a UTF-8 string slice without
    /// re-scanning.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    #[must_use]
    pub fn value(&self, index: usize) -> &str {
        assert!(index < self.len, "utf8 view index out of bounds");
        let bytes = view_bytes(&self.views, &self.buffers, self.offset + index);
        // SAFETY: `Utf8Views` validates UTF-8 for every slot in the active window.
        unsafe { std::str::from_utf8_unchecked(bytes) }
    }

    /// Active slice of raw 16-byte view headers.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u128] {
        &self.views.as_slice()[self.offset..self.offset + self.len]
    }

    /// Underlying full views buffer before windowing.
    #[inline]
    #[must_use]
    pub const fn views_buffer(&self) -> &IrBuf<u128> {
        &self.views
    }

    /// Variadic out-of-line data buffers indexed by long view entries.
    #[inline]
    #[must_use]
    pub fn buffers(&self) -> &[RawBuf] {
        &self.buffers
    }

    /// Starting element index inside the underlying views buffer.
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Number of view slots in the active window.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the active window is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Narrows the active window in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("byte views slice", start, len, self.len));
        }
        Ok(Self {
            views: self.views.clone(),
            buffers: self.buffers.clone(),
            offset: self.offset + start,
            len,
        })
    }

    /// Narrows the active window by value in O(1) without promoting buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if out of bounds.
    #[inline]
    pub fn into_slice(mut self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("byte views slice", start, len, self.len));
        }
        self.offset += start;
        self.len = len;
        Ok(self)
    }

    /// Unwraps the views buffer, variadic buffer slice, offset, and length.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (IrBuf<u128>, Box<[RawBuf]>, usize, usize) {
        (self.views, self.buffers, self.offset, self.len)
    }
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
        match self {
            Self::I8(s) => s.len(),
            Self::I16(s) => s.len(),
            Self::I32(s) => s.len(),
            Self::I64(s) => s.len(),
            Self::U8(s) => s.len(),
            Self::U16(s) => s.len(),
            Self::U32(s) => s.len(),
            Self::U64(s) => s.len(),
        }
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
    pub fn get_usize(&self, index: usize) -> Option<usize> {
        match self {
            Self::I8(s) => usize::try_from(*s.get(index)?).ok(),
            Self::I16(s) => usize::try_from(*s.get(index)?).ok(),
            Self::I32(s) => usize::try_from(*s.get(index)?).ok(),
            Self::I64(s) => usize::try_from(*s.get(index)?).ok(),
            Self::U8(s) => Some(usize::from(*s.get(index)?)),
            Self::U16(s) => Some(usize::from(*s.get(index)?)),
            Self::U32(s) => usize::try_from(*s.get(index)?).ok(),
            Self::U64(s) => usize::try_from(*s.get(index)?).ok(),
        }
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
    /// Wraps a raw buffer as typed dictionary keys matching `key`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] on alignment or stride mismatch.
    pub fn from_raw(key: DictKey, raw: RawBuf) -> Result<Self> {
        Ok(match key {
            DictKey::I8 => Self::I8(raw.try_into_typed()?),
            DictKey::I16 => Self::I16(raw.try_into_typed()?),
            DictKey::I32 => Self::I32(raw.try_into_typed()?),
            DictKey::I64 => Self::I64(raw.try_into_typed()?),
            DictKey::U8 => Self::U8(raw.try_into_typed()?),
            DictKey::U16 => Self::U16(raw.try_into_typed()?),
            DictKey::U32 => Self::U32(raw.try_into_typed()?),
            DictKey::U64 => Self::U64(raw.try_into_typed()?),
        })
    }

    /// Key integer tag.
    #[inline]
    #[must_use]
    pub const fn key_type(&self) -> DictKey {
        match self {
            Self::I8(_) => DictKey::I8,
            Self::I16(_) => DictKey::I16,
            Self::I32(_) => DictKey::I32,
            Self::I64(_) => DictKey::I64,
            Self::U8(_) => DictKey::U8,
            Self::U16(_) => DictKey::U16,
            Self::U32(_) => DictKey::U32,
            Self::U64(_) => DictKey::U64,
        }
    }

    /// Number of key elements in the backing buffer.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::I8(b) => b.len(),
            Self::I16(b) => b.len(),
            Self::I32(b) => b.len(),
            Self::I64(b) => b.len(),
            Self::U8(b) => b.len(),
            Self::U16(b) => b.len(),
            Self::U32(b) => b.len(),
            Self::U64(b) => b.len(),
        }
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
        match self {
            Self::I8(b) => b.as_raw(),
            Self::I16(b) => b.as_raw(),
            Self::I32(b) => b.as_raw(),
            Self::I64(b) => b.as_raw(),
            Self::U8(b) => b.as_raw(),
            Self::U16(b) => b.as_raw(),
            Self::U32(b) => b.as_raw(),
            Self::U64(b) => b.as_raw(),
        }
    }

    /// Unwraps the backing [`RawBuf`] without copying or promoting.
    #[inline]
    #[must_use]
    pub fn into_raw(self) -> RawBuf {
        match self {
            Self::I8(b) => b.into_raw(),
            Self::I16(b) => b.into_raw(),
            Self::I32(b) => b.into_raw(),
            Self::I64(b) => b.into_raw(),
            Self::U8(b) => b.into_raw(),
            Self::U16(b) => b.into_raw(),
            Self::U32(b) => b.into_raw(),
            Self::U64(b) => b.into_raw(),
        }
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

/// Dictionary-encoded column payload pairing in-range `keys`, shared `values`,
/// a row window (`offset`, `len`), and optional key-level `validity`.
///
/// Every non-null row's key converts cleanly via `usize::try_from` into
/// `0..values.len()`. Null rows may hold arbitrary key bit patterns, so the
/// validity bitmap can only be narrowed (via [`Self::and_validity`] or
/// [`Self::and_mask`]) or sliced alongside the keys.
#[derive(Debug, Clone)]
pub struct Dictionary {
    keys: DictKeys,
    values: SharedDict,
    offset: usize,
    len: usize,
    validity: Option<Validity>,
}

impl Dictionary {
    fn validate(
        keys: &DictKeys,
        values: &SharedDict,
        offset: usize,
        len: usize,
        validity: Option<&Validity>,
    ) -> Result<()> {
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
        match keys {
            DictKeys::I8(b) => check_key_slice(&b.as_slice()[offset..end], validity, dict_len),
            DictKeys::I16(b) => check_key_slice(&b.as_slice()[offset..end], validity, dict_len),
            DictKeys::I32(b) => check_key_slice(&b.as_slice()[offset..end], validity, dict_len),
            DictKeys::I64(b) => check_key_slice(&b.as_slice()[offset..end], validity, dict_len),
            DictKeys::U8(b) => check_key_slice(&b.as_slice()[offset..end], validity, dict_len),
            DictKeys::U16(b) => check_key_slice(&b.as_slice()[offset..end], validity, dict_len),
            DictKeys::U32(b) => check_key_slice(&b.as_slice()[offset..end], validity, dict_len),
            DictKeys::U64(b) => check_key_slice(&b.as_slice()[offset..end], validity, dict_len),
        }
    }

    /// Validates bounds and ensures every non-null key indexes `values`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`], [`crate::IrErrorKind::LengthMismatch`],
    /// or [`crate::IrErrorKind::Invalid`].
    pub fn try_new(
        keys: DictKeys,
        values: SharedDict,
        offset: usize,
        len: usize,
        validity: Option<Validity>,
    ) -> Result<Self> {
        Self::validate(&keys, &values, offset, len, validity.as_ref())?;
        Ok(Self {
            keys,
            values,
            offset,
            len,
            validity,
        })
    }

    /// Seals dictionary parts without re-checking key bounds in release builds.
    ///
    /// # Safety
    ///
    /// `offset + len <= keys.len()` must hold without overflow, `validity` (if
    /// `Some`) must have length `len`, and every valid row's key in
    /// `keys[offset..offset + len]` must satisfy `usize::try_from(k) < values.len()`.
    #[inline]
    #[must_use]
    pub unsafe fn new_unchecked(
        keys: DictKeys,
        values: SharedDict,
        offset: usize,
        len: usize,
        validity: Option<Validity>,
    ) -> Self {
        debug_assert!(
            Self::validate(&keys, &values, offset, len, validity.as_ref()).is_ok(),
            "Dictionary::new_unchecked precondition violated"
        );
        Self {
            keys,
            values,
            offset,
            len,
            validity,
        }
    }

    /// Monotonically narrows validity by intersecting with `mask` (always
    /// reading raw bitmap bits, ignoring any cached count on `mask`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::LengthMismatch`] if `mask.len() != self.len()`.
    pub fn and_mask(mut self, mask: Mask<'_>) -> Result<Self> {
        if mask.len() != self.len {
            return Err(IrError::length_mismatch(
                "dictionary validity",
                self.len,
                mask.len(),
            ));
        }
        self.validity = Validity::and_mask_opt(self.validity, mask)?;
        Ok(self)
    }

    /// Monotonically narrows validity by intersecting with `other`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::LengthMismatch`] if `other.len() != self.len()`.
    pub fn and_validity(mut self, other: &Validity) -> Result<Self> {
        if other.len() != self.len {
            return Err(IrError::length_mismatch(
                "dictionary validity",
                self.len,
                other.len(),
            ));
        }
        self.validity = match self.validity {
            Some(existing) => existing.and(other)?,
            None => other.clone().into_normalized(),
        };
        Ok(self)
    }

    /// Narrows the active window in O(1), keeping keys and validity paired.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `[start, start + len)` exceeds
    /// `self.len()`.
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("dictionary slice", start, len, self.len));
        }
        let validity = match &self.validity {
            Some(v) => v.slice_lazy(start, len)?,
            None => None,
        };
        Ok(Self {
            keys: self.keys.clone(),
            values: self.values.clone(),
            offset: self.offset + start,
            len,
            validity,
        })
    }

    /// Narrows the active window by value in O(1) without promoting buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `[start, start + len)` exceeds
    /// `self.len()`.
    pub fn into_slice(mut self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("dictionary slice", start, len, self.len));
        }
        self.validity = match self.validity {
            Some(v) => v.into_slice_lazy(start, len)?,
            None => None,
        };
        self.offset += start;
        self.len = len;
        Ok(self)
    }

    /// Clears a lazily sliced all-valid bitmap to `None` and returns `true`
    /// when zero nulls remain (preserving the key-bounds invariant because
    /// every row in the slice was already valid).
    #[inline]
    pub(crate) fn ensure_no_nulls(&mut self) -> bool {
        self.validity = self.validity.take().and_then(Validity::into_normalized);
        self.validity.is_none()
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
        match &self.keys {
            DictKeys::I8(b) => DictKeysRef::I8(&b.as_slice()[range]),
            DictKeys::I16(b) => DictKeysRef::I16(&b.as_slice()[range]),
            DictKeys::I32(b) => DictKeysRef::I32(&b.as_slice()[range]),
            DictKeys::I64(b) => DictKeysRef::I64(&b.as_slice()[range]),
            DictKeys::U8(b) => DictKeysRef::U8(&b.as_slice()[range]),
            DictKeys::U16(b) => DictKeysRef::U16(&b.as_slice()[range]),
            DictKeys::U32(b) => DictKeysRef::U32(&b.as_slice()[range]),
            DictKeys::U64(b) => DictKeysRef::U64(&b.as_slice()[range]),
        }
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

    /// Optional paired validity bitmap.
    #[inline]
    #[must_use]
    pub const fn validity(&self) -> Option<&Validity> {
        self.validity.as_ref()
    }

    /// Releases the keys, shared values, offset, length, and validity bitmap.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (DictKeys, SharedDict, usize, usize, Option<Validity>) {
        (self.keys, self.values, self.offset, self.len, self.validity)
    }
}
