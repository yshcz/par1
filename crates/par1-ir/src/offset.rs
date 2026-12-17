//! Signed 32- and 64-bit offsets and list-view ranges for variable-width columns.
//!
//! Variable-length binary, string, list, and map columns index into payload
//! bytes or child rows with [`Offsets`], while list-view columns pair starting
//! offsets with per-row lengths in [`ListViewRanges`]. [`Offset`] is the sealed
//! trait shared by `i32` and `i64`, exposing checked conversions and width
//! constants (`IS_LARGE`, `MAX_OFFSET`).
//!
//! [`Offsets`] guarantees non-negative, monotonically non-decreasing `len + 1`
//! entries within its buffer, and [`ListViewRanges`] guarantees non-negative
//! `(offset, size)` pairs within its target child length. Both invariants are
//! checked in `try_new`.

use crate::buffer::IrBuf;
use crate::error::{IrError, Result};
use crate::scalar::Scalar;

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

pub(crate) fn alloc_zero_typed<T: Scalar + Default>(len: usize) -> Result<IrBuf<T>> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| IrError::count("all-null elements", len, isize::MAX as usize))?;
    vec.resize(len, T::default());
    Ok(IrBuf::from_vec(vec))
}

/// Non-negative, monotonically non-decreasing `len + 1` offsets
/// starting at element `offset` within `buf`.
#[derive(Debug, Clone)]
pub struct Offsets<O: Offset + Scalar> {
    buf: IrBuf<O>,
    offset: usize,
    len: usize,
}

#[inline]
fn is_non_decreasing<O: Offset>(slice: &[O]) -> bool {
    let mut bad = false;
    let (head_chunks, head_rem) = slice[..slice.len() - 1].as_chunks::<16>();
    let (next_chunks, next_rem) = slice[1..].as_chunks::<16>();
    for (a, b) in head_chunks.iter().zip(next_chunks) {
        let mut chunk_bad = false;
        for i in 0..16 {
            chunk_bad |= b[i] < a[i];
        }
        bad |= chunk_bad;
    }
    for (&a, &b) in head_rem.iter().zip(next_rem) {
        bad |= b < a;
    }
    !bad
}

#[cold]
#[inline(never)]
fn validate_offsets_slow<O: Offset>(slice: &[O]) -> Result<()> {
    let mut prev = 0_usize;
    for &raw in slice {
        let cur = raw
            .try_as_usize()
            .ok_or_else(|| IrError::invalid("offset is negative or exceeds usize"))?;
        if cur < prev {
            return Err(IrError::invalid(
                "offsets are not monotonically non-decreasing",
            ));
        }
        prev = cur;
    }
    Ok(())
}

impl<O: Offset + Scalar> Offsets<O> {
    fn validate(buf: &IrBuf<O>, offset: usize, len: usize) -> Result<()> {
        let Some(count) = len.checked_add(1) else {
            return Err(IrError::row_range("offsets", offset, len, buf.len()));
        };
        let Some(end) = offset.checked_add(count) else {
            return Err(IrError::row_range("offsets", offset, count, buf.len()));
        };
        if end > buf.len() {
            return Err(IrError::row_range("offsets", offset, count, buf.len()));
        }
        let slice = &buf.as_slice()[offset..end];
        if slice[0].try_as_usize().is_some()
            && slice[len].try_as_usize().is_some()
            && is_non_decreasing(slice)
        {
            return Ok(());
        }
        validate_offsets_slow(slice)
    }

    /// Creates `len + 1` zero offsets spanning `len` empty logical slots.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] if `len + 1` overflows or
    /// allocation fails.
    pub fn zeros(len: usize) -> Result<Self> {
        let count = len
            .checked_add(1)
            .ok_or_else(|| IrError::count("all-null offsets", len, usize::MAX - 1))?;
        let buf = alloc_zero_typed::<O>(count)?;
        Ok(Self {
            buf,
            offset: 0,
            len,
        })
    }

    /// Creates zero logical slots backed by a single `0` offset entry.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] if allocation fails.
    pub fn empty() -> Result<Self> {
        Self::zeros(0)
    }

    /// Validates that `buf[offset..=offset + len]` is in bounds, non-negative
    /// (representable as `usize`), and monotonically non-decreasing.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] when the window is out of
    /// bounds, or [`crate::IrErrorKind::Invalid`] when any offset is negative,
    /// overflows `usize`, or decreases.
    pub fn try_new(buf: IrBuf<O>, offset: usize, len: usize) -> Result<Self> {
        Self::validate(&buf, offset, len)?;
        Ok(Self { buf, offset, len })
    }

    /// Wraps `buf[offset..=offset + len]` without validating in release builds.
    ///
    /// # Safety
    ///
    /// `offset + len + 1 <= buf.len()` must hold without overflow, and every
    /// element in `buf.as_slice()[offset..=offset + len]` must convert cleanly
    /// via [`Offset::try_as_usize`] in monotonically non-decreasing order.
    #[inline]
    #[must_use]
    #[expect(
        unsafe_code,
        reason = "skips re-validating monotonic caller-constructed offsets"
    )]
    pub unsafe fn new_unchecked(buf: IrBuf<O>, offset: usize, len: usize) -> Self {
        debug_assert!(
            Self::validate(&buf, offset, len).is_ok(),
            "Offsets::new_unchecked precondition violated: {:?}",
            Self::validate(&buf, offset, len)
        );
        Self { buf, offset, len }
    }

    /// Returns the `len + 1` offsets spanning the active window.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[O] {
        &self.buf.as_slice()[self.offset..self.offset + self.len + 1]
    }

    /// First offset of the active window as `usize`.
    #[inline]
    #[must_use]
    pub fn first_usize(&self) -> usize {
        self.buf.as_slice()[self.offset].as_usize()
    }

    /// Final offset of the active window as `usize`.
    #[inline]
    #[must_use]
    pub fn last_usize(&self) -> usize {
        self.buf.as_slice()[self.offset + self.len].as_usize()
    }

    /// Starting element index inside [`Self::buffer`].
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Number of logical slots represented (one fewer than `as_slice().len()`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether zero logical slots are represented.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Underlying full offset buffer before windowing.
    #[inline]
    #[must_use]
    pub const fn buffer(&self) -> &IrBuf<O> {
        &self.buf
    }

    /// Narrows the logical slot window in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `[start, start + len)` exceeds
    /// `self.len()`.
    #[inline]
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("offsets slice", start, len, self.len));
        }
        Ok(Self {
            buf: self.buf.clone(),
            offset: self.offset + start,
            len,
        })
    }

    /// Narrows the logical slot window by value in O(1) without promoting the
    /// underlying buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `[start, start + len)` exceeds
    /// `self.len()`.
    #[inline]
    pub fn into_slice(mut self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("offsets slice", start, len, self.len));
        }
        self.offset += start;
        self.len = len;
        Ok(self)
    }

    /// Releases the underlying buffer, element offset, and logical length.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (IrBuf<O>, usize, usize) {
        (self.buf, self.offset, self.len)
    }
}

/// In-bounds `(offsets, sizes)` pairs for a list-view column targeting a child
/// column of length at least `child_len`.
///
/// Every slot (including null slots, conventionally stored with `size = 0`)
/// satisfies `offset >= 0`, `size >= 0`, no overflow on `offset + size` in
/// either `O` or `usize`, and `offset + size <= child_len`.
#[derive(Debug, Clone)]
pub struct ListViewRanges<O: Offset + Scalar> {
    offsets: IrBuf<O>,
    sizes: IrBuf<O>,
    offset: usize,
    len: usize,
    child_len: usize,
}

impl<O: Offset + Scalar> ListViewRanges<O> {
    fn validate(
        offsets: &IrBuf<O>,
        sizes: &IrBuf<O>,
        offset: usize,
        len: usize,
        child_len: usize,
    ) -> Result<()> {
        let Some(end) = offset.checked_add(len) else {
            return Err(IrError::row_range(
                "list view offsets",
                offset,
                len,
                offsets.len(),
            ));
        };
        if end > offsets.len() {
            return Err(IrError::row_range(
                "list view offsets",
                offset,
                len,
                offsets.len(),
            ));
        }
        if end > sizes.len() {
            return Err(IrError::row_range(
                "list view sizes",
                offset,
                len,
                sizes.len(),
            ));
        }
        for (&raw_off, &raw_size) in offsets.as_slice()[offset..end]
            .iter()
            .zip(&sizes.as_slice()[offset..end])
        {
            if raw_off.try_as_usize().is_none() || raw_size.try_as_usize().is_none() {
                return Err(IrError::invalid(
                    "list view offset or size is negative or exceeds usize",
                ));
            }
            let sum = raw_off.checked_add(raw_size).ok_or_else(|| {
                IrError::invalid("list view offset + size overflows offset width")
            })?;
            let stop = sum
                .try_as_usize()
                .ok_or_else(|| IrError::invalid("list view end exceeds usize"))?;
            if stop > child_len {
                return Err(IrError::row_range(
                    "list view child",
                    raw_off.as_usize(),
                    raw_size.as_usize(),
                    child_len,
                ));
            }
        }
        Ok(())
    }

    /// Creates `len` zeroed `(0, 0)` list-view ranges targeting any child
    /// column.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] if allocation fails.
    pub fn zeros(len: usize) -> Result<Self> {
        let offsets = alloc_zero_typed::<O>(len)?;
        let sizes = alloc_zero_typed::<O>(len)?;
        Ok(Self {
            offsets,
            sizes,
            offset: 0,
            len,
            child_len: 0,
        })
    }

    /// Validates all `(offset, size)` entries in `offset..offset + len` against
    /// `child_len`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] or [`crate::IrErrorKind::Invalid`].
    pub fn try_new(
        offsets: IrBuf<O>,
        sizes: IrBuf<O>,
        offset: usize,
        len: usize,
        child_len: usize,
    ) -> Result<Self> {
        Self::validate(&offsets, &sizes, offset, len, child_len)?;
        Ok(Self {
            offsets,
            sizes,
            offset,
            len,
            child_len,
        })
    }

    /// Wraps list-view range buffers without re-validating in release builds.
    ///
    /// # Safety
    ///
    /// `offset.checked_add(len)` must not overflow and must be at most both
    /// `offsets.len()` and `sizes.len()`, and every active `(o, s)` pair must
    /// be non-negative, satisfy `o.checked_add(s).is_some()` in `O`, fit in
    /// `usize`, and end at or before `child_len`.
    #[inline]
    #[must_use]
    #[expect(
        unsafe_code,
        reason = "skips re-validating caller-constructed list-view ranges"
    )]
    pub unsafe fn new_unchecked(
        offsets: IrBuf<O>,
        sizes: IrBuf<O>,
        offset: usize,
        len: usize,
        child_len: usize,
    ) -> Self {
        debug_assert!(
            Self::validate(&offsets, &sizes, offset, len, child_len).is_ok(),
            "ListViewRanges::new_unchecked precondition violated"
        );
        Self {
            offsets,
            sizes,
            offset,
            len,
            child_len,
        }
    }

    /// Active slice of element offsets.
    #[inline]
    #[must_use]
    pub fn offsets_slice(&self) -> &[O] {
        &self.offsets.as_slice()[self.offset..self.offset + self.len]
    }

    /// Active slice of element counts.
    #[inline]
    #[must_use]
    pub fn sizes_slice(&self) -> &[O] {
        &self.sizes.as_slice()[self.offset..self.offset + self.len]
    }

    /// Starting element index inside both buffers.
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Number of logical list entries.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether zero logical list entries are represented.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Minimum child length guaranteed to cover every `(offset, size)` pair.
    #[inline]
    #[must_use]
    pub const fn child_len(&self) -> usize {
        self.child_len
    }

    /// Underlying full offsets buffer before windowing.
    #[inline]
    #[must_use]
    pub const fn offsets_buffer(&self) -> &IrBuf<O> {
        &self.offsets
    }

    /// Underlying full sizes buffer before windowing.
    #[inline]
    #[must_use]
    pub const fn sizes_buffer(&self) -> &IrBuf<O> {
        &self.sizes
    }

    /// Narrows the active window in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `[start, start + len)` exceeds
    /// `self.len()`.
    #[inline]
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("list view slice", start, len, self.len));
        }
        Ok(Self {
            offsets: self.offsets.clone(),
            sizes: self.sizes.clone(),
            offset: self.offset + start,
            len,
            child_len: self.child_len,
        })
    }

    /// Narrows the active window by value in O(1) without promoting buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `[start, start + len)` exceeds
    /// `self.len()`.
    #[inline]
    pub fn into_slice(mut self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("list view slice", start, len, self.len));
        }
        self.offset += start;
        self.len = len;
        Ok(self)
    }

    /// Unwraps the offset buffer, size buffer, offset, length, and child bound.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (IrBuf<O>, IrBuf<O>, usize, usize, usize) {
        (
            self.offsets,
            self.sizes,
            self.offset,
            self.len,
            self.child_len,
        )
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

    #[test]
    fn offsets_try_new_checks_monotonicity_and_error_kinds() {
        use crate::error::IrErrorKind;

        for len in [0usize, 1, 15, 16, 17, 31, 32, 33] {
            let vals: Vec<i32> = (0..=len).map(|i| (i * 2) as i32).collect();
            assert!(Offsets::try_new(IrBuf::from_vec(vals), 0, len).is_ok());

            let vals64: Vec<i64> = (0..=len).map(|i| (i * 3) as i64).collect();
            assert!(Offsets::try_new(IrBuf::from_vec(vals64), 0, len).is_ok());
        }

        // RowRange bounds and overflow checks.
        assert!(matches!(
            Offsets::try_new(IrBuf::from_vec(vec![0i32]), 0, usize::MAX)
                .unwrap_err()
                .kind(),
            IrErrorKind::RowRange { .. }
        ));
        assert!(matches!(
            Offsets::try_new(IrBuf::from_vec(vec![0i32]), usize::MAX, 0)
                .unwrap_err()
                .kind(),
            IrErrorKind::RowRange { .. }
        ));
        assert!(matches!(
            Offsets::try_new(IrBuf::from_vec(vec![0i32, 1]), 0, 2)
                .unwrap_err()
                .kind(),
            IrErrorKind::RowRange { .. }
        ));

        // Negative offsets (leading, interior past chunk stride, trailing, and wrap pair).
        for bad in [
            vec![-1i32],
            vec![-2, -1],
            vec![0, -1, 5],
            vec![i32::MAX, i32::MIN],
        ] {
            let len = bad.len() - 1;
            let err = Offsets::try_new(IrBuf::from_vec(bad), 0, len).unwrap_err();
            assert!(matches!(
                err.kind(),
                IrErrorKind::Invalid("offset is negative or exceeds usize")
            ));
        }

        // Decrease across and past the 16-element chunk boundary.
        for pos in [1usize, 15, 16, 17, 33] {
            let mut vals: Vec<i32> = (1..=36).collect();
            vals[pos] = vals[pos - 1] - 1;
            let err = Offsets::try_new(IrBuf::from_vec(vals), 0, 35).unwrap_err();
            assert!(matches!(
                err.kind(),
                IrErrorKind::Invalid("offsets are not monotonically non-decreasing")
            ));

            let mut neg: Vec<i64> = (0..=35).collect();
            neg[pos] = -5;
            let err = Offsets::try_new(IrBuf::from_vec(neg), 0, 35).unwrap_err();
            assert!(matches!(
                err.kind(),
                IrErrorKind::Invalid("offset is negative or exceeds usize")
            ));
        }

        // Window offset ignores out-of-order prefix/suffix outside active slice.
        let windowed = IrBuf::from_vec(vec![-9i32, 2, 2, 5, 1]);
        assert!(Offsets::try_new(windowed, 1, 2).is_ok());
    }
}
