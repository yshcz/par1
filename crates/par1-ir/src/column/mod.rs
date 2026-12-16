//! Owned column trees representing one field of an [`crate::IrBatch`].
//!
//! Each [`IrColumn`] pairs a physical [`IrData`] tree with a logical row window
//! and optional [`Validity`] null bitmap. Variable-width, view, and dictionary
//! payloads live in [`crate::values`], and offset/range buffers live in
//! [`crate::offset`]. Every constructed column guarantees in-bounds slices,
//! sufficient child lengths, monotone offsets, valid UTF-8 on string variants,
//! well-formed byte views, and in-range dictionary keys.
//!
//! Self-windowed variants (variable-width binary/UTF-8, views, lists, list
//! views, and dictionaries) normalize `IrColumn::offset` to `0` on
//! construction so their inner leaf always aligns directly to `0..col.len()`.
//! Dictionary validity lives strictly inside [`Dictionary`], keeping a single
//! source of truth.

mod int256;
mod null;

use std::fmt;
use std::mem;

pub use crate::buffer::IrBuf;
use crate::buffer::RawBuf;
use crate::error::{IrError, Result};
use crate::mask::Mask;
use crate::offset::{ListViewRanges, Offset, Offsets};
use crate::schema::{IrField, IrType, MAX_TYPE_DEPTH, align_log2_of, fixed_layout_of};
use crate::validity::{Validity, check_bit_range};
use crate::values::{BinaryValues, BinaryViews, Dictionary, Utf8Values, Utf8Views};

mod sealed {
    pub trait Sealed {}
}

/// Scalar representations with no padding or invalid bit patterns.
///
/// This trait is sealed so shared bytes can be reinterpreted as these values.
pub trait Scalar: sealed::Sealed + Copy + Send + Sync + 'static {
    /// Borrows the initialized bytes of `values` in native byte order.
    #[inline]
    #[must_use]
    fn as_bytes(values: &[Self]) -> &[u8] {
        // SAFETY: Scalar is sealed to padding-free types. The byte
        // slice covers only initialized bytes and keeps the lifetime.
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
    }
}

macro_rules! scalars {
    ($($t:ty),+ $(,)?) => {$(
        impl sealed::Sealed for $t {}
        impl Scalar for $t {}
    )+};
}

/// A signed 256-bit integer, as a low unsigned and a high signed limb.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Int256 {
    /// Low 128 bits.
    pub low: u128,
    /// High 128 bits.
    pub high: i128,
}

/// A calendar interval of days and milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct DayTime {
    /// Days.
    pub days: i32,
    /// Milliseconds.
    pub milliseconds: i32,
}

/// A calendar interval of months, days, and nanoseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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

/// Physical storage payload of an [`IrColumn`].
///
/// Distinct variants separate UTF-8 string payloads from raw binary payloads,
/// 32-bit from 64-bit offsets, and list offsets from list-view ranges.
/// Variable-width, view, and dictionary payloads wrap types from
/// [`crate::values`], while list indices wrap types from [`crate::offset`].
#[derive(Debug, Default)]
pub enum IrData {
    /// An all-null column with no payload buffers.
    #[default]
    Null,
    /// Packed LSB-first boolean values.
    Boolean(IrBuf<u8>),
    /// Contiguous fixed-width native-endian scalar or opaque byte values
    /// (including 16-byte UUIDs and zero-width fixed-size binaries).
    ///
    /// Validated columns satisfy `align_log2 <= 6` (`align = 1usize << align_log2`),
    /// byte-alignment (`align_log2 == 0`) when `width == 0`,
    /// `width as usize % align == 0`, pointer alignment of non-empty `values` to
    /// `align`, byte-length divisibility by `width` when `align_log2 > 0`, and
    /// overflow-checked `(offset + len) * width <= values.len()`.
    Fixed {
        /// Element width in bytes (`0` for `IrType::FixedSizeBinary(0)`).
        width: u32,
        /// Base-2 logarithm of required element alignment in bytes.
        align_log2: u8,
        /// Backing byte buffer.
        values: RawBuf,
    },
    /// Variable-length binary values with 32-bit offsets.
    Binary(BinaryValues<i32>),
    /// Variable-length binary values with 64-bit offsets.
    LargeBinary(BinaryValues<i64>),
    /// Variable-length UTF-8 strings with 32-bit offsets.
    Utf8(Utf8Values<i32>),
    /// Variable-length UTF-8 strings with 64-bit offsets.
    LargeUtf8(Utf8Values<i64>),
    /// 16-byte binary views and their variadic buffers.
    BinaryView(BinaryViews),
    /// 16-byte UTF-8 string views and their variadic buffers.
    Utf8View(Utf8Views),
    /// Variable-length lists (or maps, whose child is a two-field struct) with
    /// 32-bit offsets indexing into `child`.
    List {
        /// Non-decreasing offsets aligned to the column window.
        offsets: Offsets<i32>,
        /// Child element column.
        child: Box<IrColumn>,
    },
    /// Variable-length lists with 64-bit offsets indexing into `child`.
    LargeList {
        /// Non-decreasing offsets aligned to the column window.
        offsets: Offsets<i64>,
        /// Child element column.
        child: Box<IrColumn>,
    },
    /// Variable-length list views with 32-bit offsets and sizes.
    ListView {
        /// In-bounds `(offset, size)` ranges targeting `child`.
        ranges: ListViewRanges<i32>,
        /// Child element column.
        child: Box<IrColumn>,
    },
    /// Variable-length list views with 64-bit offsets and sizes.
    LargeListView {
        /// In-bounds `(offset, size)` ranges targeting `child`.
        ranges: ListViewRanges<i64>,
        /// Child element column.
        child: Box<IrColumn>,
    },
    /// Fixed-size lists of `size` elements per logical row.
    FixedSizeList {
        /// Element count per parent entry.
        size: u32,
        /// Flattened element column containing entries from logical index `0`.
        child: Box<IrColumn>,
    },
    /// Struct fields indexed relative to the enclosing column's logical window.
    Struct(Vec<IrColumn>),
    /// Dictionary-encoded column pairing keys, shared values, and validity.
    Dict(Dictionary),
}

impl IrData {
    /// Whether this payload owns nested child columns directly.
    #[inline]
    #[must_use]
    pub const fn is_container(&self) -> bool {
        matches!(
            self,
            Self::List { .. }
                | Self::LargeList { .. }
                | Self::ListView { .. }
                | Self::LargeListView { .. }
                | Self::FixedSizeList { .. }
                | Self::Struct(_)
        )
    }

    /// Whether this leaf payload matches the storage required by `data_type`.
    /// Returns `false` for nested containers and dictionary columns.
    #[inline]
    #[must_use]
    pub fn matches_leaf_type(&self, data_type: &IrType) -> bool {
        leaf_matches(data_type, self)
    }

    /// Wraps a typed scalar buffer as [`IrData::Fixed`] without copying or
    /// promoting an unshared allocation.
    #[inline]
    #[must_use]
    pub fn from_scalar<T: Scalar>(buf: IrBuf<T>) -> Self {
        Self::Fixed {
            width: size_of::<T>() as u32,
            align_log2: align_log2_of::<T>(),
            values: buf.into_raw(),
        }
    }

    /// Borrows the underlying raw buffer, element byte width, and `align_log2`
    /// for fixed-width scalar or fixed-size binary payloads.
    #[inline]
    #[must_use]
    pub const fn as_fixed_raw(&self) -> Option<(&RawBuf, u32, u8)> {
        match self {
            Self::Fixed {
                width,
                align_log2,
                values,
            } => Some((values, *width, *align_log2)),
            _ => None,
        }
    }

    /// Borrows `(element_width, raw_bytes)` for an [`IrData::Fixed`] payload.
    #[inline]
    #[must_use]
    pub fn as_fixed_bytes(&self) -> Option<(usize, &[u8])> {
        match self {
            Self::Fixed { width, values, .. } => Some((*width as usize, values.as_bytes())),
            _ => None,
        }
    }

    /// Reinterprets an [`IrData::Fixed`] payload as `&[T]` when its physical
    /// layout matches `(size_of::<T>(), align_of::<T>())` and its backing bytes
    /// are properly aligned and evenly divisible by `size_of::<T>()` (empty
    /// buffers yield `Some(&[])`).
    ///
    /// Checks physical layout only; callers distinguishing nominal types that
    /// share a representation (such as `Int32` vs `Float32` vs `Date32`) must
    /// match the column's [`IrType`] separately.
    #[inline]
    #[must_use]
    pub fn as_scalar_slice<T: Scalar>(&self) -> Option<&[T]> {
        const {
            assert!(size_of::<T>() > 0);
        }
        let Self::Fixed {
            width,
            align_log2,
            values,
        } = self
        else {
            return None;
        };
        if *width as usize != size_of::<T>() || *align_log2 != align_log2_of::<T>() {
            return None;
        }
        let bytes = values.as_bytes();
        if bytes.is_empty() {
            return Some(&[]);
        }
        let ptr = bytes.as_ptr().cast::<T>();
        if !ptr.is_aligned() || !bytes.len().is_multiple_of(size_of::<T>()) {
            return None;
        }
        // SAFETY: `Scalar` is sealed to padding-free, all-bit-patterns-valid
        // `Copy` types; `ptr` is non-null, aligned for `T`, and covers
        // `bytes.len()` initialized immutable bytes divisible by `size_of::<T>()`.
        Some(unsafe { std::slice::from_raw_parts(ptr, bytes.len() / size_of::<T>()) })
    }

    /// Shares an [`IrData::Fixed`] payload as a typed [`IrBuf<T>`] without
    /// copying bytes when its physical layout matches `T`.
    ///
    /// Checks physical layout `(size_of::<T>(), align_of::<T>())` only; match
    /// the column's [`IrType`] separately when nominal distinction matters.
    #[inline]
    #[must_use]
    pub fn as_scalar_buf<T: Scalar>(&self) -> Option<IrBuf<T>> {
        let Self::Fixed {
            width,
            align_log2,
            values,
        } = self
        else {
            return None;
        };
        if *width as usize != size_of::<T>() || *align_log2 != align_log2_of::<T>() {
            return None;
        }
        values.clone().try_into_typed::<T>().ok()
    }

    /// Extracts the underlying raw buffer, element byte width, and `align_log2`
    /// without promoting an unshared allocation for fixed-width payloads.
    ///
    /// # Errors
    ///
    /// Returns `self` unchanged for non-fixed payloads.
    #[inline]
    #[expect(
        clippy::result_large_err,
        reason = "infallible try-conversion returning the original IrData without boxing"
    )]
    pub fn into_fixed_raw(self) -> std::result::Result<(RawBuf, u32, u8), Self> {
        match self {
            Self::Fixed {
                width,
                align_log2,
                values,
            } => Ok((values, width, align_log2)),
            other => Err(other),
        }
    }

    fn clone_leaf(&self) -> Option<Self> {
        Some(match self {
            Self::Null => Self::Null,
            Self::Boolean(b) => Self::Boolean(b.clone()),
            Self::Fixed {
                width,
                align_log2,
                values,
            } => Self::Fixed {
                width: *width,
                align_log2: *align_log2,
                values: values.clone(),
            },
            Self::Binary(leaf) => Self::Binary(leaf.clone()),
            Self::LargeBinary(leaf) => Self::LargeBinary(leaf.clone()),
            Self::Utf8(leaf) => Self::Utf8(leaf.clone()),
            Self::LargeUtf8(leaf) => Self::LargeUtf8(leaf.clone()),
            Self::BinaryView(leaf) => Self::BinaryView(leaf.clone()),
            Self::Utf8View(leaf) => Self::Utf8View(leaf.clone()),
            Self::Dict(leaf) => Self::Dict(leaf.clone()),
            _ => return None,
        })
    }

    fn push_owned_children(self, stack: &mut Vec<IrColumn>) {
        match self {
            Self::List { child, .. }
            | Self::LargeList { child, .. }
            | Self::ListView { child, .. }
            | Self::LargeListView { child, .. }
            | Self::FixedSizeList { child, .. } => stack.push(*child),
            Self::Struct(children) => stack.extend(children),
            Self::Dict(leaf) => {
                let (_, shared, _, _, _) = leaf.into_parts();
                if let Some(values) = shared.try_unwrap_values() {
                    stack.push(values);
                }
            }
            _ => {}
        }
    }
}

impl Clone for IrData {
    #[inline]
    fn clone(&self) -> Self {
        if let Some(leaf) = self.clone_leaf() {
            return leaf;
        }
        clone_nested_data(self)
    }
}

impl Drop for IrColumn {
    #[inline]
    fn drop(&mut self) {
        if self.data.is_container() || matches!(self.data, IrData::Dict(_)) {
            drop_nested_data(mem::take(&mut self.data));
        }
    }
}

#[cold]
#[inline(never)]
fn drop_nested_data(root: IrData) {
    let mut stack = Vec::new();
    root.push_owned_children(&mut stack);
    while let Some(mut col) = stack.pop() {
        mem::take(&mut col.data).push_owned_children(&mut stack);
    }
}

#[inline(never)]
fn clone_nested_column(root: &IrColumn) -> IrColumn {
    IrColumn {
        data: clone_nested_data(&root.data),
        offset: root.offset,
        len: root.len,
        validity: root.validity.clone(),
    }
}

#[inline(never)]
fn clone_nested_data(root: &IrData) -> IrData {
    enum WrapKind {
        List(Offsets<i32>),
        LargeList(Offsets<i64>),
        ListView(ListViewRanges<i32>),
        LargeListView(ListViewRanges<i64>),
        FixedSizeList(u32),
    }
    enum Step<'a> {
        Enter(&'a IrData),
        WrapColumn(&'a IrColumn),
        Wrap(WrapKind),
        Struct(usize),
    }
    fn push_child<'a>(stack: &mut Vec<Step<'a>>, child: &'a IrColumn) {
        stack.push(Step::WrapColumn(child));
        stack.push(Step::Enter(&child.data));
    }

    let mut stack = vec![Step::Enter(root)];
    let mut nodes = Vec::new();
    let mut cols = Vec::new();

    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(data) => {
                if let Some(leaf) = data.clone_leaf() {
                    nodes.push(leaf);
                    continue;
                }
                match data {
                    IrData::List { .. }
                    | IrData::LargeList { .. }
                    | IrData::ListView { .. }
                    | IrData::LargeListView { .. }
                    | IrData::FixedSizeList { .. } => {
                        let (kind, child) = match data {
                            IrData::List { offsets, child } => {
                                (WrapKind::List(offsets.clone()), child)
                            }
                            IrData::LargeList { offsets, child } => {
                                (WrapKind::LargeList(offsets.clone()), child)
                            }
                            IrData::ListView { ranges, child } => {
                                (WrapKind::ListView(ranges.clone()), child)
                            }
                            IrData::LargeListView { ranges, child } => {
                                (WrapKind::LargeListView(ranges.clone()), child)
                            }
                            IrData::FixedSizeList { size, child } => {
                                (WrapKind::FixedSizeList(*size), child)
                            }
                            _ => unreachable!("matched single-child container above"),
                        };
                        stack.push(Step::Wrap(kind));
                        push_child(&mut stack, child);
                    }
                    IrData::Struct(children) => {
                        stack.push(Step::Struct(children.len()));
                        for child in children.iter().rev() {
                            push_child(&mut stack, child);
                        }
                    }
                    _ => unreachable!("leaf variants handled above"),
                }
            }
            Step::WrapColumn(child) => {
                let data = nodes.pop().expect("child data built");
                cols.push(IrColumn {
                    data,
                    offset: child.offset,
                    len: child.len,
                    validity: child.validity.clone(),
                });
            }
            Step::Wrap(kind) => {
                let child = Box::new(cols.pop().expect("container child built"));
                nodes.push(match kind {
                    WrapKind::List(offsets) => IrData::List { offsets, child },
                    WrapKind::LargeList(offsets) => IrData::LargeList { offsets, child },
                    WrapKind::ListView(ranges) => IrData::ListView { ranges, child },
                    WrapKind::LargeListView(ranges) => IrData::LargeListView { ranges, child },
                    WrapKind::FixedSizeList(size) => IrData::FixedSizeList { size, child },
                });
            }
            Step::Struct(count) => {
                let start = cols.len() - count;
                let children = cols.split_off(start);
                nodes.push(IrData::Struct(children));
            }
        }
    }

    nodes.pop().expect("root data built")
}

/// An owned column tree paired with a logical row window and optional
/// validity bitmap.
pub struct IrColumn {
    data: IrData,
    offset: usize,
    len: usize,
    validity: Option<Validity>,
}

impl fmt::Debug for IrColumn {
    #[inline(never)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrColumn")
            .field("data", &self.data)
            .field("offset", &self.offset)
            .field("len", &self.len)
            .field("validity", &self.validity())
            .finish()
    }
}

impl Clone for IrColumn {
    #[inline]
    fn clone(&self) -> Self {
        if let Some(leaf) = self.data.clone_leaf() {
            return Self {
                data: leaf,
                offset: self.offset,
                len: self.len,
                validity: self.validity.clone(),
            };
        }
        clone_nested_column(self)
    }
}

fn check_end(what: &'static str, offset: usize, len: usize, available: usize) -> Result<usize> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| IrError::row_range(what, offset, len, available))?;
    if end > available {
        return Err(IrError::row_range(what, offset, len, available));
    }
    Ok(end)
}

fn check_validity_len(len: usize, validity: Option<&Validity>) -> Result<()> {
    if let Some(v) = validity
        && v.len() != len
    {
        return Err(IrError::length_mismatch("column validity", len, v.len()));
    }
    Ok(())
}

fn check_scaled_end(
    what: &'static str,
    offset: usize,
    len: usize,
    factor: u32,
    available: usize,
) -> Result<()> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| IrError::row_range(what, offset, len, available))?;
    let factor =
        usize::try_from(factor).map_err(|_| IrError::row_range(what, offset, len, available))?;
    let required = end
        .checked_mul(factor)
        .ok_or_else(|| IrError::row_range(what, offset, len, available))?;
    if required > available {
        return Err(IrError::row_range(what, offset, len, available));
    }
    Ok(())
}

const MAX_FIXED_ALIGN_LOG2: u8 = 6;

fn check_fixed_layout(
    width: u32,
    align_log2: u8,
    values: &RawBuf,
    offset: usize,
    len: usize,
) -> Result<()> {
    if align_log2 > MAX_FIXED_ALIGN_LOG2 {
        return Err(IrError::invalid("fixed column alignment exceeds maximum"));
    }
    let align = 1usize << align_log2;
    let width_usize = usize::try_from(width)
        .map_err(|_| IrError::row_range("fixed column", offset, len, values.len()))?;
    if width_usize == 0 {
        if align_log2 != 0 {
            return Err(IrError::invalid(
                "zero-width fixed column must be byte-aligned",
            ));
        }
    } else if !width_usize.is_multiple_of(align) {
        return Err(IrError::invalid(
            "fixed column width is not a multiple of alignment",
        ));
    }
    let bytes = values.as_bytes();
    if !bytes.is_empty() && !(bytes.as_ptr() as usize).is_multiple_of(align) {
        return Err(IrError::invalid("misaligned fixed column buffer"));
    }
    if align_log2 > 0 && width_usize != 0 && !bytes.len().is_multiple_of(width_usize) {
        return Err(IrError::invalid("partial fixed column element in buffer"));
    }
    check_scaled_end("fixed column", offset, len, width, bytes.len())
}

impl IrColumn {
    /// Builds a column from `data`, logical window `offset..offset + len`,
    /// and optional `validity`.
    ///
    /// Self-windowed variants (variable-width binary/UTF-8, views, lists, list
    /// views, and dictionaries) are narrowed in place so the returned column
    /// always reports `offset() == 0`. For [`IrData::Null`] and [`IrData::Dict`],
    /// `validity` must be `None` (dictionary validity lives inside [`Dictionary`]).
    ///
    /// # Errors
    ///
    /// Returns an error if the row window overflows or exceeds backing buffer
    /// or child lengths, if `validity` has a mismatched length, or if
    /// `validity` is supplied for [`IrData::Null`] or [`IrData::Dict`].
    pub fn try_new(
        data: IrData,
        offset: usize,
        len: usize,
        validity: Option<Validity>,
    ) -> Result<Self> {
        check_validity_len(len, validity.as_ref())?;
        let (data, offset) = match data {
            IrData::Fixed {
                width,
                align_log2,
                values,
            } => {
                check_fixed_layout(width, align_log2, &values, offset, len)?;
                (
                    IrData::Fixed {
                        width,
                        align_log2,
                        values,
                    },
                    offset,
                )
            }
            IrData::Null => {
                if validity.is_some() {
                    return Err(IrError::invalid("null column cannot carry validity"));
                }
                check_end("null column", offset, len, usize::MAX)?;
                (IrData::Null, offset)
            }
            IrData::Boolean(b) => {
                check_bit_range("boolean column", b.len(), offset, len)?;
                (IrData::Boolean(b), offset)
            }
            IrData::Binary(leaf) => (IrData::Binary(leaf.into_slice(offset, len)?), 0),
            IrData::LargeBinary(leaf) => (IrData::LargeBinary(leaf.into_slice(offset, len)?), 0),
            IrData::Utf8(leaf) => (IrData::Utf8(leaf.into_slice(offset, len)?), 0),
            IrData::LargeUtf8(leaf) => (IrData::LargeUtf8(leaf.into_slice(offset, len)?), 0),
            IrData::BinaryView(leaf) => (IrData::BinaryView(leaf.into_slice(offset, len)?), 0),
            IrData::Utf8View(leaf) => (IrData::Utf8View(leaf.into_slice(offset, len)?), 0),
            IrData::List { offsets, child } => {
                let offsets = offsets.into_slice(offset, len)?;
                let last = offsets.last_usize();
                if last > child.len() {
                    return Err(IrError::row_range("list child", 0, last, child.len()));
                }
                (IrData::List { offsets, child }, 0)
            }
            IrData::LargeList { offsets, child } => {
                let offsets = offsets.into_slice(offset, len)?;
                let last = offsets.last_usize();
                if last > child.len() {
                    return Err(IrError::row_range("large list child", 0, last, child.len()));
                }
                (IrData::LargeList { offsets, child }, 0)
            }
            IrData::ListView { ranges, child } => {
                let ranges = ranges.into_slice(offset, len)?;
                if ranges.child_len() > child.len() {
                    return Err(IrError::row_range(
                        "list view child",
                        0,
                        ranges.child_len(),
                        child.len(),
                    ));
                }
                (IrData::ListView { ranges, child }, 0)
            }
            IrData::LargeListView { ranges, child } => {
                let ranges = ranges.into_slice(offset, len)?;
                if ranges.child_len() > child.len() {
                    return Err(IrError::row_range(
                        "large list view child",
                        0,
                        ranges.child_len(),
                        child.len(),
                    ));
                }
                (IrData::LargeListView { ranges, child }, 0)
            }
            IrData::FixedSizeList { size, child } => {
                check_scaled_end("fixed-size list child", offset, len, size, child.len())?;
                (IrData::FixedSizeList { size, child }, offset)
            }
            IrData::Struct(children) => {
                let end = offset
                    .checked_add(len)
                    .ok_or_else(|| IrError::row_range("struct column", offset, len, usize::MAX))?;
                for child in &children {
                    if end > child.len() {
                        return Err(IrError::row_range("struct child", offset, len, child.len()));
                    }
                }
                (IrData::Struct(children), offset)
            }
            IrData::Dict(leaf) => {
                if validity.is_some() {
                    return Err(IrError::invalid(
                        "dictionary validity must be stored inside Dictionary",
                    ));
                }
                (IrData::Dict(leaf.into_slice(offset, len)?), 0)
            }
        };
        Ok(Self {
            data,
            offset,
            len,
            validity,
        })
    }

    /// Creates a `Null`-typed column of `len` rows with no buffers.
    #[inline]
    #[must_use]
    pub const fn from_null(len: usize) -> Self {
        Self {
            data: IrData::Null,
            offset: 0,
            len,
            validity: None,
        }
    }

    /// Creates a boolean column from a raw packed bitmap buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the bit window or `validity` length is out of range.
    #[inline]
    pub fn from_bool(
        bits: RawBuf,
        offset: usize,
        len: usize,
        validity: Option<Validity>,
    ) -> Result<Self> {
        Self::try_new(IrData::Boolean(IrBuf::from(bits)), offset, len, validity)
    }

    /// Creates a fixed-width leaf column whose [`IrData::Fixed`] layout matches
    /// `data_type`, validating buffer alignment, element stride, and window
    /// bounds without copying or promoting.
    ///
    /// # Errors
    ///
    /// Returns an error if `data_type` is not fixed-width, `raw` fails
    /// alignment/stride checks, or the window/validity bounds are invalid.
    pub fn from_fixed(
        data_type: &IrType,
        raw: RawBuf,
        offset: usize,
        len: usize,
        validity: Option<Validity>,
    ) -> Result<Self> {
        let (width, align_log2) = fixed_layout_of(data_type)
            .ok_or_else(|| IrError::invalid("expected fixed-width IR type"))?;
        Self::try_new(
            IrData::Fixed {
                width,
                align_log2,
                values: raw,
            },
            offset,
            len,
            validity,
        )
    }

    /// Creates a fixed-width leaf column from a typed [`IrBuf`].
    ///
    /// # Errors
    ///
    /// Returns an error if `data_type` is not fixed-width or does not match
    /// `T`'s alignment and element stride, or if bounds are invalid.
    #[inline]
    pub fn from_typed<T: Scalar>(
        data_type: &IrType,
        data: IrBuf<T>,
        offset: usize,
        len: usize,
        validity: Option<Validity>,
    ) -> Result<Self> {
        Self::from_fixed(data_type, data.into_raw(), offset, len, validity)
    }

    /// Creates a dictionary column from a [`Dictionary`] payload.
    #[inline]
    #[must_use]
    pub const fn from_dict(leaf: Dictionary) -> Self {
        let len = leaf.len();
        Self {
            data: IrData::Dict(leaf),
            offset: 0,
            len,
            validity: None,
        }
    }

    /// Creates a 32-bit binary column.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` has a different length than `leaf`.
    #[inline]
    pub fn from_binary(leaf: BinaryValues<i32>, validity: Option<Validity>) -> Result<Self> {
        let len = leaf.len();
        check_validity_len(len, validity.as_ref())?;
        Ok(Self {
            data: IrData::Binary(leaf),
            offset: 0,
            len,
            validity,
        })
    }

    /// Creates a 64-bit binary column.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` has a different length than `leaf`.
    #[inline]
    pub fn from_large_binary(leaf: BinaryValues<i64>, validity: Option<Validity>) -> Result<Self> {
        let len = leaf.len();
        check_validity_len(len, validity.as_ref())?;
        Ok(Self {
            data: IrData::LargeBinary(leaf),
            offset: 0,
            len,
            validity,
        })
    }

    /// Creates a 32-bit UTF-8 column.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` has a different length than `leaf`.
    #[inline]
    pub fn from_utf8(leaf: Utf8Values<i32>, validity: Option<Validity>) -> Result<Self> {
        let len = leaf.len();
        check_validity_len(len, validity.as_ref())?;
        Ok(Self {
            data: IrData::Utf8(leaf),
            offset: 0,
            len,
            validity,
        })
    }

    /// Creates a 64-bit UTF-8 column.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` has a different length than `leaf`.
    #[inline]
    pub fn from_large_utf8(leaf: Utf8Values<i64>, validity: Option<Validity>) -> Result<Self> {
        let len = leaf.len();
        check_validity_len(len, validity.as_ref())?;
        Ok(Self {
            data: IrData::LargeUtf8(leaf),
            offset: 0,
            len,
            validity,
        })
    }

    /// Creates a binary-view column.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` has a different length than `leaf`.
    #[inline]
    pub fn from_binary_view(leaf: BinaryViews, validity: Option<Validity>) -> Result<Self> {
        let len = leaf.len();
        check_validity_len(len, validity.as_ref())?;
        Ok(Self {
            data: IrData::BinaryView(leaf),
            offset: 0,
            len,
            validity,
        })
    }

    /// Creates a UTF-8-view column.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` has a different length than `leaf`.
    #[inline]
    pub fn from_utf8_view(leaf: Utf8Views, validity: Option<Validity>) -> Result<Self> {
        let len = leaf.len();
        check_validity_len(len, validity.as_ref())?;
        Ok(Self {
            data: IrData::Utf8View(leaf),
            offset: 0,
            len,
            validity,
        })
    }

    /// Creates a 32-bit offset list (or map) column.
    ///
    /// # Errors
    ///
    /// Returns an error if `offsets.last_usize() > child.len()` or `validity`
    /// length disagrees with `offsets.len()`.
    #[inline]
    pub fn from_list(
        offsets: Offsets<i32>,
        child: Self,
        validity: Option<Validity>,
    ) -> Result<Self> {
        let len = offsets.len();
        Self::try_new(
            IrData::List {
                offsets,
                child: Box::new(child),
            },
            0,
            len,
            validity,
        )
    }

    /// Creates a 64-bit offset list column.
    ///
    /// # Errors
    ///
    /// Returns an error if `offsets.last_usize() > child.len()` or `validity`
    /// length disagrees with `offsets.len()`.
    #[inline]
    pub fn from_large_list(
        offsets: Offsets<i64>,
        child: Self,
        validity: Option<Validity>,
    ) -> Result<Self> {
        let len = offsets.len();
        Self::try_new(
            IrData::LargeList {
                offsets,
                child: Box::new(child),
            },
            0,
            len,
            validity,
        )
    }

    /// Creates a 32-bit list-view column.
    ///
    /// # Errors
    ///
    /// Returns an error if `ranges.child_len() > child.len()` or `validity`
    /// length disagrees with `ranges.len()`.
    #[inline]
    pub fn from_list_view(
        ranges: ListViewRanges<i32>,
        child: Self,
        validity: Option<Validity>,
    ) -> Result<Self> {
        let len = ranges.len();
        Self::try_new(
            IrData::ListView {
                ranges,
                child: Box::new(child),
            },
            0,
            len,
            validity,
        )
    }

    /// Creates a 64-bit list-view column.
    ///
    /// # Errors
    ///
    /// Returns an error if `ranges.child_len() > child.len()` or `validity`
    /// length disagrees with `ranges.len()`.
    #[inline]
    pub fn from_large_list_view(
        ranges: ListViewRanges<i64>,
        child: Self,
        validity: Option<Validity>,
    ) -> Result<Self> {
        let len = ranges.len();
        Self::try_new(
            IrData::LargeListView {
                ranges,
                child: Box::new(child),
            },
            0,
            len,
            validity,
        )
    }

    /// Creates a fixed-size list column.
    ///
    /// # Errors
    ///
    /// Returns an error if `(offset + len) * size > child.len()` or `validity`
    /// length disagrees with `len`.
    #[inline]
    pub fn from_fixed_list(
        size: u32,
        child: Self,
        offset: usize,
        len: usize,
        validity: Option<Validity>,
    ) -> Result<Self> {
        Self::try_new(
            IrData::FixedSizeList {
                size,
                child: Box::new(child),
            },
            offset,
            len,
            validity,
        )
    }

    /// Creates a struct column.
    ///
    /// # Errors
    ///
    /// Returns an error if any child is shorter than `offset + len` or
    /// `validity` length disagrees with `len`.
    #[inline]
    pub fn from_struct(
        children: Vec<Self>,
        offset: usize,
        len: usize,
        validity: Option<Validity>,
    ) -> Result<Self> {
        Self::try_new(IrData::Struct(children), offset, len, validity)
    }

    /// Borrows the underlying [`IrData`].
    #[inline]
    #[must_use]
    pub const fn data(&self) -> &IrData {
        &self.data
    }

    /// Borrows this column's active row window `offset..offset + len` as `&[T]`
    /// when its payload is [`IrData::Fixed`] matching `T`'s physical layout.
    ///
    /// Checks physical layout `(size_of::<T>(), align_of::<T>())` only; callers
    /// distinguishing nominal types that share a representation must match the
    /// column's [`IrType`] separately.
    #[inline]
    #[must_use]
    pub fn as_scalar_slice<T: Scalar>(&self) -> Option<&[T]> {
        self.data
            .as_scalar_slice::<T>()?
            .get(self.offset..self.offset.checked_add(self.len)?)
    }

    /// Borrows `(element_width, window_bytes)` covering this column's active
    /// row window when its payload is [`IrData::Fixed`].
    #[inline]
    #[must_use]
    pub fn as_fixed_bytes(&self) -> Option<(usize, &[u8])> {
        let (width, bytes) = self.data.as_fixed_bytes()?;
        let start = self.offset.checked_mul(width)?;
        let end = self.offset.checked_add(self.len)?.checked_mul(width)?;
        Some((width, bytes.get(start..end)?))
    }

    /// Starting element offset for non-self-windowed variants (`0` for
    /// variable-width binary/UTF-8, views, lists, list views, and dicts).
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Number of logical rows in this column.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this column has zero logical rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Optional validity bitmap covering `0..self.len()`.
    #[inline]
    #[must_use]
    pub const fn validity(&self) -> Option<&Validity> {
        match &self.data {
            IrData::Dict(leaf) => leaf.validity(),
            _ => self.validity.as_ref(),
        }
    }

    /// Borrows the optional validity window as a [`Mask`].
    #[inline]
    #[must_use]
    pub fn mask(&self) -> Option<Mask<'_>> {
        self.validity().map(Validity::mask)
    }

    /// Whether row `index` is valid (always `false` past the end or for `Null`).
    #[inline]
    #[must_use]
    pub fn is_valid(&self, index: usize) -> bool {
        if index >= self.len || matches!(self.data, IrData::Null) {
            return false;
        }
        self.validity().is_none_or(|v| v.is_valid(index))
    }

    /// Exact number of null rows in this column (not inspecting child or
    /// dictionary value nulls).
    #[inline]
    #[must_use]
    pub fn null_count(&self) -> usize {
        if matches!(self.data, IrData::Null) {
            return self.len;
        }
        self.validity().map_or(0, Validity::null_count)
    }

    /// Visits every backing [`RawBuf`] owned or referenced by this column tree
    /// (including validity bitmaps, dictionary keys and value tables, and
    /// nested children) without deduplicating shared allocations.
    pub fn visit_buffers(&self, f: &mut impl FnMut(&RawBuf)) {
        let mut stack = Vec::new();
        let mut col = self;
        loop {
            match col.data() {
                IrData::Null => {}
                IrData::Boolean(bits) => f(bits.as_raw()),
                IrData::Fixed { values, .. } => f(values),
                IrData::Binary(leaf) => {
                    f(leaf.offsets().buffer().as_raw());
                    f(leaf.values());
                }
                IrData::LargeBinary(leaf) => {
                    f(leaf.offsets().buffer().as_raw());
                    f(leaf.values());
                }
                IrData::Utf8(leaf) => {
                    f(leaf.offsets().buffer().as_raw());
                    f(leaf.values());
                }
                IrData::LargeUtf8(leaf) => {
                    f(leaf.offsets().buffer().as_raw());
                    f(leaf.values());
                }
                IrData::BinaryView(leaf) => {
                    f(leaf.views_buffer().as_raw());
                    for buf in leaf.buffers() {
                        f(buf);
                    }
                }
                IrData::Utf8View(leaf) => {
                    f(leaf.views_buffer().as_raw());
                    for buf in leaf.buffers() {
                        f(buf);
                    }
                }
                IrData::Dict(dict) => {
                    f(dict.keys().as_raw());
                    stack.push(dict.values().values());
                }
                IrData::Struct(children) => {
                    stack.extend(children.iter().rev());
                }
                IrData::List { offsets, child } => {
                    f(offsets.buffer().as_raw());
                    stack.push(child);
                }
                IrData::LargeList { offsets, child } => {
                    f(offsets.buffer().as_raw());
                    stack.push(child);
                }
                IrData::ListView { ranges, child } => {
                    f(ranges.offsets_buffer().as_raw());
                    f(ranges.sizes_buffer().as_raw());
                    stack.push(child);
                }
                IrData::LargeListView { ranges, child } => {
                    f(ranges.offsets_buffer().as_raw());
                    f(ranges.sizes_buffer().as_raw());
                    stack.push(child);
                }
                IrData::FixedSizeList { child, .. } => {
                    stack.push(child);
                }
            }
            if let Some(validity) = col.validity() {
                f(validity.bits());
            }
            let Some(next) = stack.pop() else {
                break;
            };
            col = next;
        }
    }

    /// Consumes a top-level leaf column and passes each reclaimable backing
    /// buffer together with its role offset (`0`: primary values, offsets, or
    /// views; `1`: byte payload; `2`: validity bitmap, including dictionary
    /// validity; `3`: variadic byte-view slab) to `f`.
    ///
    /// For byte-view columns, iteration over variadic slabs stops once `f`
    /// returns `true`. Dictionary key buffers, shared dictionary value tables,
    /// and `DayTime` / `MonthDayNano` interval buffers (decoded via differently
    /// aligned integer buffers) are skipped, and nested containers (or a
    /// uniquely owned final dictionary table) are dropped iteratively.
    pub fn drain_buffers(self, f: &mut impl FnMut(usize, RawBuf) -> bool) {
        fn drain_offsets<O: Offset + Scalar>(
            leaf: BinaryValues<O>,
            f: &mut impl FnMut(usize, RawBuf) -> bool,
        ) {
            let (offs, vals) = leaf.into_parts();
            let (buf, _, _) = offs.into_parts();
            f(0, buf.into_raw());
            f(1, vals);
        }
        fn drain_views(leaf: BinaryViews, f: &mut impl FnMut(usize, RawBuf) -> bool) {
            let (views, slabs, _, _) = leaf.into_parts();
            f(0, views.into_raw());
            for slab in slabs {
                if f(3, slab) {
                    break;
                }
            }
        }
        let (data, _, _, mut validity) = self.into_parts();
        match data {
            IrData::Fixed {
                width,
                align_log2,
                values,
            } => {
                let is_subaligned_interval = (width == size_of::<DayTime>() as u32
                    && align_log2 == align_log2_of::<DayTime>()
                    && align_log2 != align_log2_of::<i64>())
                    || (width == size_of::<MonthDayNano>() as u32
                        && align_log2 == align_log2_of::<MonthDayNano>()
                        && align_log2 != align_log2_of::<i128>());
                if !is_subaligned_interval {
                    f(0, values);
                }
            }
            IrData::Null => {}
            IrData::Boolean(bits) => {
                f(0, bits.into_raw());
            }
            IrData::Binary(leaf) => drain_offsets(leaf, f),
            IrData::LargeBinary(leaf) => drain_offsets(leaf, f),
            IrData::Utf8(leaf) => drain_offsets(leaf.into_binary(), f),
            IrData::LargeUtf8(leaf) => drain_offsets(leaf.into_binary(), f),
            IrData::BinaryView(leaf) => drain_views(leaf, f),
            IrData::Utf8View(leaf) => drain_views(leaf.into_binary(), f),
            IrData::Dict(leaf) => {
                let (_, dict, _, _, dict_validity) = leaf.into_parts();
                validity = dict_validity;
                drop(dict);
            }
            container => drop_nested_data(container),
        }
        if let Some(v) = validity {
            let (bits, _, _, _) = v.into_parts();
            f(2, bits);
        }
    }

    /// Moves out `(data, offset, len, validity)` without copying or promoting.
    ///
    /// For [`IrData::Dict`], validity stays inside the returned
    /// [`Dictionary`] and the tuple's fourth element is `None`.
    #[inline]
    #[must_use]
    pub fn into_parts(mut self) -> (IrData, usize, usize, Option<Validity>) {
        let data = mem::take(&mut self.data);
        let offset = self.offset;
        let len = self.len;
        let validity = self.validity.take();
        (data, offset, len, validity)
    }

    /// Narrows the column window by value in O(1) without promoting unshared
    /// buffers or popcounting strict validity slices.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `[start, start + len)`
    /// exceeds `self.len()`.
    pub fn into_slice(mut self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("column slice", start, len, self.len));
        }
        if start == 0 && len == self.len {
            return Ok(self);
        }
        self.validity = match self.validity.take() {
            Some(v) => v.into_slice_lazy(start, len)?,
            None => None,
        };
        let data = mem::take(&mut self.data);
        let (data, offset) = match data {
            IrData::Binary(leaf) => (IrData::Binary(leaf.into_slice(start, len)?), 0),
            IrData::LargeBinary(leaf) => (IrData::LargeBinary(leaf.into_slice(start, len)?), 0),
            IrData::Utf8(leaf) => (IrData::Utf8(leaf.into_slice(start, len)?), 0),
            IrData::LargeUtf8(leaf) => (IrData::LargeUtf8(leaf.into_slice(start, len)?), 0),
            IrData::BinaryView(leaf) => (IrData::BinaryView(leaf.into_slice(start, len)?), 0),
            IrData::Utf8View(leaf) => (IrData::Utf8View(leaf.into_slice(start, len)?), 0),
            IrData::List { offsets, child } => (
                IrData::List {
                    offsets: offsets.into_slice(start, len)?,
                    child,
                },
                0,
            ),
            IrData::LargeList { offsets, child } => (
                IrData::LargeList {
                    offsets: offsets.into_slice(start, len)?,
                    child,
                },
                0,
            ),
            IrData::ListView { ranges, child } => (
                IrData::ListView {
                    ranges: ranges.into_slice(start, len)?,
                    child,
                },
                0,
            ),
            IrData::LargeListView { ranges, child } => (
                IrData::LargeListView {
                    ranges: ranges.into_slice(start, len)?,
                    child,
                },
                0,
            ),
            IrData::Dict(leaf) => (IrData::Dict(leaf.into_slice(start, len)?), 0),
            other => (other, self.offset + start),
        };
        self.data = data;
        self.offset = offset;
        self.len = len;
        Ok(self)
    }

    /// Clones and narrows the column window without copying payloads or
    /// popcounting strict validity slices (O(1) in row count; clones the
    /// container tree spine for nested columns).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `[start, start + len)`
    /// exceeds `self.len()`.
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("column slice", start, len, self.len));
        }
        self.clone().into_slice(start, len)
    }

    /// Splits the column into `[0, mid)` and `[mid, self.len())` without
    /// copying payloads (O(1) in row count; clones the container tree spine
    /// for nested columns).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `mid > self.len()`.
    pub fn split_at(self, mid: usize) -> Result<(Self, Self)> {
        if mid > self.len {
            return Err(IrError::row_range("column split", mid, 0, self.len));
        }
        let tail = self.slice(mid, self.len - mid)?;
        let head = self.into_slice(0, mid)?;
        Ok((head, tail))
    }

    /// Intersects this column's validity monotonically with `mask` (ignoring any
    /// cached count on `mask`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::LengthMismatch`] if `mask.len() != self.len()`.
    /// For [`IrData::Null`], the column stays `Null` without attaching a bitmap.
    pub fn and_mask(mut self, mask: Mask<'_>) -> Result<Self> {
        if mask.len() != self.len {
            return Err(IrError::length_mismatch(
                "column validity",
                self.len,
                mask.len(),
            ));
        }
        if matches!(self.data, IrData::Null) {
            return Ok(self);
        }
        if matches!(self.data, IrData::Dict(_)) {
            let IrData::Dict(leaf) = mem::take(&mut self.data) else {
                unreachable!()
            };
            self.data = IrData::Dict(leaf.and_mask(mask)?);
            return Ok(self);
        }
        self.validity = Validity::and_mask_opt(self.validity.take(), mask)?;
        Ok(self)
    }

    /// Intersects this column's validity with an owned [`Validity`],
    /// taking ownership without copying when the column currently has no root
    /// null bitmap.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::LengthMismatch`] if `other.len() != self.len()`.
    /// For [`IrData::Null`], the column stays `Null` without attaching a bitmap.
    pub fn and_validity(mut self, other: Validity) -> Result<Self> {
        if other.len() != self.len {
            return Err(IrError::length_mismatch(
                "column validity",
                self.len,
                other.len(),
            ));
        }
        if matches!(self.data, IrData::Null) {
            return Ok(self);
        }
        if matches!(self.data, IrData::Dict(_)) {
            let IrData::Dict(leaf) = mem::take(&mut self.data) else {
                unreachable!()
            };
            self.data = IrData::Dict(leaf.and_validity(&other)?);
            return Ok(self);
        }
        self.validity = match self.validity.take() {
            Some(existing) => existing.and(&other)?,
            None => other.into_normalized(),
        };
        Ok(self)
    }

    /// Iteratively validates that this column tree matches `field` (storage
    /// variants, fixed widths, child counts, map entries struct shape,
    /// nullability, and [`MAX_TYPE_DEPTH`]).
    ///
    /// For dictionary columns, nullability constrains key-level validity rather
    /// than scanning whether active keys point at null dictionary entries.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] when any node violates `field`
    /// or exceeds [`MAX_TYPE_DEPTH`].
    pub fn validate_field(&self, field: &IrField) -> Result<()> {
        validate_tree(
            ColRef::Ref(self),
            field.data_type(),
            field.is_nullable(),
            MAX_TYPE_DEPTH,
        )
    }

    /// Iteratively validates that this standalone column tree matches
    /// `data_type`, treating the root as nullable (including [`IrType::Null`])
    /// while still enforcing child field nullability and [`MAX_TYPE_DEPTH`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] when any node violates
    /// `data_type` or exceeds [`MAX_TYPE_DEPTH`].
    pub fn validate_type(&self, data_type: &IrType) -> Result<()> {
        validate_tree(ColRef::Ref(self), data_type, true, MAX_TYPE_DEPTH)
    }

    /// Iteratively validates against `field` and strips any lazily sliced
    /// all-valid `Validity` bitmap on non-nullable owned nodes.
    pub(crate) fn validate_and_normalize_field(&mut self, field: &IrField) -> Result<()> {
        validate_tree(
            ColRef::Mut(self),
            field.data_type(),
            field.is_nullable(),
            MAX_TYPE_DEPTH,
        )
    }
}

#[inline]
fn next_depth(remaining: usize) -> Result<usize> {
    remaining
        .checked_sub(1)
        .ok_or_else(|| IrError::invalid("schema type exceeds maximum nesting depth"))
}

#[inline]
fn leaf_matches(data_type: &IrType, data: &IrData) -> bool {
    if let Some((expected_width, expected_align)) = fixed_layout_of(data_type) {
        return matches!(
            data,
            IrData::Fixed {
                width,
                align_log2,
                ..
            } if *width == expected_width && *align_log2 == expected_align
        );
    }
    matches!(
        (data_type, data),
        (IrType::Null, IrData::Null)
            | (IrType::Boolean, IrData::Boolean(_))
            | (IrType::Binary, IrData::Binary(_))
            | (IrType::LargeBinary, IrData::LargeBinary(_))
            | (IrType::Utf8, IrData::Utf8(_))
            | (IrType::LargeUtf8, IrData::LargeUtf8(_))
            | (IrType::BinaryView, IrData::BinaryView(_))
            | (IrType::Utf8View, IrData::Utf8View(_))
    )
}

#[cold]
#[inline(never)]
fn storage_mismatch() -> IrError {
    IrError::invalid("column storage does not match schema type")
}

#[cold]
#[inline(never)]
fn unexpected_nulls() -> IrError {
    IrError::invalid("non-nullable column contains null validity bitmap")
}

enum ColRef<'a> {
    Ref(&'a IrColumn),
    Mut(&'a mut IrColumn),
}

impl ColRef<'_> {
    fn data(&self) -> &IrData {
        match self {
            Self::Ref(col) => &col.data,
            Self::Mut(col) => &col.data,
        }
    }

    fn check_non_null(&mut self) -> Result<()> {
        match self {
            Self::Ref(col) => {
                if col.null_count() > 0 {
                    return Err(unexpected_nulls());
                }
                Ok(())
            }
            Self::Mut(col) => match &mut col.data {
                IrData::Null if col.len > 0 => Err(unexpected_nulls()),
                IrData::Dict(leaf) => {
                    if leaf.ensure_no_nulls() {
                        Ok(())
                    } else {
                        Err(unexpected_nulls())
                    }
                }
                _ => {
                    col.validity = col.validity.take().and_then(Validity::into_normalized);
                    if col.validity.is_some() {
                        Err(unexpected_nulls())
                    } else {
                        Ok(())
                    }
                }
            },
        }
    }
    fn into_map_entries(mut self) -> Result<(Self, Self)> {
        self.check_non_null()?;
        match self {
            Self::Ref(col) => {
                let IrData::Struct(entries) = &col.data else {
                    return Err(storage_mismatch());
                };
                let [key, val] = entries.as_slice() else {
                    return Err(storage_mismatch());
                };
                Ok((Self::Ref(key), Self::Ref(val)))
            }
            Self::Mut(col) => {
                let IrData::Struct(entries) = &mut col.data else {
                    return Err(storage_mismatch());
                };
                let [key, val] = entries.as_mut_slice() else {
                    return Err(storage_mismatch());
                };
                Ok((Self::Mut(key), Self::Mut(val)))
            }
        }
    }
}

fn validate_tree<'a>(
    mut root: ColRef<'a>,
    root_type: &'a IrType,
    root_nullable: bool,
    max_depth: usize,
) -> Result<()> {
    fn visit<'a>(
        mut col: ColRef<'a>,
        ty: &'a IrType,
        nullable: bool,
        depth: usize,
        stack: &mut Vec<(ColRef<'a>, &'a IrType, usize)>,
    ) -> Result<()> {
        let remaining = next_depth(depth)?;
        if !nullable {
            col.check_non_null()?;
        }
        if !leaf_matches(ty, col.data()) {
            stack.push((col, ty, remaining));
        }
        Ok(())
    }
    macro_rules! step_children {
        ($data:expr, $ty:expr, $remaining:expr, $wrap:path, $iter:ident, $stack:expr) => {
            match ($ty, $data) {
                (IrType::List(field), IrData::List { child, .. })
                | (IrType::LargeList(field), IrData::LargeList { child, .. })
                | (IrType::ListView(field), IrData::ListView { child, .. })
                | (IrType::LargeListView(field), IrData::LargeListView { child, .. }) => {
                    visit(
                        $wrap(child),
                        field.data_type(),
                        field.is_nullable(),
                        $remaining,
                        $stack,
                    )?;
                }
                (IrType::FixedSizeList(field, expected), IrData::FixedSizeList { size, child }) => {
                    if *expected != *size {
                        return Err(storage_mismatch());
                    }
                    visit(
                        $wrap(child),
                        field.data_type(),
                        field.is_nullable(),
                        $remaining,
                        $stack,
                    )?;
                }
                (IrType::Struct(fields), IrData::Struct(children)) => {
                    if fields.len() != children.len() {
                        return Err(storage_mismatch());
                    }
                    for (child, field) in children.$iter().zip(fields.iter()) {
                        visit(
                            $wrap(child),
                            field.data_type(),
                            field.is_nullable(),
                            $remaining,
                            $stack,
                        )?;
                    }
                }
                (IrType::Map(map), IrData::List { child, .. }) => {
                    let entries_depth = next_depth($remaining)?;
                    let (key_col, val_col) = $wrap(child).into_map_entries()?;
                    visit(
                        key_col,
                        map.key.data_type(),
                        map.key.is_nullable(),
                        entries_depth,
                        $stack,
                    )?;
                    visit(
                        val_col,
                        map.value.data_type(),
                        map.value.is_nullable(),
                        entries_depth,
                        $stack,
                    )?;
                }
                (IrType::Dict { key, value, .. }, IrData::Dict(leaf)) => {
                    if leaf.key_type() != *key {
                        return Err(storage_mismatch());
                    }
                    visit(
                        ColRef::Ref(leaf.values().values()),
                        value,
                        true,
                        $remaining,
                        $stack,
                    )?;
                }
                _ => return Err(storage_mismatch()),
            }
        };
    }

    // Fast path avoids heap allocation for non-nested leaves.
    let remaining = next_depth(max_depth)?;
    if !root_nullable {
        root.check_non_null()?;
    }
    if leaf_matches(root_type, root.data()) {
        return Ok(());
    }
    let mut stack = vec![(root, root_type, remaining)];
    while let Some((col, ty, remaining)) = stack.pop() {
        match col {
            ColRef::Ref(col) => {
                step_children!(&col.data, ty, remaining, ColRef::Ref, iter, &mut stack);
            }
            ColRef::Mut(col) => {
                step_children!(
                    &mut col.data,
                    ty,
                    remaining,
                    ColRef::Mut,
                    iter_mut,
                    &mut stack
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::DictKey;
    use crate::values::SharedDict;

    #[test]
    fn scalar_bytes_borrow_only_the_slice_window() {
        let values = [1_u32, 2, 3];
        let bytes = Scalar::as_bytes(&values[1..2]);
        assert_eq!(bytes, 2_u32.to_ne_bytes());
    }

    #[test]
    fn owned_column_slice_keeps_allocations_and_normalizes_leaves() {
        let data = vec![10_i32, 20, 30, 40];
        let ptr = data.as_ptr();
        let validity = Validity::try_new(RawBuf::from_vec(vec![0b0101_u8]), 0, 4).unwrap();
        let col =
            IrColumn::try_new(IrData::from_scalar(IrBuf::from_vec(data)), 0, 4, validity).unwrap();
        let sliced = col.into_slice(1, 2).unwrap();
        assert_eq!(sliced.offset(), 1);
        assert_eq!(sliced.len(), 2);
        let full = sliced
            .data()
            .as_scalar_slice::<i32>()
            .expect("expected i32");
        assert_eq!(full.as_ptr(), ptr);
        assert_eq!(sliced.as_scalar_slice::<i32>(), Some(&[20, 30][..]));
        assert!(!sliced.is_valid(0));
        assert!(sliced.is_valid(1));

        let offsets = Offsets::try_new(IrBuf::from_vec(vec![0_i32, 1, 3, 6]), 0, 3).unwrap();
        let leaf = Utf8Values::try_new(offsets, RawBuf::from_vec(b"abcdef".to_vec())).unwrap();
        let str_col = IrColumn::from_utf8(leaf, None)
            .unwrap()
            .into_slice(1, 2)
            .unwrap();
        assert_eq!(str_col.offset(), 0);
        assert_eq!(str_col.len(), 2);
        let IrData::Utf8(sliced_leaf) = str_col.data() else {
            panic!("expected Utf8");
        };
        assert_eq!(sliced_leaf.offsets().as_slice(), &[1, 3, 6]);
    }

    #[test]
    fn dict_column_keeps_validity_inside_leaf() {
        let values = SharedDict::new(
            IrColumn::try_new(IrData::from_scalar(IrBuf::from_vec(vec![7, 8])), 0, 2, None)
                .unwrap(),
        );
        let validity = Validity::try_new(RawBuf::from_vec(vec![0b01_u8]), 0, 2).unwrap();
        let leaf = crate::values::Dictionary::try_new(
            crate::values::DictKeys::U8(IrBuf::from_vec(vec![1, 99])),
            values.clone(),
            0,
            2,
            validity,
        )
        .unwrap();
        let col = IrColumn::from_dict(leaf);
        assert_eq!(col.null_count(), 1);
        assert!(col.is_valid(0));
        assert!(!col.is_valid(1));
        let (data, _, _, outer) = col.into_parts();
        assert!(outer.is_none());
        let IrData::Dict(inner) = data else {
            panic!("expected Dict");
        };
        assert_eq!(inner.values().id(), values.id());
        assert!(
            IrField::new(
                "d",
                IrType::Dict {
                    key: DictKey::U8,
                    value: Box::new(IrType::Int32),
                    ordered: false,
                },
                true,
            )
            .is_nullable()
        );
    }

    #[test]
    fn rejects_external_validity_on_null_and_dict() {
        let v = Validity::try_new(RawBuf::from_vec(vec![0_u8]), 0, 1).unwrap();
        assert!(IrColumn::try_new(IrData::Null, 0, 1, v.clone()).is_err());

        let values = SharedDict::new(
            IrColumn::try_new(IrData::from_scalar(IrBuf::from_vec(vec![1])), 0, 1, None).unwrap(),
        );
        let leaf = Dictionary::try_new(
            crate::values::DictKeys::U8(IrBuf::from_vec(vec![0])),
            values,
            0,
            1,
            None,
        )
        .unwrap();
        assert!(IrColumn::try_new(IrData::Dict(leaf), 0, 1, v).is_err());
    }

    #[test]
    fn fixed_column_enforces_alignment_stride_and_zero_width() {
        let zero =
            IrColumn::from_fixed(&IrType::FixedSizeBinary(0), RawBuf::empty(), 3, 5, None).unwrap();
        assert_eq!(zero.as_fixed_bytes(), Some((0, &[][..])));
        assert!(
            IrColumn::try_new(
                IrData::Fixed {
                    width: 0,
                    align_log2: 1,
                    values: RawBuf::empty(),
                },
                0,
                0,
                None,
            )
            .is_err()
        );
        assert!(
            IrColumn::try_new(
                IrData::Fixed {
                    width: 64,
                    align_log2: 7,
                    values: RawBuf::empty(),
                },
                0,
                0,
                None,
            )
            .is_err()
        );
        assert!(
            IrColumn::try_new(
                IrData::Fixed {
                    width: 6,
                    align_log2: 2,
                    values: RawBuf::empty(),
                },
                0,
                0,
                None,
            )
            .is_err()
        );

        let unaligned_raw = RawBuf::from_vec(vec![0_u32; 2]).slice(1..5);
        let unaligned_data = IrData::Fixed {
            width: 4,
            align_log2: 2,
            values: unaligned_raw,
        };
        assert!(unaligned_data.as_scalar_slice::<i32>().is_none());
        assert!(IrColumn::try_new(unaligned_data, 0, 1, None).is_err());

        let partial_raw = RawBuf::from_vec(vec![0_u32; 2]).slice(0..6);
        let partial_data = IrData::Fixed {
            width: 4,
            align_log2: 2,
            values: partial_raw,
        };
        assert!(partial_data.as_scalar_slice::<i32>().is_none());
        assert!(IrColumn::try_new(partial_data, 0, 1, None).is_err());

        assert!(
            IrColumn::from_fixed(&IrType::Int64, RawBuf::empty(), usize::MAX, 1, None).is_err()
        );
        let empty_i64 = IrColumn::from_fixed(&IrType::Int64, RawBuf::empty(), 0, 0, None).unwrap();
        assert_eq!(empty_i64.as_scalar_slice::<i64>(), Some(&[][..]));

        let i32_data = IrData::from_scalar(IrBuf::from_vec(vec![10_i32, 20, 30]));
        assert_eq!(i32_data.as_scalar_slice::<i32>(), Some(&[10, 20, 30][..]));
        assert_eq!(
            i32_data.as_scalar_buf::<i32>().unwrap().as_slice(),
            &[10, 20, 30]
        );
        assert!(i32_data.as_scalar_slice::<i64>().is_none());
        assert!(i32_data.as_scalar_slice::<DayTime>().is_none());
    }
}
