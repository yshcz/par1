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
use crate::buffer::{BufPool, POOL_SLOTS_PER_COLUMN, RawBuf};
use crate::error::{IrError, Result};
use crate::mask::Mask;
use crate::offset::{ListViewRanges, Offsets};
use crate::schema::{IntervalUnit, IrField, IrType, MAX_TYPE_DEPTH, align_log2_of};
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
    /// Signed 8-bit integers.
    Int8(IrBuf<i8>),
    /// Signed 16-bit integers.
    Int16(IrBuf<i16>),
    /// Signed 32-bit integers, dates, 32-bit times, year-month intervals, and
    /// 32-bit decimals.
    Int32(IrBuf<i32>),
    /// Signed 64-bit integers, 64-bit dates, 64-bit times, timestamps,
    /// durations, and 64-bit decimals.
    Int64(IrBuf<i64>),
    /// Unsigned 8-bit integers.
    UInt8(IrBuf<u8>),
    /// Unsigned 16-bit integers and binary16 float bit patterns.
    UInt16(IrBuf<u16>),
    /// Unsigned 32-bit integers.
    UInt32(IrBuf<u32>),
    /// Unsigned 64-bit integers.
    UInt64(IrBuf<u64>),
    /// Single-precision floating-point values.
    Float32(IrBuf<f32>),
    /// Double-precision floating-point values.
    Float64(IrBuf<f64>),
    /// Signed 128-bit integers and 128-bit decimals.
    Int128(IrBuf<i128>),
    /// Signed 256-bit integers and 256-bit decimals.
    Int256(IrBuf<Int256>),
    /// Day-time calendar intervals.
    DayTime(IrBuf<DayTime>),
    /// Month-day-nanosecond calendar intervals.
    MonthDayNano(IrBuf<MonthDayNano>),
    /// Contiguous fixed-width opaque byte values (including 16-byte UUIDs).
    FixedSizeBinary {
        /// Element width in bytes.
        width: u32,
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

    /// Borrows the underlying raw buffer, element byte width, and `align_log2`
    /// for fixed-width scalar or fixed-size binary payloads.
    #[inline]
    #[must_use]
    pub fn as_fixed_raw(&self) -> Option<(&RawBuf, u32, u8)> {
        match self {
            Self::Int8(b) => Some((b.as_raw(), 1, align_log2_of::<i8>())),
            Self::UInt8(b) => Some((b.as_raw(), 1, align_log2_of::<u8>())),
            Self::Int16(b) => Some((b.as_raw(), 2, align_log2_of::<i16>())),
            Self::UInt16(b) => Some((b.as_raw(), 2, align_log2_of::<u16>())),
            Self::Int32(b) => Some((b.as_raw(), 4, align_log2_of::<i32>())),
            Self::UInt32(b) => Some((b.as_raw(), 4, align_log2_of::<u32>())),
            Self::Float32(b) => Some((b.as_raw(), 4, align_log2_of::<f32>())),
            Self::Int64(b) => Some((b.as_raw(), 8, align_log2_of::<i64>())),
            Self::UInt64(b) => Some((b.as_raw(), 8, align_log2_of::<u64>())),
            Self::Float64(b) => Some((b.as_raw(), 8, align_log2_of::<f64>())),
            Self::Int128(b) => Some((b.as_raw(), 16, align_log2_of::<i128>())),
            Self::Int256(b) => Some((b.as_raw(), 32, align_log2_of::<Int256>())),
            Self::DayTime(b) => Some((b.as_raw(), 8, align_log2_of::<DayTime>())),
            Self::MonthDayNano(b) => Some((b.as_raw(), 16, align_log2_of::<MonthDayNano>())),
            Self::FixedSizeBinary { width, values } => Some((values, *width, 0)),
            _ => None,
        }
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
            Self::Int8(b) => Ok((b.into_raw(), 1, align_log2_of::<i8>())),
            Self::UInt8(b) => Ok((b.into_raw(), 1, align_log2_of::<u8>())),
            Self::Int16(b) => Ok((b.into_raw(), 2, align_log2_of::<i16>())),
            Self::UInt16(b) => Ok((b.into_raw(), 2, align_log2_of::<u16>())),
            Self::Int32(b) => Ok((b.into_raw(), 4, align_log2_of::<i32>())),
            Self::UInt32(b) => Ok((b.into_raw(), 4, align_log2_of::<u32>())),
            Self::Float32(b) => Ok((b.into_raw(), 4, align_log2_of::<f32>())),
            Self::Int64(b) => Ok((b.into_raw(), 8, align_log2_of::<i64>())),
            Self::UInt64(b) => Ok((b.into_raw(), 8, align_log2_of::<u64>())),
            Self::Float64(b) => Ok((b.into_raw(), 8, align_log2_of::<f64>())),
            Self::Int128(b) => Ok((b.into_raw(), 16, align_log2_of::<i128>())),
            Self::Int256(b) => Ok((b.into_raw(), 32, align_log2_of::<Int256>())),
            Self::DayTime(b) => Ok((b.into_raw(), 8, align_log2_of::<DayTime>())),
            Self::MonthDayNano(b) => Ok((b.into_raw(), 16, align_log2_of::<MonthDayNano>())),
            Self::FixedSizeBinary { width, values } => Ok((values, width, 0)),
            other => Err(other),
        }
    }

    fn clone_leaf(&self) -> Option<Self> {
        Some(match self {
            Self::Null => Self::Null,
            Self::Boolean(b) => Self::Boolean(b.clone()),
            Self::Int8(b) => Self::Int8(b.clone()),
            Self::Int16(b) => Self::Int16(b.clone()),
            Self::Int32(b) => Self::Int32(b.clone()),
            Self::Int64(b) => Self::Int64(b.clone()),
            Self::UInt8(b) => Self::UInt8(b.clone()),
            Self::UInt16(b) => Self::UInt16(b.clone()),
            Self::UInt32(b) => Self::UInt32(b.clone()),
            Self::UInt64(b) => Self::UInt64(b.clone()),
            Self::Float32(b) => Self::Float32(b.clone()),
            Self::Float64(b) => Self::Float64(b.clone()),
            Self::Int128(b) => Self::Int128(b.clone()),
            Self::Int256(b) => Self::Int256(b.clone()),
            Self::DayTime(b) => Self::DayTime(b.clone()),
            Self::MonthDayNano(b) => Self::MonthDayNano(b.clone()),
            Self::FixedSizeBinary { width, values } => Self::FixedSizeBinary {
                width: *width,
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
    enum Step<'a> {
        Enter(&'a IrData),
        WrapColumn {
            offset: usize,
            len: usize,
            validity: Option<Validity>,
        },
        List(Offsets<i32>),
        LargeList(Offsets<i64>),
        ListView(ListViewRanges<i32>),
        LargeListView(ListViewRanges<i64>),
        FixedSizeList(u32),
        Struct(usize),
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
                    IrData::List { offsets, child } => {
                        stack.push(Step::List(offsets.clone()));
                        stack.push(Step::WrapColumn {
                            offset: child.offset,
                            len: child.len,
                            validity: child.validity.clone(),
                        });
                        stack.push(Step::Enter(&child.data));
                    }
                    IrData::LargeList { offsets, child } => {
                        stack.push(Step::LargeList(offsets.clone()));
                        stack.push(Step::WrapColumn {
                            offset: child.offset,
                            len: child.len,
                            validity: child.validity.clone(),
                        });
                        stack.push(Step::Enter(&child.data));
                    }
                    IrData::ListView { ranges, child } => {
                        stack.push(Step::ListView(ranges.clone()));
                        stack.push(Step::WrapColumn {
                            offset: child.offset,
                            len: child.len,
                            validity: child.validity.clone(),
                        });
                        stack.push(Step::Enter(&child.data));
                    }
                    IrData::LargeListView { ranges, child } => {
                        stack.push(Step::LargeListView(ranges.clone()));
                        stack.push(Step::WrapColumn {
                            offset: child.offset,
                            len: child.len,
                            validity: child.validity.clone(),
                        });
                        stack.push(Step::Enter(&child.data));
                    }
                    IrData::FixedSizeList { size, child } => {
                        stack.push(Step::FixedSizeList(*size));
                        stack.push(Step::WrapColumn {
                            offset: child.offset,
                            len: child.len,
                            validity: child.validity.clone(),
                        });
                        stack.push(Step::Enter(&child.data));
                    }
                    IrData::Struct(children) => {
                        stack.push(Step::Struct(children.len()));
                        for child in children.iter().rev() {
                            stack.push(Step::WrapColumn {
                                offset: child.offset,
                                len: child.len,
                                validity: child.validity.clone(),
                            });
                            stack.push(Step::Enter(&child.data));
                        }
                    }
                    _ => unreachable!("leaf variants handled above"),
                }
            }
            Step::WrapColumn {
                offset,
                len,
                validity,
            } => {
                let data = nodes.pop().expect("child data built");
                cols.push(IrColumn {
                    data,
                    offset,
                    len,
                    validity,
                });
            }
            Step::List(offsets) => {
                let child = Box::new(cols.pop().expect("list child built"));
                nodes.push(IrData::List { offsets, child });
            }
            Step::LargeList(offsets) => {
                let child = Box::new(cols.pop().expect("large list child built"));
                nodes.push(IrData::LargeList { offsets, child });
            }
            Step::ListView(ranges) => {
                let child = Box::new(cols.pop().expect("list view child built"));
                nodes.push(IrData::ListView { ranges, child });
            }
            Step::LargeListView(ranges) => {
                let child = Box::new(cols.pop().expect("large list view child built"));
                nodes.push(IrData::LargeListView { ranges, child });
            }
            Step::FixedSizeList(size) => {
                let child = Box::new(cols.pop().expect("fixed-size list child built"));
                nodes.push(IrData::FixedSizeList { size, child });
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
            IrData::Int8(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::Int8(b), offset)
            }
            IrData::Int16(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::Int16(b), offset)
            }
            IrData::Int32(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::Int32(b), offset)
            }
            IrData::Int64(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::Int64(b), offset)
            }
            IrData::UInt8(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::UInt8(b), offset)
            }
            IrData::UInt16(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::UInt16(b), offset)
            }
            IrData::UInt32(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::UInt32(b), offset)
            }
            IrData::UInt64(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::UInt64(b), offset)
            }
            IrData::Float32(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::Float32(b), offset)
            }
            IrData::Float64(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::Float64(b), offset)
            }
            IrData::Int128(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::Int128(b), offset)
            }
            IrData::Int256(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::Int256(b), offset)
            }
            IrData::DayTime(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::DayTime(b), offset)
            }
            IrData::MonthDayNano(b) => {
                check_end("column", offset, len, b.len())?;
                (IrData::MonthDayNano(b), offset)
            }
            IrData::FixedSizeBinary { width, values } => {
                check_scaled_end("fixed-size binary", offset, len, width, values.len())?;
                (IrData::FixedSizeBinary { width, values }, offset)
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

    /// Creates a fixed-width leaf column whose [`IrData`] variant
    /// matches `data_type`, validating buffer alignment and element stride
    /// without copying or promoting.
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
        let data = match data_type {
            IrType::Int8 => IrData::Int8(raw.try_into_typed()?),
            IrType::UInt8 => IrData::UInt8(raw.try_into_typed()?),
            IrType::Int16 => IrData::Int16(raw.try_into_typed()?),
            IrType::UInt16 | IrType::Float16 => IrData::UInt16(raw.try_into_typed()?),
            IrType::Int32
            | IrType::Date32
            | IrType::Time32(_)
            | IrType::Decimal32(_, _)
            | IrType::Interval(IntervalUnit::YearMonth) => IrData::Int32(raw.try_into_typed()?),
            IrType::UInt32 => IrData::UInt32(raw.try_into_typed()?),
            IrType::Float32 => IrData::Float32(raw.try_into_typed()?),
            IrType::Int64
            | IrType::Date64
            | IrType::Time64(_)
            | IrType::Timestamp(_, _)
            | IrType::Duration(_)
            | IrType::Decimal64(_, _) => IrData::Int64(raw.try_into_typed()?),
            IrType::UInt64 => IrData::UInt64(raw.try_into_typed()?),
            IrType::Float64 => IrData::Float64(raw.try_into_typed()?),
            IrType::Decimal128(_, _) => IrData::Int128(raw.try_into_typed()?),
            IrType::Decimal256(_, _) => IrData::Int256(raw.try_into_typed()?),
            IrType::Interval(IntervalUnit::DayTime) => IrData::DayTime(raw.try_into_typed()?),
            IrType::Interval(IntervalUnit::MonthDayNano) => {
                IrData::MonthDayNano(raw.try_into_typed()?)
            }
            IrType::Uuid => IrData::FixedSizeBinary {
                width: 16,
                values: raw,
            },
            IrType::FixedSizeBinary(width) => IrData::FixedSizeBinary {
                width: *width,
                values: raw,
            },
            _ => return Err(IrError::invalid("expected fixed-width IR type")),
        };
        Self::try_new(data, offset, len, validity)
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

    /// Returns uniquely owned payload and validity allocations of a leaf column
    /// (plus dictionary validity) to `pool` starting at `base_slot`.
    ///
    /// Dictionary key buffers and shared value tables, as well as `DayTime` and
    /// `MonthDayNano` interval buffers (decoded via differently aligned integer
    /// buffers), are skipped rather than parked unused in `pool`. Each
    /// byte-view column recycles at most one uniquely owned variadic slab, and
    /// nested containers (or a uniquely owned final dictionary table) are
    /// dropped iteratively.
    pub fn recycle_into(self, pool: &mut BufPool, base_slot: usize) {
        if base_slot > usize::MAX - (POOL_SLOTS_PER_COLUMN - 1) {
            return;
        }
        let (data, _, _, mut validity) = self.into_parts();
        match data {
            IrData::DayTime(_) | IrData::MonthDayNano(_) => {}
            other => match other.into_fixed_raw() {
                Ok((raw, _, _)) => {
                    pool.try_recycle(base_slot, raw);
                }
                Err(IrData::Null) => {}
                Err(IrData::Boolean(bits)) => {
                    pool.try_recycle(base_slot, bits.into_raw());
                }
                Err(IrData::Binary(leaf)) => {
                    let (offs, vals) = leaf.into_parts();
                    let (buf, _, _) = offs.into_parts();
                    pool.try_recycle(base_slot, buf.into_raw());
                    pool.try_recycle(base_slot + 1, vals);
                }
                Err(IrData::LargeBinary(leaf)) => {
                    let (offs, vals) = leaf.into_parts();
                    let (buf, _, _) = offs.into_parts();
                    pool.try_recycle(base_slot, buf.into_raw());
                    pool.try_recycle(base_slot + 1, vals);
                }
                Err(IrData::Utf8(leaf)) => {
                    let (offs, vals) = leaf.into_parts();
                    let (buf, _, _) = offs.into_parts();
                    pool.try_recycle(base_slot, buf.into_raw());
                    pool.try_recycle(base_slot + 1, vals);
                }
                Err(IrData::LargeUtf8(leaf)) => {
                    let (offs, vals) = leaf.into_parts();
                    let (buf, _, _) = offs.into_parts();
                    pool.try_recycle(base_slot, buf.into_raw());
                    pool.try_recycle(base_slot + 1, vals);
                }
                Err(IrData::BinaryView(leaf)) => {
                    let (views, slabs, _, _) = leaf.into_parts();
                    pool.try_recycle(base_slot, views.into_raw());
                    for slab in slabs {
                        if pool.try_recycle(base_slot + 3, slab) {
                            break;
                        }
                    }
                }
                Err(IrData::Utf8View(leaf)) => {
                    let (views, slabs, _, _) = leaf.into_parts();
                    pool.try_recycle(base_slot, views.into_raw());
                    for slab in slabs {
                        if pool.try_recycle(base_slot + 3, slab) {
                            break;
                        }
                    }
                }
                Err(IrData::Dict(leaf)) => {
                    let (_, dict, _, _, dict_validity) = leaf.into_parts();
                    validity = dict_validity;
                    drop(dict);
                }
                Err(container) => drop_nested_data(container),
            },
        }
        if let Some(v) = validity {
            let (bits, _, _, _) = v.into_parts();
            pool.try_recycle(base_slot + 2, bits);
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
        validate_ref_tree(self, field.data_type(), field.is_nullable(), MAX_TYPE_DEPTH)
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
        validate_ref_tree(self, data_type, true, MAX_TYPE_DEPTH)
    }

    /// Iteratively validates against `field` and strips any lazily sliced
    /// all-valid `Validity` bitmap on non-nullable owned nodes.
    pub(crate) fn validate_and_normalize_field(&mut self, field: &IrField) -> Result<()> {
        validate_mut_tree(self, field.data_type(), field.is_nullable(), MAX_TYPE_DEPTH)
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
    use IrData as D;
    use IrType as T;

    match (data_type, data) {
        (T::Null, D::Null)
        | (T::Boolean, D::Boolean(_))
        | (T::Int8, D::Int8(_))
        | (T::Int16, D::Int16(_))
        | (
            T::Int32
            | T::Date32
            | T::Time32(_)
            | T::Decimal32(..)
            | T::Interval(IntervalUnit::YearMonth),
            D::Int32(_),
        )
        | (
            T::Int64
            | T::Date64
            | T::Time64(_)
            | T::Timestamp(..)
            | T::Duration(_)
            | T::Decimal64(..),
            D::Int64(_),
        )
        | (T::UInt8, D::UInt8(_))
        | (T::UInt16 | T::Float16, D::UInt16(_))
        | (T::UInt32, D::UInt32(_))
        | (T::UInt64, D::UInt64(_))
        | (T::Float32, D::Float32(_))
        | (T::Float64, D::Float64(_))
        | (T::Decimal128(..), D::Int128(_))
        | (T::Decimal256(..), D::Int256(_))
        | (T::Interval(IntervalUnit::DayTime), D::DayTime(_))
        | (T::Interval(IntervalUnit::MonthDayNano), D::MonthDayNano(_))
        | (T::Binary, D::Binary(_))
        | (T::LargeBinary, D::LargeBinary(_))
        | (T::Utf8, D::Utf8(_))
        | (T::LargeUtf8, D::LargeUtf8(_))
        | (T::BinaryView, D::BinaryView(_))
        | (T::Utf8View, D::Utf8View(_)) => true,
        (T::FixedSizeBinary(expected), D::FixedSizeBinary { width, .. }) => expected == width,
        (T::Uuid, D::FixedSizeBinary { width: 16, .. }) => true,
        _ => false,
    }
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

fn validate_ref_tree(
    root: &IrColumn,
    root_type: &IrType,
    root_nullable: bool,
    max_depth: usize,
) -> Result<()> {
    let mut stack = vec![(root, root_type, root_nullable, max_depth)];
    while let Some((col, ty, nullable, depth)) = stack.pop() {
        let remaining = next_depth(depth)?;
        if !nullable && col.null_count() > 0 {
            return Err(unexpected_nulls());
        }
        if leaf_matches(ty, &col.data) {
            continue;
        }
        match (ty, &col.data) {
            (IrType::List(field), IrData::List { child, .. })
            | (IrType::LargeList(field), IrData::LargeList { child, .. })
            | (IrType::ListView(field), IrData::ListView { child, .. })
            | (IrType::LargeListView(field), IrData::LargeListView { child, .. }) => {
                stack.push((child, field.data_type(), field.is_nullable(), remaining));
            }
            (IrType::FixedSizeList(field, expected), IrData::FixedSizeList { size, child })
                if expected == size =>
            {
                stack.push((child, field.data_type(), field.is_nullable(), remaining));
            }
            (IrType::Struct(fields), IrData::Struct(children))
                if fields.len() == children.len() =>
            {
                for (child, field) in children.iter().zip(fields.iter()) {
                    stack.push((child, field.data_type(), field.is_nullable(), remaining));
                }
            }
            (IrType::Map(map), IrData::List { child, .. }) => {
                let kv_depth = next_depth(remaining)?;
                if child.validity().is_some_and(|v| v.null_count() > 0) {
                    return Err(unexpected_nulls());
                }
                let IrData::Struct(entries) = &child.data else {
                    return Err(storage_mismatch());
                };
                if entries.len() != 2 {
                    return Err(storage_mismatch());
                }
                stack.push((
                    &entries[0],
                    map.key.data_type(),
                    map.key.is_nullable(),
                    kv_depth,
                ));
                stack.push((
                    &entries[1],
                    map.value.data_type(),
                    map.value.is_nullable(),
                    kv_depth,
                ));
            }
            (IrType::Dict { key, value, .. }, IrData::Dict(leaf)) if leaf.key_type() == *key => {
                stack.push((leaf.values().values(), value, true, remaining));
            }
            _ => return Err(storage_mismatch()),
        }
    }
    Ok(())
}

fn ensure_no_nulls(col: &mut IrColumn) -> Result<()> {
    match &mut col.data {
        IrData::Null if col.len > 0 => return Err(unexpected_nulls()),
        IrData::Dict(leaf) => {
            if !leaf.ensure_no_nulls() {
                return Err(unexpected_nulls());
            }
        }
        _ => {
            col.validity = col.validity.take().and_then(Validity::into_normalized);
            if col.validity.is_some() {
                return Err(unexpected_nulls());
            }
        }
    }
    Ok(())
}

fn validate_mut_tree(
    root: &mut IrColumn,
    root_type: &IrType,
    root_nullable: bool,
    max_depth: usize,
) -> Result<()> {
    // Fast path avoids heap allocation for non-nested leaves and flat dictionaries.
    let remaining = next_depth(max_depth)?;
    if !root_nullable {
        ensure_no_nulls(root)?;
    }
    if leaf_matches(root_type, &root.data) {
        return Ok(());
    }
    let mut stack = vec![(root, root_type, remaining)];
    while let Some((col, ty, remaining)) = stack.pop() {
        match (ty, &mut col.data) {
            (IrType::List(field), IrData::List { child, .. })
            | (IrType::LargeList(field), IrData::LargeList { child, .. })
            | (IrType::ListView(field), IrData::ListView { child, .. })
            | (IrType::LargeListView(field), IrData::LargeListView { child, .. }) => {
                let child_depth = next_depth(remaining)?;
                if !field.is_nullable() {
                    ensure_no_nulls(child)?;
                }
                if !leaf_matches(field.data_type(), &child.data) {
                    stack.push((child, field.data_type(), child_depth));
                }
            }
            (IrType::FixedSizeList(field, expected), IrData::FixedSizeList { size, child }) => {
                if expected != size {
                    return Err(storage_mismatch());
                }
                let child_depth = next_depth(remaining)?;
                if !field.is_nullable() {
                    ensure_no_nulls(child)?;
                }
                if !leaf_matches(field.data_type(), &child.data) {
                    stack.push((child, field.data_type(), child_depth));
                }
            }
            (IrType::Struct(fields), IrData::Struct(children)) => {
                if fields.len() != children.len() {
                    return Err(storage_mismatch());
                }
                if !children.is_empty() {
                    let child_depth = next_depth(remaining)?;
                    for (child, field) in children.iter_mut().zip(fields.iter()) {
                        if !field.is_nullable() {
                            ensure_no_nulls(child)?;
                        }
                        if !leaf_matches(field.data_type(), &child.data) {
                            stack.push((child, field.data_type(), child_depth));
                        }
                    }
                }
            }
            (IrType::Map(map), IrData::List { child, .. }) => {
                let entries_depth = next_depth(remaining)?;
                let kv_depth = next_depth(entries_depth)?;
                ensure_no_nulls(child)?;
                let IrData::Struct(entries) = &mut child.data else {
                    return Err(storage_mismatch());
                };
                let [key_col, val_col] = entries.as_mut_slice() else {
                    return Err(storage_mismatch());
                };
                if !map.key.is_nullable() {
                    ensure_no_nulls(key_col)?;
                }
                if !map.value.is_nullable() {
                    ensure_no_nulls(val_col)?;
                }
                if !leaf_matches(map.key.data_type(), &key_col.data) {
                    stack.push((key_col, map.key.data_type(), kv_depth));
                }
                if !leaf_matches(map.value.data_type(), &val_col.data) {
                    stack.push((val_col, map.value.data_type(), kv_depth));
                }
            }
            (IrType::Dict { key, value, .. }, IrData::Dict(leaf)) if leaf.key_type() == *key => {
                validate_ref_tree(leaf.values().values(), value, true, remaining)?;
            }
            _ => return Err(storage_mismatch()),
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
        let col = IrColumn::try_new(IrData::Int32(IrBuf::from_vec(data)), 0, 4, validity).unwrap();
        let sliced = col.into_slice(1, 2).unwrap();
        assert_eq!(sliced.offset(), 1);
        assert_eq!(sliced.len(), 2);
        let IrData::Int32(buf) = sliced.data() else {
            panic!("expected Int32");
        };
        assert_eq!(buf.as_slice().as_ptr(), ptr);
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
            IrColumn::try_new(IrData::Int32(IrBuf::from_vec(vec![7, 8])), 0, 2, None).unwrap(),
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
            IrColumn::try_new(IrData::Int32(IrBuf::from_vec(vec![1])), 0, 1, None).unwrap(),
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
}
