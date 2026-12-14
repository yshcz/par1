//! Physical column storage and logical row windows.
//!
//! Owned buffers retain their typed vectors so an adapter can take over the
//! allocations. Shared buffers can refer to external input without copying.
//! The logical data type and child field metadata live in the schema.

use std::fmt;
use std::mem::ManuallyDrop;
use std::sync::Arc;

use crate::buffer::SharedBuffer;
use crate::error::{IrError, Result};
use crate::mask::Mask;
use crate::schema::{DataType, IntervalUnit};

/// Storage for contiguous values in native byte order.
#[derive(Debug, Clone)]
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
                    Err(IrError::invalid("misaligned or partial shared scalars"))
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

impl AsRef<[u8]> for Values<u8> {
    fn as_ref(&self) -> &[u8] {
        self.bytes()
    }
}

/// A validity bitmap, with its own bit offset independent of the values.
pub struct IrNulls {
    bits: ManuallyDrop<Values<u8>>,
    offset: usize,
    len: usize,
    null_count: Option<usize>,
}

impl fmt::Debug for IrNulls {
    #[inline(never)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrNulls")
            .field("bits", &*self.bits)
            .field("offset", &self.offset)
            .field("len", &self.len)
            .field("null_count", &self.null_count)
            .finish()
    }
}

impl Drop for IrNulls {
    #[inline(never)]
    fn drop(&mut self) {
        // SAFETY: `bits` is valid until `Drop` (or taken after wrapping `self` in `ManuallyDrop`).
        unsafe { ManuallyDrop::drop(&mut self.bits) };
    }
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
            bits: ManuallyDrop::new(bits),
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
        self.mask().null_count()
    }

    /// The backing bitmap, before applying the logical bit window.
    pub fn bits(&self) -> &Values<u8> {
        &self.bits
    }

    /// Moves out the bitmap, offset, length, and any known null count.
    pub fn into_parts(self) -> (Values<u8>, usize, usize, Option<usize>) {
        let mut this = ManuallyDrop::new(self);
        // SAFETY: `this` is prevented from running `Drop`, so `bits` is moved out once.
        let bits = unsafe { ManuallyDrop::take(&mut this.bits) };
        (bits, this.offset, this.len, this.null_count)
    }

    /// Uses the bitmap's set bits as validity, without copying.
    #[must_use]
    pub fn from_valid_bits(bitmap: crate::Bitmap) -> Self {
        let null_count = bitmap.mask().known_valid_count().map(|n| bitmap.len() - n);
        let (bits, offset, len) = bitmap.into_parts();
        Self {
            bits: ManuallyDrop::new(bits),
            offset,
            len,
            null_count,
        }
    }

    /// Makes the bitmap storage shareable without copying it.
    #[must_use]
    pub fn into_shared(self) -> Self {
        let (bits, offset, len, null_count) = self.into_parts();
        Self {
            bits: ManuallyDrop::new(bits.into_shared()),
            offset,
            len,
            null_count,
        }
    }

    /// Shares the bitmap storage. Returns an error if the bitmap is owned.
    pub fn clone_shared(&self) -> Result<Self> {
        Ok(Self {
            bits: ManuallyDrop::new(self.bits.clone_shared()?),
            offset: self.offset,
            len: self.len,
            null_count: self.null_count,
        })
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

impl Clone for IrNulls {
    #[inline(never)]
    fn clone(&self) -> Self {
        Self {
            bits: ManuallyDrop::new((*self.bits).clone()),
            offset: self.offset,
            len: self.len,
            null_count: self.null_count,
        }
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

impl Clone for Offsets {
    #[inline(never)]
    fn clone(&self) -> Self {
        match self {
            Self::I32(v) => Self::I32(v.clone()),
            Self::I64(v) => Self::I64(v.clone()),
        }
    }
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

    fn len(&self) -> Result<usize> {
        Ok(match self {
            Self::I32(v) => v.as_slice()?.len(),
            Self::I64(v) => v.as_slice()?.len(),
        })
    }
}

/// Physical layouts for columns decoded or accepted by the Parquet codecs.
///
/// [`IrColumn::new`] checks buffer lengths and alignment.
/// [`IrBatch::validate_layout`](crate::batch::IrBatch::validate_layout)
/// checks storage against the schema. Producers must also ensure
/// semantic invariants such as monotone offsets, valid keys, valid byte
/// views, and UTF-8 when required. Consumers must not rely on length or
/// layout checks alone to justify unchecked access.
#[derive(Debug)]
pub enum ColumnData {
    /// An all-null column, with no buffers.
    Null,
    /// Packed LSB-first boolean values.
    Boolean(Values<u8>),
    /// Signed 8-bit integers.
    Int8(Values<i8>),
    /// Signed 16-bit integers.
    Int16(Values<i16>),
    /// Signed 32-bit integers, including date, time, and decimal values.
    Int32(Values<i32>),
    /// Signed 64-bit integers, including timestamps and durations.
    Int64(Values<i64>),
    /// Unsigned 8-bit integers.
    UInt8(Values<u8>),
    /// Unsigned 16-bit integers.
    UInt16(Values<u16>),
    /// Unsigned 32-bit integers.
    UInt32(Values<u32>),
    /// Unsigned 64-bit integers.
    UInt64(Values<u64>),
    /// The bit patterns of binary16 floats.
    Float16(Values<u16>),
    /// Single-precision floats.
    Float32(Values<f32>),
    /// Double-precision floats.
    Float64(Values<f64>),
    /// Signed 128-bit decimals.
    Decimal128(Values<i128>),
    /// Signed 256-bit decimals.
    Decimal256(Values<Int256>),
    /// Intervals represented as months.
    YearMonth(Values<i32>),
    /// Intervals represented as days and milliseconds.
    DayTime(Values<DayTime>),
    /// Intervals represented as months, days, and nanoseconds.
    MonthDayNano(Values<MonthDayNano>),
    /// Variable-length binary or UTF-8 strings.
    Binary {
        /// One more offset than there are rows.
        offsets: Offsets,
        /// The bytes indexed by the offsets.
        values: Values<u8>,
    },
    /// Fixed-width binary values.
    FixedSizeBinary {
        /// The width of a value in bytes.
        width: usize,
        /// Contiguous value bytes.
        values: Values<u8>,
    },
    /// Binary or UTF-8 strings described by 16-byte views.
    View {
        /// Length in the low 32 bits, then inline bytes, or the prefix,
        /// buffer index and byte offset for values longer than 12 bytes.
        views: Values<u128>,
        /// Buffers that hold the non-inline bytes.
        buffers: Vec<Values<u8>>,
    },
    /// Variable-length lists, list views, or maps.
    List {
        /// Offsets relative to the child's logical start.
        offsets: Offsets,
        /// Length per list for list views; absent for adjacent offsets.
        sizes: Option<Offsets>,
        /// The elements, or the struct of key-value pairs for a map.
        child: Box<IrColumn>,
    },
    /// Fixed-size lists.
    FixedSizeList {
        /// Number of elements per list.
        size: usize,
        /// All elements, including those outside the parent's window.
        child: Box<IrColumn>,
    },
    /// Struct children, all addressed relative to their logical starts.
    Struct(Vec<IrColumn>),
    /// Dictionary keys and dictionary values.
    Dictionary {
        /// One integer key per backing row, with its own optional validity.
        keys: Box<IrColumn>,
        /// Values indexed by the keys, shared by columns with the same dictionary.
        values: Arc<IrColumn>,
    },
    /// Runs of repeated values, accepted as writer input.
    RunEndEncoded {
        /// One signed integer exclusive end per run.
        run_ends: Box<IrColumn>,
        /// One value per run, including its own optional validity.
        values: Box<IrColumn>,
    },
}

impl Clone for ColumnData {
    #[inline(never)]
    fn clone(&self) -> Self {
        match self {
            Self::Null => Self::Null,
            Self::Boolean(v) => Self::Boolean(v.clone()),
            Self::Int8(v) => Self::Int8(v.clone()),
            Self::Int16(v) => Self::Int16(v.clone()),
            Self::Int32(v) => Self::Int32(v.clone()),
            Self::Int64(v) => Self::Int64(v.clone()),
            Self::UInt8(v) => Self::UInt8(v.clone()),
            Self::UInt16(v) => Self::UInt16(v.clone()),
            Self::UInt32(v) => Self::UInt32(v.clone()),
            Self::UInt64(v) => Self::UInt64(v.clone()),
            Self::Float16(v) => Self::Float16(v.clone()),
            Self::Float32(v) => Self::Float32(v.clone()),
            Self::Float64(v) => Self::Float64(v.clone()),
            Self::Decimal128(v) => Self::Decimal128(v.clone()),
            Self::Decimal256(v) => Self::Decimal256(v.clone()),
            Self::YearMonth(v) => Self::YearMonth(v.clone()),
            Self::DayTime(v) => Self::DayTime(v.clone()),
            Self::MonthDayNano(v) => Self::MonthDayNano(v.clone()),
            Self::Binary { offsets, values } => Self::Binary {
                offsets: offsets.clone(),
                values: values.clone(),
            },
            Self::FixedSizeBinary { width, values } => Self::FixedSizeBinary {
                width: *width,
                values: values.clone(),
            },
            Self::View { views, buffers } => Self::View {
                views: views.clone(),
                buffers: buffers.clone(),
            },
            Self::List {
                offsets,
                sizes,
                child,
            } => Self::List {
                offsets: offsets.clone(),
                sizes: sizes.clone(),
                child: child.clone(),
            },
            Self::FixedSizeList { size, child } => Self::FixedSizeList {
                size: *size,
                child: child.clone(),
            },
            Self::Struct(children) => Self::Struct(children.clone()),
            Self::Dictionary { keys, values } => Self::Dictionary {
                keys: keys.clone(),
                values: Arc::clone(values),
            },
            Self::RunEndEncoded { run_ends, values } => Self::RunEndEncoded {
                run_ends: run_ends.clone(),
                values: values.clone(),
            },
        }
    }
}

/// A column composed of its backing storage and a logical row window.
pub struct IrColumn {
    data: ManuallyDrop<ColumnData>,
    offset: usize,
    len: usize,
    nulls: ManuallyDrop<Option<IrNulls>>,
}

impl fmt::Debug for IrColumn {
    #[inline(never)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrColumn")
            .field("data", &*self.data)
            .field("offset", &self.offset)
            .field("len", &self.len)
            .field("nulls", &*self.nulls)
            .finish()
    }
}

impl Drop for IrColumn {
    #[inline(never)]
    fn drop(&mut self) {
        // SAFETY: fields remain valid until `Drop` (or `into_parts`, which suppresses `Drop`).
        unsafe {
            ManuallyDrop::drop(&mut self.data);
            ManuallyDrop::drop(&mut self.nulls);
        }
    }
}

impl Clone for IrColumn {
    #[inline(never)]
    fn clone(&self) -> Self {
        Self {
            data: ManuallyDrop::new((*self.data).clone()),
            offset: self.offset,
            len: self.len,
            nulls: ManuallyDrop::new((*self.nulls).clone()),
        }
    }
}

impl IrColumn {
    /// Makes this column's backing buffers shareable without copying values.
    #[must_use]
    pub fn into_shared(self) -> Self {
        let (data, offset, len, nulls) = self.into_parts();
        Self {
            data: ManuallyDrop::new(data.into_shared()),
            offset,
            len,
            nulls: ManuallyDrop::new(nulls.map(IrNulls::into_shared)),
        }
    }

    /// Shares this column's buffers, including validity and child buffers.
    /// Returns an error if any of those buffers still has owned storage.
    pub fn clone_shared(&self) -> Result<Self> {
        Ok(Self {
            data: ManuallyDrop::new(self.data.clone_shared()?),
            offset: self.offset,
            len: self.len,
            nulls: ManuallyDrop::new(self.nulls.as_ref().map(IrNulls::clone_shared).transpose()?),
        })
    }

    /// Builds a column, checking that the logical window fits its buffers.
    /// Offsets, keys, and view contents are not validated here.
    pub fn new(
        data: ColumnData,
        offset: usize,
        len: usize,
        nulls: Option<IrNulls>,
    ) -> Result<Self> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| IrError::row_range("column", offset, len, usize::MAX))?;
        if let Some(nulls) = &nulls
            && nulls.len() != len
        {
            return Err(IrError::length_mismatch(
                "column validity",
                len,
                nulls.len(),
            ));
        }
        let available = data.rows()?;
        if end > available {
            return Err(IrError::row_range("column", offset, len, available));
        }
        Ok(Self {
            data: ManuallyDrop::new(data),
            offset,
            len,
            nulls: ManuallyDrop::new(nulls),
        })
    }

    /// Checks that the storage, including nested children, matches the type.
    /// This does not validate element contents such as offsets or keys.
    ///
    /// # Errors
    ///
    /// Returns an error for storage that does not match `data_type`.
    pub fn validate_layout(&self, data_type: &DataType) -> Result<()> {
        use ColumnData as C;
        use DataType as T;
        use Offsets::{I32, I64};

        match (data_type, &*self.data) {
            (T::Null, C::Null)
            | (T::Boolean, C::Boolean(_))
            | (T::Int8, C::Int8(_))
            | (T::Int16, C::Int16(_))
            | (T::Int32 | T::Date32 | T::Time32(_) | T::Decimal32(..), C::Int32(_))
            | (
                T::Int64
                | T::Date64
                | T::Time64(_)
                | T::Timestamp(..)
                | T::Duration(_)
                | T::Decimal64(..),
                C::Int64(_),
            )
            | (T::UInt8, C::UInt8(_))
            | (T::UInt16, C::UInt16(_))
            | (T::UInt32, C::UInt32(_))
            | (T::UInt64, C::UInt64(_))
            | (T::Float16, C::Float16(_))
            | (T::Float32, C::Float32(_))
            | (T::Float64, C::Float64(_))
            | (T::Decimal128(..), C::Decimal128(_))
            | (T::Decimal256(..), C::Decimal256(_))
            | (T::Interval(IntervalUnit::YearMonth), C::YearMonth(_))
            | (T::Interval(IntervalUnit::DayTime), C::DayTime(_))
            | (T::Interval(IntervalUnit::MonthDayNano), C::MonthDayNano(_))
            | (
                T::Binary | T::Utf8,
                C::Binary {
                    offsets: I32(_), ..
                },
            )
            | (
                T::LargeBinary | T::LargeUtf8,
                C::Binary {
                    offsets: I64(_), ..
                },
            )
            | (T::BinaryView | T::Utf8View, C::View { .. }) => Ok(()),
            (T::FixedSizeBinary(expected), C::FixedSizeBinary { width, .. })
                if usize::try_from(*expected) == Ok(*width) =>
            {
                Ok(())
            }
            (T::FixedSizeList(field, expected), C::FixedSizeList { size, child })
                if usize::try_from(*expected) == Ok(*size) =>
            {
                child.validate_layout(field.data_type())
            }
            (T::Struct(fields), C::Struct(children)) => {
                if fields.len() != children.len() {
                    return Err(IrError::invalid("struct child count does not match schema"));
                }
                for (field, child) in fields.iter().zip(children) {
                    child.validate_layout(field.data_type())?;
                }
                Ok(())
            }
            (
                T::List(field),
                C::List {
                    offsets: I32(_),
                    sizes: None,
                    child,
                },
            )
            | (
                T::LargeList(field),
                C::List {
                    offsets: I64(_),
                    sizes: None,
                    child,
                },
            )
            | (
                T::ListView(field),
                C::List {
                    offsets: I32(_),
                    sizes: Some(I32(_)),
                    child,
                },
            )
            | (
                T::LargeListView(field),
                C::List {
                    offsets: I64(_),
                    sizes: Some(I64(_)),
                    child,
                },
            ) => child.validate_layout(field.data_type()),
            (
                T::Map(entries, _),
                C::List {
                    offsets: I32(_),
                    sizes: None,
                    child,
                },
            ) if matches!(entries.data_type(), T::Struct(fields) if fields.len() == 2) => {
                child.validate_layout(entries.data_type())
            }
            (T::Dictionary(key, value), C::Dictionary { keys, values })
                if matches!(
                    key.as_ref(),
                    T::Int8
                        | T::Int16
                        | T::Int32
                        | T::Int64
                        | T::UInt8
                        | T::UInt16
                        | T::UInt32
                        | T::UInt64
                ) =>
            {
                keys.validate_layout(key)?;
                values.validate_layout(value)
            }
            (T::RunEndEncoded(end, value), C::RunEndEncoded { run_ends, values })
                if matches!(end.data_type(), T::Int16 | T::Int32 | T::Int64) =>
            {
                run_ends.validate_layout(end.data_type())?;
                values.validate_layout(value.data_type())
            }
            _ => Err(IrError::invalid(
                "column storage does not match schema type",
            )),
        }
    }

    /// Physical storage, including any values outside the logical window.
    pub fn data(&self) -> &ColumnData {
        &self.data
    }

    /// The offset of the window in the backing rows.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Logical row count.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the window is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Optional validity of this window, not including child validity.
    pub fn nulls(&self) -> Option<&IrNulls> {
        self.nulls.as_ref()
    }

    /// Moves out the data and the window without copying any buffers.
    pub fn into_parts(self) -> (ColumnData, usize, usize, Option<IrNulls>) {
        let mut this = ManuallyDrop::new(self);
        // SAFETY: `this` is prevented from running `Drop`, so each field is moved out once.
        let data = unsafe { ManuallyDrop::take(&mut this.data) };
        let nulls = unsafe { ManuallyDrop::take(&mut this.nulls) };
        (data, this.offset, this.len, nulls)
    }

    /// Narrows this column, keeping its backing allocations and children.
    pub fn slice(mut self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(IrError::row_range("column slice", start, len, self.len));
        }
        *self.nulls = self.nulls.take().map(|n| n.slice(start, len)).transpose()?;
        self.offset += start;
        self.len = len;
        Ok(self)
    }
}

impl ColumnData {
    fn rows(&self) -> Result<usize> {
        Ok(match self {
            Self::Null => usize::MAX,
            Self::Boolean(v) => v.bytes().len().saturating_mul(8),
            Self::Int8(v) => v.as_slice()?.len(),
            Self::Int16(v) => v.as_slice()?.len(),
            Self::Int32(v) | Self::YearMonth(v) => v.as_slice()?.len(),
            Self::Int64(v) => v.as_slice()?.len(),
            Self::UInt8(v) => v.bytes().len(),
            Self::UInt16(v) | Self::Float16(v) => v.as_slice()?.len(),
            Self::UInt32(v) => v.as_slice()?.len(),
            Self::UInt64(v) => v.as_slice()?.len(),
            Self::Float32(v) => v.as_slice()?.len(),
            Self::Float64(v) => v.as_slice()?.len(),
            Self::Decimal128(v) => v.as_slice()?.len(),
            Self::Decimal256(v) => v.as_slice()?.len(),
            Self::DayTime(v) => v.as_slice()?.len(),
            Self::MonthDayNano(v) => v.as_slice()?.len(),
            Self::Binary { offsets, .. }
            | Self::List {
                offsets,
                sizes: None,
                ..
            } => offsets
                .len()?
                .checked_sub(1)
                .ok_or_else(|| IrError::invalid("missing terminal offset"))?,
            Self::List {
                offsets,
                sizes: Some(sizes),
                ..
            } => offsets.len()?.min(sizes.len()?),
            Self::FixedSizeBinary { width, values } => values
                .bytes()
                .len()
                .checked_div(*width)
                .unwrap_or(usize::MAX),
            Self::View { views, .. } => views.as_slice()?.len(),
            Self::FixedSizeList { size, child } => {
                child.len().checked_div(*size).unwrap_or(usize::MAX)
            }
            Self::Struct(children) => children
                .iter()
                .map(IrColumn::len)
                .min()
                .unwrap_or(usize::MAX),
            Self::Dictionary { keys, .. } => keys.len(),
            Self::RunEndEncoded { run_ends, values } => {
                if run_ends.len() != values.len() {
                    return Err(IrError::length_mismatch(
                        "run ends",
                        values.len(),
                        run_ends.len(),
                    ));
                }
                if run_ends.is_empty() {
                    0
                } else {
                    let last = run_ends.offset() + run_ends.len() - 1;
                    let end = match run_ends.data() {
                        Self::Int16(v) => usize::try_from(v.as_slice()?[last]).ok(),
                        Self::Int32(v) => usize::try_from(v.as_slice()?[last]).ok(),
                        Self::Int64(v) => usize::try_from(v.as_slice()?[last]).ok(),
                        _ => None,
                    };
                    end.ok_or_else(|| IrError::invalid("invalid terminal run end"))?
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_column_slice_keeps_allocations_and_independent_offsets() {
        let values = vec![10, 20, 30, 40, 50];
        let ptr = values.as_ptr();
        let nulls = IrNulls::new(Values::Owned(vec![0b0010_1000]), 3, 3, Some(1)).unwrap();
        let c = IrColumn::new(ColumnData::Int32(Values::Owned(values)), 1, 3, Some(nulls)).unwrap();
        let c = c.slice(1, 2).unwrap();
        let (ColumnData::Int32(Values::Owned(values)), offset, len, Some(nulls)) = c.into_parts()
        else {
            panic!("wrong layout")
        };
        assert_eq!(values.as_ptr(), ptr);
        assert_eq!(&values[offset..offset + len], [30, 40]);
        assert_eq!(nulls.mask().offset(), 4);
        assert_eq!(nulls.null_count(), 1);
        assert!(!nulls.mask().is_valid(0));
        assert!(nulls.mask().is_valid(1));
    }

    #[test]
    fn scalar_bytes_borrow_only_the_slice_window() {
        let values = [8, -13, 42, 99_i32];
        let window = &values[1..3];
        let bytes = Scalar::as_bytes(window);
        assert_eq!(bytes.as_ptr(), window.as_ptr().cast());
        assert_eq!(
            bytes,
            [values[1].to_ne_bytes(), values[2].to_ne_bytes()].concat()
        );
        assert!(Scalar::as_bytes(&values[1..1]).is_empty());
    }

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

    #[test]
    fn slicing_nested_rows_keeps_child_coordinates() {
        let child = IrColumn::new(
            ColumnData::Int32(Values::Owned(vec![10, 20, 30])),
            0,
            3,
            None,
        )
        .unwrap();
        let c = IrColumn::new(
            ColumnData::List {
                offsets: Offsets::I32(Values::Owned(vec![0, 2, 3])),
                sizes: None,
                child: Box::new(child),
            },
            0,
            2,
            None,
        )
        .unwrap()
        .slice(1, 1)
        .unwrap();
        let ColumnData::List { offsets, child, .. } = c.data() else {
            panic!("wrong layout")
        };
        assert_eq!(offsets.get(c.offset()).unwrap(), Some(2));
        assert_eq!(offsets.get(c.offset() + c.len()).unwrap(), Some(3));
        assert_eq!(child.len(), 3);
        assert!(c.slice(1, 1).is_err());
    }
}
