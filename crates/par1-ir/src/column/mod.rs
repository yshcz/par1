//! Owned column trees representing one field of an [`crate::IrBatch`].
//!
//! Every [`IrColumn`] is internally either a bufferless `Null(len)` count or a
//! non-null payload `Data { validity, data }` where every [`IrData`] variant is
//! self-windowed. Dictionary row validity lives directly on `IrColumn` alongside
//! every other non-`Null` variant, so `Null` cannot carry a bitmap and
//! self-windowed variants share a single windowing contract.

mod null;

use std::fmt;
use std::mem;
use std::sync::Arc;

use crate::bit::get_bit;
use crate::buffer::{BufPool, PoolSlot, RawBuf};
pub use crate::buffer::{DictId, IrBuf};
use crate::error::{IrError, Result};
use crate::mask::BitSlice;
use crate::offset::{ListViewRanges, Offset, Offsets, alloc_zero_typed};
pub use crate::scalar::{DayTime, Int256, MonthDayNano, Pod, Scalar};
use crate::schema::{DictKey, IrField, IrType, MAX_TYPE_DEPTH, align_log2_of, fixed_layout_of};
use crate::validity::{Validity, check_bit_range};
use crate::values::{BinaryValues, BinaryViews, Utf8Values, Utf8Views};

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
    fn try_unwrap_values(self) -> Option<IrColumn> {
        Arc::into_inner(self.0).map(|body| body.values)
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

trait DictKeyInt: Copy
where
    usize: TryFrom<Self>,
{
    fn all_in_bounds(keys: &[Self], dict_len: usize) -> bool;
}

#[inline]
fn all_below_unsigned<U: Copy + Ord>(keys: &[U], limit: U) -> bool {
    let mut bad = false;
    let (chunks, rem) = keys.as_chunks::<16>();
    for chunk in chunks {
        let mut chunk_bad = false;
        for &k in chunk {
            chunk_bad |= k >= limit;
        }
        bad |= chunk_bad;
    }
    for &k in rem {
        bad |= k >= limit;
    }
    !bad
}

macro_rules! impl_dict_key_int {
    ($(($s:ty, $u:ty)),+ $(,)?) => {$(
        impl DictKeyInt for $u {
            #[inline]
            fn all_in_bounds(keys: &[Self], dict_len: usize) -> bool {
                match Self::try_from(dict_len) {
                    Ok(0) => keys.is_empty(),
                    Ok(limit) => all_below_unsigned(keys, limit),
                    Err(_) => true,
                }
            }
        }

        impl DictKeyInt for $s {
            #[inline]
            fn all_in_bounds(keys: &[Self], dict_len: usize) -> bool {
                match Self::try_from(dict_len) {
                    Ok(0) => keys.is_empty(),
                    Ok(limit) => all_below_unsigned(
                        crate::scalar::Pod::cast_pod_slice::<$u>(keys),
                        limit as $u,
                    ),
                    Err(_) => {
                        let mut acc: Self = 0;
                        let (chunks, rem) = keys.as_chunks::<16>();
                        for chunk in chunks {
                            let mut chunk_acc: Self = 0;
                            for &k in chunk {
                                chunk_acc |= k;
                            }
                            acc |= chunk_acc;
                        }
                        for &k in rem {
                            acc |= k;
                        }
                        acc >= 0
                    }
                }
            }
        }
    )+};
}

impl_dict_key_int!((i8, u8), (i16, u16), (i32, u32), (i64, u64));

#[cold]
#[inline(never)]
fn check_key_slice_slow<T: Copy>(
    keys: &[T],
    validity: Option<&Validity>,
    dict_len: usize,
) -> Result<()>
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

fn check_key_slice<T: DictKeyInt>(
    keys: &[T],
    validity: Option<&Validity>,
    dict_len: usize,
) -> Result<()>
where
    usize: TryFrom<T>,
{
    if T::all_in_bounds(keys, dict_len) {
        return Ok(());
    }
    check_key_slice_slow(keys, validity, dict_len)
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

    fn try_new_for_column(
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

    pub(super) fn zeros(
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
    fn ensure_keys_valid(&mut self, validity: Option<&Validity>) -> Result<()> {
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
    fn mark_all_keys_in_bounds(&mut self) {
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

/// Physical storage payload of an [`IrColumn`].
///
/// Distinct variants separate UTF-8 string payloads from raw binary payloads,
/// 32-bit from 64-bit offsets, and list offsets from list-view ranges.
/// Variable-width and view payloads wrap types from [`crate::values`],
/// dictionary payloads use [`Dictionary`], and list indices wrap types from
/// [`crate::offset`].
#[derive(Debug, Default)]
pub enum IrData {
    /// An all-null column with no payload buffers (stored directly in
    /// `IrColumn`'s bufferless null representation).
    #[default]
    Null,
    /// Packed LSB-first boolean values covering bits `offset..offset + len`.
    Boolean {
        /// Backing packed bitmap buffer.
        values: IrBuf<u8>,
        /// Starting bit index within `values`.
        offset: usize,
        /// Number of logical boolean rows.
        len: usize,
    },
    /// Contiguous fixed-width native-endian scalar or opaque byte values
    /// (including 16-byte UUIDs and zero-width fixed-size binaries) covering
    /// elements `offset..offset + len`.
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
        /// Starting element index within `values`.
        offset: usize,
        /// Number of logical rows.
        len: usize,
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
    /// Fixed-size lists of `size` elements per logical row covering
    /// `offset..offset + len`.
    FixedSizeList {
        /// Element count per parent entry.
        size: u32,
        /// Flattened element column containing entries from logical index `0`.
        child: Box<IrColumn>,
        /// Starting list element index.
        offset: usize,
        /// Number of logical list rows.
        len: usize,
    },
    /// Struct fields indexed relative to `offset..offset + len`.
    Struct {
        /// Child field columns, each of length at least `offset + len`.
        fields: Vec<IrColumn>,
        /// Starting row index within each child column.
        offset: usize,
        /// Number of logical struct rows.
        len: usize,
    },
    /// Dictionary-encoded column pairing keys and shared values (validity lives
    /// on the enclosing [`IrColumn`]).
    Dict(Dictionary),
}

static NULL_DATA: IrData = IrData::Null;

impl IrData {
    /// Starting element offset carried by this payload (`0` for variants whose
    /// inner descriptor owns slicing directly and for [`Self::Null`]).
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        match self {
            Self::Boolean { offset, .. }
            | Self::Fixed { offset, .. }
            | Self::FixedSizeList { offset, .. }
            | Self::Struct { offset, .. } => *offset,
            _ => 0,
        }
    }

    /// Number of logical rows carried by this payload (`0` for [`Self::Null`];
    /// use [`IrColumn::len`] for null columns).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::Null => 0,
            Self::Boolean { len, .. }
            | Self::Fixed { len, .. }
            | Self::FixedSizeList { len, .. }
            | Self::Struct { len, .. } => *len,
            Self::Binary(leaf) => leaf.len(),
            Self::LargeBinary(leaf) => leaf.len(),
            Self::Utf8(leaf) => leaf.len(),
            Self::LargeUtf8(leaf) => leaf.len(),
            Self::BinaryView(leaf) => leaf.len(),
            Self::Utf8View(leaf) => leaf.len(),
            Self::List { offsets, .. } => offsets.len(),
            Self::LargeList { offsets, .. } => offsets.len(),
            Self::ListView { ranges, .. } => ranges.len(),
            Self::LargeListView { ranges, .. } => ranges.len(),
            Self::Dict(leaf) => leaf.len(),
        }
    }

    /// Whether this payload describes zero logical rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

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
                | Self::Struct { .. }
        )
    }

    /// Whether this leaf payload matches the storage required by `data_type`.
    /// Returns `false` for nested containers and dictionary columns.
    #[inline]
    #[must_use]
    pub fn matches_leaf_type(&self, data_type: &IrType) -> bool {
        leaf_matches(data_type, self)
    }

    /// Wraps a typed scalar buffer covering `0..buf.len()` as [`IrData::Fixed`]
    /// without copying or promoting an unshared allocation.
    #[inline]
    #[must_use]
    pub fn from_scalar<T: Scalar>(buf: IrBuf<T>) -> Self {
        let len = buf.len();
        Self::Fixed {
            width: size_of::<T>() as u32,
            align_log2: align_log2_of::<T>(),
            values: buf.into_raw(),
            offset: 0,
            len,
        }
    }

    /// Borrows the full underlying raw buffer, element byte width, and
    /// `align_log2` for fixed-width scalar or fixed-size binary payloads.
    #[inline]
    #[must_use]
    pub const fn as_fixed_raw(&self) -> Option<(&RawBuf, u32, u8)> {
        match self {
            Self::Fixed {
                width,
                align_log2,
                values,
                ..
            } => Some((values, *width, *align_log2)),
            _ => None,
        }
    }

    /// Borrows `(element_width, window_bytes)` covering the active window
    /// `offset..offset + len` of an [`IrData::Fixed`] payload.
    #[inline]
    #[must_use]
    pub fn as_fixed_bytes(&self) -> Option<(usize, &[u8])> {
        let Self::Fixed {
            width,
            values,
            offset,
            len,
            ..
        } = self
        else {
            return None;
        };
        let width = *width as usize;
        let start = offset.checked_mul(width)?;
        let end = offset.checked_add(*len)?.checked_mul(width)?;
        Some((width, values.as_bytes().get(start..end)?))
    }

    /// Reinterprets the active window `offset..offset + len` of an
    /// [`IrData::Fixed`] payload as `&[T]` when its physical layout matches
    /// `(size_of::<T>(), align_of::<T>())` and its backing bytes are properly
    /// aligned and evenly divisible by `size_of::<T>()`.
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
            offset,
            len,
        } = self
        else {
            return None;
        };
        if *width as usize != size_of::<T>() || *align_log2 != align_log2_of::<T>() {
            return None;
        }
        let end = offset.checked_add(*len)?;
        let full = crate::scalar::Pod::try_from_pod_bytes(values.as_bytes())?;
        full.get(*offset..end)
    }

    /// Shares the full underlying [`IrData::Fixed`] buffer as a typed
    /// [`IrBuf<T>`] without copying bytes when its physical layout matches `T`.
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
            ..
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
                ..
            } => Ok((values, width, align_log2)),
            other => Err(other),
        }
    }

    fn clone_leaf(&self) -> Option<Self> {
        Some(match self {
            Self::Null => Self::Null,
            Self::Boolean {
                values,
                offset,
                len,
            } => Self::Boolean {
                values: values.clone(),
                offset: *offset,
                len: *len,
            },
            Self::Fixed {
                width,
                align_log2,
                values,
                offset,
                len,
            } => Self::Fixed {
                width: *width,
                align_log2: *align_log2,
                values: values.clone(),
                offset: *offset,
                len: *len,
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
            Self::Struct { fields, .. } => stack.extend(fields),
            Self::Dict(leaf) => {
                let (_, shared, _, _) = leaf.into_parts();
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

#[expect(
    clippy::large_enum_variant,
    reason = "IrColumn keeps its payload inline to avoid a heap allocation per column; Null columns are uncommon"
)]
enum IrColumnRepr {
    Null(usize),
    /// Invariant: `data` is never [`IrData::Null`], and if `validity` is `Some`,
    /// `validity.len() == data.len()`.
    Data {
        validity: Option<Validity>,
        data: IrData,
    },
}

impl Drop for IrColumn {
    #[inline]
    fn drop(&mut self) {
        if let IrColumnRepr::Data { data, .. } = &self.0
            && (data.is_container() || matches!(data, IrData::Dict(_)))
        {
            let IrColumnRepr::Data { data, .. } = mem::replace(&mut self.0, IrColumnRepr::Null(0))
            else {
                unreachable!("matched IrColumnRepr::Data above")
            };
            drop_nested_data(data);
        }
    }
}

#[cold]
#[inline(never)]
fn drop_nested_data(root: IrData) {
    let mut stack = Vec::new();
    root.push_owned_children(&mut stack);
    while let Some(mut col) = stack.pop() {
        if let IrColumnRepr::Data { data, .. } = mem::replace(&mut col.0, IrColumnRepr::Null(0)) {
            data.push_owned_children(&mut stack);
        }
    }
}

#[inline(never)]
fn clone_nested_data(root: &IrData) -> IrData {
    enum WrapKind {
        List(Offsets<i32>),
        LargeList(Offsets<i64>),
        ListView(ListViewRanges<i32>),
        LargeListView(ListViewRanges<i64>),
        FixedSizeList {
            size: u32,
            offset: usize,
            len: usize,
        },
    }
    enum Step<'a> {
        Enter(&'a IrData),
        PushNull(usize),
        WrapColumn(Option<&'a Validity>),
        Wrap(WrapKind),
        Struct {
            count: usize,
            offset: usize,
            len: usize,
        },
    }
    fn push_child<'a>(stack: &mut Vec<Step<'a>>, child: &'a IrColumn) {
        match &child.0 {
            IrColumnRepr::Null(len) => stack.push(Step::PushNull(*len)),
            IrColumnRepr::Data { validity, data } => {
                stack.push(Step::WrapColumn(validity.as_ref()));
                stack.push(Step::Enter(data));
            }
        }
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
                            IrData::FixedSizeList {
                                size,
                                child,
                                offset,
                                len,
                            } => (
                                WrapKind::FixedSizeList {
                                    size: *size,
                                    offset: *offset,
                                    len: *len,
                                },
                                child,
                            ),
                            _ => unreachable!("matched single-child container above"),
                        };
                        stack.push(Step::Wrap(kind));
                        push_child(&mut stack, child);
                    }
                    IrData::Struct {
                        fields,
                        offset,
                        len,
                    } => {
                        stack.push(Step::Struct {
                            count: fields.len(),
                            offset: *offset,
                            len: *len,
                        });
                        for child in fields.iter().rev() {
                            push_child(&mut stack, child);
                        }
                    }
                    _ => unreachable!("leaf variants handled above"),
                }
            }
            Step::PushNull(len) => cols.push(IrColumn(IrColumnRepr::Null(len))),
            Step::WrapColumn(validity) => {
                let data = nodes.pop().expect("child data built");
                cols.push(IrColumn(IrColumnRepr::Data {
                    validity: validity.cloned(),
                    data,
                }));
            }
            Step::Wrap(kind) => {
                let child = Box::new(cols.pop().expect("container child built"));
                nodes.push(match kind {
                    WrapKind::List(offsets) => IrData::List { offsets, child },
                    WrapKind::LargeList(offsets) => IrData::LargeList { offsets, child },
                    WrapKind::ListView(ranges) => IrData::ListView { ranges, child },
                    WrapKind::LargeListView(ranges) => IrData::LargeListView { ranges, child },
                    WrapKind::FixedSizeList { size, offset, len } => IrData::FixedSizeList {
                        size,
                        child,
                        offset,
                        len,
                    },
                });
            }
            Step::Struct { count, offset, len } => {
                let start = cols.len() - count;
                let fields = cols.split_off(start);
                nodes.push(IrData::Struct {
                    fields,
                    offset,
                    len,
                });
            }
        }
    }

    nodes.pop().expect("root data built")
}

/// An owned column tree representing either a bufferless all-null column or a
/// self-windowed [`IrData`] payload paired with optional row [`Validity`].
pub struct IrColumn(IrColumnRepr);

impl fmt::Debug for IrColumn {
    #[inline(never)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrColumn")
            .field("data", self.data())
            .field("offset", &self.offset())
            .field("len", &self.len())
            .field("validity", &self.validity())
            .finish()
    }
}

impl Clone for IrColumn {
    #[inline]
    fn clone(&self) -> Self {
        match &self.0 {
            IrColumnRepr::Null(len) => Self(IrColumnRepr::Null(*len)),
            IrColumnRepr::Data { validity, data } => {
                let data = data.clone_leaf().unwrap_or_else(|| clone_nested_data(data));
                Self(IrColumnRepr::Data {
                    validity: validity.clone(),
                    data,
                })
            }
        }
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
    /// Builds a column from `data`, narrowed to `offset..offset + len`, paired
    /// with optional `validity`.
    ///
    /// Every non-`Null` payload is self-windowed in place. For [`IrData::Null`],
    /// `validity` must be `None` and the column is stored in the bufferless
    /// null representation. For [`IrData::Dict`], `validity` is lifted directly
    /// onto the column and any unchecked dictionary keys are verified against
    /// it.
    ///
    /// # Errors
    ///
    /// Returns an error if the row window overflows or exceeds backing buffer
    /// or child lengths, if `validity` has a mismatched length, if `validity`
    /// is supplied for [`IrData::Null`], or if any active dictionary key is out
    /// of range.
    pub fn try_new(
        data: IrData,
        offset: usize,
        len: usize,
        validity: Option<Validity>,
    ) -> Result<Self> {
        check_validity_len(len, validity.as_ref())?;
        let data = match data {
            IrData::Null => {
                if validity.is_some() {
                    return Err(IrError::invalid("null column cannot carry validity"));
                }
                check_end("null column", offset, len, usize::MAX)?;
                return Ok(Self(IrColumnRepr::Null(len)));
            }
            IrData::Fixed {
                width,
                align_log2,
                values,
                offset: base,
                len: avail,
            } => {
                check_fixed_layout(width, align_log2, &values, base, avail)?;
                check_end("fixed column", offset, len, avail)?;
                IrData::Fixed {
                    width,
                    align_log2,
                    values,
                    offset: base + offset,
                    len,
                }
            }
            IrData::Boolean {
                values,
                offset: base,
                len: avail,
            } => {
                check_bit_range("boolean column", values.len(), base, avail)?;
                check_end("boolean column", offset, len, avail)?;
                IrData::Boolean {
                    values,
                    offset: base + offset,
                    len,
                }
            }
            IrData::Binary(leaf) => IrData::Binary(leaf.into_slice(offset, len)?),
            IrData::LargeBinary(leaf) => IrData::LargeBinary(leaf.into_slice(offset, len)?),
            IrData::Utf8(leaf) => IrData::Utf8(leaf.into_slice(offset, len)?),
            IrData::LargeUtf8(leaf) => IrData::LargeUtf8(leaf.into_slice(offset, len)?),
            IrData::BinaryView(leaf) => IrData::BinaryView(leaf.into_slice(offset, len)?),
            IrData::Utf8View(leaf) => IrData::Utf8View(leaf.into_slice(offset, len)?),
            IrData::List { offsets, child } => {
                let offsets = offsets.into_slice(offset, len)?;
                let last = offsets.last_usize();
                if last > child.len() {
                    return Err(IrError::row_range("list child", 0, last, child.len()));
                }
                IrData::List { offsets, child }
            }
            IrData::LargeList { offsets, child } => {
                let offsets = offsets.into_slice(offset, len)?;
                let last = offsets.last_usize();
                if last > child.len() {
                    return Err(IrError::row_range("large list child", 0, last, child.len()));
                }
                IrData::LargeList { offsets, child }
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
                IrData::ListView { ranges, child }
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
                IrData::LargeListView { ranges, child }
            }
            IrData::FixedSizeList {
                size,
                child,
                offset: base,
                len: avail,
            } => {
                check_scaled_end("fixed-size list child", base, avail, size, child.len())?;
                check_end("fixed-size list", offset, len, avail)?;
                IrData::FixedSizeList {
                    size,
                    child,
                    offset: base + offset,
                    len,
                }
            }
            IrData::Struct {
                fields,
                offset: base,
                len: avail,
            } => {
                let end = check_end("struct column", base, avail, usize::MAX)?;
                for child in &fields {
                    if end > child.len() {
                        return Err(IrError::row_range("struct child", base, avail, child.len()));
                    }
                }
                check_end("struct column", offset, len, avail)?;
                IrData::Struct {
                    fields,
                    offset: base + offset,
                    len,
                }
            }
            IrData::Dict(leaf) => {
                let mut leaf = leaf.into_slice(offset, len)?;
                leaf.ensure_keys_valid(validity.as_ref())?;
                IrData::Dict(leaf)
            }
        };
        Ok(Self(IrColumnRepr::Data { validity, data }))
    }

    /// Creates a `Null`-typed column of `len` rows with no buffers.
    #[inline]
    #[must_use]
    pub const fn from_null(len: usize) -> Self {
        Self(IrColumnRepr::Null(len))
    }

    /// Whether this column uses the bufferless `Null` representation.
    #[inline]
    #[must_use]
    pub const fn is_null_column(&self) -> bool {
        matches!(self.0, IrColumnRepr::Null(_))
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
        check_validity_len(len, validity.as_ref())?;
        check_bit_range("boolean column", bits.len(), offset, len)?;
        Ok(Self(IrColumnRepr::Data {
            validity,
            data: IrData::Boolean {
                values: IrBuf::from(bits),
                offset,
                len,
            },
        }))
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
        check_validity_len(len, validity.as_ref())?;
        check_fixed_layout(width, align_log2, &raw, offset, len)?;
        Ok(Self(IrColumnRepr::Data {
            validity,
            data: IrData::Fixed {
                width,
                align_log2,
                values: raw,
                offset,
                len,
            },
        }))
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
        let (width, align_log2) = fixed_layout_of(data_type)
            .ok_or_else(|| IrError::invalid("expected fixed-width IR type"))?;
        if width as usize != size_of::<T>() || align_log2 != align_log2_of::<T>() {
            return Err(IrError::invalid(
                "typed buffer layout does not match IR type",
            ));
        }
        Self::from_fixed(data_type, data.into_raw(), offset, len, validity)
    }

    /// Creates a dictionary column from a [`Dictionary`] payload and optional
    /// key-level `validity`.
    ///
    /// When `leaf` was validated across all slots (via [`Dictionary::try_new`]),
    /// no key rescan is performed. Otherwise active keys under `validity` are
    /// validated.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` length disagrees with `leaf.len()` or if
    /// any valid row's key exceeds `leaf.values().len()`.
    #[inline]
    pub fn from_dict(mut leaf: Dictionary, validity: Option<Validity>) -> Result<Self> {
        check_validity_len(leaf.len(), validity.as_ref())?;
        leaf.ensure_keys_valid(validity.as_ref())?;
        Ok(Self(IrColumnRepr::Data {
            validity,
            data: IrData::Dict(leaf),
        }))
    }

    /// Validates dictionary bounds and checks that every valid row's key under
    /// `validity` indexes `values`, storing `validity` directly on the returned
    /// column.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`],
    /// [`crate::IrErrorKind::LengthMismatch`], or [`crate::IrErrorKind::Invalid`].
    pub fn try_new_dict(
        keys: DictKeys,
        values: SharedDict,
        offset: usize,
        len: usize,
        validity: Option<Validity>,
    ) -> Result<Self> {
        let leaf = Dictionary::try_new_for_column(keys, values, offset, len, validity.as_ref())?;
        Ok(Self(IrColumnRepr::Data {
            validity,
            data: IrData::Dict(leaf),
        }))
    }

    /// Builds a dictionary column without re-checking key bounds in release
    /// builds.
    ///
    /// # Safety
    ///
    /// `offset + len <= keys.len()` must hold without overflow, `validity` (if
    /// `Some`) must have length `len`, and every valid row's key in
    /// `keys[offset..offset + len]` must satisfy
    /// `usize::try_from(k) < values.len()`.
    #[inline]
    #[must_use]
    #[expect(
        unsafe_code,
        reason = "unchecked constructor skips re-scanning caller-validated dictionary keys"
    )]
    pub unsafe fn from_dict_unchecked(
        keys: DictKeys,
        values: SharedDict,
        offset: usize,
        len: usize,
        validity: Option<Validity>,
    ) -> Self {
        debug_assert!(
            Dictionary::validate(&keys, &values, offset, len, validity.as_ref()).is_ok(),
            "IrColumn::from_dict_unchecked precondition violated"
        );
        let leaf = Dictionary {
            keys,
            values,
            offset,
            len,
            all_keys_in_bounds: validity.is_none() || len == 0,
        };
        Self(IrColumnRepr::Data {
            validity,
            data: IrData::Dict(leaf),
        })
    }

    #[inline]
    pub(crate) const fn from_dict_sealed(leaf: Dictionary, validity: Option<Validity>) -> Self {
        Self(IrColumnRepr::Data {
            validity,
            data: IrData::Dict(leaf),
        })
    }

    /// Creates a 32-bit binary column.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` has a different length than `leaf`.
    #[inline]
    pub fn from_binary(leaf: BinaryValues<i32>, validity: Option<Validity>) -> Result<Self> {
        check_validity_len(leaf.len(), validity.as_ref())?;
        Ok(Self(IrColumnRepr::Data {
            validity,
            data: IrData::Binary(leaf),
        }))
    }

    /// Creates a 64-bit binary column.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` has a different length than `leaf`.
    #[inline]
    pub fn from_large_binary(leaf: BinaryValues<i64>, validity: Option<Validity>) -> Result<Self> {
        check_validity_len(leaf.len(), validity.as_ref())?;
        Ok(Self(IrColumnRepr::Data {
            validity,
            data: IrData::LargeBinary(leaf),
        }))
    }

    /// Creates a 32-bit UTF-8 column.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` has a different length than `leaf`.
    #[inline]
    pub fn from_utf8(leaf: Utf8Values<i32>, validity: Option<Validity>) -> Result<Self> {
        check_validity_len(leaf.len(), validity.as_ref())?;
        Ok(Self(IrColumnRepr::Data {
            validity,
            data: IrData::Utf8(leaf),
        }))
    }

    /// Creates a 64-bit UTF-8 column.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` has a different length than `leaf`.
    #[inline]
    pub fn from_large_utf8(leaf: Utf8Values<i64>, validity: Option<Validity>) -> Result<Self> {
        check_validity_len(leaf.len(), validity.as_ref())?;
        Ok(Self(IrColumnRepr::Data {
            validity,
            data: IrData::LargeUtf8(leaf),
        }))
    }

    /// Creates a binary-view column.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` has a different length than `leaf`.
    #[inline]
    pub fn from_binary_view(leaf: BinaryViews, validity: Option<Validity>) -> Result<Self> {
        check_validity_len(leaf.len(), validity.as_ref())?;
        Ok(Self(IrColumnRepr::Data {
            validity,
            data: IrData::BinaryView(leaf),
        }))
    }

    /// Creates a UTF-8-view column.
    ///
    /// # Errors
    ///
    /// Returns an error if `validity` has a different length than `leaf`.
    #[inline]
    pub fn from_utf8_view(leaf: Utf8Views, validity: Option<Validity>) -> Result<Self> {
        check_validity_len(leaf.len(), validity.as_ref())?;
        Ok(Self(IrColumnRepr::Data {
            validity,
            data: IrData::Utf8View(leaf),
        }))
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
        check_validity_len(len, validity.as_ref())?;
        check_scaled_end("fixed-size list child", offset, len, size, child.len())?;
        Ok(Self(IrColumnRepr::Data {
            validity,
            data: IrData::FixedSizeList {
                size,
                child: Box::new(child),
                offset,
                len,
            },
        }))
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
        check_validity_len(len, validity.as_ref())?;
        let end = check_end("struct column", offset, len, usize::MAX)?;
        for child in &children {
            if end > child.len() {
                return Err(IrError::row_range("struct child", offset, len, child.len()));
            }
        }
        Ok(Self(IrColumnRepr::Data {
            validity,
            data: IrData::Struct {
                fields: children,
                offset,
                len,
            },
        }))
    }

    /// Borrows the underlying [`IrData`].
    #[inline]
    #[must_use]
    pub const fn data(&self) -> &IrData {
        match &self.0 {
            IrColumnRepr::Null(_) => &NULL_DATA,
            IrColumnRepr::Data { data, .. } => data,
        }
    }

    /// Borrows this column's active row window as `&[T]` when its payload is
    /// [`IrData::Fixed`] matching `T`'s physical layout.
    ///
    /// Checks physical layout `(size_of::<T>(), align_of::<T>())` only; callers
    /// distinguishing nominal types that share a representation must match the
    /// column's [`IrType`] separately.
    #[inline]
    #[must_use]
    pub fn as_scalar_slice<T: Scalar>(&self) -> Option<&[T]> {
        self.data().as_scalar_slice::<T>()
    }

    /// Borrows `(element_width, window_bytes)` covering this column's active
    /// row window when its payload is [`IrData::Fixed`].
    #[inline]
    #[must_use]
    pub fn as_fixed_bytes(&self) -> Option<(usize, &[u8])> {
        self.data().as_fixed_bytes()
    }

    /// Starting element offset carried by the payload (`0` for `Null` and for
    /// variants whose inner leaf descriptor holds slicing directly).
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        match &self.0 {
            IrColumnRepr::Null(_) => 0,
            IrColumnRepr::Data { data, .. } => data.offset(),
        }
    }

    /// Number of logical rows in this column.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        match &self.0 {
            IrColumnRepr::Null(len) => *len,
            IrColumnRepr::Data { data, .. } => data.len(),
        }
    }

    /// Whether this column has zero logical rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Optional validity bitmap covering `0..self.len()` (always `None` for
    /// `Null` columns).
    #[inline]
    #[must_use]
    pub const fn validity(&self) -> Option<&Validity> {
        match &self.0 {
            IrColumnRepr::Null(_) => None,
            IrColumnRepr::Data { validity, .. } => validity.as_ref(),
        }
    }

    /// Borrows the optional validity window as a [`BitSlice`].
    #[inline]
    #[must_use]
    pub fn mask(&self) -> Option<BitSlice<'_>> {
        self.validity().map(Validity::mask)
    }

    /// Whether row `index` is valid (always `false` past the end or for `Null`).
    #[inline]
    #[must_use]
    pub fn is_valid(&self, index: usize) -> bool {
        match &self.0 {
            IrColumnRepr::Null(_) => false,
            IrColumnRepr::Data { validity, data } => {
                index < data.len() && validity.as_ref().is_none_or(|v| v.is_valid(index))
            }
        }
    }

    /// Exact number of null rows in this column (not inspecting child or
    /// dictionary value nulls).
    #[inline]
    #[must_use]
    pub fn null_count(&self) -> usize {
        match &self.0 {
            IrColumnRepr::Null(len) => *len,
            IrColumnRepr::Data { validity, .. } => {
                validity.as_ref().map_or(0, Validity::null_count)
            }
        }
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
                IrData::Boolean { values, .. } => f(values.as_raw()),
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
                IrData::Struct { fields, .. } => {
                    stack.extend(fields.iter().rev());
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

    fn drain_slots(mut self, f: &mut impl FnMut(PoolSlot, RawBuf) -> bool) {
        fn drain_offsets<O: Offset + Scalar>(
            leaf: BinaryValues<O>,
            f: &mut impl FnMut(PoolSlot, RawBuf) -> bool,
        ) {
            let (offs, vals) = leaf.into_parts();
            let (buf, _, _) = offs.into_parts();
            f(PoolSlot::Primary, buf.into_raw());
            f(PoolSlot::Data, vals);
        }
        fn drain_views(leaf: BinaryViews, f: &mut impl FnMut(PoolSlot, RawBuf) -> bool) {
            let (views, slabs, _, _) = leaf.into_parts();
            f(PoolSlot::Primary, views.into_raw());
            for slab in slabs {
                if f(PoolSlot::ViewSlab, slab) {
                    break;
                }
            }
        }
        let IrColumnRepr::Data { validity, data } =
            mem::replace(&mut self.0, IrColumnRepr::Null(0))
        else {
            return;
        };
        match data {
            IrData::Fixed { values, .. } => {
                f(PoolSlot::Primary, values);
            }
            IrData::Boolean { values, .. } => {
                f(PoolSlot::Primary, values.into_raw());
            }
            IrData::Binary(leaf) => drain_offsets(leaf, f),
            IrData::LargeBinary(leaf) => drain_offsets(leaf, f),
            IrData::Utf8(leaf) => drain_offsets(leaf.into_binary(), f),
            IrData::LargeUtf8(leaf) => drain_offsets(leaf.into_binary(), f),
            IrData::BinaryView(leaf) => drain_views(leaf, f),
            IrData::Utf8View(leaf) => drain_views(leaf.into_binary(), f),
            IrData::Dict(leaf) => {
                let (_, dict, _, _) = leaf.into_parts();
                drop(dict);
            }
            IrData::Null => unreachable!("IrColumnRepr::Data never holds IrData::Null"),
            container => drop_nested_data(container),
        }
        if let Some(v) = validity {
            let (bits, _, _, _) = v.into_parts();
            f(PoolSlot::Validity, bits);
        }
    }

    /// Moves out `(data, offset, len, validity)` without copying or promoting.
    ///
    /// For [`IrData::Dict`], key-level validity is returned in the tuple's
    /// fourth element, matching every other non-`Null` variant.
    #[inline]
    #[must_use]
    pub fn into_parts(mut self) -> (IrData, usize, usize, Option<Validity>) {
        match mem::replace(&mut self.0, IrColumnRepr::Null(0)) {
            IrColumnRepr::Null(len) => (IrData::Null, 0, len, None),
            IrColumnRepr::Data { validity, data } => {
                let offset = data.offset();
                let len = data.len();
                (data, offset, len, validity)
            }
        }
    }

    /// Narrows the column window by value in O(1) without promoting unshared
    /// buffers or popcounting strict validity slices.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `[start, start + len)`
    /// exceeds `self.len()`.
    pub fn into_slice(mut self, start: usize, len: usize) -> Result<Self> {
        let cur_len = self.len();
        if start.checked_add(len).is_none_or(|end| end > cur_len) {
            return Err(IrError::row_range("column slice", start, len, cur_len));
        }
        if start == 0 && len == cur_len {
            return Ok(self);
        }
        match mem::replace(&mut self.0, IrColumnRepr::Null(0)) {
            IrColumnRepr::Null(_) => Ok(Self(IrColumnRepr::Null(len))),
            IrColumnRepr::Data { validity, data } => {
                let validity = match validity {
                    Some(v) => v.into_slice_lazy(start, len)?,
                    None => None,
                };
                let data = match data {
                    IrData::Null => unreachable!("IrColumnRepr::Data never holds IrData::Null"),
                    IrData::Boolean { values, offset, .. } => IrData::Boolean {
                        values,
                        offset: offset + start,
                        len,
                    },
                    IrData::Fixed {
                        width,
                        align_log2,
                        values,
                        offset,
                        ..
                    } => IrData::Fixed {
                        width,
                        align_log2,
                        values,
                        offset: offset + start,
                        len,
                    },
                    IrData::Binary(leaf) => IrData::Binary(leaf.into_slice(start, len)?),
                    IrData::LargeBinary(leaf) => IrData::LargeBinary(leaf.into_slice(start, len)?),
                    IrData::Utf8(leaf) => IrData::Utf8(leaf.into_slice(start, len)?),
                    IrData::LargeUtf8(leaf) => IrData::LargeUtf8(leaf.into_slice(start, len)?),
                    IrData::BinaryView(leaf) => IrData::BinaryView(leaf.into_slice(start, len)?),
                    IrData::Utf8View(leaf) => IrData::Utf8View(leaf.into_slice(start, len)?),
                    IrData::List { offsets, child } => IrData::List {
                        offsets: offsets.into_slice(start, len)?,
                        child,
                    },
                    IrData::LargeList { offsets, child } => IrData::LargeList {
                        offsets: offsets.into_slice(start, len)?,
                        child,
                    },
                    IrData::ListView { ranges, child } => IrData::ListView {
                        ranges: ranges.into_slice(start, len)?,
                        child,
                    },
                    IrData::LargeListView { ranges, child } => IrData::LargeListView {
                        ranges: ranges.into_slice(start, len)?,
                        child,
                    },
                    IrData::FixedSizeList {
                        size,
                        child,
                        offset,
                        ..
                    } => IrData::FixedSizeList {
                        size,
                        child,
                        offset: offset + start,
                        len,
                    },
                    IrData::Struct { fields, offset, .. } => IrData::Struct {
                        fields,
                        offset: offset + start,
                        len,
                    },
                    IrData::Dict(leaf) => IrData::Dict(leaf.into_slice(start, len)?),
                };
                Ok(Self(IrColumnRepr::Data { validity, data }))
            }
        }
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
        let cur_len = self.len();
        if start.checked_add(len).is_none_or(|end| end > cur_len) {
            return Err(IrError::row_range("column slice", start, len, cur_len));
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
        let cur_len = self.len();
        if mid > cur_len {
            return Err(IrError::row_range("column split", mid, 0, cur_len));
        }
        let tail = self.slice(mid, cur_len - mid)?;
        let head = self.into_slice(0, mid)?;
        Ok((head, tail))
    }

    /// Intersects this column's validity monotonically with `mask`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::LengthMismatch`] if `mask.len() != self.len()`.
    /// For `Null` columns, the column stays `Null` without attaching a bitmap.
    pub fn and_mask(mut self, mask: BitSlice<'_>) -> Result<Self> {
        let cur_len = self.len();
        if mask.len() != cur_len {
            return Err(IrError::length_mismatch(
                "column validity",
                cur_len,
                mask.len(),
            ));
        }
        let IrColumnRepr::Data { validity, .. } = &mut self.0 else {
            return Ok(self);
        };
        *validity = Validity::and_mask_opt(validity.take(), mask)?;
        Ok(self)
    }

    /// Intersects this column's validity with an owned [`Validity`],
    /// taking ownership without copying when the column currently has no root
    /// null bitmap.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::LengthMismatch`] if `other.len() != self.len()`.
    /// For `Null` columns, the column stays `Null` without attaching a bitmap.
    pub fn and_validity(mut self, other: Validity) -> Result<Self> {
        let cur_len = self.len();
        if other.len() != cur_len {
            return Err(IrError::length_mismatch(
                "column validity",
                cur_len,
                other.len(),
            ));
        }
        let IrColumnRepr::Data { validity, .. } = &mut self.0 else {
            return Ok(self);
        };
        *validity = match validity.take() {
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

impl BufPool {
    /// Consumes `col` and reclaims its uniquely owned leaf buffers into
    /// `column`'s typed pool slots.
    pub fn recycle_column(&mut self, column: usize, col: IrColumn) {
        col.drain_slots(&mut |slot, raw| self.try_recycle_slot(column, slot, raw));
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
            | (IrType::Boolean, IrData::Boolean { .. })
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
            Self::Ref(col) => col.data(),
            Self::Mut(col) => col.data(),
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
            Self::Mut(col) => match &mut col.0 {
                IrColumnRepr::Null(len) if *len > 0 => Err(unexpected_nulls()),
                IrColumnRepr::Null(_) => Ok(()),
                IrColumnRepr::Data { validity, data } => {
                    *validity = validity.take().and_then(Validity::into_normalized);
                    if validity.is_some() {
                        Err(unexpected_nulls())
                    } else {
                        if let IrData::Dict(leaf) = data {
                            leaf.mark_all_keys_in_bounds();
                        }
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
                let IrColumnRepr::Data {
                    data: IrData::Struct { fields, .. },
                    ..
                } = &col.0
                else {
                    return Err(storage_mismatch());
                };
                let [key, val] = fields.as_slice() else {
                    return Err(storage_mismatch());
                };
                Ok((Self::Ref(key), Self::Ref(val)))
            }
            Self::Mut(col) => {
                let IrColumnRepr::Data {
                    data: IrData::Struct { fields, .. },
                    ..
                } = &mut col.0
                else {
                    return Err(storage_mismatch());
                };
                let [key, val] = fields.as_mut_slice() else {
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
                (
                    IrType::FixedSizeList(field, expected),
                    IrData::FixedSizeList { size, child, .. },
                ) => {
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
                (
                    IrType::Struct(fields),
                    IrData::Struct {
                        fields: children, ..
                    },
                ) => {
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
                step_children!(col.data(), ty, remaining, ColRef::Ref, iter, &mut stack);
            }
            ColRef::Mut(col) => match &mut col.0 {
                IrColumnRepr::Null(_) => return Err(storage_mismatch()),
                IrColumnRepr::Data { data, .. } => {
                    step_children!(data, ty, remaining, ColRef::Mut, iter_mut, &mut stack);
                }
            },
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let (raw, _, _) = sliced.data().as_fixed_raw().expect("expected fixed");
        assert_eq!(raw.as_bytes().as_ptr(), ptr.cast::<u8>());
        assert_eq!(sliced.data().as_scalar_slice::<i32>(), Some(&[20, 30][..]));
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
    fn dict_column_lifts_validity_onto_column() {
        let values = SharedDict::new(
            IrColumn::try_new(IrData::from_scalar(IrBuf::from_vec(vec![7, 8])), 0, 2, None)
                .unwrap(),
        );
        let validity = Validity::try_new(RawBuf::from_vec(vec![0b01_u8]), 0, 2).unwrap();
        let col = IrColumn::try_new_dict(
            DictKeys::U8(IrBuf::from_vec(vec![1, 99])),
            values.clone(),
            0,
            2,
            validity,
        )
        .unwrap();
        assert_eq!(col.null_count(), 1);
        assert!(col.is_valid(0));
        assert!(!col.is_valid(1));
        assert!(col.validity().is_some());
        let (data, offset, len, outer) = col.into_parts();
        assert_eq!((offset, len), (0, 2));
        assert!(outer.is_some());
        let IrData::Dict(inner) = data else {
            panic!("expected Dict");
        };
        assert_eq!(inner.values().id(), values.id());
        // Stripping validity off a dictionary with an out-of-range null slot key is rejected.
        assert!(IrColumn::from_dict(inner.clone(), None).is_err());
        assert!(IrColumn::from_dict(inner, outer).is_ok());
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
    fn null_column_is_bufferless_and_rejects_validity() {
        let null_col = IrColumn::from_null(4);
        assert!(null_col.is_null_column());
        assert_eq!(null_col.len(), 4);
        assert_eq!(null_col.offset(), 0);
        assert_eq!(null_col.null_count(), 4);
        assert!(null_col.validity().is_none());
        let sliced = null_col.into_slice(1, 2).unwrap();
        assert!(sliced.is_null_column());
        assert_eq!(sliced.len(), 2);

        let v = Validity::try_new(RawBuf::from_vec(vec![0_u8]), 0, 1).unwrap();
        assert!(IrColumn::try_new(IrData::Null, 0, 1, v.clone()).is_err());

        let values = SharedDict::new(
            IrColumn::try_new(IrData::from_scalar(IrBuf::from_vec(vec![1])), 0, 1, None).unwrap(),
        );
        let leaf =
            Dictionary::try_new(DictKeys::U8(IrBuf::from_vec(vec![0])), values, 0, 1).unwrap();
        let dict_with_validity = IrColumn::from_dict(leaf, v).unwrap();
        assert_eq!(dict_with_validity.null_count(), 1);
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
                    offset: 0,
                    len: 0,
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
                    offset: 0,
                    len: 0,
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
                    offset: 0,
                    len: 0,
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
            offset: 0,
            len: 1,
        };
        assert!(unaligned_data.as_scalar_slice::<i32>().is_none());
        assert!(IrColumn::try_new(unaligned_data, 0, 1, None).is_err());

        let partial_raw = RawBuf::from_vec(vec![0_u32; 2]).slice(0..6);
        let partial_data = IrData::Fixed {
            width: 4,
            align_log2: 2,
            values: partial_raw,
            offset: 0,
            len: 1,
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

    #[test]
    fn from_typed_validates_width_and_alignment() {
        assert!(
            IrColumn::from_typed(&IrType::Utf8, IrBuf::from_vec(vec![0_u8; 4]), 0, 1, None)
                .is_err()
        );
        assert!(
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![0_i32; 2]), 0, 1, None)
                .is_err()
        );
        assert!(IrColumn::from_typed(&IrType::Int64, IrBuf::<i32>::empty(), 0, 0, None).is_err());
        assert!(
            IrColumn::from_typed(
                &IrType::FixedSizeBinary(4),
                IrBuf::from_vec(vec![0_i32; 2]),
                0,
                1,
                None,
            )
            .is_err()
        );
        if align_log2_of::<DayTime>() != align_log2_of::<i64>() {
            assert!(
                IrColumn::from_typed(
                    &IrType::Int64,
                    IrBuf::from_vec(vec![DayTime::default(); 2]),
                    0,
                    1,
                    None,
                )
                .is_err()
            );
        }
        let ok = IrColumn::from_typed(&IrType::Int32, IrBuf::from_vec(vec![1_i32, 2]), 0, 2, None)
            .unwrap();
        assert_eq!(ok.as_scalar_slice::<i32>(), Some(&[1, 2][..]));
        let same_layout = IrColumn::from_typed(
            &IrType::Float32,
            IrBuf::from_vec(vec![0_u32; 2]),
            0,
            2,
            None,
        )
        .unwrap();
        assert_eq!(same_layout.as_scalar_slice::<u32>(), Some(&[0, 0][..]));
    }

    #[test]
    fn check_key_slice_validates_bounds_and_nullable_sentinels() {
        use crate::error::IrErrorKind;

        for len in [0usize, 1, 15, 16, 17, 33] {
            let signed: Vec<i32> = (0..len).map(|i| (i % 5) as i32).collect();
            assert!(check_key_slice(&signed, None, 5).is_ok());
            let unsigned: Vec<u16> = (0..len).map(|i| (i % 5) as u16).collect();
            assert!(check_key_slice(&unsigned, None, 5).is_ok());
        }

        // Empty dictionary accepts empty keys or all-null keys, rejects valid rows.
        assert!(check_key_slice::<i32>(&[], None, 0).is_ok());
        let all_null = Validity::try_new(RawBuf::from_vec(vec![0u8]), 0, 4).unwrap();
        assert!(check_key_slice(&[-1i32, 99, 0, i32::MIN], all_null.as_ref(), 0).is_ok());
        assert!(matches!(
            check_key_slice(&[0u8], None, 0).unwrap_err().kind(),
            IrErrorKind::Invalid("dictionary key exceeds dictionary length")
        ));

        // dict_len exceeding type max: unsigned passes unconditionally, signed rejects negatives.
        assert!(check_key_slice(&[0u8, 127, 255], None, 256).is_ok());
        assert!(check_key_slice(&[0i8, 1, 127], None, 128).is_ok());
        let mut signed_bytes = vec![127i8; 20];
        signed_bytes[17] = -1;
        assert!(matches!(
            check_key_slice(&signed_bytes, None, 128)
                .unwrap_err()
                .kind(),
            IrErrorKind::Invalid("dictionary key is negative or exceeds usize")
        ));

        // Out-of-bounds and negative positions across the 16-lane chunk boundary.
        for pos in [0usize, 15, 16, 17, 32] {
            let mut neg = vec![0i32; 34];
            neg[pos] = -1;
            assert!(matches!(
                check_key_slice(&neg, None, 4).unwrap_err().kind(),
                IrErrorKind::Invalid("dictionary key is negative or exceeds usize")
            ));

            let mut oob = vec![0i32; 34];
            oob[pos] = 4;
            assert!(matches!(
                check_key_slice(&oob, None, 4).unwrap_err().kind(),
                IrErrorKind::Invalid("dictionary key exceeds dictionary length")
            ));

            // Error precedence matches sequential scan order.
            if pos > 0 {
                let mut both = vec![0i32; 34];
                both[0] = 4;
                both[pos] = -1;
                assert!(matches!(
                    check_key_slice(&both, None, 4).unwrap_err().kind(),
                    IrErrorKind::Invalid("dictionary key exceeds dictionary length")
                ));
            }
        }

        // Nullable column allows sentinel keys in null slots and flags invalid valid slots.
        let mut mask_bytes = vec![0xFFu8; 3];
        mask_bytes[2] &= !(1 << 1); // row 17 is null
        let validity = Validity::try_new(RawBuf::from_vec(mask_bytes), 0, 20).unwrap();
        let mut keys = vec![2i64; 20];
        keys[17] = -7;
        assert!(check_key_slice(&keys, validity.as_ref(), 4).is_ok());
        keys[18] = -3;
        assert!(matches!(
            check_key_slice(&keys, validity.as_ref(), 4)
                .unwrap_err()
                .kind(),
            IrErrorKind::Invalid("dictionary key is negative or exceeds usize")
        ));
        keys[18] = 4;
        assert!(matches!(
            check_key_slice(&keys, validity.as_ref(), 4)
                .unwrap_err()
                .kind(),
            IrErrorKind::Invalid("dictionary key exceeds dictionary length")
        ));
    }
}
