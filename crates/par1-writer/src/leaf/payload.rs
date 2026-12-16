//! Closed two-tier normalized leaf payload consumed by column encoders.
//!
//! By the time a leaf reaches [`crate::ColumnEncoder`], nested containers,
//! `RunEndEncoded` layers, nested dictionaries, and non-`u32` dictionary keys
//! have all been eliminated by leaf shredding. Every leaf holds either
//! [`LeafPayload::Null`], flat contiguous buffers ([`FlatLeafValues`]), or a
//! single `u32`-keyed dictionary referencing flat contiguous values.

use std::sync::Arc;

use par1_format::errors::Result;
use par1_ir::buffer::DictId;
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::column::Scalar;
use par1_ir::levels::Levels;
use par1_ir::schema::IrType;
use par1_ir::{Mask, Validity};

use crate::column::input::invalid;

/// Contiguous payload buffers of a non-dictionary, non-null write leaf.
#[derive(Debug, Clone)]
pub enum FlatLeafValues {
    /// Packed LSB-first boolean bitmap bytes.
    Bool(RawBuf),
    /// Fixed-width native-endian scalar or opaque byte elements.
    Fixed {
        /// Element width in bytes.
        width: u32,
        /// Backing contiguous bytes.
        data: RawBuf,
    },
    /// 32-bit offset-delimited binary or UTF-8 bytes.
    Bytes32 {
        /// Signed 32-bit offsets.
        offsets: IrBuf<i32>,
        /// Contiguous payload bytes.
        values: RawBuf,
    },
    /// 64-bit offset-delimited binary or UTF-8 bytes.
    Bytes64 {
        /// Signed 64-bit offsets.
        offsets: IrBuf<i64>,
        /// Contiguous payload bytes.
        values: RawBuf,
    },
    /// 16-byte inline-or-referenced byte views and variadic backing slabs.
    ByteView {
        /// 16-byte view descriptors.
        views: IrBuf<u128>,
        /// Out-of-line data buffers indexed by long view entries.
        buffers: Box<[RawBuf]>,
    },
}

/// Non-recursive two-tier payload stored inside a [`WriteLeaf`].
#[derive(Debug, Clone)]
pub enum LeafPayload {
    /// Null-typed leaf carrying no value allocation (validity is all-null).
    Null,
    /// Directly encoded flat values.
    Flat(FlatLeafValues),
    /// Single-level dictionary with normalized `u32` keys over flat values.
    Dict {
        /// Normalized `u32` keys indexed from the enclosing leaf window.
        keys: IrBuf<u32>,
        /// Underlying un-nested dictionary values storage.
        values: FlatLeafValues,
        /// Starting logical slot within `values`.
        values_offset: usize,
        /// Number of logical slots within `values`.
        values_len: usize,
        /// Optional validity bitmap of the dictionary values table.
        values_validity: Option<Validity>,
        /// Monotonic identity when sourced from a `SharedDict`; `None` for
        /// external adapters (which match by `AllocId` and slice window).
        dict_id: Option<DictId>,
    },
}

/// Immutable normalized leaf values pinned across open encoder pages.
#[derive(Debug, Clone)]
pub(crate) struct LeafColumnData {
    payload: LeafPayload,
    offset: usize,
    len: usize,
    validity: Option<Validity>,
}

impl LeafColumnData {
    pub(crate) const fn new(
        payload: LeafPayload,
        offset: usize,
        len: usize,
        validity: Option<Validity>,
    ) -> Self {
        Self {
            payload,
            offset,
            len,
            validity,
        }
    }

    pub(crate) fn null(len: usize) -> Result<Self> {
        let validity = Validity::all_null(len)?;
        Ok(Self {
            payload: LeafPayload::Null,
            offset: 0,
            len,
            validity,
        })
    }

    #[inline]
    pub(crate) const fn offset(&self) -> usize {
        self.offset
    }

    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) const fn is_keyed(&self) -> bool {
        matches!(self.payload, LeafPayload::Dict { .. })
    }

    #[inline]
    pub(crate) fn validity(&self) -> Option<Mask<'_>> {
        self.validity.as_ref().map(Validity::mask)
    }

    #[inline]
    pub(crate) fn as_flat(&self) -> Result<FlatValuesView<'_>> {
        match &self.payload {
            LeafPayload::Flat(values) => Ok(FlatValuesView {
                values,
                offset: self.offset,
                len: self.len,
                validity: self.validity.as_ref(),
                dict_id: None,
                is_null: false,
            }),
            LeafPayload::Null => {
                static EMPTY_NULL: FlatLeafValues = FlatLeafValues::Fixed {
                    width: 4,
                    data: RawBuf::empty(),
                };
                Ok(FlatValuesView {
                    values: &EMPTY_NULL,
                    offset: 0,
                    len: self.len,
                    validity: self.validity.as_ref(),
                    dict_id: None,
                    is_null: true,
                })
            }
            LeafPayload::Dict { .. } => Err(invalid("flat leaf values")),
        }
    }

    #[inline]
    pub(crate) fn as_keyed(&self) -> Option<KeyedLeafView<'_>> {
        match &self.payload {
            LeafPayload::Dict {
                keys,
                values,
                values_offset,
                values_len,
                values_validity,
                dict_id,
            } => Some(KeyedLeafView {
                keys: &keys.as_slice()[self.offset..self.offset + self.len],
                values: FlatValuesView {
                    values,
                    offset: *values_offset,
                    len: *values_len,
                    validity: values_validity.as_ref(),
                    dict_id: *dict_id,
                    is_null: false,
                },
                nulls: self.validity(),
            }),
            _ => None,
        }
    }
}

/// Borrowed view of flat leaf values (either a flat leaf or a dictionary table).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlatValuesView<'a> {
    values: &'a FlatLeafValues,
    offset: usize,
    len: usize,
    validity: Option<&'a Validity>,
    dict_id: Option<DictId>,
    is_null: bool,
}

impl<'a> FlatValuesView<'a> {
    #[inline]
    pub(crate) const fn values(&self) -> &'a FlatLeafValues {
        self.values
    }

    #[inline]
    pub(crate) const fn offset(&self) -> usize {
        self.offset
    }

    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) const fn is_null_placeholder(&self) -> bool {
        self.is_null
    }

    #[inline]
    pub(crate) const fn validity_obj(&self) -> Option<&'a Validity> {
        self.validity
    }

    #[inline]
    pub(crate) fn validity(&self) -> Option<Mask<'a>> {
        self.validity.map(Validity::mask)
    }

    #[inline]
    pub(crate) const fn dict_id(&self) -> Option<DictId> {
        self.dict_id
    }

    #[inline]
    pub(crate) fn as_bool_raw(&self) -> Result<&'a RawBuf> {
        match self.values {
            FlatLeafValues::Bool(raw) => Ok(raw),
            _ => Err(invalid("Boolean")),
        }
    }

    #[inline]
    pub(crate) fn as_fixed(&self) -> Result<(usize, &'a RawBuf)> {
        if self.is_null {
            return Err(invalid("fixed-width values"));
        }
        match self.values {
            FlatLeafValues::Fixed { width, data, .. } => Ok((*width as usize, data)),
            _ => Err(invalid("fixed-width values")),
        }
    }

    /// Borrows the raw backing buffer for native scalar `T` after checking
    /// width, covered byte range, alignment, and `is_null_placeholder`.
    #[inline]
    pub(crate) fn as_scalar_raw<T: Scalar>(
        &self,
        expected_name: &'static str,
    ) -> Result<&'a RawBuf> {
        if self.is_null {
            if size_of::<T>() != 4 {
                return Err(invalid(expected_name));
            }
            static EMPTY: RawBuf = RawBuf::empty();
            return Ok(&EMPTY);
        }
        match self.values {
            FlatLeafValues::Fixed { width, data } if *width as usize == size_of::<T>() => {
                if self.len != 0 {
                    let needed = self
                        .offset
                        .checked_add(self.len)
                        .and_then(|end| end.checked_mul(size_of::<T>()))
                        .ok_or_else(|| invalid(expected_name))?;
                    let bytes = data.as_bytes();
                    if bytes.len() < needed || bytes.as_ptr().align_offset(align_of::<T>()) != 0 {
                        return Err(invalid(expected_name));
                    }
                }
                Ok(data)
            }
            _ => Err(invalid(expected_name)),
        }
    }

    /// Borrows the windowed slice of native scalar `T` (empty when `len == 0`
    /// or `is_null_placeholder()`).
    #[inline]
    pub(crate) fn as_scalar_slice<T: Scalar>(
        &self,
        expected_name: &'static str,
    ) -> Result<&'a [T]> {
        let raw = self.as_scalar_raw::<T>(expected_name)?;
        if self.len == 0 || self.is_null {
            return Ok(&[]);
        }
        let end = self
            .offset
            .checked_add(self.len)
            .ok_or_else(|| invalid(expected_name))?;
        // SAFETY: `T: Scalar` is sealed to padding-free native types valid for
        // any bit pattern.
        let (head, mid, _) = unsafe { raw.as_bytes().align_to::<T>() };
        if !head.is_empty() {
            return Err(invalid(expected_name));
        }
        mid.get(self.offset..end)
            .ok_or_else(|| invalid(expected_name))
    }
}

/// Borrowed view of a normalized `u32`-keyed dictionary leaf.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KeyedLeafView<'a> {
    pub(crate) keys: &'a [u32],
    pub(crate) values: FlatValuesView<'a>,
    pub(crate) nulls: Option<Mask<'a>>,
}

/// One normalized Parquet leaf column ready for [`crate::ColumnEncoder`].
///
/// Shares only its own backing payload buffers across open pages (never
/// sibling columns) and optionally carries definition and repetition
/// [`Levels`] for nested inputs.
#[derive(Debug, Clone)]
pub struct WriteLeaf {
    pub(crate) data: Arc<LeafColumnData>,
    pub(crate) data_type: IrType,
    pub(crate) levels: Option<Arc<Levels>>,
    pub(crate) error: Option<String>,
    pub(crate) error_rows: usize,
}

impl WriteLeaf {
    pub(crate) fn new(
        data: LeafColumnData,
        data_type: IrType,
        levels: Option<Arc<Levels>>,
    ) -> Self {
        Self {
            data: Arc::new(data),
            data_type,
            levels,
            error: None,
            error_rows: 0,
        }
    }

    pub(crate) fn deferred_error(data_type: IrType, rows: usize, message: String) -> Self {
        let data = LeafColumnData::new(LeafPayload::Null, 0, 0, None);
        Self {
            data: Arc::new(data),
            data_type,
            levels: None,
            error: Some(message),
            error_rows: rows,
        }
    }

    /// Top-level row count represented by this leaf.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        if self.error.is_some() {
            return self.error_rows;
        }
        self.levels.as_deref().map_or(self.data.len, Levels::rows)
    }

    /// Whether this leaf spans zero top-level rows.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Normalized two-tier payload of this leaf.
    #[inline]
    #[must_use]
    pub fn payload(&self) -> &LeafPayload {
        &self.data.payload
    }

    /// Starting element index inside [`Self::payload`].
    #[inline]
    #[must_use]
    pub fn offset(&self) -> usize {
        self.data.offset
    }

    /// Logical slot count inside [`Self::payload`].
    #[inline]
    #[must_use]
    pub fn value_len(&self) -> usize {
        self.data.len
    }

    /// Optional validity bitmap of this leaf's payload slots.
    #[inline]
    #[must_use]
    pub fn validity(&self) -> Option<&Validity> {
        self.data.validity.as_ref()
    }

    /// Source logical [`IrType`] before dictionary/run-end normalization.
    #[inline]
    #[must_use]
    pub fn data_type(&self) -> &IrType {
        &self.data_type
    }

    /// Definition and repetition levels for a nested leaf, or `None` when flat.
    #[inline]
    #[must_use]
    pub fn levels(&self) -> Option<&Arc<Levels>> {
        self.levels.as_ref()
    }

    /// Deferred required-field null error recorded when shredding in deferred mode.
    #[inline]
    #[must_use]
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    #[inline]
    pub(crate) fn data(&self) -> &Arc<LeafColumnData> {
        &self.data
    }
}
