//! Built-in [`ColumnReader`] implementations over borrowed [`IrColumn`]s.
//!
//! Each reader resolves its column's physical representation (offsets, byte
//! views, dictionaries, slicing, and checked decimal widths) once in
//! [`ParquetValueRead::bind`], so per-row reads only index into slices and
//! validity masks.

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasher, Hash};
use std::marker::PhantomData;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::get_bit;
use par1_ir::column::{IrBuf, IrData, Offsets, Scalar};
use par1_ir::schema::{IrField, IrType};
use par1_ir::{IrColumn, IrNulls, Mask};

use crate::{ColumnReader, ParquetListElement, ParquetValueRead};

pub(super) fn type_mismatch(field: &IrField, expected: &str) -> ParquetError {
    ParquetError::invalid_input(format!(
        "column {:?}: cannot read {} as {expected}",
        field.name(),
        field.data_type()
    ))
}

fn unexpected_null(name: &str, index: usize) -> ParquetError {
    ParquetError::invalid_input(format!("column {name:?}: unexpected NULL at row {index}"))
}

fn out_of_bounds(name: &str, index: usize, len: usize) -> ParquetError {
    ParquetError::invalid_input(format!(
        "column {name:?}: row {index} out of bounds for length {len}"
    ))
}

fn slice_window<'a, T: Scalar>(values: &'a IrBuf<T>, col: &IrColumn) -> Result<&'a [T]> {
    let slice = values.as_slice();
    let end = col.offset().saturating_add(col.len());
    slice.get(col.offset()..end).ok_or_else(|| {
        ParquetError::invalid_input(format!(
            "column window {}..{end} exceeds buffer length {}",
            col.offset(),
            slice.len()
        ))
    })
}

/// Bound dictionary key indices for a dictionary-encoded column window.
#[derive(Debug)]
enum DictKeys<'a> {
    I8(&'a [i8]),
    I16(&'a [i16]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    U8(&'a [u8]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    U64(&'a [u64]),
}

impl<'a> DictKeys<'a> {
    fn bind(field: &IrField, keys: &'a IrColumn, outer_offset: usize, len: usize) -> Result<Self> {
        let start = keys
            .offset()
            .checked_add(outer_offset)
            .ok_or_else(|| ParquetError::invalid_input("dictionary key offset overflow"))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| ParquetError::invalid_input("dictionary key range overflow"))?;
        let bad = || {
            ParquetError::invalid_input(format!(
                "column {:?}: dictionary key window {start}..{end} out of bounds",
                field.name()
            ))
        };
        Ok(match keys.data() {
            IrData::Int8(v) => Self::I8(v.as_slice().get(start..end).ok_or_else(bad)?),
            IrData::Int16(v) => Self::I16(v.as_slice().get(start..end).ok_or_else(bad)?),
            IrData::Int32(v) => Self::I32(v.as_slice().get(start..end).ok_or_else(bad)?),
            IrData::Int64(v) => Self::I64(v.as_slice().get(start..end).ok_or_else(bad)?),
            IrData::UInt8(v) => Self::U8(v.as_slice().get(start..end).ok_or_else(bad)?),
            IrData::UInt16(v) => Self::U16(v.as_slice().get(start..end).ok_or_else(bad)?),
            IrData::UInt32(v) => Self::U32(v.as_slice().get(start..end).ok_or_else(bad)?),
            IrData::UInt64(v) => Self::U64(v.as_slice().get(start..end).ok_or_else(bad)?),
            _ => return Err(type_mismatch(field, "dictionary keys")),
        })
    }

    #[inline]
    fn len(&self) -> usize {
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

    #[inline]
    fn get(&self, name: &str, index: usize) -> Result<usize> {
        let conv = |ok: Option<usize>| {
            ok.ok_or_else(|| {
                ParquetError::invalid_input(format!(
                    "column {name:?}: negative or out-of-range dictionary key at row {index}"
                ))
            })
        };
        match self {
            Self::I8(s) => conv(
                usize::try_from(
                    *s.get(index)
                        .ok_or_else(|| out_of_bounds(name, index, s.len()))?,
                )
                .ok(),
            ),
            Self::I16(s) => conv(
                usize::try_from(
                    *s.get(index)
                        .ok_or_else(|| out_of_bounds(name, index, s.len()))?,
                )
                .ok(),
            ),
            Self::I32(s) => conv(
                usize::try_from(
                    *s.get(index)
                        .ok_or_else(|| out_of_bounds(name, index, s.len()))?,
                )
                .ok(),
            ),
            Self::I64(s) => conv(
                usize::try_from(
                    *s.get(index)
                        .ok_or_else(|| out_of_bounds(name, index, s.len()))?,
                )
                .ok(),
            ),
            Self::U8(s) => Ok(usize::from(
                *s.get(index)
                    .ok_or_else(|| out_of_bounds(name, index, s.len()))?,
            )),
            Self::U16(s) => Ok(usize::from(
                *s.get(index)
                    .ok_or_else(|| out_of_bounds(name, index, s.len()))?,
            )),
            Self::U32(s) => conv(
                usize::try_from(
                    *s.get(index)
                        .ok_or_else(|| out_of_bounds(name, index, s.len()))?,
                )
                .ok(),
            ),
            Self::U64(s) => conv(
                usize::try_from(
                    *s.get(index)
                        .ok_or_else(|| out_of_bounds(name, index, s.len()))?,
                )
                .ok(),
            ),
        }
    }
}

fn dict_value_type(ty: &IrType) -> Option<&IrType> {
    match ty {
        IrType::Dictionary(_, v) => Some(v),
        _ => None,
    }
}

fn key_null_mask(keys: &IrColumn, outer_offset: usize, len: usize) -> Result<Option<Mask<'_>>> {
    keys.nulls()
        .map(|n| {
            n.mask()
                .window(outer_offset, len)
                .map_err(ParquetError::from)
        })
        .transpose()
}

/// Per-batch bound reader for primitive scalar columns (including
/// dictionary-encoded primitive columns).
#[derive(Debug)]
pub struct PrimitiveReader<'a, T: Scalar> {
    name: &'a str,
    kind: PrimitiveReaderKind<'a, T>,
}

#[derive(Debug)]
enum PrimitiveReaderKind<'a, T: Scalar> {
    Flat {
        values: &'a [T],
        nulls: Option<Mask<'a>>,
    },
    DecimalFromI32 {
        values: &'a [i32],
        nulls: Option<Mask<'a>>,
        convert: fn(&str, usize, i32) -> Result<T>,
    },
    DecimalFromI64 {
        values: &'a [i64],
        nulls: Option<Mask<'a>>,
        convert: fn(&str, usize, i64) -> Result<T>,
    },
    DecimalFromI128 {
        values: &'a [i128],
        nulls: Option<Mask<'a>>,
        convert: fn(&str, usize, i128) -> Result<T>,
    },
    Dict {
        keys: DictKeys<'a>,
        outer_nulls: Option<Mask<'a>>,
        key_nulls: Option<Mask<'a>>,
        values: Box<PrimitiveReader<'a, T>>,
    },
}

impl<'a, T: Scalar> ColumnReader<'a, T> for PrimitiveReader<'a, T> {
    #[inline]
    fn len(&self) -> usize {
        match &self.kind {
            PrimitiveReaderKind::Flat { values, .. } => values.len(),
            PrimitiveReaderKind::DecimalFromI32 { values, .. } => values.len(),
            PrimitiveReaderKind::DecimalFromI64 { values, .. } => values.len(),
            PrimitiveReaderKind::DecimalFromI128 { values, .. } => values.len(),
            PrimitiveReaderKind::Dict { keys, .. } => keys.len(),
        }
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        match &self.kind {
            PrimitiveReaderKind::Flat { nulls, .. }
            | PrimitiveReaderKind::DecimalFromI32 { nulls, .. }
            | PrimitiveReaderKind::DecimalFromI64 { nulls, .. }
            | PrimitiveReaderKind::DecimalFromI128 { nulls, .. } => {
                nulls.is_some_and(|m| index < m.len() && !m.is_valid(index))
            }
            PrimitiveReaderKind::Dict {
                keys,
                outer_nulls,
                key_nulls,
                values,
            } => {
                if outer_nulls.is_some_and(|m| index < m.len() && !m.is_valid(index))
                    || key_nulls.is_some_and(|m| index < m.len() && !m.is_valid(index))
                {
                    return true;
                }
                keys.get(self.name, index)
                    .is_ok_and(|k| k < values.len() && values.is_null(k))
            }
        }
    }

    #[inline]
    fn read(&self, index: usize) -> Result<T> {
        match &self.kind {
            PrimitiveReaderKind::Flat { values, nulls } => {
                let Some(&val) = values.get(index) else {
                    return Err(out_of_bounds(self.name, index, values.len()));
                };
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                Ok(val)
            }
            PrimitiveReaderKind::DecimalFromI32 {
                values,
                nulls,
                convert,
            } => {
                let Some(&val) = values.get(index) else {
                    return Err(out_of_bounds(self.name, index, values.len()));
                };
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                convert(self.name, index, val)
            }
            PrimitiveReaderKind::DecimalFromI64 {
                values,
                nulls,
                convert,
            } => {
                let Some(&val) = values.get(index) else {
                    return Err(out_of_bounds(self.name, index, values.len()));
                };
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                convert(self.name, index, val)
            }
            PrimitiveReaderKind::DecimalFromI128 {
                values,
                nulls,
                convert,
            } => {
                let Some(&val) = values.get(index) else {
                    return Err(out_of_bounds(self.name, index, values.len()));
                };
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                convert(self.name, index, val)
            }
            PrimitiveReaderKind::Dict {
                keys,
                outer_nulls,
                key_nulls,
                values,
            } => {
                if index >= keys.len() {
                    return Err(out_of_bounds(self.name, index, keys.len()));
                }
                if outer_nulls.is_some_and(|m| !m.is_valid(index))
                    || key_nulls.is_some_and(|m| !m.is_valid(index))
                {
                    return Err(unexpected_null(self.name, index));
                }
                let k = keys.get(self.name, index)?;
                values.read(k)
            }
        }
    }
}

fn decimal_overflow<S: std::fmt::Display>(
    name: &str,
    index: usize,
    value: S,
    target: &str,
) -> ParquetError {
    ParquetError::invalid_input(format!(
        "column {name:?}: decimal value {value} at row {index} does not fit in {target}"
    ))
}

macro_rules! impl_primitive_read {
    ($($ty:ty => ($label:literal, $arm_pat:pat => $val:ident $(, extra: { $($extra_pat:pat => $extra_expr:expr),+ $(,)? })?)),+ $(,)?) => {$(
        impl<'a> PrimitiveReader<'a, $ty> {
            fn bind_inner(
                name: &'a str,
                field: &'a IrField,
                ty: &'a IrType,
                column: &'a IrColumn,
            ) -> Result<Self> {
                let nulls = column.nulls().map(IrNulls::mask);
                match (ty, column.data()) {
                    $arm_pat => Ok(Self {
                        name,
                        kind: PrimitiveReaderKind::Flat {
                            values: slice_window($val, column)?,
                            nulls,
                        },
                    }),
                    $($(
                        $extra_pat => {
                            let kind: Result<PrimitiveReaderKind<'a, $ty>> =
                                ($extra_expr)(column, nulls);
                            Ok(Self { name, kind: kind? })
                        }
                    )+)?
                    (ty, IrData::Dictionary { keys, values }) => {
                        let value_ty = dict_value_type(ty)
                            .ok_or_else(|| type_mismatch(field, $label))?;
                        let dict_keys = DictKeys::bind(field, keys, column.offset(), column.len())?;
                        let key_nulls = key_null_mask(keys, column.offset(), column.len())?;
                        let inner = Self::bind_inner(name, field, value_ty, values)?;
                        Ok(Self {
                            name,
                            kind: PrimitiveReaderKind::Dict {
                                keys: dict_keys,
                                outer_nulls: nulls,
                                key_nulls,
                                values: Box::new(inner),
                            },
                        })
                    }
                    _ => Err(type_mismatch(field, $label)),
                }
            }
        }

        impl<'a> ParquetValueRead<'a> for $ty {
            type Reader = PrimitiveReader<'a, $ty>;

            fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
                PrimitiveReader::<$ty>::bind_inner(field.name(), field, field.data_type(), column)
            }
        }
    )+};
}

impl_primitive_read!(
    i8   => ("i8", (IrType::Int8, IrData::Int8(v)) => v),
    i16  => ("i16", (IrType::Int16, IrData::Int16(v)) => v),
    i32  => (
        "i32",
        (IrType::Int32 | IrType::Date32 | IrType::Time32(_) | IrType::Decimal32(..), IrData::Int32(v)) => v,
        extra: {
            (IrType::Decimal64(..), IrData::Int64(v)) => |col, nulls| Ok(PrimitiveReaderKind::DecimalFromI64 {
                values: slice_window(v, col)?,
                nulls,
                convert: |n, i, x| i32::try_from(x).map_err(|_| decimal_overflow(n, i, x, "i32")),
            }),
            (IrType::Decimal128(..), IrData::Int128(v)) => |col, nulls| Ok(PrimitiveReaderKind::DecimalFromI128 {
                values: slice_window(v, col)?,
                nulls,
                convert: |n, i, x| i32::try_from(x).map_err(|_| decimal_overflow(n, i, x, "i32")),
            }),
        }
    ),
    i64  => (
        "i64",
        (IrType::Int64 | IrType::Date64 | IrType::Time64(_) | IrType::Timestamp(..) | IrType::Duration(_) | IrType::Decimal64(..), IrData::Int64(v)) => v,
        extra: {
            (IrType::Decimal32(..), IrData::Int32(v)) => |col, nulls| Ok(PrimitiveReaderKind::DecimalFromI32 {
                values: slice_window(v, col)?,
                nulls,
                convert: |_, _, x| Ok(i64::from(x)),
            }),
            (IrType::Decimal128(..), IrData::Int128(v)) => |col, nulls| Ok(PrimitiveReaderKind::DecimalFromI128 {
                values: slice_window(v, col)?,
                nulls,
                convert: |n, i, x| i64::try_from(x).map_err(|_| decimal_overflow(n, i, x, "i64")),
            }),
        }
    ),
    u8   => ("u8", (IrType::UInt8, IrData::UInt8(v)) => v),
    u16  => ("u16", (IrType::UInt16 | IrType::Float16, IrData::UInt16(v)) => v),
    u32  => ("u32", (IrType::UInt32, IrData::UInt32(v)) => v),
    u64  => ("u64", (IrType::UInt64, IrData::UInt64(v)) => v),
    f32  => ("f32", (IrType::Float32, IrData::Float32(v)) => v),
    f64  => ("f64", (IrType::Float64, IrData::Float64(v)) => v),
    i128 => (
        "i128",
        (IrType::Decimal128(..), IrData::Int128(v)) => v,
        extra: {
            (IrType::Decimal32(..), IrData::Int32(v)) => |col, nulls| Ok(PrimitiveReaderKind::DecimalFromI32 {
                values: slice_window(v, col)?,
                nulls,
                convert: |_, _, x| Ok(i128::from(x)),
            }),
            (IrType::Decimal64(..), IrData::Int64(v)) => |col, nulls| Ok(PrimitiveReaderKind::DecimalFromI64 {
                values: slice_window(v, col)?,
                nulls,
                convert: |_, _, x| Ok(i128::from(x)),
            }),
        }
    ),
);

/// Per-batch bound reader for packed boolean columns.
#[derive(Debug)]
pub struct BoolReader<'a> {
    name: &'a str,
    bits: &'a [u8],
    offset: usize,
    len: usize,
    nulls: Option<Mask<'a>>,
}

impl<'a> ColumnReader<'a, bool> for BoolReader<'a> {
    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        self.nulls
            .is_some_and(|m| index < m.len() && !m.is_valid(index))
    }

    #[inline]
    fn read(&self, index: usize) -> Result<bool> {
        if index >= self.len {
            return Err(out_of_bounds(self.name, index, self.len));
        }
        if self.is_null(index) {
            return Err(unexpected_null(self.name, index));
        }
        Ok(get_bit(self.bits, self.offset + index))
    }
}

impl<'a> ParquetValueRead<'a> for bool {
    type Reader = BoolReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        match (field.data_type(), column.data()) {
            (IrType::Boolean, IrData::Boolean(bits)) => Ok(BoolReader {
                name: field.name(),
                bits: bits.bytes(),
                offset: column.offset(),
                len: column.len(),
                nulls: column.nulls().map(IrNulls::mask),
            }),
            _ => Err(type_mismatch(field, "bool")),
        }
    }
}

/// Per-batch bound zero-copy reader for byte slices across `Binary`,
/// `LargeBinary`, `BinaryView`, `FixedSizeBinary`, and `Dictionary` layouts.
#[derive(Debug)]
pub struct BytesReader<'a> {
    name: &'a str,
    kind: BytesReaderKind<'a>,
}

#[derive(Debug)]
enum BytesReaderKind<'a> {
    Offsets32 {
        offsets: &'a [i32],
        values: &'a [u8],
        nulls: Option<Mask<'a>>,
    },
    Offsets64 {
        offsets: &'a [i64],
        values: &'a [u8],
        nulls: Option<Mask<'a>>,
    },
    Views {
        views: &'a [u128],
        view_bytes: &'a [u8],
        buffers: &'a [IrBuf<u8>],
        nulls: Option<Mask<'a>>,
    },
    Fixed {
        width: usize,
        values: &'a [u8],
        offset: usize,
        len: usize,
        nulls: Option<Mask<'a>>,
    },
    Dict {
        keys: DictKeys<'a>,
        outer_nulls: Option<Mask<'a>>,
        key_nulls: Option<Mask<'a>>,
        values: Box<BytesReader<'a>>,
    },
}

fn slice_offsets<'a, T: Scalar>(values: &'a IrBuf<T>, col: &IrColumn) -> Result<&'a [T]> {
    let slice = values.as_slice();
    let end = col
        .offset()
        .checked_add(col.len())
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| ParquetError::invalid_input("offset slice range overflow"))?;
    slice.get(col.offset()..end).ok_or_else(|| {
        ParquetError::invalid_input(format!(
            "offset window {}..{end} exceeds buffer length {}",
            col.offset(),
            slice.len()
        ))
    })
}

fn read_view_bytes<'a>(
    name: &str,
    views: &'a [u128],
    view_bytes: &'a [u8],
    buffers: &'a [IrBuf<u8>],
    index: usize,
) -> Result<&'a [u8]> {
    let Some(&word) = views.get(index) else {
        return Err(out_of_bounds(name, index, views.len()));
    };
    let len = (word & 0xFFFF_FFFF) as usize;
    if len <= 12 {
        #[cfg(target_endian = "little")]
        {
            let start = index * 16 + 4;
            return view_bytes.get(start..start + len).ok_or_else(|| {
                ParquetError::invalid_input(format!(
                    "column {name:?}: inline view out of bounds at row {index}"
                ))
            });
        }
        #[cfg(not(target_endian = "little"))]
        {
            let _ = view_bytes;
            return Err(ParquetError::nyi(
                "zero-copy inline byte views on big-endian targets",
            ));
        }
    }
    let buf_idx = ((word >> 64) & 0xFFFF_FFFF) as usize;
    let offset = (word >> 96) as usize;
    let end = offset.checked_add(len).ok_or_else(|| {
        ParquetError::invalid_input(format!(
            "column {name:?}: view offset overflow at row {index}"
        ))
    })?;
    let buffer = buffers.get(buf_idx).ok_or_else(|| {
        ParquetError::invalid_input(format!(
            "column {name:?}: view buffer index {buf_idx} out of bounds at row {index}"
        ))
    })?;
    buffer.bytes().get(offset..end).ok_or_else(|| {
        ParquetError::invalid_input(format!(
            "column {name:?}: view byte range {offset}..{end} out of bounds at row {index}"
        ))
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BytesMode {
    Bytes,
    Utf8,
    Uuid,
}

impl<'a> BytesReader<'a> {
    fn bind_inner(
        name: &'a str,
        field: &'a IrField,
        ty: &'a IrType,
        column: &'a IrColumn,
        require_utf8: bool,
    ) -> Result<Self> {
        let mode = if require_utf8 {
            BytesMode::Utf8
        } else {
            BytesMode::Bytes
        };
        Self::bind_mode(name, field, ty, column, mode)
    }

    fn bind_mode(
        name: &'a str,
        field: &'a IrField,
        ty: &'a IrType,
        column: &'a IrColumn,
        mode: BytesMode,
    ) -> Result<Self> {
        let label = match mode {
            BytesMode::Utf8 => "str",
            BytesMode::Bytes => "&[u8]",
            BytesMode::Uuid => "Uuid",
        };
        let nulls = column.nulls().map(IrNulls::mask);
        match (ty, column.data()) {
            (IrType::Utf8 | IrType::LargeUtf8, IrData::Binary { offsets, values })
                if mode != BytesMode::Uuid =>
            {
                Self::from_offsets(name, offsets, values, column, nulls)
            }
            (IrType::Binary | IrType::LargeBinary, IrData::Binary { offsets, values })
                if mode == BytesMode::Bytes =>
            {
                Self::from_offsets(name, offsets, values, column, nulls)
            }
            (IrType::Utf8View, IrData::View { views, buffers }) if mode != BytesMode::Uuid => {
                let views = slice_window(views, column)?;
                Ok(Self {
                    name,
                    kind: BytesReaderKind::Views {
                        views,
                        view_bytes: Scalar::as_bytes(views),
                        buffers,
                        nulls,
                    },
                })
            }
            (IrType::BinaryView, IrData::View { views, buffers }) if mode == BytesMode::Bytes => {
                let views = slice_window(views, column)?;
                Ok(Self {
                    name,
                    kind: BytesReaderKind::Views {
                        views,
                        view_bytes: Scalar::as_bytes(views),
                        buffers,
                        nulls,
                    },
                })
            }
            (IrType::FixedSizeBinary(_), IrData::FixedSizeBinary { width, values })
                if mode == BytesMode::Bytes =>
            {
                Ok(Self {
                    name,
                    kind: BytesReaderKind::Fixed {
                        width: *width,
                        values: values.bytes(),
                        offset: column.offset(),
                        len: column.len(),
                        nulls,
                    },
                })
            }
            (IrType::Uuid, IrData::FixedSizeBinary { width: 16, values })
                if mode == BytesMode::Uuid =>
            {
                Ok(Self {
                    name,
                    kind: BytesReaderKind::Fixed {
                        width: 16,
                        values: values.bytes(),
                        offset: column.offset(),
                        len: column.len(),
                        nulls,
                    },
                })
            }
            (ty, IrData::Dictionary { keys, values }) => {
                let value_ty = dict_value_type(ty).ok_or_else(|| type_mismatch(field, label))?;
                let dict_keys = DictKeys::bind(field, keys, column.offset(), column.len())?;
                let key_nulls = key_null_mask(keys, column.offset(), column.len())?;
                let inner = Self::bind_mode(name, field, value_ty, values, mode)?;
                Ok(Self {
                    name,
                    kind: BytesReaderKind::Dict {
                        keys: dict_keys,
                        outer_nulls: nulls,
                        key_nulls,
                        values: Box::new(inner),
                    },
                })
            }
            _ => Err(type_mismatch(field, label)),
        }
    }

    fn from_offsets(
        name: &'a str,
        offsets: &'a Offsets,
        values: &'a IrBuf<u8>,
        column: &'a IrColumn,
        nulls: Option<Mask<'a>>,
    ) -> Result<Self> {
        let kind = match offsets {
            Offsets::I32(off) => BytesReaderKind::Offsets32 {
                offsets: slice_offsets(off, column)?,
                values: values.bytes(),
                nulls,
            },
            Offsets::I64(off) => BytesReaderKind::Offsets64 {
                offsets: slice_offsets(off, column)?,
                values: values.bytes(),
                nulls,
            },
        };
        Ok(Self { name, kind })
    }
}

impl<'a> ColumnReader<'a, &'a [u8]> for BytesReader<'a> {
    #[inline]
    fn len(&self) -> usize {
        match &self.kind {
            BytesReaderKind::Offsets32 { offsets, .. } => offsets.len().saturating_sub(1),
            BytesReaderKind::Offsets64 { offsets, .. } => offsets.len().saturating_sub(1),
            BytesReaderKind::Views { views, .. } => views.len(),
            BytesReaderKind::Fixed { len, .. } => *len,
            BytesReaderKind::Dict { keys, .. } => keys.len(),
        }
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        match &self.kind {
            BytesReaderKind::Offsets32 { nulls, .. }
            | BytesReaderKind::Offsets64 { nulls, .. }
            | BytesReaderKind::Views { nulls, .. }
            | BytesReaderKind::Fixed { nulls, .. } => {
                nulls.is_some_and(|m| index < m.len() && !m.is_valid(index))
            }
            BytesReaderKind::Dict {
                keys,
                outer_nulls,
                key_nulls,
                values,
            } => {
                if outer_nulls.is_some_and(|m| index < m.len() && !m.is_valid(index))
                    || key_nulls.is_some_and(|m| index < m.len() && !m.is_valid(index))
                {
                    return true;
                }
                keys.get(self.name, index).is_ok_and(|k| {
                    k < <Self as ColumnReader<'a, &'a [u8]>>::len(values)
                        && <Self as ColumnReader<'a, &'a [u8]>>::is_null(values, k)
                })
            }
        }
    }

    #[inline]
    fn read(&self, index: usize) -> Result<&'a [u8]> {
        match &self.kind {
            BytesReaderKind::Offsets32 {
                offsets,
                values,
                nulls,
            } => {
                let len = offsets.len().saturating_sub(1);
                if index >= len {
                    return Err(out_of_bounds(self.name, index, len));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                let start = usize::try_from(offsets[index]).map_err(|_| {
                    ParquetError::invalid_input(format!("column {:?}: negative offset", self.name))
                })?;
                let end = usize::try_from(offsets[index + 1]).map_err(|_| {
                    ParquetError::invalid_input(format!("column {:?}: negative offset", self.name))
                })?;
                values.get(start..end).ok_or_else(|| {
                    ParquetError::invalid_input(format!(
                        "column {:?}: byte slice {start}..{end} out of bounds",
                        self.name
                    ))
                })
            }
            BytesReaderKind::Offsets64 {
                offsets,
                values,
                nulls,
            } => {
                let len = offsets.len().saturating_sub(1);
                if index >= len {
                    return Err(out_of_bounds(self.name, index, len));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                let start = usize::try_from(offsets[index]).map_err(|_| {
                    ParquetError::invalid_input(format!(
                        "column {:?}: invalid i64 offset",
                        self.name
                    ))
                })?;
                let end = usize::try_from(offsets[index + 1]).map_err(|_| {
                    ParquetError::invalid_input(format!(
                        "column {:?}: invalid i64 offset",
                        self.name
                    ))
                })?;
                values.get(start..end).ok_or_else(|| {
                    ParquetError::invalid_input(format!(
                        "column {:?}: byte slice {start}..{end} out of bounds",
                        self.name
                    ))
                })
            }
            BytesReaderKind::Views {
                views,
                view_bytes,
                buffers,
                nulls,
            } => {
                if index >= views.len() {
                    return Err(out_of_bounds(self.name, index, views.len()));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                read_view_bytes(self.name, views, view_bytes, buffers, index)
            }
            BytesReaderKind::Fixed {
                width,
                values,
                offset,
                len,
                nulls,
            } => {
                if index >= *len {
                    return Err(out_of_bounds(self.name, index, *len));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                let start = (offset + index) * width;
                values.get(start..start + width).ok_or_else(|| {
                    ParquetError::invalid_input(format!(
                        "column {:?}: fixed binary slice out of bounds at row {index}",
                        self.name
                    ))
                })
            }
            BytesReaderKind::Dict {
                keys,
                outer_nulls,
                key_nulls,
                values,
            } => {
                if index >= keys.len() {
                    return Err(out_of_bounds(self.name, index, keys.len()));
                }
                if outer_nulls.is_some_and(|m| !m.is_valid(index))
                    || key_nulls.is_some_and(|m| !m.is_valid(index))
                {
                    return Err(unexpected_null(self.name, index));
                }
                let k = keys.get(self.name, index)?;
                <Self as ColumnReader<'a, &'a [u8]>>::read(values, k)
            }
        }
    }
}

impl<'a> ParquetValueRead<'a> for &'a [u8] {
    type Reader = BytesReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        BytesReader::bind_inner(field.name(), field, field.data_type(), column, false)
    }
}

impl<'a> ColumnReader<'a, Vec<u8>> for BytesReader<'a> {
    #[inline]
    fn len(&self) -> usize {
        <Self as ColumnReader<'a, &'a [u8]>>::len(self)
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        <Self as ColumnReader<'a, &'a [u8]>>::is_null(self, index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<Vec<u8>> {
        <Self as ColumnReader<'a, &'a [u8]>>::read(self, index).map(<[u8]>::to_vec)
    }
}

impl<'a> ParquetValueRead<'a> for Vec<u8> {
    type Reader = BytesReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        BytesReader::bind_inner(field.name(), field, field.data_type(), column, false)
    }
}

impl<'a> ColumnReader<'a, Bytes> for BytesReader<'a> {
    #[inline]
    fn len(&self) -> usize {
        <Self as ColumnReader<'a, &'a [u8]>>::len(self)
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        <Self as ColumnReader<'a, &'a [u8]>>::is_null(self, index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<Bytes> {
        <Self as ColumnReader<'a, &'a [u8]>>::read(self, index).map(Bytes::copy_from_slice)
    }
}

impl<'a> ParquetValueRead<'a> for Bytes {
    type Reader = BytesReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        BytesReader::bind_inner(field.name(), field, field.data_type(), column, false)
    }
}

/// Per-batch bound zero-copy UTF-8 string reader unifying `Utf8`, `LargeUtf8`,
/// `Utf8View`, and `Dictionary` columns.
#[derive(Debug)]
pub struct StrReader<'a> {
    inner: BytesReader<'a>,
}

impl<'a> ColumnReader<'a, &'a str> for StrReader<'a> {
    #[inline]
    fn len(&self) -> usize {
        <BytesReader<'a> as ColumnReader<'a, &'a [u8]>>::len(&self.inner)
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        <BytesReader<'a> as ColumnReader<'a, &'a [u8]>>::is_null(&self.inner, index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<&'a str> {
        let bytes = <BytesReader<'a> as ColumnReader<'a, &'a [u8]>>::read(&self.inner, index)?;
        std::str::from_utf8(bytes).map_err(|err| {
            ParquetError::invalid_input(format!(
                "column {:?}: invalid UTF-8 at row {index}: {err}",
                self.inner.name
            ))
        })
    }
}

impl<'a> ParquetValueRead<'a> for &'a str {
    type Reader = StrReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        Ok(StrReader {
            inner: BytesReader::bind_inner(field.name(), field, field.data_type(), column, true)?,
        })
    }
}

impl<'a> ColumnReader<'a, String> for StrReader<'a> {
    #[inline]
    fn len(&self) -> usize {
        <Self as ColumnReader<'a, &'a str>>::len(self)
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        <Self as ColumnReader<'a, &'a str>>::is_null(self, index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<String> {
        <Self as ColumnReader<'a, &'a str>>::read(self, index).map(str::to_owned)
    }
}

impl<'a> ParquetValueRead<'a> for String {
    type Reader = StrReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        Ok(StrReader {
            inner: BytesReader::bind_inner(field.name(), field, field.data_type(), column, true)?,
        })
    }
}

/// Per-batch bound reader for `FixedSizeBinary(N)` columns.
#[derive(Debug)]
pub struct FixedBytesReader<'a, const N: usize> {
    inner: BytesReader<'a>,
}

impl<'a, const N: usize> ColumnReader<'a, [u8; N]> for FixedBytesReader<'a, N> {
    #[inline]
    fn len(&self) -> usize {
        <BytesReader<'a> as ColumnReader<'a, &'a [u8]>>::len(&self.inner)
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        <BytesReader<'a> as ColumnReader<'a, &'a [u8]>>::is_null(&self.inner, index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<[u8; N]> {
        let slice = <BytesReader<'a> as ColumnReader<'a, &'a [u8]>>::read(&self.inner, index)?;
        slice.try_into().map_err(|_| {
            ParquetError::invalid_input(format!(
                "column {:?}: expected {N}-byte fixed binary, got {} bytes",
                self.inner.name,
                slice.len()
            ))
        })
    }
}

impl<'a> FixedBytesReader<'a, 16> {
    /// Binds a `IrType::Uuid` column (including dictionary-encoded columns)
    /// as raw 16-byte arrays.
    pub(crate) fn bind_uuid(field: &'a IrField, column: &'a IrColumn, label: &str) -> Result<Self> {
        let mut ty = field.data_type();
        while let IrType::Dictionary(_, v) = ty {
            ty = v;
        }
        if ty != &IrType::Uuid {
            return Err(type_mismatch(field, label));
        }
        Ok(FixedBytesReader {
            inner: BytesReader::bind_mode(
                field.name(),
                field,
                field.data_type(),
                column,
                BytesMode::Uuid,
            )?,
        })
    }
}

impl<'a, const N: usize> ParquetValueRead<'a> for [u8; N] {
    type Reader = FixedBytesReader<'a, N>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        let mut ty = field.data_type();
        while let IrType::Dictionary(_, v) = ty {
            ty = v;
        }
        match ty {
            IrType::FixedSizeBinary(width) if usize::try_from(*width).ok() == Some(N) => {
                Ok(FixedBytesReader {
                    inner: BytesReader::bind_inner(
                        field.name(),
                        field,
                        field.data_type(),
                        column,
                        false,
                    )?,
                })
            }
            _ => Err(type_mismatch(field, &format!("[u8; {N}]"))),
        }
    }
}

/// Per-batch bound reader wrapping an inner [`ColumnReader`] to yield `Option<T>`.
#[derive(Debug)]
pub struct OptionReader<R> {
    inner: R,
}

impl<R> OptionReader<R> {
    pub(crate) const fn new(inner: R) -> Self {
        Self { inner }
    }
}

impl<'a, T, R: ColumnReader<'a, T>> ColumnReader<'a, Option<T>> for OptionReader<R> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        self.inner.is_null(index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<Option<T>> {
        if index >= self.inner.len() {
            return Err(ParquetError::invalid_input(format!(
                "row {index} out of bounds for length {}",
                self.inner.len()
            )));
        }
        if self.inner.is_null(index) {
            return Ok(None);
        }
        self.inner.read(index).map(Some)
    }
}

impl<'a, T: ParquetValueRead<'a>> ParquetValueRead<'a> for Option<T> {
    type Reader = OptionReader<T::Reader>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        Ok(OptionReader {
            inner: T::bind(field, column)?,
        })
    }
}

#[derive(Debug)]
enum ListLayout<'a> {
    Offsets32(&'a [i32]),
    Offsets64(&'a [i64]),
    View32 {
        offsets: &'a [i32],
        sizes: &'a [i32],
    },
    View64 {
        offsets: &'a [i64],
        sizes: &'a [i64],
    },
    Fixed {
        size: usize,
        offset: usize,
        len: usize,
    },
}

impl ListLayout<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Offsets32(o) => o.len().saturating_sub(1),
            Self::Offsets64(o) => o.len().saturating_sub(1),
            Self::View32 { offsets, .. } => offsets.len(),
            Self::View64 { offsets, .. } => offsets.len(),
            Self::Fixed { len, .. } => *len,
        }
    }

    fn range(&self, name: &str, index: usize, child_len: usize) -> Result<std::ops::Range<usize>> {
        let invalid = || {
            ParquetError::invalid_input(format!(
                "column {name:?}: invalid list range at row {index}"
            ))
        };
        let (start, end) = match self {
            Self::Offsets32(o) => (
                usize::try_from(o[index]).map_err(|_| invalid())?,
                usize::try_from(o[index + 1]).map_err(|_| invalid())?,
            ),
            Self::Offsets64(o) => (
                usize::try_from(o[index]).map_err(|_| invalid())?,
                usize::try_from(o[index + 1]).map_err(|_| invalid())?,
            ),
            Self::View32 { offsets, sizes } => {
                let s = usize::try_from(offsets[index]).map_err(|_| invalid())?;
                let sz = usize::try_from(sizes[index]).map_err(|_| invalid())?;
                (s, s.checked_add(sz).ok_or_else(invalid)?)
            }
            Self::View64 { offsets, sizes } => {
                let s = usize::try_from(offsets[index]).map_err(|_| invalid())?;
                let sz = usize::try_from(sizes[index]).map_err(|_| invalid())?;
                (s, s.checked_add(sz).ok_or_else(invalid)?)
            }
            Self::Fixed { size, offset, .. } => {
                let s = (offset + index).checked_mul(*size).ok_or_else(invalid)?;
                (s, s.checked_add(*size).ok_or_else(invalid)?)
            }
        };
        if start > end || end > child_len {
            return Err(invalid());
        }
        Ok(start..end)
    }
}

/// Per-batch bound reader for `List`, `LargeList`, `ListView`, `LargeListView`,
/// and `FixedSizeList` columns.
#[derive(Debug)]
pub struct ListReader<'a, R> {
    name: &'a str,
    layout: ListLayout<'a>,
    nulls: Option<Mask<'a>>,
    child: R,
}

impl<'a, T, R> ColumnReader<'a, Vec<T>> for ListReader<'a, R>
where
    R: ColumnReader<'a, T>,
{
    #[inline]
    fn len(&self) -> usize {
        self.layout.len()
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        self.nulls
            .is_some_and(|m| index < m.len() && !m.is_valid(index))
    }

    fn read(&self, index: usize) -> Result<Vec<T>> {
        let len = self.layout.len();
        if index >= len {
            return Err(out_of_bounds(self.name, index, len));
        }
        if self.is_null(index) {
            return Err(unexpected_null(self.name, index));
        }
        let range = self.layout.range(self.name, index, self.child.len())?;
        let mut out = Vec::with_capacity(range.len());
        for i in range {
            out.push(self.child.read(i)?);
        }
        Ok(out)
    }
}

impl<'a, T: ParquetListElement + ParquetValueRead<'a>> ParquetValueRead<'a> for Vec<T> {
    type Reader = ListReader<'a, T::Reader>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        let Some(elem_field) = field.data_type().list_element() else {
            return Err(type_mismatch(field, "Vec<T>"));
        };
        let nulls = column.nulls().map(IrNulls::mask);
        let (layout, child_col) = match column.data() {
            IrData::List {
                offsets: Offsets::I32(off),
                sizes: None,
                child,
            } => (
                ListLayout::Offsets32(slice_offsets(off, column)?),
                child.as_ref(),
            ),
            IrData::List {
                offsets: Offsets::I64(off),
                sizes: None,
                child,
            } => (
                ListLayout::Offsets64(slice_offsets(off, column)?),
                child.as_ref(),
            ),
            IrData::List {
                offsets: Offsets::I32(off),
                sizes: Some(Offsets::I32(sz)),
                child,
            } => (
                ListLayout::View32 {
                    offsets: slice_window(off, column)?,
                    sizes: slice_window(sz, column)?,
                },
                child.as_ref(),
            ),
            IrData::List {
                offsets: Offsets::I64(off),
                sizes: Some(Offsets::I64(sz)),
                child,
            } => (
                ListLayout::View64 {
                    offsets: slice_window(off, column)?,
                    sizes: slice_window(sz, column)?,
                },
                child.as_ref(),
            ),
            IrData::FixedSizeList { size, child } => (
                ListLayout::Fixed {
                    size: *size,
                    offset: column.offset(),
                    len: column.len(),
                },
                child.as_ref(),
            ),
            _ => return Err(type_mismatch(field, "Vec<T>")),
        };
        let child = T::bind(elem_field, child_col)?;
        Ok(ListReader {
            name: field.name(),
            layout,
            nulls,
            child,
        })
    }
}

/// Per-batch bound reader for `Map` columns.
#[derive(Debug)]
pub struct MapReader<'a, KR, VR, K, V> {
    name: &'a str,
    offsets: &'a [i32],
    nulls: Option<Mask<'a>>,
    entry_offset: usize,
    entry_len: usize,
    keys: KR,
    values: VR,
    _marker: PhantomData<fn() -> (K, V)>,
}

impl<'a, KR, VR, K, V> MapReader<'a, KR, VR, K, V> {
    fn bind_map(
        field: &'a IrField,
        column: &'a IrColumn,
        bind_k: impl FnOnce(&'a IrField, &'a IrColumn) -> Result<KR>,
        bind_v: impl FnOnce(&'a IrField, &'a IrColumn) -> Result<VR>,
    ) -> Result<Self> {
        let IrType::Map(entries_field, _) = field.data_type() else {
            return Err(type_mismatch(field, "map"));
        };
        let IrType::Struct(kv_fields) = entries_field.data_type() else {
            return Err(type_mismatch(field, "map entries struct"));
        };
        let [key_field, val_field] = kv_fields.as_slice() else {
            return Err(type_mismatch(field, "map entries (key, value)"));
        };
        let IrData::List {
            offsets: Offsets::I32(off),
            sizes: None,
            child,
        } = column.data()
        else {
            return Err(type_mismatch(field, "map list storage"));
        };
        let IrData::Struct(kv_cols) = child.data() else {
            return Err(type_mismatch(field, "map struct storage"));
        };
        let [key_col, val_col] = kv_cols.as_slice() else {
            return Err(type_mismatch(field, "map key/value columns"));
        };
        Ok(Self {
            name: field.name(),
            offsets: slice_offsets(off, column)?,
            nulls: column.nulls().map(IrNulls::mask),
            entry_offset: child.offset(),
            entry_len: child.len(),
            keys: bind_k(key_field, key_col)?,
            values: bind_v(val_field, val_col)?,
            _marker: PhantomData,
        })
    }

    fn entry_range(&self, index: usize) -> Result<std::ops::Range<usize>> {
        let len = self.offsets.len().saturating_sub(1);
        if index >= len {
            return Err(out_of_bounds(self.name, index, len));
        }
        if self.nulls.is_some_and(|m| !m.is_valid(index)) {
            return Err(unexpected_null(self.name, index));
        }
        let invalid = || {
            ParquetError::invalid_input(format!(
                "column {:?}: invalid map range at row {index}",
                self.name
            ))
        };
        let start = usize::try_from(self.offsets[index]).map_err(|_| invalid())?;
        let end = usize::try_from(self.offsets[index + 1]).map_err(|_| invalid())?;
        if start > end || end > self.entry_len {
            return Err(invalid());
        }
        Ok(self.entry_offset + start..self.entry_offset + end)
    }
}

impl<'a, K, V> ColumnReader<'a, BTreeMap<K, V>> for MapReader<'a, K::Reader, V::Reader, K, V>
where
    K: ParquetValueRead<'a> + Ord,
    V: ParquetValueRead<'a>,
{
    #[inline]
    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        self.nulls
            .is_some_and(|m| index < m.len() && !m.is_valid(index))
    }

    fn read(&self, index: usize) -> Result<BTreeMap<K, V>> {
        let range = self.entry_range(index)?;
        let mut map = BTreeMap::new();
        for i in range {
            map.insert(self.keys.read(i)?, self.values.read(i)?);
        }
        Ok(map)
    }
}

impl<'a, K, V> ParquetValueRead<'a> for BTreeMap<K, V>
where
    K: ParquetValueRead<'a> + Ord,
    V: ParquetValueRead<'a>,
{
    type Reader = MapReader<'a, K::Reader, V::Reader, K, V>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        MapReader::bind_map(field, column, K::bind, V::bind)
    }
}

impl<'a, K, V, S> ColumnReader<'a, HashMap<K, V, S>> for MapReader<'a, K::Reader, V::Reader, K, V>
where
    K: ParquetValueRead<'a> + Eq + Hash,
    V: ParquetValueRead<'a>,
    S: BuildHasher + Default,
{
    #[inline]
    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        self.nulls
            .is_some_and(|m| index < m.len() && !m.is_valid(index))
    }

    fn read(&self, index: usize) -> Result<HashMap<K, V, S>> {
        let range = self.entry_range(index)?;
        let mut map = HashMap::with_capacity_and_hasher(range.len(), S::default());
        for i in range {
            map.insert(self.keys.read(i)?, self.values.read(i)?);
        }
        Ok(map)
    }
}

impl<'a, K, V, S> ParquetValueRead<'a> for HashMap<K, V, S>
where
    K: ParquetValueRead<'a> + Eq + Hash,
    V: ParquetValueRead<'a>,
    S: BuildHasher + Default,
{
    type Reader = MapReader<'a, K::Reader, V::Reader, K, V>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        MapReader::bind_map(field, column, K::bind, V::bind)
    }
}

/// Finds a child field in `fields` by `field_id` when supplied, or else by
/// `name`.
#[must_use]
pub fn find_child_field(fields: &[IrField], name: &str, field_id: Option<i32>) -> Option<usize> {
    if let Some(id) = field_id {
        return fields.iter().position(|f| f.field_id() == Some(id));
    }
    fields.iter().position(|f| f.name() == name)
}
