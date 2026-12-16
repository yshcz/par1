//! Built-in [`ColumnReader`] implementations over borrowed [`IrColumn`]s.
//!
//! Each reader resolves its column's validated storage view once in
//! [`ParquetValueRead::bind`], so per-row reads index directly into slices and
//! validity masks without re-checking offsets or re-validating UTF-8.

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasher, Hash};
use std::marker::PhantomData;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_ir::column::Scalar;
use par1_ir::schema::{IrField, IrType};
use par1_ir::{
    BinaryValues, BinaryViews, DictKeysRef, IrColumn, IrData, Mask, Utf8Values, Utf8Views,
};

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

#[inline]
fn window_slice<'a, T: Scalar>(buf: &'a par1_ir::IrBuf<T>, column: &IrColumn) -> &'a [T] {
    let off = column.offset();
    &buf.as_slice()[off..off + column.len()]
}

#[inline]
fn mask_is_null(nulls: Option<Mask<'_>>, index: usize) -> bool {
    nulls.is_some_and(|m| index < m.len() && !m.is_valid(index))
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
        keys: DictKeysRef<'a>,
        outer_nulls: Option<Mask<'a>>,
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
            | PrimitiveReaderKind::DecimalFromI128 { nulls, .. } => mask_is_null(*nulls, index),
            PrimitiveReaderKind::Dict {
                keys,
                outer_nulls,
                values,
            } => {
                if mask_is_null(*outer_nulls, index) {
                    return true;
                }
                keys.get_usize(index)
                    .is_some_and(|k| k < values.len() && values.is_null(k))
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
                values,
            } => {
                let len = keys.len();
                if index >= len {
                    return Err(out_of_bounds(self.name, index, len));
                }
                if outer_nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                let k = keys.get_usize(index).expect("validated non-null dict key");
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
    ($($ty:ty => ($label:literal, $view_pat:pat => $val:ident $(, extra: { $($extra_pat:pat => $extra_val:ident => $extra_expr:expr),+ $(,)? })?)),+ $(,)?) => {$(
        impl<'a> PrimitiveReader<'a, $ty> {
            fn bind_inner(
                name: &'a str,
                field: &'a IrField,
                ty: &'a IrType,
                column: &'a IrColumn,
            ) -> Result<Self> {
                let nulls = column.mask();
                match (ty, column.data()) {
                    $view_pat => Ok(Self {
                        name,
                        kind: PrimitiveReaderKind::Flat {
                            values: window_slice($val, column),
                            nulls,
                        },
                    }),
                    $($(
                        $extra_pat => Ok(Self {
                            name,
                            kind: ($extra_expr)(window_slice($extra_val, column), nulls),
                        }),
                    )+)?
                    (IrType::Dict { value: value_ty, .. }, IrData::Dict(dict)) => {
                        let inner = Self::bind_inner(name, field, value_ty, dict.values().values())?;
                        Ok(Self {
                            name,
                            kind: PrimitiveReaderKind::Dict {
                                keys: dict.keys_ref(),
                                outer_nulls: nulls,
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
            (IrType::Decimal64(..), IrData::Int64(v)) => v => |values, nulls| PrimitiveReaderKind::DecimalFromI64 {
                values,
                nulls,
                convert: |n, i, x| i32::try_from(x).map_err(|_| decimal_overflow(n, i, x, "i32")),
            },
            (IrType::Decimal128(..), IrData::Int128(v)) => v => |values, nulls| PrimitiveReaderKind::DecimalFromI128 {
                values,
                nulls,
                convert: |n, i, x| i32::try_from(x).map_err(|_| decimal_overflow(n, i, x, "i32")),
            },
        }
    ),
    i64  => (
        "i64",
        (IrType::Int64 | IrType::Date64 | IrType::Time64(_) | IrType::Timestamp(..) | IrType::Duration(_) | IrType::Decimal64(..), IrData::Int64(v)) => v,
        extra: {
            (IrType::Decimal32(..), IrData::Int32(v)) => v => |values, nulls| PrimitiveReaderKind::DecimalFromI32 {
                values,
                nulls,
                convert: |_, _, x| Ok(i64::from(x)),
            },
            (IrType::Decimal128(..), IrData::Int128(v)) => v => |values, nulls| PrimitiveReaderKind::DecimalFromI128 {
                values,
                nulls,
                convert: |n, i, x| i64::try_from(x).map_err(|_| decimal_overflow(n, i, x, "i64")),
            },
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
            (IrType::Decimal32(..), IrData::Int32(v)) => v => |values, nulls| PrimitiveReaderKind::DecimalFromI32 {
                values,
                nulls,
                convert: |_, _, x| Ok(i128::from(x)),
            },
            (IrType::Decimal64(..), IrData::Int64(v)) => v => |values, nulls| PrimitiveReaderKind::DecimalFromI64 {
                values,
                nulls,
                convert: |_, _, x| Ok(i128::from(x)),
            },
        }
    ),
);

/// Per-batch bound reader for packed boolean columns.
#[derive(Debug)]
pub struct BoolReader<'a> {
    name: &'a str,
    values: Mask<'a>,
    nulls: Option<Mask<'a>>,
}

impl<'a> ColumnReader<'a, bool> for BoolReader<'a> {
    #[inline]
    fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        mask_is_null(self.nulls, index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<bool> {
        if index >= self.values.len() {
            return Err(out_of_bounds(self.name, index, self.values.len()));
        }
        if self.is_null(index) {
            return Err(unexpected_null(self.name, index));
        }
        Ok(self.values.is_valid(index))
    }
}

impl<'a> ParquetValueRead<'a> for bool {
    type Reader = BoolReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        match (field.data_type(), column.data()) {
            (IrType::Boolean, IrData::Boolean(bits)) => Ok(BoolReader {
                name: field.name(),
                values: Mask::try_new(bits.bytes(), column.offset(), column.len())?,
                nulls: column.mask(),
            }),
            _ => Err(type_mismatch(field, "bool")),
        }
    }
}

/// Per-batch bound zero-copy reader for byte slices across `Binary`,
/// `LargeBinary`, `BinaryView`, `Utf8`, `LargeUtf8`, `Utf8View`,
/// `FixedSizeBinary`, `Uuid`, and `Dict` layouts.
#[derive(Debug)]
pub struct BytesReader<'a> {
    name: &'a str,
    kind: BytesReaderKind<'a>,
}

#[derive(Debug)]
enum BytesReaderKind<'a> {
    Offsets32 {
        slice: &'a BinaryValues<i32>,
        nulls: Option<Mask<'a>>,
    },
    Offsets64 {
        slice: &'a BinaryValues<i64>,
        nulls: Option<Mask<'a>>,
    },
    Utf8Offsets32 {
        slice: &'a Utf8Values<i32>,
        nulls: Option<Mask<'a>>,
    },
    Utf8Offsets64 {
        slice: &'a Utf8Values<i64>,
        nulls: Option<Mask<'a>>,
    },
    Views {
        slice: &'a BinaryViews,
        nulls: Option<Mask<'a>>,
    },
    Utf8Views {
        slice: &'a Utf8Views,
        nulls: Option<Mask<'a>>,
    },
    Fixed {
        width: usize,
        bytes: &'a [u8],
        len: usize,
        nulls: Option<Mask<'a>>,
    },
    Dict {
        keys: DictKeysRef<'a>,
        outer_nulls: Option<Mask<'a>>,
        values: Box<BytesReader<'a>>,
    },
}

impl<'a> BytesReader<'a> {
    fn bind_mode(
        name: &'a str,
        field: &'a IrField,
        ty: &'a IrType,
        column: &'a IrColumn,
        uuid_only: bool,
    ) -> Result<Self> {
        let label = if uuid_only { "Uuid" } else { "&[u8]" };
        let nulls = column.mask();
        let kind = match (ty, column.data()) {
            (IrType::Binary, IrData::Binary(slice)) if !uuid_only => {
                BytesReaderKind::Offsets32 { slice, nulls }
            }
            (IrType::LargeBinary, IrData::LargeBinary(slice)) if !uuid_only => {
                BytesReaderKind::Offsets64 { slice, nulls }
            }
            (IrType::Utf8, IrData::Utf8(slice)) if !uuid_only => {
                BytesReaderKind::Utf8Offsets32 { slice, nulls }
            }
            (IrType::LargeUtf8, IrData::LargeUtf8(slice)) if !uuid_only => {
                BytesReaderKind::Utf8Offsets64 { slice, nulls }
            }
            (IrType::BinaryView, IrData::BinaryView(slice)) if !uuid_only => {
                BytesReaderKind::Views { slice, nulls }
            }
            (IrType::Utf8View, IrData::Utf8View(slice)) if !uuid_only => {
                BytesReaderKind::Utf8Views { slice, nulls }
            }
            (IrType::FixedSizeBinary(w), IrData::FixedSizeBinary { width, values })
                if !uuid_only && w == width =>
            {
                let width = *width as usize;
                let start = column.offset() * width;
                let len = column.len();
                BytesReaderKind::Fixed {
                    width,
                    bytes: &values.as_bytes()[start..start + len * width],
                    len,
                    nulls,
                }
            }
            (IrType::Uuid, IrData::FixedSizeBinary { width: 16, values }) if uuid_only => {
                let start = column.offset() * 16;
                let len = column.len();
                BytesReaderKind::Fixed {
                    width: 16,
                    bytes: &values.as_bytes()[start..start + len * 16],
                    len,
                    nulls,
                }
            }
            (
                IrType::Dict {
                    value: value_ty, ..
                },
                IrData::Dict(dict),
            ) => {
                let inner =
                    Self::bind_mode(name, field, value_ty, dict.values().values(), uuid_only)?;
                BytesReaderKind::Dict {
                    keys: dict.keys_ref(),
                    outer_nulls: nulls,
                    values: Box::new(inner),
                }
            }
            _ => return Err(type_mismatch(field, label)),
        };
        Ok(Self { name, kind })
    }
}

impl<'a> ColumnReader<'a, &'a [u8]> for BytesReader<'a> {
    #[inline]
    fn len(&self) -> usize {
        match &self.kind {
            BytesReaderKind::Offsets32 { slice, .. } => slice.len(),
            BytesReaderKind::Offsets64 { slice, .. } => slice.len(),
            BytesReaderKind::Utf8Offsets32 { slice, .. } => slice.len(),
            BytesReaderKind::Utf8Offsets64 { slice, .. } => slice.len(),
            BytesReaderKind::Views { slice, .. } => slice.len(),
            BytesReaderKind::Utf8Views { slice, .. } => slice.len(),
            BytesReaderKind::Fixed { len, .. } => *len,
            BytesReaderKind::Dict { keys, .. } => keys.len(),
        }
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        match &self.kind {
            BytesReaderKind::Offsets32 { nulls, .. }
            | BytesReaderKind::Offsets64 { nulls, .. }
            | BytesReaderKind::Utf8Offsets32 { nulls, .. }
            | BytesReaderKind::Utf8Offsets64 { nulls, .. }
            | BytesReaderKind::Views { nulls, .. }
            | BytesReaderKind::Utf8Views { nulls, .. }
            | BytesReaderKind::Fixed { nulls, .. } => mask_is_null(*nulls, index),
            BytesReaderKind::Dict {
                keys,
                outer_nulls,
                values,
            } => {
                if mask_is_null(*outer_nulls, index) {
                    return true;
                }
                keys.get_usize(index).is_some_and(|k| {
                    k < <Self as ColumnReader<'a, &'a [u8]>>::len(values)
                        && <Self as ColumnReader<'a, &'a [u8]>>::is_null(values, k)
                })
            }
        }
    }

    #[inline]
    fn read(&self, index: usize) -> Result<&'a [u8]> {
        match &self.kind {
            BytesReaderKind::Offsets32 { slice, nulls } => {
                if index >= slice.len() {
                    return Err(out_of_bounds(self.name, index, slice.len()));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                Ok(slice.value(index))
            }
            BytesReaderKind::Offsets64 { slice, nulls } => {
                if index >= slice.len() {
                    return Err(out_of_bounds(self.name, index, slice.len()));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                Ok(slice.value(index))
            }
            BytesReaderKind::Utf8Offsets32 { slice, nulls } => {
                if index >= slice.len() {
                    return Err(out_of_bounds(self.name, index, slice.len()));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                Ok(slice.value(index).as_bytes())
            }
            BytesReaderKind::Utf8Offsets64 { slice, nulls } => {
                if index >= slice.len() {
                    return Err(out_of_bounds(self.name, index, slice.len()));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                Ok(slice.value(index).as_bytes())
            }
            BytesReaderKind::Views { slice, nulls } => {
                if index >= slice.len() {
                    return Err(out_of_bounds(self.name, index, slice.len()));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                Ok(slice.value(index))
            }
            BytesReaderKind::Utf8Views { slice, nulls } => {
                if index >= slice.len() {
                    return Err(out_of_bounds(self.name, index, slice.len()));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                Ok(slice.value(index).as_bytes())
            }
            BytesReaderKind::Fixed {
                width,
                bytes,
                len,
                nulls,
            } => {
                if index >= *len {
                    return Err(out_of_bounds(self.name, index, *len));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                let start = index * width;
                Ok(&bytes[start..start + width])
            }
            BytesReaderKind::Dict {
                keys,
                outer_nulls,
                values,
            } => {
                let len = keys.len();
                if index >= len {
                    return Err(out_of_bounds(self.name, index, len));
                }
                if outer_nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                let k = keys.get_usize(index).expect("validated non-null dict key");
                <Self as ColumnReader<'a, &'a [u8]>>::read(values, k)
            }
        }
    }
}

impl<'a> ParquetValueRead<'a> for &'a [u8] {
    type Reader = BytesReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        BytesReader::bind_mode(field.name(), field, field.data_type(), column, false)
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
        BytesReader::bind_mode(field.name(), field, field.data_type(), column, false)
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
        BytesReader::bind_mode(field.name(), field, field.data_type(), column, false)
    }
}

#[derive(Debug)]
enum StrReaderKind<'a> {
    Offsets32 {
        slice: &'a Utf8Values<i32>,
        nulls: Option<Mask<'a>>,
    },
    Offsets64 {
        slice: &'a Utf8Values<i64>,
        nulls: Option<Mask<'a>>,
    },
    Views {
        slice: &'a Utf8Views,
        nulls: Option<Mask<'a>>,
    },
    Dict {
        keys: DictKeysRef<'a>,
        outer_nulls: Option<Mask<'a>>,
        values: Box<StrReader<'a>>,
    },
}

/// Per-batch bound zero-copy UTF-8 string reader unifying `Utf8`, `LargeUtf8`,
/// `Utf8View`, and `Dict` columns without re-validating UTF-8 per row.
#[derive(Debug)]
pub struct StrReader<'a> {
    name: &'a str,
    kind: StrReaderKind<'a>,
}

impl<'a> StrReader<'a> {
    fn bind_inner(
        name: &'a str,
        field: &'a IrField,
        ty: &'a IrType,
        column: &'a IrColumn,
    ) -> Result<Self> {
        let nulls = column.mask();
        let kind = match (ty, column.data()) {
            (IrType::Utf8, IrData::Utf8(slice)) => StrReaderKind::Offsets32 { slice, nulls },
            (IrType::LargeUtf8, IrData::LargeUtf8(slice)) => {
                StrReaderKind::Offsets64 { slice, nulls }
            }
            (IrType::Utf8View, IrData::Utf8View(slice)) => StrReaderKind::Views { slice, nulls },
            (
                IrType::Dict {
                    value: value_ty, ..
                },
                IrData::Dict(dict),
            ) => {
                let inner = Self::bind_inner(name, field, value_ty, dict.values().values())?;
                StrReaderKind::Dict {
                    keys: dict.keys_ref(),
                    outer_nulls: nulls,
                    values: Box::new(inner),
                }
            }
            _ => return Err(type_mismatch(field, "str")),
        };
        Ok(Self { name, kind })
    }
}

impl<'a> ColumnReader<'a, &'a str> for StrReader<'a> {
    #[inline]
    fn len(&self) -> usize {
        match &self.kind {
            StrReaderKind::Offsets32 { slice, .. } => slice.len(),
            StrReaderKind::Offsets64 { slice, .. } => slice.len(),
            StrReaderKind::Views { slice, .. } => slice.len(),
            StrReaderKind::Dict { keys, .. } => keys.len(),
        }
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        match &self.kind {
            StrReaderKind::Offsets32 { nulls, .. }
            | StrReaderKind::Offsets64 { nulls, .. }
            | StrReaderKind::Views { nulls, .. } => mask_is_null(*nulls, index),
            StrReaderKind::Dict {
                keys,
                outer_nulls,
                values,
            } => {
                if mask_is_null(*outer_nulls, index) {
                    return true;
                }
                keys.get_usize(index).is_some_and(|k| {
                    k < <Self as ColumnReader<'a, &'a str>>::len(values)
                        && <Self as ColumnReader<'a, &'a str>>::is_null(values, k)
                })
            }
        }
    }

    #[inline]
    fn read(&self, index: usize) -> Result<&'a str> {
        match &self.kind {
            StrReaderKind::Offsets32 { slice, nulls } => {
                if index >= slice.len() {
                    return Err(out_of_bounds(self.name, index, slice.len()));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                Ok(slice.value(index))
            }
            StrReaderKind::Offsets64 { slice, nulls } => {
                if index >= slice.len() {
                    return Err(out_of_bounds(self.name, index, slice.len()));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                Ok(slice.value(index))
            }
            StrReaderKind::Views { slice, nulls } => {
                if index >= slice.len() {
                    return Err(out_of_bounds(self.name, index, slice.len()));
                }
                if nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                Ok(slice.value(index))
            }
            StrReaderKind::Dict {
                keys,
                outer_nulls,
                values,
            } => {
                let len = keys.len();
                if index >= len {
                    return Err(out_of_bounds(self.name, index, len));
                }
                if outer_nulls.is_some_and(|m| !m.is_valid(index)) {
                    return Err(unexpected_null(self.name, index));
                }
                let k = keys.get_usize(index).expect("validated non-null dict key");
                <Self as ColumnReader<'a, &'a str>>::read(values, k)
            }
        }
    }
}

impl<'a> ParquetValueRead<'a> for &'a str {
    type Reader = StrReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        StrReader::bind_inner(field.name(), field, field.data_type(), column)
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
        StrReader::bind_inner(field.name(), field, field.data_type(), column)
    }
}

/// Per-batch bound reader for `FixedSizeBinary(N)` and `Uuid` columns.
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
    /// Binds an `IrType::Uuid` column (including dictionary-encoded columns)
    /// as raw 16-byte arrays.
    pub(crate) fn bind_uuid(field: &'a IrField, column: &'a IrColumn, label: &str) -> Result<Self> {
        let mut ty = field.data_type();
        while let IrType::Dict { value, .. } = ty {
            ty = value;
        }
        if ty != &IrType::Uuid {
            return Err(type_mismatch(field, label));
        }
        Ok(FixedBytesReader {
            inner: BytesReader::bind_mode(field.name(), field, field.data_type(), column, true)?,
        })
    }
}

impl<'a, const N: usize> ParquetValueRead<'a> for [u8; N] {
    type Reader = FixedBytesReader<'a, N>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        let mut ty = field.data_type();
        while let IrType::Dict { value, .. } = ty {
            ty = value;
        }
        match ty {
            IrType::FixedSizeBinary(width) if *width as usize == N => Ok(FixedBytesReader {
                inner: BytesReader::bind_mode(
                    field.name(),
                    field,
                    field.data_type(),
                    column,
                    false,
                )?,
            }),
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
        base_offset: usize,
        size: usize,
        len: usize,
    },
}

impl ListLayout<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Offsets32(o) => o.len() - 1,
            Self::Offsets64(o) => o.len() - 1,
            Self::View32 { offsets, .. } => offsets.len(),
            Self::View64 { offsets, .. } => offsets.len(),
            Self::Fixed { len, .. } => *len,
        }
    }

    #[inline]
    fn range(&self, index: usize) -> std::ops::Range<usize> {
        match self {
            Self::Offsets32(o) => o[index] as usize..o[index + 1] as usize,
            Self::Offsets64(o) => o[index] as usize..o[index + 1] as usize,
            Self::View32 { offsets, sizes } => {
                let s = offsets[index] as usize;
                s..s + sizes[index] as usize
            }
            Self::View64 { offsets, sizes } => {
                let s = offsets[index] as usize;
                s..s + sizes[index] as usize
            }
            Self::Fixed {
                base_offset, size, ..
            } => {
                let s = *base_offset + index * *size;
                s..s + *size
            }
        }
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
        mask_is_null(self.nulls, index)
    }

    fn read(&self, index: usize) -> Result<Vec<T>> {
        let len = self.layout.len();
        if index >= len {
            return Err(out_of_bounds(self.name, index, len));
        }
        if self.is_null(index) {
            return Err(unexpected_null(self.name, index));
        }
        let range = self.layout.range(index);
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
        let nulls = column.mask();
        let (layout, child_col) = match column.data() {
            IrData::List { offsets, child } => {
                (ListLayout::Offsets32(offsets.as_slice()), child.as_ref())
            }
            IrData::LargeList { offsets, child } => {
                (ListLayout::Offsets64(offsets.as_slice()), child.as_ref())
            }
            IrData::ListView { ranges, child } => (
                ListLayout::View32 {
                    offsets: ranges.offsets_slice(),
                    sizes: ranges.sizes_slice(),
                },
                child.as_ref(),
            ),
            IrData::LargeListView { ranges, child } => (
                ListLayout::View64 {
                    offsets: ranges.offsets_slice(),
                    sizes: ranges.sizes_slice(),
                },
                child.as_ref(),
            ),
            IrData::FixedSizeList { size, child } => (
                ListLayout::Fixed {
                    base_offset: column.offset() * (*size as usize),
                    size: *size as usize,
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
    entry_offset: usize,
    nulls: Option<Mask<'a>>,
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
        let IrType::Map(map) = field.data_type() else {
            return Err(type_mismatch(field, "map"));
        };
        let IrData::List { offsets, child } = column.data() else {
            return Err(type_mismatch(field, "map list storage"));
        };
        if child.validity().is_some_and(|v| v.null_count() > 0) {
            return Err(type_mismatch(field, "non-nullable map entries"));
        }
        let IrData::Struct(entries) = child.data() else {
            return Err(type_mismatch(field, "map struct storage"));
        };
        if entries.len() != 2 {
            return Err(type_mismatch(field, "map key/value columns"));
        }
        Ok(Self {
            name: field.name(),
            offsets: offsets.as_slice(),
            entry_offset: child.offset(),
            nulls: column.mask(),
            keys: bind_k(&map.key, &entries[0])?,
            values: bind_v(&map.value, &entries[1])?,
            _marker: PhantomData,
        })
    }

    #[inline]
    fn entry_range(&self, index: usize) -> Result<std::ops::Range<usize>> {
        let len = self.offsets.len() - 1;
        if index >= len {
            return Err(out_of_bounds(self.name, index, len));
        }
        if self.nulls.is_some_and(|m| !m.is_valid(index)) {
            return Err(unexpected_null(self.name, index));
        }
        let base = self.entry_offset;
        Ok(base + self.offsets[index] as usize..base + self.offsets[index + 1] as usize)
    }
}

impl<'a, K, V> ColumnReader<'a, BTreeMap<K, V>> for MapReader<'a, K::Reader, V::Reader, K, V>
where
    K: ParquetValueRead<'a> + Ord,
    V: ParquetValueRead<'a>,
{
    #[inline]
    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        mask_is_null(self.nulls, index)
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
        self.offsets.len() - 1
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        mask_is_null(self.nulls, index)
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
