//! Built-in [`ColumnReader`] implementations over borrowed [`IrColumn`]s.
//!
//! Each reader resolves its column's validated storage view once in
//! [`ParquetValueRead::bind`], composing `LeafReader` (shared row-bounds and
//! NULL checks) with `MaybeDict` (shared dictionary indirection) so per-row
//! reads index directly into validated storage without re-checking offsets or
//! re-validating UTF-8.

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasher, Hash};
use std::marker::PhantomData;
use std::ops::Range;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_ir::column::Scalar;
use par1_ir::geospatial::GeospatialKind;
use par1_ir::schema::{BinaryLayout, IrField, IrType};
use par1_ir::{
    BinaryValues, BinaryViews, BitSlice, DictKeysRef, IrColumn, IrData, Utf8Values, Utf8Views,
};

use crate::__rt::BindMetadata;
use crate::{ColumnReader, DecimalRead, ParquetListElement, ParquetValueRead};

pub(super) fn type_mismatch(field: &IrField, expected: &str) -> ParquetError {
    ParquetError::invalid_input(format!(
        "column {:?}: cannot read {} as {expected}",
        field.name(),
        field.data_type()
    ))
}

pub(crate) fn unexpected_null(name: &str, index: usize) -> ParquetError {
    ParquetError::invalid_input(format!("column {name:?}: unexpected NULL at row {index}"))
}

pub(crate) fn out_of_bounds(name: &str, index: usize, len: usize) -> ParquetError {
    ParquetError::invalid_input(format!(
        "column {name:?}: row {index} out of bounds for length {len}"
    ))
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

#[inline]
pub(crate) fn mask_is_null(nulls: Option<BitSlice<'_>>, index: usize) -> bool {
    nulls.is_some_and(|m| index < m.len() && !m.is_valid(index))
}

/// Flat storage queried by [`LeafReader`] after verifying row bounds and
/// non-null validity.
trait LeafAccess<'a, T> {
    fn len(&self) -> usize;
    fn get(&self, name: &'a str, index: usize) -> Result<T>;
}

/// Flat leaf wrapper centralizing bounds checking and NULL enforcement across
/// column storage layouts.
#[derive(Debug)]
struct LeafReader<'a, K> {
    name: &'a str,
    nulls: Option<BitSlice<'a>>,
    kind: K,
}

impl<'a, K> LeafReader<'a, K> {
    #[inline]
    fn new(name: &'a str, column: &'a IrColumn, kind: K) -> Self {
        Self {
            name,
            nulls: column.mask(),
            kind,
        }
    }
}

impl<'a, T, K: LeafAccess<'a, T>> ColumnReader<'a, T> for LeafReader<'a, K> {
    #[inline]
    fn len(&self) -> usize {
        self.kind.len()
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        mask_is_null(self.nulls, index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<T> {
        let len = self.kind.len();
        if index >= len {
            return Err(out_of_bounds(self.name, index, len));
        }
        if self.nulls.is_some_and(|m| !m.is_valid(index)) {
            return Err(unexpected_null(self.name, index));
        }
        self.kind.get(self.name, index)
    }
}

impl<'a> LeafAccess<'a, usize> for DictKeysRef<'a> {
    #[inline]
    fn len(&self) -> usize {
        DictKeysRef::len(self)
    }

    #[inline]
    fn get(&self, name: &'a str, index: usize) -> Result<usize> {
        self.get_usize(index)
            .ok_or_else(|| out_of_bounds(name, index, self.len()))
    }
}

/// Wraps a leaf reader `R` to transparently traverse zero or more dictionary
/// indirection layers while honoring both key-level and value-level nulls.
#[derive(Debug)]
enum MaybeDict<'a, R> {
    Flat(R),
    Dict {
        keys: LeafReader<'a, DictKeysRef<'a>>,
        values: Box<Self>,
    },
}

impl<'a, R> MaybeDict<'a, R> {
    fn bind(
        name: &'a str,
        ty: &'a IrType,
        column: &'a IrColumn,
        bind_flat: &mut impl FnMut(&'a IrType, &'a IrColumn) -> Result<R>,
    ) -> Result<Self> {
        match (ty, column.data()) {
            (
                IrType::Dict {
                    value: value_ty, ..
                },
                IrData::Dict(dict),
            ) => {
                let inner = Self::bind(name, value_ty, dict.values().values(), bind_flat)?;
                Ok(Self::Dict {
                    keys: LeafReader::new(name, column, dict.keys_ref()),
                    values: Box::new(inner),
                })
            }
            _ => bind_flat(ty, column).map(Self::Flat),
        }
    }
}

impl<'a, T, R: ColumnReader<'a, T>> ColumnReader<'a, T> for MaybeDict<'a, R> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Flat(reader) => reader.len(),
            Self::Dict { keys, .. } => keys.kind.len(),
        }
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        match self {
            Self::Flat(reader) => reader.is_null(index),
            Self::Dict { keys, values } => {
                if mask_is_null(keys.nulls, index) {
                    return true;
                }
                keys.kind
                    .get_usize(index)
                    .is_some_and(|k| k < values.len() && values.is_null(k))
            }
        }
    }

    #[inline]
    fn read(&self, index: usize) -> Result<T> {
        match self {
            Self::Flat(reader) => reader.read(index),
            Self::Dict { keys, values } => values.read(keys.read(index)?),
        }
    }
}

macro_rules! delegate_inner_reader {
    ($item:ty $(, $map:expr)?) => {
        #[inline]
        fn len(&self) -> usize {
            self.inner.len()
        }

        #[inline]
        fn is_null(&self, index: usize) -> bool {
            self.inner.is_null(index)
        }

        #[inline]
        fn read(&self, index: usize) -> Result<$item> {
            self.inner.read(index)$(.map($map))?
        }
    };
}

impl<'a, T: Scalar> LeafAccess<'a, T> for &'a [T] {
    #[inline]
    fn len(&self) -> usize {
        <[T]>::len(self)
    }

    #[inline]
    fn get(&self, _name: &'a str, index: usize) -> Result<T> {
        Ok(self[index])
    }
}

/// Per-batch bound reader for contiguous non-decimal primitive scalar columns
/// (`i8`, `i16`, `u8`, `u16`, `u32`, `u64`, `f32`, `f64`), including
/// dictionary-encoded columns.
///
/// `u16` binds to both `IrType::UInt16` and `IrType::Float16` (exposing raw
/// IEEE 754 binary16 bit patterns).
#[derive(Debug)]
pub struct PrimitiveReader<'a, T: Scalar> {
    inner: MaybeDict<'a, LeafReader<'a, &'a [T]>>,
}

impl<'a, T: Scalar> PrimitiveReader<'a, T> {
    pub(super) fn bind_with(
        field: &'a IrField,
        column: &'a IrColumn,
        label: &str,
        mut extract: impl FnMut(&'a IrType, &'a IrColumn) -> Option<&'a [T]>,
    ) -> Result<Self> {
        let name = field.name();
        let inner = MaybeDict::bind(name, field.data_type(), column, &mut |ty, col| {
            let values = extract(ty, col).ok_or_else(|| type_mismatch(field, label))?;
            Ok(LeafReader::new(name, col, values))
        })?;
        Ok(Self { inner })
    }
}

impl<'a, T: Scalar> ColumnReader<'a, T> for PrimitiveReader<'a, T> {
    delegate_inner_reader!(T);
}

macro_rules! impl_primitive_read {
    ($($ty:ty => ($label:literal, $pat:pat)),+ $(,)?) => {$(
        impl<'a> ParquetValueRead<'a> for $ty {
            type Reader = PrimitiveReader<'a, $ty>;

            fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
                PrimitiveReader::bind_with(field, column, $label, |ty, col| {
                    if matches!(ty, $pat) {
                        col.as_scalar_slice::<$ty>()
                    } else {
                        None
                    }
                })
            }
        }
    )+};
}

impl_primitive_read!(
    i8  => ("i8",  IrType::Int8),
    i16 => ("i16", IrType::Int16),
    u8  => ("u8",  IrType::UInt8),
    u16 => ("u16", IrType::UInt16 | IrType::Float16),
    u32 => ("u32", IrType::UInt32),
    u64 => ("u64", IrType::UInt64),
    f32 => ("f32", IrType::Float32),
    f64 => ("f64", IrType::Float64),
);

#[derive(Debug)]
enum DecimalLeaf<'a, T: Scalar> {
    Native(&'a [T]),
    FromI32 {
        values: &'a [i32],
        convert: fn(&str, usize, i32) -> Result<T>,
    },
    FromI64 {
        values: &'a [i64],
        convert: fn(&str, usize, i64) -> Result<T>,
    },
    FromI128 {
        values: &'a [i128],
        convert: fn(&str, usize, i128) -> Result<T>,
    },
}

impl<'a, T: Scalar> LeafAccess<'a, T> for DecimalLeaf<'a, T> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Native(values) => values.len(),
            Self::FromI32 { values, .. } => values.len(),
            Self::FromI64 { values, .. } => values.len(),
            Self::FromI128 { values, .. } => values.len(),
        }
    }

    #[inline]
    fn get(&self, name: &'a str, index: usize) -> Result<T> {
        match self {
            Self::Native(values) => Ok(values[index]),
            Self::FromI32 { values, convert } => convert(name, index, values[index]),
            Self::FromI64 { values, convert } => convert(name, index, values[index]),
            Self::FromI128 { values, convert } => convert(name, index, values[index]),
        }
    }
}

/// Per-batch bound reader for `i32`, `i64`, and `i128` columns, covering
/// integer, raw temporal, and cross-width decimal reads (including
/// dictionary-encoded columns).
///
/// Unannotated reads via [`ParquetValueRead`] only accept scale-`0` decimal
/// columns so fractional decimal points are never silently dropped:
/// - `i32`: `Int32`, `Date32`, `Time32`, and scale-`0`
///   `Decimal32`/`Decimal64`/`Decimal128`.
/// - `i64`: `Int64`, `Date64`, `Time64`, `Timestamp`, `Duration`, and
///   scale-`0` `Decimal32`/`Decimal64`/`Decimal128`.
/// - `i128`: scale-`0` `Decimal32`, `Decimal64`, and `Decimal128`.
///
/// Fields annotated with `#[parquet(decimal(p, s))]` bind via [`DecimalRead`],
/// accepting matching scaled `Decimal32`/`Decimal64`/`Decimal128` columns of
/// any scale.
///
/// Narrowing decimal conversions (`Decimal64`/`Decimal128` into `i32`, or
/// `Decimal128` into `i64`) fail per row with [`ParquetError::invalid_input`]
/// if a value overflows the target integer width.
#[derive(Debug)]
pub struct DecimalReader<'a, T: Scalar> {
    inner: MaybeDict<'a, LeafReader<'a, DecimalLeaf<'a, T>>>,
}

impl<'a, T: Scalar> DecimalReader<'a, T> {
    fn bind_with(
        field: &'a IrField,
        column: &'a IrColumn,
        label: &str,
        mut extract: impl FnMut(&'a IrType, &'a IrColumn) -> Option<DecimalLeaf<'a, T>>,
    ) -> Result<Self> {
        let name = field.name();
        let inner = MaybeDict::bind(name, field.data_type(), column, &mut |ty, col| {
            let leaf = extract(ty, col).ok_or_else(|| type_mismatch(field, label))?;
            Ok(LeafReader::new(name, col, leaf))
        })?;
        Ok(Self { inner })
    }
}

impl<'a, T: Scalar> ColumnReader<'a, T> for DecimalReader<'a, T> {
    delegate_inner_reader!(T);
}

macro_rules! impl_decimal_read {
    ($($ty:ty => (
        $label:literal,
        unannotated: $native_pat:pat, { $($extra_pat:pat => $src_ty:ty => $variant:ident($convert:expr $(,)?)),+ $(,)? },
        annotated: $dec_native_pat:pat, { $($dec_extra_pat:pat => $dec_src_ty:ty => $dec_variant:ident($dec_convert:expr $(,)?)),+ $(,)? }
    )),+ $(,)?) => {$(
        impl<'a> ParquetValueRead<'a> for $ty {
            type Reader = DecimalReader<'a, $ty>;

            fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
                DecimalReader::bind_with(field, column, $label, |ty, col| match ty {
                    $native_pat => Some(DecimalLeaf::Native(col.as_scalar_slice::<$ty>()?)),
                    $(
                        $extra_pat => Some(DecimalLeaf::$variant {
                            values: col.as_scalar_slice::<$src_ty>()?,
                            convert: $convert,
                        }),
                    )+
                    _ => None,
                })
            }
        }

        impl<'a> DecimalRead<'a> for $ty {
            type DecimalReader = DecimalReader<'a, $ty>;

            fn bind_decimal(field: &'a IrField, column: &'a IrColumn) -> Result<Self::DecimalReader> {
                DecimalReader::bind_with(field, column, $label, |ty, col| match ty {
                    $dec_native_pat => Some(DecimalLeaf::Native(col.as_scalar_slice::<$ty>()?)),
                    $(
                        $dec_extra_pat => Some(DecimalLeaf::$dec_variant {
                            values: col.as_scalar_slice::<$dec_src_ty>()?,
                            convert: $dec_convert,
                        }),
                    )+
                    _ => None,
                })
            }
        }
    )+};
}

impl_decimal_read!(
    i32 => (
        "i32",
        unannotated: IrType::Int32 | IrType::Date32 | IrType::Time32(_) | IrType::Decimal32(_, 0), {
            IrType::Decimal64(_, 0) => i64 => FromI64(
                |n, i, x| i32::try_from(x).map_err(|_| decimal_overflow(n, i, x, "i32")),
            ),
            IrType::Decimal128(_, 0) => i128 => FromI128(
                |n, i, x| i32::try_from(x).map_err(|_| decimal_overflow(n, i, x, "i32")),
            ),
        },
        annotated: IrType::Decimal32(..), {
            IrType::Decimal64(..) => i64 => FromI64(
                |n, i, x| i32::try_from(x).map_err(|_| decimal_overflow(n, i, x, "i32")),
            ),
            IrType::Decimal128(..) => i128 => FromI128(
                |n, i, x| i32::try_from(x).map_err(|_| decimal_overflow(n, i, x, "i32")),
            ),
        }
    ),
    i64 => (
        "i64",
        unannotated: IrType::Int64
            | IrType::Date64
            | IrType::Time64(_)
            | IrType::Timestamp(..)
            | IrType::Duration(_)
            | IrType::Decimal64(_, 0), {
            IrType::Decimal32(_, 0) => i32 => FromI32(|_, _, x| Ok(i64::from(x))),
            IrType::Decimal128(_, 0) => i128 => FromI128(
                |n, i, x| i64::try_from(x).map_err(|_| decimal_overflow(n, i, x, "i64")),
            ),
        },
        annotated: IrType::Decimal64(..), {
            IrType::Decimal32(..) => i32 => FromI32(|_, _, x| Ok(i64::from(x))),
            IrType::Decimal128(..) => i128 => FromI128(
                |n, i, x| i64::try_from(x).map_err(|_| decimal_overflow(n, i, x, "i64")),
            ),
        }
    ),
    i128 => (
        "i128",
        unannotated: IrType::Decimal128(_, 0), {
            IrType::Decimal32(_, 0) => i32 => FromI32(|_, _, x| Ok(i128::from(x))),
            IrType::Decimal64(_, 0) => i64 => FromI64(|_, _, x| Ok(i128::from(x))),
        },
        annotated: IrType::Decimal128(..), {
            IrType::Decimal32(..) => i32 => FromI32(|_, _, x| Ok(i128::from(x))),
            IrType::Decimal64(..) => i64 => FromI64(|_, _, x| Ok(i128::from(x))),
        }
    ),
);

impl<'a> LeafAccess<'a, bool> for BitSlice<'a> {
    #[inline]
    fn len(&self) -> usize {
        BitSlice::len(self)
    }

    #[inline]
    fn get(&self, _name: &'a str, index: usize) -> Result<bool> {
        Ok(self.is_valid(index))
    }
}

/// Per-batch bound reader for packed boolean columns (including
/// dictionary-encoded columns).
#[derive(Debug)]
pub struct BoolReader<'a> {
    inner: MaybeDict<'a, LeafReader<'a, BitSlice<'a>>>,
}

impl<'a> ColumnReader<'a, bool> for BoolReader<'a> {
    delegate_inner_reader!(bool);
}

impl<'a> ParquetValueRead<'a> for bool {
    type Reader = BoolReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        let name = field.name();
        let inner = MaybeDict::bind(name, field.data_type(), column, &mut |ty, col| match (
            ty,
            col.data(),
        ) {
            (
                IrType::Boolean,
                IrData::Boolean {
                    values: bits,
                    offset,
                    len,
                },
            ) => {
                let values = BitSlice::try_new(bits.bytes(), *offset, *len)?;
                Ok(LeafReader::new(name, col, values))
            }
            _ => Err(type_mismatch(field, "bool")),
        })?;
        Ok(BoolReader { inner })
    }
}

#[derive(Debug)]
enum BytesReaderKind<'a> {
    Offsets32(&'a BinaryValues<i32>),
    Offsets64(&'a BinaryValues<i64>),
    Views(&'a BinaryViews),
    Fixed {
        width: usize,
        bytes: &'a [u8],
        len: usize,
    },
}

impl<'a> LeafAccess<'a, &'a [u8]> for BytesReaderKind<'a> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Offsets32(slice) => slice.len(),
            Self::Offsets64(slice) => slice.len(),
            Self::Views(slice) => slice.len(),
            Self::Fixed { len, .. } => *len,
        }
    }

    #[inline]
    fn get(&self, _name: &'a str, index: usize) -> Result<&'a [u8]> {
        Ok(match self {
            Self::Offsets32(slice) => slice.value(index),
            Self::Offsets64(slice) => slice.value(index),
            Self::Views(slice) => slice.value(index),
            Self::Fixed { width, bytes, .. } => {
                let start = index * width;
                &bytes[start..start + width]
            }
        })
    }
}

/// Per-batch bound zero-copy reader for byte slices across `Binary`,
/// `LargeBinary`, `BinaryView`, `Utf8`, `LargeUtf8`, `Utf8View`,
/// `FixedSizeBinary`, and `Dict` layouts.
#[derive(Debug)]
pub struct BytesReader<'a> {
    inner: MaybeDict<'a, LeafReader<'a, BytesReaderKind<'a>>>,
}

impl<'a> BytesReader<'a> {
    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self> {
        let name = field.name();
        let inner = MaybeDict::bind(name, field.data_type(), column, &mut |ty, col| {
            let kind = match (ty, col.data()) {
                (
                    IrType::Binary
                    | IrType::Geometry(BinaryLayout::Binary, _)
                    | IrType::Geography(BinaryLayout::Binary, _),
                    IrData::Binary(slice),
                ) => BytesReaderKind::Offsets32(slice),
                (IrType::Utf8, IrData::Utf8(slice)) => {
                    BytesReaderKind::Offsets32(slice.as_binary())
                }
                (
                    IrType::LargeBinary
                    | IrType::Geometry(BinaryLayout::LargeBinary, _)
                    | IrType::Geography(BinaryLayout::LargeBinary, _),
                    IrData::LargeBinary(slice),
                ) => BytesReaderKind::Offsets64(slice),
                (IrType::LargeUtf8, IrData::LargeUtf8(slice)) => {
                    BytesReaderKind::Offsets64(slice.as_binary())
                }
                (
                    IrType::BinaryView
                    | IrType::Geometry(BinaryLayout::BinaryView, _)
                    | IrType::Geography(BinaryLayout::BinaryView, _),
                    IrData::BinaryView(slice),
                ) => BytesReaderKind::Views(slice),
                (IrType::Utf8View, IrData::Utf8View(slice)) => {
                    BytesReaderKind::Views(slice.as_binary())
                }
                (
                    IrType::FixedSizeBinary(w),
                    IrData::Fixed {
                        width,
                        align_log2: 0,
                        ..
                    },
                ) if w == width => {
                    let (width, bytes) = col
                        .as_fixed_bytes()
                        .ok_or_else(|| type_mismatch(field, "&[u8]"))?;
                    BytesReaderKind::Fixed {
                        width,
                        bytes,
                        len: col.len(),
                    }
                }
                _ => return Err(type_mismatch(field, "&[u8]")),
            };
            Ok(LeafReader::new(name, col, kind))
        })?;
        Ok(Self { inner })
    }

    pub(crate) fn bind_geospatial(
        field: &'a IrField,
        column: &'a IrColumn,
        expected_kind: GeospatialKind,
    ) -> Result<Self> {
        let label = match expected_kind {
            GeospatialKind::Geometry => "Geometry",
            GeospatialKind::Geography => "Geography",
        };
        let name = field.name();
        let inner = MaybeDict::bind(name, field.data_type(), column, &mut |ty, col| {
            let kind = match (expected_kind, ty, col.data()) {
                (
                    GeospatialKind::Geometry,
                    IrType::Geometry(BinaryLayout::Binary, _),
                    IrData::Binary(slice),
                )
                | (
                    GeospatialKind::Geography,
                    IrType::Geography(BinaryLayout::Binary, _),
                    IrData::Binary(slice),
                ) => BytesReaderKind::Offsets32(slice),
                (
                    GeospatialKind::Geometry,
                    IrType::Geometry(BinaryLayout::LargeBinary, _),
                    IrData::LargeBinary(slice),
                )
                | (
                    GeospatialKind::Geography,
                    IrType::Geography(BinaryLayout::LargeBinary, _),
                    IrData::LargeBinary(slice),
                ) => BytesReaderKind::Offsets64(slice),
                (
                    GeospatialKind::Geometry,
                    IrType::Geometry(BinaryLayout::BinaryView, _),
                    IrData::BinaryView(slice),
                )
                | (
                    GeospatialKind::Geography,
                    IrType::Geography(BinaryLayout::BinaryView, _),
                    IrData::BinaryView(slice),
                ) => BytesReaderKind::Views(slice),
                _ => return Err(type_mismatch(field, label)),
            };
            Ok(LeafReader::new(name, col, kind))
        })?;
        Ok(Self { inner })
    }
}

impl<'a> ColumnReader<'a, &'a [u8]> for BytesReader<'a> {
    delegate_inner_reader!(&'a [u8]);
}

impl<'a> ParquetValueRead<'a> for &'a [u8] {
    type Reader = BytesReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        BytesReader::bind(field, column)
    }
}

impl<'a> ColumnReader<'a, Vec<u8>> for BytesReader<'a> {
    delegate_inner_reader!(Vec<u8>, <[u8]>::to_vec);
}

impl<'a> ParquetValueRead<'a> for Vec<u8> {
    type Reader = BytesReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        BytesReader::bind(field, column)
    }
}

impl<'a> ColumnReader<'a, Bytes> for BytesReader<'a> {
    delegate_inner_reader!(Bytes, Bytes::copy_from_slice);
}

impl<'a> ParquetValueRead<'a> for Bytes {
    type Reader = BytesReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        BytesReader::bind(field, column)
    }
}

#[derive(Debug)]
enum StrReaderKind<'a> {
    Offsets32(&'a Utf8Values<i32>),
    Offsets64(&'a Utf8Values<i64>),
    Views(&'a Utf8Views),
}

impl<'a> LeafAccess<'a, &'a str> for StrReaderKind<'a> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Offsets32(slice) => slice.len(),
            Self::Offsets64(slice) => slice.len(),
            Self::Views(slice) => slice.len(),
        }
    }

    #[inline]
    fn get(&self, _name: &'a str, index: usize) -> Result<&'a str> {
        Ok(match self {
            Self::Offsets32(slice) => slice.value(index),
            Self::Offsets64(slice) => slice.value(index),
            Self::Views(slice) => slice.value(index),
        })
    }
}

/// Per-batch bound zero-copy UTF-8 string reader unifying `Utf8`, `LargeUtf8`,
/// `Utf8View`, and `Dict` columns without re-validating UTF-8 per row.
#[derive(Debug)]
pub struct StrReader<'a> {
    inner: MaybeDict<'a, LeafReader<'a, StrReaderKind<'a>>>,
}

impl<'a> StrReader<'a> {
    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self> {
        let name = field.name();
        let inner = MaybeDict::bind(name, field.data_type(), column, &mut |ty, col| {
            let kind = match (ty, col.data()) {
                (IrType::Utf8, IrData::Utf8(slice)) => StrReaderKind::Offsets32(slice),
                (IrType::LargeUtf8, IrData::LargeUtf8(slice)) => StrReaderKind::Offsets64(slice),
                (IrType::Utf8View, IrData::Utf8View(slice)) => StrReaderKind::Views(slice),
                _ => return Err(type_mismatch(field, "str")),
            };
            Ok(LeafReader::new(name, col, kind))
        })?;
        Ok(Self { inner })
    }
}

impl<'a> ColumnReader<'a, &'a str> for StrReader<'a> {
    delegate_inner_reader!(&'a str);
}

impl<'a> ParquetValueRead<'a> for &'a str {
    type Reader = StrReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        StrReader::bind(field, column)
    }
}

impl<'a> ColumnReader<'a, String> for StrReader<'a> {
    delegate_inner_reader!(String, str::to_owned);
}

impl<'a> ParquetValueRead<'a> for String {
    type Reader = StrReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        StrReader::bind(field, column)
    }
}

#[derive(Debug)]
struct FixedBytesLeaf<'a, const N: usize> {
    bytes: &'a [u8],
    len: usize,
}

impl<'a, const N: usize> LeafAccess<'a, [u8; N]> for FixedBytesLeaf<'a, N> {
    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn get(&self, _name: &'a str, index: usize) -> Result<[u8; N]> {
        let start = index * N;
        Ok(self.bytes[start..start + N]
            .try_into()
            .expect("validated fixed-size binary width"))
    }
}

/// Per-batch bound reader for fixed-width byte arrays (`[u8; N]`), including
/// dictionary-encoded columns.
///
/// Fixed-width binary and UUID columns are kept strictly separate:
/// - Plain `[u8; N]` (`ParquetValueRead`) accepts only
///   `IrType::FixedSizeBinary(N)` and rejects `IrType::Uuid`.
/// - `#[parquet(uuid)]` fields ([`UuidRead`](crate::UuidRead) on `[u8; 16]`
///   and `uuid::Uuid`) accept only `IrType::Uuid` and reject unannotated
///   `IrType::FixedSizeBinary(16)`.
#[derive(Debug)]
pub struct FixedBytesReader<'a, const N: usize> {
    inner: MaybeDict<'a, LeafReader<'a, FixedBytesLeaf<'a, N>>>,
}

impl<'a, const N: usize> FixedBytesReader<'a, N> {
    fn bind_fixed(
        field: &'a IrField,
        column: &'a IrColumn,
        label: &str,
        uuid_only: bool,
    ) -> Result<Self> {
        let name = field.name();
        let inner = MaybeDict::bind(name, field.data_type(), column, &mut |ty, col| {
            let IrData::Fixed {
                width,
                align_log2: 0,
                ..
            } = col.data()
            else {
                return Err(type_mismatch(field, label));
            };
            let matches = if uuid_only {
                ty == &IrType::Uuid && *width == 16 && N == 16
            } else {
                matches!(ty, IrType::FixedSizeBinary(w) if w == width && *width as usize == N)
            };
            if !matches {
                return Err(type_mismatch(field, label));
            }
            let (_, bytes) = col
                .as_fixed_bytes()
                .ok_or_else(|| type_mismatch(field, label))?;
            Ok(LeafReader::new(
                name,
                col,
                FixedBytesLeaf {
                    bytes,
                    len: col.len(),
                },
            ))
        })?;
        Ok(Self { inner })
    }
}

impl<'a, const N: usize> ColumnReader<'a, [u8; N]> for FixedBytesReader<'a, N> {
    delegate_inner_reader!([u8; N]);
}

impl<'a> FixedBytesReader<'a, 16> {
    /// Binds an `IrType::Uuid` column (including dictionary-encoded columns)
    /// as raw 16-byte arrays.
    pub(crate) fn bind_uuid(field: &'a IrField, column: &'a IrColumn, label: &str) -> Result<Self> {
        Self::bind_fixed(field, column, label, true)
    }
}

impl<'a, const N: usize> ParquetValueRead<'a> for [u8; N] {
    type Reader = FixedBytesReader<'a, N>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        FixedBytesReader::bind_fixed(field, column, &format!("[u8; {N}]"), false)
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

    fn bind_with_metadata(
        field: &'a IrField,
        column: &'a IrColumn,
        metadata: BindMetadata<'_>,
    ) -> Result<Self::Reader> {
        Ok(OptionReader {
            inner: T::bind_with_metadata(field, column, metadata)?,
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

impl<'a> LeafAccess<'a, Range<usize>> for ListLayout<'a> {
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
    fn get(&self, _name: &'a str, index: usize) -> Result<Range<usize>> {
        Ok(match self {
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
        })
    }
}

/// Per-batch bound reader for `List`, `LargeList`, `ListView`, `LargeListView`,
/// and `FixedSizeList` columns.
#[derive(Debug)]
pub struct ListReader<'a, R> {
    ranges: LeafReader<'a, ListLayout<'a>>,
    child: R,
}

impl<'a, T, R> ColumnReader<'a, Vec<T>> for ListReader<'a, R>
where
    R: ColumnReader<'a, T>,
{
    #[inline]
    fn len(&self) -> usize {
        self.ranges.len()
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        self.ranges.is_null(index)
    }

    fn read(&self, index: usize) -> Result<Vec<T>> {
        let range = self.ranges.read(index)?;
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
        Self::bind_with_metadata(field, column, BindMetadata::None)
    }

    fn bind_with_metadata(
        field: &'a IrField,
        column: &'a IrColumn,
        metadata: BindMetadata<'_>,
    ) -> Result<Self::Reader> {
        let Some(elem_field) = field.data_type().list_element() else {
            return Err(type_mismatch(field, "Vec<T>"));
        };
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
            IrData::FixedSizeList { size, child, .. } => (
                ListLayout::Fixed {
                    base_offset: column.offset() * (*size as usize),
                    size: *size as usize,
                    len: column.len(),
                },
                child.as_ref(),
            ),
            _ => return Err(type_mismatch(field, "Vec<T>")),
        };
        let child = T::bind_with_metadata(elem_field, child_col, metadata)?;
        Ok(ListReader {
            ranges: LeafReader::new(field.name(), column, layout),
            child,
        })
    }
}

#[derive(Debug)]
struct MapOffsets<'a> {
    offsets: &'a [i32],
    entry_offset: usize,
}

impl<'a> LeafAccess<'a, Range<usize>> for MapOffsets<'a> {
    #[inline]
    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    fn get(&self, _name: &'a str, index: usize) -> Result<Range<usize>> {
        let base = self.entry_offset;
        Ok(base + self.offsets[index] as usize..base + self.offsets[index + 1] as usize)
    }
}

/// Per-batch bound reader for `Map` columns.
#[derive(Debug)]
pub struct MapReader<'a, KR, VR, K, V> {
    ranges: LeafReader<'a, MapOffsets<'a>>,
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
        let IrData::Struct {
            fields: entries, ..
        } = child.data()
        else {
            return Err(type_mismatch(field, "map struct storage"));
        };
        if entries.len() != 2 {
            return Err(type_mismatch(field, "map key/value columns"));
        }
        let map_offsets = MapOffsets {
            offsets: offsets.as_slice(),
            entry_offset: child.offset(),
        };
        Ok(Self {
            ranges: LeafReader::new(field.name(), column, map_offsets),
            keys: bind_k(&map.key, &entries[0])?,
            values: bind_v(&map.value, &entries[1])?,
            _marker: PhantomData,
        })
    }
}

impl<'a, K, V> ColumnReader<'a, BTreeMap<K, V>> for MapReader<'a, K::Reader, V::Reader, K, V>
where
    K: ParquetValueRead<'a> + Ord,
    V: ParquetValueRead<'a>,
{
    #[inline]
    fn len(&self) -> usize {
        self.ranges.len()
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        self.ranges.is_null(index)
    }

    fn read(&self, index: usize) -> Result<BTreeMap<K, V>> {
        let range = self.ranges.read(index)?;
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
        Self::bind_with_metadata(field, column, BindMetadata::None)
    }

    fn bind_with_metadata(
        field: &'a IrField,
        column: &'a IrColumn,
        metadata: BindMetadata<'_>,
    ) -> Result<Self::Reader> {
        MapReader::bind_map(
            field,
            column,
            |k_field, k_col| K::bind_with_metadata(k_field, k_col, metadata),
            |v_field, v_col| V::bind_with_metadata(v_field, v_col, metadata),
        )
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
        self.ranges.len()
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        self.ranges.is_null(index)
    }

    fn read(&self, index: usize) -> Result<HashMap<K, V, S>> {
        let range = self.ranges.read(index)?;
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
        Self::bind_with_metadata(field, column, BindMetadata::None)
    }

    fn bind_with_metadata(
        field: &'a IrField,
        column: &'a IrColumn,
        metadata: BindMetadata<'_>,
    ) -> Result<Self::Reader> {
        MapReader::bind_map(
            field,
            column,
            |k_field, k_col| K::bind_with_metadata(k_field, k_col, metadata),
            |v_field, v_col| V::bind_with_metadata(v_field, v_col, metadata),
        )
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

#[cfg(test)]
mod tests {
    use par1_ir::{DictKey, DictKeys, Dictionary, IrBuf, IrColumn, RawBuf, SharedDict, Validity};

    use super::*;

    fn dict_bool_type(inner: IrType) -> IrType {
        IrType::Dict {
            key: DictKey::U8,
            value: Box::new(inner),
            ordered: false,
        }
    }

    #[test]
    fn bool_reader_decodes_dictionary_key_and_value_nulls() {
        // Logical dictionary table at bit offset 1: [false, true, null].
        let val_validity = Validity::try_new(RawBuf::from_vec(vec![0b0000_0011u8]), 0, 3).unwrap();
        let dict_vals =
            IrColumn::from_bool(RawBuf::from_vec(vec![0b0000_0100u8]), 1, 3, val_validity).unwrap();
        let key_validity = Validity::try_new(RawBuf::from_vec(vec![0b0001_1101u8]), 0, 5).unwrap();
        let keys = DictKeys::U8(IrBuf::from_vec(vec![1u8, 99, 0, 2, 1]));
        let column = IrColumn::try_new_dict(keys, SharedDict::new(dict_vals), 0, 5, key_validity)
            .expect("valid bool dictionary");
        let field = IrField::new("flag", dict_bool_type(IrType::Boolean), true);

        let opt_reader = <Option<bool> as ParquetValueRead<'_>>::bind(&field, &column).unwrap();
        let expected = [Some(true), None, Some(false), None, Some(true)];
        assert_eq!(opt_reader.len(), expected.len());
        for (i, want) in expected.into_iter().enumerate() {
            assert_eq!(opt_reader.is_null(i), want.is_none(), "row {i}");
            assert_eq!(opt_reader.read(i).unwrap(), want, "row {i}");
        }
        assert!(opt_reader.read(5).is_err());

        let reader = <bool as ParquetValueRead<'_>>::bind(&field, &column).unwrap();
        assert!(reader.read(0).unwrap());
        assert!(reader.read(1).is_err());
        assert!(!reader.read(2).unwrap());
        assert!(reader.read(3).is_err());
        assert!(reader.read(5).is_err());

        // Nested dictionary indirection reuses the same `MaybeDict` wrapper.
        let outer_keys = DictKeys::U8(IrBuf::from_vec(vec![2u8, 0, 3]));
        let outer_dict = Dictionary::try_new(outer_keys, SharedDict::new(column), 0, 3).unwrap();
        let outer_col = IrColumn::from_dict(outer_dict, None).unwrap();
        let outer_field = IrField::new(
            "flag",
            dict_bool_type(dict_bool_type(IrType::Boolean)),
            true,
        );
        let nested =
            <Option<bool> as ParquetValueRead<'_>>::bind(&outer_field, &outer_col).unwrap();
        assert_eq!(nested.read(0).unwrap(), Some(false));
        assert_eq!(nested.read(1).unwrap(), Some(true));
        assert_eq!(nested.read(2).unwrap(), None);

        // Non-boolean dictionary value type is still rejected.
        let bad_vals =
            IrColumn::from_typed(&IrType::Int32, IrBuf::from_vec(vec![1i32]), 0, 1, None).unwrap();
        let bad_dict = Dictionary::try_new(
            DictKeys::U8(IrBuf::from_vec(vec![0u8])),
            SharedDict::new(bad_vals),
            0,
            1,
        )
        .unwrap();
        let bad_col = IrColumn::from_dict(bad_dict, None).unwrap();
        let bad_field = IrField::new("flag", dict_bool_type(IrType::Int32), false);
        assert!(<bool as ParquetValueRead<'_>>::bind(&bad_field, &bad_col).is_err());
    }

    #[test]
    fn unannotated_integer_readers_require_scale_zero_while_decimal_read_allows_scaled() {
        let col32 = IrColumn::from_typed(
            &IrType::Decimal32(9, 2),
            IrBuf::from_vec(vec![1234i32, -9876]),
            0,
            2,
            None,
        )
        .unwrap();
        let col64 = IrColumn::from_typed(
            &IrType::Decimal64(18, 4),
            IrBuf::from_vec(vec![12_3456i64, -98_7654]),
            0,
            2,
            None,
        )
        .unwrap();
        let col128 = IrColumn::from_typed(
            &IrType::Decimal128(30, 6),
            IrBuf::from_vec(vec![12_345_678_i128, -98_765_432]),
            0,
            2,
            None,
        )
        .unwrap();

        let f32_scaled = IrField::new("d32", IrType::Decimal32(9, 2), false);
        let f64_scaled = IrField::new("d64", IrType::Decimal64(18, 4), false);
        let f128_scaled = IrField::new("d128", IrType::Decimal128(30, 6), false);

        // Unannotated i32/i64/i128 and Option wrappers reject non-zero scale across all widths.
        for (field, col) in [
            (&f32_scaled, &col32),
            (&f64_scaled, &col64),
            (&f128_scaled, &col128),
        ] {
            assert!(<i32 as ParquetValueRead<'_>>::bind(field, col).is_err());
            assert!(<Option<i32> as ParquetValueRead<'_>>::bind(field, col).is_err());
            assert!(<i64 as ParquetValueRead<'_>>::bind(field, col).is_err());
            assert!(<Option<i64> as ParquetValueRead<'_>>::bind(field, col).is_err());
            assert!(<i128 as ParquetValueRead<'_>>::bind(field, col).is_err());
            assert!(<Option<i128> as ParquetValueRead<'_>>::bind(field, col).is_err());
        }

        // Dictionary-encoded scaled decimals are also rejected by unannotated integers.
        let dict_col = IrColumn::from_dict(
            Dictionary::try_new(
                DictKeys::U8(IrBuf::from_vec(vec![0u8, 1])),
                SharedDict::new(col32.clone()),
                0,
                2,
            )
            .unwrap(),
            None,
        )
        .unwrap();
        let dict_field = IrField::new("d32_dict", dict_bool_type(IrType::Decimal32(9, 2)), false);
        assert!(<i32 as ParquetValueRead<'_>>::bind(&dict_field, &dict_col).is_err());
        assert!(<i64 as ParquetValueRead<'_>>::bind(&dict_field, &dict_col).is_err());
        assert!(<i128 as ParquetValueRead<'_>>::bind(&dict_field, &dict_col).is_err());

        // Annotated DecimalRead accepts scaled decimals (including cross-width and dictionary).
        let r32 = <i32 as DecimalRead<'_>>::bind_decimal(&f32_scaled, &col32).unwrap();
        assert_eq!(r32.read(0).unwrap(), 1234);
        assert_eq!(r32.read(1).unwrap(), -9876);
        let r32_dict = <i32 as DecimalRead<'_>>::bind_decimal(&dict_field, &dict_col).unwrap();
        assert_eq!(r32_dict.read(0).unwrap(), 1234);
        assert_eq!(r32_dict.read(1).unwrap(), -9876);
        let r64_from_32 = <i64 as DecimalRead<'_>>::bind_decimal(&f32_scaled, &col32).unwrap();
        assert_eq!(r64_from_32.read(0).unwrap(), 1234);
        let r128 = <Option<i128> as DecimalRead<'_>>::bind_decimal(&f128_scaled, &col128).unwrap();
        assert_eq!(r128.read(0).unwrap(), Some(12_345_678));

        // Scale-0 decimals continue to bind into unannotated i32/i64/i128 across widths.
        let f32_zero = IrField::new("d32z", IrType::Decimal32(9, 0), false);
        let f64_zero = IrField::new("d64z", IrType::Decimal64(18, 0), false);
        let f128_zero = IrField::new("d128z", IrType::Decimal128(38, 0), false);
        let c32z = IrColumn::from_typed(
            &IrType::Decimal32(9, 0),
            IrBuf::from_vec(vec![42i32]),
            0,
            1,
            None,
        )
        .unwrap();
        let c64z = IrColumn::from_typed(
            &IrType::Decimal64(18, 0),
            IrBuf::from_vec(vec![42i64]),
            0,
            1,
            None,
        )
        .unwrap();
        let c128z = IrColumn::from_typed(
            &IrType::Decimal128(38, 0),
            IrBuf::from_vec(vec![42i128]),
            0,
            1,
            None,
        )
        .unwrap();
        for (field, col) in [(&f32_zero, &c32z), (&f64_zero, &c64z), (&f128_zero, &c128z)] {
            assert_eq!(
                <i32 as ParquetValueRead<'_>>::bind(field, col)
                    .unwrap()
                    .read(0)
                    .unwrap(),
                42
            );
            assert_eq!(
                <i64 as ParquetValueRead<'_>>::bind(field, col)
                    .unwrap()
                    .read(0)
                    .unwrap(),
                42
            );
            assert_eq!(
                <i128 as ParquetValueRead<'_>>::bind(field, col)
                    .unwrap()
                    .read(0)
                    .unwrap(),
                42
            );
        }
    }
}
