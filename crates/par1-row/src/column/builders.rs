//! Built-in [`ColumnBuilder`] implementations for [`IrColumn`].
//!
//! - [`ColumnBuilder::push_null_slot`] writes a placeholder so an outer
//!   [`OptionBuilder`] stays aligned with its validity bitmap.
//! - [`ColumnBuilder::finish`] resets the builder for reuse (including the
//!   leading `0` offset on variable-width, list, and map builders) and fails
//!   with [`ParquetError::invalid_input`] on `i32` offset overflow.

use std::collections::{BTreeMap, HashMap};
use std::hash::BuildHasher;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBuilder;
use par1_ir::column::IrBuf;
use par1_ir::schema::{IrField, IrType};
use par1_ir::{BinaryValues, IrColumn, IrMap, Offsets, RawBuf, Utf8Values};

use crate::{
    ColumnBuilder, ParquetListElement, ParquetType, ParquetValueWrite, assert_non_null_map_key,
};

fn overflow_i32(what: &str, len: usize) -> ParquetError {
    ParquetError::invalid_input(format!("{what} length {len} exceeds i32::MAX"))
}

/// Builder for contiguous non-decimal primitive values (`i8`..`i64`,
/// `u8`..`u64`, `f32`, `f64`).
#[derive(Debug)]
pub struct PrimitiveBuilder<T> {
    values: Vec<T>,
}

impl<T> Default for PrimitiveBuilder<T> {
    fn default() -> Self {
        Self { values: Vec::new() }
    }
}

macro_rules! impl_primitive {
    ($($ty:ty => ($data_type:expr, $list_elem:tt)),+ $(,)?) => {$(
        impl ParquetType for $ty {
            fn data_type() -> IrType {
                $data_type
            }
        }

        impl_list_elem!($ty, $list_elem);

        impl ColumnBuilder<$ty> for PrimitiveBuilder<$ty> {
            #[inline]
            fn reserve(&mut self, additional: usize) {
                self.values.reserve(additional);
            }

            #[inline]
            fn push(&mut self, value: &$ty) -> Result<()> {
                self.values.push(*value);
                Ok(())
            }

            #[inline]
            fn push_null_slot(&mut self) {
                self.values.push(<$ty>::default());
            }

            #[inline]
            fn len(&self) -> usize {
                self.values.len()
            }

            fn finish(&mut self) -> Result<IrColumn> {
                let values = std::mem::take(&mut self.values);
                let len = values.len();
                Ok(IrColumn::from_typed(&$data_type, IrBuf::from_vec(values), 0, len, None)?)
            }
        }

        impl ParquetValueWrite for $ty {
            type Builder = PrimitiveBuilder<$ty>;
        }
    )+};
}

macro_rules! impl_list_elem {
    ($ty:ty, yes) => {
        impl ParquetListElement for $ty {}
    };
    ($ty:ty, no) => {};
}

impl_primitive!(
    i8   => (IrType::Int8, yes),
    i16  => (IrType::Int16, yes),
    i32  => (IrType::Int32, yes),
    i64  => (IrType::Int64, yes),
    u8   => (IrType::UInt8, no),
    u16  => (IrType::UInt16, yes),
    u32  => (IrType::UInt32, yes),
    u64  => (IrType::UInt64, yes),
    f32  => (IrType::Float32, yes),
    f64  => (IrType::Float64, yes),
);

/// Builder for Parquet decimal values (`Decimal32` on `i32`, `Decimal64` on
/// `i64`, `Decimal128` on `i128`), rejecting non-null values with `|v| >= 10^P`
/// with [`ParquetError::invalid_input`].
#[derive(Debug)]
pub struct DecimalBuilder<T, const P: u8, const S: i8> {
    values: Vec<T>,
}

impl<T, const P: u8, const S: i8> Default for DecimalBuilder<T, P, S> {
    fn default() -> Self {
        Self { values: Vec::new() }
    }
}

#[cold]
#[inline(never)]
fn decimal_precision_overflow(value: impl std::fmt::Display, precision: u8) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "decimal value {value} exceeds precision {precision} (must satisfy |v| < 10^{precision})"
    ))
}

macro_rules! impl_decimal_builder {
    ($($ty:ty => ($unsigned:ty, $max_p:literal, $ctor:path)),+ $(,)?) => {$(
        impl<const P: u8, const S: i8> ColumnBuilder<$ty> for DecimalBuilder<$ty, P, S> {
            #[inline]
            fn reserve(&mut self, additional: usize) {
                self.values.reserve(additional);
            }

            #[inline]
            fn push(&mut self, value: &$ty) -> Result<()> {
                let max_exclusive: $unsigned = const {
                    assert!(
                        P >= 1 && P <= $max_p,
                        "decimal precision out of range for integer width"
                    );
                    assert!(
                        S >= 0 && S <= P as i8,
                        "decimal scale must be in 0..=precision"
                    );
                    <$unsigned>::pow(10, P as u32)
                };
                if value.unsigned_abs() >= max_exclusive {
                    return Err(decimal_precision_overflow(*value, P));
                }
                self.values.push(*value);
                Ok(())
            }

            #[inline]
            fn push_null_slot(&mut self) {
                self.values.push(0);
            }

            #[inline]
            fn len(&self) -> usize {
                self.values.len()
            }

            fn finish(&mut self) -> Result<IrColumn> {
                const {
                    assert!(
                        P >= 1 && P <= $max_p,
                        "decimal precision out of range for integer width"
                    );
                    assert!(
                        S >= 0 && S <= P as i8,
                        "decimal scale must be in 0..=precision"
                    );
                }
                let values = std::mem::take(&mut self.values);
                let len = values.len();
                Ok(IrColumn::from_typed(
                    &$ctor(P, S),
                    IrBuf::from_vec(values),
                    0,
                    len,
                    None,
                )?)
            }
        }
    )+};
}

impl_decimal_builder!(
    i32  => (u32,  9,  IrType::Decimal32),
    i64  => (u64,  18, IrType::Decimal64),
    i128 => (u128, 38, IrType::Decimal128),
);

impl ParquetType for i128 {
    fn data_type() -> IrType {
        IrType::Decimal128(38, 0)
    }
}

impl ParquetListElement for i128 {}

impl ParquetValueWrite for i128 {
    type Builder = DecimalBuilder<i128, 38, 0>;
}

/// Builder for packed LSB-first boolean values.
#[derive(Debug, Default)]
pub struct BoolBuilder {
    bits: BitBuilder,
}

impl ParquetType for bool {
    fn data_type() -> IrType {
        IrType::Boolean
    }
}

impl ParquetListElement for bool {}

impl ColumnBuilder<bool> for BoolBuilder {
    #[inline]
    fn reserve(&mut self, additional: usize) {
        self.bits.reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: &bool) -> Result<()> {
        self.bits.append(*value);
        Ok(())
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.bits.append(false);
    }

    #[inline]
    fn len(&self) -> usize {
        self.bits.len()
    }

    fn finish(&mut self) -> Result<IrColumn> {
        let len = self.bits.len();
        let bitmap = std::mem::take(&mut self.bits).finish_bit_buf();
        let (bits, offset, _) = bitmap.into_parts();
        Ok(IrColumn::from_bool(bits, offset, len, None)?)
    }
}

impl ParquetValueWrite for bool {
    type Builder = BoolBuilder;
}

/// Builder for 32-bit offset variable-length UTF-8 string (`UTF8 = true`) or
/// raw binary (`UTF8 = false`) columns.
#[derive(Debug)]
pub struct OffsetBytesBuilder<const UTF8: bool> {
    offsets: Vec<i32>,
    values: Vec<u8>,
}

impl<const UTF8: bool> Default for OffsetBytesBuilder<UTF8> {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            values: Vec::new(),
        }
    }
}

impl<const UTF8: bool> OffsetBytesBuilder<UTF8> {
    #[inline]
    fn push_raw(&mut self, bytes: &[u8]) -> Result<()> {
        let what = if UTF8 {
            "string column"
        } else {
            "binary column"
        };
        let next = self
            .values
            .len()
            .checked_add(bytes.len())
            .ok_or_else(|| overflow_i32(what, usize::MAX))?;
        let end = i32::try_from(next).map_err(|_| overflow_i32(what, next))?;
        self.values.extend_from_slice(bytes);
        self.offsets.push(end);
        Ok(())
    }

    #[inline]
    fn push_empty(&mut self) {
        let last = *self.offsets.last().unwrap_or(&0);
        self.offsets.push(last);
    }

    #[inline]
    fn row_len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn finish_col(&mut self) -> Result<IrColumn> {
        let len = self.row_len();
        let offsets = std::mem::replace(&mut self.offsets, vec![0]);
        let values = std::mem::take(&mut self.values);
        let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, len)?;
        let raw = RawBuf::from_vec(values);
        if UTF8 {
            let leaf = Utf8Values::try_new(offsets, raw)?;
            Ok(IrColumn::from_utf8(leaf, None)?)
        } else {
            let leaf = BinaryValues::try_new(offsets, raw)?;
            Ok(IrColumn::from_binary(leaf, None)?)
        }
    }
}

/// Builder for variable-length UTF-8 string values (`IrType::Utf8`).
pub type StrBuilder = OffsetBytesBuilder<true>;

/// Builder for variable-length binary values (`IrType::Binary`).
pub type BytesBuilder = OffsetBytesBuilder<false>;

macro_rules! impl_offset_bytes {
    ($($ty:ty => ($utf8:literal, $data_type:expr, |$v:ident| $as_bytes:expr)),+ $(,)?) => {$(
        impl ParquetType for $ty {
            fn data_type() -> IrType {
                $data_type
            }
        }

        impl ParquetListElement for $ty {}

        impl ColumnBuilder<$ty> for OffsetBytesBuilder<$utf8> {
            fn reserve(&mut self, additional: usize) {
                self.offsets.reserve(additional);
            }

            #[inline]
            fn push(&mut self, $v: &$ty) -> Result<()> {
                self.push_raw($as_bytes)
            }

            #[inline]
            fn push_null_slot(&mut self) {
                self.push_empty();
            }

            #[inline]
            fn len(&self) -> usize {
                self.row_len()
            }

            fn finish(&mut self) -> Result<IrColumn> {
                self.finish_col()
            }
        }

        impl ParquetValueWrite for $ty {
            type Builder = OffsetBytesBuilder<$utf8>;
        }
    )+};
}

impl_offset_bytes!(
    String  => (true,  IrType::Utf8,   |v| v.as_bytes()),
    &str    => (true,  IrType::Utf8,   |v| v.as_bytes()),
    Vec<u8> => (false, IrType::Binary, |v| v.as_slice()),
    &[u8]   => (false, IrType::Binary, |v| v),
    Bytes   => (false, IrType::Binary, |v| v.as_ref()),
);

/// Builder for fixed-width byte arrays (`IrType::FixedSizeBinary(N)`).
#[derive(Debug, Default)]
pub struct FixedBytesBuilder<const N: usize> {
    values: Vec<u8>,
    len: usize,
}

impl<const N: usize> ParquetType for [u8; N] {
    fn data_type() -> IrType {
        let width = u32::try_from(N).expect("fixed-size binary width exceeds u32::MAX");
        IrType::FixedSizeBinary(width)
    }
}

impl<const N: usize> ParquetListElement for [u8; N] {}

impl<const N: usize> ColumnBuilder<[u8; N]> for FixedBytesBuilder<N> {
    fn reserve(&mut self, additional: usize) {
        self.values.reserve(additional.saturating_mul(N));
    }

    #[inline]
    fn push(&mut self, value: &[u8; N]) -> Result<()> {
        self.values.extend_from_slice(value);
        self.len += 1;
        Ok(())
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.values.resize(self.values.len() + N, 0);
        self.len += 1;
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    fn finish(&mut self) -> Result<IrColumn> {
        let len = std::mem::take(&mut self.len);
        let values = std::mem::take(&mut self.values);
        let width = u32::try_from(N).map_err(|_| {
            ParquetError::invalid_input(format!("fixed-size binary width {N} exceeds u32::MAX"))
        })?;
        Ok(IrColumn::from_fixed(
            &IrType::FixedSizeBinary(width),
            RawBuf::from_vec(values),
            0,
            len,
            None,
        )?)
    }
}

impl<const N: usize> ParquetValueWrite for [u8; N] {
    type Builder = FixedBytesBuilder<N>;
}

/// Builder wrapping an inner [`ColumnBuilder`] with a validity bitmap for
/// `Option<T>`.
#[derive(Debug, Default)]
pub struct OptionBuilder<B> {
    inner: B,
    valid: BitBuilder,
    null_count: usize,
}

impl<T: ParquetType> ParquetType for Option<T> {
    const NULLABLE: bool = true;

    fn data_type() -> IrType {
        T::data_type()
    }

    fn collect_fields(
        prefix: &[&str],
        field_id: Option<i32>,
        has_default: bool,
        out: &mut Vec<crate::RowField>,
    ) {
        T::collect_fields(prefix, field_id, has_default, out);
    }

    fn collect_column_settings(prefix: &[&str], out: &mut Vec<crate::ColumnSetting>) {
        T::collect_column_settings(prefix, out);
    }
}

impl<T: ParquetType> ParquetListElement for Option<T> {}

impl<T, B> ColumnBuilder<Option<T>> for OptionBuilder<B>
where
    B: ColumnBuilder<T>,
{
    fn reserve(&mut self, additional: usize) {
        self.inner.reserve(additional);
        self.valid.reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: &Option<T>) -> Result<()> {
        match value {
            Some(v) => {
                self.inner.push(v)?;
                self.valid.append(true);
            }
            None => {
                self.inner.push_null_slot();
                self.valid.append(false);
                self.null_count += 1;
            }
        }
        Ok(())
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.inner.push_null_slot();
        self.valid.append(false);
        self.null_count += 1;
    }

    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }

    fn finish(&mut self) -> Result<IrColumn> {
        let null_count = std::mem::take(&mut self.null_count);
        let valid = std::mem::take(&mut self.valid);
        let inner = self.inner.finish()?;
        if null_count == 0 {
            return Ok(inner);
        }
        let validity = valid.finish_validity();
        Ok(match validity {
            Some(v) => inner.and_validity(v)?,
            None => inner,
        })
    }
}

impl<T: ParquetValueWrite> ParquetValueWrite for Option<T> {
    type Builder = OptionBuilder<T::Builder>;
}

/// Builder for variable-length lists (`IrType::List`).
#[derive(Debug)]
pub struct ListBuilder<B> {
    offsets: Vec<i32>,
    child: B,
}

impl<B: Default> Default for ListBuilder<B> {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            child: B::default(),
        }
    }
}

fn list_data_type<T: ParquetListElement>() -> IrType {
    IrType::List(Box::new(IrField::new(
        "element",
        T::data_type(),
        T::NULLABLE,
    )))
}

impl<B> ListBuilder<B> {
    fn push_slice<T>(&mut self, items: &[T]) -> Result<()>
    where
        B: ColumnBuilder<T>,
    {
        self.child.reserve(items.len());
        for item in items {
            self.child.push(item)?;
        }
        let end = i32::try_from(self.child.len())
            .map_err(|_| overflow_i32("list column", self.child.len()))?;
        self.offsets.push(end);
        Ok(())
    }

    fn push_empty(&mut self) {
        let last = *self.offsets.last().unwrap_or(&0);
        self.offsets.push(last);
    }

    fn finish_col<T>(&mut self) -> Result<IrColumn>
    where
        B: ColumnBuilder<T>,
    {
        let len = self.offsets.len().saturating_sub(1);
        let offsets = std::mem::replace(&mut self.offsets, vec![0]);
        let child = self.child.finish()?;
        let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, len)?;
        Ok(IrColumn::from_list(offsets, child, None)?)
    }
}

impl<T: ParquetListElement> ParquetType for Vec<T> {
    fn data_type() -> IrType {
        list_data_type::<T>()
    }
}

impl<T: ParquetListElement> ParquetListElement for Vec<T> {}

impl<T, B> ColumnBuilder<Vec<T>> for ListBuilder<B>
where
    T: ParquetListElement,
    B: ColumnBuilder<T>,
{
    fn reserve(&mut self, additional: usize) {
        self.offsets.reserve(additional);
    }

    fn push(&mut self, value: &Vec<T>) -> Result<()> {
        self.push_slice(value.as_slice())
    }

    fn push_null_slot(&mut self) {
        self.push_empty();
    }

    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.finish_col::<T>()
    }
}

impl<T: ParquetListElement + ParquetValueWrite> ParquetValueWrite for Vec<T> {
    type Builder = ListBuilder<T::Builder>;
}

impl<T: ParquetListElement> ParquetType for &[T] {
    fn data_type() -> IrType {
        list_data_type::<T>()
    }
}

impl<T: ParquetListElement> ParquetListElement for &[T] {}

impl<T, B> ColumnBuilder<&[T]> for ListBuilder<B>
where
    T: ParquetListElement,
    B: ColumnBuilder<T>,
{
    fn reserve(&mut self, additional: usize) {
        self.offsets.reserve(additional);
    }

    fn push(&mut self, value: &&[T]) -> Result<()> {
        self.push_slice(value)
    }

    fn push_null_slot(&mut self) {
        self.push_empty();
    }

    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.finish_col::<T>()
    }
}

impl<T: ParquetListElement + ParquetValueWrite> ParquetValueWrite for &[T] {
    type Builder = ListBuilder<T::Builder>;
}

/// Builder for map columns (`IrType::Map`).
#[derive(Debug)]
pub struct MapBuilder<KB, VB> {
    offsets: Vec<i32>,
    keys: KB,
    values: VB,
}

impl<KB: Default, VB: Default> Default for MapBuilder<KB, VB> {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            keys: KB::default(),
            values: VB::default(),
        }
    }
}

fn map_data_type<K: ParquetType, V: ParquetType>(keys_sorted: bool) -> IrType {
    const { assert_non_null_map_key::<K>() };
    IrType::Map(Box::new(IrMap::new(
        "key_value",
        IrField::new("key", K::data_type(), false),
        IrField::new("value", V::data_type(), V::NULLABLE),
        keys_sorted,
    )))
}

impl<KB, VB> MapBuilder<KB, VB> {
    fn push_entries<'a, K: 'a, V: 'a>(
        &mut self,
        len: usize,
        iter: impl Iterator<Item = (&'a K, &'a V)>,
    ) -> Result<()>
    where
        KB: ColumnBuilder<K>,
        VB: ColumnBuilder<V>,
    {
        self.keys.reserve(len);
        self.values.reserve(len);
        for (k, v) in iter {
            self.keys.push(k)?;
            self.values.push(v)?;
        }
        let end = i32::try_from(self.keys.len())
            .map_err(|_| overflow_i32("map column", self.keys.len()))?;
        self.offsets.push(end);
        Ok(())
    }

    fn push_empty(&mut self) {
        let last = *self.offsets.last().unwrap_or(&0);
        self.offsets.push(last);
    }

    fn finish_col<K: ParquetType, V: ParquetType>(&mut self) -> Result<IrColumn>
    where
        KB: ColumnBuilder<K>,
        VB: ColumnBuilder<V>,
    {
        let len = self.offsets.len().saturating_sub(1);
        let offsets = std::mem::replace(&mut self.offsets, vec![0]);
        let keys = self.keys.finish()?;
        let values = self.values.finish()?;
        let entries_len = keys.len();
        let entries = IrColumn::from_struct(vec![keys, values], 0, entries_len, None)?;
        let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, len)?;
        Ok(IrColumn::from_list(offsets, entries, None)?)
    }
}

impl<K: ParquetType, V: ParquetType> ParquetType for BTreeMap<K, V> {
    fn data_type() -> IrType {
        map_data_type::<K, V>(true)
    }
}

impl<K: ParquetType, V: ParquetType> ParquetListElement for BTreeMap<K, V> {}

impl<K, V, KB, VB> ColumnBuilder<BTreeMap<K, V>> for MapBuilder<KB, VB>
where
    K: ParquetType,
    V: ParquetType,
    KB: ColumnBuilder<K>,
    VB: ColumnBuilder<V>,
{
    fn reserve(&mut self, additional: usize) {
        self.offsets.reserve(additional);
    }

    fn push(&mut self, value: &BTreeMap<K, V>) -> Result<()> {
        self.push_entries(value.len(), value.iter())
    }

    fn push_null_slot(&mut self) {
        self.push_empty();
    }

    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.finish_col::<K, V>()
    }
}

impl<K: ParquetValueWrite, V: ParquetValueWrite> ParquetValueWrite for BTreeMap<K, V> {
    type Builder = MapBuilder<K::Builder, V::Builder>;
}

impl<K: ParquetType, V: ParquetType, S> ParquetType for HashMap<K, V, S> {
    fn data_type() -> IrType {
        map_data_type::<K, V>(false)
    }
}

impl<K: ParquetType, V: ParquetType, S> ParquetListElement for HashMap<K, V, S> {}

impl<K, V, S, KB, VB> ColumnBuilder<HashMap<K, V, S>> for MapBuilder<KB, VB>
where
    K: ParquetType,
    V: ParquetType,
    S: BuildHasher,
    KB: ColumnBuilder<K>,
    VB: ColumnBuilder<V>,
{
    fn reserve(&mut self, additional: usize) {
        self.offsets.reserve(additional);
    }

    fn push(&mut self, value: &HashMap<K, V, S>) -> Result<()> {
        self.push_entries(value.len(), value.iter())
    }

    fn push_null_slot(&mut self) {
        self.push_empty();
    }

    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.finish_col::<K, V>()
    }
}

impl<K: ParquetValueWrite, V: ParquetValueWrite, S: BuildHasher> ParquetValueWrite
    for HashMap<K, V, S>
{
    type Builder = MapBuilder<K::Builder, V::Builder>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use par1_format::errors::ParquetErrorKind;

    fn assert_invalid_input(err: ParquetError, precision: u8) {
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains(&format!("precision {precision}")),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn decimal_builder_enforces_precision_bounds() {
        // Decimal32 (p = 5)
        let mut b32 = DecimalBuilder::<i32, 5, 2>::default();
        b32.push(&-99_999).unwrap();
        b32.push(&0).unwrap();
        b32.push(&99_999).unwrap();
        for bad in [-100_000, 100_000, i32::MIN, i32::MAX] {
            assert_invalid_input(b32.push(&bad).unwrap_err(), 5);
        }
        // Failed pushes leave buffered values intact.
        assert_eq!(b32.len(), 3);
        let col32 = b32.finish().unwrap();
        assert_eq!(
            col32.as_scalar_slice::<i32>(),
            Some(&[-99_999, 0, 99_999][..])
        );

        // Decimal32 (p = 9, max for i32)
        let mut b32_max = DecimalBuilder::<i32, 9, 0>::default();
        b32_max.push(&-999_999_999).unwrap();
        b32_max.push(&999_999_999).unwrap();
        assert_invalid_input(b32_max.push(&1_000_000_000).unwrap_err(), 9);
        assert_invalid_input(b32_max.push(&-1_000_000_000).unwrap_err(), 9);
        assert_invalid_input(b32_max.push(&i32::MIN).unwrap_err(), 9);
        assert_eq!(b32_max.finish().unwrap().len(), 2);

        // Decimal64 (p = 10 and p = 18)
        let mut b64 = DecimalBuilder::<i64, 10, 2>::default();
        b64.push(&-9_999_999_999).unwrap();
        b64.push(&9_999_999_999).unwrap();
        for bad in [-10_000_000_000, 10_000_000_000, i64::MIN, i64::MAX] {
            assert_invalid_input(b64.push(&bad).unwrap_err(), 10);
        }
        assert_eq!(b64.finish().unwrap().len(), 2);

        let mut b64_max = DecimalBuilder::<i64, 18, 4>::default();
        let max18 = 10_i64.pow(18) - 1;
        b64_max.push(&-max18).unwrap();
        b64_max.push(&max18).unwrap();
        assert_invalid_input(b64_max.push(&(max18 + 1)).unwrap_err(), 18);
        assert_invalid_input(b64_max.push(&(-max18 - 1)).unwrap_err(), 18);
        assert_invalid_input(b64_max.push(&i64::MIN).unwrap_err(), 18);
        assert_eq!(b64_max.finish().unwrap().len(), 2);

        // Decimal128 (p = 19 and default p = 38)
        let mut b128_19 = DecimalBuilder::<i128, 19, 2>::default();
        let max19 = 10_i128.pow(19) - 1;
        b128_19.push(&-max19).unwrap();
        b128_19.push(&max19).unwrap();
        assert_invalid_input(b128_19.push(&(max19 + 1)).unwrap_err(), 19);
        assert_invalid_input(b128_19.push(&(-max19 - 1)).unwrap_err(), 19);
        assert_eq!(b128_19.finish().unwrap().len(), 2);

        let mut b128 = <i128 as ParquetValueWrite>::Builder::default();
        let max38 = 10_i128.pow(38) - 1;
        b128.push(&-max38).unwrap();
        b128.push(&0).unwrap();
        b128.push(&max38).unwrap();
        for bad in [-max38 - 1, max38 + 1, i128::MIN, i128::MAX] {
            assert_invalid_input(b128.push(&bad).unwrap_err(), 38);
        }
        assert_eq!(b128.len(), 3);
        let col128 = b128.finish().unwrap();
        assert_eq!(
            col128.as_scalar_slice::<i128>(),
            Some(&[-max38, 0, max38][..])
        );
    }

    #[test]
    fn option_decimal_builder_skips_null_slots_and_preserves_alignment_on_error() {
        let mut opt = OptionBuilder::<DecimalBuilder<i128, 38, 0>>::default();
        let max38 = 10_i128.pow(38) - 1;
        opt.push(&Some(-max38)).unwrap();
        opt.push(&None).unwrap();
        assert_invalid_input(opt.push(&Some(i128::MIN)).unwrap_err(), 38);
        opt.push(&Some(max38)).unwrap();
        assert_eq!(opt.len(), 3);
        let col = opt.finish().unwrap();
        assert_eq!(col.len(), 3);
        assert_eq!(col.null_count(), 1);
        assert_eq!(col.as_scalar_slice::<i128>(), Some(&[-max38, 0, max38][..]));
    }
}
