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
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{IrBuf, IrData, Offsets, Scalar};
use par1_ir::schema::{IrField, IrType};
use par1_ir::{IrColumn, IrNulls};

use crate::{
    ColumnBuilder, ParquetListElement, ParquetType, ParquetValueWrite, assert_non_null_map_key,
};

fn overflow_i32(what: &str, len: usize) -> ParquetError {
    ParquetError::invalid_input(format!("{what} length {len} exceeds i32::MAX"))
}

/// Builder for contiguous primitive values (`i8`..`i64`, `u8`..`u64`, `i128`,
/// `f32`, `f64`).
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
    ($($ty:ty => ($data_type:expr, $variant:ident, $list_elem:tt)),+ $(,)?) => {$(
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
                Ok(IrColumn::new(
                    IrData::$variant(IrBuf::from_vec(values)),
                    0,
                    len,
                    None,
                )?)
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
    i8   => (IrType::Int8, Int8, yes),
    i16  => (IrType::Int16, Int16, yes),
    i32  => (IrType::Int32, Int32, yes),
    i64  => (IrType::Int64, Int64, yes),
    u8   => (IrType::UInt8, UInt8, no),
    u16  => (IrType::UInt16, UInt16, yes),
    u32  => (IrType::UInt32, UInt32, yes),
    u64  => (IrType::UInt64, UInt64, yes),
    f32  => (IrType::Float32, Float32, yes),
    f64  => (IrType::Float64, Float64, yes),
    i128 => (IrType::Decimal128(38, 0), Int128, yes),
);

/// Keep `Scalar` imported to guarantee alignment with `par1_ir` scalar layouts.
const _: fn(&[i64]) -> &[u8] = Scalar::as_bytes;

/// Builder for packed LSB-first boolean values.
#[derive(Debug, Default)]
pub struct BoolBuilder {
    bits: BitBufferBuilder,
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
        let bitmap = std::mem::take(&mut self.bits).finish_bitmap();
        let (bits, offset, _) = bitmap.into_parts();
        Ok(IrColumn::new(IrData::Boolean(bits), offset, len, None)?)
    }
}

impl ParquetValueWrite for bool {
    type Builder = BoolBuilder;
}

/// Builder for variable-length UTF-8 string values (`IrType::Utf8`).
#[derive(Debug)]
pub struct StrBuilder {
    offsets: Vec<i32>,
    values: Vec<u8>,
}

impl Default for StrBuilder {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            values: Vec::new(),
        }
    }
}

impl StrBuilder {
    #[inline]
    fn push_str(&mut self, s: &str) -> Result<()> {
        let next = self
            .values
            .len()
            .checked_add(s.len())
            .ok_or_else(|| overflow_i32("string column", usize::MAX))?;
        let end = i32::try_from(next).map_err(|_| overflow_i32("string column", next))?;
        self.values.extend_from_slice(s.as_bytes());
        self.offsets.push(end);
        Ok(())
    }

    #[inline]
    fn push_empty(&mut self) {
        let last = *self.offsets.last().unwrap_or(&0);
        self.offsets.push(last);
    }

    fn finish_col(&mut self) -> Result<IrColumn> {
        let len = self.offsets.len().saturating_sub(1);
        let offsets = std::mem::replace(&mut self.offsets, vec![0]);
        let values = std::mem::take(&mut self.values);
        Ok(IrColumn::new(
            IrData::Binary {
                offsets: Offsets::I32(IrBuf::from_vec(offsets)),
                values: IrBuf::from_vec(values),
            },
            0,
            len,
            None,
        )?)
    }
}

impl ParquetType for String {
    fn data_type() -> IrType {
        IrType::Utf8
    }
}

impl ParquetListElement for String {}

impl ColumnBuilder<String> for StrBuilder {
    fn reserve(&mut self, additional: usize) {
        self.offsets.reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: &String) -> Result<()> {
        self.push_str(value.as_str())
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.push_empty();
    }

    #[inline]
    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.finish_col()
    }
}

impl ParquetValueWrite for String {
    type Builder = StrBuilder;
}

impl ParquetType for &str {
    fn data_type() -> IrType {
        IrType::Utf8
    }
}

impl ParquetListElement for &str {}

impl ColumnBuilder<&str> for StrBuilder {
    fn reserve(&mut self, additional: usize) {
        self.offsets.reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: &&str) -> Result<()> {
        self.push_str(value)
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.push_empty();
    }

    #[inline]
    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.finish_col()
    }
}

impl ParquetValueWrite for &str {
    type Builder = StrBuilder;
}

/// Builder for variable-length binary values (`IrType::Binary`).
#[derive(Debug)]
pub struct BytesBuilder {
    offsets: Vec<i32>,
    values: Vec<u8>,
}

impl Default for BytesBuilder {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            values: Vec::new(),
        }
    }
}

impl BytesBuilder {
    #[inline]
    fn push_slice(&mut self, bytes: &[u8]) -> Result<()> {
        let next = self
            .values
            .len()
            .checked_add(bytes.len())
            .ok_or_else(|| overflow_i32("binary column", usize::MAX))?;
        let end = i32::try_from(next).map_err(|_| overflow_i32("binary column", next))?;
        self.values.extend_from_slice(bytes);
        self.offsets.push(end);
        Ok(())
    }

    #[inline]
    fn push_empty(&mut self) {
        let last = *self.offsets.last().unwrap_or(&0);
        self.offsets.push(last);
    }

    fn finish_col(&mut self) -> Result<IrColumn> {
        let len = self.offsets.len().saturating_sub(1);
        let offsets = std::mem::replace(&mut self.offsets, vec![0]);
        let values = std::mem::take(&mut self.values);
        Ok(IrColumn::new(
            IrData::Binary {
                offsets: Offsets::I32(IrBuf::from_vec(offsets)),
                values: IrBuf::from_vec(values),
            },
            0,
            len,
            None,
        )?)
    }
}

impl ParquetType for Vec<u8> {
    fn data_type() -> IrType {
        IrType::Binary
    }
}

impl ParquetListElement for Vec<u8> {}

impl ColumnBuilder<Vec<u8>> for BytesBuilder {
    fn reserve(&mut self, additional: usize) {
        self.offsets.reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: &Vec<u8>) -> Result<()> {
        self.push_slice(value.as_slice())
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.push_empty();
    }

    #[inline]
    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.finish_col()
    }
}

impl ParquetValueWrite for Vec<u8> {
    type Builder = BytesBuilder;
}

impl ParquetType for &[u8] {
    fn data_type() -> IrType {
        IrType::Binary
    }
}

impl ParquetListElement for &[u8] {}

impl ColumnBuilder<&[u8]> for BytesBuilder {
    fn reserve(&mut self, additional: usize) {
        self.offsets.reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: &&[u8]) -> Result<()> {
        self.push_slice(value)
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.push_empty();
    }

    #[inline]
    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.finish_col()
    }
}

impl ParquetValueWrite for &[u8] {
    type Builder = BytesBuilder;
}

impl ParquetType for Bytes {
    fn data_type() -> IrType {
        IrType::Binary
    }
}

impl ParquetListElement for Bytes {}

impl ColumnBuilder<Bytes> for BytesBuilder {
    fn reserve(&mut self, additional: usize) {
        self.offsets.reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: &Bytes) -> Result<()> {
        self.push_slice(value.as_ref())
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.push_empty();
    }

    #[inline]
    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.finish_col()
    }
}

impl ParquetValueWrite for Bytes {
    type Builder = BytesBuilder;
}

/// Builder for fixed-width byte arrays (`IrType::FixedSizeBinary(N)`).
#[derive(Debug, Default)]
pub struct FixedBytesBuilder<const N: usize> {
    values: Vec<u8>,
    len: usize,
}

impl<const N: usize> ParquetType for [u8; N] {
    fn data_type() -> IrType {
        let width = i32::try_from(N).expect("fixed-size binary width exceeds i32::MAX");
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
        Ok(IrColumn::new(
            IrData::FixedSizeBinary {
                width: N,
                values: IrBuf::from_vec(values),
            },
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
    valid: BitBufferBuilder,
    null_count: usize,
}

impl<T: ParquetType> ParquetType for Option<T> {
    const NULLABLE: bool = true;

    fn data_type() -> IrType {
        T::data_type()
    }

    fn collect_field_specs(
        prefix: &[&str],
        field_id: Option<i32>,
        has_default: bool,
        out: &mut Vec<crate::FieldSpec>,
    ) {
        T::collect_field_specs(prefix, field_id, has_default, out);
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
        let bitmap = std::mem::take(&mut self.valid).finish_bitmap();
        let inner = self.inner.finish()?;
        if null_count == 0 {
            return Ok(inner);
        }
        let (data, offset, len, inner_nulls) = inner.into_parts();
        let nulls = match inner_nulls {
            None => {
                let (bits, bit_offset, bit_len) = bitmap.into_parts();
                IrNulls::new(bits, bit_offset, bit_len, Some(null_count))?
            }
            Some(existing) => {
                let outer_mask = bitmap.mask();
                let inner_mask = existing.mask();
                let mut combined = BitBufferBuilder::new(len);
                let mut total_nulls = 0;
                for i in 0..len {
                    let is_valid = outer_mask.is_valid(i) && inner_mask.is_valid(i);
                    combined.append(is_valid);
                    total_nulls += usize::from(!is_valid);
                }
                let (bits, bit_offset, bit_len) = combined.finish_bitmap().into_parts();
                IrNulls::new(bits, bit_offset, bit_len, Some(total_nulls))?
            }
        };
        Ok(IrColumn::new(data, offset, len, Some(nulls))?)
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

impl<T: ParquetListElement> ParquetType for Vec<T> {
    fn data_type() -> IrType {
        IrType::List(Box::new(IrField::new(
            "element",
            T::data_type(),
            T::NULLABLE,
        )))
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
        self.child.reserve(value.len());
        for item in value {
            self.child.push(item)?;
        }
        let end = i32::try_from(self.child.len())
            .map_err(|_| overflow_i32("list column", self.child.len()))?;
        self.offsets.push(end);
        Ok(())
    }

    fn push_null_slot(&mut self) {
        let last = *self.offsets.last().unwrap_or(&0);
        self.offsets.push(last);
    }

    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn finish(&mut self) -> Result<IrColumn> {
        let len = self.offsets.len().saturating_sub(1);
        let offsets = std::mem::replace(&mut self.offsets, vec![0]);
        let child = self.child.finish()?;
        Ok(IrColumn::new(
            IrData::List {
                offsets: Offsets::I32(IrBuf::from_vec(offsets)),
                sizes: None,
                child: Box::new(child),
            },
            0,
            len,
            None,
        )?)
    }
}

impl<T: ParquetListElement + ParquetValueWrite> ParquetValueWrite for Vec<T> {
    type Builder = ListBuilder<T::Builder>;
}

impl<T: ParquetListElement> ParquetType for &[T] {
    fn data_type() -> IrType {
        IrType::List(Box::new(IrField::new(
            "element",
            T::data_type(),
            T::NULLABLE,
        )))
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
        self.child.reserve(value.len());
        for item in *value {
            self.child.push(item)?;
        }
        let end = i32::try_from(self.child.len())
            .map_err(|_| overflow_i32("list column", self.child.len()))?;
        self.offsets.push(end);
        Ok(())
    }

    fn push_null_slot(&mut self) {
        let last = *self.offsets.last().unwrap_or(&0);
        self.offsets.push(last);
    }

    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn finish(&mut self) -> Result<IrColumn> {
        let len = self.offsets.len().saturating_sub(1);
        let offsets = std::mem::replace(&mut self.offsets, vec![0]);
        let child = self.child.finish()?;
        Ok(IrColumn::new(
            IrData::List {
                offsets: Offsets::I32(IrBuf::from_vec(offsets)),
                sizes: None,
                child: Box::new(child),
            },
            0,
            len,
            None,
        )?)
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
    let entries = IrField::new(
        "key_value",
        IrType::Struct(vec![
            IrField::new("key", K::data_type(), false),
            IrField::new("value", V::data_type(), V::NULLABLE),
        ]),
        false,
    );
    IrType::Map(Box::new(entries), keys_sorted)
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

    fn finish_col<K, V>(&mut self) -> Result<IrColumn>
    where
        KB: ColumnBuilder<K>,
        VB: ColumnBuilder<V>,
    {
        let len = self.offsets.len().saturating_sub(1);
        let offsets = std::mem::replace(&mut self.offsets, vec![0]);
        let keys = self.keys.finish()?;
        let values = self.values.finish()?;
        let entries_len = keys.len();
        let entries = IrColumn::new(IrData::Struct(vec![keys, values]), 0, entries_len, None)?;
        Ok(IrColumn::new(
            IrData::List {
                offsets: Offsets::I32(IrBuf::from_vec(offsets)),
                sizes: None,
                child: Box::new(entries),
            },
            0,
            len,
            None,
        )?)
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
