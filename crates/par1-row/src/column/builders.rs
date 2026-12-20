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

            #[inline]
            fn truncate(&mut self, len: usize) {
                self.values.truncate(len);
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

            #[inline]
            fn truncate(&mut self, len: usize) {
                self.values.truncate(len);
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

    #[inline]
    fn truncate(&mut self, len: usize) {
        self.bits.truncate(len);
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

    #[inline]
    fn truncate_rows(&mut self, len: usize) {
        if len < self.row_len() {
            self.offsets.truncate(len + 1);
            let bytes_len = usize::try_from(self.offsets[len]).unwrap_or(0);
            self.values.truncate(bytes_len);
        }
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

            #[inline]
            fn truncate(&mut self, len: usize) {
                self.truncate_rows(len);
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

    #[inline]
    fn truncate(&mut self, len: usize) {
        if len < self.len {
            self.values.truncate(len * N);
            self.len = len;
        }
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
                let prev = self.inner.len();
                if let Err(err) = self.inner.push(v) {
                    self.inner.truncate(prev);
                    return Err(err);
                }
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

    #[inline]
    fn truncate(&mut self, len: usize) {
        let old_len = self.valid.len();
        if len < old_len {
            if self.null_count != 0 {
                if len == 0 {
                    self.null_count = 0;
                } else if len <= old_len - len {
                    self.null_count = self
                        .valid
                        .as_mask()
                        .window(0, len)
                        .expect("len < old_len is within bitmap bounds")
                        .null_count();
                } else {
                    let tail_nulls = self
                        .valid
                        .as_mask()
                        .window(len, old_len - len)
                        .expect("len < old_len is within bitmap bounds")
                        .null_count();
                    self.null_count -= tail_nulls;
                }
            }
            self.valid.truncate(len);
        }
        self.inner.truncate(len);
        debug_assert_eq!(self.valid.len(), self.inner.len());
    }

    fn finish(&mut self) -> Result<IrColumn> {
        let null_count = std::mem::take(&mut self.null_count);
        let valid = std::mem::take(&mut self.valid);
        let inner = match self.inner.finish() {
            Ok(inner) => inner,
            Err(err) => {
                self.inner.truncate(0);
                return Err(err);
            }
        };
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
        let prev_child = self.child.len();
        let next = prev_child
            .checked_add(items.len())
            .ok_or_else(|| overflow_i32("list column", usize::MAX))?;
        let _ = i32::try_from(next).map_err(|_| overflow_i32("list column", next))?;
        self.child.reserve(items.len());
        for item in items {
            if let Err(err) = self.child.push(item) {
                self.child.truncate(prev_child);
                return Err(err);
            }
        }
        let Ok(end) = i32::try_from(self.child.len()) else {
            let len = self.child.len();
            self.child.truncate(prev_child);
            return Err(overflow_i32("list column", len));
        };
        self.offsets.push(end);
        Ok(())
    }

    fn push_empty(&mut self) {
        let last = *self.offsets.last().unwrap_or(&0);
        self.offsets.push(last);
    }

    fn truncate_rows<T>(&mut self, len: usize)
    where
        B: ColumnBuilder<T>,
    {
        let cur = self.offsets.len().saturating_sub(1);
        if len < cur {
            self.offsets.truncate(len + 1);
            let child_len = usize::try_from(self.offsets[len]).unwrap_or(0);
            self.child.truncate(child_len);
        }
    }

    fn finish_col<T>(&mut self) -> Result<IrColumn>
    where
        B: ColumnBuilder<T>,
    {
        let len = self.offsets.len().saturating_sub(1);
        let offsets = std::mem::replace(&mut self.offsets, vec![0]);
        let child = match self.child.finish() {
            Ok(child) => child,
            Err(err) => {
                self.child.truncate(0);
                return Err(err);
            }
        };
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

    fn truncate(&mut self, len: usize) {
        self.truncate_rows::<T>(len);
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

    fn truncate(&mut self, len: usize) {
        self.truncate_rows::<T>(len);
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
        let prev = self.keys.len();
        let next = prev
            .checked_add(len)
            .ok_or_else(|| overflow_i32("map column", usize::MAX))?;
        let _ = i32::try_from(next).map_err(|_| overflow_i32("map column", next))?;
        self.keys.reserve(len);
        self.values.reserve(len);
        for (k, v) in iter {
            if let Err(err) = self.keys.push(k) {
                self.keys.truncate(prev);
                self.values.truncate(prev);
                return Err(err);
            }
            if let Err(err) = self.values.push(v) {
                self.keys.truncate(prev);
                self.values.truncate(prev);
                return Err(err);
            }
        }
        let Ok(end) = i32::try_from(self.keys.len()) else {
            let len = self.keys.len();
            self.keys.truncate(prev);
            self.values.truncate(prev);
            return Err(overflow_i32("map column", len));
        };
        self.offsets.push(end);
        Ok(())
    }

    fn push_empty(&mut self) {
        let last = *self.offsets.last().unwrap_or(&0);
        self.offsets.push(last);
    }

    fn truncate_rows<K, V>(&mut self, len: usize)
    where
        KB: ColumnBuilder<K>,
        VB: ColumnBuilder<V>,
    {
        let cur = self.offsets.len().saturating_sub(1);
        if len < cur {
            self.offsets.truncate(len + 1);
            let entries_len = usize::try_from(self.offsets[len]).unwrap_or(0);
            self.keys.truncate(entries_len);
            self.values.truncate(entries_len);
        }
    }

    fn finish_col<K: ParquetType, V: ParquetType>(&mut self) -> Result<IrColumn>
    where
        KB: ColumnBuilder<K>,
        VB: ColumnBuilder<V>,
    {
        let len = self.offsets.len().saturating_sub(1);
        let offsets = std::mem::replace(&mut self.offsets, vec![0]);
        let keys = match self.keys.finish() {
            Ok(keys) => keys,
            Err(err) => {
                self.keys.truncate(0);
                self.values.truncate(0);
                return Err(err);
            }
        };
        let values = match self.values.finish() {
            Ok(values) => values,
            Err(err) => {
                self.values.truncate(0);
                return Err(err);
            }
        };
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

    fn truncate(&mut self, len: usize) {
        self.truncate_rows::<K, V>(len);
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

    fn truncate(&mut self, len: usize) {
        self.truncate_rows::<K, V>(len);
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

    #[test]
    fn leaf_builders_truncate_and_ignore_noop_lengths() {
        let mut prim = PrimitiveBuilder::<i32>::default();
        for v in [10, 20, 30, 40] {
            prim.push(&v).unwrap();
        }
        prim.truncate(usize::MAX);
        prim.truncate(4);
        assert_eq!(prim.len(), 4);
        prim.truncate(2);
        prim.push(&50).unwrap();
        assert_eq!(
            prim.finish().unwrap().as_scalar_slice::<i32>(),
            Some(&[10, 20, 50][..])
        );

        let mut dec = DecimalBuilder::<i64, 10, 2>::default();
        for v in [1, 2, 3] {
            dec.push(&v).unwrap();
        }
        dec.truncate(1);
        dec.push(&9).unwrap();
        assert_eq!(
            dec.finish().unwrap().as_scalar_slice::<i64>(),
            Some(&[1, 9][..])
        );

        // BoolBuilder across byte and 64-bit word boundaries: truncating must clear
        // stale bits in the partial trailing byte so subsequent pushes stay exact.
        let mut bools = BoolBuilder::default();
        for i in 0..70 {
            bools.push(&(i % 3 != 0)).unwrap();
        }
        bools.truncate(usize::MAX);
        assert_eq!(bools.len(), 70);
        bools.truncate(13);
        assert_eq!(bools.len(), 13);
        bools.push(&false).unwrap();
        bools.push(&true).unwrap();
        bools.push(&false).unwrap();
        let col = bools.finish().unwrap();
        assert_eq!(col.len(), 16);
        let expected: Vec<bool> = (0..13)
            .map(|i| i % 3 != 0)
            .chain([false, true, false])
            .collect();
        let par1_ir::IrData::Boolean {
            values,
            offset,
            len,
        } = col.data()
        else {
            panic!("expected boolean column");
        };
        assert_eq!(*len, 16);
        for (i, want) in expected.iter().enumerate() {
            assert_eq!(par1_ir::bit::get_bit(values.as_slice(), offset + i), *want);
        }

        // StrBuilder & BytesBuilder: truncating must roll back both offsets and payload bytes.
        let mut strs = StrBuilder::default();
        for s in ["alpha", "beta", "gamma"] {
            strs.push(&s).unwrap();
        }
        ColumnBuilder::<&str>::truncate(&mut strs, usize::MAX);
        assert_eq!(ColumnBuilder::<&str>::len(&strs), 3);
        ColumnBuilder::<&str>::truncate(&mut strs, 1);
        strs.push(&"delta").unwrap();
        let col = ColumnBuilder::<&str>::finish(&mut strs).unwrap();
        let par1_ir::IrData::Utf8(utf8) = col.data() else {
            panic!("expected utf8 column");
        };
        assert_eq!(utf8.len(), 2);
        assert_eq!(utf8.value(0), "alpha");
        assert_eq!(utf8.value(1), "delta");

        let mut bytes = BytesBuilder::default();
        bytes.push(&&b"abc"[..]).unwrap();
        bytes.push(&&b"defg"[..]).unwrap();
        ColumnBuilder::<&[u8]>::truncate(&mut bytes, 0);
        bytes.push(&&b"xy"[..]).unwrap();
        let col = ColumnBuilder::<&[u8]>::finish(&mut bytes).unwrap();
        let par1_ir::IrData::Binary(bin) = col.data() else {
            panic!("expected binary column");
        };
        assert_eq!(bin.len(), 1);
        assert_eq!(bin.value(0), b"xy");

        // FixedBytesBuilder (non-zero width and zero width).
        let mut fixed = FixedBytesBuilder::<3>::default();
        fixed.push(&[1, 2, 3]).unwrap();
        fixed.push(&[4, 5, 6]).unwrap();
        fixed.truncate(usize::MAX);
        fixed.truncate(1);
        fixed.push(&[7, 8, 9]).unwrap();
        let col = fixed.finish().unwrap();
        let par1_ir::IrData::Fixed {
            values, width, len, ..
        } = col.data()
        else {
            panic!("expected fixed-size binary");
        };
        assert_eq!((*width, *len), (3, 2));
        assert_eq!(values.as_bytes(), &[1, 2, 3, 7, 8, 9]);

        let mut zero_fixed = FixedBytesBuilder::<0>::default();
        zero_fixed.push(&[]).unwrap();
        zero_fixed.push(&[]).unwrap();
        zero_fixed.truncate(1);
        assert_eq!(zero_fixed.len(), 1);
        assert_eq!(zero_fixed.finish().unwrap().len(), 1);
    }

    #[test]
    fn option_builder_truncate_preserves_validity_and_null_count() {
        let is_null_at = |col: &IrColumn, i: usize| col.mask().is_some_and(|m| !m.is_valid(i));

        // 1. Tail-scan branch (len > old_len - len) across 64-bit & 8-bit boundaries.
        let mut opt = OptionBuilder::<PrimitiveBuilder<i32>>::default();
        for i in 0..70 {
            if i == 1 || i == 7 || i == 63 || i == 66 || i == 69 {
                opt.push(&None).unwrap();
            } else {
                opt.push(&Some(i)).unwrap();
            }
        }
        assert_eq!(opt.null_count, 5);
        opt.truncate(usize::MAX);
        assert_eq!(opt.len(), 70);
        assert_eq!(opt.null_count, 5);

        // Truncating 70 -> 65 drops nulls at 66 and 69, keeping nulls at 1, 7, 63.
        opt.truncate(65);
        assert_eq!(opt.len(), 65);
        assert_eq!(opt.null_count, 3);
        opt.push(&Some(650)).unwrap();
        opt.push(&None).unwrap();
        let col = opt.finish().unwrap();
        assert_eq!(col.len(), 67);
        assert_eq!(col.null_count(), 4);
        for i in 0..67 {
            let want_null = matches!(i, 1 | 7 | 63 | 66);
            assert_eq!(is_null_at(&col, i), want_null, "index {i}");
        }
        let slice = col.as_scalar_slice::<i32>().unwrap();
        assert_eq!(slice[65], 650);

        // 2. Prefix-scan branch (len <= old_len - len): 70 -> 5 keeps only null at 1.
        let mut opt = OptionBuilder::<PrimitiveBuilder<i32>>::default();
        for i in 0..70 {
            if i == 1 || i == 7 || i == 15 || i == 64 {
                opt.push(&None).unwrap();
            } else {
                opt.push(&Some(i)).unwrap();
            }
        }
        opt.truncate(5);
        assert_eq!(opt.len(), 5);
        assert_eq!(opt.null_count, 1);
        opt.push(&Some(55)).unwrap();
        opt.push(&None).unwrap();
        let col = opt.finish().unwrap();
        assert_eq!(col.len(), 7);
        assert_eq!(col.null_count(), 2);
        for i in 0..7 {
            assert_eq!(is_null_at(&col, i), i == 1 || i == 6, "index {i}");
        }

        // 3. Truncating away every null restores the all-valid fast path (validity == None).
        let mut opt = OptionBuilder::<PrimitiveBuilder<i32>>::default();
        opt.push(&Some(1)).unwrap();
        opt.push(&Some(2)).unwrap();
        opt.push(&None).unwrap();
        opt.push(&Some(4)).unwrap();
        assert_eq!(opt.null_count, 1);
        opt.truncate(2);
        assert_eq!(opt.null_count, 0);
        opt.push(&Some(3)).unwrap();
        let col = opt.finish().unwrap();
        assert_eq!(col.len(), 3);
        assert_eq!(col.null_count(), 0);
        assert!(col.validity().is_none());
        assert_eq!(col.as_scalar_slice::<i32>(), Some(&[1, 2, 3][..]));

        // 4. Truncate to 0 clears null_count and stale bits completely.
        let mut opt = OptionBuilder::<PrimitiveBuilder<i32>>::default();
        opt.push(&None).unwrap();
        opt.push(&Some(10)).unwrap();
        opt.truncate(0);
        assert_eq!(opt.null_count, 0);
        assert_eq!(opt.len(), 0);
        opt.push(&Some(42)).unwrap();
        let col = opt.finish().unwrap();
        assert_eq!(col.len(), 1);
        assert!(col.validity().is_none());
        assert_eq!(col.as_scalar_slice::<i32>(), Some(&[42][..]));

        // 5. Some -> None -> Err on nested ListBuilder, followed by Some and None.
        let mut opt_list = OptionBuilder::<ListBuilder<DecimalBuilder<i128, 38, 0>>>::default();
        opt_list.push(&Some(vec![1])).unwrap();
        opt_list.push(&None::<Vec<i128>>).unwrap();
        assert_invalid_input(opt_list.push(&Some(vec![999, i128::MAX])).unwrap_err(), 38);
        opt_list.push(&Some(vec![2])).unwrap();
        opt_list.push(&None::<Vec<i128>>).unwrap();
        let col = ColumnBuilder::<Option<Vec<i128>>>::finish(&mut opt_list).unwrap();
        assert_eq!(col.len(), 4);
        assert_eq!(col.null_count(), 2);
        assert!(!is_null_at(&col, 0));
        assert!(is_null_at(&col, 1));
        assert!(!is_null_at(&col, 2));
        assert!(is_null_at(&col, 3));
        let par1_ir::IrData::List { offsets, child } = col.data() else {
            panic!("expected list column");
        };
        assert_eq!(offsets.as_slice(), &[0, 1, 1, 2, 2]);
        assert_eq!(child.as_scalar_slice::<i128>(), Some(&[1, 2][..]));

        // 6. Custom child builder that pushes before returning Err is still rolled back.
        #[derive(Default)]
        struct LeakyInner {
            vals: Vec<i32>,
        }
        impl ColumnBuilder<i32> for LeakyInner {
            fn reserve(&mut self, additional: usize) {
                self.vals.reserve(additional);
            }
            fn push(&mut self, value: &i32) -> Result<()> {
                self.vals.push(*value);
                if *value < 0 {
                    return Err(ParquetError::invalid_input("negative value"));
                }
                Ok(())
            }
            fn push_null_slot(&mut self) {
                self.vals.push(0);
            }
            fn len(&self) -> usize {
                self.vals.len()
            }
            fn truncate(&mut self, len: usize) {
                self.vals.truncate(len);
            }
            fn finish(&mut self) -> Result<IrColumn> {
                let vals = std::mem::take(&mut self.vals);
                let len = vals.len();
                Ok(IrColumn::from_typed(
                    &IrType::Int32,
                    IrBuf::from_vec(vals),
                    0,
                    len,
                    None,
                )?)
            }
        }
        let mut opt_leaky = OptionBuilder::<LeakyInner>::default();
        opt_leaky.push(&Some(1)).unwrap();
        assert!(opt_leaky.push(&Some(-5)).is_err());
        opt_leaky.push(&Some(2)).unwrap();
        let col = opt_leaky.finish().unwrap();
        assert_eq!(col.len(), 2);
        assert_eq!(col.as_scalar_slice::<i32>(), Some(&[1, 2][..]));
    }

    #[test]
    fn list_builder_rolls_back_on_element_error_and_overflow() {
        // Vec<i128>: mid-list error must not leak prior elements into the next row.
        let mut lists = ListBuilder::<DecimalBuilder<i128, 38, 0>>::default();
        lists.push(&vec![1_i128]).unwrap();
        assert_invalid_input(lists.push(&vec![999, i128::MAX]).unwrap_err(), 38);
        lists.push(&vec![2_i128]).unwrap();
        let col = ColumnBuilder::<Vec<i128>>::finish(&mut lists).unwrap();
        let par1_ir::IrData::List { offsets, child } = col.data() else {
            panic!("expected list column");
        };
        assert_eq!(offsets.as_slice(), &[0, 1, 2]);
        assert_eq!(child.as_scalar_slice::<i128>(), Some(&[1, 2][..]));

        // &[i128] slice impl.
        let mut slices = ListBuilder::<DecimalBuilder<i128, 38, 0>>::default();
        slices.push(&&[10_i128, 20][..]).unwrap();
        assert_invalid_input(slices.push(&&[30, 40, i128::MIN][..]).unwrap_err(), 38);
        slices.push(&&[50_i128][..]).unwrap();
        let col = ColumnBuilder::<&[i128]>::finish(&mut slices).unwrap();
        let par1_ir::IrData::List { offsets, child } = col.data() else {
            panic!("expected list column");
        };
        assert_eq!(offsets.as_slice(), &[0, 2, 3]);
        assert_eq!(child.as_scalar_slice::<i128>(), Some(&[10, 20, 50][..]));

        // Nested Vec<Vec<i128>>.
        let mut nested = ListBuilder::<ListBuilder<DecimalBuilder<i128, 38, 0>>>::default();
        nested.push(&vec![vec![1_i128, 2]]).unwrap();
        assert_invalid_input(
            nested.push(&vec![vec![3], vec![4, i128::MAX]]).unwrap_err(),
            38,
        );
        nested.push(&vec![vec![5_i128]]).unwrap();
        let col = ColumnBuilder::<Vec<Vec<i128>>>::finish(&mut nested).unwrap();
        let par1_ir::IrData::List { offsets, child } = col.data() else {
            panic!("expected outer list");
        };
        assert_eq!(offsets.as_slice(), &[0, 1, 2]);
        let par1_ir::IrData::List {
            offsets: inner_offsets,
            child: leaf,
        } = child.data()
        else {
            panic!("expected inner list");
        };
        assert_eq!(inner_offsets.as_slice(), &[0, 2, 3]);
        assert_eq!(leaf.as_scalar_slice::<i128>(), Some(&[1, 2, 5][..]));

        // Synthetic offset overflow (both pre-check and post-loop jump) without large allocations.
        #[derive(Default)]
        struct SyntheticLenBuilder {
            len: usize,
            step: usize,
            pushes: usize,
            truncates: Vec<usize>,
            fail_finish: bool,
        }
        impl ColumnBuilder<i32> for SyntheticLenBuilder {
            fn reserve(&mut self, _additional: usize) {}
            fn push(&mut self, _value: &i32) -> Result<()> {
                self.pushes += 1;
                self.len += self.step;
                Ok(())
            }
            fn push_null_slot(&mut self) {
                self.len += 1;
            }
            fn len(&self) -> usize {
                self.len
            }
            fn truncate(&mut self, len: usize) {
                self.truncates.push(len);
                self.len = self.len.min(len);
            }
            fn finish(&mut self) -> Result<IrColumn> {
                if self.fail_finish {
                    return Err(ParquetError::invalid_input("synthetic finish failure"));
                }
                self.len = 0;
                Ok(IrColumn::from_typed(
                    &IrType::Int32,
                    IrBuf::from_vec(Vec::<i32>::new()),
                    0,
                    0,
                    None,
                )?)
            }
        }

        // Pre-check overflow: rejects before pushing any element.
        let mut pre = ListBuilder {
            offsets: vec![0, i32::MAX - 1],
            child: SyntheticLenBuilder {
                len: (i32::MAX - 1) as usize,
                step: 1,
                ..Default::default()
            },
        };
        let err = pre.push(&vec![1, 2]).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
        assert_eq!(pre.child.pushes, 0);
        assert_eq!(pre.offsets, vec![0, i32::MAX - 1]);

        // Post-loop overflow: pushes elements, hits i32 overflow, and rolls child back.
        let mut post = ListBuilder {
            offsets: vec![0, i32::MAX - 2],
            child: SyntheticLenBuilder {
                len: (i32::MAX - 2) as usize,
                step: 2,
                ..Default::default()
            },
        };
        let err = post.push(&vec![1, 2]).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
        assert_eq!(post.child.len, (i32::MAX - 2) as usize);
        assert_eq!(post.child.truncates, vec![(i32::MAX - 2) as usize]);
        assert_eq!(post.offsets, vec![0, i32::MAX - 2]);

        // finish_col failure resets child to 0.
        let mut fail_fin = ListBuilder {
            offsets: vec![0, 2],
            child: SyntheticLenBuilder {
                len: 2,
                step: 1,
                fail_finish: true,
                ..Default::default()
            },
        };
        assert!(ColumnBuilder::<Vec<i32>>::finish(&mut fail_fin).is_err());
        assert_eq!(fail_fin.child.len, 0);
        assert_eq!(fail_fin.offsets, vec![0]);
    }

    #[test]
    fn map_builder_rolls_back_on_key_value_error_and_overflow() {
        // Mid-key failure in BTreeMap<i128, i32>.
        let mut maps = MapBuilder::<DecimalBuilder<i128, 38, 0>, PrimitiveBuilder<i32>>::default();
        maps.push(&BTreeMap::from([(1_i128, 10_i32)])).unwrap();
        assert_invalid_input(
            maps.push(&BTreeMap::from([(2_i128, 20), (i128::MAX, 99)]))
                .unwrap_err(),
            38,
        );
        maps.push(&BTreeMap::from([(3_i128, 30_i32)])).unwrap();
        let col = ColumnBuilder::<BTreeMap<i128, i32>>::finish(&mut maps).unwrap();
        let par1_ir::IrData::List { offsets, child } = col.data() else {
            panic!("expected map list storage");
        };
        assert_eq!(offsets.as_slice(), &[0, 1, 2]);
        let par1_ir::IrData::Struct { fields, .. } = child.data() else {
            panic!("expected map entries struct");
        };
        assert_eq!(fields[0].as_scalar_slice::<i128>(), Some(&[1, 3][..]));
        assert_eq!(fields[1].as_scalar_slice::<i32>(), Some(&[10, 30][..]));

        // Mid-value failure in BTreeMap<i32, i128> (key pushed before value errors).
        let mut val_maps =
            MapBuilder::<PrimitiveBuilder<i32>, DecimalBuilder<i128, 38, 0>>::default();
        val_maps.push(&BTreeMap::from([(1_i32, 10_i128)])).unwrap();
        assert_invalid_input(
            val_maps
                .push(&BTreeMap::from([(2_i32, 20), (3, i128::MAX)]))
                .unwrap_err(),
            38,
        );
        val_maps.push(&BTreeMap::from([(4_i32, 40_i128)])).unwrap();
        let col = ColumnBuilder::<BTreeMap<i32, i128>>::finish(&mut val_maps).unwrap();
        let par1_ir::IrData::List { offsets, child } = col.data() else {
            panic!("expected map list storage");
        };
        assert_eq!(offsets.as_slice(), &[0, 1, 2]);
        let par1_ir::IrData::Struct { fields, .. } = child.data() else {
            panic!("expected map entries struct");
        };
        assert_eq!(fields[0].as_scalar_slice::<i32>(), Some(&[1, 4][..]));
        assert_eq!(fields[1].as_scalar_slice::<i128>(), Some(&[10, 40][..]));

        // HashMap<String, Vec<i128>> nested mid-value failure.
        let mut hash_maps =
            MapBuilder::<StrBuilder, ListBuilder<DecimalBuilder<i128, 38, 0>>>::default();
        hash_maps
            .push(&HashMap::from([("a".to_string(), vec![1_i128])]))
            .unwrap();
        assert_invalid_input(
            hash_maps
                .push(&HashMap::from([
                    ("b".to_string(), vec![2_i128]),
                    ("c".to_string(), vec![3, i128::MAX]),
                ]))
                .unwrap_err(),
            38,
        );
        hash_maps
            .push(&HashMap::from([("d".to_string(), vec![4_i128])]))
            .unwrap();
        let col = ColumnBuilder::<HashMap<String, Vec<i128>>>::finish(&mut hash_maps).unwrap();
        let par1_ir::IrData::List { offsets, child } = col.data() else {
            panic!("expected map list storage");
        };
        assert_eq!(offsets.as_slice(), &[0, 1, 2]);
        let par1_ir::IrData::Struct { fields, .. } = child.data() else {
            panic!("expected map entries struct");
        };
        let par1_ir::IrData::Utf8(keys) = fields[0].data() else {
            panic!("expected utf8 keys");
        };
        assert_eq!(keys.value(0), "a");
        assert_eq!(keys.value(1), "d");
        let par1_ir::IrData::List {
            offsets: val_offsets,
            child: val_leaf,
        } = fields[1].data()
        else {
            panic!("expected list values");
        };
        assert_eq!(val_offsets.as_slice(), &[0, 1, 2]);
        assert_eq!(val_leaf.as_scalar_slice::<i128>(), Some(&[1, 4][..]));

        // Synthetic map offset overflow (pre-check and post-loop) + finish_col cleanup.
        #[derive(Default)]
        struct SyntheticMapChild {
            len: usize,
            step: usize,
            pushes: usize,
            fail_finish: bool,
        }
        impl ColumnBuilder<i32> for SyntheticMapChild {
            fn reserve(&mut self, _additional: usize) {}
            fn push(&mut self, _value: &i32) -> Result<()> {
                self.pushes += 1;
                self.len += self.step;
                Ok(())
            }
            fn push_null_slot(&mut self) {
                self.len += 1;
            }
            fn len(&self) -> usize {
                self.len
            }
            fn truncate(&mut self, len: usize) {
                self.len = self.len.min(len);
            }
            fn finish(&mut self) -> Result<IrColumn> {
                if self.fail_finish {
                    return Err(ParquetError::invalid_input("synthetic key finish failure"));
                }
                self.len = 0;
                Ok(IrColumn::from_typed(
                    &IrType::Int32,
                    IrBuf::from_vec(Vec::<i32>::new()),
                    0,
                    0,
                    None,
                )?)
            }
        }

        // Pre-check overflow.
        let mut pre = MapBuilder {
            offsets: vec![0, i32::MAX - 1],
            keys: SyntheticMapChild {
                len: (i32::MAX - 1) as usize,
                step: 1,
                ..Default::default()
            },
            values: SyntheticMapChild {
                len: (i32::MAX - 1) as usize,
                step: 1,
                ..Default::default()
            },
        };
        let err = pre.push(&BTreeMap::from([(1, 10), (2, 20)])).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
        assert_eq!(pre.keys.pushes, 0);
        assert_eq!(pre.values.pushes, 0);
        assert_eq!(pre.offsets, vec![0, i32::MAX - 1]);

        // Post-loop overflow rolls back both keys and values.
        let mut post = MapBuilder {
            offsets: vec![0, i32::MAX - 2],
            keys: SyntheticMapChild {
                len: (i32::MAX - 2) as usize,
                step: 2,
                ..Default::default()
            },
            values: SyntheticMapChild {
                len: (i32::MAX - 2) as usize,
                step: 2,
                ..Default::default()
            },
        };
        let err = post.push(&BTreeMap::from([(1, 10), (2, 20)])).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
        assert_eq!(post.keys.len, (i32::MAX - 2) as usize);
        assert_eq!(post.values.len, (i32::MAX - 2) as usize);
        assert_eq!(post.offsets, vec![0, i32::MAX - 2]);

        // finish_col failure on keys resets values too.
        let mut fail_fin = MapBuilder {
            offsets: vec![0, 2],
            keys: SyntheticMapChild {
                len: 2,
                step: 1,
                fail_finish: true,
                ..Default::default()
            },
            values: SyntheticMapChild {
                len: 2,
                step: 1,
                ..Default::default()
            },
        };
        assert!(ColumnBuilder::<BTreeMap<i32, i32>>::finish(&mut fail_fin).is_err());
        assert_eq!(fail_fin.keys.len, 0);
        assert_eq!(fail_fin.values.len, 0);
        assert_eq!(fail_fin.offsets, vec![0]);
    }
}
