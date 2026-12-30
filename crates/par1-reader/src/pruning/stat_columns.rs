//! Materialize validated bounds in native column storage.

use par1_format::errors::{ParquetError, Result};
use par1_format::types::PhysicalType;
use par1_ir::bitmap::BitBuilder;
use par1_ir::column::IrBuf;
use par1_ir::schema::{BinaryLayout, IrType as T, TimeUnit};
use par1_ir::{
    BinaryValues, BinaryViews, IrColumn, Offsets, RawBuf, Utf8Values, Utf8Views, Validity,
};
use par1_kernel::plain::decode_bytes::view_of;

use super::trust::StatValueRef;
use crate::filter::predicate::MS_PER_DAY_I64;

/// Builds a native column of the leaf's value type (not its dictionary keys).
/// Each unavailable or unrepresentable bound occupies a null slot.
pub(super) fn stat_column(
    values: &[Option<StatValueRef<'_>>],
    target: &T,
    physical: PhysicalType,
) -> Result<IrColumn> {
    let len = values.len();
    let mut valid = BitBuilder::new(len);
    let finish_validity = |valid: BitBuilder| Validity::from_bit_buf(valid.finish_bit_buf());
    macro_rules! lanes {
        ($get:expr) => {{
            let out: Vec<_> = values
                .iter()
                .map(|v| {
                    let v = v.and_then($get);
                    valid.append(v.is_some());
                    v.unwrap_or_default()
                })
                .collect();
            return Ok(IrColumn::from_typed(
                target,
                IrBuf::from_vec(out),
                0,
                len,
                finish_validity(valid),
            )?);
        }};
    }
    match target {
        T::Boolean => {
            let mut bits = BitBuilder::new(len);
            for v in values {
                let v = v.and_then(StatValueRef::as_bool);
                valid.append(v.is_some());
                bits.append(v.unwrap_or_default());
            }
            Ok(IrColumn::from_bool(
                RawBuf::from_vec(bits.into_vec()),
                0,
                len,
                finish_validity(valid),
            )?)
        }
        T::Int8 => lanes!(|v| i8::try_from(v.as_i32()?).ok()),
        T::Int16 => lanes!(|v| i16::try_from(v.as_i32()?).ok()),
        T::Int32 | T::Date32 | T::Time32(TimeUnit::Second | TimeUnit::Millisecond) => {
            lanes!(StatValueRef::as_i32)
        }
        T::Int64 | T::Duration(_) | T::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond) => {
            lanes!(StatValueRef::as_i64)
        }
        T::UInt8 => lanes!(|v| u8::try_from(v.as_u32()?).ok()),
        T::UInt16 => lanes!(|v| u16::try_from(v.as_u32()?).ok()),
        T::UInt32 => lanes!(StatValueRef::as_u32),
        T::UInt64 => lanes!(StatValueRef::as_u64),
        T::Float16 => lanes!(|v| Some(v.as_f16()?.to_bits())),
        T::Float32 => lanes!(StatValueRef::as_f32),
        T::Float64 => lanes!(StatValueRef::as_f64),
        T::Date64 => lanes!(|v| match (physical, v) {
            (PhysicalType::INT32, StatValueRef::Int32(d)) => Some(i64::from(d) * MS_PER_DAY_I64),
            (_, StatValueRef::Int64(ms)) => Some(ms),
            _ => None,
        }),
        T::Timestamp(..) => lanes!(|v| v.as_i64().or_else(|| v.as_i32().map(i64::from))),
        T::Decimal32(..) => lanes!(|v| i32::try_from(v.as_decimal()?.to_i128()?).ok()),
        T::Decimal64(..) => lanes!(|v| i64::try_from(v.as_decimal()?.to_i128()?).ok()),
        T::Decimal128(..) => lanes!(|v| v.as_decimal()?.to_i128()),
        T::Decimal256(..) => lanes!(StatValueRef::as_decimal),
        t if t.is_utf8() || t.binary_layout().is_some() => {
            let is_utf8 = t.is_utf8();
            let bytes = values.iter().map(|v| {
                v.and_then(StatValueRef::as_bytes)
                    .filter(|b| !is_utf8 || std::str::from_utf8(b).is_ok())
            });
            match (t, t.binary_layout()) {
                (T::Utf8, _) | (_, Some(BinaryLayout::Binary)) => {
                    offset_bytes::<i32>(is_utf8, bytes, valid)
                }
                (T::LargeUtf8, _) | (_, Some(BinaryLayout::LargeBinary)) => {
                    offset_bytes::<i64>(is_utf8, bytes, valid)
                }
                _ => view_bytes(is_utf8, bytes, valid),
            }
        }
        T::FixedSizeBinary(_) | T::Uuid => {
            let width = match target {
                T::FixedSizeBinary(w) => *w as usize,
                T::Uuid => 16,
                _ => unreachable!(),
            };
            let size = len.checked_mul(width).ok_or_else(size_error)?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(size).map_err(|_| size_error())?;
            for v in values {
                let bound = v
                    .and_then(StatValueRef::as_bytes)
                    .filter(|b| b.len() == width);
                valid.append(bound.is_some());
                if let Some(b) = bound {
                    bytes.extend_from_slice(b);
                } else {
                    bytes.resize(bytes.len() + width, 0);
                }
            }
            Ok(IrColumn::from_fixed(
                target,
                RawBuf::from_vec(bytes),
                0,
                len,
                finish_validity(valid),
            )?)
        }
        _ => Ok(IrColumn::all_null(target, len)?),
    }
}

fn offset_bytes<'a, O: par1_ir::Offset + par1_ir::column::Scalar + TryFrom<usize>>(
    is_utf8: bool,
    values: impl ExactSizeIterator<Item = Option<&'a [u8]>>,
    mut valid: BitBuilder,
) -> Result<IrColumn> {
    let len = values.len();
    let mut ends = Vec::with_capacity(len + 1);
    ends.push(O::ZERO);
    let mut bytes = Vec::new();
    for value in values {
        valid.append(value.is_some());
        let b = value.unwrap_or_default();
        let end = bytes.len().checked_add(b.len()).ok_or_else(size_error)?;
        ends.push(O::try_from(end).map_err(|_| size_error())?);
        bytes.extend_from_slice(b);
    }
    let validity = Validity::from_bit_buf(valid.finish_bit_buf());
    let raw = RawBuf::from_vec(bytes);
    let raw_offsets = IrBuf::from_vec(ends).into_raw();
    if O::IS_LARGE {
        let offsets = Offsets::try_new(raw_offsets.try_into_typed::<i64>()?, 0, len)?;
        if is_utf8 {
            Ok(IrColumn::from_large_utf8(
                Utf8Values::try_new(offsets, raw)?,
                validity,
            )?)
        } else {
            Ok(IrColumn::from_large_binary(
                BinaryValues::try_new(offsets, raw)?,
                validity,
            )?)
        }
    } else {
        let offsets = Offsets::try_new(raw_offsets.try_into_typed::<i32>()?, 0, len)?;
        if is_utf8 {
            Ok(IrColumn::from_utf8(
                Utf8Values::try_new(offsets, raw)?,
                validity,
            )?)
        } else {
            Ok(IrColumn::from_binary(
                BinaryValues::try_new(offsets, raw)?,
                validity,
            )?)
        }
    }
}

fn view_bytes<'a>(
    is_utf8: bool,
    values: impl ExactSizeIterator<Item = Option<&'a [u8]>>,
    mut valid: BitBuilder,
) -> Result<IrColumn> {
    let len = values.len();
    let mut views = Vec::with_capacity(len);
    let mut buffers = Vec::new();
    let mut bytes = Vec::new();
    for value in values {
        valid.append(value.is_some());
        let b = value.unwrap_or_default();
        if b.len() <= 12 {
            views.push(view_of(b, 0, 0));
            continue;
        }
        let blen = i32::try_from(b.len()).map_err(|_| size_error())? as usize;
        if bytes.len() > i32::MAX as usize - blen {
            buffers.push(RawBuf::from_vec(std::mem::take(&mut bytes)));
        }
        let buffer = i32::try_from(buffers.len()).map_err(|_| size_error())? as u32;
        views.push(view_of(b, buffer, bytes.len() as u32));
        bytes.extend_from_slice(b);
    }
    if !bytes.is_empty() {
        buffers.push(RawBuf::from_vec(bytes));
    }
    let validity = Validity::from_bit_buf(valid.finish_bit_buf());
    let views = IrBuf::from_vec(views);
    let buffers = buffers.into_boxed_slice();
    if is_utf8 {
        Ok(IrColumn::from_utf8_view(
            Utf8Views::try_new(views, buffers, 0, len)?,
            validity,
        )?)
    } else {
        Ok(IrColumn::from_binary_view(
            BinaryViews::try_new(views, buffers, 0, len)?,
            validity,
        )?)
    }
}

fn size_error() -> ParquetError {
    ParquetError::general("Column statistics exceed the output type's byte limits")
}

#[cfg(test)]
mod tests {
    use super::*;
    use par1_ir::column::Int256;

    #[test]
    fn native_bounds_preserve_signed_decimal_width_and_null_overflow() {
        let huge = Int256 { low: 0, high: -1 };
        let values = [
            Some(StatValueRef::Decimal(huge)),
            None,
            Some(StatValueRef::Decimal(Int256::from_i128(-5))),
        ];
        let narrow = stat_column(&values, &T::Decimal32(9, 2), PhysicalType::BYTE_ARRAY).unwrap();
        let lanes = narrow.as_scalar_slice::<i32>().expect("decimal32 storage");
        assert_eq!(lanes, [0, 0, -5]);
        assert_eq!(narrow.null_count(), 2);
        let wide = stat_column(&values, &T::Decimal256(76, 2), PhysicalType::BYTE_ARRAY).unwrap();
        let lanes = wide
            .as_scalar_slice::<Int256>()
            .expect("decimal256 storage");
        assert_eq!(lanes[0], huge);
        assert_eq!(wide.null_count(), 1);
    }

    #[test]
    fn native_utf8_bounds_cover_offsets_and_views() {
        use par1_ir::IrData;
        let long = b"a non-inline bound";
        let input = [
            Some(StatValueRef::Bytes(b"x")),
            Some(StatValueRef::Bytes(b"\xff")),
            Some(StatValueRef::Bytes(long)),
            None,
        ];
        for t in [T::Utf8, T::LargeUtf8, T::Utf8View] {
            let col = stat_column(&input, &t, PhysicalType::BYTE_ARRAY).unwrap();
            col.validate_type(&t).unwrap();
            let nulls = col.mask().unwrap();
            assert_eq!(
                (0..4).map(|i| nulls.is_valid(i)).collect::<Vec<_>>(),
                [true, false, true, false]
            );
            match col.data() {
                IrData::Utf8(leaf) => {
                    assert_eq!(leaf.offsets().as_slice()[2], 1);
                    assert_eq!(&leaf.values().as_bytes()[1..], long);
                }
                IrData::LargeUtf8(leaf) => {
                    assert_eq!(leaf.offsets().as_slice()[2], 1);
                    assert_eq!(&leaf.values().as_bytes()[1..], long);
                }
                IrData::Utf8View(leaf) => {
                    assert_eq!(leaf.as_slice()[2], view_of(long, 0, 0));
                    assert_eq!(leaf.buffers()[0].as_bytes(), long);
                }
                _ => panic!("UTF8 bounds storage"),
            }
        }
    }
}
