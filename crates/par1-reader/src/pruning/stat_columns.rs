//! Materialize validated bounds in native column storage.

use par1_format::errors::{ParquetError, Result};
use par1_format::types::PhysicalType;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{IrBuf, IrData as C, Offsets};
use par1_ir::schema::{IrType as T, TimeUnit};
use par1_ir::{IrColumn, IrNulls};
use par1_kernel::plain::decode_bytes::view_of;

use super::trust::StatValueRef;
use crate::filter::compile::MS_PER_DAY_I64;

/// Builds a native column of the leaf's value type (not its dictionary keys).
/// Each unavailable or unrepresentable bound occupies a null slot.
pub(super) fn stat_column(
    values: &[Option<StatValueRef<'_>>],
    target: &T,
    physical: PhysicalType,
) -> Result<IrColumn> {
    let len = values.len();
    let mut valid = BitBufferBuilder::new(len);
    let mut push_valid = |ok| valid.append(ok);
    macro_rules! lanes {
        ($variant:ident, $get:expr) => {
            C::$variant(IrBuf::from_vec(
                values
                    .iter()
                    .map(|v| {
                        let v = v.and_then($get);
                        push_valid(v.is_some());
                        v.unwrap_or_default()
                    })
                    .collect(),
            ))
        };
    }
    let data = match target {
        T::Boolean => {
            let mut bits = BitBufferBuilder::new(len);
            for v in values {
                let v = v.and_then(StatValueRef::as_bool);
                push_valid(v.is_some());
                bits.append(v.unwrap_or_default());
            }
            C::Boolean(IrBuf::from_vec(bits.into_vec()))
        }
        T::Int8 => lanes!(Int8, |v| i8::try_from(v.as_i32()?).ok()),
        T::Int16 => lanes!(Int16, |v| i16::try_from(v.as_i32()?).ok()),
        T::Int32 | T::Date32 | T::Time32(TimeUnit::Second | TimeUnit::Millisecond) => {
            lanes!(Int32, StatValueRef::as_i32)
        }
        T::Int64 | T::Duration(_) | T::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond) => {
            lanes!(Int64, StatValueRef::as_i64)
        }
        T::UInt8 => lanes!(UInt8, |v| u8::try_from(v.as_u32()?).ok()),
        T::UInt16 => lanes!(UInt16, |v| u16::try_from(v.as_u32()?).ok()),
        T::UInt32 => lanes!(UInt32, StatValueRef::as_u32),
        T::UInt64 => lanes!(UInt64, StatValueRef::as_u64),
        T::Float16 => lanes!(UInt16, |v| Some(v.as_f16()?.to_bits())),
        T::Float32 => lanes!(Float32, StatValueRef::as_f32),
        T::Float64 => lanes!(Float64, StatValueRef::as_f64),
        T::Date64 => lanes!(Int64, |v| match (physical, v) {
            (PhysicalType::INT32, StatValueRef::Int32(d)) => Some(i64::from(d) * MS_PER_DAY_I64),
            (_, StatValueRef::Int64(ms)) => Some(ms),
            _ => None,
        }),
        T::Timestamp(..) => lanes!(Int64, |v| v.as_i64().or_else(|| v.as_i32().map(i64::from))),
        T::Decimal32(..) => lanes!(Int32, |v| i32::try_from(v.as_decimal()?.to_i128()?).ok()),
        T::Decimal64(..) => lanes!(Int64, |v| i64::try_from(v.as_decimal()?.to_i128()?).ok()),
        T::Decimal128(..) => lanes!(Int128, |v| v.as_decimal()?.to_i128()),
        T::Decimal256(..) => lanes!(Int256, StatValueRef::as_decimal),
        T::Binary | T::LargeBinary | T::Utf8 | T::LargeUtf8 | T::Utf8View | T::BinaryView => {
            let bytes = values.iter().map(|v| {
                v.and_then(StatValueRef::as_bytes)
                    .filter(|b| !target.is_utf8() || std::str::from_utf8(b).is_ok())
            });
            match target {
                T::Binary | T::Utf8 => offset_bytes::<i32>(bytes, &mut valid, Offsets::I32)?,
                T::LargeBinary | T::LargeUtf8 => {
                    offset_bytes::<i64>(bytes, &mut valid, Offsets::I64)?
                }
                _ => view_bytes(bytes, &mut valid)?,
            }
        }
        T::FixedSizeBinary(_) | T::Uuid => {
            let width = match target {
                T::FixedSizeBinary(w) => usize::try_from(*w).map_err(|_| size_error())?,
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
                push_valid(bound.is_some());
                if let Some(b) = bound {
                    bytes.extend_from_slice(b);
                } else {
                    bytes.resize(bytes.len() + width, 0);
                }
            }
            C::FixedSizeBinary {
                width,
                values: IrBuf::from_vec(bytes),
            }
        }
        _ => return Ok(IrColumn::new_null(target, len)?),
    };
    let valid = valid.finish_bitmap();
    let nulls = (valid.count_set() != len).then(|| IrNulls::from_valid_bits(valid));
    Ok(IrColumn::new(data, 0, len, nulls)?)
}

fn offset_bytes<'a, O: par1_ir::column::Scalar + TryFrom<usize> + Default>(
    values: impl ExactSizeIterator<Item = Option<&'a [u8]>>,
    valid: &mut BitBufferBuilder,
    offsets: impl FnOnce(IrBuf<O>) -> Offsets,
) -> Result<C> {
    let mut ends = Vec::with_capacity(values.len() + 1);
    ends.push(O::default());
    let mut bytes = Vec::new();
    for value in values {
        valid.append(value.is_some());
        let b = value.unwrap_or_default();
        let end = bytes.len().checked_add(b.len()).ok_or_else(size_error)?;
        ends.push(O::try_from(end).map_err(|_| size_error())?);
        bytes.extend_from_slice(b);
    }
    Ok(C::Binary {
        offsets: offsets(IrBuf::from_vec(ends)),
        values: IrBuf::from_vec(bytes),
    })
}

fn view_bytes<'a>(
    values: impl ExactSizeIterator<Item = Option<&'a [u8]>>,
    valid: &mut BitBufferBuilder,
) -> Result<C> {
    let mut views = Vec::with_capacity(values.len());
    let mut buffers = Vec::new();
    let mut bytes = Vec::new();
    for value in values {
        valid.append(value.is_some());
        let b = value.unwrap_or_default();
        if b.len() <= 12 {
            views.push(view_of(b, 0, 0));
            continue;
        }
        let len = i32::try_from(b.len()).map_err(|_| size_error())? as usize;
        if bytes.len() > i32::MAX as usize - len {
            buffers.push(IrBuf::from_vec(std::mem::take(&mut bytes)));
        }
        let buffer = u32::try_from(buffers.len()).map_err(|_| size_error())?;
        views.push(view_of(b, buffer, bytes.len() as u32));
        bytes.extend_from_slice(b);
    }
    if !bytes.is_empty() {
        buffers.push(IrBuf::from_vec(bytes));
    }
    Ok(C::View {
        views: IrBuf::from_vec(views),
        buffers,
    })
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
        let C::Int32(lanes) = narrow.data() else {
            panic!("decimal32 storage")
        };
        assert_eq!(lanes.as_slice(), [0, 0, -5]);
        assert_eq!(narrow.nulls().unwrap().null_count(), 2);
        let wide = stat_column(&values, &T::Decimal256(76, 2), PhysicalType::BYTE_ARRAY).unwrap();
        let C::Int256(lanes) = wide.data() else {
            panic!("decimal256 storage")
        };
        assert_eq!(lanes.as_slice()[0], huge);
        assert_eq!(wide.nulls().unwrap().null_count(), 1);
    }

    #[test]
    fn native_utf8_bounds_cover_offsets_and_views() {
        let long = b"a non-inline bound";
        let input = [
            Some(StatValueRef::Bytes(b"x")),
            Some(StatValueRef::Bytes(b"\xff")),
            Some(StatValueRef::Bytes(long)),
            None,
        ];
        for t in [T::Utf8, T::LargeUtf8, T::Utf8View] {
            let col = stat_column(&input, &t, PhysicalType::BYTE_ARRAY).unwrap();
            col.validate_layout(&t).unwrap();
            let nulls = col.nulls().unwrap().mask();
            assert_eq!(
                (0..4).map(|i| nulls.is_valid(i)).collect::<Vec<_>>(),
                [true, false, true, false]
            );
            match col.data() {
                C::Binary { offsets, values } => {
                    assert_eq!(offsets.get(2), Some(1));
                    assert_eq!(&values.bytes()[1..], long);
                }
                C::View { views, buffers } => {
                    assert_eq!(views.as_slice()[2], view_of(long, 0, 0));
                    assert_eq!(buffers[0].bytes(), long);
                }
                _ => panic!("UTF8 bounds storage"),
            }
        }
    }
}
