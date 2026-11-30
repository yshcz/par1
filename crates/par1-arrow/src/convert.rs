//! Move decoded buffers into Arrow arrays.

use std::sync::Arc;

use arrow_array::types::*;
use arrow_array::{
    ArrayRef, BooleanArray, FixedSizeBinaryArray, GenericByteArray, GenericByteViewArray,
    NullArray, OffsetSizeTrait, PrimitiveArray,
};
use arrow_buffer::{
    ArrowNativeType, BooleanBuffer, Buffer, IntervalDayTime, IntervalMonthDayNano, NullBuffer,
    OffsetBuffer, ScalarBuffer, i256,
};
use arrow_schema::{ArrowError, DataType as A, IntervalUnit, TimeUnit};
use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::SharedBuffer;
use par1_ir::column::{ColumnData as C, DayTime, Int256, MonthDayNano, Offsets, Scalar, Values};
use par1_ir::{IrColumn, IrNulls};

fn arrow_error(error: ArrowError) -> ParquetError {
    ParquetError::General(error.to_string())
}

fn invalid() -> ParquetError {
    ParquetError::General("IR column storage does not match the Arrow type".to_owned())
}

fn shared(values: SharedBuffer) -> Buffer {
    let bytes = values
        .as_bytes_if_bytes()
        .unwrap_or_else(|| bytes::Bytes::from_owner(values));
    Buffer::from(bytes)
}

fn buffer<T: ArrowNativeType>(values: Values<T>) -> Buffer {
    match values {
        Values::Owned(values) => Buffer::from_vec(values),
        Values::Shared(values) => shared(values),
    }
}

struct NativeOwner<T>(Vec<T>);

impl<T: Scalar> AsRef<[u8]> for NativeOwner<T> {
    fn as_ref(&self) -> &[u8] {
        T::as_bytes(&self.0)
    }
}

fn layout_buffer<T: Scalar>(values: Values<T>) -> Buffer {
    match values {
        Values::Owned(values) => Buffer::from(bytes::Bytes::from_owner(NativeOwner(values))),
        Values::Shared(values) => shared(values),
    }
}

fn scalar<T: ArrowNativeType>(
    values: Buffer,
    offset: usize,
    len: usize,
) -> Result<ScalarBuffer<T>> {
    if offset
        .checked_add(len)
        .is_none_or(|end| end > values.len() / size_of::<T>())
    {
        return Err(invalid());
    }
    if values.is_empty() {
        // Empty shared buffers need not have a pointer aligned for T.
        return Ok(ScalarBuffer::from(Vec::new()));
    }
    if !values.as_ptr().cast::<T>().is_aligned() {
        return Err(invalid());
    }
    Ok(ScalarBuffer::new(values, offset, len))
}

fn validity<const TRUSTED: bool>(nulls: IrNulls) -> NullBuffer {
    let (bits, offset, len, count) = nulls.into_parts();
    let bits = BooleanBuffer::new(buffer(bits), offset, len);
    if TRUSTED && let Some(count) = count {
        debug_assert_eq!(len - bits.count_set_bits(), count);
        // SAFETY: readers count nulls while building the bitmap; slices
        // drop that count so a partial window takes the checked path.
        unsafe { NullBuffer::new_unchecked(bits, count) }
    } else {
        NullBuffer::new(bits)
    }
}

fn offsets<const TRUSTED: bool, O: OffsetSizeTrait>(
    values: Values<O>,
    offset: usize,
    len: usize,
) -> Result<OffsetBuffer<O>> {
    let values = scalar::<O>(
        buffer(values),
        offset,
        len.checked_add(1).ok_or_else(invalid)?,
    )?;
    if !TRUSTED && (values[0] < O::default() || values.windows(2).any(|w| w[0] > w[1])) {
        return Err(invalid());
    }
    debug_assert!(values[0] >= O::default() && values.windows(2).all(|w| w[0] <= w[1]));
    // SAFETY: the window has at least one offset. The offsets are either
    // checked above or produced monotonically from decoded values or levels.
    Ok(unsafe { OffsetBuffer::new_unchecked(values) })
}

fn primitive<const TRUSTED: bool, T: ArrowPrimitiveType>(
    data_type: &A,
    values: Buffer,
    offset: usize,
    len: usize,
    nulls: Option<NullBuffer>,
) -> Result<PrimitiveArray<T>> {
    if !PrimitiveArray::<T>::is_compatible(data_type) {
        return Err(invalid());
    }
    let values = scalar(values, offset, len)?;
    let array = if TRUSTED {
        debug_assert_eq!(values.len(), len);
        debug_assert!(nulls.as_ref().is_none_or(|n| n.len() == len));
        // SAFETY: scalar validates the buffer window and the column has a
        // validity bitmap of the same length. All native patterns are valid.
        unsafe { PrimitiveArray::<T>::new_unchecked(values, nulls) }
    } else {
        PrimitiveArray::<T>::try_new(values, nulls).map_err(arrow_error)?
    };
    Ok(array.with_data_type(data_type.clone()))
}

fn byte_array<const TRUSTED: bool, T: ByteArrayType>(
    offsets: Values<T::Offset>,
    values: Values<u8>,
    offset: usize,
    len: usize,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef> {
    let offsets = self::offsets::<TRUSTED, _>(offsets, offset, len)?;
    let values = buffer(values);
    let array = if TRUSTED {
        debug_assert!(
            GenericByteArray::<T>::try_new(offsets.clone(), values.clone(), nulls.clone()).is_ok()
        );
        // SAFETY: page decoders check UTF-8 before appending strings, and
        // build nondecreasing in-bounds offsets; gather copies whole values.
        unsafe { GenericByteArray::<T>::new_unchecked(offsets, values, nulls) }
    } else {
        GenericByteArray::<T>::try_new(offsets, values, nulls).map_err(arrow_error)?
    };
    Ok(Arc::new(array))
}

fn view_array<const TRUSTED: bool, T: ByteViewType>(
    views: Values<u128>,
    buffers: Vec<Values<u8>>,
    offset: usize,
    len: usize,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef> {
    let views = scalar(buffer(views), offset, len)?;
    let buffers: Arc<[Buffer]> = buffers.into_iter().map(buffer).collect();
    let array = if TRUSTED {
        debug_assert!(
            GenericByteViewArray::<T>::try_new(views.clone(), Arc::clone(&buffers), nulls.clone())
                .is_ok()
        );
        // SAFETY: decoders validate UTF-8, generate views only of complete
        // values, and pin every referenced buffer. Gather preserves them.
        unsafe { GenericByteViewArray::<T>::new_unchecked(views, buffers, nulls) }
    } else {
        GenericByteViewArray::<T>::try_new(views, buffers, nulls).map_err(arrow_error)?
    };
    Ok(Arc::new(array))
}

fn convert<const TRUSTED: bool>(column: IrColumn, data_type: &A) -> Result<ArrayRef> {
    let (data, offset, len, nulls) = column.into_parts();
    let nulls = nulls.map(validity::<TRUSTED>);
    macro_rules! prim {
        ($t:ty, $v:expr) => {
            Arc::new(primitive::<TRUSTED, $t>(data_type, $v, offset, len, nulls)?)
        };
    }
    let array: ArrayRef = match (data_type, data) {
        (A::Null, C::Null) => Arc::new(NullArray::new(len)),
        (A::Boolean, C::Boolean(values)) => {
            let values = BooleanBuffer::new(buffer(values), offset, len);
            let array = if TRUSTED {
                debug_assert!(nulls.as_ref().is_none_or(|n| n.len() == len));
                // SAFETY: value and validity windows have the same length.
                unsafe { BooleanArray::new_unchecked(values, nulls) }
            } else {
                BooleanArray::new(values, nulls)
            };
            Arc::new(array)
        }
        (A::Int8, C::Int8(v)) => prim!(Int8Type, buffer(v)),
        (A::Int16, C::Int16(v)) => prim!(Int16Type, buffer(v)),
        (A::Int32, C::Int32(v)) => prim!(Int32Type, buffer(v)),
        (A::Int64, C::Int64(v)) => prim!(Int64Type, buffer(v)),
        (A::UInt8, C::UInt8(v)) => prim!(UInt8Type, buffer(v)),
        (A::UInt16, C::UInt16(v)) => prim!(UInt16Type, buffer(v)),
        (A::UInt32, C::UInt32(v)) => prim!(UInt32Type, buffer(v)),
        (A::UInt64, C::UInt64(v)) => prim!(UInt64Type, buffer(v)),
        (A::Float16, C::Float16(v)) => prim!(Float16Type, buffer(v)),
        (A::Float32, C::Float32(v)) => prim!(Float32Type, buffer(v)),
        (A::Float64, C::Float64(v)) => prim!(Float64Type, buffer(v)),
        (A::Date32, C::Int32(v)) => prim!(Date32Type, buffer(v)),
        (A::Date64, C::Int64(v)) => prim!(Date64Type, buffer(v)),
        (A::Decimal32(..), C::Int32(v)) => prim!(Decimal32Type, buffer(v)),
        (A::Decimal64(..), C::Int64(v)) => prim!(Decimal64Type, buffer(v)),
        (A::Decimal128(..), C::Decimal128(v)) => prim!(Decimal128Type, buffer(v)),
        (A::Decimal256(..), C::Decimal256(v)) => {
            // Both layouts are repr(C), with an unsigned low limb followed
            // by a signed high limb. No byte swap or allocation retyping.
            const {
                assert!(size_of::<Int256>() == size_of::<i256>());
                assert!(align_of::<Int256>() == align_of::<i256>());
                assert!(std::mem::offset_of!(Int256, low) == 0);
                assert!(std::mem::offset_of!(Int256, high) == size_of::<u128>());
            }
            prim!(Decimal256Type, layout_buffer(v))
        }
        (A::Interval(IntervalUnit::YearMonth), C::YearMonth(v)) => {
            prim!(IntervalYearMonthType, buffer(v))
        }
        (A::Interval(IntervalUnit::DayTime), C::DayTime(v)) => {
            const {
                assert!(size_of::<DayTime>() == size_of::<IntervalDayTime>());
                assert!(align_of::<DayTime>() == align_of::<IntervalDayTime>());
                assert!(
                    std::mem::offset_of!(DayTime, milliseconds)
                        == std::mem::offset_of!(IntervalDayTime, milliseconds)
                );
            }
            prim!(IntervalDayTimeType, layout_buffer(v))
        }
        (A::Interval(IntervalUnit::MonthDayNano), C::MonthDayNano(v)) => {
            const {
                assert!(size_of::<MonthDayNano>() == size_of::<IntervalMonthDayNano>());
                assert!(align_of::<MonthDayNano>() == align_of::<IntervalMonthDayNano>());
                assert!(
                    std::mem::offset_of!(MonthDayNano, days)
                        == std::mem::offset_of!(IntervalMonthDayNano, days)
                );
                assert!(
                    std::mem::offset_of!(MonthDayNano, nanoseconds)
                        == std::mem::offset_of!(IntervalMonthDayNano, nanoseconds)
                );
            }
            prim!(IntervalMonthDayNanoType, layout_buffer(v))
        }
        (A::Time32(TimeUnit::Second), C::Int32(v)) => prim!(Time32SecondType, buffer(v)),
        (A::Time32(TimeUnit::Millisecond), C::Int32(v)) => prim!(Time32MillisecondType, buffer(v)),
        (A::Time64(TimeUnit::Microsecond), C::Int64(v)) => prim!(Time64MicrosecondType, buffer(v)),
        (A::Time64(TimeUnit::Nanosecond), C::Int64(v)) => prim!(Time64NanosecondType, buffer(v)),
        (A::Duration(unit), C::Int64(v)) => match unit {
            TimeUnit::Second => prim!(DurationSecondType, buffer(v)),
            TimeUnit::Millisecond => prim!(DurationMillisecondType, buffer(v)),
            TimeUnit::Microsecond => prim!(DurationMicrosecondType, buffer(v)),
            TimeUnit::Nanosecond => prim!(DurationNanosecondType, buffer(v)),
        },
        (A::Timestamp(unit, _), C::Int64(v)) => match unit {
            TimeUnit::Second => prim!(TimestampSecondType, buffer(v)),
            TimeUnit::Millisecond => prim!(TimestampMillisecondType, buffer(v)),
            TimeUnit::Microsecond => prim!(TimestampMicrosecondType, buffer(v)),
            TimeUnit::Nanosecond => prim!(TimestampNanosecondType, buffer(v)),
        },
        (
            A::Binary,
            C::Binary {
                offsets: Offsets::I32(o),
                values,
            },
        ) => return byte_array::<TRUSTED, BinaryType>(o, values, offset, len, nulls),
        (
            A::Utf8,
            C::Binary {
                offsets: Offsets::I32(o),
                values,
            },
        ) => return byte_array::<TRUSTED, Utf8Type>(o, values, offset, len, nulls),
        (
            A::LargeBinary,
            C::Binary {
                offsets: Offsets::I64(o),
                values,
            },
        ) => return byte_array::<TRUSTED, LargeBinaryType>(o, values, offset, len, nulls),
        (
            A::LargeUtf8,
            C::Binary {
                offsets: Offsets::I64(o),
                values,
            },
        ) => return byte_array::<TRUSTED, LargeUtf8Type>(o, values, offset, len, nulls),
        (A::BinaryView, C::View { views, buffers }) => {
            return view_array::<TRUSTED, BinaryViewType>(views, buffers, offset, len, nulls);
        }
        (A::Utf8View, C::View { views, buffers }) => {
            return view_array::<TRUSTED, StringViewType>(views, buffers, offset, len, nulls);
        }
        (A::FixedSizeBinary(w), C::FixedSizeBinary { width, values })
            if usize::try_from(*w) == Ok(width) =>
        {
            let values = buffer(values).slice_with_length(offset * width, len * width);
            let array = if TRUSTED {
                debug_assert!(
                    FixedSizeBinaryArray::try_new_with_len(*w, values.clone(), nulls.clone(), len)
                        .is_ok()
                );
                // SAFETY: IR checked the storage length; the byte window
                // contains exactly the declared number of fixed-width rows.
                unsafe { FixedSizeBinaryArray::new_unchecked(*w, values, nulls, len) }
            } else {
                FixedSizeBinaryArray::try_new_with_len(*w, values, nulls, len)
                    .map_err(arrow_error)?
            };
            Arc::new(array)
        }
        _ => return Err(invalid()),
    };
    Ok(array)
}

/// Converts a column to Arrow, validating its data and retaining its buffers.
pub fn column_to_arrow(column: IrColumn, data_type: &A) -> Result<ArrayRef> {
    convert::<false>(column, data_type)
}

#[cfg(test)]
mod tests {
    use arrow_array::{BinaryArray, Decimal256Array};

    use super::*;

    #[test]
    fn decimal_limb_conversion_keeps_a_sliced_allocation() {
        let data = vec![
            Int256 { low: 1, high: 0 },
            Int256 {
                low: u128::MAX,
                high: -1,
            },
            Int256 {
                low: 0,
                high: i128::MIN,
            },
            Int256 {
                low: u128::MAX,
                high: i128::MAX,
            },
        ];
        let ptr = data.as_ptr().wrapping_add(1);
        let column = IrColumn::new(C::Decimal256(Values::Owned(data)), 1, 3, None).unwrap();
        let array = column_to_arrow(column, &A::Decimal256(76, 0)).unwrap();
        let array = array.as_any().downcast_ref::<Decimal256Array>().unwrap();
        assert_eq!(array.values().as_ptr().cast::<Int256>(), ptr);
        assert_eq!(
            array.values().as_ref(),
            &[i256::from_i128(-1), i256::MIN, i256::MAX]
        );
    }

    #[test]
    fn sliced_binary_values_keep_a_shared_non_bytes_owner() {
        let buffer = SharedBuffer::from_vec(b"-abxyz-".to_vec()).slice(1..6);
        let ptr = buffer.bytes().as_ptr();
        let data = C::Binary {
            offsets: Offsets::I32(Values::Owned(vec![0, 2, 5])),
            values: Values::Shared(buffer),
        };
        let column = IrColumn::new(data, 1, 1, None).unwrap();
        let array = column_to_arrow(column, &A::Binary).unwrap();
        let array = array.as_any().downcast_ref::<BinaryArray>().unwrap();
        assert_eq!(array.value(0), b"xyz");
        assert_eq!(array.values().as_ptr(), ptr);
    }

    #[test]
    fn validating_conversion_rejects_invalid_utf8_and_offsets() {
        for (offsets, bytes) in [
            (vec![0, 1], vec![0xff]),
            (vec![1, 0], vec![b'a']),
            (vec![0, 2], vec![b'a']),
        ] {
            let data = C::Binary {
                offsets: Offsets::I32(Values::Owned(offsets)),
                values: Values::Owned(bytes),
            };
            let column = IrColumn::new(data, 0, 1, None).unwrap();
            assert!(column_to_arrow(column, &A::Utf8).is_err());
        }
    }
}
