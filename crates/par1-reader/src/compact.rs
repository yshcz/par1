//! Compact Arrow arrays and validity buffers to the selected rows.

use std::sync::Arc;

use arrow_array::types::*;
use arrow_array::{
    Array, ArrayRef, DictionaryArray, NullArray, PrimitiveArray, StructArray, make_array,
    new_empty_array,
};
use arrow_buffer::{BooleanBufferBuilder, NullBuffer, ScalarBuffer};
use arrow_data::transform::MutableArrayData;
use arrow_schema::{DataType, IntervalUnit, TimeUnit};
use par1_format::errors::{ParquetError, Result};
use par1_kernel::validity::compact_into;

use crate::selection::WindowSelection;

/// Compacts `array` (length `sel.len()`) down to the `sel.selected_count()`
/// rows marked selected in `sel`, preserving original value bit patterns
/// (including float `-0.0` sign bits) and nested `Struct` parent/child null
/// buffers.
///
/// Zero-copy when `sel` selects every row or a single contiguous run.
pub(crate) fn compact_array(array: &ArrayRef, sel: &WindowSelection) -> Result<ArrayRef> {
    debug_assert_eq!(array.len(), sel.len());
    if sel.is_all() {
        return Ok(Arc::clone(array));
    }
    if sel.is_empty() {
        return Ok(new_empty_array(array.data_type()));
    }
    // Single contiguous run -> zero-copy slice.
    let mut runs = sel.iter_runs();
    if let Some(first) = runs.next()
        && runs.next().is_none()
    {
        return Ok(array.slice(first.start, first.len()));
    }

    match array.data_type() {
        DataType::Null => Ok(Arc::new(NullArray::new(sel.selected_count()))),
        DataType::Int8 => compact_primitive::<Int8Type>(array, sel),
        DataType::Int16 => compact_primitive::<Int16Type>(array, sel),
        DataType::Int32 => compact_primitive::<Int32Type>(array, sel),
        DataType::Int64 => compact_primitive::<Int64Type>(array, sel),
        DataType::UInt8 => compact_primitive::<UInt8Type>(array, sel),
        DataType::UInt16 => compact_primitive::<UInt16Type>(array, sel),
        DataType::UInt32 => compact_primitive::<UInt32Type>(array, sel),
        DataType::UInt64 => compact_primitive::<UInt64Type>(array, sel),
        DataType::Float16 => compact_primitive::<Float16Type>(array, sel),
        DataType::Float32 => compact_primitive::<Float32Type>(array, sel),
        DataType::Float64 => compact_primitive::<Float64Type>(array, sel),
        DataType::Date32 => compact_primitive::<Date32Type>(array, sel),
        DataType::Date64 => compact_primitive::<Date64Type>(array, sel),
        DataType::Time32(TimeUnit::Second) => compact_primitive::<Time32SecondType>(array, sel),
        DataType::Time32(TimeUnit::Millisecond) => {
            compact_primitive::<Time32MillisecondType>(array, sel)
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            compact_primitive::<Time64MicrosecondType>(array, sel)
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            compact_primitive::<Time64NanosecondType>(array, sel)
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            compact_primitive::<TimestampSecondType>(array, sel)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            compact_primitive::<TimestampMillisecondType>(array, sel)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            compact_primitive::<TimestampMicrosecondType>(array, sel)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            compact_primitive::<TimestampNanosecondType>(array, sel)
        }
        DataType::Duration(TimeUnit::Second) => compact_primitive::<DurationSecondType>(array, sel),
        DataType::Duration(TimeUnit::Millisecond) => {
            compact_primitive::<DurationMillisecondType>(array, sel)
        }
        DataType::Duration(TimeUnit::Microsecond) => {
            compact_primitive::<DurationMicrosecondType>(array, sel)
        }
        DataType::Duration(TimeUnit::Nanosecond) => {
            compact_primitive::<DurationNanosecondType>(array, sel)
        }
        DataType::Interval(IntervalUnit::YearMonth) => {
            compact_primitive::<IntervalYearMonthType>(array, sel)
        }
        DataType::Interval(IntervalUnit::DayTime) => {
            compact_primitive::<IntervalDayTimeType>(array, sel)
        }
        DataType::Interval(IntervalUnit::MonthDayNano) => {
            compact_primitive::<IntervalMonthDayNanoType>(array, sel)
        }
        DataType::Decimal32(_, _) => compact_primitive::<Decimal32Type>(array, sel),
        DataType::Decimal64(_, _) => compact_primitive::<Decimal64Type>(array, sel),
        DataType::Decimal128(_, _) => compact_primitive::<Decimal128Type>(array, sel),
        DataType::Decimal256(_, _) => compact_primitive::<Decimal256Type>(array, sel),
        DataType::Struct(fields) => {
            let s = array
                .as_any()
                .downcast_ref::<StructArray>()
                .expect("StructArray downcast");
            let nulls = s.nulls().and_then(|n| compact_null_buffer(n, sel));
            let mut children = Vec::with_capacity(fields.len());
            for child in s.columns() {
                children.push(compact_array(child, sel)?);
            }
            let out = StructArray::try_new(fields.clone(), children, nulls)
                .map_err(|e| ParquetError::General(format!("Cannot compact StructArray: {e}")))?;
            Ok(Arc::new(out))
        }
        DataType::Dictionary(key_type, _) => match key_type.as_ref() {
            DataType::Int8 => compact_dict::<Int8Type>(array, sel),
            DataType::Int16 => compact_dict::<Int16Type>(array, sel),
            DataType::Int32 => compact_dict::<Int32Type>(array, sel),
            DataType::Int64 => compact_dict::<Int64Type>(array, sel),
            DataType::UInt8 => compact_dict::<UInt8Type>(array, sel),
            DataType::UInt16 => compact_dict::<UInt16Type>(array, sel),
            DataType::UInt32 => compact_dict::<UInt32Type>(array, sel),
            DataType::UInt64 => compact_dict::<UInt64Type>(array, sel),
            other => Err(ParquetError::General(format!(
                "Unsupported Dictionary key type {other:?}"
            ))),
        },
        _ => {
            let data = array.to_data();
            let mut mutable =
                MutableArrayData::try_new(vec![&data], false, sel.selected_count())
                    .map_err(|e| ParquetError::General(format!("Cannot compact array: {e}")))?;
            for run in sel.iter_runs() {
                mutable
                    .try_extend(0, run.start, run.end)
                    .map_err(|e| ParquetError::General(format!("Cannot compact array: {e}")))?;
            }
            Ok(make_array(mutable.freeze()))
        }
    }
}

fn compact_primitive<T: ArrowPrimitiveType>(
    array: &ArrayRef,
    sel: &WindowSelection,
) -> Result<ArrayRef> {
    let prim = array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .expect("PrimitiveArray downcast");
    let sel_nulls = NullBuffer::new(sel.to_boolean_buffer());
    let mut out = Vec::with_capacity(sel.selected_count());
    compact_into(prim.values(), Some((&sel_nulls, 0)), &mut out, |v| v);
    let nulls = prim.nulls().and_then(|n| compact_null_buffer(n, sel));
    let out_arr = PrimitiveArray::<T>::new(ScalarBuffer::from(out), nulls)
        .with_data_type(array.data_type().clone());
    Ok(Arc::new(out_arr))
}

fn compact_dict<K: ArrowDictionaryKeyType>(
    array: &ArrayRef,
    sel: &WindowSelection,
) -> Result<ArrayRef> {
    let dict = array
        .as_any()
        .downcast_ref::<DictionaryArray<K>>()
        .expect("DictionaryArray downcast");
    let keys_ref: ArrayRef = Arc::new(dict.keys().clone());
    let compacted_keys_ref = compact_array(&keys_ref, sel)?;
    let compacted_keys = compacted_keys_ref
        .as_any()
        .downcast_ref::<PrimitiveArray<K>>()
        .expect("PrimitiveArray downcast")
        .clone();
    let out = DictionaryArray::<K>::try_new(compacted_keys, Arc::clone(dict.values()))
        .map_err(|e| ParquetError::General(format!("Cannot compact DictionaryArray: {e}")))?;
    Ok(Arc::new(out))
}

/// Compacts a [`NullBuffer`] (length `sel.len()`) to the `sel.selected_count()`
/// selected positions of `sel`. Returns `None` if all compacted entries are
/// valid.
pub(crate) fn compact_null_buffer(nulls: &NullBuffer, sel: &WindowSelection) -> Option<NullBuffer> {
    debug_assert_eq!(nulls.len(), sel.len());
    if sel.is_all() {
        return Some(nulls.clone());
    }
    if sel.is_empty() {
        return None;
    }
    let mut runs = sel.iter_runs();
    if let Some(first) = runs.next()
        && runs.next().is_none()
    {
        let sliced = nulls.slice(first.start, first.len());
        return (sliced.null_count() > 0).then_some(sliced);
    }
    let mut b = BooleanBufferBuilder::new(sel.selected_count());
    let mut any_null = false;
    for idx in sel.selected_indices() {
        let valid = nulls.is_valid(idx);
        any_null |= !valid;
        b.append(valid);
    }
    any_null.then(|| NullBuffer::new(b.finish()))
}
