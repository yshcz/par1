//! Arrow array compaction (`WindowSelection` -> dense surviving rows) and
//! small-batch coalescing using `arrow-array` and `arrow-data` without extra
//! crate dependencies.

use std::sync::Arc;

use arrow_array::types::*;
use arrow_array::{
    Array, ArrayRef, BinaryArray, DictionaryArray, FixedSizeListArray, LargeListArray, ListArray,
    MapArray, NullArray, PrimitiveArray, RecordBatch, RecordBatchOptions, StringArray, StructArray,
    make_array, new_empty_array,
};
use arrow_buffer::{ArrowNativeType, BooleanBufferBuilder, NullBuffer};
use arrow_data::transform::MutableArrayData;
use arrow_schema::{DataType, SchemaRef};
use par1_format::errors::{ParquetError, Result};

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

/// Checks whether appending `next` to `accum` can be coalesced without
/// overflowing 32-bit offsets (`Utf8`/`Binary`/`List`/`Map`) or any
/// `Dictionary` key type (including inside nested containers).
pub(crate) fn can_coalesce_batches(accum: &[RecordBatch], next: &RecordBatch) -> bool {
    if accum.is_empty() {
        return true;
    }
    for col in 0..next.num_columns() {
        let parts: Vec<ArrayRef> = accum.iter().map(|b| Arc::clone(b.column(col))).collect();
        if !can_coalesce_arrays(&parts, next.column(col)) {
            return false;
        }
    }
    true
}

fn can_coalesce_arrays(accum: &[ArrayRef], next: &ArrayRef) -> bool {
    if accum.is_empty() {
        return true;
    }
    match next.data_type() {
        DataType::Utf8 => {
            let total_bytes = accum
                .iter()
                .chain(std::iter::once(next))
                .map(|a| {
                    let s = a.as_any().downcast_ref::<StringArray>().unwrap();
                    let offsets = s.value_offsets();
                    offsets
                        .last()
                        .zip(offsets.first())
                        .map_or(0usize, |(&end, &start)| (end - start).max(0) as usize)
                })
                .fold(0usize, usize::saturating_add);
            i32::try_from(total_bytes).is_ok()
        }
        DataType::Binary => {
            let total_bytes = accum
                .iter()
                .chain(std::iter::once(next))
                .map(|a| {
                    let b = a.as_any().downcast_ref::<BinaryArray>().unwrap();
                    let offsets = b.value_offsets();
                    offsets
                        .last()
                        .zip(offsets.first())
                        .map_or(0usize, |(&end, &start)| (end - start).max(0) as usize)
                })
                .fold(0usize, usize::saturating_add);
            i32::try_from(total_bytes).is_ok()
        }
        DataType::Dictionary(key_type, _) => {
            let max_keys: Option<usize> = match key_type.as_ref() {
                DataType::Int8 => Some(i8::MAX as usize),
                DataType::UInt8 => Some(u8::MAX as usize),
                DataType::Int16 => Some(i16::MAX as usize),
                DataType::UInt16 => Some(u16::MAX as usize),
                _ => None,
            };
            let Some(max_keys) = max_keys else {
                return true;
            };
            let first = &accum[0];
            if accum
                .iter()
                .chain(std::iter::once(next))
                .all(|a| dict_values_ptr_eq(first, a, key_type))
            {
                return true;
            }
            let total_vals = accum
                .iter()
                .map(|a| dict_values_len(a, key_type))
                .sum::<usize>()
                .saturating_add(dict_values_len(next, key_type));
            total_vals <= max_keys
        }
        DataType::Struct(fields) => {
            let next_s = next
                .as_any()
                .downcast_ref::<StructArray>()
                .expect("StructArray downcast");
            for child_idx in 0..fields.len() {
                let child_arrays: Vec<ArrayRef> = accum
                    .iter()
                    .map(|a| {
                        Arc::clone(
                            a.as_any()
                                .downcast_ref::<StructArray>()
                                .expect("StructArray downcast")
                                .column(child_idx),
                        )
                    })
                    .collect();
                if !can_coalesce_arrays(&child_arrays, next_s.column(child_idx)) {
                    return false;
                }
            }
            true
        }
        DataType::List(_) => {
            let total_elems = accum
                .iter()
                .chain(std::iter::once(next))
                .map(|a| {
                    let l = a.as_any().downcast_ref::<ListArray>().unwrap();
                    let offsets = l.value_offsets();
                    offsets
                        .last()
                        .zip(offsets.first())
                        .map_or(0usize, |(&end, &start)| (end - start).max(0) as usize)
                })
                .fold(0usize, usize::saturating_add);
            if i32::try_from(total_elems).is_err() {
                return false;
            }
            let child_arrays: Vec<ArrayRef> = accum
                .iter()
                .map(|a| Arc::clone(a.as_any().downcast_ref::<ListArray>().unwrap().values()))
                .collect();
            let next_vals = next.as_any().downcast_ref::<ListArray>().unwrap().values();
            can_coalesce_arrays(&child_arrays, next_vals)
        }
        DataType::LargeList(_) => {
            let child_arrays: Vec<ArrayRef> = accum
                .iter()
                .map(|a| {
                    Arc::clone(
                        a.as_any()
                            .downcast_ref::<LargeListArray>()
                            .unwrap()
                            .values(),
                    )
                })
                .collect();
            let next_vals = next
                .as_any()
                .downcast_ref::<LargeListArray>()
                .unwrap()
                .values();
            can_coalesce_arrays(&child_arrays, next_vals)
        }
        DataType::FixedSizeList(_, _) => {
            let child_arrays: Vec<ArrayRef> = accum
                .iter()
                .map(|a| {
                    Arc::clone(
                        a.as_any()
                            .downcast_ref::<FixedSizeListArray>()
                            .unwrap()
                            .values(),
                    )
                })
                .collect();
            let next_vals = next
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .unwrap()
                .values();
            can_coalesce_arrays(&child_arrays, next_vals)
        }
        DataType::Map(_, _) => {
            let total_entries = accum
                .iter()
                .chain(std::iter::once(next))
                .map(|a| {
                    let m = a.as_any().downcast_ref::<MapArray>().unwrap();
                    let offsets = m.value_offsets();
                    offsets
                        .last()
                        .zip(offsets.first())
                        .map_or(0usize, |(&end, &start)| (end - start).max(0) as usize)
                })
                .fold(0usize, usize::saturating_add);
            if i32::try_from(total_entries).is_err() {
                return false;
            }
            let child_arrays: Vec<ArrayRef> = accum
                .iter()
                .map(|a| {
                    Arc::new(
                        a.as_any()
                            .downcast_ref::<MapArray>()
                            .unwrap()
                            .entries()
                            .clone(),
                    ) as ArrayRef
                })
                .collect();
            let next_entries: ArrayRef = Arc::new(
                next.as_any()
                    .downcast_ref::<MapArray>()
                    .unwrap()
                    .entries()
                    .clone(),
            );
            can_coalesce_arrays(&child_arrays, &next_entries)
        }
        _ => true,
    }
}

fn dict_values_ptr_eq(a: &ArrayRef, b: &ArrayRef, key_type: &DataType) -> bool {
    macro_rules! check {
        ($k:ty) => {{
            let da = a.as_any().downcast_ref::<DictionaryArray<$k>>().unwrap();
            let db = b.as_any().downcast_ref::<DictionaryArray<$k>>().unwrap();
            Arc::ptr_eq(da.values(), db.values())
        }};
    }
    match key_type {
        DataType::Int8 => check!(Int8Type),
        DataType::Int16 => check!(Int16Type),
        DataType::Int32 => check!(Int32Type),
        DataType::Int64 => check!(Int64Type),
        DataType::UInt8 => check!(UInt8Type),
        DataType::UInt16 => check!(UInt16Type),
        DataType::UInt32 => check!(UInt32Type),
        DataType::UInt64 => check!(UInt64Type),
        _ => false,
    }
}

fn dict_values_len(a: &ArrayRef, key_type: &DataType) -> usize {
    macro_rules! len_of {
        ($k:ty) => {{
            a.as_any()
                .downcast_ref::<DictionaryArray<$k>>()
                .unwrap()
                .values()
                .len()
        }};
    }
    match key_type {
        DataType::Int8 => len_of!(Int8Type),
        DataType::Int16 => len_of!(Int16Type),
        DataType::Int32 => len_of!(Int32Type),
        DataType::Int64 => len_of!(Int64Type),
        DataType::UInt8 => len_of!(UInt8Type),
        DataType::UInt16 => len_of!(UInt16Type),
        DataType::UInt32 => len_of!(UInt32Type),
        DataType::UInt64 => len_of!(UInt64Type),
        _ => 0,
    }
}

/// Concatenates one or more [`RecordBatch`]es sharing `schema` into a single
/// [`RecordBatch`].
pub(crate) fn concat_record_batches(
    schema: &SchemaRef,
    batches: &[RecordBatch],
) -> Result<RecordBatch> {
    debug_assert!(!batches.is_empty());
    if batches.len() == 1 {
        return Ok(batches[0].clone());
    }
    if schema.fields().is_empty() {
        let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
        let options = RecordBatchOptions::new().with_row_count(Some(total));
        return RecordBatch::try_new_with_options(Arc::clone(schema), Vec::new(), &options)
            .map_err(|e| ParquetError::General(format!("Cannot assemble record batch: {e}")));
    }
    let mut columns = Vec::with_capacity(schema.fields().len());
    for c in 0..schema.fields().len() {
        let parts: Vec<ArrayRef> = batches.iter().map(|b| Arc::clone(b.column(c))).collect();
        columns.push(concat_arrays(&parts)?);
    }
    RecordBatch::try_new(Arc::clone(schema), columns)
        .map_err(|e| ParquetError::General(format!("Cannot assemble record batch: {e}")))
}

/// Concatenates one or more arrays of identical data type.
fn concat_arrays(arrays: &[ArrayRef]) -> Result<ArrayRef> {
    if arrays.len() == 1 {
        return Ok(Arc::clone(&arrays[0]));
    }
    match arrays[0].data_type() {
        DataType::Null => {
            let total: usize = arrays.iter().map(|a| a.len()).sum();
            Ok(Arc::new(NullArray::new(total)))
        }
        DataType::Struct(fields) => {
            let total: usize = arrays.iter().map(|a| a.len()).sum();
            let any_nulls = arrays.iter().any(|a| a.nulls().is_some());
            let nulls = any_nulls.then(|| {
                let mut b = BooleanBufferBuilder::new(total);
                for a in arrays {
                    match a.nulls() {
                        Some(n) => b.append_buffer(n.inner()),
                        None => b.append_n(a.len(), true),
                    }
                }
                NullBuffer::new(b.finish())
            });
            let mut children = Vec::with_capacity(fields.len());
            for c in 0..fields.len() {
                let parts: Vec<ArrayRef> = arrays
                    .iter()
                    .map(|a| {
                        Arc::clone(
                            a.as_any()
                                .downcast_ref::<StructArray>()
                                .expect("StructArray downcast")
                                .column(c),
                        )
                    })
                    .collect();
                children.push(concat_arrays(&parts)?);
            }
            let out = StructArray::try_new(fields.clone(), children, nulls)
                .map_err(|e| ParquetError::General(format!("Cannot concat StructArray: {e}")))?;
            Ok(Arc::new(out))
        }
        DataType::Dictionary(key_type, _) => match key_type.as_ref() {
            DataType::Int8 => concat_dict::<Int8Type>(arrays),
            DataType::Int16 => concat_dict::<Int16Type>(arrays),
            DataType::Int32 => concat_dict::<Int32Type>(arrays),
            DataType::Int64 => concat_dict::<Int64Type>(arrays),
            DataType::UInt8 => concat_dict::<UInt8Type>(arrays),
            DataType::UInt16 => concat_dict::<UInt16Type>(arrays),
            DataType::UInt32 => concat_dict::<UInt32Type>(arrays),
            DataType::UInt64 => concat_dict::<UInt64Type>(arrays),
            other => Err(ParquetError::General(format!(
                "Unsupported Dictionary key type {other:?}"
            ))),
        },
        _ => {
            let array_data: Vec<_> = arrays.iter().map(|a| a.to_data()).collect();
            let refs: Vec<&_> = array_data.iter().collect();
            let total: usize = arrays.iter().map(|a| a.len()).sum();
            let mut mutable = MutableArrayData::try_new(refs, false, total)
                .map_err(|e| ParquetError::General(format!("Cannot concat arrays: {e}")))?;
            for (idx, a) in arrays.iter().enumerate() {
                mutable
                    .try_extend(idx, 0, a.len())
                    .map_err(|e| ParquetError::General(format!("Cannot concat arrays: {e}")))?;
            }
            Ok(make_array(mutable.freeze()))
        }
    }
}

fn concat_dict<K: ArrowDictionaryKeyType>(arrays: &[ArrayRef]) -> Result<ArrayRef> {
    let dicts: Vec<&DictionaryArray<K>> = arrays
        .iter()
        .map(|a| {
            a.as_any()
                .downcast_ref::<DictionaryArray<K>>()
                .expect("DictionaryArray downcast")
        })
        .collect();
    let shared = dicts
        .iter()
        .all(|d| Arc::ptr_eq(d.values(), dicts[0].values()));
    if shared {
        let key_parts: Vec<ArrayRef> = dicts
            .iter()
            .map(|d| Arc::new(d.keys().clone()) as ArrayRef)
            .collect();
        let keys_ref = concat_arrays(&key_parts)?;
        let keys = keys_ref
            .as_any()
            .downcast_ref::<PrimitiveArray<K>>()
            .expect("PrimitiveArray downcast")
            .clone();
        let out = DictionaryArray::<K>::try_new(keys, Arc::clone(dicts[0].values()))
            .map_err(|e| ParquetError::General(format!("Cannot concat DictionaryArray: {e}")))?;
        return Ok(Arc::new(out));
    }

    let total_rows: usize = dicts.iter().map(|d| d.len()).sum();
    let val_parts: Vec<ArrayRef> = dicts.iter().map(|d| Arc::clone(d.values())).collect();
    let combined_values = concat_arrays(&val_parts)?;

    let mut keys: Vec<Option<K::Native>> = Vec::with_capacity(total_rows);
    let mut val_offset = 0usize;
    for d in &dicts {
        for i in 0..d.len() {
            if d.is_null(i) {
                keys.push(None);
            } else {
                let k = d.keys().value(i).as_usize() + val_offset;
                let native = K::Native::from_usize(k).ok_or_else(|| {
                    ParquetError::General(format!("Dictionary key {k} overflows key type"))
                })?;
                keys.push(Some(native));
            }
        }
        val_offset += d.values().len();
    }
    let key_array = PrimitiveArray::<K>::from_iter(keys);
    let out = DictionaryArray::<K>::try_new(key_array, combined_values)
        .map_err(|e| ParquetError::General(format!("Cannot concat DictionaryArray: {e}")))?;
    Ok(Arc::new(out))
}
