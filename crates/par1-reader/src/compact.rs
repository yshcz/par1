//! Compact Arrow arrays and validity buffers to the selected rows.

use std::sync::Arc;

use arrow_array::types::*;
use arrow_array::{
    Array, ArrayRef, DictionaryArray, GenericByteArray, GenericByteViewArray, NullArray,
    PrimitiveArray, StructArray, make_array, new_empty_array,
};
use arrow_buffer::bit_chunk_iterator::BitChunks;
use arrow_buffer::{
    ArrowNativeType, BooleanBufferBuilder, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer,
};
use arrow_data::transform::MutableArrayData;
use arrow_schema::{DataType, IntervalUnit, TimeUnit};
use par1_format::errors::{ParquetError, Result};
use par1_kernel::bitpack::low_bits;
use par1_kernel::validity::compact_copy_into;

use crate::selection::{MaskSlice, WindowSelection};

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
        DataType::Utf8 => Ok(compact_bytes::<Utf8Type>(array, sel)),
        DataType::Binary => Ok(compact_bytes::<BinaryType>(array, sel)),
        DataType::LargeUtf8 => Ok(compact_bytes::<LargeUtf8Type>(array, sel)),
        DataType::LargeBinary => Ok(compact_bytes::<LargeBinaryType>(array, sel)),
        DataType::Utf8View => Ok(compact_views::<StringViewType>(array, sel)),
        DataType::BinaryView => Ok(compact_views::<BinaryViewType>(array, sel)),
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
    Ok(Arc::new(compact_primitive_values(prim, sel)))
}

fn compact_primitive_values<T: ArrowPrimitiveType>(
    array: &PrimitiveArray<T>,
    sel: &WindowSelection,
) -> PrimitiveArray<T> {
    let values = compact_values(array.values(), sel);
    let nulls = array.nulls().and_then(|n| compact_null_buffer(n, sel));
    PrimitiveArray::<T>::new(values, nulls).with_data_type(array.data_type().clone())
}

fn compact_values<T: ArrowNativeType>(values: &[T], sel: &WindowSelection) -> ScalarBuffer<T> {
    let mut out = Vec::with_capacity(sel.selected_count());
    #[cfg(target_endian = "little")]
    let mask = sel.as_mask_slice().expect("partial selection");
    #[cfg(target_endian = "little")]
    let chunks = mask.bit_chunks();
    #[cfg(not(target_endian = "little"))]
    let mask = sel.to_boolean_buffer();
    #[cfg(not(target_endian = "little"))]
    let chunks = mask.bit_chunks();
    compact_copy_into(values, &chunks, &mut out);
    ScalarBuffer::from(out)
}

fn compact_views<T: ByteViewType>(array: &ArrayRef, sel: &WindowSelection) -> ArrayRef {
    let array = array
        .as_any()
        .downcast_ref::<GenericByteViewArray<T>>()
        .unwrap();
    let views = compact_values(array.views(), sel);
    let buffers = Arc::clone(array.data_buffers());
    let nulls = array.nulls().and_then(|n| compact_null_buffer(n, sel));
    // SAFETY: the views retain their original bytes, validity, and backing
    // buffers in the original buffer order; nulls match the selected views.
    Arc::new(unsafe { GenericByteViewArray::<T>::new_unchecked(views, buffers, nulls) })
}

fn compact_bytes<T: ByteArrayType>(array: &ArrayRef, sel: &WindowSelection) -> ArrayRef {
    let array = array
        .as_any()
        .downcast_ref::<GenericByteArray<T>>()
        .unwrap();
    let offsets = array.value_offsets();
    let total = sel
        .iter_runs()
        .map(|r| offsets[r.end].as_usize() - offsets[r.start].as_usize())
        .sum();
    let mut data = Vec::with_capacity(total);
    let mut rebased = Vec::with_capacity(sel.selected_count() + 1);
    rebased.push(T::Offset::usize_as(0));
    for run in sel.iter_runs() {
        let start = offsets[run.start].as_usize();
        let end = offsets[run.end].as_usize();
        let base = data.len();
        data.extend_from_slice(&array.value_data()[start..end]);
        rebased.extend(
            offsets[run.start + 1..=run.end]
                .iter()
                .map(|o| T::Offset::usize_as(base + (o.as_usize() - start))),
        );
    }
    // The runs are disjoint, so rebased offsets fit the original width.
    let offsets = OffsetBuffer::new(ScalarBuffer::from(rebased));
    let nulls = array.nulls().and_then(|n| compact_null_buffer(n, sel));
    // SAFETY: each value is copied unchanged, including bytes at null slots.
    // Offsets describe exactly those values and nulls match their selection.
    Arc::new(unsafe {
        GenericByteArray::<T>::new_unchecked(offsets, Buffer::from_vec(data), nulls)
    })
}

fn compact_dict<K: ArrowDictionaryKeyType>(
    array: &ArrayRef,
    sel: &WindowSelection,
) -> Result<ArrayRef> {
    let dict = array
        .as_any()
        .downcast_ref::<DictionaryArray<K>>()
        .expect("DictionaryArray downcast");
    let keys = compact_primitive_values(dict.keys(), sel);
    let out = DictionaryArray::<K>::try_new(keys, Arc::clone(dict.values()))
        .map_err(|e| ParquetError::General(format!("Cannot compact DictionaryArray: {e}")))?;
    Ok(Arc::new(out))
}

/// Compacts a [`NullBuffer`] (length `sel.len()`) to the `sel.selected_count()`
/// selected positions of `sel`. Returns `None` if all compacted entries are
/// valid.
pub(crate) fn compact_null_buffer(nulls: &NullBuffer, sel: &WindowSelection) -> Option<NullBuffer> {
    debug_assert_eq!(nulls.len(), sel.len());
    if nulls.null_count() == 0 || sel.is_empty() {
        return None;
    }
    if sel.is_all() {
        return Some(nulls.clone());
    }
    let mut runs = sel.iter_runs();
    if let Some(first) = runs.next()
        && runs.next().is_none()
    {
        let sliced = nulls.slice(first.start, first.len());
        return (sliced.null_count() > 0).then_some(sliced);
    }
    let mask = sel.as_mask_slice().expect("partial selection");
    let mut b = BooleanBufferBuilder::new(sel.selected_count());
    let mut any_null = false;
    for_each_selected_validity(&mask, &nulls.inner().bit_chunks(), |word, n| {
        any_null |= word != low_bits(n as u32);
        b.append_word(word, n);
    });
    any_null.then(|| NullBuffer::new(b.finish()))
}

/// Emits each non-empty word of validity packed into selected-row order.
pub(crate) fn for_each_selected_validity(
    mask: &MaskSlice<'_>,
    validity: &BitChunks<'_>,
    mut emit: impl FnMut(u64, usize),
) {
    debug_assert_eq!(
        mask.len(),
        validity.chunk_len() * 64 + validity.remainder_len()
    );
    for (row, valid) in (0..mask.len()).step_by(64).zip(validity.iter_padded()) {
        let (keep, width) = mask.word_at(row);
        if keep == 0 {
            continue;
        }
        let mut rejected = keep & !valid;
        let n = keep.count_ones();
        let packed = if keep == low_bits(width as u32) {
            valid & keep
        } else if rejected == keep {
            0
        } else {
            // Start with all selected slots valid. Only map the selected
            // nulls to their ranks, which is cheap for mostly-valid words.
            let mut packed = low_bits(n);
            while rejected != 0 {
                let bit = rejected.isolate_lowest_one();
                let rank = (keep & (bit - 1)).count_ones();
                packed &= !(1 << rank);
                rejected &= rejected - 1;
            }
            packed
        };
        emit(packed, n as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::builder::StringViewBuilder;
    use arrow_array::{BinaryArray, Float64Array, Int32Array, StringArray, StringViewArray};
    use arrow_buffer::BooleanBuffer;

    fn selection(keep: Vec<bool>) -> WindowSelection {
        WindowSelection::from_boolean_buffer(&BooleanBuffer::from(keep))
    }

    #[test]
    fn compact_primitive_matches_scalar_with_sliced_validity() {
        let source = Float64Array::new(
            ScalarBuffer::from_iter((0..200).map(|i| {
                f64::from_bits(match i % 5 {
                    0 => 1 << 63,
                    1 => 0,
                    2 => 0x7ff0_0000_0000_0000 | i,
                    3 => 0xfff8_0000_0000_0000 | i,
                    _ => i,
                })
            })),
            Some(NullBuffer::from(
                (0..200).map(|i| i % 3 != 0).collect::<Vec<_>>(),
            )),
        );
        for offset in [0, 1, 7, 63] {
            for len in [0, 1, 63, 64, 65, 129] {
                let array = source.slice(offset, len);
                let input: ArrayRef = Arc::new(array.clone());
                let masks: [Vec<bool>; 8] = [
                    vec![true; len],
                    vec![false; len],
                    (0..len).map(|i| (1..4).contains(&i)).collect(),
                    (0..len).map(|i| i % 5 != 2).collect(),
                    (0..len).map(|i| i % 7 == 2).collect(),
                    (0..len).map(|i| i < 70 || i % 2 == 0).collect(),
                    (0..len).map(|i| array.is_valid(i)).collect(),
                    (0..len).map(|i| array.is_null(i)).collect(),
                ];
                for keep in masks {
                    let indices: Vec<_> = (0..len).filter(|&i| keep[i]).collect();
                    let sel = selection(keep);
                    let output = compact_array(&input, &sel).unwrap();
                    assert_eq!(output.len(), indices.len());
                    let result = output.as_any().downcast_ref::<Float64Array>().unwrap();
                    for (j, i) in indices.into_iter().enumerate() {
                        assert_eq!(result.value(j).to_bits(), array.value(i).to_bits());
                        assert_eq!(result.is_null(j), array.is_null(i));
                    }
                    if sel.is_all() {
                        assert!(Arc::ptr_eq(&input, &output));
                    } else if let Some(run) = sel.iter_runs().next() {
                        if run.len() == sel.selected_count() {
                            assert_eq!(result.values().as_ptr(), array.values()[run].as_ptr());
                        } else if result.null_count() == 0 {
                            assert!(result.nulls().is_none());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn compact_i32_matches_scalar_across_words() {
        let array = Int32Array::from_iter_values((-100i32..100).map(|i| i.wrapping_mul(9731)));
        let array = array.slice(7, 171);
        let selected = |i: usize| i % 5 != 2;
        let sel = selection((0..array.len()).map(selected).collect());
        let output = compact_array(&(Arc::new(array.clone()) as ArrayRef), &sel).unwrap();
        let expected: Vec<_> = (0..array.len())
            .filter(|&i| selected(i))
            .map(|i| array.value(i))
            .collect();
        let result = output.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(result.values().as_ref(), expected);
    }

    #[test]
    fn compact_views_matches_scalar_across_sparse_and_dense_words() {
        let source = StringViewArray::from_iter((0..195).map(|i| match i % 7 {
            0 => None,
            1 => Some(format!("inline-{i}")),
            _ => Some(format!("long Unicode view with data 🦀 — {i}")),
        }));
        let array = source.slice(5, 177);
        let keep = |i: usize| {
            if i < 64 {
                i.is_multiple_of(13)
            } else {
                !i.is_multiple_of(7)
            }
        };
        let sel = selection((0..array.len()).map(keep).collect());
        let output = compact_array(&(Arc::new(array.clone()) as ArrayRef), &sel).unwrap();
        let result = output.as_any().downcast_ref::<StringViewArray>().unwrap();
        let expected: Vec<_> = array
            .iter()
            .enumerate()
            .filter(|&(i, _)| keep(i))
            .map(|(_, v)| v)
            .collect();
        let expected_views: Vec<_> = (0..array.len())
            .filter(|&i| keep(i))
            .map(|i| array.views()[i])
            .collect();
        assert_eq!(result.iter().collect::<Vec<_>>(), expected);
        assert_eq!(result.views().as_ref(), expected_views);
        assert!(Arc::ptr_eq(result.data_buffers(), array.data_buffers()));
    }

    #[test]
    fn compact_dictionary_keeps_dictionary_values() {
        let values: ArrayRef = Arc::new(StringArray::from(vec!["one", "two", "three"]));
        let keys = Int32Array::from(vec![Some(2), Some(1), None, Some(0), Some(1), Some(2)]);
        let dict = DictionaryArray::try_new(keys, Arc::clone(&values)).unwrap();
        let input: ArrayRef = Arc::new(dict.slice(1, 5));
        let output =
            compact_array(&input, &selection(vec![true, true, false, true, false])).unwrap();
        let result = output
            .as_any()
            .downcast_ref::<DictionaryArray<Int32Type>>()
            .unwrap();
        assert!(Arc::ptr_eq(result.values(), &values));
        assert_eq!(
            result.keys().iter().collect::<Vec<_>>(),
            [Some(1), None, Some(1)]
        );
    }

    #[test]
    fn compact_views_preserves_views_and_buffer_order() {
        let mut b = StringViewBuilder::new();
        let first = "日本語 for the first block";
        let second = "Unicode 🦀 in the second block";
        let a = b.append_block(Buffer::from(first.as_bytes()));
        let c = b.append_block(Buffer::from(second.as_bytes()));
        b.append_value("outside slice");
        b.try_append_view(a, 0, first.len() as u32).unwrap();
        b.append_value("skip");
        b.append_null();
        b.append_value("🦀");
        b.append_value("skip");
        b.try_append_view(c, 0, second.len() as u32).unwrap();
        b.append_value("");
        let array = b.finish().slice(1, 7);
        let indices = [0, 2, 3, 5, 6];
        let sel = selection((0..7).map(|i| indices.contains(&i)).collect());
        let output = compact_array(&(Arc::new(array.clone()) as ArrayRef), &sel).unwrap();
        let result = output.as_any().downcast_ref::<StringViewArray>().unwrap();
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            [Some(first), None, Some("🦀"), Some(second), Some("")]
        );
        assert_eq!(result.views().as_ref(), indices.map(|i| array.views()[i]));
        assert!(array.data_buffers().len() >= 2);
        assert!(Arc::ptr_eq(result.data_buffers(), array.data_buffers()));

        let binary = array.to_binary_view();
        let output = compact_array(&(Arc::new(binary.clone()) as ArrayRef), &sel).unwrap();
        let result = output
            .as_any()
            .downcast_ref::<GenericByteViewArray<BinaryViewType>>()
            .unwrap();
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            indices.map(|i| binary.is_valid(i).then(|| binary.value(i)))
        );
        assert!(Arc::ptr_eq(result.data_buffers(), binary.data_buffers()));
    }

    #[test]
    fn compact_offsets_copies_nonempty_null_slots() {
        let array = StringArray::new(
            OffsetBuffer::new(ScalarBuffer::from(vec![0, 1, 4, 7, 7, 8, 12, 13])),
            Buffer::from("a鶴xyz!🦀z".as_bytes()),
            Some(NullBuffer::from(vec![
                true, true, false, true, true, true, true,
            ])),
        )
        .slice(1, 6);
        let sel = selection(vec![true, true, true, false, true, false]);
        let output = compact_array(&(Arc::new(array.clone()) as ArrayRef), &sel).unwrap();
        let result = output.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            [Some("鶴"), None, Some(""), Some("🦀")]
        );
        assert_eq!(result.value_data(), "鶴xyz🦀".as_bytes());
        assert_eq!(result.value_offsets(), [0, 3, 6, 6, 10]);

        let binary = BinaryArray::from_iter([
            Some(b"outside".as_slice()),
            Some(&[0xff]),
            Some(b"skip"),
            None,
            Some(&[0x80]),
        ])
        .slice(1, 4);
        let output = compact_array(
            &(Arc::new(binary) as ArrayRef),
            &selection(vec![true, false, true, true]),
        )
        .unwrap();
        let result = output.as_any().downcast_ref::<BinaryArray>().unwrap();
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            [Some([0xff].as_slice()), None, Some([0x80].as_slice())]
        );
    }
}
