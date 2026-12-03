//! Compact decoded columns and validity buffers to the selected rows.

#[cfg(test)]
use std::sync::Arc;

#[cfg(test)]
use arrow_array::types::*;
#[cfg(test)]
use arrow_array::{
    Array, ArrayRef, DictionaryArray, GenericByteArray, GenericByteViewArray, NullArray,
    PrimitiveArray, StructArray, downcast_dictionary_array, make_array, new_empty_array,
};
use arrow_buffer::bit_chunk_iterator::BitChunks;
#[cfg(test)]
use arrow_buffer::{
    ArrowNativeType, BooleanBufferBuilder, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer,
};
#[cfg(test)]
use arrow_data::transform::MutableArrayData;
#[cfg(test)]
use arrow_schema::{DataType, IntervalUnit, TimeUnit};
use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData as C, Offsets, Scalar, Values};
use par1_ir::schema::DataType as D;
use par1_ir::{IrColumn, IrNulls, Offset};
use par1_kernel::bitpack::low_bits;
use par1_kernel::validity::compact_copy_into;

use crate::gather::{Span, gather};
use crate::selection::{MaskSlice, WindowSelection};

fn invalid_layout() -> ParquetError {
    ParquetError::General("column layout does not match compaction".into())
}

fn single_run(sel: &WindowSelection) -> Option<std::ops::Range<usize>> {
    let mut runs = sel.iter_runs();
    let first = runs.next()?;
    runs.next().is_none().then_some(first)
}

/// Moves a decoded column into selected-row order, retaining its backing
/// allocations when all rows or a single contiguous run are selected.
pub(crate) fn compact_column(column: IrColumn, ty: &D, sel: &WindowSelection) -> Result<IrColumn> {
    if column.len() != sel.len() {
        return Err(invalid_layout());
    }
    if sel.is_all() {
        return Ok(column);
    }
    if sel.is_empty() {
        return Ok(IrColumn::new_empty(ty)?);
    }
    if let Some(run) = single_run(sel) {
        return Ok(column.slice(run.start, run.len())?);
    }

    let (data, offset, len, nulls) = column.into_parts();
    let end = offset + len;
    macro_rules! compact {
        ($kind:ident, $values:expr) => {
            C::$kind(compact_lanes($values, offset..end, sel)?)
        };
    }
    let data = match data {
        C::Null => C::Null,
        C::Boolean(values) => {
            let bits = par1_ir::bit::BitChunks::new(values.bytes(), offset, len);
            C::Boolean(Values::Owned(
                pack_selected_bits(bits.iter_padded(), sel)?.into_vec(),
            ))
        }
        C::Int8(v) => compact!(Int8, &v),
        C::Int16(v) => compact!(Int16, &v),
        C::Int32(v) => compact!(Int32, &v),
        C::Int64(v) => compact!(Int64, &v),
        C::UInt8(v) => compact!(UInt8, &v),
        C::UInt16(v) => compact!(UInt16, &v),
        C::UInt32(v) => compact!(UInt32, &v),
        C::UInt64(v) => compact!(UInt64, &v),
        C::Float16(v) => compact!(Float16, &v),
        C::Float32(v) => compact!(Float32, &v),
        C::Float64(v) => compact!(Float64, &v),
        C::Decimal128(v) => compact!(Decimal128, &v),
        C::Decimal256(v) => compact!(Decimal256, &v),
        C::YearMonth(v) => compact!(YearMonth, &v),
        C::DayTime(v) => compact!(DayTime, &v),
        C::MonthDayNano(v) => compact!(MonthDayNano, &v),
        C::FixedSizeBinary { width, values } => {
            let count = sel
                .selected_count()
                .checked_mul(width)
                .ok_or_else(invalid_layout)?;
            let mut out = Vec::new();
            reserve_compact(&mut out, count)?;
            for run in sel.iter_runs() {
                let start = (offset + run.start)
                    .checked_mul(width)
                    .ok_or_else(invalid_layout)?;
                let end = (offset + run.end)
                    .checked_mul(width)
                    .ok_or_else(invalid_layout)?;
                out.extend_from_slice(values.bytes().get(start..end).ok_or_else(invalid_layout)?);
            }
            C::FixedSizeBinary {
                width,
                values: Values::Owned(out),
            }
        }
        C::Binary { offsets, values } => match offsets {
            Offsets::I32(offsets) => {
                let (offsets, values) = compact_ir_bytes(&offsets, &values, offset, sel)?;
                C::Binary {
                    offsets: Offsets::I32(offsets),
                    values,
                }
            }
            Offsets::I64(offsets) => {
                let (offsets, values) = compact_ir_bytes(&offsets, &values, offset, sel)?;
                C::Binary {
                    offsets: Offsets::I64(offsets),
                    values,
                }
            }
        },
        C::View { views, buffers } => C::View {
            views: compact_lanes(&views, offset..end, sel)?,
            buffers,
        },
        C::Struct(children) => {
            let D::Struct(fields) = ty else {
                return Err(invalid_layout());
            };
            if children.len() != fields.len() {
                return Err(invalid_layout());
            }
            let children = children
                .into_iter()
                .zip(fields)
                .map(|(child, field)| {
                    compact_column(child.slice(offset, len)?, field.data_type(), sel)
                })
                .collect::<Result<_>>()?;
            C::Struct(children)
        }
        C::Dictionary { keys, values } => {
            let D::Dictionary(key, _) = ty else {
                return Err(invalid_layout());
            };
            let keys = compact_column(keys.slice(offset, len)?, key, sel)?;
            // The consumed column transfers its dictionary handle unchanged.
            C::Dictionary {
                keys: Box::new(keys),
                values,
            }
        }
        data => {
            let column = IrColumn::new(data, offset, len, nulls)?.into_shared();
            let spans: Vec<_> = sel
                .iter_runs()
                .map(|run| Span {
                    source: Some((&column, run.start)),
                    len: run.len(),
                })
                .collect();
            return gather(ty, true, &spans);
        }
    };
    let nulls = nulls
        .map(|n| compact_ir_nulls(n, sel))
        .transpose()?
        .flatten();
    Ok(IrColumn::new(data, 0, sel.selected_count(), nulls)?)
}

/// Compacts a borrowed column without requiring any deep buffer clones.
pub(crate) fn compact_shared_column(
    column: &IrColumn,
    ty: &D,
    sel: &WindowSelection,
) -> Result<IrColumn> {
    if column.len() != sel.len() {
        return Err(invalid_layout());
    }
    if sel.is_empty() {
        return Ok(IrColumn::new_empty(ty)?);
    }
    compact_column(column.clone_shared()?, ty, sel)
}

fn reserve_compact<T>(out: &mut Vec<T>, len: usize) -> Result<()> {
    out.try_reserve_exact(len).map_err(|error| {
        ParquetError::General(format!("cannot allocate compacted values: {error}"))
    })
}

fn compact_lanes<T: Scalar>(
    values: &Values<T>,
    window: std::ops::Range<usize>,
    sel: &WindowSelection,
) -> Result<Values<T>> {
    let mut out = Vec::new();
    reserve_compact(&mut out, sel.selected_count())?;
    #[cfg(target_endian = "little")]
    let mask = sel.as_mask_slice().expect("scattered selection");
    #[cfg(target_endian = "little")]
    let chunks = mask.bit_chunks();
    #[cfg(not(target_endian = "little"))]
    let bitmap = sel.to_mask();
    #[cfg(not(target_endian = "little"))]
    let chunks = par1_ir::bit::BitChunks::new(bitmap.mask().bytes(), 0, bitmap.len());
    compact_copy_into(
        values.as_slice()?.get(window).ok_or_else(invalid_layout)?,
        &chunks,
        &mut out,
    );
    Ok(Values::Owned(out))
}

type CompactedBytes<O> = (Values<O>, Values<u8>);

fn compact_ir_bytes<O: Offset + Scalar>(
    offsets: &Values<O>,
    values: &Values<u8>,
    offset: usize,
    sel: &WindowSelection,
) -> Result<CompactedBytes<O>>
where
    usize: TryFrom<O>,
{
    let offsets = offsets.as_slice()?;
    let values = values.bytes();
    let read = |index| {
        offsets
            .get(index)
            .copied()
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(invalid_layout)
    };
    let mut total = 0usize;
    for run in sel.iter_runs() {
        let start = read(offset + run.start)?;
        let end = read(offset + run.end)?;
        let bytes = values.get(start..end).ok_or_else(invalid_layout)?;
        total = total.checked_add(bytes.len()).ok_or_else(invalid_layout)?;
    }
    O::try_from_usize(total)?;
    let mut rebased = Vec::new();
    let mut out = Vec::new();
    reserve_compact(
        &mut rebased,
        sel.selected_count()
            .checked_add(1)
            .ok_or_else(invalid_layout)?,
    )?;
    reserve_compact(&mut out, total)?;
    rebased.push(O::ZERO);
    for run in sel.iter_runs() {
        let start = read(offset + run.start)?;
        let end = read(offset + run.end)?;
        let base = out.len();
        out.extend_from_slice(&values[start..end]);
        let mut previous = start;
        for i in offset + run.start + 1..=offset + run.end {
            let next = read(i)?;
            if !(previous..=end).contains(&next) {
                return Err(invalid_layout());
            }
            rebased.push(O::usize_as(base + (next - start)));
            previous = next;
        }
    }
    Ok((Values::Owned(rebased), Values::Owned(out)))
}

/// Compacts validity independently of the value window. Drops an all-valid
/// result and keeps a single selected run in the original allocation.
pub(crate) fn compact_ir_nulls(nulls: IrNulls, sel: &WindowSelection) -> Result<Option<IrNulls>> {
    if nulls.len() != sel.len() {
        return Err(invalid_layout());
    }
    if sel.is_empty() || nulls.mask().known_valid_count() == Some(nulls.len()) {
        return Ok(None);
    }
    if sel.is_all() {
        return Ok((nulls.null_count() != 0).then_some(nulls));
    }
    if let Some(run) = single_run(sel) {
        let nulls = nulls.slice(run.start, run.len())?;
        return Ok((nulls.null_count() != 0).then_some(nulls));
    }
    let mask = nulls.mask();
    let chunks = par1_ir::bit::BitChunks::new(mask.bytes(), mask.offset(), mask.len());
    let builder = pack_selected_bits(chunks.iter_padded(), sel)?;
    let (bits, len) = builder.finish();
    let null_count = len - par1_ir::bit::count_set_bits(&bits, 0, len);
    if null_count == 0 {
        return Ok(None);
    }
    Ok(Some(IrNulls::new(
        Values::Owned(bits),
        0,
        len,
        Some(null_count),
    )?))
}

fn pack_selected_bits(
    words: impl Iterator<Item = u64>,
    sel: &WindowSelection,
) -> Result<BitBufferBuilder> {
    let mut builder = BitBufferBuilder::try_with_capacity(sel.selected_count())?;
    let keep = sel.as_mask_slice().expect("scattered selection");
    for_each_selected_word(&keep, words, |word, width| builder.append_word(word, width));
    Ok(builder)
}

/// Compacts `array` (length `sel.len()`) down to the `sel.selected_count()`
/// rows marked selected in `sel`, preserving original value bit patterns
/// (including float `-0.0` sign bits) and nested `Struct` parent/child null
/// buffers.
///
/// Zero-copy when `sel` selects every row or a single contiguous run.
#[cfg(test)]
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
        DataType::Dictionary(_, _) => downcast_dictionary_array! {
            array => compact_dict(array, sel),
            _ => unreachable!("matched a dictionary type"),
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

#[cfg(test)]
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

#[cfg(test)]
fn compact_primitive_values<T: ArrowPrimitiveType>(
    array: &PrimitiveArray<T>,
    sel: &WindowSelection,
) -> PrimitiveArray<T> {
    let values = compact_values(array.values(), sel);
    let nulls = array.nulls().and_then(|n| compact_null_buffer(n, sel));
    PrimitiveArray::<T>::new(values, nulls).with_data_type(array.data_type().clone())
}

#[cfg(test)]
fn compact_values<T: ArrowNativeType>(values: &[T], sel: &WindowSelection) -> ScalarBuffer<T> {
    let mut out = Vec::with_capacity(sel.selected_count());
    #[cfg(target_endian = "little")]
    let mask = sel.as_mask_slice().expect("partial selection");
    #[cfg(target_endian = "little")]
    let chunks = mask.bit_chunks();
    #[cfg(not(target_endian = "little"))]
    let mask = sel.to_boolean_buffer();
    #[cfg(not(target_endian = "little"))]
    let chunks = par1_ir::bit::BitChunks::new(mask.values(), mask.offset(), mask.len());
    compact_copy_into(values, &chunks, &mut out);
    ScalarBuffer::from(out)
}

#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
fn compact_dict<K: ArrowDictionaryKeyType>(
    dict: &DictionaryArray<K>,
    sel: &WindowSelection,
) -> Result<ArrayRef> {
    let keys = compact_primitive_values(dict.keys(), sel);
    let out = DictionaryArray::<K>::try_new(keys, Arc::clone(dict.values()))
        .map_err(|e| ParquetError::General(format!("Cannot compact DictionaryArray: {e}")))?;
    Ok(Arc::new(out))
}

/// Compacts a [`NullBuffer`] (length `sel.len()`) to the `sel.selected_count()`
/// selected positions of `sel`. Returns `None` if all compacted entries are
/// valid.
#[cfg(test)]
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
    emit: impl FnMut(u64, usize),
) {
    debug_assert_eq!(
        mask.len(),
        validity.chunk_len() * 64 + validity.remainder_len()
    );
    for_each_selected_word(mask, validity.iter_padded(), emit);
}

fn for_each_selected_word(
    mask: &MaskSlice<'_>,
    words: impl Iterator<Item = u64>,
    mut emit: impl FnMut(u64, usize),
) {
    for (row, valid) in (0..mask.len()).step_by(64).zip(words) {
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

    fn ir_validity(bits: &[bool]) -> IrNulls {
        let mut builder = BitBufferBuilder::new(bits.len());
        builder.append_slice(bits);
        IrNulls::from_valid_bits(builder.finish_bitmap())
    }

    fn ir_i32(values: Vec<i32>) -> IrColumn {
        let len = values.len();
        IrColumn::new(C::Int32(Values::Owned(values)), 0, len, None).unwrap()
    }

    #[test]
    fn ir_compact_boolean_and_struct_keep_separate_validity() {
        use par1_ir::schema::Field;

        let bits: Vec<_> = (0..141).map(|i| i % 3 == 1).collect();
        let mut builder = BitBufferBuilder::new(bits.len());
        builder.append_slice(&bits);
        let child_nulls: Vec<_> = (0..137).map(|i| i % 5 != 2).collect();
        let child = IrColumn::new(
            C::Boolean(Values::Owned(builder.into_vec())),
            4,
            133,
            Some(ir_validity(&child_nulls).slice(3, 133).unwrap()),
        )
        .unwrap();
        let parent_nulls: Vec<_> = (0..140).map(|i| i % 7 != 3).collect();
        let source = IrColumn::new(
            C::Struct(vec![child]),
            2,
            130,
            Some(ir_validity(&parent_nulls).slice(9, 130).unwrap()),
        )
        .unwrap();
        let ty = D::Struct(vec![Field::new("flag", D::Boolean, true)]);
        let pick = selection((0..130).map(|i| i % 4 != 1).collect());
        let out = compact_column(source, &ty, &pick).unwrap();
        let C::Struct(children) = out.data() else {
            panic!("expected struct")
        };
        let C::Boolean(values) = children[0].data() else {
            panic!("expected Boolean")
        };
        let parent_valid = out.nulls().unwrap().mask();
        let child_valid = children[0].nulls().unwrap().mask();
        for (output, input) in pick.selected_indices().enumerate() {
            assert_eq!(
                par1_ir::bit::get_bit(values.bytes(), output),
                bits[6 + input]
            );
            assert_eq!(parent_valid.is_valid(output), parent_nulls[9 + input]);
            assert_eq!(child_valid.is_valid(output), child_nulls[5 + input]);
        }
    }

    #[test]
    fn ir_compact_list_views_and_fixed_size_lists_follow_child_windows() {
        use par1_ir::schema::Field;

        let pick = selection(vec![true, false, true]);
        let field = Box::new(Field::new("item", D::Int32, true));
        let fixed = IrColumn::new(
            C::FixedSizeList {
                size: 2,
                child: Box::new(ir_i32((0..8).collect())),
            },
            1,
            3,
            None,
        )
        .unwrap();
        let fixed = compact_column(fixed, &D::FixedSizeList(field.clone(), 2), &pick).unwrap();
        let C::FixedSizeList { child, .. } = fixed.data() else {
            panic!("expected fixed-size list")
        };
        let C::Int32(values) = child.data() else {
            panic!("expected Int32")
        };
        assert_eq!(values.as_slice().unwrap(), &[2, 3, 6, 7]);

        let views = IrColumn::new(
            C::List {
                offsets: Offsets::I32(Values::Owned(vec![0, 3, 0, 2])),
                sizes: Some(Offsets::I32(Values::Owned(vec![1, 2, 1, 3]))),
                child: Box::new(ir_i32((0..5).collect())),
            },
            1,
            3,
            None,
        )
        .unwrap();
        let views = compact_column(views, &D::ListView(field), &pick).unwrap();
        let C::List {
            offsets,
            sizes,
            child,
        } = views.data()
        else {
            panic!("expected list view")
        };
        assert_eq!(offsets.get(1).unwrap(), Some(2));
        assert_eq!(sizes.as_ref().unwrap().get(1).unwrap(), Some(3));
        let C::Int32(values) = child.data() else {
            panic!("expected Int32")
        };
        assert_eq!(values.as_slice().unwrap(), &[3, 4, 2, 3, 4]);
    }

    #[test]
    fn ir_compact_map_rebases_a_sliced_parent_and_keeps_nulls() {
        use par1_ir::schema::Field;

        let entries_ty = D::Struct(vec![
            Field::new("key", D::Int32, false),
            Field::new("value", D::Int32, true),
        ]);
        let ty = D::Map(Box::new(Field::new("entries", entries_ty, false)), false);
        let entries = IrColumn::new(
            C::Struct(vec![ir_i32((0..7).collect()), ir_i32((10..17).collect())]),
            1,
            6,
            None,
        )
        .unwrap();
        let map = IrColumn::new(
            C::List {
                offsets: Offsets::I32(Values::Owned(vec![0, 1, 3, 4, 6])),
                sizes: None,
                child: Box::new(entries),
            },
            1,
            3,
            Some(ir_validity(&[true, true, false])),
        )
        .unwrap();
        let out = compact_column(map, &ty, &selection(vec![true, false, true])).unwrap();
        out.validate_layout(&ty).unwrap();
        assert!(!out.nulls().unwrap().mask().is_valid(1));
        let C::List { offsets, child, .. } = out.data() else {
            panic!("expected map")
        };
        assert!(
            (0..3)
                .map(|i| offsets.get(i).unwrap().unwrap())
                .eq([0, 2, 4])
        );
        let C::Struct(entries) = child.data() else {
            panic!("expected entries")
        };
        let C::Int32(keys) = entries[0].data() else {
            panic!("expected keys")
        };
        assert_eq!(keys.as_slice().unwrap(), &[2, 3, 5, 6]);
    }

    #[test]
    fn ir_scalar_compaction_keeps_bits_and_independent_validity_offset() {
        let floats: Vec<_> = (0..160)
            .map(|i| {
                f32::from_bits(match i % 3 {
                    0 => 0x8000_0000,
                    1 => 0x7fc0_0000 | i,
                    _ => i,
                })
            })
            .collect();
        let mut bits = BitBufferBuilder::new(150);
        bits.append_slice(&(0..150).map(|i| i % 5 != 0).collect::<Vec<_>>());
        let nulls = IrNulls::from_valid_bits(bits.finish_bitmap().slice(11, 133).unwrap());
        let keep = selection((0..133).map(|i| i % 3 != 1).collect());
        let expected: Vec<_> = keep.selected_indices().collect();
        let source = IrColumn::new(
            C::Float32(Values::Owned(floats.clone())),
            7,
            133,
            Some(nulls),
        )
        .unwrap();
        let actual = compact_column(source, &D::Float32, &keep).unwrap();
        let C::Float32(values) = actual.data() else {
            panic!("not Float32")
        };
        assert!(
            values
                .as_slice()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .eq(expected.iter().map(|i| floats[i + 7].to_bits()))
        );
        let mask = actual.nulls().unwrap().mask();
        assert!(
            expected
                .iter()
                .enumerate()
                .all(|(out, i)| mask.is_valid(out) == ((i + 11) % 5 != 0))
        );
    }

    #[test]
    fn ir_compaction_moves_or_shares_single_runs() {
        let values = vec![7i64, 8, 9, 10, 11];
        let ptr = values.as_ptr();
        let source = IrColumn::new(C::Int64(Values::Owned(values)), 1, 4, None).unwrap();
        let all = compact_column(source, &D::Int64, &WindowSelection::All(4)).unwrap();
        let sel = selection(vec![false, true, true, false]);
        assert!(compact_shared_column(&all, &D::Int64, &sel).is_err());
        let run = compact_column(all, &D::Int64, &sel).unwrap();
        assert_eq!(run.offset(), 2);
        let C::Int64(values) = run.data() else {
            panic!("not Int64")
        };
        assert_eq!(values.as_slice().unwrap().as_ptr(), ptr);
        let run = run.into_shared();
        let smaller =
            compact_shared_column(&run, &D::Int64, &selection(vec![true, false])).unwrap();
        let C::Int64(Values::Shared(values)) = smaller.data() else {
            panic!("not shared Int64")
        };
        assert_eq!(values.bytes().as_ptr(), ptr.cast());
        let empty = compact_shared_column(&run, &D::Int64, &WindowSelection::None(2)).unwrap();
        assert!(empty.is_empty());
        empty.validate_layout(&D::Int64).unwrap();
        let owned = IrColumn::new_empty(&D::Int64).unwrap();
        assert!(
            compact_shared_column(&owned, &D::Int64, &WindowSelection::All(0))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn ir_fixed_binary_uses_selected_runs_and_drops_unselected_nulls() {
        let mut bits = BitBufferBuilder::new(8);
        bits.append_slice(&[true, false, true, true, false, true]);
        let nulls = IrNulls::from_valid_bits(bits.finish_bitmap().slice(2, 4).unwrap());
        let column = IrColumn::new(
            C::FixedSizeBinary {
                width: 2,
                values: Values::Owned(b"0123456789".to_vec()),
            },
            1,
            4,
            Some(nulls),
        )
        .unwrap();
        let actual = compact_column(
            column,
            &D::FixedSizeBinary(2),
            &selection(vec![true, true, false, true]),
        )
        .unwrap();
        let C::FixedSizeBinary { values, .. } = actual.data() else {
            panic!("not fixed binary")
        };
        assert_eq!(values.bytes(), b"234589");
        assert!(actual.nulls().is_none());
    }

    #[test]
    fn ir_bytes_rebase_multiple_runs_of_a_sliced_column() {
        for offsets in [
            Offsets::I32(Values::Owned(vec![0, 1, 3, 3, 6, 8, 9])),
            Offsets::I64(Values::Owned(vec![0, 1, 3, 3, 6, 8, 9])),
        ] {
            let large = matches!(offsets, Offsets::I64(_));
            let ty = if large { D::LargeBinary } else { D::Binary };
            let column = IrColumn::new(
                C::Binary {
                    offsets,
                    values: Values::Owned(b"abcdefghi".to_vec()),
                },
                1,
                5,
                None,
            )
            .unwrap();
            let selected = selection(vec![true, true, false, true, true]);
            let actual = compact_column(column, &ty, &selected).unwrap();
            let C::Binary { offsets, values } = actual.data() else {
                panic!("expected bytes")
            };
            assert_eq!(matches!(offsets, Offsets::I64(_)), large);
            assert_eq!(values.bytes(), b"bcghi");
            assert!(
                (0..5)
                    .map(|i| offsets.get(i).unwrap().unwrap())
                    .eq([0, 2, 2, 4, 5])
            );
        }
    }

    #[test]
    fn ir_view_compaction_keeps_owned_external_payload() {
        let buffer = b"fourteen bytes".to_vec();
        let ptr = buffer.as_ptr();
        let view = buffer.len() as u128 | (u128::from(u32::from_le_bytes(*b"four")) << 32);
        let column = IrColumn::new(
            C::View {
                views: Values::Owned(vec![0, view, 0, view]),
                buffers: vec![Values::Owned(buffer)],
            },
            1,
            3,
            None,
        )
        .unwrap();
        let actual =
            compact_column(column, &D::Utf8View, &selection(vec![true, false, true])).unwrap();
        let C::View { views, buffers } = actual.data() else {
            panic!("expected views")
        };
        assert_eq!(views.as_slice().unwrap(), &[view, view]);
        assert_eq!(buffers[0].bytes().as_ptr(), ptr);
    }

    #[test]
    fn ir_compact_nested_dictionary_retains_values_identity() {
        use par1_ir::schema::Field;

        let ty = D::Dictionary(Box::new(D::UInt8), Box::new(D::Int32));
        let values = Arc::new(
            IrColumn::new(C::Int32(Values::Owned(vec![15, 25])), 0, 2, None)
                .unwrap()
                .into_shared(),
        );
        let keys =
            IrColumn::new(C::UInt8(Values::Owned(vec![0, 1, 0, 1, 0, 1])), 0, 6, None).unwrap();
        let dictionary = IrColumn::new(
            C::Dictionary {
                keys: Box::new(keys),
                values: Arc::clone(&values),
            },
            1,
            5,
            Some(ir_validity(&[true, false, true, false, true])),
        )
        .unwrap();
        let fields = vec![Field::new("dict", ty, true)];
        let record = IrColumn::new(C::Struct(vec![dictionary]), 1, 4, None).unwrap();
        let child = Box::new(record);
        let lists = IrColumn::new(
            C::List {
                offsets: Offsets::I32(Values::Owned(vec![0, 0, 1, 2, 4])),
                sizes: None,
                child,
            },
            1,
            3,
            None,
        )
        .unwrap();
        let ty = D::List(Box::new(Field::new("item", D::Struct(fields), false)));
        let actual = compact_column(lists, &ty, &selection(vec![true, false, true])).unwrap();
        actual.validate_layout(&ty).unwrap();
        let C::List { offsets, child, .. } = actual.data() else {
            panic!("expected list")
        };
        assert!(
            (0..3)
                .map(|i| offsets.get(i).unwrap().unwrap())
                .eq([0, 1, 3])
        );
        let C::Struct(children) = child.data() else {
            panic!("expected struct")
        };
        let C::Dictionary {
            keys,
            values: actual,
        } = children[0].data()
        else {
            panic!("expected dictionary")
        };
        assert!(Arc::ptr_eq(actual, &values));
        assert!(children[0].nulls().is_none());
        let validity = keys.nulls().unwrap().mask();
        assert!(
            (0..3)
                .map(|i| validity.is_valid(i))
                .eq([false, false, true])
        );
        let C::UInt8(keys) = keys.data() else {
            panic!("expected keys")
        };
        assert_eq!(keys.as_slice().unwrap(), &[0, 0, 1]);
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
