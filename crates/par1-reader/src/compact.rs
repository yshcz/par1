//! Compact decoded columns and validity buffers to the selected rows.

#[cfg(test)]
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::BitChunks;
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

    fn selection(keep: Vec<bool>) -> WindowSelection {
        let mut bits = BitBufferBuilder::new(keep.len());
        bits.append_slice(&keep);
        WindowSelection::from_mask(bits.finish_bitmap().mask())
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
    fn ir_offsets_preserve_bytes_in_selected_null_slots() {
        let input = IrColumn::new(
            C::Binary {
                offsets: Offsets::I32(Values::Owned(vec![0, 1, 4, 7, 7, 8, 12, 13])),
                values: Values::Owned("a鶴xyz!🦀z".as_bytes().to_vec()),
            },
            1,
            6,
            Some(ir_validity(&[true, false, true, true, true, true])),
        )
        .unwrap();
        let output = compact_column(
            input,
            &D::Utf8,
            &selection(vec![true, true, true, false, true, false]),
        )
        .unwrap();
        let C::Binary {
            offsets: Offsets::I32(offsets),
            values,
        } = output.data()
        else {
            panic!("expected native UTF-8 layout")
        };
        assert_eq!(offsets.as_slice().unwrap(), [0, 3, 6, 6, 10]);
        assert_eq!(values.bytes(), "鶴xyz🦀".as_bytes());
        let validity = output.nulls().unwrap().mask();
        assert!(
            (0..4)
                .map(|i| validity.is_valid(i))
                .eq([true, false, true, true])
        );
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
}
