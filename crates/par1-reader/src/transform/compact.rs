//! Compact decoded columns and validity bitmaps into selected-row order over
//! [`par1_ir::IrColumn`] and [`par1_ir::IrData`].

use std::ops::Range;

use par1_format::errors::Result;
use par1_ir::bit::BitChunks;
use par1_ir::buffer::{AllocId, RawBuf};
use par1_ir::schema::{IrField, IrType as D};
use par1_ir::values::{ByteMode, ByteViews};
use par1_ir::{BitBuilder, BitSlice, IrColumn, IrData, Offsets, Validity};
use par1_kernel::bitpack::low_bits;

use super::common::{GatherOffset, invalid_layout, validate_runs, view_parts, with_mask_chunks};
use super::compact_fixed::{INPLACE_SHRINK_BYTES, compact_fixed, compact_runs};
use super::gather::{
    build_dict_column, container_child_field, gather_child, gather_list_view_runs,
    gather_validity_runs, list_ranges,
};
use super::retention::ViewRetentionPolicy;
use crate::selection::{MaskSlice, SelectionView, WindowSelection};

#[inline]
fn compact_views_masked<M: ByteMode>(
    leaf: ByteViews<M>,
    mask: MaskSlice<'_>,
) -> Result<ByteViews<M>> {
    if mask.len() != leaf.len() {
        return Err(invalid_layout());
    }
    let out_len = mask.selected();
    Ok(with_mask_chunks(mask, |chunks| {
        if mask.avg_run_len() >= 8.0 {
            leaf.compact_by_mask_runs(chunks, out_len, INPLACE_SHRINK_BYTES)
        } else {
            leaf.compact_by_mask(chunks, out_len, INPLACE_SHRINK_BYTES)
        }
    })?)
}

/// Drops unreferenced buffers from a `BinaryView` or `Utf8View` column and
/// copies out-of-line bytes from sparse (`< 25%` live) backing buffers of at
/// least `min_buf_bytes` that are not already shared by earlier joined windows.
pub(crate) fn compact_sparse_view_column(
    col: IrColumn,
    seen_view_bufs: &[(AllocId, usize, usize)],
    min_buf_bytes: usize,
    defer_selected: bool,
) -> Result<IrColumn> {
    if defer_selected {
        return Ok(col);
    }
    let Some((_, views, buffers)) = view_parts(col.data()).filter(|(_, _, b)| !b.is_empty()) else {
        return Ok(col);
    };
    let mut keep_buf = Vec::with_capacity(buffers.len());
    let mut new_buf_bytes = 0usize;
    for b in buffers {
        let key = (b.alloc_id(), b.offset(), b.len());
        let seen = seen_view_bufs.contains(&key);
        keep_buf.push(seen);
        if !seen {
            new_buf_bytes = new_buf_bytes.saturating_add(b.len());
        }
    }
    if new_buf_bytes == 0 {
        return Ok(col);
    }
    let valid = col.mask();
    let mut total_live_bytes = 0usize;
    let mut new_live_bytes = 0usize;
    for (i, &v) in views.iter().enumerate() {
        let v_len = v as u32 as usize;
        if valid.is_some_and(|m| !m.is_valid(i)) || v_len <= 12 {
            continue;
        }
        total_live_bytes = total_live_bytes.saturating_add(v_len);
        let old_idx = (v >> 64) as u32 as usize;
        if !keep_buf[old_idx] {
            new_live_bytes = new_live_bytes.saturating_add(v_len);
        }
    }
    let should_compact = total_live_bytes == 0
        || new_live_bytes == 0
        || (new_buf_bytes >= min_buf_bytes
            && !ViewRetentionPolicy::COLUMN_COMPACT
                .min_live
                .meets(new_live_bytes, new_buf_bytes));
    if !should_compact {
        return Ok(col);
    }
    let (data, _, _, validity) = col.into_parts();
    let valid = validity.as_ref().map(Validity::mask);
    match data {
        IrData::BinaryView(leaf) => {
            let leaf = leaf.compact_buffers(valid, &keep_buf)?;
            Ok(IrColumn::from_binary_view(leaf, validity)?)
        }
        IrData::Utf8View(leaf) => {
            let leaf = leaf.compact_buffers(valid, &keep_buf)?;
            Ok(IrColumn::from_utf8_view(leaf, validity)?)
        }
        _ => unreachable!("checked byte-view above"),
    }
}

fn single_run(mask: MaskSlice<'_>) -> Option<std::ops::Range<usize>> {
    let bounds = mask.selected_bounds()?;
    (bounds.end - bounds.start == mask.selected()).then_some(bounds)
}

/// Moves a decoded column into selected-row order, keeping backing allocations
/// via O(1) slicing when all rows or a single contiguous run are selected and
/// compacting uniquely-owned fixed buffers in place when dense enough.
pub(crate) fn compact_column(column: IrColumn, ty: &D, sel: &WindowSelection) -> Result<IrColumn> {
    compact_column_view(column, ty, sel.as_view())
}

/// Variant of [`compact_column`] accepting a borrowed [`SelectionView`] so
/// callers holding a [`MaskSlice`] avoid materializing a [`WindowSelection`].
pub(crate) fn compact_column_view(
    column: IrColumn,
    ty: &D,
    sel: SelectionView<'_>,
) -> Result<IrColumn> {
    if column.len() != sel.len() {
        return Err(invalid_layout());
    }
    let mask = match sel {
        SelectionView::All(_) => return Ok(column),
        SelectionView::Empty(_) => return Ok(IrColumn::empty_for_type(ty)?),
        SelectionView::Mask(mask) => mask,
    };
    if let Some(run) = single_run(mask) {
        return Ok(column.into_slice(run.start, run.len())?);
    }
    compact_column_masked(column, ty, mask)
}

fn compact_column_masked(column: IrColumn, ty: &D, mask: MaskSlice<'_>) -> Result<IrColumn> {
    let out_len = mask.selected();
    let (data, offset, len, validity) = column.into_parts();
    match data.into_fixed_raw() {
        Ok((raw, width, align_log2)) => {
            let compacted = compact_fixed(raw, width, align_log2, offset, len, mask)?;
            let validity = compact_opt_validity(validity, mask)?;
            Ok(IrColumn::from_fixed(ty, compacted, 0, out_len, validity)?)
        }
        Err(IrData::Null) => Ok(IrColumn::from_null(out_len)),
        Err(IrData::Boolean { values: bits, .. }) => {
            let chunks = BitChunks::new(bits.as_slice(), offset, len);
            let out_bits = pack_selected_bits(chunks.iter_padded(), mask)?;
            let validity = compact_opt_validity(validity, mask)?;
            Ok(IrColumn::from_bool(
                RawBuf::from_vec(out_bits),
                0,
                out_len,
                validity,
            )?)
        }
        Err(IrData::Binary(leaf)) => {
            let validity = compact_opt_validity(validity, mask)?;
            let leaf = leaf.gather_runs(mask.iter_runs(), out_len)?;
            Ok(IrColumn::from_binary(leaf, validity)?)
        }
        Err(IrData::LargeBinary(leaf)) => {
            let validity = compact_opt_validity(validity, mask)?;
            let leaf = leaf.gather_runs(mask.iter_runs(), out_len)?;
            Ok(IrColumn::from_large_binary(leaf, validity)?)
        }
        Err(IrData::Utf8(leaf)) => {
            let validity = compact_opt_validity(validity, mask)?;
            let leaf = leaf.gather_runs(mask.iter_runs(), out_len)?;
            Ok(IrColumn::from_utf8(leaf, validity)?)
        }
        Err(IrData::LargeUtf8(leaf)) => {
            let validity = compact_opt_validity(validity, mask)?;
            let leaf = leaf.gather_runs(mask.iter_runs(), out_len)?;
            Ok(IrColumn::from_large_utf8(leaf, validity)?)
        }
        Err(IrData::BinaryView(leaf)) => {
            let validity = compact_opt_validity(validity, mask)?;
            let leaf = compact_views_masked(leaf, mask)?;
            Ok(IrColumn::from_binary_view(leaf, validity)?)
        }
        Err(IrData::Utf8View(leaf)) => {
            let validity = compact_opt_validity(validity, mask)?;
            let leaf = compact_views_masked(leaf, mask)?;
            Ok(IrColumn::from_utf8_view(leaf, validity)?)
        }
        Err(IrData::Dict(leaf)) => {
            let key = leaf.key_type();
            let (width, align_log2) = (key.byte_width(), key.align_log2());
            let (keys, values, offset, len) = leaf.into_parts();
            let raw = compact_fixed(keys.into_raw(), width, align_log2, offset, len, mask)?;
            let validity = compact_opt_validity(validity, mask)?;
            build_dict_column(key, raw, values, 0, out_len, validity)
        }
        Err(container) => {
            let validity = compact_opt_validity(validity, mask)?;
            match (ty, container) {
                (
                    D::Struct(fields),
                    IrData::Struct {
                        fields: children, ..
                    },
                ) if fields.len() == children.len() => {
                    let children = fields
                        .iter()
                        .zip(children)
                        .map(|(f, child)| {
                            let windowed = if offset == 0 && child.len() == len {
                                child
                            } else {
                                child.into_slice(offset, len)?
                            };
                            compact_column_masked(windowed, f.data_type(), mask)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(IrColumn::from_struct(children, 0, out_len, validity)?)
                }
                (_, IrData::List { offsets, child }) => {
                    compact_list(ty, &offsets, *child, mask, out_len, validity)
                }
                (_, IrData::LargeList { offsets, child }) => {
                    compact_list(ty, &offsets, *child, mask, out_len, validity)
                }
                (_, IrData::ListView { ranges, child }) => compact_list_view(
                    ty,
                    ranges.offsets_slice(),
                    ranges.sizes_slice(),
                    *child,
                    mask,
                    out_len,
                    validity,
                ),
                (_, IrData::LargeListView { ranges, child }) => compact_list_view(
                    ty,
                    ranges.offsets_slice(),
                    ranges.sizes_slice(),
                    *child,
                    mask,
                    out_len,
                    validity,
                ),
                (
                    D::FixedSizeList(field, size),
                    IrData::FixedSizeList {
                        size: col_size,
                        child,
                        ..
                    },
                ) if col_size == *size => {
                    let s = *size as usize;
                    let base = offset * s;
                    let child = if s == 0 {
                        IrColumn::empty_for_type(field.data_type())?
                    } else {
                        let runs: Vec<_> = mask
                            .iter_runs()
                            .map(|r| base + r.start * s..base + r.end * s)
                            .collect();
                        compact_child_runs(*child, field, &runs, out_len * s)?
                    };
                    Ok(IrColumn::from_fixed_list(
                        *size, child, 0, out_len, validity,
                    )?)
                }
                _ => Err(invalid_layout()),
            }
        }
    }
}

fn compact_list<O: GatherOffset>(
    ty: &D,
    offsets: &Offsets<O>,
    child: IrColumn,
    mask: MaskSlice<'_>,
    out_len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    compact_list_runs(ty, offsets, child, mask.iter_runs(), out_len, validity)
}

fn compact_list_runs<O: GatherOffset>(
    ty: &D,
    offsets: &Offsets<O>,
    child: IrColumn,
    runs: impl Iterator<Item = Range<usize>>,
    out_len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let child_field = container_child_field(ty)?;
    let plan = list_ranges(offsets, child.len(), out_len, runs)?;
    let compacted_child =
        compact_child_runs(child, &child_field, &plan.child_runs, plan.child_len)?;
    plan.into_list_column(ty, compacted_child, out_len, validity)
}

/// Compacts an owned child column across validated list/fixed-list `runs`,
/// reusing uniquely-owned fixed, byte-view, and dictionary-key buffers in place
/// recursively through `Struct`, `List`, `LargeList`, and `FixedSizeList` nodes.
fn compact_child_runs(
    child: IrColumn,
    field: &IrField,
    runs: &[Range<usize>],
    out_len: usize,
) -> Result<IrColumn> {
    let ty = field.data_type();
    if runs.is_empty() || out_len == 0 {
        return Ok(IrColumn::empty_for_type(ty)?);
    }
    if runs.len() == 1 {
        let r = &runs[0];
        return Ok(child.into_slice(r.start, r.len())?);
    }
    if matches!(
        child.data(),
        IrData::Boolean { .. }
            | IrData::Binary(_)
            | IrData::LargeBinary(_)
            | IrData::Utf8(_)
            | IrData::LargeUtf8(_)
            | IrData::ListView { .. }
            | IrData::LargeListView { .. }
    ) {
        return gather_child(&child, field, runs, out_len);
    }
    let (data, offset, len, validity) = child.into_parts();
    match data.into_fixed_raw() {
        Ok((raw, width, align_log2)) => {
            let compacted = compact_runs(raw, width, align_log2, offset, len, runs, out_len)?;
            let validity =
                gather_validity_runs(validity.as_ref().map(Validity::mask), runs, out_len)?;
            Ok(IrColumn::from_fixed(ty, compacted, 0, out_len, validity)?)
        }
        Err(IrData::Null) if matches!(ty, D::Null) => {
            validate_runs(runs, len, out_len)?;
            Ok(IrColumn::from_null(out_len))
        }
        Err(IrData::BinaryView(leaf))
            if ty.binary_layout() == Some(par1_ir::schema::BinaryLayout::BinaryView) =>
        {
            let validity =
                gather_validity_runs(validity.as_ref().map(Validity::mask), runs, out_len)?;
            let leaf = leaf.compact_runs(runs, out_len, INPLACE_SHRINK_BYTES)?;
            Ok(IrColumn::from_binary_view(leaf, validity)?)
        }
        Err(IrData::Utf8View(leaf)) if matches!(ty, D::Utf8View) => {
            let validity =
                gather_validity_runs(validity.as_ref().map(Validity::mask), runs, out_len)?;
            let leaf = leaf.compact_runs(runs, out_len, INPLACE_SHRINK_BYTES)?;
            Ok(IrColumn::from_utf8_view(leaf, validity)?)
        }
        Err(IrData::Dict(leaf)) if matches!(ty, D::Dict { key, .. } if *key == leaf.key_type()) => {
            let key = leaf.key_type();
            let (width, align_log2) = (key.byte_width(), key.align_log2());
            let (keys, values, offset, len) = leaf.into_parts();
            let raw = compact_runs(
                keys.into_raw(),
                width,
                align_log2,
                offset,
                len,
                runs,
                out_len,
            )?;
            let validity =
                gather_validity_runs(validity.as_ref().map(Validity::mask), runs, out_len)?;
            build_dict_column(key, raw, values, 0, out_len, validity)
        }
        Err(IrData::Struct {
            fields: children, ..
        }) => {
            let D::Struct(fields) = ty else {
                return Err(invalid_layout());
            };
            if fields.len() != children.len() {
                return Err(invalid_layout());
            }
            validate_runs(runs, len, out_len)?;
            let validity =
                gather_validity_runs(validity.as_ref().map(Validity::mask), runs, out_len)?;
            let children = fields
                .iter()
                .zip(children)
                .map(|(f, c)| {
                    let windowed = if offset == 0 && c.len() == len {
                        c
                    } else {
                        c.into_slice(offset, len)?
                    };
                    compact_child_runs(windowed, f, runs, out_len)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(IrColumn::from_struct(children, 0, out_len, validity)?)
        }
        Err(IrData::List { offsets, child }) if matches!(ty, D::List(_) | D::Map(_)) => {
            validate_runs(runs, len, out_len)?;
            let validity =
                gather_validity_runs(validity.as_ref().map(Validity::mask), runs, out_len)?;
            compact_list_runs(
                ty,
                &offsets,
                *child,
                runs.iter().cloned(),
                out_len,
                validity,
            )
        }
        Err(IrData::LargeList { offsets, child }) if matches!(ty, D::LargeList(_)) => {
            validate_runs(runs, len, out_len)?;
            let validity =
                gather_validity_runs(validity.as_ref().map(Validity::mask), runs, out_len)?;
            compact_list_runs(
                ty,
                &offsets,
                *child,
                runs.iter().cloned(),
                out_len,
                validity,
            )
        }
        Err(IrData::FixedSizeList {
            size: col_size,
            child,
            ..
        }) => {
            let D::FixedSizeList(inner_field, size) = ty else {
                return Err(invalid_layout());
            };
            if col_size != *size {
                return Err(invalid_layout());
            }
            validate_runs(runs, len, out_len)?;
            let validity =
                gather_validity_runs(validity.as_ref().map(Validity::mask), runs, out_len)?;
            let s = *size as usize;
            let base = offset * s;
            let child = if s == 0 {
                IrColumn::empty_for_type(inner_field.data_type())?
            } else {
                let scaled: Vec<_> = runs
                    .iter()
                    .map(|r| base + r.start * s..base + r.end * s)
                    .collect();
                compact_child_runs(*child, inner_field, &scaled, out_len * s)?
            };
            Ok(IrColumn::from_fixed_list(
                *size, child, 0, out_len, validity,
            )?)
        }
        _ => Err(invalid_layout()),
    }
}

fn compact_list_view<O: GatherOffset>(
    ty: &D,
    src_offsets: &[O],
    src_sizes: &[O],
    child: IrColumn,
    mask: MaskSlice<'_>,
    out_len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    gather_list_view_runs(
        ty,
        src_offsets,
        src_sizes,
        child,
        out_len,
        mask.iter_runs(),
        validity,
    )
}

/// Compacts a borrowed column without cloning payload bytes eagerly.
pub(crate) fn compact_shared_column(
    column: &IrColumn,
    ty: &D,
    sel: &WindowSelection,
) -> Result<IrColumn> {
    if column.len() != sel.len() {
        return Err(invalid_layout());
    }
    if sel.is_empty() {
        return Ok(IrColumn::empty_for_type(ty)?);
    }
    compact_column(column.clone(), ty, sel)
}

fn compact_opt_validity(
    validity: Option<Validity>,
    keep: MaskSlice<'_>,
) -> Result<Option<Validity>> {
    let Some(v) = validity else {
        return Ok(None);
    };
    if v.len() != keep.len() {
        return Err(invalid_layout());
    }
    compact_mask(v.mask(), keep)
}

fn compact_mask(mask: BitSlice<'_>, keep: MaskSlice<'_>) -> Result<Option<Validity>> {
    if keep.avg_run_len() >= 8.0 {
        let runs: Vec<_> = keep.iter_runs().collect();
        return gather_validity_runs(Some(mask), &runs, keep.selected());
    }
    let chunks = BitChunks::new(mask.bytes(), mask.offset(), mask.len());
    let mut builder = BitBuilder::try_with_capacity(keep.selected())?;
    for_each_selected_validity(&keep, &chunks, |word, width| {
        builder.append_word(word, width);
    });
    Ok(builder.finish_validity())
}

/// Compacts validity independently of the value window, dropping an all-valid
/// result and reusing the original allocation for a single contiguous run.
pub(crate) fn compact_validity(
    validity: Validity,
    sel: &WindowSelection,
) -> Result<Option<Validity>> {
    compact_validity_view(validity, sel.as_view())
}

/// Variant of [`compact_validity`] accepting a borrowed [`SelectionView`].
pub(crate) fn compact_validity_view(
    validity: Validity,
    sel: SelectionView<'_>,
) -> Result<Option<Validity>> {
    if validity.len() != sel.len() {
        return Err(invalid_layout());
    }
    let keep = match sel {
        SelectionView::Empty(_) => return Ok(None),
        SelectionView::All(_) => return Ok(validity.into_normalized()),
        SelectionView::Mask(mask) => mask,
    };
    if let Some(run) = single_run(keep) {
        return Ok(validity
            .into_slice_lazy(run.start, run.len())?
            .and_then(Validity::into_normalized));
    }
    compact_mask(validity.mask(), keep)
}

fn pack_selected_bits(words: impl Iterator<Item = u64>, keep: MaskSlice<'_>) -> Result<Vec<u8>> {
    let mut builder = BitBuilder::try_with_capacity(keep.selected())?;
    for_each_selected_word(&keep, words, |word, width| builder.append_word(word, width));
    Ok(builder.into_vec())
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
            let mut packed = low_bits(n);
            while rejected != 0 {
                let bit = rejected & rejected.wrapping_neg();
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
    use par1_ir::buffer::IrBuf;
    use par1_ir::offset::Offsets;

    fn inline_view(s: &str) -> u128 {
        assert!(s.len() <= 12);
        let mut bytes = [0u8; 16];
        bytes[..4].copy_from_slice(&(s.len() as u32).to_le_bytes());
        bytes[4..4 + s.len()].copy_from_slice(s.as_bytes());
        u128::from_le_bytes(bytes)
    }

    fn outline_view(buf_idx: u32, offset: u32, s: &str) -> u128 {
        assert!(s.len() > 12);
        let mut bytes = [0u8; 16];
        bytes[..4].copy_from_slice(&(s.len() as u32).to_le_bytes());
        bytes[4..8].copy_from_slice(&s.as_bytes()[..4]);
        bytes[8..12].copy_from_slice(&buf_idx.to_le_bytes());
        bytes[12..16].copy_from_slice(&offset.to_le_bytes());
        u128::from_le_bytes(bytes)
    }

    fn make_view_col(words: Vec<u128>, backing: RawBuf, valid: Option<&[bool]>) -> IrColumn {
        let len = words.len();
        let validity = valid.map(|bits| {
            let mut b = BitBuilder::new(bits.len());
            b.append_slice(bits);
            b.finish_validity().unwrap()
        });
        let buffers: Box<[RawBuf]> = if backing.is_empty() {
            Box::new([])
        } else {
            Box::new([backing])
        };
        let leaf =
            par1_ir::values::Utf8Views::try_new(IrBuf::from_vec(words), buffers, 0, len).unwrap();
        IrColumn::from_utf8_view(leaf, validity).unwrap()
    }

    #[test]
    fn compact_list_reuses_unique_nested_struct_and_view_buffers() {
        let long_str = "overture-nested-utf8-서울-example";
        let backing = RawBuf::from_vec(long_str.as_bytes().to_vec());
        let raw_words = vec![
            inline_view(""),
            inline_view("a"),
            outline_view(0, 0, long_str),
            inline_view("서울"),
            inline_view("drop0"),
            inline_view("drop1"),
            inline_view("keep0"),
            outline_view(0, 0, long_str),
        ];
        let raw_ints: Vec<i32> = (10..18).collect();
        let valid = [true, false, true, true, true, false, true, true];
        let views_col = make_view_col(raw_words.clone(), backing, Some(&valid));
        let ints_col = IrColumn::from_fixed(
            &D::Int32,
            RawBuf::from_vec(raw_ints.clone()),
            0,
            raw_ints.len(),
            None,
        )
        .unwrap();
        let orig_view_ptr = view_parts(views_col.data()).unwrap().1.as_ptr();
        let orig_int_ptr = ints_col
            .data()
            .as_fixed_raw()
            .unwrap()
            .0
            .as_bytes()
            .as_ptr();

        let entry_field = IrField::new(
            "item",
            D::Struct(
                vec![
                    IrField::new("s", D::Utf8View, true),
                    IrField::new("i", D::Int32, false),
                ]
                .into_boxed_slice(),
            ),
            false,
        );
        let list_ty = D::List(Box::new(entry_field));
        let entry = IrColumn::from_struct(vec![views_col, ints_col], 0, 8, None).unwrap();
        // 4 lists of lengths [2, 2, 2, 2]; keep rows {0, 1, 3}.
        let offsets = Offsets::try_new(IrBuf::from_vec(vec![0i32, 2, 4, 6, 8]), 0, 4).unwrap();
        let list_col = IrColumn::from_list(offsets, entry, None).unwrap();
        let words = [0b1011u64];
        let mask = MaskSlice::from_words(&words, 4);

        let compacted = compact_column_view(list_col, &list_ty, SelectionView::Mask(mask)).unwrap();
        let IrData::List { offsets, child } = compacted.data() else {
            panic!("expected List");
        };
        assert_eq!(offsets.as_slice(), &[0, 2, 4, 6]);
        let IrData::Struct { fields, .. } = child.data() else {
            panic!("expected Struct");
        };
        let got_views = view_parts(fields[0].data()).unwrap().1;
        let got_ints = fields[1].data().as_fixed_raw().unwrap().0.as_bytes();
        assert_eq!(got_views.as_ptr(), orig_view_ptr);
        assert_eq!(got_ints.as_ptr(), orig_int_ptr);
        assert_eq!(
            got_views,
            &[
                raw_words[0],
                raw_words[1],
                raw_words[2],
                raw_words[3],
                raw_words[6],
                raw_words[7],
            ]
        );
        let got_valid: Vec<bool> = (0..6)
            .map(|i| fields[0].mask().unwrap().is_valid(i))
            .collect();
        assert_eq!(got_valid, vec![true, false, true, true, true, true]);
        let want_ints: Vec<u8> = [10i32, 11, 12, 13, 16, 17]
            .into_iter()
            .flat_map(i32::to_ne_bytes)
            .collect();
        assert_eq!(got_ints, want_ints.as_slice());
    }

    #[test]
    fn compact_list_copies_when_shared_or_sparse_large_and_handles_nested_lists() {
        let raw_words: Vec<u128> = (0..6).map(|i| inline_view(&format!("v{i}"))).collect();
        let leaf = make_view_col(raw_words.clone(), RawBuf::empty(), None);
        let orig_ptr = view_parts(leaf.data()).unwrap().1.as_ptr();
        let inner_field = IrField::new("item", D::Utf8View, false);
        let inner_ty = D::List(Box::new(inner_field));
        let inner_offs = Offsets::try_new(IrBuf::from_vec(vec![0i32, 2, 4, 6]), 0, 3).unwrap();
        let inner = IrColumn::from_list(inner_offs, leaf, None).unwrap();
        let outer_ty = D::List(Box::new(IrField::new("inner", inner_ty, false)));
        let outer_offs = Offsets::try_new(IrBuf::from_vec(vec![0i32, 1, 2, 3]), 0, 3).unwrap();
        let outer = IrColumn::from_list(outer_offs, inner, None).unwrap();
        let cloned = outer.clone();

        let words = [0b101u64];
        let mask = MaskSlice::from_words(&words, 3);
        let compacted = compact_column_view(outer, &outer_ty, SelectionView::Mask(mask)).unwrap();
        let IrData::List { child: c_in, .. } = compacted.data() else {
            panic!("expected outer List");
        };
        let IrData::List { child: c_leaf, .. } = c_in.data() else {
            panic!("expected inner List");
        };
        let got = view_parts(c_leaf.data()).unwrap().1;
        assert_ne!(got.as_ptr(), orig_ptr);
        assert_eq!(
            got,
            &[raw_words[0], raw_words[1], raw_words[4], raw_words[5]]
        );

        // Original clone remains unmodified.
        let IrData::List { child: o_in, .. } = cloned.data() else {
            panic!("expected outer List");
        };
        let IrData::List { child: o_leaf, .. } = o_in.data() else {
            panic!("expected inner List");
        };
        assert_eq!(view_parts(o_leaf.data()).unwrap().1, raw_words.as_slice());

        // Sparse compaction of a > INPLACE_SHRINK_BYTES allocation shrinks to a fresh buffer.
        let big_len = (INPLACE_SHRINK_BYTES / size_of::<u128>()) + 64;
        let big_words: Vec<u128> = (0..big_len)
            .map(|i| inline_view(&(i % 9).to_string()))
            .collect();
        let big_leaf = make_view_col(big_words.clone(), RawBuf::empty(), None);
        let big_ptr = view_parts(big_leaf.data()).unwrap().1.as_ptr();
        let big_field = IrField::new("item", D::Utf8View, false);
        let shrunk =
            compact_child_runs(big_leaf, &big_field, &[1..3, big_len - 2..big_len], 4).unwrap();
        let shrunk_slice = view_parts(shrunk.data()).unwrap().1;
        assert_ne!(shrunk_slice.as_ptr(), big_ptr);
        assert_eq!(
            shrunk_slice,
            &[
                big_words[1],
                big_words[2],
                big_words[big_len - 2],
                big_words[big_len - 1]
            ]
        );
    }
}
