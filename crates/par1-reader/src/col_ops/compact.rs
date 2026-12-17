//! Compact decoded columns and validity bitmaps into selected-row order over
//! [`par1_ir::IrColumn`] and [`par1_ir::IrData`].

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::BitChunks;
use par1_ir::buffer::{AllocId, IrBuf, RawBuf};
use par1_ir::column::Scalar;
use par1_ir::schema::{IrField, IrType as D};
use par1_ir::values::{MAX_VIEW_BUF_INDEX, MAX_VIEW_OFFSET, checked_view_buf_index};
use par1_ir::{BitBuilder, BitSlice, IrColumn, IrData, Validity};
use par1_kernel::bitpack::low_bits;
use par1_kernel::validity::compact_copy_width;

use super::gather::{
    GatherOffset, build_aligned_raw, build_dict_column, build_list_column, build_view_column,
    container_child_field, gather_byte_runs, gather_child, gather_list_view_runs,
    gather_validity_runs, list_ranges, view_parts,
};
use super::retention::ViewRetentionPolicy;
use super::views::{ViewBufPlan, rewrite_view_buffers};
use crate::selection::{MaskSlice, SelectionView, WindowSelection};

/// Maximum uniquely-owned buffer capacity compacted in-place when `< 25%` of
/// entries survive; larger sparse allocations copy into a tight buffer.
const INPLACE_SHRINK_BYTES: usize = 512 * 1024;

#[cold]
#[inline(never)]
fn invalid_layout() -> ParquetError {
    ParquetError::general("column layout does not match compaction")
}

#[inline]
fn with_mask_chunks<R>(mask: MaskSlice<'_>, f: impl FnOnce(&BitChunks<'_>) -> R) -> R {
    #[cfg(target_endian = "little")]
    {
        let chunks = mask.bit_chunks();
        f(&chunks)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let bitmap = mask.to_le_bitmap();
        let chunks = BitChunks::new(bitmap.mask().bytes(), 0, bitmap.len());
        f(&chunks)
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
            let compacted = compact_fixed_raw(raw, width, align_log2, offset, len, mask)?;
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
            let (offs, vals) = leaf.into_parts();
            let validity = compact_opt_validity(validity, mask)?;
            compact_bytes(false, offs.as_slice(), vals.as_bytes(), mask, validity)
        }
        Err(IrData::LargeBinary(leaf)) => {
            let (offs, vals) = leaf.into_parts();
            let validity = compact_opt_validity(validity, mask)?;
            compact_bytes(false, offs.as_slice(), vals.as_bytes(), mask, validity)
        }
        Err(IrData::Utf8(leaf)) => {
            let (offs, vals) = leaf.into_parts();
            let validity = compact_opt_validity(validity, mask)?;
            compact_bytes(true, offs.as_slice(), vals.as_bytes(), mask, validity)
        }
        Err(IrData::LargeUtf8(leaf)) => {
            let (offs, vals) = leaf.into_parts();
            let validity = compact_opt_validity(validity, mask)?;
            compact_bytes(true, offs.as_slice(), vals.as_bytes(), mask, validity)
        }
        Err(IrData::BinaryView(leaf)) => {
            let (views, buffers, offset, len) = leaf.into_parts();
            let raw = compact_fixed_raw(views.into_raw(), 16, 4, offset, len, mask)?;
            let views = raw.try_into_typed::<u128>()?;
            let validity = compact_opt_validity(validity, mask)?;
            // SAFETY: selected view descriptors are verbatim subsets of `leaf`.
            unsafe { build_view_column(false, views, buffers, 0, out_len, validity) }
        }
        Err(IrData::Utf8View(leaf)) => {
            let (views, buffers, offset, len) = leaf.into_parts();
            let raw = compact_fixed_raw(views.into_raw(), 16, 4, offset, len, mask)?;
            let views = raw.try_into_typed::<u128>()?;
            let validity = compact_opt_validity(validity, mask)?;
            // SAFETY: selected view descriptors are verbatim subsets of `leaf`.
            unsafe { build_view_column(true, views, buffers, 0, out_len, validity) }
        }
        Err(IrData::Dict(leaf)) => {
            let key = leaf.key_type();
            let (width, align_log2) = (key.byte_width(), key.align_log2());
            let (keys, values, offset, len) = leaf.into_parts();
            let raw = compact_fixed_raw(keys.into_raw(), width, align_log2, offset, len, mask)?;
            let validity = compact_opt_validity(validity, mask)?;
            // SAFETY: selected non-null keys are a subset of the validated `Dictionary`.
            unsafe { build_dict_column(key, raw, values, 0, out_len, validity) }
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
                    compact_list(ty, offsets.as_slice(), *child, mask, out_len, validity)
                }
                (_, IrData::LargeList { offsets, child }) => {
                    compact_list(ty, offsets.as_slice(), *child, mask, out_len, validity)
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
    offsets: &[O],
    child: IrColumn,
    mask: MaskSlice<'_>,
    out_len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    compact_list_runs(ty, offsets, child, mask.iter_runs(), out_len, validity)
}

fn compact_list_runs<O: GatherOffset>(
    ty: &D,
    offsets: &[O],
    child: IrColumn,
    runs: impl Iterator<Item = Range<usize>>,
    out_len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let child_field = container_child_field(ty)?;
    let plan = list_ranges(offsets, child.len(), out_len, runs)?;
    let compacted_child =
        compact_child_runs(child, &child_field, &plan.child_runs, plan.child_len)?;
    // SAFETY: `list_ranges` outputs rebased monotonic offsets bounded by `plan.child_len`.
    unsafe { build_list_column(ty, plan.offsets, compacted_child, out_len, validity) }
}

fn validate_runs(runs: &[Range<usize>], len: usize, out_len: usize) -> Result<bool> {
    let mut prev_end = 0usize;
    let mut monotonic = true;
    let mut sum = 0usize;
    for r in runs {
        if r.end < r.start || r.end > len {
            return Err(invalid_layout());
        }
        if r.start < prev_end {
            monotonic = false;
        }
        prev_end = r.end;
        sum = sum
            .checked_add(r.end - r.start)
            .ok_or_else(invalid_layout)?;
    }
    if sum != out_len {
        return Err(invalid_layout());
    }
    Ok(monotonic)
}

fn try_compact_runs_inplace_unit<U: Scalar>(
    raw: RawBuf,
    width: usize,
    offset: usize,
    len: usize,
    runs: &[Range<usize>],
    out_len: usize,
) -> std::result::Result<RawBuf, RawBuf> {
    let keep_alloc =
        raw.allocation_size() <= INPLACE_SHRINK_BYTES || out_len.saturating_mul(4) >= len;
    if !keep_alloc {
        return Err(raw);
    }
    let mut vec = raw.try_into_vec::<U>()?;
    let unit = size_of::<U>();
    debug_assert!(width.is_multiple_of(unit));
    let lanes = width / unit;
    let base = vec.as_mut_ptr();
    let mut dst = 0usize;
    for r in runs {
        let count = r.end - r.start;
        if count != 0 {
            let src = offset + r.start;
            debug_assert!(dst <= src);
            if dst != src {
                // SAFETY: `vec` is uniquely owned, `validate_runs` verified `r.end <= len`
                // and monotonic non-overlapping order (so `dst <= src`), and `ptr::copy`
                // handles overlapping intra-buffer ranges.
                unsafe {
                    std::ptr::copy(base.add(src * lanes), base.add(dst * lanes), count * lanes);
                }
            }
            dst += count;
        }
    }
    vec.truncate(out_len * lanes);
    Ok(RawBuf::from_vec(vec))
}

fn compact_runs_raw(
    raw: RawBuf,
    width: u32,
    align_log2: u8,
    offset: usize,
    len: usize,
    runs: &[Range<usize>],
    out_len: usize,
) -> Result<RawBuf> {
    let monotonic = validate_runs(runs, len, out_len)?;
    let w = width as usize;
    if w == 0 || out_len == 0 {
        return Ok(RawBuf::empty());
    }
    let raw = if monotonic {
        let attempt = match align_log2 {
            0 => try_compact_runs_inplace_unit::<u8>(raw, w, offset, len, runs, out_len),
            1 => try_compact_runs_inplace_unit::<u16>(raw, w, offset, len, runs, out_len),
            2 => try_compact_runs_inplace_unit::<u32>(raw, w, offset, len, runs, out_len),
            3 => try_compact_runs_inplace_unit::<u64>(raw, w, offset, len, runs, out_len),
            4 => try_compact_runs_inplace_unit::<u128>(raw, w, offset, len, runs, out_len),
            _ => return Err(invalid_layout()),
        };
        match attempt {
            Ok(in_place) => return Ok(in_place),
            Err(shared) => shared,
        }
    } else {
        raw
    };
    let out_bytes = out_len.checked_mul(w).ok_or_else(invalid_layout)?;
    let src_base = raw.as_bytes()[offset * w..(offset + len) * w].as_ptr();
    // SAFETY: `validate_runs` verified every run fits within `0..len` and sums to `out_len`.
    unsafe {
        build_aligned_raw(out_bytes, align_log2, |mut dst| {
            for r in runs {
                let bytes = (r.end - r.start) * w;
                if bytes != 0 {
                    std::ptr::copy_nonoverlapping(src_base.add(r.start * w), dst, bytes);
                    dst = dst.add(bytes);
                }
            }
            Ok(())
        })
    }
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
            let compacted = compact_runs_raw(raw, width, align_log2, offset, len, runs, out_len)?;
            let validity =
                gather_validity_runs(validity.as_ref().map(Validity::mask), runs, out_len)?;
            Ok(IrColumn::from_fixed(ty, compacted, 0, out_len, validity)?)
        }
        Err(IrData::Null) if matches!(ty, D::Null) => {
            validate_runs(runs, len, out_len)?;
            Ok(IrColumn::from_null(out_len))
        }
        Err(IrData::BinaryView(leaf)) if matches!(ty, D::BinaryView) => {
            let (views, buffers, offset, len) = leaf.into_parts();
            let raw = compact_runs_raw(views.into_raw(), 16, 4, offset, len, runs, out_len)?;
            let views = raw.try_into_typed::<u128>()?;
            let validity =
                gather_validity_runs(validity.as_ref().map(Validity::mask), runs, out_len)?;
            // SAFETY: selected view descriptors are verbatim subsets of `leaf`.
            unsafe { build_view_column(false, views, buffers, 0, out_len, validity) }
        }
        Err(IrData::Utf8View(leaf)) if matches!(ty, D::Utf8View) => {
            let (views, buffers, offset, len) = leaf.into_parts();
            let raw = compact_runs_raw(views.into_raw(), 16, 4, offset, len, runs, out_len)?;
            let views = raw.try_into_typed::<u128>()?;
            let validity =
                gather_validity_runs(validity.as_ref().map(Validity::mask), runs, out_len)?;
            // SAFETY: selected view descriptors are verbatim subsets of `leaf`.
            unsafe { build_view_column(true, views, buffers, 0, out_len, validity) }
        }
        Err(IrData::Dict(leaf)) if matches!(ty, D::Dict { key, .. } if *key == leaf.key_type()) => {
            let key = leaf.key_type();
            let (width, align_log2) = (key.byte_width(), key.align_log2());
            let (keys, values, offset, len) = leaf.into_parts();
            let raw = compact_runs_raw(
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
            // SAFETY: selected non-null keys are a subset of the validated `Dictionary`.
            unsafe { build_dict_column(key, raw, values, 0, out_len, validity) }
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
                offsets.as_slice(),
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
                offsets.as_slice(),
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
    // SAFETY: every retained `(offset, size)` pair is verbatim from the validated column.
    unsafe {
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
}

fn compact_bytes<O: GatherOffset>(
    is_utf8: bool,
    src_offsets: &[O],
    src_values: &[u8],
    mask: MaskSlice<'_>,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    // SAFETY: every copied run starts and ends on original validated offsets.
    unsafe {
        gather_byte_runs(
            is_utf8,
            src_offsets,
            src_values,
            mask.selected(),
            || mask.iter_runs(),
            validity,
        )
    }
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

fn try_compact_inplace_unit<U: Scalar>(
    raw: RawBuf,
    width: usize,
    offset: usize,
    len: usize,
    mask: MaskSlice<'_>,
) -> std::result::Result<RawBuf, RawBuf> {
    let selected = mask.selected();
    let keep_alloc =
        raw.allocation_size() <= INPLACE_SHRINK_BYTES || selected.saturating_mul(4) >= len;
    if !keep_alloc {
        return Err(raw);
    }
    let mut vec = raw.try_into_vec::<U>()?;
    let unit = size_of::<U>();
    debug_assert!(width.is_multiple_of(unit));
    // SAFETY: `vec` is uniquely owned and covers `(offset + len) * width` bytes.
    unsafe { compact_inplace_bytes(vec.as_mut_ptr().cast::<u8>(), width, offset, mask) };
    vec.truncate(selected * (width / unit));
    Ok(RawBuf::from_vec(vec))
}

fn compact_fixed_raw(
    raw: RawBuf,
    width: u32,
    align_log2: u8,
    offset: usize,
    len: usize,
    mask: MaskSlice<'_>,
) -> Result<RawBuf> {
    let w = width as usize;
    if w == 0 {
        return Ok(RawBuf::empty());
    }
    let raw = match align_log2 {
        0 => try_compact_inplace_unit::<u8>(raw, w, offset, len, mask),
        1 => try_compact_inplace_unit::<u16>(raw, w, offset, len, mask),
        2 => try_compact_inplace_unit::<u32>(raw, w, offset, len, mask),
        3 => try_compact_inplace_unit::<u64>(raw, w, offset, len, mask),
        4 => try_compact_inplace_unit::<u128>(raw, w, offset, len, mask),
        _ => return Err(invalid_layout()),
    };
    let raw = match raw {
        Ok(in_place) => return Ok(in_place),
        Err(shared) => shared,
    };
    let out_len = mask.selected();
    let out_bytes = out_len.checked_mul(w).ok_or_else(invalid_layout)?;
    let src = &raw.as_bytes()[offset * w..(offset + len) * w];
    // SAFETY: `copy_selected_fixed` initializes all `out_len * w` bytes.
    unsafe {
        build_aligned_raw(out_bytes, align_log2, |dst| {
            let aligned = matches!(w, 1 | 2 | 4 | 8 | 16)
                && src.as_ptr().align_offset(w) == 0
                && dst.align_offset(w) == 0;
            copy_selected_fixed(src, w, aligned, len, mask, dst, out_len);
            Ok(())
        })
    }
}

/// Copies selected `U`-sized lanes from `src` to `dst` in ascending bit order.
///
/// # Safety
///
/// `src` and `dst` may point into disjoint buffers or into the same uniquely
/// owned raw allocation (with no overlapping references) provided every write
/// address stays at or before its corresponding read address (`dst + out * w <=
/// src + idx * w`), and both cover all addressed lanes.
#[inline]
unsafe fn copy_scattered_unaligned<U: Copy>(src: *const u8, chunks: &BitChunks<'_>, dst: *mut u8) {
    let w = size_of::<U>();
    let mut out = 0usize;
    let mut base = 0usize;
    for mut bits in chunks.iter_padded() {
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            // SAFETY: caller guarantees readable `src`, writable `dst`, and non-clobbering order.
            unsafe {
                let v = src.add((base + tz) * w).cast::<U>().read_unaligned();
                dst.add(out * w).cast::<U>().write_unaligned(v);
            }
            out += 1;
        }
        base += 64;
    }
}

/// # Safety
///
/// `width` must be one of `1, 2, 4, 8, 16, 32`, and `src`/`dst` must satisfy
/// [`copy_scattered_unaligned`].
#[inline]
unsafe fn dispatch_scattered(width: usize, src: *const u8, chunks: &BitChunks<'_>, dst: *mut u8) {
    // SAFETY: forwarded from caller.
    unsafe {
        match width {
            1 => copy_scattered_unaligned::<u8>(src, chunks, dst),
            2 => copy_scattered_unaligned::<u16>(src, chunks, dst),
            4 => copy_scattered_unaligned::<u32>(src, chunks, dst),
            8 => copy_scattered_unaligned::<u64>(src, chunks, dst),
            16 => copy_scattered_unaligned::<u128>(src, chunks, dst),
            32 => copy_scattered_unaligned::<[u128; 2]>(src, chunks, dst),
            _ => unreachable!(),
        }
    }
}

#[inline]
unsafe fn compact_inplace_runs(ptr: *mut u8, width: usize, start: usize, mask: MaskSlice<'_>) {
    let mut dst = 0usize;
    for run in mask.iter_runs() {
        let src = start + run.start;
        let count = run.len();
        if dst != src && count != 0 {
            // SAFETY: `dst < src` within the uniquely owned allocation.
            unsafe { std::ptr::copy(ptr.add(src * width), ptr.add(dst * width), count * width) };
        }
        dst += count;
    }
}

unsafe fn compact_inplace_bytes(ptr: *mut u8, width: usize, start: usize, mask: MaskSlice<'_>) {
    if mask.avg_run_len() < 8.0 && matches!(width, 1 | 2 | 4 | 8 | 16 | 32) {
        with_mask_chunks(mask, |chunks| {
            // SAFETY: both pointers derive from raw `ptr`, owned bounds cover
            // `start + mask.len()` slots, and `out <= start + idx`.
            unsafe { dispatch_scattered(width, ptr.add(start * width).cast_const(), chunks, ptr) };
        });
    } else {
        // SAFETY: caller guarantees owned bounds cover `start + mask.len()` slots.
        unsafe { compact_inplace_runs(ptr, width, start, mask) };
    }
}

unsafe fn copy_selected_fixed(
    src: &[u8],
    width: usize,
    aligned: bool,
    len: usize,
    mask: MaskSlice<'_>,
    mut dst: *mut u8,
    writable: usize,
) {
    if mask.avg_run_len() >= 8.0 || !matches!(width, 1 | 2 | 4 | 8 | 16 | 32) {
        for run in mask.iter_runs() {
            let bytes = run.len() * width;
            // SAFETY: `src` and `dst` are disjoint and cover all selected runs.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(run.start * width), dst, bytes);
                dst = dst.add(bytes);
            }
        }
        return;
    }
    with_mask_chunks(mask, |chunks| {
        // SAFETY: `src` and `dst` are disjoint with `writable >= selected` elements.
        unsafe {
            if aligned {
                let written = compact_copy_width(width, src.as_ptr(), len, chunks, writable, dst);
                debug_assert_eq!(written, writable);
            } else {
                dispatch_scattered(width, src.as_ptr(), chunks, dst);
            }
        }
    });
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
    if validity.len() != sel.len() {
        return Err(invalid_layout());
    }
    let keep = match sel.as_view() {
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
    let Some((is_utf8, views, buffers)) = view_parts(col.data()).filter(|(_, _, b)| !b.is_empty())
    else {
        return Ok(col);
    };
    let plan = {
        let mut is_new_buf = Vec::with_capacity(buffers.len());
        let mut new_buf_bytes = 0usize;
        for b in buffers {
            let key = (b.alloc_id(), b.offset(), b.len());
            let is_new = !seen_view_bufs.contains(&key);
            is_new_buf.push(is_new);
            if is_new {
                new_buf_bytes = new_buf_bytes.saturating_add(b.len());
            }
        }
        if new_buf_bytes == 0 {
            None
        } else {
            let valid = col.mask();
            let mut buf_used = vec![false; buffers.len()];
            let mut total_live_bytes = 0usize;
            let mut new_live_bytes = 0usize;
            let mut any_stale_null_long = false;
            for (i, &v) in views.iter().enumerate() {
                let v_len = v as u32 as usize;
                if valid.is_some_and(|m| !m.is_valid(i)) {
                    any_stale_null_long |= v_len > 12;
                    continue;
                }
                if v_len > 12 {
                    total_live_bytes = total_live_bytes.saturating_add(v_len);
                    let old_idx = (v >> 64) as u32 as usize;
                    buf_used[old_idx] = true;
                    if is_new_buf[old_idx] {
                        new_live_bytes = new_live_bytes.saturating_add(v_len);
                    }
                }
            }
            let should_compact = total_live_bytes == 0
                || new_live_bytes == 0
                || (new_buf_bytes >= min_buf_bytes
                    && !ViewRetentionPolicy::COLUMN_COMPACT
                        .min_live
                        .meets(new_live_bytes, new_buf_bytes));
            should_compact.then_some((
                is_new_buf,
                buf_used,
                total_live_bytes,
                new_live_bytes,
                any_stale_null_long,
            ))
        }
    };
    let Some((is_new_buf, buf_used, total_live_bytes, new_live_bytes, any_stale_null_long)) = plan
    else {
        return Ok(col);
    };
    let (data, _, _, validity) = col.into_parts();
    let (views, buffers, offset, len) = match data {
        IrData::BinaryView(leaf) => leaf.into_parts(),
        IrData::Utf8View(leaf) => leaf.into_parts(),
        _ => unreachable!("checked byte-view above"),
    };
    if total_live_bytes == 0 && !any_stale_null_long {
        // SAFETY: no active descriptor exceeds 12 inline bytes.
        return unsafe { build_view_column(is_utf8, views, Box::new([]), offset, len, validity) };
    }
    let mut plans = vec![ViewBufPlan::Drop; buffers.len()];
    let mut new_buffers: Vec<RawBuf> = Vec::new();
    for (i, buf) in buffers.iter().enumerate() {
        if !buf_used[i] {
            continue;
        }
        if !is_new_buf[i] {
            let idx = checked_view_buf_index(new_buffers.len()).ok_or_else(invalid_layout)?;
            new_buffers.push(buf.clone());
            plans[i] = ViewBufPlan::Keep(idx);
        } else {
            plans[i] = ViewBufPlan::Pack;
        }
    }
    let mut new_views = views.as_slice()[offset..offset + len].to_vec();
    let valid = validity.as_ref().map(Validity::mask);
    let mut first_pack = true;
    rewrite_view_buffers(
        &mut new_views,
        valid,
        &buffers,
        &plans,
        &mut new_buffers,
        MAX_VIEW_OFFSET,
        MAX_VIEW_BUF_INDEX,
        RawBuf::as_bytes,
        || {
            let mut buf = Vec::new();
            if std::mem::take(&mut first_pack) {
                buf.reserve(new_live_bytes.min(MAX_VIEW_OFFSET));
            }
            Ok(buf)
        },
        RawBuf::from_vec,
        invalid_layout,
    )?;
    // SAFETY: every non-null long view points at verbatim bytes copied from `buffers`,
    // inline views are unchanged, and null slots are set to valid empty view `0`.
    unsafe {
        build_view_column(
            is_utf8,
            IrBuf::from_vec(new_views),
            new_buffers.into_boxed_slice(),
            0,
            len,
            validity,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        // SAFETY: test constructs valid inline UTF-8 views and outline views into `backing`.
        unsafe {
            build_view_column(true, IrBuf::from_vec(words), buffers, 0, len, validity).unwrap()
        }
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
        // SAFETY: monotonic non-negative offsets matching `entry.len() == 8`.
        let offsets =
            unsafe { Offsets::new_unchecked(IrBuf::from_vec(vec![0i32, 2, 4, 6, 8]), 0, 4) };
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
        // SAFETY: monotonic offsets matching `leaf.len() == 6`.
        let inner_offs =
            unsafe { Offsets::new_unchecked(IrBuf::from_vec(vec![0i32, 2, 4, 6]), 0, 3) };
        let inner = IrColumn::from_list(inner_offs, leaf, None).unwrap();
        let outer_ty = D::List(Box::new(IrField::new("inner", inner_ty, false)));
        // SAFETY: monotonic offsets matching `inner.len() == 3`.
        let outer_offs =
            unsafe { Offsets::new_unchecked(IrBuf::from_vec(vec![0i32, 1, 2, 3]), 0, 3) };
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
