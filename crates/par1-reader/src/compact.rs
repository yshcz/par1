//! Compact decoded columns and validity buffers to the selected rows.

#[cfg(test)]
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{DayTime, Int256, IrData as C, MonthDayNano, Offsets, Scalar, Values};
use par1_ir::schema::IrType as D;
use par1_ir::{IrColumn, IrNulls, Offset};
use par1_kernel::bitpack::low_bits;
use par1_kernel::validity::compact_copy_width;

use crate::gather::{
    Span, gather, gather_child, list_ranges, reinterpret_values, share_view_backing,
    values_scalar_bytes,
};
use crate::selection::{MaskSlice, WindowSelection};

#[cold]
#[inline(never)]
fn invalid_layout() -> ParquetError {
    ParquetError::general("column layout does not match compaction")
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
        ($kind:ident, $u:ty, $values:expr) => {
            C::$kind(reinterpret_values(compact_lanes_unit::<$u>(
                reinterpret_values($values),
                offset..end,
                sel,
            )?))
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
        C::Int8(v) => compact!(Int8, u8, v),
        C::Int16(v) => compact!(Int16, u16, v),
        C::Int32(v) => compact!(Int32, u32, v),
        C::Int64(v) => compact!(Int64, u64, v),
        C::UInt8(v) => compact!(UInt8, u8, v),
        C::UInt16(v) => compact!(UInt16, u16, v),
        C::UInt32(v) => compact!(UInt32, u32, v),
        C::UInt64(v) => compact!(UInt64, u64, v),
        C::Float16(v) => compact!(Float16, u16, v),
        C::Float32(v) => compact!(Float32, u32, v),
        C::Float64(v) => compact!(Float64, u64, v),
        C::Decimal128(v) => compact!(Decimal128, u128, v),
        C::Decimal256(v) => compact!(Decimal256, Int256, v),
        C::YearMonth(v) => compact!(YearMonth, u32, v),
        C::DayTime(v) => compact!(DayTime, DayTime, v),
        C::MonthDayNano(v) => compact!(MonthDayNano, MonthDayNano, v),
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
            views: compact_lanes_unit::<u128>(views, offset..end, sel)?,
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
        C::List {
            offsets,
            sizes: None,
            child,
        } if matches!(ty, D::List(_) | D::LargeList(_) | D::Map(..)) => {
            let (D::List(field) | D::LargeList(field) | D::Map(field, _)) = ty else {
                unreachable!("ordinary list or map");
            };
            macro_rules! compact_list {
                ($variant:ident, $values:expr) => {{
                    let source = $values
                        .as_slice()?
                        .get(offset..=end)
                        .ok_or_else(invalid_layout)?;
                    let plan =
                        list_ranges(source, child.len(), sel.selected_count(), sel.iter_runs())?;
                    (
                        Offsets::$variant(Values::Owned(plan.offsets)),
                        plan.child_runs,
                        plan.child_len,
                    )
                }};
            }
            let (offsets, runs, child_len) = match (offsets, ty) {
                (Offsets::I32(v), D::List(_) | D::Map(..)) => compact_list!(I32, v),
                (Offsets::I64(v), D::LargeList(_)) => compact_list!(I64, v),
                _ => return Err(invalid_layout()),
            };
            C::List {
                offsets,
                sizes: None,
                child: Box::new(gather_child(*child, field, &runs, child_len)?),
            }
        }
        data => {
            let column = share_view_backing(IrColumn::new(data, offset, len, nulls)?)?;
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

#[cold]
#[inline(never)]
fn reserve_compact_err(error: std::collections::TryReserveError) -> ParquetError {
    ParquetError::general_fmt(format_args!("cannot allocate compacted values: {error}"))
}

#[inline]
fn reserve_compact<T>(out: &mut Vec<T>, len: usize) -> Result<()> {
    out.try_reserve_exact(len).map_err(reserve_compact_err)
}

/// Maximum owned buffer capacity compacted in-place when `< 25%` of entries
/// survive; larger overly-sparse buffers copy into a tight `Vec` to avoid
/// pinning dead memory in output batches.
const INPLACE_SHRINK_BYTES: usize = 512 * 1024;

#[inline]
unsafe fn compact_inplace_scattered_unit<U: Copy>(
    ptr: *mut u8,
    start: usize,
    chunks: &BitChunks<'_>,
) -> usize {
    let w = size_of::<U>();
    let mut dst = 0usize;
    let mut base = start;
    for mut bits in chunks.iter_padded() {
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            // SAFETY: `dst <= base + tz` and both indices lie within the owned allocation.
            unsafe {
                let v = ptr.add((base + tz) * w).cast::<U>().read_unaligned();
                ptr.add(dst * w).cast::<U>().write_unaligned(v);
            }
            dst += 1;
        }
        base += 64;
    }
    dst
}

#[inline]
unsafe fn compact_inplace_runs_unit<U: Copy>(
    ptr: *mut u8,
    start: usize,
    sel: &WindowSelection,
) -> usize {
    let w = size_of::<U>();
    let mut dst = 0usize;
    for run in sel.iter_runs() {
        let src_start = start + run.start;
        let rlen = run.end - run.start;
        if dst != src_start {
            // SAFETY: `sel.iter_runs()` is strictly increasing, so `dst <= src_start`.
            unsafe {
                if rlen == 1 {
                    let v = ptr.add(src_start * w).cast::<U>().read_unaligned();
                    ptr.add(dst * w).cast::<U>().write_unaligned(v);
                } else {
                    std::ptr::copy(ptr.add(src_start * w), ptr.add(dst * w), rlen * w);
                }
            }
        }
        dst += rlen;
    }
    dst
}

#[inline(never)]
unsafe fn compact_inplace_bytes(ptr: *mut u8, width: usize, start: usize, sel: &WindowSelection) {
    let dst = if sel.avg_run_len() < 8.0 {
        #[cfg(target_endian = "little")]
        let mask = sel.as_mask_slice().expect("scattered selection");
        #[cfg(target_endian = "little")]
        let chunks = mask.bit_chunks();
        #[cfg(not(target_endian = "little"))]
        let bitmap = sel.to_mask();
        #[cfg(not(target_endian = "little"))]
        let chunks = par1_ir::bit::BitChunks::new(bitmap.mask().bytes(), 0, bitmap.len());
        // SAFETY: caller validated window bounds inside the owned buffer.
        unsafe {
            match width {
                1 => compact_inplace_scattered_unit::<u8>(ptr, start, &chunks),
                2 => compact_inplace_scattered_unit::<u16>(ptr, start, &chunks),
                4 => compact_inplace_scattered_unit::<u32>(ptr, start, &chunks),
                8 => compact_inplace_scattered_unit::<u64>(ptr, start, &chunks),
                16 => compact_inplace_scattered_unit::<u128>(ptr, start, &chunks),
                32 => compact_inplace_scattered_unit::<[u128; 2]>(ptr, start, &chunks),
                _ => unreachable!("unsupported scalar width {width}"),
            }
        }
    } else {
        // SAFETY: caller validated window bounds inside the owned buffer.
        unsafe {
            match width {
                1 => compact_inplace_runs_unit::<u8>(ptr, start, sel),
                2 => compact_inplace_runs_unit::<u16>(ptr, start, sel),
                4 => compact_inplace_runs_unit::<u32>(ptr, start, sel),
                8 => compact_inplace_runs_unit::<u64>(ptr, start, sel),
                16 => compact_inplace_runs_unit::<u128>(ptr, start, sel),
                32 => compact_inplace_runs_unit::<[u128; 2]>(ptr, start, sel),
                _ => unreachable!("unsupported scalar width {width}"),
            }
        }
    };
    debug_assert_eq!(dst, sel.selected_count());
}

#[inline]
unsafe fn compact_copy_unaligned_unit<U: Copy>(
    src: *const u8,
    chunks: &BitChunks<'_>,
    dst: *mut u8,
) -> usize {
    let w = size_of::<U>();
    let mut out = 0usize;
    let mut base = 0usize;
    for mut bits in chunks.iter_padded() {
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            // SAFETY: caller verified `src` and `dst` bounds and non-overlap.
            unsafe {
                let v = src.add((base + tz) * w).cast::<U>().read_unaligned();
                dst.add(out * w).cast::<U>().write_unaligned(v);
            }
            out += 1;
        }
        base += 64;
    }
    out
}

#[inline(never)]
unsafe fn copy_selected_bytes(
    src_all: &[u8],
    width: usize,
    aligned_to_width: bool,
    window: std::ops::Range<usize>,
    sel: &WindowSelection,
    dst: *mut u8,
    writable: usize,
) -> Result<usize> {
    let start_b = window.start.checked_mul(width).ok_or_else(invalid_layout)?;
    let end_b = window.end.checked_mul(width).ok_or_else(invalid_layout)?;
    let src = src_all.get(start_b..end_b).ok_or_else(invalid_layout)?;
    let len = window.len();
    #[cfg(target_endian = "little")]
    let mask = sel.as_mask_slice().expect("scattered selection");
    #[cfg(target_endian = "little")]
    let chunks = mask.bit_chunks();
    #[cfg(not(target_endian = "little"))]
    let bitmap = sel.to_mask();
    #[cfg(not(target_endian = "little"))]
    let chunks = par1_ir::bit::BitChunks::new(bitmap.mask().bytes(), 0, bitmap.len());
    debug_assert_eq!(len, chunks.chunk_len() * 64 + chunks.remainder_len());
    // SAFETY: `src` covers `len * width` initialized bytes, `dst` is a disjoint
    // allocation with `writable >= selected` slots, and `aligned_to_width` holds
    // only when both `src` and `dst` have alignment `width`.
    let written = unsafe {
        if aligned_to_width && matches!(width, 1 | 2 | 4 | 8 | 16) {
            compact_copy_width(width, src.as_ptr(), len, &chunks, writable, dst)
        } else {
            match width {
                8 => compact_copy_unaligned_unit::<u64>(src.as_ptr(), &chunks, dst),
                16 => compact_copy_unaligned_unit::<u128>(src.as_ptr(), &chunks, dst),
                32 => compact_copy_unaligned_unit::<[u128; 2]>(src.as_ptr(), &chunks, dst),
                _ => unreachable!("unsupported unaligned scalar width {width}"),
            }
        }
    };
    debug_assert_eq!(written, sel.selected_count());
    Ok(written)
}

#[inline(never)]
fn compact_lanes_unit<U: Scalar>(
    values: Values<U>,
    window: std::ops::Range<usize>,
    sel: &WindowSelection,
) -> Result<Values<U>> {
    let selected = sel.selected_count();
    let width = size_of::<U>();
    let aligned_to_width = align_of::<U>() == width;
    if let Values::Owned(mut vec) = values {
        if window.start > window.end || window.end > vec.len() {
            return Err(invalid_layout());
        }
        let cap_bytes = vec.capacity().saturating_mul(width);
        if cap_bytes <= INPLACE_SHRINK_BYTES || selected.saturating_mul(4) >= vec.capacity() {
            // SAFETY: `window` is within `vec.len()` and `sel.len() == window.len()`.
            unsafe {
                compact_inplace_bytes(vec.as_mut_ptr().cast::<u8>(), width, window.start, sel);
            }
            vec.truncate(selected);
            return Ok(Values::Owned(vec));
        }
        let mut out = Vec::<U>::new();
        reserve_compact(&mut out, selected)?;
        let writable = out.spare_capacity_mut().len();
        // SAFETY: `out` is disjoint from `vec` and has `writable >= selected` slots.
        let written = unsafe {
            copy_selected_bytes(
                U::as_bytes(&vec),
                width,
                aligned_to_width,
                window,
                sel,
                out.as_mut_ptr().cast::<u8>(),
                writable,
            )?
        };
        // SAFETY: `copy_selected_bytes` initialized `written` elements.
        unsafe { out.set_len(written) };
        return Ok(Values::Owned(out));
    }

    let src = values_scalar_bytes(&values)?;
    let mut out = Vec::<U>::new();
    reserve_compact(&mut out, selected)?;
    let writable = out.spare_capacity_mut().len();
    // SAFETY: `out` is disjoint from `src` and has `writable >= selected` slots.
    let written = unsafe {
        copy_selected_bytes(
            src,
            width,
            aligned_to_width,
            window,
            sel,
            out.as_mut_ptr().cast::<u8>(),
            writable,
        )?
    };
    // SAFETY: `copy_selected_bytes` initialized `written` elements.
    unsafe { out.set_len(written) };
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
    let mut builder = BitBufferBuilder::try_with_capacity(sel.selected_count())?;
    let keep = sel.as_mask_slice().expect("scattered selection");
    let mut null_count = 0;
    for_each_selected_validity(&keep, &chunks, |word, width| {
        builder.append_word(word, width);
        null_count += width - word.count_ones() as usize;
    });
    let (bits, len) = builder.finish();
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

/// Drops unreferenced buffers from a `View` column and compacts sparse
/// (`< 25%`) backing buffers of at least `min_buf_bytes` that are not already
/// shared by earlier joined windows (`seen_view_bufs`), so joined sparse
/// `FilterAndOutput` windows promptly recycle pooled page buffers while
/// moderate-density or same-page windows stay zero-copy.
pub(crate) fn compact_sparse_view_column(
    col: IrColumn,
    seen_view_bufs: &[(*const u8, usize)],
    min_buf_bytes: usize,
    defer_selected: bool,
) -> Result<IrColumn> {
    if defer_selected {
        return Ok(col);
    }
    let plan = match col.data() {
        C::View { views, buffers } if !buffers.is_empty() => {
            let mut is_new_buf = Vec::with_capacity(buffers.len());
            let mut new_buf_bytes = 0usize;
            for b in buffers {
                let key = (b.bytes().as_ptr(), b.bytes().len());
                let is_new = !seen_view_bufs.contains(&key);
                is_new_buf.push(is_new);
                if is_new {
                    new_buf_bytes = new_buf_bytes.saturating_add(key.1);
                }
            }
            if new_buf_bytes == 0 {
                None
            } else {
                let slice = views.as_slice()?;
                let active = slice
                    .get(col.offset()..col.offset() + col.len())
                    .ok_or_else(invalid_layout)?;
                let valid = col.nulls().map(IrNulls::mask);
                let mut total_live_bytes = 0usize;
                let mut new_live_bytes = 0usize;
                let mut any_stale_null_long = false;
                for (i, &v) in active.iter().enumerate() {
                    let v_len = v as u32 as usize;
                    if valid.is_some_and(|m| !m.is_valid(i)) {
                        any_stale_null_long |= v_len > 12;
                        continue;
                    }
                    if v_len > 12 {
                        total_live_bytes = total_live_bytes.saturating_add(v_len);
                        let old_idx = (v >> 64) as u32 as usize;
                        if is_new_buf.get(old_idx).copied().unwrap_or(false) {
                            new_live_bytes = new_live_bytes.saturating_add(v_len);
                        }
                    }
                }
                if total_live_bytes == 0 {
                    Some((is_new_buf, 0usize, 0usize, any_stale_null_long))
                } else if new_live_bytes == 0
                    || (new_buf_bytes >= min_buf_bytes
                        && new_live_bytes.saturating_mul(4) < new_buf_bytes)
                {
                    Some((
                        is_new_buf,
                        total_live_bytes,
                        new_live_bytes,
                        any_stale_null_long,
                    ))
                } else {
                    None
                }
            }
        }
        _ => None,
    };
    let Some((is_new_buf, total_live_bytes, new_live_bytes, any_stale_null_long)) = plan else {
        return Ok(col);
    };
    let (data, offset, len, nulls) = col.into_parts();
    let C::View { views, buffers } = data else {
        unreachable!("checked View above");
    };
    if total_live_bytes == 0 && !any_stale_null_long {
        return Ok(IrColumn::new(
            C::View {
                views,
                buffers: Vec::new(),
            },
            offset,
            len,
            nulls,
        )?);
    }
    let slice = views.as_slice()?;
    let active = slice.get(offset..offset + len).ok_or_else(invalid_layout)?;
    let valid = nulls.as_ref().map(IrNulls::mask);
    let mut new_views = Vec::with_capacity(len);
    let mut new_buffers: Vec<Values<u8>> = Vec::new();
    let mut seen_remap: Vec<Option<u32>> = vec![None; buffers.len()];
    let mut packed = Vec::new();
    let mut packed_idx: Option<u32> = None;
    for (i, &v) in active.iter().enumerate() {
        if valid.is_some_and(|m| !m.is_valid(i)) {
            new_views.push(0);
            continue;
        }
        let v_len = v as u32 as usize;
        if v_len <= 12 {
            new_views.push(v);
            continue;
        }
        let old_idx = (v >> 64) as u32 as usize;
        let is_new = *is_new_buf.get(old_idx).ok_or_else(invalid_layout)?;
        if !is_new {
            let new_idx = if let Some(idx) = seen_remap[old_idx] {
                idx
            } else {
                let idx = u32::try_from(new_buffers.len()).map_err(|_| invalid_layout())?;
                new_buffers.push(buffers[old_idx].clone_shared()?);
                seen_remap[old_idx] = Some(idx);
                idx
            };
            let view = (v & !(u128::from(u32::MAX) << 64)) | (u128::from(new_idx) << 64);
            new_views.push(view);
            continue;
        }
        let old_off = (v >> 96) as u32 as usize;
        let old_end = old_off.checked_add(v_len).ok_or_else(invalid_layout)?;
        let bytes = buffers
            .get(old_idx)
            .ok_or_else(invalid_layout)?
            .bytes()
            .get(old_off..old_end)
            .ok_or_else(invalid_layout)?;
        if packed_idx.is_some() && u32::try_from(packed.len().saturating_add(v_len)).is_err() {
            let slot = packed_idx.take().expect("checked") as usize;
            new_buffers[slot] = Values::Owned(std::mem::take(&mut packed));
        }
        let buf_idx = match packed_idx {
            Some(idx) => idx,
            None => {
                if packed.capacity() == 0 {
                    packed.reserve(new_live_bytes.min(u32::MAX as usize));
                }
                let idx = u32::try_from(new_buffers.len()).map_err(|_| invalid_layout())?;
                new_buffers.push(Values::Owned(Vec::new()));
                packed_idx = Some(idx);
                idx
            }
        };
        let new_off = u32::try_from(packed.len()).map_err(|_| invalid_layout())?;
        packed.extend_from_slice(bytes);
        let low64 = v as u64;
        new_views
            .push(u128::from(low64) | (u128::from(buf_idx) << 64) | (u128::from(new_off) << 96));
    }
    if let Some(slot) = packed_idx {
        new_buffers[slot as usize] = Values::Owned(packed);
    }
    Ok(IrColumn::new(
        C::View {
            views: Values::Owned(new_views),
            buffers: new_buffers,
        },
        0,
        len,
        nulls,
    )?)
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
        use par1_ir::schema::IrField;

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
        let ty = D::Struct(vec![IrField::new("flag", D::Boolean, true)]);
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
        use par1_ir::schema::IrField;

        let pick = selection(vec![true, false, true]);
        let field = Box::new(IrField::new("item", D::Int32, true));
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
        use par1_ir::schema::IrField;

        let entries_ty = D::Struct(vec![
            IrField::new("key", D::Utf8, false),
            IrField::new("value", D::Int64, true),
        ]);
        let ty = D::Map(Box::new(IrField::new("entries", entries_ty, false)), false);
        let keys = IrColumn::new(
            C::Binary {
                offsets: Offsets::I32(Values::Owned((0..=7).collect())),
                values: Values::Owned(b"abcdefg".to_vec()),
            },
            0,
            7,
            None,
        )
        .unwrap();
        let values = IrColumn::new(
            C::Int64(Values::Owned((10..17).collect())),
            0,
            7,
            Some(ir_validity(&[true, true, false, true, false, true, false])),
        )
        .unwrap();
        let entries = IrColumn::new(C::Struct(vec![keys, values]), 1, 6, None).unwrap();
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
        let C::Binary { values: keys, .. } = entries[0].data() else {
            panic!("expected keys")
        };
        assert_eq!(keys.bytes(), b"cdfg");
        let C::Int64(values) = entries[1].data() else {
            panic!("expected values");
        };
        assert_eq!(values.as_slice().unwrap(), &[12, 13, 15, 16]);
        let valid = entries[1].nulls().unwrap().mask();
        assert!(
            (0..4)
                .map(|i| valid.is_valid(i))
                .eq([false, true, true, false])
        );
    }

    #[test]
    fn ir_compact_sliced_list_with_no_or_all_rows_selected() {
        use par1_ir::schema::IrField;

        let ty = D::List(Box::new(IrField::new("item", D::Int32, true)));
        for selected in [false, true] {
            let values = vec![10, 11, 12, 13];
            let ptr = values.as_ptr();
            let child = IrColumn::new(C::Int32(Values::Owned(values)), 0, 4, None).unwrap();
            let input = IrColumn::new(
                C::List {
                    offsets: Offsets::I32(Values::Owned(vec![0, 1, 3, 4])),
                    sizes: None,
                    child: Box::new(child),
                },
                1,
                2,
                None,
            )
            .unwrap();
            let out = compact_column(input, &ty, &selection(vec![selected; 2])).unwrap();
            let C::List { offsets, child, .. } = out.data() else {
                panic!("expected list");
            };
            if selected {
                let C::Int32(values) = child.data() else {
                    panic!("expected Int32");
                };
                assert_eq!(out.len(), 2);
                assert_eq!(out.offset(), 1);
                assert_eq!(values.as_slice().unwrap().as_ptr(), ptr);
            } else {
                assert!(out.is_empty());
                assert!(child.is_empty());
                assert_eq!(offsets.get(0).unwrap(), Some(0));
            }
        }
    }

    #[test]
    fn ir_compact_null_list_keeps_its_partly_valid_child_range() {
        use par1_ir::schema::IrField;

        let child = IrColumn::new(
            C::Int32(Values::Owned(vec![10, 11, 12, 13, 14])),
            0,
            5,
            Some(ir_validity(&[true, false, true, true, false])),
        )
        .unwrap();
        let input = IrColumn::new(
            C::List {
                offsets: Offsets::I32(Values::Owned(vec![0, 2, 3, 5])),
                sizes: None,
                child: Box::new(child),
            },
            0,
            3,
            Some(ir_validity(&[false, true, true])),
        )
        .unwrap();
        let ty = D::List(Box::new(IrField::new("item", D::Int32, true)));
        let out = compact_column(input, &ty, &selection(vec![true, false, true])).unwrap();
        let C::List { offsets, child, .. } = out.data() else {
            panic!("expected list");
        };
        assert!(!out.nulls().unwrap().mask().is_valid(0));
        assert!(
            (0..=2)
                .map(|i| offsets.get(i).unwrap().unwrap())
                .eq([0, 2, 4])
        );
        let C::Int32(values) = child.data() else {
            panic!("expected Int32");
        };
        assert_eq!(values.as_slice().unwrap(), &[10, 11, 13, 14]);
        let valid = child.nulls().unwrap().mask();
        assert!(
            (0..4)
                .map(|i| valid.is_valid(i))
                .eq([true, false, true, false])
        );
    }

    #[test]
    fn ir_compact_lists_keep_owned_view_backing() {
        use par1_ir::schema::IrField;
        use par1_kernel::plain::decode_bytes::view_of;

        let buffer = b"this view is external".to_vec();
        let ptr = buffer.as_ptr();
        let view = view_of(&buffer, 0, 0);
        let child = IrColumn::new(
            C::View {
                views: Values::Owned(vec![view, 0, 0, view]),
                buffers: vec![Values::Owned(buffer)],
            },
            0,
            4,
            None,
        )
        .unwrap();
        let input = IrColumn::new(
            C::List {
                offsets: Offsets::I32(Values::Owned(vec![0, 1, 3, 4])),
                sizes: None,
                child: Box::new(child),
            },
            0,
            3,
            None,
        )
        .unwrap();
        let ty = D::List(Box::new(IrField::new("item", D::Utf8View, true)));
        let out = compact_column(input, &ty, &selection(vec![true, false, true])).unwrap();
        let C::List { child, .. } = out.data() else {
            panic!("expected list");
        };
        let C::View { views, buffers } = child.data() else {
            panic!("expected view");
        };
        assert_eq!(views.as_slice().unwrap(), &[view; 2]);
        assert_eq!(buffers.len(), 1);
        assert_eq!(buffers[0].bytes().as_ptr(), ptr);
    }

    #[test]
    fn ir_compact_lists_match_selected_rows_across_words() {
        use par1_ir::schema::IrField;

        const ROWS: usize = 257;
        const PARENT_OFFSET: usize = 3;
        const CHILD_OFFSET: usize = 5;
        const PARENT_VALIDITY_OFFSET: usize = 11;
        const CHILD_VALIDITY_OFFSET: usize = 7;
        let offsets: Vec<i32> = (0..ROWS + PARENT_OFFSET + 1)
            .scan(2, |offset, i| {
                let start = *offset;
                *offset += (i % 4) as i32;
                Some(start)
            })
            .collect();
        let child_len = *offsets.last().unwrap() as usize;
        let parent_valid: Vec<_> = (0..ROWS + PARENT_VALIDITY_OFFSET)
            .map(|i| i % 7 > 1)
            .collect();
        let child_valid: Vec<_> = (0..child_len + CHILD_VALIDITY_OFFSET)
            .map(|i| i % 5 > 1)
            .collect();
        let field = Box::new(IrField::new("item", D::Int32, true));
        for large in [false, true] {
            let ty = if large {
                D::LargeList(field.clone())
            } else {
                D::List(field.clone())
            };
            for density in [0, 1, 2] {
                // Force runs that cross two bitmap word boundaries, then use
                // a deterministic pseudo-random sparse/dense/clustered tail.
                let mut state = 0x53da_2f9e_u32;
                let keep = selection(
                    (0..ROWS)
                        .map(|row| {
                            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            (61..69).contains(&row)
                                || (122..131).contains(&row)
                                || match density {
                                    0 => state >> 28 == 0,
                                    1 => state >> 28 != 0,
                                    _ => matches!(row / 12, 2 | 7 | 12 | 13),
                                }
                        })
                        .collect(),
                );
                let source = IrColumn::new(
                    C::List {
                        offsets: if large {
                            Offsets::I64(Values::Owned(
                                offsets.iter().map(|&v| i64::from(v)).collect(),
                            ))
                        } else {
                            Offsets::I32(Values::Owned(offsets.clone()))
                        },
                        sizes: None,
                        child: Box::new(
                            IrColumn::new(
                                C::Int32(Values::Owned(
                                    (0..(child_len + CHILD_OFFSET) as i32).collect(),
                                )),
                                CHILD_OFFSET,
                                child_len,
                                Some(
                                    ir_validity(&child_valid)
                                        .slice(CHILD_VALIDITY_OFFSET, child_len)
                                        .unwrap(),
                                ),
                            )
                            .unwrap(),
                        ),
                    },
                    PARENT_OFFSET,
                    ROWS,
                    Some(
                        ir_validity(&parent_valid)
                            .slice(PARENT_VALIDITY_OFFSET, ROWS)
                            .unwrap(),
                    ),
                )
                .unwrap();
                let out = compact_column(source, &ty, &keep).unwrap();
                out.validate_layout(&ty).unwrap();
                let C::List {
                    offsets: rebased,
                    child,
                    ..
                } = out.data()
                else {
                    panic!("expected list");
                };
                let C::Int32(values) = child.data() else {
                    panic!("expected Int32");
                };
                let mut expected_lanes = Vec::new();
                let mut expected_parent = Vec::new();
                let mut expected_child = Vec::new();
                for (dst, row) in keep.selected_indices().enumerate() {
                    assert_eq!(rebased.get(dst).unwrap(), Some(expected_lanes.len()));
                    expected_parent.push(parent_valid[row + PARENT_VALIDITY_OFFSET]);
                    let i = row + PARENT_OFFSET;
                    for lane in offsets[i] as usize..offsets[i + 1] as usize {
                        expected_lanes.push((lane + CHILD_OFFSET) as i32);
                        expected_child.push(child_valid[lane + CHILD_VALIDITY_OFFSET]);
                    }
                }
                assert_eq!(values.as_slice().unwrap(), expected_lanes);
                assert_eq!(rebased.get(out.len()).unwrap(), Some(expected_lanes.len()));
                for (column, expected) in
                    [(&out, expected_parent), (child.as_ref(), expected_child)]
                {
                    let mask = column.nulls().unwrap().mask();
                    assert!(
                        expected
                            .iter()
                            .enumerate()
                            .all(|(i, &valid)| mask.is_valid(i) == valid)
                    );
                    assert_eq!(
                        mask.null_count(),
                        expected.iter().filter(|&&valid| !valid).count()
                    );
                }
            }
        }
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
    fn ir_compact_list_of_dictionaries_keeps_validity_on_keys() {
        use par1_ir::schema::IrField;

        let dict = D::Dictionary(Box::new(D::UInt8), Box::new(D::Int32));
        let values = Arc::new(ir_i32(vec![15, 25]).into_shared());
        let keys = IrColumn::new(
            C::UInt8(Values::Owned(vec![0, 1, 0, 1, 0])),
            0,
            5,
            Some(ir_validity(&[true, true, false, true, false])),
        )
        .unwrap();
        let child = IrColumn::new(
            C::Dictionary {
                keys: Box::new(keys),
                values: Arc::clone(&values),
            },
            0,
            5,
            Some(ir_validity(&[false, true, true, true, true])),
        )
        .unwrap();
        let input = IrColumn::new(
            C::List {
                offsets: Offsets::I32(Values::Owned(vec![0, 2, 3, 5])),
                sizes: None,
                child: Box::new(child),
            },
            0,
            3,
            Some(ir_validity(&[true, true, false])),
        )
        .unwrap();
        let ty = D::List(Box::new(IrField::new("item", dict, true)));
        let out = compact_column(input, &ty, &selection(vec![true, false, true])).unwrap();
        let C::List { child, offsets, .. } = out.data() else {
            panic!("expected list");
        };
        assert!(!out.nulls().unwrap().mask().is_valid(1));
        assert_eq!(offsets.get(2).unwrap(), Some(4));
        let C::Dictionary {
            keys,
            values: actual,
        } = child.data()
        else {
            panic!("expected dictionary");
        };
        assert!(Arc::ptr_eq(actual, &values));
        assert!(child.nulls().is_none());
        let valid = keys.nulls().unwrap().mask();
        assert!(
            (0..4)
                .map(|i| valid.is_valid(i))
                .eq([false, true, true, false])
        );
    }

    #[test]
    fn ir_compact_nested_dictionary_retains_values_identity() {
        use par1_ir::schema::IrField;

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
        let fields = vec![IrField::new("dict", ty, true)];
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
        let ty = D::List(Box::new(IrField::new("item", D::Struct(fields), false)));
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
