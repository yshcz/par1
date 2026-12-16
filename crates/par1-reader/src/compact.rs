//! Compact decoded columns and validity bitmaps into selected-row order over
//! [`par1_ir::IrColumn`] and [`par1_ir::IrData`].

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::column::Scalar;
use par1_ir::schema::IrType as D;
use par1_ir::{IrColumn, IrData, Validity};
use par1_kernel::bitpack::low_bits;
use par1_kernel::validity::compact_copy_width;

use crate::gather::{
    GatherOffset, build_aligned_raw, build_bytes_column, build_dict_column, build_list_column,
    build_list_view_column, build_view_column, container_child_field, gather_child,
    gather_validity_runs, list_ranges, reserve,
};
use crate::selection::{MaskSlice, WindowSelection};

/// Maximum uniquely-owned buffer capacity compacted in-place when `< 25%` of
/// entries survive; larger sparse allocations copy into a tight buffer.
const INPLACE_SHRINK_BYTES: usize = 512 * 1024;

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

/// Moves a decoded column into selected-row order, keeping backing allocations
/// via O(1) slicing when all rows or a single contiguous run are selected and
/// compacting uniquely-owned fixed buffers in place when dense enough.
pub(crate) fn compact_column(column: IrColumn, ty: &D, sel: &WindowSelection) -> Result<IrColumn> {
    if column.len() != sel.len() {
        return Err(invalid_layout());
    }
    if sel.is_all() {
        return Ok(column);
    }
    if sel.is_empty() {
        return Ok(IrColumn::empty_for_type(ty)?);
    }
    if let Some(run) = single_run(sel) {
        return Ok(column.into_slice(run.start, run.len())?);
    }
    let out_len = sel.selected_count();
    let (data, offset, len, validity) = column.into_parts();
    match data.into_fixed_raw() {
        Ok((raw, width, align_log2)) => {
            let compacted = compact_fixed_raw(raw, width, align_log2, offset, len, sel)?;
            let validity = compact_opt_validity(validity, sel)?;
            Ok(IrColumn::from_fixed(ty, compacted, 0, out_len, validity)?)
        }
        Err(IrData::Null) => Ok(IrColumn::from_null(out_len)),
        Err(IrData::Boolean(bits)) => {
            let chunks = BitChunks::new(bits.as_slice(), offset, len);
            let out_bits = pack_selected_bits(chunks.iter_padded(), sel)?;
            let validity = compact_opt_validity(validity, sel)?;
            Ok(IrColumn::from_bool(
                RawBuf::from_vec(out_bits),
                0,
                out_len,
                validity,
            )?)
        }
        Err(IrData::Binary(leaf)) => {
            let (offs, vals) = leaf.into_parts();
            let validity = compact_opt_validity(validity, sel)?;
            compact_bytes(false, offs.as_slice(), vals.as_bytes(), sel, validity)
        }
        Err(IrData::LargeBinary(leaf)) => {
            let (offs, vals) = leaf.into_parts();
            let validity = compact_opt_validity(validity, sel)?;
            compact_bytes(false, offs.as_slice(), vals.as_bytes(), sel, validity)
        }
        Err(IrData::Utf8(leaf)) => {
            let (offs, vals) = leaf.into_parts();
            let validity = compact_opt_validity(validity, sel)?;
            compact_bytes(true, offs.as_slice(), vals.as_bytes(), sel, validity)
        }
        Err(IrData::LargeUtf8(leaf)) => {
            let (offs, vals) = leaf.into_parts();
            let validity = compact_opt_validity(validity, sel)?;
            compact_bytes(true, offs.as_slice(), vals.as_bytes(), sel, validity)
        }
        Err(IrData::BinaryView(leaf)) => {
            let (views, buffers, offset, len) = leaf.into_parts();
            let raw = compact_fixed_raw(views.into_raw(), 16, 4, offset, len, sel)?;
            let views = raw.try_into_typed::<u128>()?;
            let validity = compact_opt_validity(validity, sel)?;
            // SAFETY: selected view descriptors are verbatim subsets of `leaf`.
            unsafe { build_view_column(false, views, buffers, 0, out_len, validity) }
        }
        Err(IrData::Utf8View(leaf)) => {
            let (views, buffers, offset, len) = leaf.into_parts();
            let raw = compact_fixed_raw(views.into_raw(), 16, 4, offset, len, sel)?;
            let views = raw.try_into_typed::<u128>()?;
            let validity = compact_opt_validity(validity, sel)?;
            // SAFETY: selected view descriptors are verbatim subsets of `leaf`.
            unsafe { build_view_column(true, views, buffers, 0, out_len, validity) }
        }
        Err(IrData::Dict(leaf)) => {
            let key = leaf.key_type();
            let (width, align_log2) = (key.byte_width(), key.align_log2());
            let (keys, values, offset, len, validity) = leaf.into_parts();
            let raw = compact_fixed_raw(keys.into_raw(), width, align_log2, offset, len, sel)?;
            let validity = compact_opt_validity(validity, sel)?;
            // SAFETY: selected non-null keys are a subset of the validated `Dictionary`.
            unsafe { build_dict_column(key, raw, values, 0, out_len, validity) }
        }
        Err(container) => {
            let validity = compact_opt_validity(validity, sel)?;
            match (ty, container) {
                (D::Struct(fields), IrData::Struct(children)) if fields.len() == children.len() => {
                    let children = fields
                        .iter()
                        .zip(children)
                        .map(|(f, child)| {
                            let windowed = if offset == 0 && child.len() == len {
                                child
                            } else {
                                child.into_slice(offset, len)?
                            };
                            compact_column(windowed, f.data_type(), sel)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(IrColumn::from_struct(children, 0, out_len, validity)?)
                }
                (_, IrData::List { offsets, child }) => {
                    compact_list(ty, offsets.as_slice(), &child, sel, out_len, validity)
                }
                (_, IrData::LargeList { offsets, child }) => {
                    compact_list(ty, offsets.as_slice(), &child, sel, out_len, validity)
                }
                (_, IrData::ListView { ranges, child }) => compact_list_view(
                    ty,
                    ranges.offsets_slice(),
                    ranges.sizes_slice(),
                    *child,
                    sel,
                    out_len,
                    validity,
                ),
                (_, IrData::LargeListView { ranges, child }) => compact_list_view(
                    ty,
                    ranges.offsets_slice(),
                    ranges.sizes_slice(),
                    *child,
                    sel,
                    out_len,
                    validity,
                ),
                (
                    D::FixedSizeList(field, size),
                    IrData::FixedSizeList {
                        size: col_size,
                        child,
                    },
                ) if col_size == *size => {
                    let s = *size as usize;
                    let base = offset * s;
                    let child = if s == 0 {
                        IrColumn::empty_for_type(field.data_type())?
                    } else {
                        let runs: Vec<_> = sel
                            .iter_runs()
                            .map(|r| base + r.start * s..base + r.end * s)
                            .collect();
                        gather_child(&child, field, &runs, out_len * s)?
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
    child: &IrColumn,
    sel: &WindowSelection,
    out_len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let child_field = container_child_field(ty)?;
    let plan = list_ranges(offsets, child.len(), out_len, sel.iter_runs())?;
    let compacted_child = gather_child(child, &child_field, &plan.child_runs, plan.child_len)?;
    // SAFETY: `list_ranges` outputs rebased monotonic offsets bounded by `plan.child_len`.
    unsafe { build_list_column(ty, plan.offsets, compacted_child, out_len, validity) }
}

fn compact_list_view<O: GatherOffset>(
    ty: &D,
    src_offsets: &[O],
    src_sizes: &[O],
    child: IrColumn,
    sel: &WindowSelection,
    out_len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let mut offsets = Vec::new();
    let mut sizes = Vec::new();
    reserve(&mut offsets, out_len)?;
    reserve(&mut sizes, out_len)?;
    for run in sel.iter_runs() {
        offsets.extend_from_slice(&src_offsets[run.clone()]);
        sizes.extend_from_slice(&src_sizes[run]);
    }
    // SAFETY: every retained `(offset, size)` pair is verbatim from the validated column.
    unsafe { build_list_view_column(ty, offsets, sizes, child, out_len, validity) }
}

fn compact_bytes<O: GatherOffset>(
    is_utf8: bool,
    src_offsets: &[O],
    src_values: &[u8],
    sel: &WindowSelection,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let out_len = sel.selected_count();
    let mut offsets = Vec::new();
    reserve(&mut offsets, out_len + 1)?;
    offsets.push(O::ZERO);
    let mut total_bytes = 0usize;
    for run in sel.iter_runs() {
        let first = src_offsets[run.start].as_usize();
        let last = src_offsets[run.end].as_usize();
        total_bytes += last - first;
        let base = *offsets.last().expect("seeded with zero");
        for &raw in &src_offsets[run.start + 1..=run.end] {
            offsets.push(base.checked_add_len(raw.as_usize() - first)?);
        }
    }
    let mut values = Vec::<u8>::new();
    reserve(&mut values, total_bytes)?;
    for run in sel.iter_runs() {
        let first = src_offsets[run.start].as_usize();
        let last = src_offsets[run.end].as_usize();
        values.extend_from_slice(&src_values[first..last]);
    }
    // SAFETY: every copied run starts and ends on original validated offsets.
    unsafe {
        build_bytes_column(
            is_utf8,
            offsets,
            RawBuf::from_vec(values),
            out_len,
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
    sel: &WindowSelection,
) -> std::result::Result<RawBuf, RawBuf> {
    let selected = sel.selected_count();
    let keep_alloc =
        raw.allocation_size() <= INPLACE_SHRINK_BYTES || selected.saturating_mul(4) >= len;
    if !keep_alloc {
        return Err(raw);
    }
    let mut vec = raw.try_into_vec::<U>()?;
    let unit = size_of::<U>();
    debug_assert!(width.is_multiple_of(unit));
    // SAFETY: `vec` is uniquely owned and covers `(offset + len) * width` bytes.
    unsafe { compact_inplace_bytes(vec.as_mut_ptr().cast::<u8>(), width, offset, sel) };
    vec.truncate(selected * (width / unit));
    Ok(RawBuf::from_vec(vec))
}

fn compact_fixed_raw(
    raw: RawBuf,
    width: u32,
    align_log2: u8,
    offset: usize,
    len: usize,
    sel: &WindowSelection,
) -> Result<RawBuf> {
    let w = width as usize;
    if w == 0 {
        return Ok(RawBuf::empty());
    }
    let raw = match align_log2 {
        0 => try_compact_inplace_unit::<u8>(raw, w, offset, len, sel),
        1 => try_compact_inplace_unit::<u16>(raw, w, offset, len, sel),
        2 => try_compact_inplace_unit::<u32>(raw, w, offset, len, sel),
        3 => try_compact_inplace_unit::<u64>(raw, w, offset, len, sel),
        4 => try_compact_inplace_unit::<u128>(raw, w, offset, len, sel),
        _ => return Err(invalid_layout()),
    };
    let raw = match raw {
        Ok(in_place) => return Ok(in_place),
        Err(shared) => shared,
    };
    let out_len = sel.selected_count();
    let out_bytes = out_len.checked_mul(w).ok_or_else(invalid_layout)?;
    let src = &raw.as_bytes()[offset * w..(offset + len) * w];
    // SAFETY: `copy_selected_fixed` initializes all `out_len * w` bytes.
    unsafe {
        build_aligned_raw(out_bytes, align_log2, |dst| {
            let aligned = matches!(w, 1 | 2 | 4 | 8 | 16)
                && src.as_ptr().align_offset(w) == 0
                && dst.align_offset(w) == 0;
            copy_selected_fixed(src, w, aligned, len, sel, dst, out_len);
            Ok(())
        })
    }
}

#[inline]
unsafe fn compact_inplace_scattered<U: Copy>(ptr: *mut u8, start: usize, chunks: &BitChunks<'_>) {
    let w = size_of::<U>();
    let mut dst = 0usize;
    let mut base = start;
    for mut bits in chunks.iter_padded() {
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            // SAFETY: `dst <= base + tz` within the uniquely owned buffer.
            unsafe {
                let v = ptr.add((base + tz) * w).cast::<U>().read_unaligned();
                ptr.add(dst * w).cast::<U>().write_unaligned(v);
            }
            dst += 1;
        }
        base += 64;
    }
}

#[inline]
unsafe fn compact_inplace_runs(ptr: *mut u8, width: usize, start: usize, sel: &WindowSelection) {
    let mut dst = 0usize;
    for run in sel.iter_runs() {
        let src = start + run.start;
        let count = run.len();
        if dst != src && count != 0 {
            // SAFETY: `dst < src` within the uniquely owned allocation.
            unsafe { std::ptr::copy(ptr.add(src * width), ptr.add(dst * width), count * width) };
        }
        dst += count;
    }
}

unsafe fn compact_inplace_bytes(ptr: *mut u8, width: usize, start: usize, sel: &WindowSelection) {
    if sel.avg_run_len() < 8.0 && matches!(width, 1 | 2 | 4 | 8 | 16 | 32) {
        let mask = sel.as_mask_slice().expect("scattered selection");
        let chunks = mask.bit_chunks();
        // SAFETY: caller guarantees owned bounds cover `start + sel.len()` slots.
        unsafe {
            match width {
                1 => compact_inplace_scattered::<u8>(ptr, start, &chunks),
                2 => compact_inplace_scattered::<u16>(ptr, start, &chunks),
                4 => compact_inplace_scattered::<u32>(ptr, start, &chunks),
                8 => compact_inplace_scattered::<u64>(ptr, start, &chunks),
                16 => compact_inplace_scattered::<u128>(ptr, start, &chunks),
                32 => compact_inplace_scattered::<[u128; 2]>(ptr, start, &chunks),
                _ => unreachable!(),
            }
        }
    } else {
        // SAFETY: caller guarantees owned bounds cover `start + sel.len()` slots.
        unsafe { compact_inplace_runs(ptr, width, start, sel) };
    }
}

#[inline]
unsafe fn copy_scattered_unaligned<U: Copy>(src: *const u8, chunks: &BitChunks<'_>, dst: *mut u8) {
    let w = size_of::<U>();
    let mut out = 0usize;
    let mut base = 0usize;
    for mut bits in chunks.iter_padded() {
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            // SAFETY: `src` and `dst` are disjoint and cover all selected lanes.
            unsafe {
                let v = src.add((base + tz) * w).cast::<U>().read_unaligned();
                dst.add(out * w).cast::<U>().write_unaligned(v);
            }
            out += 1;
        }
        base += 64;
    }
}

unsafe fn copy_selected_fixed(
    src: &[u8],
    width: usize,
    aligned: bool,
    len: usize,
    sel: &WindowSelection,
    mut dst: *mut u8,
    writable: usize,
) {
    if sel.avg_run_len() >= 8.0 || !matches!(width, 1 | 2 | 4 | 8 | 16 | 32) {
        for run in sel.iter_runs() {
            let bytes = run.len() * width;
            // SAFETY: `src` and `dst` are disjoint and cover all selected runs.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(run.start * width), dst, bytes);
                dst = dst.add(bytes);
            }
        }
        return;
    }
    #[cfg(target_endian = "little")]
    let mask = sel.as_mask_slice().expect("scattered selection");
    #[cfg(target_endian = "little")]
    let chunks = mask.bit_chunks();
    #[cfg(not(target_endian = "little"))]
    let bitmap = sel.to_mask();
    #[cfg(not(target_endian = "little"))]
    let chunks = BitChunks::new(bitmap.mask().bytes(), 0, bitmap.len());
    // SAFETY: `src` and `dst` are disjoint with `writable >= selected` elements.
    unsafe {
        if aligned {
            let written = compact_copy_width(width, src.as_ptr(), len, &chunks, writable, dst);
            debug_assert_eq!(written, writable);
        } else {
            match width {
                1 => copy_scattered_unaligned::<u8>(src.as_ptr(), &chunks, dst),
                2 => copy_scattered_unaligned::<u16>(src.as_ptr(), &chunks, dst),
                4 => copy_scattered_unaligned::<u32>(src.as_ptr(), &chunks, dst),
                8 => copy_scattered_unaligned::<u64>(src.as_ptr(), &chunks, dst),
                16 => copy_scattered_unaligned::<u128>(src.as_ptr(), &chunks, dst),
                32 => copy_scattered_unaligned::<[u128; 2]>(src.as_ptr(), &chunks, dst),
                _ => unreachable!(),
            }
        }
    }
}

fn compact_opt_validity(
    validity: Option<Validity>,
    sel: &WindowSelection,
) -> Result<Option<Validity>> {
    match validity {
        Some(v) => compact_validity(v, sel),
        None => Ok(None),
    }
}

fn compact_mask(
    mask: Option<par1_ir::Mask<'_>>,
    sel: &WindowSelection,
) -> Result<Option<Validity>> {
    let Some(mask) = mask else {
        return Ok(None);
    };
    if sel.avg_run_len() >= 8.0 {
        let runs: Vec<_> = sel.iter_runs().collect();
        return gather_validity_runs(Some(mask), &runs, sel.selected_count());
    }
    let chunks = BitChunks::new(mask.bytes(), mask.offset(), mask.len());
    let mut builder = BitBufferBuilder::try_with_capacity(sel.selected_count())?;
    let keep = sel.as_mask_slice().expect("scattered selection");
    let mut null_count = 0;
    for_each_selected_validity(&keep, &chunks, |word, width| {
        builder.append_word(word, width);
        null_count += width - word.count_ones() as usize;
    });
    if null_count == 0 {
        return Ok(None);
    }
    let (bits, len) = builder.finish();
    // SAFETY: `null_count` tallies every zero bit appended into `builder`.
    Ok(unsafe { Validity::with_null_count_unchecked(RawBuf::from_vec(bits), 0, len, null_count)? })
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
    if sel.is_empty() {
        return Ok(None);
    }
    if sel.is_all() {
        return Ok(validity.into_normalized());
    }
    if let Some(run) = single_run(sel) {
        return Ok(validity
            .into_slice_lazy(run.start, run.len())?
            .and_then(Validity::into_normalized));
    }
    compact_mask(Some(validity.mask()), sel)
}

fn pack_selected_bits(words: impl Iterator<Item = u64>, sel: &WindowSelection) -> Result<Vec<u8>> {
    let mut builder = BitBufferBuilder::try_with_capacity(sel.selected_count())?;
    let keep = sel.as_mask_slice().expect("scattered selection");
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

/// Drops unreferenced buffers from a `BinaryView` or `Utf8View` column and
/// copies out-of-line bytes from sparse (`< 25%` live) backing buffers of at
/// least `min_buf_bytes` that are not already shared by earlier joined windows.
pub(crate) fn compact_sparse_view_column(
    col: IrColumn,
    seen_view_bufs: &[(*const u8, usize)],
    min_buf_bytes: usize,
    defer_selected: bool,
) -> Result<IrColumn> {
    if defer_selected {
        return Ok(col);
    }
    let view_info = match col.data() {
        IrData::BinaryView(leaf) if !leaf.buffers().is_empty() => {
            Some((false, leaf.as_slice(), leaf.buffers()))
        }
        IrData::Utf8View(leaf) if !leaf.buffers().is_empty() => {
            Some((true, leaf.as_slice(), leaf.buffers()))
        }
        _ => None,
    };
    let Some((is_utf8, views, buffers)) = view_info else {
        return Ok(col);
    };
    let plan = {
        let mut is_new_buf = Vec::with_capacity(buffers.len());
        let mut new_buf_bytes = 0usize;
        for b in buffers {
            let key = (b.as_bytes().as_ptr(), b.len());
            let is_new = !seen_view_bufs.contains(&key);
            is_new_buf.push(is_new);
            if is_new {
                new_buf_bytes = new_buf_bytes.saturating_add(key.1);
            }
        }
        if new_buf_bytes == 0 {
            None
        } else {
            let valid = col.mask();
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
                    if is_new_buf[old_idx] {
                        new_live_bytes = new_live_bytes.saturating_add(v_len);
                    }
                }
            }
            let should_compact = total_live_bytes == 0
                || new_live_bytes == 0
                || (new_buf_bytes >= min_buf_bytes
                    && new_live_bytes.saturating_mul(4) < new_buf_bytes);
            should_compact.then_some((
                is_new_buf,
                total_live_bytes,
                new_live_bytes,
                any_stale_null_long,
            ))
        }
    };
    let Some((is_new_buf, total_live_bytes, new_live_bytes, any_stale_null_long)) = plan else {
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
    let active = &views.as_slice()[offset..offset + len];
    let valid = validity.as_ref().map(Validity::mask);
    let mut new_views = Vec::with_capacity(len);
    let mut new_buffers: Vec<RawBuf> = Vec::new();
    let mut seen_remap: Vec<Option<u32>> = vec![None; buffers.len()];
    let mut packed = Vec::<u8>::new();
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
        if !is_new_buf[old_idx] {
            let new_idx = match seen_remap[old_idx] {
                Some(idx) => idx,
                None => {
                    let idx =
                        i32::try_from(new_buffers.len()).map_err(|_| invalid_layout())? as u32;
                    new_buffers.push(buffers[old_idx].clone());
                    seen_remap[old_idx] = Some(idx);
                    idx
                }
            };
            new_views.push((v & !(u128::from(u32::MAX) << 64)) | (u128::from(new_idx) << 64));
            continue;
        }
        let old_off = (v >> 96) as u32 as usize;
        let bytes = &buffers[old_idx].as_bytes()[old_off..old_off + v_len];
        if packed_idx.is_some() && i32::try_from(packed.len().saturating_add(v_len)).is_err() {
            let slot = packed_idx.take().expect("checked") as usize;
            new_buffers[slot] = RawBuf::from_vec(std::mem::take(&mut packed));
        }
        let buf_idx = match packed_idx {
            Some(idx) => idx,
            None => {
                if packed.capacity() == 0 {
                    packed.reserve(new_live_bytes.min(i32::MAX as usize));
                }
                let idx = i32::try_from(new_buffers.len()).map_err(|_| invalid_layout())? as u32;
                new_buffers.push(RawBuf::empty());
                packed_idx = Some(idx);
                idx
            }
        };
        let new_off = i32::try_from(packed.len()).map_err(|_| invalid_layout())? as u32;
        if i32::try_from(packed.len().saturating_add(v_len)).is_err() {
            return Err(invalid_layout());
        }
        packed.extend_from_slice(bytes);
        let low64 = v as u64;
        new_views
            .push(u128::from(low64) | (u128::from(buf_idx) << 64) | (u128::from(new_off) << 96));
    }
    if let Some(slot) = packed_idx {
        new_buffers[slot as usize] = RawBuf::from_vec(packed);
    }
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
