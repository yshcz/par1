//! Compact decoded columns and validity bitmaps into selected-row order over
//! [`par1_ir::IrColumn`] and [`par1_ir::IrData`].

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::buffer::{AllocId, IrBuf, RawBuf};
use par1_ir::column::Scalar;
use par1_ir::schema::IrType as D;
use par1_ir::values::{MAX_VIEW_BUF_INDEX, MAX_VIEW_OFFSET, checked_view_buf_index};
use par1_ir::{IrColumn, IrData, Validity};
use par1_kernel::bitpack::low_bits;
use par1_kernel::validity::compact_copy_width;

use crate::gather::{
    GatherOffset, build_aligned_raw, build_dict_column, build_list_column, build_view_column,
    container_child_field, gather_byte_runs, gather_child, gather_list_view_runs,
    gather_validity_runs, list_ranges, view_parts,
};
use crate::selection::{MaskSlice, SelectionView, WindowSelection};
use crate::value::extent::ViewRetentionPolicy;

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
        Err(IrData::Boolean(bits)) => {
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
            let (keys, values, offset, len, validity) = leaf.into_parts();
            let raw = compact_fixed_raw(keys.into_raw(), width, align_log2, offset, len, mask)?;
            let validity = compact_opt_validity(validity, mask)?;
            // SAFETY: selected non-null keys are a subset of the validated `Dictionary`.
            unsafe { build_dict_column(key, raw, values, 0, out_len, validity) }
        }
        Err(container) => {
            let validity = compact_opt_validity(validity, mask)?;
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
                            compact_column_masked(windowed, f.data_type(), mask)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(IrColumn::from_struct(children, 0, out_len, validity)?)
                }
                (_, IrData::List { offsets, child }) => {
                    compact_list(ty, offsets.as_slice(), &child, mask, out_len, validity)
                }
                (_, IrData::LargeList { offsets, child }) => {
                    compact_list(ty, offsets.as_slice(), &child, mask, out_len, validity)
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
    mask: MaskSlice<'_>,
    out_len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let child_field = container_child_field(ty)?;
    let plan = list_ranges(offsets, child.len(), out_len, mask.iter_runs())?;
    let compacted_child = gather_child(child, &child_field, &plan.child_runs, plan.child_len)?;
    // SAFETY: `list_ranges` outputs rebased monotonic offsets bounded by `plan.child_len`.
    unsafe { build_list_column(ty, plan.offsets, compacted_child, out_len, validity) }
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

fn compact_mask(mask: par1_ir::Mask<'_>, keep: MaskSlice<'_>) -> Result<Option<Validity>> {
    if keep.avg_run_len() >= 8.0 {
        let runs: Vec<_> = keep.iter_runs().collect();
        return gather_validity_runs(Some(mask), &runs, keep.selected());
    }
    let chunks = BitChunks::new(mask.bytes(), mask.offset(), mask.len());
    let mut builder = BitBufferBuilder::try_with_capacity(keep.selected())?;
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
    let mut builder = BitBufferBuilder::try_with_capacity(keep.selected())?;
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

/// Action assigned to each original backing buffer when rewriting byte views.
#[derive(Clone, Copy)]
pub(crate) enum ViewBufPlan {
    Drop,
    Keep(u32),
    Span { new_idx: u32, base: u32 },
    Pack,
}

/// Per-slot validity query for [`rewrite_view_buffers`].
pub(crate) trait SlotValidity: Copy {
    fn is_valid(self, index: usize) -> bool;
}

/// Marks every view slot valid without branching.
#[derive(Clone, Copy)]
pub(crate) struct AllValidSlots;

impl SlotValidity for AllValidSlots {
    #[inline(always)]
    fn is_valid(self, _index: usize) -> bool {
        true
    }
}

impl SlotValidity for Option<par1_ir::Mask<'_>> {
    #[inline(always)]
    fn is_valid(self, index: usize) -> bool {
        self.is_none_or(|m| m.is_valid(index))
    }
}

/// Rewrites out-of-line (`> 12`-byte) descriptors in `views` according to
/// `plans`, copying entries routed to [`ViewBufPlan::Pack`] into buffers capped
/// at `max_packed_bytes` (allocated lazily on demand via `alloc_packed` and
/// finalized via `seal_packed`) while bounding buffer indices by `max_buf_idx`.
/// Slots for which `valid.is_valid(i)` is `false` are zeroed.
#[expect(
    clippy::too_many_arguments,
    reason = "shared view-buffer rewriter parameterized over caller buffer ownership"
)]
pub(crate) fn rewrite_view_buffers<V: SlotValidity, B>(
    views: &mut [u128],
    valid: V,
    old_buffers: &[B],
    plans: &[ViewBufPlan],
    new_buffers: &mut Vec<B>,
    max_packed_bytes: usize,
    max_buf_idx: usize,
    buf_bytes: impl Fn(&B) -> &[u8],
    mut alloc_packed: impl FnMut() -> Result<Vec<u8>>,
    mut seal_packed: impl FnMut(Vec<u8>) -> B,
    mut on_overflow: impl FnMut() -> ParquetError,
) -> Result<()> {
    let mut packed = Vec::<u8>::new();
    let mut packed_idx: Option<u32> = None;
    for (i, v) in views.iter_mut().enumerate() {
        if !valid.is_valid(i) {
            *v = 0;
            continue;
        }
        let len = *v as u32 as usize;
        if len <= 12 {
            continue;
        }
        let old_idx = (*v >> 64) as u32 as usize;
        match plans[old_idx] {
            ViewBufPlan::Keep(new_idx) => {
                *v = (*v & !(u128::from(u32::MAX) << 64)) | (u128::from(new_idx) << 64);
            }
            ViewBufPlan::Span { new_idx, base } => {
                let old_off = (*v >> 96) as u32;
                let new_off = old_off - base;
                let low64 = *v as u64;
                *v = u128::from(low64) | (u128::from(new_idx) << 64) | (u128::from(new_off) << 96);
            }
            ViewBufPlan::Pack => {
                let old_off = (*v >> 96) as u32 as usize;
                let slice = &buf_bytes(&old_buffers[old_idx])[old_off..old_off + len];
                if packed_idx.is_some() && packed.len().saturating_add(len) > max_packed_bytes {
                    new_buffers.push(seal_packed(std::mem::take(&mut packed)));
                    packed_idx = None;
                }
                let buf_idx = match packed_idx {
                    Some(idx) => idx,
                    None => {
                        if packed.capacity() == 0 {
                            packed = alloc_packed()?;
                        }
                        if new_buffers.len() > max_buf_idx {
                            return Err(on_overflow());
                        }
                        let idx = new_buffers.len() as u32;
                        packed_idx = Some(idx);
                        idx
                    }
                };
                if packed.len().saturating_add(len) > max_packed_bytes {
                    return Err(on_overflow());
                }
                let new_off = packed.len() as u32;
                packed.extend_from_slice(slice);
                let low64 = *v as u64;
                *v = u128::from(low64) | (u128::from(buf_idx) << 64) | (u128::from(new_off) << 96);
            }
            ViewBufPlan::Drop => unreachable!("long view referenced dropped buffer"),
        }
    }
    if packed_idx.is_some() && !packed.is_empty() {
        new_buffers.push(seal_packed(packed));
    }
    Ok(())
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
