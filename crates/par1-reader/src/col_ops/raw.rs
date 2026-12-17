//! Entry-checked raw fixed-width compaction loops and validation-preserving
//! byte/byte-view column assembly helpers shared by `col_ops::{compact, gather}`.
//!
//! `build_view_column` stays private to this module; every view-producing entry
//! point inspects an already-validated [`IrColumn`] or leaf directly so safe
//! callers cannot inject unchecked view descriptors.

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::BitChunks;
use par1_ir::buffer::{AllocId, IrBuf, RawBuf};
use par1_ir::column::Scalar;
use par1_ir::offset::Offsets;
use par1_ir::values::{
    BinaryValues, BinaryViews, MAX_VIEW_BUF_INDEX, MAX_VIEW_OFFSET, Utf8Values, Utf8Views,
    checked_view_buf_index,
};
use par1_ir::{IrColumn, IrData, Offset, Validity};
use par1_kernel::compact::{CompactPrimitive, compact_by_mask};

use super::common::{
    GatherOffset, Span, append_list_offsets, build_aligned_raw, invalid, invalid_layout, reserve,
    validate_runs, view_parts,
};
use super::retention::ViewRetentionPolicy;
use super::views::{ViewBufPlan, rewrite_view_buffers};
use crate::selection::MaskSlice;

/// Maximum uniquely-owned buffer capacity compacted in-place when `< 25%` of
/// entries survive; larger sparse allocations copy into a tight buffer.
pub(super) const INPLACE_SHRINK_BYTES: usize = 512 * 1024;

/// Owned validated `BinaryView` or `Utf8View` leaf passed into compaction.
pub(super) enum ViewLeaf {
    Binary(BinaryViews),
    Utf8(Utf8Views),
}

impl ViewLeaf {
    #[inline]
    fn into_parts(self) -> (bool, IrBuf<u128>, Box<[RawBuf]>, usize, usize) {
        match self {
            Self::Binary(leaf) => {
                let (views, buffers, offset, len) = leaf.into_parts();
                (false, views, buffers, offset, len)
            }
            Self::Utf8(leaf) => {
                let (views, buffers, offset, len) = leaf.into_parts();
                (true, views, buffers, offset, len)
            }
        }
    }
}

/// Borrowed validated offset-delimited byte storage for [`gather_byte_runs`].
pub(super) enum ByteSource<'a, O: Offset + Scalar> {
    Binary(&'a BinaryValues<O>),
    Utf8(&'a Utf8Values<O>),
}

/// Validates `offsets` (length `len + 1`, non-negative, monotonic, and bounded
/// by `values.len()`) and wraps concatenated byte slices into an [`IrColumn`].
///
/// # Safety
///
/// When `is_utf8` is `true`, `values` over the active offset span must be valid
/// UTF-8 with every offset on a UTF-8 character boundary.
#[inline]
#[expect(
    unsafe_code,
    reason = "wraps caller-validated UTF-8 byte payloads without re-scanning UTF-8"
)]
unsafe fn build_bytes_column<O: GatherOffset>(
    is_utf8: bool,
    offsets: Vec<O>,
    values: RawBuf,
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, len)?;
    if is_utf8 {
        if offsets.as_slice()[len].as_usize() > values.len() {
            return Err(invalid());
        }
        // SAFETY: [caller] `offsets` is checked non-negative, monotonic,
        // `len + 1` elements long, and bounded by `values.len()`; caller
        // guarantees valid UTF-8 on every offset boundary over the span.
        let leaf = unsafe { Utf8Values::new_unchecked(offsets, values) };
        O::into_utf8_column(leaf, validity)
    } else {
        O::into_binary_column(BinaryValues::try_new(offsets, values)?, validity)
    }
}

/// Wraps validated view descriptors and backing slabs into `BinaryView` or `Utf8View`.
///
/// # Safety
///
/// All active descriptors in `views[offset..offset + len]` must satisfy
/// `BinaryViews` invariants, and `Utf8Views` invariants when `is_utf8`.
#[inline]
#[expect(
    unsafe_code,
    reason = "wraps caller-validated binary/UTF-8 view descriptors without re-scanning payloads"
)]
unsafe fn build_view_column(
    is_utf8: bool,
    views: IrBuf<u128>,
    buffers: Box<[RawBuf]>,
    offset: usize,
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    if is_utf8 {
        // SAFETY: [caller] active descriptors satisfy `Utf8Views` invariants.
        let leaf = unsafe { Utf8Views::new_unchecked(views, buffers, offset, len) };
        Ok(IrColumn::from_utf8_view(leaf, validity)?)
    } else {
        // SAFETY: [caller] active descriptors satisfy `BinaryViews` invariants.
        let leaf = unsafe { BinaryViews::new_unchecked(views, buffers, offset, len) };
        Ok(IrColumn::from_binary_view(leaf, validity)?)
    }
}

/// Copies byte rows selected by `runs` from a validated [`ByteSource`] in a
/// single iterator pass without re-validating UTF-8 payloads.
#[inline]
pub(super) fn gather_byte_runs<O: GatherOffset>(
    src: ByteSource<'_, O>,
    out_len: usize,
    runs: impl Iterator<Item = Range<usize>>,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let (is_utf8, src_offs, src_vals) = match src {
        ByteSource::Binary(b) => (false, b.offsets().as_slice(), b.values().as_bytes()),
        ByteSource::Utf8(u) => {
            let b = u.as_binary();
            (true, b.offsets().as_slice(), b.values().as_bytes())
        }
    };
    let mut offsets = Vec::new();
    reserve(&mut offsets, out_len.checked_add(1).ok_or_else(invalid)?)?;
    offsets.push(O::ZERO);
    let mut byte_spans = Vec::new();
    let mut total_bytes = 0usize;
    for run in runs {
        if run.start > run.end || run.end >= src_offs.len() {
            return Err(invalid());
        }
        let first = src_offs[run.start].as_usize();
        let last = src_offs[run.end].as_usize();
        total_bytes = total_bytes.checked_add(last - first).ok_or_else(invalid)?;
        if first != last {
            byte_spans.push(first..last);
        }
        let base = *offsets.last().expect("seeded with zero");
        for &raw in &src_offs[run.start + 1..=run.end] {
            offsets.push(base.checked_add_len(raw.as_usize() - first)?);
        }
    }
    if offsets.len() != out_len + 1 {
        return Err(invalid());
    }
    let mut values = Vec::<u8>::new();
    reserve(&mut values, total_bytes)?;
    for span in byte_spans {
        values.extend_from_slice(&src_vals[span]);
    }
    // SAFETY: [local] `values` concatenates exact UTF-8-aligned slices captured
    // from the validated source matching `offsets`, with padded slots absent.
    #[expect(
        unsafe_code,
        reason = "preserves UTF-8 validation across verbatim slice gather"
    )]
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

/// Gathers variable-length byte slices from validated source column spans
/// without re-validating UTF-8 payloads.
#[inline]
pub(super) fn gather_bytes<O: GatherOffset>(
    is_utf8: bool,
    spans: &[Span<'_>],
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let mut offsets = Vec::new();
    reserve(&mut offsets, len.checked_add(1).ok_or_else(invalid)?)?;
    offsets.push(O::ZERO);
    let mut total_bytes = 0usize;
    let mut slices: Vec<&[u8]> = Vec::new();
    reserve(&mut slices, spans.len())?;
    for span in spans {
        match span.source {
            Some((col, start)) => {
                let (src_offs, src_vals) =
                    O::bytes_parts(col.data(), is_utf8).ok_or_else(invalid)?;
                let range = append_list_offsets(src_offs, start, span.len, &mut offsets)?;
                if !range.is_empty() {
                    total_bytes = total_bytes.checked_add(range.len()).ok_or_else(invalid)?;
                    slices.push(&src_vals[range]);
                }
            }
            None => {
                let last = *offsets.last().expect("seeded with zero");
                offsets.resize(offsets.len() + span.len, last);
            }
        }
    }
    let mut values = Vec::<u8>::new();
    reserve(&mut values, total_bytes)?;
    for slice in slices {
        values.extend_from_slice(slice);
    }
    // SAFETY: [invariant] all slices and relative offsets come from validated
    // `IrColumn`s of the matching UTF-8/binary type, with padded slots empty.
    #[expect(
        unsafe_code,
        reason = "preserves UTF-8 validation across validated column span gather"
    )]
    unsafe {
        build_bytes_column(is_utf8, offsets, RawBuf::from_vec(values), len, validity)
    }
}

#[cold]
#[inline(never)]
fn insert_view_buf_index(
    old_idx: usize,
    buffers: &[RawBuf],
    remap: &mut [Option<u32>],
    out_bufs: &mut Vec<RawBuf>,
) -> Result<u32> {
    let buf = &buffers[old_idx];
    let bytes = buf.as_bytes();
    let key = (bytes.as_ptr(), bytes.len());
    let existing = out_bufs
        .iter()
        .enumerate()
        .rev()
        .take(16)
        .find(|(_, b)| {
            let b = b.as_bytes();
            (b.as_ptr(), b.len()) == key
        })
        .map(|(i, _)| i);
    let mapped = match existing {
        Some(i) => i as u32,
        None => {
            let next = checked_view_buf_index(out_bufs.len()).ok_or_else(|| {
                ParquetError::invalid_input("byte-view buffer count exceeds i32::MAX")
            })?;
            out_bufs.push(buf.clone());
            next
        }
    };
    remap[old_idx] = Some(mapped);
    Ok(mapped)
}

fn remap_views_spans(
    is_utf8: bool,
    spans: &[Span<'_>],
    len: usize,
) -> Result<(IrBuf<u128>, Box<[RawBuf]>)> {
    let mut out_views = Vec::<u128>::new();
    reserve(&mut out_views, len)?;
    let mut first_col: Option<&IrColumn> = None;
    let mut single_source = true;
    for span in spans {
        if let Some((col, _)) = span.source {
            match first_col {
                None => first_col = Some(col),
                Some(first) if std::ptr::eq(first, col) => {}
                Some(_) => {
                    single_source = false;
                    break;
                }
            }
        }
    }
    if single_source && let Some(col) = first_col {
        let (found_utf8, views, buffers) = view_parts(col.data()).ok_or_else(invalid)?;
        if found_utf8 != is_utf8 {
            return Err(invalid());
        }
        for span in spans {
            match span.source {
                Some((_, start)) => out_views.extend_from_slice(&views[start..start + span.len]),
                None => out_views.resize(out_views.len() + span.len, 0),
            }
        }
        return Ok((
            IrBuf::from_vec(out_views),
            buffers.to_vec().into_boxed_slice(),
        ));
    }
    let mut out_bufs: Vec<RawBuf> = Vec::new();
    // Cache each source column's dense buffer-index remap across all spans so
    // nested selective gathers do not rebuild it or rescan `out_bufs` per span.
    let mut sources: Vec<(*const IrColumn, Vec<Option<u32>>)> = Vec::new();
    for span in spans {
        let Some((col, start)) = span.source else {
            out_views.resize(out_views.len() + span.len, 0);
            continue;
        };
        if span.len == 0 {
            continue;
        }
        let (found_utf8, views, buffers) = view_parts(col.data()).ok_or_else(invalid)?;
        if found_utf8 != is_utf8 {
            return Err(invalid());
        }
        let slice = &views[start..start + span.len];
        if buffers.is_empty() {
            out_views.extend_from_slice(slice);
            continue;
        }
        let col_ptr = std::ptr::from_ref(col);
        let src_idx = if sources.last().is_some_and(|(p, _)| *p == col_ptr) {
            sources.len() - 1
        } else if let Some(idx) = sources.iter().position(|(p, _)| *p == col_ptr) {
            idx
        } else {
            let mut remap = Vec::new();
            reserve(&mut remap, buffers.len())?;
            remap.resize(buffers.len(), None);
            sources.push((col_ptr, remap));
            sources.len() - 1
        };
        let remap = &mut sources[src_idx].1;
        if let Some(valid) = col.mask() {
            for (i, &word) in slice.iter().enumerate() {
                if !valid.is_valid(start + i) {
                    out_views.push(0);
                    continue;
                }
                if word as u32 <= 12 {
                    out_views.push(word);
                    continue;
                }
                let old_idx = (word >> 64) as u32 as usize;
                let new_idx = match remap[old_idx] {
                    Some(mapped) => mapped,
                    None => insert_view_buf_index(old_idx, buffers, remap, &mut out_bufs)?,
                };
                let rebased = (word & !(u128::from(u32::MAX) << 64)) | (u128::from(new_idx) << 64);
                out_views.push(rebased);
            }
        } else {
            for &word in slice {
                if word as u32 <= 12 {
                    out_views.push(word);
                    continue;
                }
                let old_idx = (word >> 64) as u32 as usize;
                let new_idx = match remap[old_idx] {
                    Some(mapped) => mapped,
                    None => insert_view_buf_index(old_idx, buffers, remap, &mut out_bufs)?,
                };
                let rebased = (word & !(u128::from(u32::MAX) << 64)) | (u128::from(new_idx) << 64);
                out_views.push(rebased);
            }
        }
    }
    Ok((IrBuf::from_vec(out_views), out_bufs.into_boxed_slice()))
}

/// Gathers validated byte-view spans, remapping buffer indices across distinct
/// source columns and filling padded slots with empty inline descriptors.
#[inline]
pub(super) fn gather_view_spans(
    is_utf8: bool,
    spans: &[Span<'_>],
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let (views, buffers) = remap_views_spans(is_utf8, spans, len)?;
    if views.len() != len {
        return Err(invalid());
    }
    // SAFETY: [invariant] descriptors come from validated columns of matching
    // UTF-8/binary type with rebased non-negative buffer indices and length `len`.
    #[expect(
        unsafe_code,
        reason = "preserves validation across remapped view descriptors"
    )]
    unsafe {
        build_view_column(is_utf8, views, buffers, 0, len, validity)
    }
}

/// Copies validated view descriptors over `runs` from a single byte-view column
/// while retaining its backing buffer table intact.
#[inline]
pub(super) fn gather_view_runs(
    child: &IrColumn,
    is_utf8: bool,
    runs: &[Range<usize>],
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let (found_utf8, views, buffers) = view_parts(child.data()).ok_or_else(invalid)?;
    if found_utf8 != is_utf8 {
        return Err(invalid());
    }
    let mut out_views = Vec::<u128>::new();
    reserve(&mut out_views, len)?;
    for run in runs {
        out_views.extend_from_slice(&views[run.start..run.end]);
    }
    assert_eq!(out_views.len(), len);
    // SAFETY: [invariant] descriptors are verbatim copies from `child` of
    // matching UTF-8/binary type, retaining `buffers`, with checked `len`.
    #[expect(
        unsafe_code,
        reason = "preserves validation across verbatim view-run copies"
    )]
    unsafe {
        build_view_column(
            is_utf8,
            IrBuf::from_vec(out_views),
            buffers.to_vec().into_boxed_slice(),
            0,
            len,
            validity,
        )
    }
}

/// Copies verbatim view descriptors at `indices` from a validated byte-view
/// column while retaining its backing buffers.
#[inline]
pub(super) fn take_view_u16(
    col: &IrColumn,
    indices: &[u16],
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let (is_utf8, views, buffers) = view_parts(col.data()).ok_or_else(invalid)?;
    let mut out_views = Vec::<u128>::new();
    reserve(&mut out_views, indices.len())?;
    for &idx in indices {
        out_views.push(views[idx as usize]);
    }
    // SAFETY: [invariant] view words are copied verbatim from `col`, retaining its buffers.
    #[expect(
        unsafe_code,
        reason = "preserves validation across verbatim indexed view copies"
    )]
    unsafe {
        build_view_column(
            is_utf8,
            IrBuf::from_vec(out_views),
            buffers.to_vec().into_boxed_slice(),
            0,
            indices.len(),
            validity,
        )
    }
}

/// Compacts a validated byte-view leaf according to `mask` while preserving its
/// backing buffers and descriptor validation.
#[inline]
pub(super) fn compact_view_masked(
    leaf: ViewLeaf,
    mask: MaskSlice<'_>,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let (is_utf8, views, buffers, offset, len) = leaf.into_parts();
    if mask.len() != len {
        return Err(invalid_layout());
    }
    let out_len = mask.selected();
    let raw = compact_fixed_raw(views.into_raw(), 16, 4, offset, len, mask)?;
    let views = raw.try_into_typed::<u128>()?;
    // SAFETY: [invariant] selected view descriptors are verbatim subsets of `leaf`.
    #[expect(
        unsafe_code,
        reason = "preserves validation when compacting existing view descriptors"
    )]
    unsafe {
        build_view_column(is_utf8, views, buffers, 0, out_len, validity)
    }
}

/// Compacts a validated byte-view leaf across `runs` totaling `out_len` rows
/// while preserving its backing buffers and descriptor validation.
#[inline]
pub(super) fn compact_view_runs(
    leaf: ViewLeaf,
    runs: &[Range<usize>],
    out_len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let (is_utf8, views, buffers, offset, len) = leaf.into_parts();
    let raw = compact_runs_raw(views.into_raw(), 16, 4, offset, len, runs, out_len)?;
    let views = raw.try_into_typed::<u128>()?;
    // SAFETY: [invariant] selected view descriptors are verbatim subsets of `leaf`.
    #[expect(
        unsafe_code,
        reason = "preserves validation when compacting existing view descriptors"
    )]
    unsafe {
        build_view_column(is_utf8, views, buffers, 0, out_len, validity)
    }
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

fn alloc_uninit_runs_unit<U: Scalar>(
    src: &[u8],
    width: usize,
    runs: &[Range<usize>],
    out_len: usize,
) -> Result<RawBuf> {
    let out_bytes = out_len.checked_mul(width).ok_or_else(invalid_layout)?;
    let unit = size_of::<U>();
    if !out_bytes.is_multiple_of(unit) {
        return Err(invalid_layout());
    }
    let count = out_bytes / unit;
    let mut out = Vec::<U>::new();
    reserve(&mut out, count)?;
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    let mut written = 0usize;
    // SAFETY: [local] each run is copied only after `src.get` bounds it inside
    // `src` and its length is checked against the `out_bytes - written` bytes
    // left of the `out_bytes == count * size_of::<U>()` reserved in `out`,
    // which never overlaps `src`; `set_len` runs only once all `out_bytes`
    // are written.
    #[expect(
        unsafe_code,
        reason = "copies locally bounded fixed-width runs directly into uninitialized aligned output capacity"
    )]
    unsafe {
        for r in runs {
            let slice = src
                .get(r.start * width..r.end * width)
                .ok_or_else(invalid_layout)?;
            if slice.len() > out_bytes - written {
                return Err(invalid_layout());
            }
            std::ptr::copy_nonoverlapping(slice.as_ptr(), dst.add(written), slice.len());
            written += slice.len();
        }
        if written != out_bytes {
            return Err(invalid_layout());
        }
        out.set_len(count);
    }
    Ok(RawBuf::from_vec(out))
}

/// Units up to which [`try_compact_runs_inplace_unit`] moves a run with
/// element copies instead of a `memmove` call.
const SHORT_RUN_UNITS: usize = 4;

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
    assert!(
        offset
            .checked_add(len)
            .and_then(|n| n.checked_mul(lanes))
            .is_some_and(|n| n <= vec.len())
    );
    let mut dst = 0usize;
    for r in runs {
        let count = r.end - r.start;
        if count != 0 {
            let src = offset + r.start;
            debug_assert!(dst <= src);
            if dst != src {
                let (s, d, n) = (src * lanes, dst * lanes, count * lanes);
                if n <= SHORT_RUN_UNITS && d < s {
                    // Ascending element copies match `copy_within` when the
                    // destination starts first, without a `memmove` call.
                    for i in 0..n {
                        vec[d + i] = vec[s + i];
                    }
                } else {
                    vec.copy_within(s..s + n, d);
                }
            }
            dst += count;
        }
    }
    vec.truncate(out_len * lanes);
    Ok(RawBuf::from_vec(vec))
}

/// Compacts a fixed-width buffer across `runs` totaling `out_len` rows,
/// rewriting uniquely-owned monotonic buffers in place when dense enough.
#[inline]
pub(super) fn compact_runs_raw(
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
    let src = &raw.as_bytes()[offset * w..(offset + len) * w];
    match align_log2 {
        0 => alloc_uninit_runs_unit::<u8>(src, w, runs, out_len),
        1 => alloc_uninit_runs_unit::<u16>(src, w, runs, out_len),
        2 => alloc_uninit_runs_unit::<u32>(src, w, runs, out_len),
        3 => alloc_uninit_runs_unit::<u64>(src, w, runs, out_len),
        4 => alloc_uninit_runs_unit::<u128>(src, w, runs, out_len),
        _ => Err(invalid_layout()),
    }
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
    compact_inplace_bytes(U::as_pod_bytes_mut(&mut vec), width, offset, mask);
    vec.truncate(selected * (width / unit));
    Ok(RawBuf::from_vec(vec))
}

fn compact_aligned_kernel<T: CompactPrimitive + Scalar>(
    src_bytes: &[u8],
    len: usize,
    mask: MaskSlice<'_>,
) -> Result<Option<RawBuf>> {
    let Some(src) = T::try_from_pod_bytes(src_bytes) else {
        return Ok(None);
    };
    let mut out = Vec::<T>::new();
    let need = mask.selected().checked_add(8).ok_or_else(invalid_layout)?;
    out.try_reserve(need).map_err(|_| invalid_layout())?;
    let abs_bit = mask.bit_offset();
    if abs_bit.is_multiple_of(64) {
        let start = abs_bit / 64;
        let n_words = len.div_ceil(64);
        compact_by_mask(src, &mask.words()[start..start + n_words], &mut out);
    } else {
        let mut words = [0u64; 64];
        for (ci, chunk) in src.chunks(64 * 64).enumerate() {
            let base = ci * (64 * 64);
            let n_words = chunk.len().div_ceil(64);
            for (wi, slot) in words[..n_words].iter_mut().enumerate() {
                *slot = mask.word_at(base + wi * 64).0;
            }
            compact_by_mask(chunk, &words[..n_words], &mut out);
        }
    }
    Ok(Some(RawBuf::from_vec(out)))
}

/// Compacts a fixed-width buffer according to `mask`, rewriting uniquely-owned
/// allocations in place when dense enough.
#[inline]
pub(super) fn compact_fixed_raw(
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
    if mask.avg_run_len() < 8.0 && align_log2 <= w.trailing_zeros() as u8 {
        let fast = match w {
            1 => compact_aligned_kernel::<u8>(src, len, mask)?,
            2 => compact_aligned_kernel::<u16>(src, len, mask)?,
            4 => compact_aligned_kernel::<u32>(src, len, mask)?,
            8 => compact_aligned_kernel::<u64>(src, len, mask)?,
            _ => None,
        };
        if let Some(compacted) = fast {
            return Ok(compacted);
        }
    }
    build_aligned_raw(out_bytes, align_log2, |dst| {
        copy_selected_fixed(src, w, mask, dst);
        Ok(())
    })
}

/// Copies selected `U`-sized lanes from `src` to `dst` in ascending bit order.
///
/// # Safety
/// `src` and `dst` may point into disjoint buffers or derive from the same
/// mutable allocation provided `dst + out * size_of::<U>() <= src + idx *
/// size_of::<U>()` for every selected index `idx`, and both cover all addressed
/// lanes.
#[inline]
#[expect(
    unsafe_code,
    reason = "compacts scattered fixed-width lanes in place or out of place without per-bit bounds checks"
)]
unsafe fn copy_scattered_unaligned<U: Copy>(src: *const u8, chunks: &BitChunks<'_>, dst: *mut u8) {
    let w = size_of::<U>();
    let mut out = 0usize;
    let mut base = 0usize;
    for mut bits in chunks.iter_padded() {
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            // SAFETY: [caller] caller guarantees readable `src`, writable `dst`,
            // and non-clobbering ascending order.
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
/// `width` must be one of `1, 2, 4, 8, 16, 32`, and `src`/`dst` must satisfy
/// [`copy_scattered_unaligned`].
#[inline]
#[expect(
    unsafe_code,
    reason = "dispatches width-specialized unaligned fixed-lane compaction"
)]
unsafe fn dispatch_scattered(width: usize, src: *const u8, chunks: &BitChunks<'_>, dst: *mut u8) {
    // SAFETY: [caller] forwarded from entry-checked safe wrapper.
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
fn compact_inplace_runs(bytes: &mut [u8], width: usize, start: usize, mask: MaskSlice<'_>) {
    let mut dst = 0usize;
    for run in mask.iter_runs() {
        let src = start + run.start;
        let count = run.len();
        if dst != src && count != 0 {
            bytes.copy_within(src * width..(src + count) * width, dst * width);
        }
        dst += count;
    }
}

fn compact_inplace_bytes(bytes: &mut [u8], width: usize, start: usize, mask: MaskSlice<'_>) {
    assert!(
        start
            .checked_add(mask.len())
            .and_then(|n| n.checked_mul(width))
            .is_some_and(|n| n <= bytes.len())
    );
    if mask.avg_run_len() < 8.0 && matches!(width, 1 | 2 | 4 | 8 | 16 | 32) {
        let ptr = bytes.as_mut_ptr();
        with_mask_chunks(mask, |chunks| {
            // SAFETY: [local] both pointers derive from `ptr`, entry assertion
            // covers `(start + mask.len()) * width` bytes, and `out <= start + idx`.
            #[expect(
                unsafe_code,
                reason = "compacts scattered uniquely-owned fixed-width lanes in place"
            )]
            unsafe {
                dispatch_scattered(width, ptr.add(start * width).cast_const(), chunks, ptr);
            }
        });
    } else {
        compact_inplace_runs(bytes, width, start, mask);
    }
}

fn copy_selected_fixed(src: &[u8], width: usize, mask: MaskSlice<'_>, mut dst: &mut [u8]) {
    assert!(
        mask.len()
            .checked_mul(width)
            .is_some_and(|n| n <= src.len())
    );
    assert!(
        mask.selected()
            .checked_mul(width)
            .is_some_and(|n| n <= dst.len())
    );
    if mask.avg_run_len() >= 8.0 || !matches!(width, 1 | 2 | 4 | 8 | 16 | 32) {
        for run in mask.iter_runs() {
            let bytes = run.len() * width;
            let (slot, rest) = dst.split_at_mut(bytes);
            slot.copy_from_slice(&src[run.start * width..run.end * width]);
            dst = rest;
        }
        return;
    }
    with_mask_chunks(mask, |chunks| {
        // SAFETY: [local] `src` and `dst` are disjoint slices verified above to
        // cover `mask.len()` input lanes and `mask.selected()` output lanes.
        #[expect(
            unsafe_code,
            reason = "copies scattered fixed-width lanes without per-bit bounds checks"
        )]
        unsafe {
            dispatch_scattered(width, src.as_ptr(), chunks, dst.as_mut_ptr());
        }
    });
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
        // SAFETY: [invariant] no active descriptor exceeds 12 inline bytes.
        #[expect(
            unsafe_code,
            reason = "drops unused backing slabs when all active views are inline"
        )]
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
    // SAFETY: [invariant] every non-null long view references verbatim bytes
    // copied from `buffers`, inline views stay unchanged, and nulls are `0`.
    #[expect(
        unsafe_code,
        reason = "preserves validation across rewritten view backing buffers"
    )]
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
