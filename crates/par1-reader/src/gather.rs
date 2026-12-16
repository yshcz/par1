//! Gather validated columnar spans and insert default/null padding over
//! [`par1_ir::IrColumn`] and [`par1_ir::IrData`].

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::buffer::{AllocId, IrBuf, RawBuf};
use par1_ir::column::Scalar;
use par1_ir::offset::{ListViewRanges, Offsets};
use par1_ir::schema::{DictKey, IrField, IrType as D, fixed_layout_of};
use par1_ir::values::{
    BinaryValues, BinaryViews, DictKeys, Dictionary, SharedDict, Utf8Values, Utf8Views,
};
use par1_ir::{IrColumn, IrData, Mask, Offset, Validity};
use par1_kernel::bitpack::low_bits;

/// A contiguous slice of rows from a validated column, or `None` for padding.
#[derive(Clone, Copy)]
pub(crate) struct Span<'a> {
    pub(crate) source: Option<(&'a IrColumn, usize)>,
    pub(crate) len: usize,
}

#[cold]
#[inline(never)]
fn invalid() -> ParquetError {
    ParquetError::general("column layout or range does not match the gather")
}

#[cold]
#[inline(never)]
fn reserve_err(additional: usize, e: std::collections::TryReserveError) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "cannot allocate {additional} gathered values: {e}"
    ))
}

#[inline]
pub(crate) fn reserve<T>(values: &mut Vec<T>, additional: usize) -> Result<()> {
    values
        .try_reserve_exact(additional)
        .map_err(|e| reserve_err(additional, e))
}

/// Allocates a [`RawBuf`] of `byte_len` bytes aligned to `1 << align_log2` and
/// lets `fill` initialize every byte when `byte_len > 0`.
///
/// # Safety
///
/// Whenever `byte_len > 0` and `fill` returns `Ok(())`, `fill` must have
/// initialized all `byte_len` bytes starting at the pointer handed to it.
pub(crate) unsafe fn build_aligned_raw(
    byte_len: usize,
    align_log2: u8,
    fill: impl FnOnce(*mut u8) -> Result<()>,
) -> Result<RawBuf> {
    if byte_len == 0 {
        return Ok(RawBuf::empty());
    }
    macro_rules! alloc_unit {
        ($u:ty) => {{
            let unit = size_of::<$u>();
            if !byte_len.is_multiple_of(unit) {
                return Err(invalid());
            }
            let count = byte_len / unit;
            let mut buf = Vec::<$u>::new();
            reserve(&mut buf, count)?;
            fill(buf.as_mut_ptr().cast::<u8>())?;
            // SAFETY: caller initialized all `byte_len == count * size_of::<$u>()`
            // bytes, and `$u` is a padding-free scalar accepting all bit patterns.
            unsafe { buf.set_len(count) };
            Ok(RawBuf::from_vec(buf))
        }};
    }
    match align_log2 {
        0 => alloc_unit!(u8),
        1 => alloc_unit!(u16),
        2 => alloc_unit!(u32),
        3 => alloc_unit!(u64),
        4 => alloc_unit!(u128),
        _ => Err(invalid()),
    }
}

/// Reinterprets a typed buffer between two scalar types of matching layout.
#[inline]
#[cfg(test)]
pub(crate) fn reinterpret_values<T: Scalar, U: Scalar>(values: IrBuf<T>) -> IrBuf<U> {
    const {
        assert!(size_of::<T>() == size_of::<U>());
        assert!(align_of::<T>() == align_of::<U>());
    }
    match values.try_into_vec() {
        Ok(v) => {
            let mut v = std::mem::ManuallyDrop::new(v);
            // SAFETY: `Scalar` is sealed to padding-free types with all bit
            // patterns valid, and the const asserts ensure identical layout.
            IrBuf::from_vec(unsafe {
                Vec::from_raw_parts(v.as_mut_ptr().cast::<U>(), v.len(), v.capacity())
            })
        }
        Err(b) => b
            .into_byte_buf()
            .try_cast::<U>()
            .expect("matching scalar size and alignment"),
    }
}

/// Word-buffered bitmap accumulator tracking the exact cleared-bit count.
pub(crate) struct ValidityBuilder {
    bits: BitBufferBuilder,
    pending: u64,
    width: usize,
    nulls: usize,
}

impl ValidityBuilder {
    pub(crate) fn new(len: usize) -> Result<Self> {
        Ok(Self {
            bits: BitBufferBuilder::try_with_capacity(len)?,
            pending: 0,
            width: 0,
            nulls: 0,
        })
    }

    #[inline]
    pub(crate) fn append(&mut self, word: u64, width: usize) {
        let room = 64 - self.width;
        self.pending |= word << self.width;
        if width < room {
            self.width += width;
        } else {
            self.flush(64);
            self.pending = if width == room { 0 } else { word >> room };
            self.width = width - room;
        }
    }

    #[inline]
    fn flush(&mut self, width: usize) {
        self.nulls += width - self.pending.count_ones() as usize;
        self.bits.append_word(self.pending, width);
    }

    pub(crate) fn copy_bits(&mut self, bytes: &[u8], offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        if len <= 8 {
            let at = offset / 8;
            let shift = offset % 8;
            let mut word = u64::from(bytes[at]);
            if shift + len > 8 {
                word |= u64::from(bytes[at + 1]) << 8;
            }
            self.append((word >> shift) & low_bits(len as u32), len);
            return;
        }
        let chunks = par1_ir::bit::BitChunks::new(bytes, offset, len);
        for i in 0..chunks.chunk_len() {
            self.append(chunks.chunk(i), 64);
        }
        let rem = chunks.remainder_len();
        if rem != 0 {
            self.append(chunks.remainder_bits(), rem);
        }
    }

    pub(crate) fn fill(&mut self, mut len: usize, value: bool) {
        let word = if value { u64::MAX } else { 0 };
        while len >= 64 {
            self.append(word, 64);
            len -= 64;
        }
        if len != 0 {
            self.append(word & low_bits(len as u32), len);
        }
    }

    pub(crate) fn finish_raw(mut self) -> (RawBuf, usize, usize) {
        if self.width != 0 {
            self.flush(self.width);
        }
        let nulls = self.nulls;
        let (bits, len) = self.bits.finish();
        (RawBuf::from_vec(bits), len, nulls)
    }

    pub(crate) fn finish_validity(self) -> Result<Option<Validity>> {
        let (raw, len, nulls) = self.finish_raw();
        if nulls == 0 {
            return Ok(None);
        }
        // SAFETY: `nulls` counts every zero bit appended to `bits`.
        Ok(unsafe { Validity::with_null_count_unchecked(raw, 0, len, nulls)? })
    }
}

/// Gathers root validity across `spans`, marking absent (`None`) spans invalid
/// when `nullable` is `true` and valid placeholder slots when `false`.
pub(crate) fn gather_validity(
    spans: &[Span<'_>],
    len: usize,
    nullable: bool,
) -> Result<Option<Validity>> {
    if !spans.iter().any(|s| {
        s.source
            .map_or(nullable && s.len > 0, |(c, _)| c.validity().is_some())
    }) {
        return Ok(None);
    }
    let mut bits = ValidityBuilder::new(len)?;
    for span in spans {
        match span.source {
            Some((col, start)) => match col.mask() {
                Some(mask) => bits.copy_bits(mask.bytes(), mask.offset() + start, span.len),
                None => bits.fill(span.len, true),
            },
            None => bits.fill(span.len, !nullable),
        }
    }
    bits.finish_validity()
}

/// Gathers root validity from a single optional mask over `runs`.
pub(crate) fn gather_validity_runs(
    mask: Option<Mask<'_>>,
    runs: &[Range<usize>],
    len: usize,
) -> Result<Option<Validity>> {
    let Some(mask) = mask else {
        return Ok(None);
    };
    let mut bits = ValidityBuilder::new(len)?;
    for run in runs {
        bits.copy_bits(mask.bytes(), mask.offset() + run.start, run.len());
    }
    bits.finish_validity()
}

/// Signed list/byte offset integer supported by gather, compact, and coalesce.
pub(crate) trait GatherOffset: Offset + Scalar {
    fn from_len(len: usize) -> Result<Self>;
    fn checked_add_len(self, delta: usize) -> Result<Self>;
    fn max_usize() -> usize;
}

impl GatherOffset for i32 {
    #[inline]
    fn from_len(len: usize) -> Result<Self> {
        Self::try_from(len).map_err(|_| {
            ParquetError::invalid_input_fmt(format_args!("offset {len} exceeds i32::MAX"))
        })
    }

    #[inline]
    fn checked_add_len(self, delta: usize) -> Result<Self> {
        let sum = self
            .as_usize()
            .checked_add(delta)
            .ok_or_else(|| ParquetError::invalid_input("i32 offset overflow"))?;
        Self::from_len(sum)
    }

    #[inline]
    fn max_usize() -> usize {
        Self::MAX as usize
    }
}

impl GatherOffset for i64 {
    #[inline]
    fn from_len(len: usize) -> Result<Self> {
        Self::try_from(len).map_err(|_| {
            ParquetError::invalid_input_fmt(format_args!("offset {len} exceeds i64::MAX"))
        })
    }

    #[inline]
    fn checked_add_len(self, delta: usize) -> Result<Self> {
        let sum = self
            .as_usize()
            .checked_add(delta)
            .ok_or_else(|| ParquetError::invalid_input("i64 offset overflow"))?;
        Self::from_len(sum)
    }

    #[inline]
    fn max_usize() -> usize {
        Self::MAX as usize
    }
}

/// Rebased offsets and merged child source runs for list selection/compaction.
pub(crate) struct ListSelection<O> {
    pub(crate) offsets: Vec<O>,
    pub(crate) child_runs: Vec<Range<usize>>,
    pub(crate) child_len: usize,
}

/// Re-bases `source[start..=start + len]` onto the end of `out` (which must
/// already contain its leading offset) and returns the referenced source range.
pub(crate) fn append_list_offsets<O: GatherOffset>(
    source: &[O],
    start: usize,
    len: usize,
    out: &mut Vec<O>,
) -> Result<Range<usize>> {
    if len == 0 {
        return Ok(0..0);
    }
    let window = source.get(start..=start + len).ok_or_else(invalid)?;
    let first = window[0].as_usize();
    let last = window[len].as_usize();
    let base = *out.last().expect("offsets buffer seeded with zero");
    let _ = base.checked_add_len(last - first)?;
    for &raw in &window[1..] {
        out.push(base.checked_add_len(raw.as_usize() - first)?);
    }
    Ok(first..last)
}

/// Translates selected `runs` of a validated offset list into rebased offsets
/// starting at zero and coalesced child ranges.
pub(crate) fn list_ranges<O: GatherOffset>(
    source: &[O],
    child_len: usize,
    out_len: usize,
    runs: impl Iterator<Item = Range<usize>>,
) -> Result<ListSelection<O>> {
    let mut offsets = Vec::new();
    reserve(&mut offsets, out_len.checked_add(1).ok_or_else(invalid)?)?;
    offsets.push(O::ZERO);
    let mut child_runs: Vec<Range<usize>> = Vec::new();
    let mut total_child = 0usize;
    for run in runs {
        let range = append_list_offsets(source, run.start, run.len(), &mut offsets)?;
        if range.end > child_len {
            return Err(invalid());
        }
        if !range.is_empty() {
            total_child = total_child.checked_add(range.len()).ok_or_else(invalid)?;
            if let Some(prev) = child_runs.last_mut()
                && prev.end == range.start
            {
                prev.end = range.end;
            } else {
                child_runs.push(range);
            }
        }
    }
    Ok(ListSelection {
        offsets,
        child_runs,
        child_len: total_child,
    })
}

/// Wraps already-monotonic rebased byte offsets and concatenated byte slices
/// copied exclusively from validated columns into an [`IrColumn`].
///
/// # Safety
///
/// `offsets` must hold `len + 1` non-negative monotonic entries bounded by
/// `values.len()`. When `is_utf8` is `true`, `values` over the active span must
/// be valid UTF-8 with every offset on a UTF-8 character boundary.
pub(crate) unsafe fn build_bytes_column<O: par1_ir::Offset + Scalar>(
    is_utf8: bool,
    offsets: Vec<O>,
    values: RawBuf,
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let raw_offsets = IrBuf::from_vec(offsets).into_raw();
    // SAFETY: guaranteed by caller; `O::IS_LARGE` uniquely selects `i32` vs `i64`.
    unsafe {
        if O::IS_LARGE {
            let typed = raw_offsets.try_into_typed::<i64>()?;
            let offsets = Offsets::new_unchecked(typed, 0, len);
            if is_utf8 {
                Ok(IrColumn::from_large_utf8(
                    Utf8Values::new_unchecked(offsets, values),
                    validity,
                )?)
            } else {
                Ok(IrColumn::from_large_binary(
                    BinaryValues::new_unchecked(offsets, values),
                    validity,
                )?)
            }
        } else {
            let typed = raw_offsets.try_into_typed::<i32>()?;
            let offsets = Offsets::new_unchecked(typed, 0, len);
            if is_utf8 {
                Ok(IrColumn::from_utf8(
                    Utf8Values::new_unchecked(offsets, values),
                    validity,
                )?)
            } else {
                Ok(IrColumn::from_binary(
                    BinaryValues::new_unchecked(offsets, values),
                    validity,
                )?)
            }
        }
    }
}

/// Wraps validated view descriptors and backing slabs into `BinaryView` or `Utf8View`.
///
/// # Safety
///
/// All active descriptors in `views[offset..offset + len]` must satisfy
/// `BinaryViews` invariants, and `Utf8Views` invariants when `is_utf8`.
pub(crate) unsafe fn build_view_column(
    is_utf8: bool,
    views: IrBuf<u128>,
    buffers: Box<[RawBuf]>,
    offset: usize,
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    if is_utf8 {
        // SAFETY: guaranteed by caller.
        let leaf = unsafe { Utf8Views::new_unchecked(views, buffers, offset, len) };
        Ok(IrColumn::from_utf8_view(leaf, validity)?)
    } else {
        // SAFETY: guaranteed by caller.
        let leaf = unsafe { BinaryViews::new_unchecked(views, buffers, offset, len) };
        Ok(IrColumn::from_binary_view(leaf, validity)?)
    }
}

/// Wraps validated dictionary keys and shared dictionary values into an [`IrColumn`].
///
/// # Safety
///
/// Every non-null key in `offset..offset + len` of `keys` must decode as a
/// non-negative index strictly less than `values.len()`.
pub(crate) unsafe fn build_dict_column(
    key: DictKey,
    keys: RawBuf,
    values: SharedDict,
    offset: usize,
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let keys = DictKeys::from_raw(key, keys)?;
    // SAFETY: guaranteed by caller.
    let leaf = unsafe { Dictionary::new_unchecked(keys, values, offset, len, validity) };
    Ok(IrColumn::from_dict(leaf))
}

/// Wraps validated monotonic list offsets and child column into `List`,
/// `LargeList`, or `Map`.
///
/// # Safety
///
/// `offsets` must hold `len + 1` non-negative monotonic offsets bounded by `child.len()`.
pub(crate) unsafe fn build_list_column<O: GatherOffset>(
    ty: &D,
    offsets: Vec<O>,
    child: IrColumn,
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let raw_offsets = IrBuf::from_vec(offsets).into_raw();
    match ty {
        D::List(_) | D::Map(_) if !O::IS_LARGE => {
            let typed = raw_offsets.try_into_typed::<i32>()?;
            // SAFETY: guaranteed by caller; `!O::IS_LARGE` selects `i32`.
            let offsets = unsafe { Offsets::new_unchecked(typed, 0, len) };
            Ok(IrColumn::from_list(offsets, child, validity)?)
        }
        D::LargeList(_) if O::IS_LARGE => {
            let typed = raw_offsets.try_into_typed::<i64>()?;
            // SAFETY: guaranteed by caller; `O::IS_LARGE` selects `i64`.
            let offsets = unsafe { Offsets::new_unchecked(typed, 0, len) };
            Ok(IrColumn::from_large_list(offsets, child, validity)?)
        }
        _ => Err(invalid()),
    }
}

/// Wraps validated list-view offsets, sizes, and child column into `ListView`
/// or `LargeListView`.
///
/// # Safety
///
/// Every `(offsets[i], sizes[i])` pair must be non-negative with sum `<= child.len()`.
pub(crate) unsafe fn build_list_view_column<O: GatherOffset>(
    ty: &D,
    offsets: Vec<O>,
    sizes: Vec<O>,
    child: IrColumn,
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let child_len = child.len();
    match ty {
        D::ListView(_) if !O::IS_LARGE => {
            let offsets = IrBuf::from_vec(offsets)
                .into_raw()
                .try_into_typed::<i32>()
                .expect("matching offset width");

            let sizes = IrBuf::from_vec(sizes)
                .into_raw()
                .try_into_typed::<i32>()
                .expect("matching offset width");
            // SAFETY: guaranteed by caller.
            let ranges =
                unsafe { ListViewRanges::new_unchecked(offsets, sizes, 0, len, child_len) };
            Ok(IrColumn::from_list_view(ranges, child, validity)?)
        }
        D::LargeListView(_) if O::IS_LARGE => {
            let offsets = IrBuf::from_vec(offsets)
                .into_raw()
                .try_into_typed::<i64>()
                .expect("matching offset width");
            let sizes = IrBuf::from_vec(sizes)
                .into_raw()
                .try_into_typed::<i64>()
                .expect("matching offset width");
            // SAFETY: guaranteed by caller.
            let ranges =
                unsafe { ListViewRanges::new_unchecked(offsets, sizes, 0, len, child_len) };
            Ok(IrColumn::from_large_list_view(ranges, child, validity)?)
        }
        _ => Err(invalid()),
    }
}

/// Returns the child field descriptor for `List`, `LargeList`, `ListView`,
/// `LargeListView`, `FixedSizeList`, or `Map`.
pub(crate) fn container_child_field(ty: &D) -> Result<std::borrow::Cow<'_, IrField>> {
    match ty {
        D::List(f)
        | D::LargeList(f)
        | D::ListView(f)
        | D::LargeListView(f)
        | D::FixedSizeList(f, _) => Ok(std::borrow::Cow::Borrowed(f)),
        D::Map(map) => Ok(std::borrow::Cow::Owned(map.entries_field())),
        _ => Err(invalid()),
    }
}

/// Copies `count` elements of `width` bytes, skipping zero-width payloads cleanly.
#[inline]
unsafe fn copy_fixed_run(dst: *mut u8, src: *const u8, width: usize, count: usize) {
    let bytes = width * count;
    if bytes != 0 {
        // SAFETY: caller ensures `src` and `dst` cover `bytes` non-overlapping bytes.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, bytes) };
    }
}

/// Zero-fills `count` elements of `width` bytes, skipping zero-width payloads.
#[inline]
unsafe fn zero_fixed_run(dst: *mut u8, width: usize, count: usize) {
    let bytes = width * count;
    if bytes != 0 {
        // SAFETY: caller ensures `dst` covers `bytes` writable bytes.
        unsafe { std::ptr::write_bytes(dst, 0, bytes) };
    }
}

/// Gathers fixed-width elements across spans whose bounds have already been
/// checked via `validate_spans`.
unsafe fn gather_fixed_raw(
    width: u32,
    align_log2: u8,
    spans: &[Span<'_>],
    len: usize,
) -> Result<RawBuf> {
    let w = width as usize;
    let total_bytes = len.checked_mul(w).ok_or_else(invalid)?;
    if total_bytes == 0 {
        for span in spans {
            if let Some((col, _)) = span.source {
                match col.data().as_fixed_raw() {
                    Some((_, sw, sa)) if sw == width && sa == align_log2 => {}
                    _ => return Err(invalid()),
                }
            }
        }
        return Ok(RawBuf::empty());
    }
    // SAFETY: the loop writes `span.len * w` bytes for every span summing to `len * w`.
    unsafe {
        build_aligned_raw(total_bytes, align_log2, |mut dst| {
            for span in spans {
                match span.source {
                    Some((col, start)) => {
                        let Some((raw, sw, sa)) = col.data().as_fixed_raw() else {
                            return Err(invalid());
                        };
                        if sw != width || sa != align_log2 {
                            return Err(invalid());
                        }
                        let base = (col.offset() + start) * w;
                        copy_fixed_run(dst, raw.as_bytes().as_ptr().add(base), w, span.len);
                    }
                    None => zero_fixed_run(dst, w, span.len),
                }
                dst = dst.add(span.len * w);
            }
            Ok(())
        })
    }
}

fn gather_bytes<O: GatherOffset>(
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
                let (src_offs, src_vals) = match (col.data(), is_utf8, O::IS_LARGE) {
                    (IrData::Binary(leaf), false, false) => {
                        let o = leaf.offsets().as_slice();
                        // SAFETY: `!O::IS_LARGE`, so `O` is `i32`.
                        (
                            unsafe { std::slice::from_raw_parts(o.as_ptr().cast::<O>(), o.len()) },
                            leaf.values(),
                        )
                    }
                    (IrData::Utf8(leaf), true, false) => {
                        let o = leaf.offsets().as_slice();
                        // SAFETY: `!O::IS_LARGE`, so `O` is `i32`.
                        (
                            unsafe { std::slice::from_raw_parts(o.as_ptr().cast::<O>(), o.len()) },
                            leaf.values(),
                        )
                    }
                    (IrData::LargeBinary(leaf), false, true) => {
                        let o = leaf.offsets().as_slice();
                        // SAFETY: `O::IS_LARGE`, so `O` is `i64`.
                        (
                            unsafe { std::slice::from_raw_parts(o.as_ptr().cast::<O>(), o.len()) },
                            leaf.values(),
                        )
                    }
                    (IrData::LargeUtf8(leaf), true, true) => {
                        let o = leaf.offsets().as_slice();
                        // SAFETY: `O::IS_LARGE`, so `O` is `i64`.
                        (
                            unsafe { std::slice::from_raw_parts(o.as_ptr().cast::<O>(), o.len()) },
                            leaf.values(),
                        )
                    }
                    _ => return Err(invalid()),
                };
                let range = append_list_offsets(src_offs, start, span.len, &mut offsets)?;
                if !range.is_empty() {
                    total_bytes = total_bytes.checked_add(range.len()).ok_or_else(invalid)?;
                    slices.push(&src_vals.as_bytes()[range]);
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
    // SAFETY: all slices and relative offsets come from validated `IrColumn`s
    // of the matching UTF-8/binary type, with padded slots given zero length.
    unsafe { build_bytes_column(is_utf8, offsets, RawBuf::from_vec(values), len, validity) }
}

fn remap_views_spans(
    is_utf8: bool,
    spans: &[Span<'_>],
    len: usize,
) -> Result<(IrBuf<u128>, Box<[RawBuf]>)> {
    let mut out_views = Vec::<u128>::new();
    reserve(&mut out_views, len)?;
    let mut out_bufs: Vec<RawBuf> = Vec::new();
    let mut seen: Vec<((AllocId, usize, usize), u32)> = Vec::new();
    let mut remap: Vec<Option<u32>> = Vec::new();
    for span in spans {
        let Some((col, start)) = span.source else {
            out_views.resize(out_views.len() + span.len, 0);
            continue;
        };
        let (views, buffers) = match (col.data(), is_utf8) {
            (IrData::BinaryView(leaf), false) => (leaf.as_slice(), leaf.buffers()),
            (IrData::Utf8View(leaf), true) => (leaf.as_slice(), leaf.buffers()),
            _ => return Err(invalid()),
        };
        let slice = &views[start..start + span.len];
        if buffers.is_empty() {
            out_views.extend_from_slice(slice);
            continue;
        }
        let valid = col.mask();
        remap.clear();
        remap.resize(buffers.len(), None);
        for (i, &word) in slice.iter().enumerate() {
            if valid.is_some_and(|m| !m.is_valid(start + i)) {
                out_views.push(0);
                continue;
            }
            let v_len = word as u32;
            if v_len <= 12 {
                out_views.push(word);
                continue;
            }
            let old_idx = (word >> 64) as u32 as usize;
            let new_idx = if let Some(mapped) = remap[old_idx] {
                mapped
            } else {
                let buf = &buffers[old_idx];
                let key = (buf.alloc_id(), buf.offset(), buf.len());
                let mapped = if let Some(&(_, existing)) = seen.iter().find(|&&(k, _)| k == key) {
                    existing
                } else {
                    let next = i32::try_from(out_bufs.len()).map_err(|_| {
                        ParquetError::invalid_input("byte-view buffer count exceeds i32::MAX")
                    })? as u32;
                    out_bufs.push(buf.clone());
                    seen.push((key, next));
                    next
                };
                remap[old_idx] = Some(mapped);
                mapped
            };
            let rebased = (word & !(u128::from(u32::MAX) << 64)) | (u128::from(new_idx) << 64);
            out_views.push(rebased);
        }
    }
    Ok((IrBuf::from_vec(out_views), out_bufs.into_boxed_slice()))
}

fn gather_dict_keys_raw(
    key: DictKey,
    spans: &[Span<'_>],
    len: usize,
) -> Result<(RawBuf, Option<SharedDict>, bool)> {
    let (width, align_log2) = (key.byte_width(), key.align_log2());
    let w = width as usize;
    let total_bytes = len.checked_mul(w).ok_or_else(invalid)?;
    let mut shared: Option<&SharedDict> = None;
    let mut padding = false;
    for span in spans {
        match span.source {
            Some((col, _)) => {
                let IrData::Dict(dict) = col.data() else {
                    return Err(invalid());
                };
                if dict.key_type() != key {
                    return Err(invalid());
                }
                let sv = dict.values();
                if shared.is_some_and(|prev| prev.id() != sv.id()) {
                    return Err(invalid());
                }
                shared = Some(sv);
            }
            None => padding |= span.len > 0,
        }
    }
    // SAFETY: the loop initializes `span.len * w` bytes per span summing to `total_bytes`.
    let raw = unsafe {
        build_aligned_raw(total_bytes, align_log2, |mut dst| {
            for span in spans {
                match span.source {
                    Some((col, start)) => {
                        let IrData::Dict(dict) = col.data() else {
                            unreachable!("checked above");
                        };
                        let base = (dict.offset() + start) * w;
                        copy_fixed_run(
                            dst,
                            dict.keys().as_raw().as_bytes().as_ptr().add(base),
                            w,
                            span.len,
                        );
                    }
                    None => zero_fixed_run(dst, w, span.len),
                }
                dst = dst.add(span.len * w);
            }
            Ok(())
        })?
    };
    Ok((raw, shared.cloned(), padding))
}

fn gather_list<O: GatherOffset>(
    ty: &D,
    spans: &[Span<'_>],
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let child_field = container_child_field(ty)?;
    let mut offsets = Vec::new();
    reserve(&mut offsets, len.checked_add(1).ok_or_else(invalid)?)?;
    offsets.push(O::ZERO);
    let mut child_spans = Vec::new();
    for span in spans {
        match span.source {
            Some((col, start)) => {
                let (src_offs, child_col) = match (col.data(), O::IS_LARGE) {
                    (IrData::List { offsets, child }, false) => {
                        let o = offsets.as_slice();
                        // SAFETY: `!O::IS_LARGE`, so `O` is `i32`.
                        (
                            unsafe { std::slice::from_raw_parts(o.as_ptr().cast::<O>(), o.len()) },
                            child.as_ref(),
                        )
                    }
                    (IrData::LargeList { offsets, child }, true) => {
                        let o = offsets.as_slice();
                        // SAFETY: `O::IS_LARGE`, so `O` is `i64`.
                        (
                            unsafe { std::slice::from_raw_parts(o.as_ptr().cast::<O>(), o.len()) },
                            child.as_ref(),
                        )
                    }
                    _ => return Err(invalid()),
                };
                let range = append_list_offsets(src_offs, start, span.len, &mut offsets)?;
                if !range.is_empty() {
                    child_spans.push(Span {
                        source: Some((child_col, range.start)),
                        len: range.len(),
                    });
                }
            }
            None => {
                let last = *offsets.last().expect("seeded with zero");
                offsets.resize(offsets.len() + span.len, last);
            }
        }
    }
    let child = gather(
        child_field.data_type(),
        child_field.is_nullable(),
        &child_spans,
    )?;
    // SAFETY: rebased offsets remain monotonic and bounded by `child.len()`.
    unsafe { build_list_column(ty, offsets, child, len, validity) }
}

fn gather_list_view<O: GatherOffset>(
    ty: &D,
    spans: &[Span<'_>],
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let child_field = container_child_field(ty)?;
    let mut offsets = Vec::new();
    let mut sizes = Vec::new();
    reserve(&mut offsets, len)?;
    reserve(&mut sizes, len)?;
    let mut child_spans = Vec::new();
    let mut child_base = 0usize;
    for span in spans {
        if span.len == 0 {
            continue;
        }
        let Some((col, start)) = span.source else {
            offsets.resize(offsets.len() + span.len, O::ZERO);
            sizes.resize(sizes.len() + span.len, O::ZERO);
            continue;
        };
        let (src_offs, src_sizes, child_col) = match (col.data(), O::IS_LARGE) {
            (IrData::ListView { ranges, child }, false) => {
                let o = ranges.offsets_slice();
                let s = ranges.sizes_slice();
                // SAFETY: `!O::IS_LARGE`, so `O` is `i32`.
                unsafe {
                    (
                        std::slice::from_raw_parts(o.as_ptr().cast::<O>(), o.len()),
                        std::slice::from_raw_parts(s.as_ptr().cast::<O>(), s.len()),
                        child.as_ref(),
                    )
                }
            }
            (IrData::LargeListView { ranges, child }, true) => {
                let o = ranges.offsets_slice();
                let s = ranges.sizes_slice();
                // SAFETY: `O::IS_LARGE`, so `O` is `i64`.
                unsafe {
                    (
                        std::slice::from_raw_parts(o.as_ptr().cast::<O>(), o.len()),
                        std::slice::from_raw_parts(s.as_ptr().cast::<O>(), s.len()),
                        child.as_ref(),
                    )
                }
            }
            _ => return Err(invalid()),
        };
        let base_off = O::from_len(child_base)?;
        for i in start..start + span.len {
            let sz = src_sizes[i];
            if sz.as_usize() == 0 {
                offsets.push(O::ZERO);
                sizes.push(O::ZERO);
            } else {
                let new_off = base_off.checked_add_len(src_offs[i].as_usize())?;
                let _ = new_off.checked_add_len(sz.as_usize())?;
                offsets.push(new_off);
                sizes.push(sz);
            }
        }
        if !child_col.is_empty() {
            child_spans.push(Span {
                source: Some((child_col, 0)),
                len: child_col.len(),
            });
            child_base = child_base
                .checked_add(child_col.len())
                .ok_or_else(invalid)?;
        }
    }
    let child = gather(
        child_field.data_type(),
        child_field.is_nullable(),
        &child_spans,
    )?;
    // SAFETY: each non-empty view was rebased onto its copied child span.
    unsafe { build_list_view_column(ty, offsets, sizes, child, len, validity) }
}

/// Validates span row bounds and returns the total gathered row count.
pub(crate) fn validate_spans(spans: &[Span<'_>]) -> Result<usize> {
    let mut len = 0usize;
    for span in spans {
        len = len.checked_add(span.len).ok_or_else(invalid)?;
        if let Some((col, start)) = span.source
            && start
                .checked_add(span.len)
                .is_none_or(|end| end > col.len())
        {
            return Err(invalid());
        }
    }
    Ok(len)
}

/// Gathers rows in span order, filling `None` spans with null rows (when
/// `nullable`) or zero-initialized valid placeholders (when `!nullable`).
pub(crate) fn gather(ty: &D, nullable: bool, spans: &[Span<'_>]) -> Result<IrColumn> {
    let len = validate_spans(spans)?;
    if len == 0 && spans.iter().all(|s| s.source.is_none()) {
        return Ok(IrColumn::empty_for_type(ty)?);
    }
    if matches!(ty, D::Null) {
        return Ok(IrColumn::from_null(len));
    }
    let validity = gather_validity(spans, len, nullable)?;
    if let Some((width, align_log2)) = fixed_layout_of(ty) {
        // SAFETY: `validate_spans(spans)` already verified every span fits its
        // source column and sums to `len`.
        let raw = unsafe { gather_fixed_raw(width, align_log2, spans, len)? };
        return Ok(IrColumn::from_fixed(ty, raw, 0, len, validity)?);
    }
    match ty {
        D::Null => unreachable!(),
        D::Boolean => {
            let mut bits = ValidityBuilder::new(len)?;
            for span in spans {
                match span.source {
                    Some((col, start)) => {
                        let IrData::Boolean(src) = col.data() else {
                            return Err(invalid());
                        };
                        bits.copy_bits(src.as_slice(), col.offset() + start, span.len);
                    }
                    None => bits.fill(span.len, false),
                }
            }
            let (raw, out_len, _) = bits.finish_raw();
            Ok(IrColumn::from_bool(raw, 0, out_len, validity)?)
        }
        D::Binary => gather_bytes::<i32>(false, spans, len, validity),
        D::LargeBinary => gather_bytes::<i64>(false, spans, len, validity),
        D::Utf8 => gather_bytes::<i32>(true, spans, len, validity),
        D::LargeUtf8 => gather_bytes::<i64>(true, spans, len, validity),
        D::BinaryView | D::Utf8View => {
            let is_utf8 = ty.is_utf8();
            let (views, buffers) = remap_views_spans(is_utf8, spans, len)?;
            // SAFETY: descriptors come from validated columns of matching UTF-8/binary
            // type with rebased non-negative i32 buffer indices.
            unsafe { build_view_column(is_utf8, views, buffers, 0, len, validity) }
        }
        D::Dict { key, value, .. } => {
            let (keys_raw, shared, padding) = gather_dict_keys_raw(*key, spans, len)?;
            if shared
                .as_ref()
                .is_some_and(|sv| sv.values().validate_type(value).is_err())
            {
                return Err(invalid());
            }
            let needs_placeholder = padding && !nullable && len > 0;
            let values = match shared {
                Some(sv) if !sv.is_empty() || !needs_placeholder => sv,
                _ => {
                    let dict_col = if needs_placeholder {
                        IrColumn::filled_zeros(value, 1, false)?
                    } else {
                        IrColumn::empty_for_type(value)?
                    };
                    SharedDict::new(dict_col)
                }
            };
            // SAFETY: non-null source keys stayed valid against `values`, and
            // unmasked padding rows (`needs_placeholder`) index slot `0` of a
            // 1-slot placeholder value table.
            unsafe { build_dict_column(*key, keys_raw, values, 0, len, validity) }
        }
        D::Struct(fields) => {
            let mut out_children = Vec::with_capacity(fields.len());
            let mut child_spans = Vec::with_capacity(spans.len());
            for (idx, field) in fields.iter().enumerate() {
                child_spans.clear();
                for span in spans {
                    let source = match span.source {
                        Some((col, start)) => {
                            let IrData::Struct(children) = col.data() else {
                                return Err(invalid());
                            };
                            if children.len() != fields.len() {
                                return Err(invalid());
                            }
                            Some((&children[idx], col.offset() + start))
                        }
                        None => None,
                    };
                    child_spans.push(Span {
                        source,
                        len: span.len,
                    });
                }
                out_children.push(gather(
                    field.data_type(),
                    field.is_nullable(),
                    &child_spans,
                )?);
            }
            Ok(IrColumn::from_struct(out_children, 0, len, validity)?)
        }
        D::List(_) | D::Map(_) => gather_list::<i32>(ty, spans, len, validity),
        D::LargeList(_) => gather_list::<i64>(ty, spans, len, validity),
        D::ListView(_) => gather_list_view::<i32>(ty, spans, len, validity),
        D::LargeListView(_) => gather_list_view::<i64>(ty, spans, len, validity),
        D::FixedSizeList(field, size) => {
            let s = *size as usize;
            let child_len = len.checked_mul(s).ok_or_else(invalid)?;
            let mut child_spans = Vec::with_capacity(spans.len());
            for span in spans {
                let source = match span.source {
                    Some((col, start)) => {
                        let IrData::FixedSizeList {
                            size: col_size,
                            child,
                        } = col.data()
                        else {
                            return Err(invalid());
                        };
                        if col_size != size {
                            return Err(invalid());
                        }
                        Some((child.as_ref(), (col.offset() + start) * s))
                    }
                    None => None,
                };
                if s != 0 {
                    child_spans.push(Span {
                        source,
                        len: span.len * s,
                    });
                }
            }
            let child = if child_len == 0 {
                IrColumn::empty_for_type(field.data_type())?
            } else {
                gather(field.data_type(), field.is_nullable(), &child_spans)?
            };
            Ok(IrColumn::from_fixed_list(*size, child, 0, len, validity)?)
        }
        _ => Err(invalid()),
    }
}

/// Gathers disjoint or monotonic `runs` from a single validated child column,
/// keeping view buffer tables intact without remapping when possible.
pub(crate) fn gather_child(
    child: &IrColumn,
    field: &IrField,
    runs: &[Range<usize>],
    len: usize,
) -> Result<IrColumn> {
    if runs.is_empty() || len == 0 {
        return Ok(IrColumn::empty_for_type(field.data_type())?);
    }
    if runs.len() == 1 {
        let r = &runs[0];
        return Ok(child.slice(r.start, r.len())?);
    }
    let ty = field.data_type();
    let is_utf8 = ty.is_utf8();
    let view_parts = match (child.data(), is_utf8) {
        (IrData::BinaryView(leaf), false) => Some((leaf.as_slice(), leaf.buffers())),
        (IrData::Utf8View(leaf), true) => Some((leaf.as_slice(), leaf.buffers())),
        (IrData::BinaryView(_) | IrData::Utf8View(_), _) => return Err(invalid()),
        _ => None,
    };
    if let Some((views, buffers)) = view_parts {
        let mut out_views = Vec::<u128>::new();
        reserve(&mut out_views, len)?;
        for run in runs {
            out_views.extend_from_slice(&views[run.start..run.end]);
        }
        let validity = gather_validity_runs(child.mask(), runs, len)?;
        // SAFETY: descriptors are verbatim copies from `child` of matching UTF-8/binary
        // type, retaining `buffers`.
        return unsafe {
            build_view_column(
                is_utf8,
                IrBuf::from_vec(out_views),
                buffers.to_vec().into_boxed_slice(),
                0,
                len,
                validity,
            )
        };
    }
    let spans: Vec<Span<'_>> = runs
        .iter()
        .map(|r| Span {
            source: Some((child, r.start)),
            len: r.len(),
        })
        .collect();
    gather(ty, field.is_nullable(), &spans)
}

fn gather_validity_u16(mask: Option<Mask<'_>>, indices: &[u16]) -> Result<Option<Validity>> {
    let Some(mask) = mask else {
        return Ok(None);
    };
    let mut bits = ValidityBuilder::new(indices.len())?;
    for &idx in indices {
        bits.append(u64::from(mask.is_valid(idx as usize)), 1);
    }
    bits.finish_validity()
}

/// Copies elements at validated indices into `dst`, dispatching common fixed
/// element widths via unaligned-safe copies.
///
/// # Safety
///
/// `dst` must be valid for writes of `indices.len() * width` bytes within a
/// single allocation, `src` must be valid for reads of at least
/// `(max_index + 1) * width` bytes (for every index in `indices`) within a
/// single allocation, and the addressed read and write regions must not
/// overlap.
unsafe fn gather_fixed_u16_bytes(mut dst: *mut u8, src: *const u8, width: usize, indices: &[u16]) {
    macro_rules! copy_const {
        ($n:literal) => {
            for &idx in indices {
                // SAFETY: caller verified `src` and `dst` cover `$n` non-overlapping bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.add(idx as usize * $n), dst, $n);
                    dst = dst.add($n);
                }
            }
        };
    }
    match width {
        0 => {}
        1 => copy_const!(1),
        2 => copy_const!(2),
        4 => copy_const!(4),
        8 => copy_const!(8),
        16 => copy_const!(16),
        32 => copy_const!(32),
        w => {
            for &idx in indices {
                // SAFETY: caller verified `src` and `dst` cover `w` non-overlapping bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.add(idx as usize * w), dst, w);
                    dst = dst.add(w);
                }
            }
        }
    }
}

/// Gathers variable-length byte slices at validated `indices`.
///
/// # Safety
///
/// `src_offs` must be non-empty, contain non-negative monotonically
/// non-decreasing entries bounded by `src_vals.len()`, every `&idx` in
/// `indices` must be `< src_offs.len() - 1`, and when `is_utf8` is true every
/// addressed slot must be valid UTF-8.
unsafe fn gather_bytes_u16<O: GatherOffset>(
    is_utf8: bool,
    src_offs: &[O],
    src_vals: &[u8],
    indices: &[u16],
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let len = indices.len();
    let mut offsets = Vec::new();
    reserve(&mut offsets, len.checked_add(1).ok_or_else(invalid)?)?;
    offsets.push(O::ZERO);
    let mut total_bytes = 0usize;
    for &idx in indices {
        let i = idx as usize;
        let item_len = src_offs[i + 1].as_usize() - src_offs[i].as_usize();
        total_bytes = total_bytes.checked_add(item_len).ok_or_else(invalid)?;
        offsets.push(O::from_len(total_bytes)?);
    }
    let mut values = Vec::<u8>::new();
    reserve(&mut values, total_bytes)?;
    for &idx in indices {
        let i = idx as usize;
        let start = src_offs[i].as_usize();
        let end = src_offs[i + 1].as_usize();
        if start != end {
            values.extend_from_slice(&src_vals[start..end]);
        }
    }
    // SAFETY: `offsets` begins at zero, increases monotonically to `values.len()`,
    // and copies complete slots verbatim from a validated source column.
    unsafe { build_bytes_column(is_utf8, offsets, RawBuf::from_vec(values), len, validity) }
}

/// Gathers rows at strictly ascending `u16` positions from `col`, slicing
/// without copying payloads when `indices` forms a single contiguous run.
pub(crate) fn gather_u16_indices(col: &IrColumn, ty: &D, indices: &[u16]) -> Result<IrColumn> {
    if indices.is_empty() {
        return Ok(IrColumn::empty_for_type(ty)?);
    }
    let first = indices[0] as usize;
    let mut prev = first;
    let mut contiguous = true;
    for &idx in &indices[1..] {
        let cur = idx as usize;
        if cur <= prev {
            return Err(invalid());
        }
        contiguous &= cur == prev + 1;
        prev = cur;
    }
    if prev >= col.len() {
        return Err(invalid());
    }
    if contiguous {
        return Ok(col.slice(first, indices.len())?);
    }
    if matches!(col.data(), IrData::Null) {
        return Ok(IrColumn::from_null(indices.len()));
    }
    if matches!(
        col.data(),
        IrData::ListView { .. } | IrData::LargeListView { .. }
    ) {
        let validity = gather_validity_u16(col.mask(), indices)?;
        macro_rules! gather_lv {
            ($ranges:expr, $child:expr) => {{
                let src_offs = $ranges.offsets_slice();
                let src_sizes = $ranges.sizes_slice();
                let mut offsets = Vec::new();
                let mut sizes = Vec::new();
                reserve(&mut offsets, indices.len())?;
                reserve(&mut sizes, indices.len())?;
                for &idx in indices {
                    let i = idx as usize;
                    offsets.push(src_offs[i]);
                    sizes.push(src_sizes[i]);
                }
                // SAFETY: every `(offset, size)` pair is copied verbatim from `col`.
                unsafe {
                    build_list_view_column(
                        ty,
                        offsets,
                        sizes,
                        (**$child).clone(),
                        indices.len(),
                        validity,
                    )
                }
            }};
        }
        return match col.data() {
            IrData::ListView { ranges, child } => gather_lv!(ranges, child),
            IrData::LargeListView { ranges, child } => gather_lv!(ranges, child),
            _ => unreachable!(),
        };
    }
    if col.data().is_container() {
        let mut spans = Vec::new();
        let mut run_start = first;
        let mut run_len = 1usize;
        for &idx in &indices[1..] {
            let cur = idx as usize;
            if cur == run_start + run_len {
                run_len += 1;
            } else {
                spans.push(Span {
                    source: Some((col, run_start)),
                    len: run_len,
                });
                run_start = cur;
                run_len = 1;
            }
        }
        spans.push(Span {
            source: Some((col, run_start)),
            len: run_len,
        });
        return gather(ty, col.mask().is_some(), &spans);
    }
    let validity = gather_validity_u16(col.mask(), indices)?;
    if let Some((raw, width, align_log2)) = col.data().as_fixed_raw() {
        let w = width as usize;
        let total_bytes = indices.len().checked_mul(w).ok_or_else(invalid)?;
        let data = &raw.as_bytes()[col.offset() * w..];
        // SAFETY: every index is `< col.len()`, so `(idx + 1) * w <= data.len()`.
        let raw = unsafe {
            build_aligned_raw(total_bytes, align_log2, |dst| {
                gather_fixed_u16_bytes(dst, data.as_ptr(), w, indices);
                Ok(())
            })?
        };
        return Ok(IrColumn::from_fixed(ty, raw, 0, indices.len(), validity)?);
    }
    match col.data() {
        IrData::Null => Ok(IrColumn::from_null(indices.len())),
        IrData::Boolean(bits) => {
            let bytes = bits.as_slice();
            let bit_offset = col.offset();
            let mut out = ValidityBuilder::new(indices.len())?;
            for &idx in indices {
                let bit = bit_offset + idx as usize;
                out.append(u64::from((bytes[bit >> 3] >> (bit & 7)) & 1), 1);
            }
            let (raw, out_len, _) = out.finish_raw();
            Ok(IrColumn::from_bool(raw, 0, out_len, validity)?)
        }
        IrData::Binary(leaf) => {
            // SAFETY: `indices` are validated against `col.len()` and `leaf` is binary.
            unsafe {
                gather_bytes_u16(
                    false,
                    leaf.offsets().as_slice(),
                    leaf.values().as_bytes(),
                    indices,
                    validity,
                )
            }
        }
        IrData::Utf8(leaf) => {
            // SAFETY: `indices` are validated against `col.len()` and `leaf` is validated UTF-8.
            unsafe {
                gather_bytes_u16(
                    true,
                    leaf.offsets().as_slice(),
                    leaf.values().as_bytes(),
                    indices,
                    validity,
                )
            }
        }
        IrData::LargeBinary(leaf) => {
            // SAFETY: `indices` are validated against `col.len()` and `leaf` is binary.
            unsafe {
                gather_bytes_u16(
                    false,
                    leaf.offsets().as_slice(),
                    leaf.values().as_bytes(),
                    indices,
                    validity,
                )
            }
        }
        IrData::LargeUtf8(leaf) => {
            // SAFETY: `indices` are validated against `col.len()` and `leaf` is validated UTF-8.
            unsafe {
                gather_bytes_u16(
                    true,
                    leaf.offsets().as_slice(),
                    leaf.values().as_bytes(),
                    indices,
                    validity,
                )
            }
        }
        IrData::BinaryView(leaf) => {
            let views = leaf.as_slice();
            let mut out_views = Vec::<u128>::new();
            reserve(&mut out_views, indices.len())?;
            for &idx in indices {
                out_views.push(views[idx as usize]);
            }
            // SAFETY: view words are copied verbatim from `leaf`, retaining its buffers.
            unsafe {
                build_view_column(
                    false,
                    IrBuf::from_vec(out_views),
                    leaf.buffers().to_vec().into_boxed_slice(),
                    0,
                    indices.len(),
                    validity,
                )
            }
        }
        IrData::Utf8View(leaf) => {
            let views = leaf.as_slice();
            let mut out_views = Vec::<u128>::new();
            reserve(&mut out_views, indices.len())?;
            for &idx in indices {
                out_views.push(views[idx as usize]);
            }
            // SAFETY: view words are copied verbatim from `leaf`, retaining its buffers.
            unsafe {
                build_view_column(
                    true,
                    IrBuf::from_vec(out_views),
                    leaf.buffers().to_vec().into_boxed_slice(),
                    0,
                    indices.len(),
                    validity,
                )
            }
        }
        IrData::Dict(dict) => {
            let key = dict.key_type();
            let (width, align_log2) = (key.byte_width(), key.align_log2());
            let w = width as usize;
            let total_bytes = indices.len().checked_mul(w).ok_or_else(invalid)?;
            let key_bytes = &dict.keys().as_raw().as_bytes()[dict.offset() * w..];
            // SAFETY: every validated index satisfies `(idx + 1) * w <= key_bytes.len()`.
            let keys_raw = unsafe {
                build_aligned_raw(total_bytes, align_log2, |dst| {
                    gather_fixed_u16_bytes(dst, key_bytes.as_ptr(), w, indices);
                    Ok(())
                })?
            };
            let shared = dict.values().clone();
            // SAFETY: keys and validity are copied at identical validated positions from `col`.
            unsafe { build_dict_column(key, keys_raw, shared, 0, indices.len(), validity) }
        }
        _ => unreachable!("fixed and container variants handled above"),
    }
}
