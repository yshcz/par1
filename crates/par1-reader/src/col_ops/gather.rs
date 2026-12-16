//! Gather validated columnar spans and insert default/null padding over
//! [`par1_ir::IrColumn`] and [`par1_ir::IrData`].

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::{BitChunks, BitWordWriter};
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::column::Scalar;
use par1_ir::offset::{ListViewRanges, Offsets};
use par1_ir::schema::{DictKey, IrField, IrType as D, fixed_layout_of};
use par1_ir::values::{
    BinaryValues, BinaryViews, DictId, DictKeys, SharedDict, Utf8Values, Utf8Views,
    checked_view_buf_index,
};
use par1_ir::{BitBuilder, BitSlice, IrColumn, IrData, Offset, Validity};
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

/// Word-buffered bitmap accumulator preserving a verified set-bit count.
pub(crate) struct ValidityBuilder {
    writer: BitWordWriter<BitBuilder>,
}

impl ValidityBuilder {
    pub(crate) fn new(len: usize) -> Result<Self> {
        Ok(Self {
            writer: BitWordWriter::new(BitBuilder::try_with_capacity(len)?),
        })
    }

    #[inline]
    pub(crate) fn append(&mut self, word: u64, width: usize) {
        self.writer.push_bits(word, width as u32);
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
        for (word, width) in BitChunks::new(bytes, offset, len).iter_sized() {
            self.append(word, width);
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

    pub(crate) fn finish_raw(self) -> (RawBuf, usize, usize) {
        let (builder, ones) = self.writer.finish_with_count();
        let (bits, len) = builder.finish();
        let nulls = len
            - ones
                .verified()
                .expect("BitWordWriter produces verified count");
        (RawBuf::from_vec(bits), len, nulls)
    }

    pub(crate) fn finish_validity(self) -> Result<Option<Validity>> {
        Ok(self.writer.finish().finish_validity())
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
    mask: Option<BitSlice<'_>>,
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
    fn bytes_parts(data: &IrData, is_utf8: bool) -> Option<(&[Self], &[u8])>;
    fn list_parts(data: &IrData) -> Option<(&[Self], &IrColumn)>;
    fn list_view_parts(data: &IrData) -> Option<(&[Self], &[Self], &IrColumn)>;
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

    #[inline]
    fn bytes_parts(data: &IrData, is_utf8: bool) -> Option<(&[Self], &[u8])> {
        let bin = match (data, is_utf8) {
            (IrData::Binary(leaf), false) => leaf,
            (IrData::Utf8(leaf), true) => leaf.as_binary(),
            _ => return None,
        };
        Some((bin.offsets().as_slice(), bin.values().as_bytes()))
    }

    #[inline]
    fn list_parts(data: &IrData) -> Option<(&[Self], &IrColumn)> {
        match data {
            IrData::List { offsets, child } => Some((offsets.as_slice(), child.as_ref())),
            _ => None,
        }
    }

    #[inline]
    fn list_view_parts(data: &IrData) -> Option<(&[Self], &[Self], &IrColumn)> {
        match data {
            IrData::ListView { ranges, child } => {
                Some((ranges.offsets_slice(), ranges.sizes_slice(), child.as_ref()))
            }
            _ => None,
        }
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

    #[inline]
    fn bytes_parts(data: &IrData, is_utf8: bool) -> Option<(&[Self], &[u8])> {
        let bin = match (data, is_utf8) {
            (IrData::LargeBinary(leaf), false) => leaf,
            (IrData::LargeUtf8(leaf), true) => leaf.as_binary(),
            _ => return None,
        };
        Some((bin.offsets().as_slice(), bin.values().as_bytes()))
    }

    #[inline]
    fn list_parts(data: &IrData) -> Option<(&[Self], &IrColumn)> {
        match data {
            IrData::LargeList { offsets, child } => Some((offsets.as_slice(), child.as_ref())),
            _ => None,
        }
    }

    #[inline]
    fn list_view_parts(data: &IrData) -> Option<(&[Self], &[Self], &IrColumn)> {
        match data {
            IrData::LargeListView { ranges, child } => {
                Some((ranges.offsets_slice(), ranges.sizes_slice(), child.as_ref()))
            }
            _ => None,
        }
    }
}

/// Projects `BinaryView` or `Utf8View` storage as `(is_utf8, views, buffers)`.
#[inline]
pub(crate) fn view_parts(data: &IrData) -> Option<(bool, &[u128], &[RawBuf])> {
    match data {
        IrData::BinaryView(leaf) => Some((false, leaf.as_slice(), leaf.buffers())),
        IrData::Utf8View(leaf) => {
            let bin = leaf.as_binary();
            Some((true, bin.as_slice(), bin.buffers()))
        }
        _ => None,
    }
}

/// Copies validated offset-encoded byte runs yielded identically on each call
/// to `make_runs` into a rebased column of `out_len` rows.
///
/// # Safety
///
/// `src_offs` must be non-empty, monotonic, non-negative, and bounded by
/// `src_vals.len()`. `make_runs()` must yield identical runs on both passes,
/// totaling `out_len` rows with every endpoint `<= src_offs.len() - 1`. When
/// `is_utf8` is `true`, every addressed slot must be valid UTF-8.
pub(crate) unsafe fn gather_byte_runs<O, I>(
    is_utf8: bool,
    src_offs: &[O],
    src_vals: &[u8],
    out_len: usize,
    make_runs: impl Fn() -> I,
    validity: Option<Validity>,
) -> Result<IrColumn>
where
    O: GatherOffset,
    I: Iterator<Item = Range<usize>>,
{
    let mut offsets = Vec::new();
    reserve(&mut offsets, out_len.checked_add(1).ok_or_else(invalid)?)?;
    offsets.push(O::ZERO);
    let mut total_bytes = 0usize;
    for run in make_runs() {
        let first = src_offs[run.start].as_usize();
        let last = src_offs[run.end].as_usize();
        total_bytes = total_bytes.checked_add(last - first).ok_or_else(invalid)?;
        let base = *offsets.last().expect("seeded with zero");
        for &raw in &src_offs[run.start + 1..=run.end] {
            offsets.push(base.checked_add_len(raw.as_usize() - first)?);
        }
    }
    let mut values = Vec::<u8>::new();
    reserve(&mut values, total_bytes)?;
    for run in make_runs() {
        let first = src_offs[run.start].as_usize();
        let last = src_offs[run.end].as_usize();
        if first != last {
            values.extend_from_slice(&src_vals[first..last]);
        }
    }
    // SAFETY: `offsets` begins at zero, increases monotonically to `values.len()`,
    // and copies complete slots verbatim from a validated source column.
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

/// Copies verbatim list-view `(offset, size)` pairs for the rows covered by
/// `runs` (totaling `out_len` rows) while retaining `child`.
///
/// # Safety
///
/// Every range yielded by `runs` must be in bounds of `src_offsets` and
/// `src_sizes`, totaling `out_len` rows, and every addressed `(offset, size)`
/// pair must be non-negative with sum `<= child.len()`.
pub(crate) unsafe fn gather_list_view_runs<O: GatherOffset>(
    ty: &D,
    src_offsets: &[O],
    src_sizes: &[O],
    child: IrColumn,
    out_len: usize,
    runs: impl Iterator<Item = Range<usize>>,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let mut offsets = Vec::new();
    let mut sizes = Vec::new();
    reserve(&mut offsets, out_len)?;
    reserve(&mut sizes, out_len)?;
    for run in runs {
        offsets.extend_from_slice(&src_offsets[run.clone()]);
        sizes.extend_from_slice(&src_sizes[run]);
    }
    // SAFETY: every retained `(offset, size)` pair is verbatim from the validated source column.
    unsafe { build_list_view_column(ty, offsets, sizes, child, out_len, validity) }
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
    Ok(unsafe { IrColumn::from_dict_unchecked(keys, values, offset, len, validity) })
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
    // SAFETY: all slices and relative offsets come from validated `IrColumn`s
    // of the matching UTF-8/binary type, with padded slots given zero length.
    unsafe { build_bytes_column(is_utf8, offsets, RawBuf::from_vec(values), len, validity) }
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

#[cold]
#[inline(never)]
fn invalid_dict_merge() -> ParquetError {
    ParquetError::invalid_input("column layout or range does not match native concatenation")
}

#[cold]
#[inline(never)]
fn dict_key_overflow(key: usize) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!("Dictionary key {key} overflows key type"))
}

/// Largest non-negative index representable by `key`.
pub(crate) const fn dict_key_max(key: DictKey) -> u64 {
    match key {
        DictKey::I8 => i8::MAX as u64,
        DictKey::I16 => i16::MAX as u64,
        DictKey::I32 => i32::MAX as u64,
        DictKey::I64 => i64::MAX as u64,
        DictKey::U8 => u8::MAX as u64,
        DictKey::U16 => u16::MAX as u64,
        DictKey::U32 => u32::MAX as u64,
        DictKey::U64 => u64::MAX,
    }
}

#[inline]
unsafe fn write_dict_key(key: DictKey, ptr: *mut u8, value: u64) {
    // SAFETY: caller guarantees `ptr` is valid for `key.byte_width()` writable bytes.
    unsafe {
        match key {
            DictKey::I8 | DictKey::U8 => ptr.write(value as u8),
            DictKey::I16 | DictKey::U16 => ptr.cast::<u16>().write_unaligned(value as u16),
            DictKey::I32 | DictKey::U32 => ptr.cast::<u32>().write_unaligned(value as u32),
            DictKey::I64 | DictKey::U64 => ptr.cast::<u64>().write_unaligned(value),
        }
    }
}

fn try_merge_dicts(
    key: DictKey,
    value_ty: &D,
    ordered: bool,
    spans: &[Span<'_>],
    len: usize,
    validity: &mut Option<Validity>,
) -> Result<Option<IrColumn>> {
    let mut first_id: Option<DictId> = None;
    let mut all_shared = true;
    let mut dict_spans = Vec::with_capacity(spans.len());
    let mut bases = Vec::with_capacity(spans.len());
    let mut total_dict = 0usize;
    for span in spans {
        let (col, _) = span.source.ok_or_else(invalid_dict_merge)?;
        let IrData::Dict(dict) = col.data() else {
            return Err(invalid_dict_merge());
        };
        if dict.key_type() != key || dict.values().values().validate_type(value_ty).is_err() {
            return Err(invalid_dict_merge());
        }
        let id = dict.values().id();
        match first_id {
            None => first_id = Some(id),
            Some(prior) if prior != id => all_shared = false,
            Some(_) => {}
        }
        bases.push(total_dict);
        let vals = dict.values().values();
        dict_spans.push(Span {
            source: Some((vals, 0)),
            len: vals.len(),
        });
        total_dict = total_dict
            .checked_add(vals.len())
            .ok_or_else(invalid_dict_merge)?;
    }
    if all_shared {
        return Ok(None);
    }
    if ordered {
        return Err(invalid_dict_merge());
    }
    let (width, align_log2) = (key.byte_width(), key.align_log2());
    let w = width as usize;
    let max_key = dict_key_max(key);
    let total_bytes = len.checked_mul(w).ok_or_else(invalid_dict_merge)?;
    // SAFETY: loop initializes every `w`-byte lane for `0..len`.
    let keys_raw = unsafe {
        build_aligned_raw(total_bytes, align_log2, |mut dst| {
            for (span, &base) in spans.iter().zip(&bases) {
                let (col, start) = span.source.expect("checked above");
                let IrData::Dict(dict) = col.data() else {
                    unreachable!("checked above");
                };
                let keys = dict.keys_ref();
                let valid = col.mask();
                for i in 0..span.len {
                    let row = start + i;
                    let out_val = if valid.is_none_or(|m| m.is_valid(row)) {
                        let key_idx = keys.get_usize(row).ok_or_else(invalid_dict_merge)?;
                        let remapped = base.checked_add(key_idx).ok_or_else(invalid_dict_merge)?;
                        let as_u64 =
                            u64::try_from(remapped).map_err(|_| dict_key_overflow(remapped))?;
                        if as_u64 > max_key {
                            return Err(dict_key_overflow(remapped));
                        }
                        as_u64
                    } else {
                        0
                    };
                    write_dict_key(key, dst, out_val);
                    dst = dst.add(w);
                }
            }
            Ok(())
        })?
    };
    let merged_values = gather_inner(value_ty, false, &dict_spans, true)?;
    let shared = SharedDict::new(merged_values);
    // SAFETY: every non-null remapped key indexes into `merged_values`.
    Ok(Some(unsafe {
        build_dict_column(key, keys_raw, shared, 0, len, validity.take())?
    }))
}

fn gather_list<O: GatherOffset>(
    ty: &D,
    spans: &[Span<'_>],
    len: usize,
    validity: Option<Validity>,
    merge_dicts: bool,
) -> Result<IrColumn> {
    let child_field = container_child_field(ty)?;
    let mut offsets = Vec::new();
    reserve(&mut offsets, len.checked_add(1).ok_or_else(invalid)?)?;
    offsets.push(O::ZERO);
    let mut child_spans = Vec::new();
    for span in spans {
        match span.source {
            Some((col, start)) => {
                let (src_offs, child_col) = O::list_parts(col.data()).ok_or_else(invalid)?;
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
    let child = gather_inner(
        child_field.data_type(),
        !merge_dicts && child_field.is_nullable(),
        &child_spans,
        merge_dicts,
    )?;
    // SAFETY: rebased offsets remain monotonic and bounded by `child.len()`.
    unsafe { build_list_column(ty, offsets, child, len, validity) }
}

fn gather_list_view<O: GatherOffset>(
    ty: &D,
    spans: &[Span<'_>],
    len: usize,
    validity: Option<Validity>,
    merge_dicts: bool,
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
        let (src_offs, src_sizes, child_col) =
            O::list_view_parts(col.data()).ok_or_else(invalid)?;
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
    let child = gather_inner(
        child_field.data_type(),
        !merge_dicts && child_field.is_nullable(),
        &child_spans,
        merge_dicts,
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
    gather_inner(ty, nullable, spans, false)
}

/// Gathers rows in span order without padding, concatenating heterogeneous
/// unordered dictionary value tables and remapping keys when spans do not share
/// a [`SharedDict`].
pub(crate) fn gather_merging_dicts(ty: &D, spans: &[Span<'_>]) -> Result<IrColumn> {
    gather_inner(ty, false, spans, true)
}

fn gather_inner(ty: &D, nullable: bool, spans: &[Span<'_>], merge_dicts: bool) -> Result<IrColumn> {
    let len = validate_spans(spans)?;
    if len == 0 && spans.iter().all(|s| s.source.is_none()) {
        return Ok(IrColumn::empty_for_type(ty)?);
    }
    if matches!(ty, D::Null) {
        return Ok(IrColumn::from_null(len));
    }
    let mut validity = gather_validity(spans, len, nullable)?;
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
                        let IrData::Boolean { values: src, .. } = col.data() else {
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
        D::Dict {
            key,
            value,
            ordered,
        } => {
            if merge_dicts
                && let Some(merged) =
                    try_merge_dicts(*key, value, *ordered, spans, len, &mut validity)?
            {
                return Ok(merged);
            }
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
                            let IrData::Struct {
                                fields: children, ..
                            } = col.data()
                            else {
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
                out_children.push(gather_inner(
                    field.data_type(),
                    !merge_dicts && field.is_nullable(),
                    &child_spans,
                    merge_dicts,
                )?);
            }
            Ok(IrColumn::from_struct(out_children, 0, len, validity)?)
        }
        D::List(_) | D::Map(_) => gather_list::<i32>(ty, spans, len, validity, merge_dicts),
        D::LargeList(_) => gather_list::<i64>(ty, spans, len, validity, merge_dicts),
        D::ListView(_) => gather_list_view::<i32>(ty, spans, len, validity, merge_dicts),
        D::LargeListView(_) => gather_list_view::<i64>(ty, spans, len, validity, merge_dicts),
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
                            ..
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
                gather_inner(
                    field.data_type(),
                    !merge_dicts && field.is_nullable(),
                    &child_spans,
                    merge_dicts,
                )?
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

fn gather_validity_u16(mask: Option<BitSlice<'_>>, indices: &[u16]) -> Result<Option<Validity>> {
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

/// Gathers fixed-width rows at validated `indices` starting at element `offset`.
///
/// # Safety
///
/// Every index `idx` in `indices` must satisfy
/// `(offset + idx as usize + 1) * width as usize <= raw.len()`.
unsafe fn gather_fixed_buf(
    raw: &RawBuf,
    offset: usize,
    width: u32,
    align_log2: u8,
    indices: &[u16],
) -> Result<RawBuf> {
    let w = width as usize;
    let total_bytes = indices.len().checked_mul(w).ok_or_else(invalid)?;
    let data = &raw.as_bytes()[offset * w..];
    // SAFETY: caller guarantees `(idx + 1) * w <= data.len()` for every index.
    unsafe {
        build_aligned_raw(total_bytes, align_log2, |dst| {
            gather_fixed_u16_bytes(dst, data.as_ptr(), w, indices);
            Ok(())
        })
    }
}

/// Gathers variable-length byte slices at validated `indices`.
/// Gathers rows at strictly ascending `u16` positions from `col`, slicing
/// without copying payloads when `indices` forms a single contiguous run.
pub(crate) fn gather_u16_indices(col: &IrColumn, ty: &D, indices: &[u16]) -> Result<IrColumn> {
    let unit_runs = || {
        indices.iter().map(|&idx| {
            let i = idx as usize;
            i..i + 1
        })
    };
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
    if let Some((offs, sizes, child)) = i32::list_view_parts(col.data()) {
        let validity = gather_validity_u16(col.mask(), indices)?;
        // SAFETY: `indices` were validated strictly inside `col.len()`.
        return unsafe {
            gather_list_view_runs(
                ty,
                offs,
                sizes,
                child.clone(),
                indices.len(),
                unit_runs(),
                validity,
            )
        };
    }
    if let Some((offs, sizes, child)) = i64::list_view_parts(col.data()) {
        let validity = gather_validity_u16(col.mask(), indices)?;
        // SAFETY: `indices` were validated strictly inside `col.len()`.
        return unsafe {
            gather_list_view_runs(
                ty,
                offs,
                sizes,
                child.clone(),
                indices.len(),
                unit_runs(),
                validity,
            )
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
        // SAFETY: every index is `< col.len()`, so `(col.offset() + idx + 1) * width <= raw.len()`.
        let raw = unsafe { gather_fixed_buf(raw, col.offset(), width, align_log2, indices)? };
        return Ok(IrColumn::from_fixed(ty, raw, 0, indices.len(), validity)?);
    }
    if let Some((is_utf8, views, buffers)) = view_parts(col.data()) {
        let mut out_views = Vec::<u128>::new();
        reserve(&mut out_views, indices.len())?;
        for &idx in indices {
            out_views.push(views[idx as usize]);
        }
        // SAFETY: view words are copied verbatim from `col`, retaining its buffers.
        return unsafe {
            build_view_column(
                is_utf8,
                IrBuf::from_vec(out_views),
                buffers.to_vec().into_boxed_slice(),
                0,
                indices.len(),
                validity,
            )
        };
    }
    match col.data() {
        IrData::Boolean { values: bits, .. } => {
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
            // SAFETY: `indices` were validated strictly inside `col.len()`.
            unsafe {
                gather_byte_runs(
                    false,
                    leaf.offsets().as_slice(),
                    leaf.values().as_bytes(),
                    indices.len(),
                    unit_runs,
                    validity,
                )
            }
        }
        IrData::Utf8(leaf) => {
            let bin = leaf.as_binary();
            // SAFETY: `indices` were validated strictly inside `col.len()`.
            unsafe {
                gather_byte_runs(
                    true,
                    bin.offsets().as_slice(),
                    bin.values().as_bytes(),
                    indices.len(),
                    unit_runs,
                    validity,
                )
            }
        }
        IrData::LargeBinary(leaf) => {
            // SAFETY: `indices` were validated strictly inside `col.len()`.
            unsafe {
                gather_byte_runs(
                    false,
                    leaf.offsets().as_slice(),
                    leaf.values().as_bytes(),
                    indices.len(),
                    unit_runs,
                    validity,
                )
            }
        }
        IrData::LargeUtf8(leaf) => {
            let bin = leaf.as_binary();
            // SAFETY: `indices` were validated strictly inside `col.len()`.
            unsafe {
                gather_byte_runs(
                    true,
                    bin.offsets().as_slice(),
                    bin.values().as_bytes(),
                    indices.len(),
                    unit_runs,
                    validity,
                )
            }
        }
        IrData::Dict(dict) => {
            let key = dict.key_type();
            // SAFETY: every validated index fits within `dict`'s slice of `dict.keys()`.
            let keys_raw = unsafe {
                gather_fixed_buf(
                    dict.keys().as_raw(),
                    dict.offset(),
                    key.byte_width(),
                    key.align_log2(),
                    indices,
                )?
            };
            let shared = dict.values().clone();
            // SAFETY: keys and validity are copied at identical validated positions from `col`.
            unsafe { build_dict_column(key, keys_raw, shared, 0, indices.len(), validity) }
        }
        _ => unreachable!("null, fixed, and container variants handled above"),
    }
}
