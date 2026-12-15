//! Gather decoded values and insert padding without constructing arrays in an adapter.

use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{
    DayTime, Int256, IrColumn, IrData as C, IrNulls, MonthDayNano, Offsets, Scalar, Values,
};
use par1_ir::schema::{IntervalUnit, IrField, IrType as D};
use par1_ir::{Mask, Offset};
use par1_kernel::bitpack::low_bits;

/// A contiguous run of decoded rows, or of default padding rows.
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
fn reserve<T>(values: &mut Vec<T>, additional: usize) -> Result<()> {
    values
        .try_reserve_exact(additional)
        .map_err(|e| reserve_err(additional, e))
}

#[inline(never)]
pub(crate) fn shared_scalar_bytes(buffer: &[u8], size: usize, align: usize) -> Result<&[u8]> {
    if buffer.is_empty() {
        return Ok(&[]);
    }
    if (buffer.as_ptr() as usize).is_multiple_of(align) && buffer.len().is_multiple_of(size) {
        Ok(buffer)
    } else {
        Err(par1_ir::IrError::invalid("misaligned or partial shared scalars").into())
    }
}

#[inline]
pub(crate) fn values_scalar_bytes<T: Scalar>(values: &Values<T>) -> Result<&[u8]> {
    match values {
        Values::Owned(v) => Ok(T::as_bytes(v)),
        Values::Shared(b) => shared_scalar_bytes(b.bytes(), size_of::<T>(), align_of::<T>()),
    }
}

#[inline]
pub(crate) fn reinterpret_values<T: Scalar, U: Scalar>(values: Values<T>) -> Values<U> {
    const {
        assert!(size_of::<T>() == size_of::<U>());
        assert!(align_of::<T>() == align_of::<U>());
    }
    match values {
        Values::Owned(v) => {
            let mut v = std::mem::ManuallyDrop::new(v);
            // SAFETY: `Scalar` is sealed to padding-free types with all bit
            // patterns valid, and the const asserts ensure identical layout.
            Values::Owned(unsafe {
                Vec::from_raw_parts(v.as_mut_ptr().cast::<U>(), v.len(), v.capacity())
            })
        }
        Values::Shared(b) => Values::Shared(b),
    }
}

pub(crate) fn null_count(column: &IrColumn) -> usize {
    match column.data() {
        C::Null => column.len(),
        C::Dictionary { keys, .. } => {
            let outer = column.nulls().map(IrNulls::mask);
            let keys = keys.nulls().map(|n| {
                n.mask()
                    .window(column.offset(), column.len())
                    .expect("dictionary window fits its keys")
            });
            match (outer, keys) {
                (Some(a), Some(b)) => {
                    column.len()
                        - words(a)
                            .zip(words(b))
                            .take(column.len().div_ceil(64))
                            .map(|(a, b)| (a & b).count_ones() as usize)
                            .sum::<usize>()
                }
                (Some(n), None) | (None, Some(n)) => n.null_count(),
                (None, None) => 0,
            }
        }
        _ => column.nulls().map_or(0, IrNulls::null_count),
    }
}

fn words(mask: Mask<'_>) -> impl Iterator<Item = u64> + '_ {
    let chunks = BitChunks::new(mask.bytes(), mask.offset(), mask.len());
    (0..mask.len().div_ceil(64)).map(move |i| {
        if i < chunks.chunk_len() {
            chunks.chunk(i)
        } else {
            chunks.remainder_bits()
        }
    })
}

/// Copies and counts validity together. Short source spans share a pending
/// output word instead of each growing and updating the bitmap builder.
struct Validity {
    bits: BitBufferBuilder,
    pending: u64,
    width: usize,
    nulls: usize,
}

impl Validity {
    fn new(len: usize) -> Result<Self> {
        Ok(Self {
            bits: BitBufferBuilder::try_with_capacity(len)?,
            pending: 0,
            width: 0,
            nulls: 0,
        })
    }

    fn append(&mut self, word: u64, width: usize) {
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

    fn flush(&mut self, width: usize) {
        self.nulls += width - self.pending.count_ones() as usize;
        self.bits.append_word(self.pending, width);
    }

    // The source run has already been checked against its column's window.
    fn copy(&mut self, mask: Mask<'_>, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        let offset = mask.offset() + start;
        let bytes = mask.bytes();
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
        let chunks = BitChunks::new(bytes, offset, len);
        for word in &chunks {
            self.append(word, 64);
        }
        let tail = chunks.remainder_len();
        if tail != 0 {
            self.append(chunks.remainder_bits(), tail);
        }
    }

    fn fill(&mut self, len: usize, valid: bool) {
        for start in (0..len).step_by(64) {
            let width = (len - start).min(64);
            self.append(if valid { low_bits(width as u32) } else { 0 }, width);
        }
    }

    fn finish(mut self) -> Result<Option<IrNulls>> {
        if self.width > 0 {
            self.flush(self.width);
        }
        if self.nulls == 0 {
            return Ok(None);
        }
        let (bits, len) = self.bits.finish();
        Ok(Some(IrNulls::new(
            Values::Owned(bits),
            0,
            len,
            Some(self.nulls),
        )?))
    }
}

pub(crate) fn gather_validity(
    spans: &[Span<'_>],
    len: usize,
    nullable: bool,
) -> Result<Option<IrNulls>> {
    if !spans
        .iter()
        .any(|s| s.source.map_or(nullable, |(c, _)| c.nulls().is_some()))
    {
        return Ok(None);
    }
    let mut bits = Validity::new(len)?;
    for span in spans {
        match span.source {
            Some((column, start)) => match column.nulls() {
                Some(nulls) => bits.copy(nulls.mask(), start, span.len),
                None => bits.fill(span.len, true),
            },
            None => bits.fill(span.len, !nullable),
        }
    }
    bits.finish()
}

#[derive(Clone, Copy)]
enum ScalarTag {
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float16,
    Float32,
    Float64,
    Decimal128,
    Decimal256,
    YearMonth,
    DayTime,
    MonthDayNano,
}

#[inline(never)]
fn scalar_column_bytes(data: &C, tag: ScalarTag) -> Result<&[u8]> {
    match (tag, data) {
        (ScalarTag::Int8, C::Int8(v)) => values_scalar_bytes(v),
        (ScalarTag::Int16, C::Int16(v)) => values_scalar_bytes(v),
        (ScalarTag::Int32, C::Int32(v)) => values_scalar_bytes(v),
        (ScalarTag::Int64, C::Int64(v)) => values_scalar_bytes(v),
        (ScalarTag::UInt8, C::UInt8(v)) => values_scalar_bytes(v),
        (ScalarTag::UInt16, C::UInt16(v)) => values_scalar_bytes(v),
        (ScalarTag::UInt32, C::UInt32(v)) => values_scalar_bytes(v),
        (ScalarTag::UInt64, C::UInt64(v)) => values_scalar_bytes(v),
        (ScalarTag::Float16, C::Float16(v)) => values_scalar_bytes(v),
        (ScalarTag::Float32, C::Float32(v)) => values_scalar_bytes(v),
        (ScalarTag::Float64, C::Float64(v)) => values_scalar_bytes(v),
        (ScalarTag::Decimal128, C::Decimal128(v)) => values_scalar_bytes(v),
        (ScalarTag::Decimal256, C::Decimal256(v)) => values_scalar_bytes(v),
        (ScalarTag::YearMonth, C::YearMonth(v)) => values_scalar_bytes(v),
        (ScalarTag::DayTime, C::DayTime(v)) => values_scalar_bytes(v),
        (ScalarTag::MonthDayNano, C::MonthDayNano(v)) => values_scalar_bytes(v),
        _ => Err(invalid()),
    }
}

/// SAFETY: `dst` must be writable for `total_len * width` bytes where
/// `total_len` is the sum of `span.len` across `spans`, and every `ScalarTag`
/// type must have all-zero `Default` representation.
#[inline(never)]
unsafe fn gather_scalar_bytes(
    spans: &[Span<'_>],
    tag: ScalarTag,
    width: usize,
    mut dst: *mut u8,
) -> Result<()> {
    for span in spans {
        let byte_len = span.len.checked_mul(width).ok_or_else(invalid)?;
        if let Some((column, start)) = span.source {
            let bytes = scalar_column_bytes(column.data(), tag)?;
            let start_b = (column.offset() + start)
                .checked_mul(width)
                .ok_or_else(invalid)?;
            let end_b = start_b.checked_add(byte_len).ok_or_else(invalid)?;
            let src = bytes.get(start_b..end_b).ok_or_else(invalid)?;
            // SAFETY: `dst` has room for `byte_len` bytes and is a fresh allocation.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, byte_len) };
        } else {
            // SAFETY: every sealed `Scalar` uses all-zero bytes for `Default`.
            unsafe { std::ptr::write_bytes(dst, 0, byte_len) };
        }
        // SAFETY: `dst` stays within the reserved output buffer.
        dst = unsafe { dst.add(byte_len) };
    }
    Ok(())
}

#[inline(never)]
fn gather_scalar_values<U: Scalar>(
    spans: &[Span<'_>],
    len: usize,
    tag: ScalarTag,
) -> Result<Values<U>> {
    let mut out = Vec::<U>::new();
    reserve(&mut out, len)?;
    // SAFETY: `out` has capacity for at least `len` elements of `U`, and all
    // sealed `Scalar` types use all-zero bytes for `Default`.
    unsafe {
        gather_scalar_bytes(spans, tag, size_of::<U>(), out.as_mut_ptr().cast::<u8>())?;
        out.set_len(len);
    }
    Ok(Values::Owned(out))
}

pub(crate) trait GatherOffset: Offset + Scalar {
    fn values(offsets: &Offsets) -> Result<&[Self]>;

    fn checked_usize(self) -> Result<usize>;
}

macro_rules! gather_offset {
    ($ty:ty, $variant:ident) => {
        impl GatherOffset for $ty {
            fn values(offsets: &Offsets) -> Result<&[Self]> {
                let Offsets::$variant(values) = offsets else {
                    return Err(invalid());
                };
                Ok(values.as_slice()?)
            }

            fn checked_usize(self) -> Result<usize> {
                usize::try_from(self).map_err(|_| invalid())
            }
        }
    };
}

gather_offset!(i32, I32);
gather_offset!(i64, I64);

struct BinarySource<'a, O> {
    offsets: &'a [O],
    first: usize,
    data: &'a [u8],
}

fn binary_source<O: GatherOffset>(span: Span<'_>) -> Result<Option<BinarySource<'_, O>>> {
    let Some((column, start)) = span.source else {
        return Ok(None);
    };
    let C::Binary { offsets, values } = column.data() else {
        return Err(invalid());
    };
    let start = column.offset() + start;
    let offsets = O::values(offsets)?
        .get(start..=start + span.len)
        .ok_or_else(invalid)?;
    let first = offsets[0].checked_usize()?;
    let last = offsets[span.len].checked_usize()?;
    let data = values.bytes().get(first..last).ok_or_else(invalid)?;
    Ok(Some(BinarySource {
        offsets,
        first,
        data,
    }))
}

fn binary<O: GatherOffset>(spans: &[Span<'_>], len: usize) -> Result<(Vec<O>, Values<u8>)> {
    let mut total = 0usize;
    for &span in spans {
        if let Some(source) = binary_source::<O>(span)? {
            total = total.checked_add(source.data.len()).ok_or_else(invalid)?;
        }
    }
    O::try_from_usize(total)?;
    let mut values = Vec::new();
    reserve(&mut values, total)?;
    let mut offsets = Vec::new();
    reserve(&mut offsets, len.checked_add(1).ok_or_else(invalid)?)?;
    offsets.push(O::ZERO);
    for &span in spans {
        let base = values.len();
        if let Some(BinarySource {
            offsets: source_offsets,
            first,
            data,
        }) = binary_source::<O>(span)?
        {
            values.extend_from_slice(data);
            append_rebased_offsets(
                &mut offsets,
                source_offsets,
                &source_offsets[1..],
                first,
                base,
            )?;
        } else {
            offsets.resize(offsets.len() + span.len, O::usize_as(base));
        }
    }
    Ok((offsets, Values::Owned(values)))
}

/// Checks signed offsets as they are rebased, without a branch per value.
fn append_rebased_offsets<O: GatherOffset>(
    out: &mut Vec<O>,
    source: &[O],
    entries: &[O],
    first: usize,
    base: usize,
) -> Result<()> {
    let mut previous = source[0];
    let last = source[source.len() - 1];
    let mut valid = true;
    out.extend(entries.iter().map(|&offset| {
        valid &= (previous <= offset) & (offset <= last);
        previous = offset;
        // Checked endpoints guarantee that valid offsets fit. Invalid
        // offsets may wrap here, but are never returned to the caller.
        O::usize_as(base.wrapping_add(offset.as_usize().wrapping_sub(first)))
    }));
    if valid { Ok(()) } else { Err(invalid()) }
}

/// Gathers views with shared backing buffers, reusing each referenced buffer.
fn views(spans: &[Span<'_>], len: usize) -> Result<C> {
    let mut views = Vec::new();
    reserve(&mut views, len)?;
    let mut buffers = Vec::new();
    // Find a source once per span, not once per view. Each source's old
    // indices then address its own dense remapping table.
    let mut sources: Vec<(&IrColumn, Vec<Option<u32>>)> = Vec::new();
    for &span in spans {
        let Some((column, start)) = span.source else {
            views.resize(views.len() + span.len, 0);
            continue;
        };
        let C::View {
            views: source_views,
            buffers: source,
        } = column.data()
        else {
            return Err(invalid());
        };
        let start = column.offset() + start;
        let source_views = source_views
            .as_slice()?
            .get(start..start + span.len)
            .ok_or_else(invalid)?;
        let index = sources
            .iter()
            .position(|(prior, _)| std::ptr::eq(*prior, column))
            .unwrap_or(sources.len());
        if index == sources.len() {
            let mut remap = Vec::new();
            reserve(&mut remap, source.len())?;
            remap.resize(source.len(), None);
            sources.push((column, remap));
        }
        let map = &mut sources[index].1;
        for &view in source_views {
            if view as u32 <= 12 {
                views.push(view);
                continue;
            }
            let old = (view >> 64) as u32 as usize;
            let slot = map.get_mut(old).ok_or_else(invalid)?;
            let new = match *slot {
                Some(new) => new,
                None => {
                    let new = u32::try_from(buffers.len()).map_err(|_| invalid())?;
                    buffers.push(source[old].clone_shared()?);
                    *slot = Some(new);
                    new
                }
            };
            views.push((view & !(u128::from(u32::MAX) << 64)) | (u128::from(new) << 64));
        }
    }
    Ok(C::View {
        views: Values::Owned(views),
        buffers,
    })
}

fn fixed_binary(spans: &[Span<'_>], len: usize, width: usize) -> Result<C> {
    let total = len.checked_mul(width).ok_or_else(invalid)?;
    let mut out = Vec::new();
    reserve(&mut out, total)?;
    for span in spans {
        let bytes = span.len * width;
        if let Some((column, start)) = span.source {
            let C::FixedSizeBinary {
                values,
                width: actual,
            } = column.data()
            else {
                return Err(invalid());
            };
            if *actual != width {
                return Err(invalid());
            }
            let start = (column.offset() + start) * width;
            out.extend_from_slice(
                values
                    .bytes()
                    .get(start..start + bytes)
                    .ok_or_else(invalid)?,
            );
        } else {
            out.resize(out.len() + bytes, 0);
        }
    }
    Ok(C::FixedSizeBinary {
        width,
        values: Values::Owned(out),
    })
}

fn structure(fields: &[IrField], spans: &[Span<'_>]) -> Result<C> {
    let mut children = Vec::with_capacity(fields.len());
    for (index, field) in fields.iter().enumerate() {
        let mut child_spans = Vec::new();
        reserve(&mut child_spans, spans.len())?;
        for &span in spans {
            let source = if let Some((column, start)) = span.source {
                let C::Struct(children) = column.data() else {
                    return Err(invalid());
                };
                Some((
                    children.get(index).ok_or_else(invalid)?,
                    column.offset() + start,
                ))
            } else {
                None
            };
            child_spans.push(Span {
                source,
                len: span.len,
            });
        }
        children.push(gather(
            field.data_type(),
            field.is_nullable(),
            &child_spans,
        )?);
    }
    Ok(C::Struct(children))
}

fn fixed_list(field: &IrField, size: usize, spans: &[Span<'_>]) -> Result<C> {
    let mut child_spans = Vec::new();
    reserve(&mut child_spans, spans.len())?;
    for &span in spans {
        let source = if let Some((column, start)) = span.source {
            let C::FixedSizeList {
                child,
                size: actual,
            } = column.data()
            else {
                return Err(invalid());
            };
            if *actual != size {
                return Err(invalid());
            }
            let start = (column.offset() + start)
                .checked_mul(size)
                .ok_or_else(invalid)?;
            Some((child.as_ref(), start))
        } else {
            None
        };
        child_spans.push(Span {
            source,
            len: span.len.checked_mul(size).ok_or_else(invalid)?,
        });
    }
    let child = gather(field.data_type(), field.is_nullable(), &child_spans)?;
    Ok(C::FixedSizeList {
        size,
        child: Box::new(child),
    })
}

fn list<O: GatherOffset>(
    field: &IrField,
    view: bool,
    spans: &[Span<'_>],
    len: usize,
    offsets_type: impl Fn(Vec<O>) -> Offsets,
) -> Result<C> {
    let mut child_spans: Vec<Span<'_>> = Vec::new();
    let mut offsets = Vec::new();
    let mut sizes = Vec::new();
    reserve(
        &mut offsets,
        len.checked_add(usize::from(!view)).ok_or_else(invalid)?,
    )?;
    if view {
        reserve(&mut sizes, len)?;
    }
    let mut at = 0usize;
    for &span in spans {
        let Some((column, start)) = span.source else {
            offsets.resize(offsets.len() + span.len, O::usize_as(at));
            if view {
                sizes.resize(sizes.len() + span.len, O::ZERO);
            }
            continue;
        };
        let C::List {
            offsets: source_offsets,
            sizes: source_sizes,
            child,
        } = column.data()
        else {
            return Err(invalid());
        };
        let start = column.offset() + start;
        let end = start + span.len;
        let source_offsets = O::values(source_offsets)?;
        match source_sizes {
            Some(source_sizes) if view => {
                let source_sizes = O::values(source_sizes)?
                    .get(start..end)
                    .ok_or_else(invalid)?;
                let source_offsets = source_offsets.get(start..end).ok_or_else(invalid)?;
                for (&offset, &size) in source_offsets.iter().zip(source_sizes) {
                    offsets.push(O::usize_as(at));
                    sizes.push(size);
                    let size = size.checked_usize()?;
                    at = at.checked_add(size).ok_or_else(invalid)?;
                    O::try_from_usize(at)?;
                    if size != 0 {
                        push_child_span(&mut child_spans, child, offset.checked_usize()?, size)?;
                    }
                }
            }
            None if !view => {
                let source = source_offsets.get(start..=end).ok_or_else(invalid)?;
                let range = append_list_offsets(&mut offsets, source, child.len(), &mut at)?;
                push_child_span(&mut child_spans, child, range.start, range.len())?;
            }
            _ => return Err(invalid()),
        }
    }
    if !view {
        offsets.push(O::usize_as(at));
    }
    let child = gather(field.data_type(), field.is_nullable(), &child_spans)?;
    Ok(C::List {
        offsets: offsets_type(offsets),
        sizes: view.then(|| offsets_type(sizes)),
        child: Box::new(child),
    })
}

/// Appends a run of ordinary list offsets, returning its child range. The
/// terminal offset bounds the signed rebase loop and the output offset type.
pub(crate) fn append_list_offsets<O: GatherOffset>(
    offsets: &mut Vec<O>,
    source: &[O],
    child_len: usize,
    base: &mut usize,
) -> Result<Range<usize>> {
    let (&last, entries) = source.split_last().ok_or_else(invalid)?;
    let first = source[0].checked_usize()?;
    let last = last.checked_usize()?;
    if first > last || last > child_len {
        return Err(invalid());
    }
    let next = base.checked_add(last - first).ok_or_else(invalid)?;
    O::try_from_usize(next)?;
    if entries.len() == 1 {
        // A singleton contains only the two endpoints checked above.
        offsets.push(O::usize_as(*base));
    } else {
        append_rebased_offsets(offsets, source, entries, first, *base)?;
    }
    *base = next;
    Ok(first..last)
}

pub(crate) struct ListSelection<O> {
    pub(crate) offsets: Vec<O>,
    pub(crate) child_runs: Vec<Range<usize>>,
    pub(crate) child_len: usize,
}

/// Plans an ordinary list selection against one borrowed offset window.
/// Parent runs are streamed, and adjacent nonempty child runs merge.
/// Parent validity is independent of offsets, so null lists keep their
/// physical child ranges just like valid lists.
pub(crate) fn list_ranges<O: GatherOffset>(
    source: &[O],
    child_len: usize,
    selected: usize,
    runs: impl Iterator<Item = Range<usize>>,
) -> Result<ListSelection<O>> {
    let mut offsets = Vec::new();
    reserve(&mut offsets, selected.checked_add(1).ok_or_else(invalid)?)?;
    let mut children: Vec<Range<usize>> = Vec::new();
    let mut base = 0;
    for run in runs {
        let source = source.get(run.start..=run.end).ok_or_else(invalid)?;
        let range = append_list_offsets(&mut offsets, source, child_len, &mut base)?;
        if range.is_empty() {
            continue;
        }
        if let Some(last) = children.last_mut()
            && last.end == range.start
        {
            last.end = range.end;
        } else {
            children
                .try_reserve(1)
                .map_err(|e| ParquetError::general(e.to_string()))?;
            children.push(range);
        }
    }
    offsets.push(O::usize_as(base));
    Ok(ListSelection {
        offsets,
        child_runs: children,
        child_len: base,
    })
}

/// Copies lanes and validity in the same traversal of one source's ranges.
const INPLACE_CHILD_SHRINK_BYTES: usize = 512 * 1024;

fn compact_runs_nulls(
    validity: Option<Mask<'_>>,
    runs: &[Range<usize>],
    len: usize,
) -> Result<Option<IrNulls>> {
    let Some(mask) = validity else {
        return Ok(None);
    };
    let mut valid = Validity::new(len)?;
    for run in runs {
        valid.copy(mask, run.start, run.len());
    }
    valid.finish()
}

#[inline(never)]
fn validate_runs(runs: &[Range<usize>], child_len: usize) -> Result<bool> {
    let mut prev_end = 0usize;
    let mut monotonic = true;
    for run in runs {
        if run.start > run.end || run.end > child_len {
            return Err(invalid());
        }
        if run.start < prev_end {
            monotonic = false;
        }
        prev_end = run.end;
    }
    Ok(monotonic)
}

#[inline]
unsafe fn compact_runs_inplace_unit<U: Copy>(
    ptr: *mut u8,
    offset: usize,
    runs: &[Range<usize>],
    expected_len: usize,
) {
    let w = size_of::<U>();
    let mut dst = 0usize;
    for run in runs {
        let src_start = offset + run.start;
        let rlen = run.end - run.start;
        if dst != src_start {
            // SAFETY: `runs` are monotonic within `child_len`, so `dst <= src_start`
            // and both source and destination lie within the owned allocation.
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
    debug_assert_eq!(dst, expected_len);
}

#[inline(never)]
unsafe fn compact_runs_inplace_bytes(
    ptr: *mut u8,
    width: usize,
    offset: usize,
    runs: &[Range<usize>],
    expected_len: usize,
) {
    // SAFETY: caller verified `runs` are monotonic and within `ptr`'s initialized range.
    unsafe {
        match width {
            1 => compact_runs_inplace_unit::<u8>(ptr, offset, runs, expected_len),
            2 => compact_runs_inplace_unit::<u16>(ptr, offset, runs, expected_len),
            4 => compact_runs_inplace_unit::<u32>(ptr, offset, runs, expected_len),
            8 => compact_runs_inplace_unit::<u64>(ptr, offset, runs, expected_len),
            16 => compact_runs_inplace_unit::<u128>(ptr, offset, runs, expected_len),
            32 => compact_runs_inplace_unit::<[u128; 2]>(ptr, offset, runs, expected_len),
            _ => unreachable!("unsupported scalar width {width}"),
        }
    }
}

#[inline(never)]
unsafe fn copy_runs_bytes(
    src: &[u8],
    width: usize,
    offset: usize,
    child_len: usize,
    runs: &[Range<usize>],
    mut dst: *mut u8,
) -> Result<()> {
    let win_start = offset.checked_mul(width).ok_or_else(invalid)?;
    let win_end = offset
        .checked_add(child_len)
        .and_then(|end| end.checked_mul(width))
        .ok_or_else(invalid)?;
    let slice = src.get(win_start..win_end).ok_or_else(invalid)?;
    for run in runs {
        let s = run.start * width;
        let byte_len = (run.end - run.start) * width;
        // SAFETY: `runs` are validated against `child_len` and `dst` is a fresh
        // allocation with capacity `len * width`.
        unsafe {
            std::ptr::copy_nonoverlapping(slice.as_ptr().add(s), dst, byte_len);
            dst = dst.add(byte_len);
        }
    }
    Ok(())
}

#[inline(never)]
fn gather_child_lanes_unit<U: Scalar>(
    values: Values<U>,
    offset: usize,
    child_len: usize,
    runs: &[Range<usize>],
    len: usize,
    monotonic: bool,
) -> Result<Values<U>> {
    let width = size_of::<U>();
    if let Values::Owned(mut vec) = values {
        if offset.saturating_add(child_len) > vec.len() {
            return Err(invalid());
        }
        let cap_bytes = vec.capacity().saturating_mul(width);
        if monotonic
            && (cap_bytes <= INPLACE_CHILD_SHRINK_BYTES || len.saturating_mul(4) >= vec.capacity())
        {
            // SAFETY: `runs` are monotonic and within `child_len`, and
            // `offset + child_len <= vec.len()`.
            unsafe {
                compact_runs_inplace_bytes(vec.as_mut_ptr().cast::<u8>(), width, offset, runs, len);
            }
            vec.truncate(len);
            return Ok(Values::Owned(vec));
        }
        let mut out = Vec::<U>::new();
        reserve(&mut out, len)?;
        // SAFETY: `out` has capacity for at least `len` elements of `U`.
        unsafe {
            copy_runs_bytes(
                U::as_bytes(&vec),
                width,
                offset,
                child_len,
                runs,
                out.as_mut_ptr().cast::<u8>(),
            )?;
            out.set_len(len);
        }
        return Ok(Values::Owned(out));
    }

    let src = values_scalar_bytes(&values)?;
    let mut out = Vec::<U>::new();
    reserve(&mut out, len)?;
    // SAFETY: `out` has capacity for at least `len` elements of `U`.
    unsafe {
        copy_runs_bytes(
            src,
            width,
            offset,
            child_len,
            runs,
            out.as_mut_ptr().cast::<u8>(),
        )?;
        out.set_len(len);
    }
    Ok(Values::Owned(out))
}

#[inline]
fn gather_child_lanes<T: Scalar, U: Scalar>(
    values: Values<T>,
    offset: usize,
    child_len: usize,
    runs: &[Range<usize>],
    len: usize,
    monotonic: bool,
) -> Result<Values<T>> {
    Ok(reinterpret_values(gather_child_lanes_unit::<U>(
        reinterpret_values(values),
        offset,
        child_len,
        runs,
        len,
        monotonic,
    )?))
}

/// Gathers the ordinary list's translated child ranges from a single column.
/// Scalar, view, struct, and ordinary list children compact directly without
/// multi-source span vectors or view-buffer remapping.
pub(crate) fn gather_child(
    child: IrColumn,
    field: &IrField,
    runs: &[Range<usize>],
    len: usize,
) -> Result<IrColumn> {
    if runs.is_empty() {
        return Ok(IrColumn::new_empty(field.data_type())?);
    }
    if matches!(
        child.data(),
        C::Int8(_)
            | C::Int16(_)
            | C::Int32(_)
            | C::Int64(_)
            | C::UInt8(_)
            | C::UInt16(_)
            | C::UInt32(_)
            | C::UInt64(_)
            | C::Float16(_)
            | C::Float32(_)
            | C::Float64(_)
            | C::Decimal128(_)
            | C::Decimal256(_)
            | C::YearMonth(_)
            | C::DayTime(_)
            | C::MonthDayNano(_)
            | C::View { .. }
            | C::Struct(_)
    ) || (matches!(child.data(), C::List { sizes: None, .. })
        && matches!(field.data_type(), D::List(_) | D::LargeList(_) | D::Map(..)))
    {
        child.validate_layout(field.data_type())?;
        let (data, offset, child_len, nulls) = child.into_parts();
        let data = match data {
            C::Struct(children) => {
                let D::Struct(fields) = field.data_type() else {
                    return Err(invalid());
                };
                if children.len() != fields.len() {
                    return Err(invalid());
                }
                let mut out_children = Vec::with_capacity(children.len());
                for (c, f) in children.into_iter().zip(fields) {
                    let sliced = if offset == 0 && c.len() == child_len {
                        c
                    } else {
                        c.slice(offset, child_len)?
                    };
                    out_children.push(gather_child(sliced, f, runs, len)?);
                }
                C::Struct(out_children)
            }
            C::List {
                offsets,
                sizes: None,
                child: inner,
            } => {
                let (D::List(inner_field) | D::LargeList(inner_field) | D::Map(inner_field, _)) =
                    field.data_type()
                else {
                    return Err(invalid());
                };
                let end = offset + child_len;
                macro_rules! gather_nested_list {
                    ($variant:ident, $values:expr) => {{
                        let source = $values.as_slice()?.get(offset..=end).ok_or_else(invalid)?;
                        let plan = list_ranges(source, inner.len(), len, runs.iter().cloned())?;
                        (
                            Offsets::$variant(Values::Owned(plan.offsets)),
                            plan.child_runs,
                            plan.child_len,
                        )
                    }};
                }
                let (inner_offsets, inner_runs, inner_len) = match (offsets, field.data_type()) {
                    (Offsets::I32(v), D::List(_) | D::Map(..)) => gather_nested_list!(I32, v),
                    (Offsets::I64(v), D::LargeList(_)) => gather_nested_list!(I64, v),
                    _ => return Err(invalid()),
                };
                let gathered_inner = gather_child(*inner, inner_field, &inner_runs, inner_len)?;
                C::List {
                    offsets: inner_offsets,
                    sizes: None,
                    child: Box::new(gathered_inner),
                }
            }
            scalar_or_view => {
                let monotonic = validate_runs(runs, child_len)?;
                macro_rules! lanes {
                    ($kind:ident, $u:ty, $values:expr) => {
                        C::$kind(gather_child_lanes::<_, $u>(
                            $values, offset, child_len, runs, len, monotonic,
                        )?)
                    };
                }
                match scalar_or_view {
                    C::Int8(v) => lanes!(Int8, u8, v),
                    C::Int16(v) => lanes!(Int16, u16, v),
                    C::Int32(v) => lanes!(Int32, u32, v),
                    C::Int64(v) => lanes!(Int64, u64, v),
                    C::UInt8(v) => lanes!(UInt8, u8, v),
                    C::UInt16(v) => lanes!(UInt16, u16, v),
                    C::UInt32(v) => lanes!(UInt32, u32, v),
                    C::UInt64(v) => lanes!(UInt64, u64, v),
                    C::Float16(v) => lanes!(Float16, u16, v),
                    C::Float32(v) => lanes!(Float32, u32, v),
                    C::Float64(v) => lanes!(Float64, u64, v),
                    C::Decimal128(v) => lanes!(Decimal128, u128, v),
                    C::Decimal256(v) => lanes!(Decimal256, Int256, v),
                    C::YearMonth(v) => lanes!(YearMonth, u32, v),
                    C::DayTime(v) => lanes!(DayTime, DayTime, v),
                    C::MonthDayNano(v) => lanes!(MonthDayNano, MonthDayNano, v),
                    C::View { views, buffers } => C::View {
                        views: gather_child_lanes_unit::<u128>(
                            views, offset, child_len, runs, len, monotonic,
                        )?,
                        buffers,
                    },
                    _ => unreachable!("matched above"),
                }
            }
        };
        let nulls = compact_runs_nulls(nulls.as_ref().map(IrNulls::mask), runs, len)?;
        return Ok(IrColumn::new(data, 0, len, nulls)?);
    }
    let child = share_view_backing(child)?;
    let mut spans = Vec::new();
    reserve(&mut spans, runs.len())?;
    spans.extend(runs.iter().map(|run| Span {
        source: Some((&child, run.start)),
        len: run.len(),
    }));
    gather(field.data_type(), field.is_nullable(), &spans)
}

// Only view payloads need shared owners when the output retains input
// buffers. Other storage can be borrowed directly throughout gather.
pub(crate) fn share_view_backing(column: IrColumn) -> Result<IrColumn> {
    if !matches!(
        column.data(),
        C::View { .. } | C::Struct(_) | C::List { .. } | C::FixedSizeList { .. }
    ) {
        return Ok(column);
    }
    let (data, offset, len, nulls) = column.into_parts();
    let data = match data {
        // Collecting into the same element type reuses the vector in place.
        C::View { views, buffers } => C::View {
            views,
            buffers: buffers.into_iter().map(Values::into_shared).collect(),
        },
        C::Struct(children) => C::Struct(
            children
                .into_iter()
                .map(share_view_backing)
                .collect::<Result<_>>()?,
        ),
        C::List {
            offsets,
            sizes,
            child,
        } => C::List {
            offsets,
            sizes,
            child: Box::new(share_view_backing(*child)?),
        },
        C::FixedSizeList { size, child } => C::FixedSizeList {
            size,
            child: Box::new(share_view_backing(*child)?),
        },
        _ => unreachable!("not a view or container"),
    };
    Ok(IrColumn::new(data, offset, len, nulls)?)
}

fn push_child_span<'a>(
    spans: &mut Vec<Span<'a>>,
    child: &'a IrColumn,
    start: usize,
    len: usize,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    if let Some(last) = spans.last_mut()
        && let Some((previous, first)) = last.source
        && std::ptr::eq(previous, child)
        && first.checked_add(last.len) == Some(start)
    {
        last.len = last.len.checked_add(len).ok_or_else(invalid)?;
    } else {
        spans
            .try_reserve(1)
            .map_err(|e| ParquetError::general(e.to_string()))?;
        spans.push(Span {
            source: Some((child, start)),
            len,
        });
    }
    Ok(())
}

fn dictionary(key: &D, value: &D, spans: &[Span<'_>], nullable: bool) -> Result<C> {
    let mut key_spans = Vec::new();
    reserve(&mut key_spans, spans.len())?;
    let mut source_values = None;
    let mut padding = false;
    for &span in spans {
        let source = if let Some((column, start)) = span.source {
            let C::Dictionary { keys, values } = column.data() else {
                return Err(invalid());
            };
            if source_values.is_some_and(|prior| !Arc::ptr_eq(prior, values)) {
                return Err(invalid());
            }
            source_values = Some(values);
            Some((keys.as_ref(), column.offset() + start))
        } else {
            padding |= span.len > 0;
            None
        };
        key_spans.push(Span {
            source,
            len: span.len,
        });
    }
    let keys = gather(key, nullable || *value == D::Null, &key_spans)?;
    let keys = merge_dictionary_validity(keys, spans)?;
    let needs_default = padding && !nullable && *value != D::Null;
    let values = match source_values {
        Some(v) if !v.is_empty() || !needs_default => Arc::clone(v),
        _ => Arc::new(
            if needs_default {
                gather(
                    value,
                    false,
                    &[Span {
                        source: None,
                        len: 1,
                    }],
                )?
            } else {
                IrColumn::new_empty(value)?
            }
            .into_shared(),
        ),
    };
    Ok(C::Dictionary {
        keys: Box::new(keys),
        values,
    })
}

/// Combines any outer dictionary validity with the gathered validity of its keys.
fn merge_dictionary_validity(keys: IrColumn, spans: &[Span<'_>]) -> Result<IrColumn> {
    if !spans
        .iter()
        .any(|s| s.source.is_some_and(|(column, _)| column.nulls().is_some()))
    {
        return Ok(keys);
    }
    let key_mask = keys.nulls().map(IrNulls::mask);
    let mut bits = BitBufferBuilder::try_with_capacity(keys.len())?;
    let mut count = 0;
    for span in spans {
        let outer = span
            .source
            .and_then(|(col, start)| col.nulls().map(|n| (n, start)))
            .map(|(n, start)| n.mask().window(start, span.len))
            .transpose()?;
        let keys = key_mask
            .map(|m| m.window(bits.len(), span.len))
            .transpose()?;
        let outer = outer
            .into_iter()
            .flat_map(words)
            .chain(std::iter::repeat(u64::MAX));
        let keys = keys
            .into_iter()
            .flat_map(words)
            .chain(std::iter::repeat(u64::MAX));
        for (i, (outer, key)) in (0..span.len).step_by(64).zip(outer.zip(keys)) {
            let len = (span.len - i).min(64);
            let word = outer & key & low_bits(len as u32);
            count += len - word.count_ones() as usize;
            bits.append_word(word, len);
        }
    }
    if count == 0 {
        return Ok(keys);
    }
    let (data, offset, len, _) = keys.into_parts();
    let nulls = IrNulls::new(Values::Owned(bits.into_vec()), 0, len, Some(count))?;
    Ok(IrColumn::new(data, offset, len, Some(nulls))?)
}

/// Gathers rows in span order, filling absent spans with defaults.
pub(crate) fn gather(ty: &D, nullable: bool, spans: &[Span<'_>]) -> Result<IrColumn> {
    let mut len = 0usize;
    for span in spans {
        len = len.checked_add(span.len).ok_or_else(invalid)?;
        if let Some((column, start)) = span.source
            && start
                .checked_add(span.len)
                .is_none_or(|end| end > column.len())
        {
            return Err(invalid());
        }
    }
    macro_rules! scalar {
        ($kind:ident, $u:ty) => {
            C::$kind(reinterpret_values(gather_scalar_values::<$u>(
                spans,
                len,
                ScalarTag::$kind,
            )?))
        };
    }
    let data = match ty {
        D::Null => C::Null,
        D::Boolean => {
            let mut out = BitBufferBuilder::try_with_capacity(len)?;
            for span in spans {
                if let Some((column, start)) = span.source {
                    let C::Boolean(bits) = column.data() else {
                        return Err(invalid());
                    };
                    out.try_append_bitmap(bits.bytes(), column.offset() + start, span.len)?;
                } else {
                    out.try_append_n(span.len, false)?;
                }
            }
            C::Boolean(Values::Owned(out.into_vec()))
        }
        D::Int8 => scalar!(Int8, u8),
        D::Int16 => scalar!(Int16, u16),
        D::Int32 | D::Date32 | D::Time32(_) | D::Decimal32(..) => scalar!(Int32, u32),
        D::Int64
        | D::Date64
        | D::Time64(_)
        | D::Timestamp(..)
        | D::Duration(_)
        | D::Decimal64(..) => scalar!(Int64, u64),
        D::UInt8 => scalar!(UInt8, u8),
        D::UInt16 => scalar!(UInt16, u16),
        D::UInt32 => scalar!(UInt32, u32),
        D::UInt64 => scalar!(UInt64, u64),
        D::Float16 => scalar!(Float16, u16),
        D::Float32 => scalar!(Float32, u32),
        D::Float64 => scalar!(Float64, u64),
        D::Decimal128(..) => scalar!(Decimal128, u128),
        D::Decimal256(..) => scalar!(Decimal256, Int256),
        D::Interval(IntervalUnit::YearMonth) => scalar!(YearMonth, u32),
        D::Interval(IntervalUnit::DayTime) => scalar!(DayTime, DayTime),
        D::Interval(IntervalUnit::MonthDayNano) => scalar!(MonthDayNano, MonthDayNano),
        D::Binary | D::Utf8 => {
            let (offsets, values) = binary::<i32>(spans, len)?;
            C::Binary {
                offsets: offsets32(offsets),
                values,
            }
        }
        D::LargeBinary | D::LargeUtf8 => {
            let (offsets, values) = binary::<i64>(spans, len)?;
            C::Binary {
                offsets: offsets64(offsets),
                values,
            }
        }
        D::BinaryView | D::Utf8View => views(spans, len)?,
        D::FixedSizeBinary(width) => {
            fixed_binary(spans, len, usize::try_from(*width).map_err(|_| invalid())?)?
        }
        D::Struct(fields) => structure(fields, spans)?,
        D::FixedSizeList(field, size) => {
            fixed_list(field, usize::try_from(*size).map_err(|_| invalid())?, spans)?
        }
        D::List(field) | D::ListView(field) | D::Map(field, _) => {
            list(field, matches!(ty, D::ListView(_)), spans, len, offsets32)?
        }
        D::LargeList(field) | D::LargeListView(field) => list(
            field,
            matches!(ty, D::LargeListView(_)),
            spans,
            len,
            offsets64,
        )?,
        D::Dictionary(key, value) => dictionary(key, value, spans, nullable)?,
        _ => return Err(ParquetError::nyi_fmt(format_args!("gather for {ty}"))),
    };
    let nulls = if matches!(data, C::Null | C::Dictionary { .. }) {
        None
    } else {
        gather_validity(spans, len, nullable)?
    };
    Ok(IrColumn::new(data, 0, len, nulls)?)
}

pub(crate) fn offsets32(values: Vec<i32>) -> Offsets {
    Offsets::I32(Values::Owned(values))
}

pub(crate) fn offsets64(values: Vec<i64>) -> Offsets {
    Offsets::I64(Values::Owned(values))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_offset_rebase_rejects_malformed_runs_and_overflow() {
        let mut output = Vec::new();
        for source in [[-1, 0, 1], [0, -1, 1], [0, 3, 2], [3, 4, 2], [0, 2, 4]] {
            let mut base = 0;
            assert!(append_list_offsets(&mut output, &source, 3, &mut base).is_err());
            assert_eq!(base, 0);
            output.clear();
        }
        let mut base = i32::MAX as usize - 1;
        assert!(append_list_offsets(&mut output, &[0i32, 2], 2, &mut base).is_err());
        assert!(output.is_empty());
        let range = append_list_offsets(&mut output, &[1i32, 1, 2], 2, &mut base).unwrap();
        assert_eq!(range, 1..2);
        assert_eq!(output, [i32::MAX - 1; 2]);
        assert_eq!(base, i32::MAX as usize);
    }

    #[test]
    fn gathers_a_sliced_scalar_window_with_nullable_padding() {
        let values = IrColumn::new(C::Int32(Values::Owned(vec![4, 7, 9])), 1, 2, None).unwrap();
        let spans = [
            Span {
                source: None,
                len: 1,
            },
            Span {
                source: Some((&values, 1)),
                len: 1,
            },
        ];
        let result = gather(&D::Int32, true, &spans).unwrap();
        let C::Int32(values) = result.data() else {
            panic!("expected integer storage")
        };
        assert_eq!(values.as_slice().unwrap(), &[0, 9]);
        assert_eq!(null_count(&result), 1);
        assert!(!result.nulls().unwrap().mask().is_valid(0));
    }

    #[test]
    fn gathers_view_spans_without_copying_backing() {
        use par1_kernel::plain::decode_bytes::view_of;

        let text = b"a long string to back the view";
        let backing = par1_ir::buffer::SharedBuffer::from_vec(text.to_vec());
        let source = |text: &[u8], backing, old_id| {
            let mut buffers =
                vec![Values::Shared(par1_ir::buffer::SharedBuffer::empty()); old_id as usize];
            buffers.push(Values::Shared(backing));
            IrColumn::new(
                C::View {
                    views: Values::Owned(vec![0, view_of(text, old_id, 0), view_of(b"ok", 0, 0)]),
                    buffers,
                },
                1,
                2,
                None,
            )
            .unwrap()
        };
        let a = source(text, backing.clone(), 3);
        let b_text = b"another string to back the view";
        let b_buf = par1_ir::buffer::SharedBuffer::from_vec(b_text.to_vec());
        let b = source(b_text, b_buf.clone(), 0);
        let result = gather(
            &D::Utf8View,
            false,
            &[
                Span {
                    source: Some((&a, 0)),
                    len: 2,
                },
                Span {
                    source: Some((&b, 0)),
                    len: 1,
                },
                Span {
                    source: None,
                    len: 1,
                },
                Span {
                    source: Some((&a, 0)),
                    len: 1,
                },
            ],
        )
        .unwrap();
        let C::View { views, buffers } = result.data() else {
            panic!("expected views")
        };
        assert_eq!(
            views.as_slice().unwrap(),
            &[
                view_of(text, 0, 0),
                view_of(b"ok", 0, 0),
                view_of(b_text, 1, 0),
                0,
                view_of(text, 0, 0)
            ]
        );
        assert_eq!(buffers.len(), 2);
        for (got, expected) in buffers.iter().zip([backing, b_buf]) {
            let Values::Shared(got) = got else {
                panic!("expected shared buffer")
            };
            assert_eq!(got.alloc_id(), expected.alloc_id());
            assert_eq!(got.bytes().as_ptr(), expected.bytes().as_ptr());
        }
    }

    #[test]
    fn gathers_both_levels_of_dictionary_nulls_onto_keys() {
        let values = Arc::new(
            IrColumn::new(C::Int32(Values::Owned(vec![9])), 0, 1, None)
                .unwrap()
                .into_shared(),
        );
        let key_bits = IrNulls::new(Values::Owned(vec![0b0110_1100]), 2, 5, Some(1)).unwrap();
        let keys = IrColumn::new(C::Int8(Values::Owned(vec![0; 6])), 1, 5, Some(key_bits)).unwrap();
        let outer_bits = IrNulls::new(Values::Owned(vec![0b0011_0000]), 3, 4, Some(2)).unwrap();
        let dict = IrColumn::new(
            C::Dictionary {
                keys: Box::new(keys),
                values: Arc::clone(&values),
            },
            1,
            4,
            Some(outer_bits),
        )
        .unwrap();
        let ty = D::Dictionary(Box::new(D::Int8), Box::new(D::Int32));
        let gathered = gather(
            &ty,
            true,
            &[
                Span {
                    source: None,
                    len: 1,
                },
                Span {
                    source: Some((&dict, 1)),
                    len: 3,
                },
                Span {
                    source: Some((&dict, 0)),
                    len: 1,
                },
            ],
        )
        .unwrap();
        assert_eq!(null_count(&dict), 3);
        assert!(gathered.nulls().is_none());
        let C::Dictionary {
            keys,
            values: gathered_values,
        } = gathered.data()
        else {
            panic!("expected dictionary")
        };
        assert!(Arc::ptr_eq(&values, gathered_values));
        let valid = keys.nulls().unwrap().mask();
        assert_eq!(
            (0..5).map(|i| valid.is_valid(i)).collect::<Vec<_>>(),
            [false, false, true, false, false]
        );
        assert_eq!(null_count(&gathered), 4);
    }

    #[test]
    fn binary_gather_checks_offset_overflow_before_allocating_values() {
        const BYTES: usize = 1 << 20;
        let column = IrColumn::new(
            C::Binary {
                offsets: offsets32(vec![0, BYTES as i32]),
                values: Values::Owned(vec![0; BYTES]),
            },
            0,
            1,
            None,
        )
        .unwrap();
        let spans = vec![
            Span {
                source: Some((&column, 0)),
                len: 1
            };
            2048
        ];
        let error = gather(&D::Binary, false, &spans).unwrap_err();
        assert!(error.to_string().contains("offset"), "{error}");
    }

    #[test]
    fn rejects_bad_interior_offsets_even_with_valid_endpoints() {
        for bad in [vec![0, 2, 1, 3], vec![0, -1, 1, 3], vec![0, 4, 2, 3]] {
            let binary = IrColumn::new(
                C::Binary {
                    offsets: offsets32(bad.clone()),
                    values: Values::Owned(b"abc".to_vec()),
                },
                0,
                3,
                None,
            )
            .unwrap();
            let child = IrColumn::new(C::Int32(Values::Owned(vec![1, 2, 3])), 0, 3, None).unwrap();
            let list = IrColumn::new(
                C::List {
                    offsets: offsets32(bad),
                    sizes: None,
                    child: Box::new(child),
                },
                0,
                3,
                None,
            )
            .unwrap();
            let list_ty = D::List(Box::new(IrField::new("item", D::Int32, false)));
            for (ty, column) in [(D::Binary, binary), (list_ty, list)] {
                assert!(
                    gather(
                        &ty,
                        false,
                        &[Span {
                            source: Some((&column, 0)),
                            len: 3
                        }]
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn gathers_sliced_binary_spans_at_both_offset_widths() {
        for large in [false, true] {
            let offsets = vec![0, 1, 3, 3, 6, 8];
            let (ty, offsets) = if large {
                (
                    D::LargeBinary,
                    offsets64(offsets.into_iter().map(i64::from).collect()),
                )
            } else {
                (D::Binary, offsets32(offsets))
            };
            let source = IrColumn::new(
                C::Binary {
                    offsets,
                    values: Values::Owned(b"abcdefgh".to_vec()),
                },
                1,
                4,
                None,
            )
            .unwrap();
            let out = gather(
                &ty,
                true,
                &[
                    Span {
                        source: Some((&source, 2)),
                        len: 2,
                    },
                    Span {
                        source: None,
                        len: 1,
                    },
                    Span {
                        source: Some((&source, 0)),
                        len: 2,
                    },
                ],
            )
            .unwrap();
            let C::Binary { offsets, values } = out.data() else {
                panic!("expected binary")
            };
            assert_eq!(matches!(offsets, Offsets::I64(_)), large);
            assert!(
                (0..6)
                    .map(|i| offsets.get(i).unwrap().unwrap())
                    .eq([0, 3, 5, 5, 7, 7])
            );
            assert_eq!(values.bytes(), b"defghbc");
            assert!(!out.nulls().unwrap().mask().is_valid(2));
        }
    }

    #[test]
    fn gathers_list_views_and_large_list_spans_in_requested_order() {
        let field = Box::new(IrField::new("item", D::Int32, false));
        for (ty, offsets, sizes, expected_offsets, expected_values) in [
            (
                D::LargeList(field.clone()),
                offsets64(vec![0, 1, 3, 3, 5, 6]),
                None,
                vec![0, 2, 3, 5, 5],
                vec![3, 4, 5, 1, 2],
            ),
            (
                D::ListView(field),
                offsets32(vec![0, 4, 0, 3, 2]),
                Some(offsets32(vec![1, 2, 2, 1, 2])),
                vec![0, 1, 3, 5],
                vec![3, 2, 3, 4, 5, 0, 1],
            ),
        ] {
            let child =
                IrColumn::new(C::Int32(Values::Owned((0..6).collect())), 0, 6, None).unwrap();
            let source = IrColumn::new(
                C::List {
                    offsets,
                    sizes,
                    child: Box::new(child),
                },
                1,
                4,
                None,
            )
            .unwrap();
            let out = gather(
                &ty,
                false,
                &[
                    Span {
                        source: Some((&source, 2)),
                        len: 2,
                    },
                    Span {
                        source: Some((&source, 0)),
                        len: 2,
                    },
                ],
            )
            .unwrap();
            let C::List {
                offsets,
                sizes,
                child,
            } = out.data()
            else {
                panic!("expected list")
            };
            assert!(
                (0..expected_offsets.len())
                    .map(|i| offsets.get(i).unwrap().unwrap())
                    .eq(expected_offsets)
            );
            if let Some(sizes) = sizes {
                assert!(
                    (0..4)
                        .map(|i| sizes.get(i).unwrap().unwrap())
                        .eq([1, 2, 2, 2])
                );
            }
            let C::Int32(values) = child.data() else {
                panic!("expected Int32")
            };
            assert_eq!(values.as_slice().unwrap(), expected_values);
        }
    }

    #[test]
    fn gathers_list_children_in_span_order() {
        let child = IrColumn::new(C::Int32(Values::Owned(vec![1, 2, 3])), 0, 3, None).unwrap();
        let list = IrColumn::new(
            C::List {
                offsets: offsets32(vec![0, 2, 3]),
                sizes: None,
                child: Box::new(child),
            },
            0,
            2,
            None,
        )
        .unwrap();
        let spans = [
            Span {
                source: Some((&list, 1)),
                len: 1,
            },
            Span {
                source: Some((&list, 0)),
                len: 1,
            },
        ];
        let ty = D::List(Box::new(IrField::new("element", D::Int32, false)));
        let result = gather(&ty, false, &spans).unwrap();
        let C::List {
            offsets: Offsets::I32(offsets),
            child,
            ..
        } = result.data()
        else {
            panic!("expected list storage")
        };
        let C::Int32(values) = child.data() else {
            panic!("expected integer storage")
        };
        assert_eq!(offsets.as_slice().unwrap(), &[0, 1, 3]);
        assert_eq!(values.as_slice().unwrap(), &[3, 1, 2]);
    }
}
