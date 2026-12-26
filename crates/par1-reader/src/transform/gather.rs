//! Gather validated columnar spans and insert default/null padding over
//! [`par1_ir::IrColumn`] and [`par1_ir::IrData`].

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::{BitChunks, BitWordWriter};
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::column::{DictId, DictKeys, SharedDict};
use par1_ir::offset::{ListViewRanges, Offsets};
use par1_ir::schema::{DictKey, IrField, IrType as D, fixed_layout_of};
use par1_ir::values::{ByteMode, ByteSpan, ByteValues, ByteViews, ViewSpan};
use par1_ir::{BitBuilder, BitSlice, IrColumn, IrData, Validity};
use par1_kernel::bitpack::low_bits;

use super::common::invalid;
pub(crate) use super::common::{
    GatherOffset, Span, append_list_offsets, build_aligned_raw, reserve,
};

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
        let nulls = len - ones;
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

/// Copies verbatim list-view `(offset, size)` pairs for the rows covered by
/// `runs` (totaling `out_len` rows) while retaining `child`.
pub(crate) fn gather_list_view_runs<O: GatherOffset>(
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
    build_list_view_column(ty, offsets, sizes, child, out_len, validity)
}

/// Non-negative monotonic offsets built by rebasing validated [`Offsets`]
/// spans inside this module, starting at zero and ending at `end`.
struct MonotonicOffsets<O> {
    buf: Vec<O>,
    end: usize,
}

impl<O: GatherOffset> MonotonicOffsets<O> {
    fn into_list_column(
        self,
        ty: &D,
        child: IrColumn,
        len: usize,
        validity: Option<Validity>,
    ) -> Result<IrColumn> {
        if self.buf.len() != len.checked_add(1).ok_or_else(invalid)? || child.len() < self.end {
            return Err(invalid());
        }
        let raw_offsets = IrBuf::from_vec(self.buf).into_raw();
        match ty {
            D::List(_) | D::Map(_) if !O::IS_LARGE => {
                let typed = raw_offsets.try_into_typed::<i32>()?;
                let offsets = Offsets::try_new(typed, 0, len)?;
                Ok(IrColumn::from_list(offsets, child, validity)?)
            }
            D::LargeList(_) if O::IS_LARGE => {
                let typed = raw_offsets.try_into_typed::<i64>()?;
                let offsets = Offsets::try_new(typed, 0, len)?;
                Ok(IrColumn::from_large_list(offsets, child, validity)?)
            }
            _ => Err(invalid()),
        }
    }
}

/// Rebased offsets and merged child source runs for list selection/compaction.
pub(crate) struct ListSelection<O> {
    offsets: MonotonicOffsets<O>,
    pub(crate) child_runs: Vec<Range<usize>>,
    pub(crate) child_len: usize,
}

impl<O: GatherOffset> ListSelection<O> {
    /// Wraps these rebased offsets and compacted child column into `List`,
    /// `LargeList`, or `Map`.
    pub(crate) fn into_list_column(
        self,
        ty: &D,
        child: IrColumn,
        len: usize,
        validity: Option<Validity>,
    ) -> Result<IrColumn> {
        self.offsets.into_list_column(ty, child, len, validity)
    }
}

/// Translates selected `runs` of a validated offset list into rebased offsets
/// starting at zero and coalesced child ranges.
pub(crate) fn list_ranges<O: GatherOffset>(
    source: &Offsets<O>,
    child_len: usize,
    out_len: usize,
    runs: impl Iterator<Item = Range<usize>>,
) -> Result<ListSelection<O>> {
    let source = source.as_slice();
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
        offsets: MonotonicOffsets {
            buf: offsets,
            end: total_child,
        },
        child_runs,
        child_len: total_child,
    })
}

/// Wraps dictionary keys and shared dictionary values into an [`IrColumn`].
pub(crate) fn build_dict_column(
    key: DictKey,
    keys: RawBuf,
    values: SharedDict,
    offset: usize,
    len: usize,
    validity: Option<Validity>,
) -> Result<IrColumn> {
    let keys = DictKeys::from_raw(key, keys)?;
    Ok(IrColumn::try_new_dict(keys, values, offset, len, validity)?)
}

/// Wraps list-view offsets, sizes, and child column into `ListView` or
/// `LargeListView`.
pub(crate) fn build_list_view_column<O: GatherOffset>(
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
            let ranges = ListViewRanges::try_new(offsets, sizes, 0, len, child_len)?;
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
            let ranges = ListViewRanges::try_new(offsets, sizes, 0, len, child_len)?;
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

/// Gathers fixed-width elements across spans whose bounds have already been
/// checked via `validate_spans`.
fn gather_fixed_raw(width: u32, align_log2: u8, spans: &[Span<'_>], len: usize) -> Result<RawBuf> {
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
    build_aligned_raw(total_bytes, align_log2, |mut dst| {
        for span in spans {
            let bytes = span.len * w;
            let (slot, rest) = dst.split_at_mut(bytes);
            if let Some((col, start)) = span.source {
                let Some((raw, sw, sa)) = col.data().as_fixed_raw() else {
                    return Err(invalid());
                };
                if sw != width || sa != align_log2 {
                    return Err(invalid());
                }
                let base = (col.offset() + start) * w;
                slot.copy_from_slice(&raw.as_bytes()[base..base + bytes]);
            }
            dst = rest;
        }
        Ok(())
    })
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
    let raw = build_aligned_raw(total_bytes, align_log2, |mut dst| {
        for span in spans {
            let bytes = span.len * w;
            let (slot, rest) = dst.split_at_mut(bytes);
            if let Some((col, start)) = span.source {
                let IrData::Dict(dict) = col.data() else {
                    unreachable!("checked above");
                };
                let base = (dict.offset() + start) * w;
                slot.copy_from_slice(&dict.keys().as_raw().as_bytes()[base..base + bytes]);
            }
            dst = rest;
        }
        Ok(())
    })?;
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
fn write_dict_key(key: DictKey, dst: &mut [u8], value: u64) {
    match key {
        DictKey::I8 | DictKey::U8 => dst[0] = value as u8,
        DictKey::I16 | DictKey::U16 => dst.copy_from_slice(&(value as u16).to_ne_bytes()),
        DictKey::I32 | DictKey::U32 => dst.copy_from_slice(&(value as u32).to_ne_bytes()),
        DictKey::I64 | DictKey::U64 => dst.copy_from_slice(&value.to_ne_bytes()),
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
    let keys_raw = build_aligned_raw(total_bytes, align_log2, |mut dst| {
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
                let (slot, rest) = dst.split_at_mut(w);
                write_dict_key(key, slot, out_val);
                dst = rest;
            }
        }
        Ok(())
    })?;
    let merged_values = gather_inner(value_ty, false, &dict_spans, true)?;
    let shared = SharedDict::new(merged_values);
    Ok(Some(build_dict_column(
        key,
        keys_raw,
        shared,
        0,
        len,
        validity.take(),
    )?))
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
    let mut total_child = 0usize;
    let mut child_spans = Vec::new();
    for span in spans {
        match span.source {
            Some((col, start)) => {
                let (src_offs, child_col) = O::list_parts(col.data()).ok_or_else(invalid)?;
                let range = append_list_offsets(src_offs, start, span.len, &mut offsets)?;
                if !range.is_empty() {
                    total_child = total_child.checked_add(range.len()).ok_or_else(invalid)?;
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
    MonotonicOffsets {
        buf: offsets,
        end: total_child,
    }
    .into_list_column(ty, child, len, validity)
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
    build_list_view_column(ty, offsets, sizes, child, len, validity)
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

fn gather_byte_values<O: GatherOffset, M: ByteMode>(
    spans: &[Span<'_>],
    len: usize,
    validity: Option<Validity>,
    extract: impl Fn(&IrData) -> Option<&ByteValues<O, M>>,
    wrap: impl FnOnce(ByteValues<O, M>, Option<Validity>) -> Result<IrColumn>,
) -> Result<IrColumn> {
    let mut byte_spans = Vec::new();
    reserve(&mut byte_spans, spans.len())?;
    for span in spans {
        let source = match span.source {
            Some((col, start)) => Some((extract(col.data()).ok_or_else(invalid)?, start)),
            None => None,
        };
        byte_spans.push(ByteSpan {
            source,
            len: span.len,
        });
    }
    let leaf = ByteValues::gather_spans(&byte_spans, len)?;
    wrap(leaf, validity)
}

fn gather_view_values<M: ByteMode>(
    spans: &[Span<'_>],
    len: usize,
    validity: Option<Validity>,
    extract: impl Fn(&IrData) -> Option<&ByteViews<M>>,
    wrap: impl FnOnce(ByteViews<M>, Option<Validity>) -> Result<IrColumn>,
) -> Result<IrColumn> {
    let mut view_spans = Vec::new();
    reserve(&mut view_spans, spans.len())?;
    for span in spans {
        let source = match span.source {
            Some((col, start)) => {
                Some((extract(col.data()).ok_or_else(invalid)?, col.mask(), start))
            }
            None => None,
        };
        view_spans.push(ViewSpan {
            source,
            len: span.len,
        });
    }
    let leaf = ByteViews::gather_spans(&view_spans, len)?;
    wrap(leaf, validity)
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
        let raw = gather_fixed_raw(width, align_log2, spans, len)?;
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
        D::Binary
        | D::Geometry(par1_ir::schema::BinaryLayout::Binary, _)
        | D::Geography(par1_ir::schema::BinaryLayout::Binary, _) => gather_byte_values::<i32, _>(
            spans,
            len,
            validity,
            |d| match d {
                IrData::Binary(leaf) => Some(leaf),
                _ => None,
            },
            |leaf, v| Ok(IrColumn::from_binary(leaf, v)?),
        ),
        D::LargeBinary
        | D::Geometry(par1_ir::schema::BinaryLayout::LargeBinary, _)
        | D::Geography(par1_ir::schema::BinaryLayout::LargeBinary, _) => {
            gather_byte_values::<i64, _>(
                spans,
                len,
                validity,
                |d| match d {
                    IrData::LargeBinary(leaf) => Some(leaf),
                    _ => None,
                },
                |leaf, v| Ok(IrColumn::from_large_binary(leaf, v)?),
            )
        }
        D::Utf8 => gather_byte_values::<i32, _>(
            spans,
            len,
            validity,
            |d| match d {
                IrData::Utf8(leaf) => Some(leaf),
                _ => None,
            },
            |leaf, v| Ok(IrColumn::from_utf8(leaf, v)?),
        ),
        D::LargeUtf8 => gather_byte_values::<i64, _>(
            spans,
            len,
            validity,
            |d| match d {
                IrData::LargeUtf8(leaf) => Some(leaf),
                _ => None,
            },
            |leaf, v| Ok(IrColumn::from_large_utf8(leaf, v)?),
        ),
        D::BinaryView
        | D::Geometry(par1_ir::schema::BinaryLayout::BinaryView, _)
        | D::Geography(par1_ir::schema::BinaryLayout::BinaryView, _) => gather_view_values(
            spans,
            len,
            validity,
            |d| match d {
                IrData::BinaryView(leaf) => Some(leaf),
                _ => None,
            },
            |leaf, v| Ok(IrColumn::from_binary_view(leaf, v)?),
        ),
        D::Utf8View => gather_view_values(
            spans,
            len,
            validity,
            |d| match d {
                IrData::Utf8View(leaf) => Some(leaf),
                _ => None,
            },
            |leaf, v| Ok(IrColumn::from_utf8_view(leaf, v)?),
        ),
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
            build_dict_column(*key, keys_raw, values, 0, len, validity)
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
    match (ty, child.data()) {
        (t, IrData::BinaryView(leaf))
            if t.binary_layout() == Some(par1_ir::schema::BinaryLayout::BinaryView) =>
        {
            let validity = gather_validity_runs(child.mask(), runs, len)?;
            return Ok(IrColumn::from_binary_view(
                leaf.gather_runs(runs, len)?,
                validity,
            )?);
        }
        (D::Utf8View, IrData::Utf8View(leaf)) => {
            let validity = gather_validity_runs(child.mask(), runs, len)?;
            return Ok(IrColumn::from_utf8_view(
                leaf.gather_runs(runs, len)?,
                validity,
            )?);
        }
        (t, _)
            if matches!(t, D::Utf8View)
                || t.binary_layout() == Some(par1_ir::schema::BinaryLayout::BinaryView) =>
        {
            return Err(invalid());
        }
        (_, IrData::BinaryView(_) | IrData::Utf8View(_)) => {
            return Err(invalid());
        }
        _ => {}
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
/// element widths via fixed-size byte-chunk copies.
fn gather_fixed_u16_bytes(dst: &mut [u8], src: &[u8], width: usize, indices: &[u16]) {
    macro_rules! copy_const {
        ($n:literal) => {{
            let (src_lanes, _) = src.as_chunks::<$n>();
            let (dst_lanes, _) = dst.as_chunks_mut::<$n>();
            for (slot, &idx) in dst_lanes.iter_mut().zip(indices) {
                *slot = src_lanes[idx as usize];
            }
        }};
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
            for (slot, &idx) in dst.chunks_exact_mut(w).zip(indices) {
                let off = idx as usize * w;
                slot.copy_from_slice(&src[off..off + w]);
            }
        }
    }
}

/// Gathers fixed-width rows at validated `indices` starting at element `offset`.
fn gather_fixed_buf(
    raw: &RawBuf,
    offset: usize,
    width: u32,
    align_log2: u8,
    indices: &[u16],
) -> Result<RawBuf> {
    let w = width as usize;
    let total_bytes = indices.len().checked_mul(w).ok_or_else(invalid)?;
    let data = &raw.as_bytes()[offset * w..];
    build_aligned_raw(total_bytes, align_log2, |dst| {
        gather_fixed_u16_bytes(dst, data, w, indices);
        Ok(())
    })
}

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
        return gather_list_view_runs(
            ty,
            offs,
            sizes,
            child.clone(),
            indices.len(),
            unit_runs(),
            validity,
        );
    }
    if let Some((offs, sizes, child)) = i64::list_view_parts(col.data()) {
        let validity = gather_validity_u16(col.mask(), indices)?;
        return gather_list_view_runs(
            ty,
            offs,
            sizes,
            child.clone(),
            indices.len(),
            unit_runs(),
            validity,
        );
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
        let raw = gather_fixed_buf(raw, col.offset(), width, align_log2, indices)?;
        return Ok(IrColumn::from_fixed(ty, raw, 0, indices.len(), validity)?);
    }
    match col.data() {
        IrData::BinaryView(leaf) => Ok(IrColumn::from_binary_view(
            leaf.take_u16(indices)?,
            validity,
        )?),
        IrData::Utf8View(leaf) => Ok(IrColumn::from_utf8_view(leaf.take_u16(indices)?, validity)?),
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
        IrData::Binary(leaf) => Ok(IrColumn::from_binary(
            leaf.gather_runs(unit_runs(), indices.len())?,
            validity,
        )?),
        IrData::Utf8(leaf) => Ok(IrColumn::from_utf8(
            leaf.gather_runs(unit_runs(), indices.len())?,
            validity,
        )?),
        IrData::LargeBinary(leaf) => Ok(IrColumn::from_large_binary(
            leaf.gather_runs(unit_runs(), indices.len())?,
            validity,
        )?),
        IrData::LargeUtf8(leaf) => Ok(IrColumn::from_large_utf8(
            leaf.gather_runs(unit_runs(), indices.len())?,
            validity,
        )?),
        IrData::Dict(dict) => {
            let key = dict.key_type();
            let keys_raw = gather_fixed_buf(
                dict.keys().as_raw(),
                dict.offset(),
                key.byte_width(),
                key.align_log2(),
                indices,
            )?;
            let shared = dict.values().clone();
            build_dict_column(key, keys_raw, shared, 0, indices.len(), validity)
        }
        _ => unreachable!("null, fixed, and container variants handled above"),
    }
}
