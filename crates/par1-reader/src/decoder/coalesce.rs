//! Small-batch coalescing, retained-byte accounting, and representability
//! budgeting over [`par1_ir::IrColumn`] and [`par1_ir::IrData`].

use std::borrow::Cow;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::{DictKey, IrSchema, IrType as D};
use par1_ir::values::{DictId, SharedDict};
use par1_ir::{IrBatch, IrColumn, IrData};

use crate::gather::{
    GatherOffset, Span, append_list_offsets, build_aligned_raw, build_dict_column,
    build_list_column, build_list_view_column, container_child_field, gather, gather_validity,
    reserve, validate_spans,
};

#[cold]
#[inline(never)]
fn invalid_ir_concat() -> ParquetError {
    ParquetError::invalid_input("column layout or range does not match native concatenation")
}

#[cold]
#[inline(never)]
fn dict_key_overflow(key: usize) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!("Dictionary key {key} overflows key type"))
}

fn sum_rows(lengths: impl IntoIterator<Item = usize>) -> Result<usize> {
    lengths.into_iter().try_fold(0usize, |sum, len| {
        sum.checked_add(len).ok_or_else(invalid_ir_concat)
    })
}

/// Estimates retained buffer bytes in `batch` without scanning its rows.
pub(crate) fn retained_batch_bytes(batch: &IrBatch) -> usize {
    batch.columns().iter().fold(0usize, |acc, col| {
        acc.saturating_add(retained_col_bytes(col))
    })
}

fn retained_col_bytes(col: &IrColumn) -> usize {
    let payload = match col.data() {
        IrData::Null => 0,
        IrData::Boolean(b) => b.as_raw().allocation_size(),
        IrData::Binary(leaf) => leaf
            .offsets()
            .buffer()
            .as_raw()
            .allocation_size()
            .saturating_add(leaf.values().allocation_size()),
        IrData::LargeBinary(leaf) => leaf
            .offsets()
            .buffer()
            .as_raw()
            .allocation_size()
            .saturating_add(leaf.values().allocation_size()),
        IrData::Utf8(leaf) => leaf
            .offsets()
            .buffer()
            .as_raw()
            .allocation_size()
            .saturating_add(leaf.values().allocation_size()),
        IrData::LargeUtf8(leaf) => leaf
            .offsets()
            .buffer()
            .as_raw()
            .allocation_size()
            .saturating_add(leaf.values().allocation_size()),
        IrData::BinaryView(leaf) => leaf
            .views_buffer()
            .as_raw()
            .allocation_size()
            .saturating_add(
                leaf.buffers()
                    .iter()
                    .fold(0usize, |acc, b| acc.saturating_add(b.allocation_size())),
            ),
        IrData::Utf8View(leaf) => leaf
            .views_buffer()
            .as_raw()
            .allocation_size()
            .saturating_add(
                leaf.buffers()
                    .iter()
                    .fold(0usize, |acc, b| acc.saturating_add(b.allocation_size())),
            ),
        IrData::Dict(dict) => dict
            .keys()
            .as_raw()
            .allocation_size()
            .saturating_add(retained_col_bytes(dict.values().values())),
        IrData::Struct(children) => children
            .iter()
            .fold(0usize, |acc, c| acc.saturating_add(retained_col_bytes(c))),
        IrData::List { offsets, child } => offsets
            .buffer()
            .as_raw()
            .allocation_size()
            .saturating_add(retained_col_bytes(child)),
        IrData::LargeList { offsets, child } => offsets
            .buffer()
            .as_raw()
            .allocation_size()
            .saturating_add(retained_col_bytes(child)),
        IrData::ListView { ranges, child } => ranges
            .offsets_buffer()
            .as_raw()
            .allocation_size()
            .saturating_add(ranges.sizes_buffer().as_raw().allocation_size())
            .saturating_add(retained_col_bytes(child)),
        IrData::LargeListView { ranges, child } => ranges
            .offsets_buffer()
            .as_raw()
            .allocation_size()
            .saturating_add(ranges.sizes_buffer().as_raw().allocation_size())
            .saturating_add(retained_col_bytes(child)),
        IrData::FixedSizeList { child, .. } => retained_col_bytes(child),
        other => other
            .as_fixed_raw()
            .map_or(0, |(raw, _, _)| raw.allocation_size()),
    };
    let validity_bytes = col.validity().map_or(0, |v| v.bits().allocation_size());
    payload
        .saturating_add(size_of::<IrColumn>())
        .saturating_add(validity_bytes)
}

/// Retained bytes added by `col`, charging each shared byte-view backing buffer
/// `(ptr, len)` at most once across `seen_view_bufs`.
pub(crate) fn unique_retained_column_bytes(
    col: &IrColumn,
    seen_view_bufs: &mut Vec<(*const u8, usize)>,
) -> usize {
    let (views_raw, buffers) = match col.data() {
        IrData::BinaryView(leaf) => (leaf.views_buffer().as_raw(), leaf.buffers()),
        IrData::Utf8View(leaf) => (leaf.views_buffer().as_raw(), leaf.buffers()),
        _ => return retained_col_bytes(col),
    };
    let validity_bytes = col.validity().map_or(0, |v| v.bits().allocation_size());
    let mut bytes = views_raw
        .allocation_size()
        .saturating_add(size_of::<IrColumn>())
        .saturating_add(validity_bytes);
    for b in buffers {
        let key = (b.as_bytes().as_ptr(), b.len());
        if !seen_view_bufs.contains(&key) {
            seen_view_bufs.push(key);
            bytes = bytes.saturating_add(b.allocation_size());
        }
    }
    bytes
}

/// Concatenates columns of logical type `ty`, moving a single column through untouched.
pub(crate) fn concat_ir_columns(ty: &D, mut columns: Vec<IrColumn>) -> Result<IrColumn> {
    if columns.is_empty() {
        return Ok(IrColumn::empty_for_type(ty)?);
    }
    if columns.len() == 1 {
        return Ok(columns.pop().expect("one column"));
    }
    let spans: Vec<_> = columns
        .iter()
        .map(|col| Span {
            source: Some((col, 0)),
            len: col.len(),
        })
        .collect();
    concat_ir_spans(ty, &spans)
}

/// Concatenates batches sharing `schema` without copying a single-batch input.
pub(crate) fn concat_ir_batches(
    schema: &Arc<IrSchema>,
    mut batches: Vec<IrBatch>,
) -> Result<IrBatch> {
    if batches
        .iter()
        .any(|b| !Arc::ptr_eq(b.schema_arc(), schema) && b.schema() != schema.as_ref())
    {
        return Err(invalid_ir_concat());
    }
    if batches.is_empty() {
        return Ok(IrBatch::empty(Arc::clone(schema))?);
    }
    if batches.len() == 1 {
        return Ok(batches.pop().expect("one batch"));
    }
    let rows = sum_rows(batches.iter().map(IrBatch::num_rows))?;
    let mut columns = Vec::with_capacity(schema.fields().len());
    let mut spans = Vec::with_capacity(batches.len());
    for (col_idx, field) in schema.fields().iter().enumerate() {
        spans.clear();
        for batch in &batches {
            spans.push(Span {
                source: Some((&batch.columns()[col_idx], 0)),
                len: batch.num_rows(),
            });
        }
        columns.push(concat_ir_spans(field.data_type(), &spans)?);
    }
    Ok(IrBatch::try_new(Arc::clone(schema), columns, rows)?)
}

fn concat_ir_spans(ty: &D, spans: &[Span<'_>]) -> Result<IrColumn> {
    let len = validate_spans(spans)?;
    if spans.is_empty() {
        return Ok(IrColumn::empty_for_type(ty)?);
    }
    match ty {
        D::Dict {
            key,
            value,
            ordered,
        } => concat_dict(*key, value, *ordered, spans, len),
        D::Struct(fields) => {
            let validity = gather_validity(spans, len, false)?;
            let mut children = Vec::with_capacity(fields.len());
            let mut child_spans = Vec::with_capacity(spans.len());
            for (idx, field) in fields.iter().enumerate() {
                child_spans.clear();
                for span in spans {
                    let (col, start) = span.source.ok_or_else(invalid_ir_concat)?;
                    let IrData::Struct(cols) = col.data() else {
                        return Err(invalid_ir_concat());
                    };
                    if cols.len() != fields.len() {
                        return Err(invalid_ir_concat());
                    }
                    child_spans.push(Span {
                        source: Some((&cols[idx], col.offset() + start)),
                        len: span.len,
                    });
                }
                children.push(concat_ir_spans(field.data_type(), &child_spans)?);
            }
            Ok(IrColumn::from_struct(children, 0, len, validity)?)
        }
        D::List(_) | D::Map(_) => concat_list::<i32>(ty, spans, len),
        D::LargeList(_) => concat_list::<i64>(ty, spans, len),
        D::ListView(_) => concat_list_view::<i32>(ty, spans, len),
        D::LargeListView(_) => concat_list_view::<i64>(ty, spans, len),
        D::FixedSizeList(field, size) => {
            let s = *size as usize;
            let validity = gather_validity(spans, len, false)?;
            let child_len = len.checked_mul(s).ok_or_else(invalid_ir_concat)?;
            let child = if child_len == 0 {
                IrColumn::empty_for_type(field.data_type())?
            } else {
                let mut child_spans = Vec::with_capacity(spans.len());
                for span in spans {
                    let (col, start) = span.source.ok_or_else(invalid_ir_concat)?;
                    let IrData::FixedSizeList {
                        size: col_size,
                        child,
                    } = col.data()
                    else {
                        return Err(invalid_ir_concat());
                    };
                    if col_size != size {
                        return Err(invalid_ir_concat());
                    }
                    child_spans.push(Span {
                        source: Some((child.as_ref(), (col.offset() + start) * s)),
                        len: span.len * s,
                    });
                }
                concat_ir_spans(field.data_type(), &child_spans)?
            };
            Ok(IrColumn::from_fixed_list(*size, child, 0, len, validity)?)
        }
        _ => gather(ty, false, spans),
    }
}

fn concat_list<O: GatherOffset>(ty: &D, spans: &[Span<'_>], len: usize) -> Result<IrColumn> {
    let child_field = container_child_field(ty)?;
    let validity = gather_validity(spans, len, false)?;
    let mut offsets = Vec::new();
    reserve(
        &mut offsets,
        len.checked_add(1).ok_or_else(invalid_ir_concat)?,
    )?;
    offsets.push(O::ZERO);
    let mut child_spans = Vec::new();
    for span in spans {
        let (col, start) = span.source.ok_or_else(invalid_ir_concat)?;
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
            _ => return Err(invalid_ir_concat()),
        };
        let range = append_list_offsets(src_offs, start, span.len, &mut offsets)?;
        if !range.is_empty() {
            child_spans.push(Span {
                source: Some((child_col, range.start)),
                len: range.len(),
            });
        }
    }
    let child = concat_ir_spans(child_field.data_type(), &child_spans)?;
    // SAFETY: rebased offsets are monotonic and bounded by `child.len()`.
    unsafe { build_list_column(ty, offsets, child, len, validity) }
}

fn concat_list_view<O: GatherOffset>(ty: &D, spans: &[Span<'_>], len: usize) -> Result<IrColumn> {
    let child_field = container_child_field(ty)?;
    let validity = gather_validity(spans, len, false)?;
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
        let (col, start) = span.source.ok_or_else(invalid_ir_concat)?;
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
            _ => return Err(invalid_ir_concat()),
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
            child_base = sum_rows([child_base, child_col.len()])?;
        }
    }
    let child = concat_ir_spans(child_field.data_type(), &child_spans)?;
    // SAFETY: every non-empty view was rebased onto its copied child span.
    unsafe { build_list_view_column(ty, offsets, sizes, child, len, validity) }
}

const fn dict_key_max(key: DictKey) -> u64 {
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
    // SAFETY: caller guarantees `ptr` is valid for `width` writable bytes.
    unsafe {
        match key {
            DictKey::I8 | DictKey::U8 => ptr.write(value as u8),
            DictKey::I16 | DictKey::U16 => ptr.cast::<u16>().write_unaligned(value as u16),
            DictKey::I32 | DictKey::U32 => ptr.cast::<u32>().write_unaligned(value as u32),
            DictKey::I64 | DictKey::U64 => ptr.cast::<u64>().write_unaligned(value),
        }
    }
}

fn concat_dict(
    key: DictKey,
    value_ty: &D,
    ordered: bool,
    spans: &[Span<'_>],
    len: usize,
) -> Result<IrColumn> {
    let mut first_id: Option<DictId> = None;
    let mut all_shared = true;
    let mut dict_spans = Vec::with_capacity(spans.len());
    let mut bases = Vec::with_capacity(spans.len());
    let mut total_dict = 0usize;
    for span in spans {
        let (col, _) = span.source.ok_or_else(invalid_ir_concat)?;
        let IrData::Dict(dict) = col.data() else {
            return Err(invalid_ir_concat());
        };
        if dict.key_type() != key || dict.values().values().validate_type(value_ty).is_err() {
            return Err(invalid_ir_concat());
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
        total_dict = sum_rows([total_dict, vals.len()])?;
    }
    if all_shared {
        let ty = D::Dict {
            key,
            value: Box::new(value_ty.clone()),
            ordered,
        };
        return gather(&ty, false, spans);
    }
    if ordered {
        return Err(invalid_ir_concat());
    }
    let validity = gather_validity(spans, len, false)?;
    let (width, align_log2) = (key.byte_width(), key.align_log2());
    let w = width as usize;
    let max_key = dict_key_max(key);
    let total_bytes = len.checked_mul(w).ok_or_else(invalid_ir_concat)?;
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
                        let key_idx = keys.get_usize(row).ok_or_else(invalid_ir_concat)?;
                        let remapped = sum_rows([base, key_idx])?;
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
    let merged_values = concat_ir_spans(value_ty, &dict_spans)?;
    let shared = SharedDict::new(merged_values);
    // SAFETY: every non-null remapped key indexes into `merged_values`.
    unsafe { build_dict_column(key, keys_raw, shared, 0, len, validity) }
}

/// Running representability bound for coalescing a single column across windows.
pub(crate) struct IrColumnBudget(IrBudget);

impl IrColumnBudget {
    pub(crate) fn new(first: &IrColumn, ty: &D) -> Result<Self> {
        Ok(Self(IrBudget::new(first, 0, first.len(), ty)?))
    }

    pub(crate) fn admits(&self, next: &IrColumn, ty: &D) -> bool {
        self.0.admits(next, 0, next.len(), ty).unwrap_or(false)
    }

    pub(crate) fn add(&mut self, next: &IrColumn, ty: &D) -> Result<()> {
        self.0.add(next, 0, next.len(), ty)
    }
}

/// Running representability bounds for native batch coalescing.
pub(crate) struct IrCoalesceBudget {
    columns: Vec<IrBudget>,
}

impl IrCoalesceBudget {
    pub(crate) fn new(first: &IrBatch) -> Result<Self> {
        let columns = first
            .columns()
            .iter()
            .zip(first.schema().fields())
            .map(|(col, field)| IrBudget::new(col, 0, col.len(), field.data_type()))
            .collect::<Result<_>>()?;
        Ok(Self { columns })
    }

    pub(crate) fn admits(&self, next: &IrBatch) -> bool {
        self.columns.len() == next.num_columns()
            && self
                .columns
                .iter()
                .zip(next.columns())
                .zip(next.schema().fields())
                .all(|((budget, col), field)| {
                    budget
                        .admits(col, 0, col.len(), field.data_type())
                        .unwrap_or(false)
                })
    }

    pub(crate) fn add(&mut self, next: &IrBatch) -> Result<()> {
        if self.columns.len() != next.num_columns() {
            return Err(invalid_ir_concat());
        }
        for ((budget, col), field) in self
            .columns
            .iter_mut()
            .zip(next.columns())
            .zip(next.schema().fields())
        {
            budget.add(col, 0, col.len(), field.data_type())?;
        }
        Ok(())
    }
}

struct IrBudget {
    total: usize,
    max: usize,
    dictionary: Option<(DictId, bool, bool)>,
    children: Vec<Self>,
}

struct IrCharge {
    used: usize,
    max: usize,
    dictionary: Option<(DictId, bool)>,
}

type ChildWindow<'a> = (&'a IrColumn, usize, usize, Cow<'a, D>);

fn measure_column<'a>(
    col: &'a IrColumn,
    start: usize,
    len: usize,
    ty: &'a D,
) -> Result<(IrCharge, Vec<ChildWindow<'a>>)> {
    let end = start.checked_add(len).ok_or_else(invalid_ir_concat)?;
    if end > col.len() {
        return Err(invalid_ir_concat());
    }
    let mut charge = IrCharge {
        used: 0,
        max: usize::MAX,
        dictionary: None,
    };
    let mut children = Vec::new();
    match (col.data(), ty) {
        (IrData::Binary(leaf), _) => {
            let offs = leaf.offsets().as_slice();
            charge.used = (offs[end] - offs[start]) as usize;
            charge.max = i32::max_usize();
        }
        (IrData::Utf8(leaf), _) => {
            let offs = leaf.offsets().as_slice();
            charge.used = (offs[end] - offs[start]) as usize;
            charge.max = i32::max_usize();
        }
        (IrData::LargeBinary(leaf), _) => {
            let offs = leaf.offsets().as_slice();
            charge.used = (offs[end] - offs[start]) as usize;
            charge.max = i64::max_usize();
        }
        (IrData::LargeUtf8(leaf), _) => {
            let offs = leaf.offsets().as_slice();
            charge.used = (offs[end] - offs[start]) as usize;
            charge.max = i64::max_usize();
        }
        (IrData::List { offsets, child }, D::List(f)) => {
            let offs = offsets.as_slice();
            let cstart = offs[start] as usize;
            let child_len = offs[end] as usize - cstart;
            charge.used = child_len;
            charge.max = i32::max_usize();
            children.push((
                child.as_ref(),
                cstart,
                child_len,
                Cow::Borrowed(f.data_type()),
            ));
        }
        (IrData::List { offsets, child }, D::Map(map)) => {
            let offs = offsets.as_slice();
            let cstart = offs[start] as usize;
            let child_len = offs[end] as usize - cstart;
            charge.used = child_len;
            charge.max = i32::max_usize();
            children.push((
                child.as_ref(),
                cstart,
                child_len,
                Cow::Owned(map.entries_field().data_type().clone()),
            ));
        }
        (IrData::LargeList { offsets, child }, D::LargeList(f)) => {
            let offs = offsets.as_slice();
            let cstart = offs[start] as usize;
            let child_len = offs[end] as usize - cstart;
            charge.used = child_len;
            charge.max = i64::max_usize();
            children.push((
                child.as_ref(),
                cstart,
                child_len,
                Cow::Borrowed(f.data_type()),
            ));
        }
        (IrData::ListView { child, .. }, D::ListView(f)) => {
            let child_len = if len == 0 { 0 } else { child.len() };
            charge.used = child_len;
            charge.max = i32::max_usize();
            children.push((child.as_ref(), 0, child_len, Cow::Borrowed(f.data_type())));
        }
        (IrData::LargeListView { child, .. }, D::LargeListView(f)) => {
            let child_len = if len == 0 { 0 } else { child.len() };
            charge.used = child_len;
            charge.max = i64::max_usize();
            children.push((child.as_ref(), 0, child_len, Cow::Borrowed(f.data_type())));
        }
        (IrData::FixedSizeList { size, child }, D::FixedSizeList(f, _)) => {
            let s = *size as usize;
            children.push((
                child.as_ref(),
                (col.offset() + start) * s,
                len * s,
                Cow::Borrowed(f.data_type()),
            ));
        }
        (IrData::Struct(cols), D::Struct(fields)) if cols.len() == fields.len() => {
            children.reserve(cols.len());
            let cstart = col.offset() + start;
            for (c, f) in cols.iter().zip(fields.iter()) {
                children.push((c, cstart, len, Cow::Borrowed(f.data_type())));
            }
        }
        (IrData::Dict(dict), D::Dict { value, ordered, .. }) => {
            let max = dict_key_max(dict.key_type())
                .checked_add(1)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(usize::MAX);
            charge.used = dict.values().len();
            charge.max = max;
            charge.dictionary = Some((dict.values().id(), *ordered));
            children.push((
                dict.values().values(),
                0,
                dict.values().len(),
                Cow::Borrowed(value.as_ref()),
            ));
        }
        (
            IrData::List { .. }
            | IrData::LargeList { .. }
            | IrData::ListView { .. }
            | IrData::LargeListView { .. }
            | IrData::FixedSizeList { .. }
            | IrData::Struct(_)
            | IrData::Dict(_),
            _,
        ) => return Err(invalid_ir_concat()),
        _ => {}
    }
    Ok((charge, children))
}

impl IrBudget {
    fn new(col: &IrColumn, start: usize, len: usize, ty: &D) -> Result<Self> {
        let (charge, children) = measure_column(col, start, len, ty)?;
        Ok(Self {
            total: charge.used,
            max: charge.max,
            dictionary: charge.dictionary.map(|(id, ordered)| (id, true, ordered)),
            children: children
                .into_iter()
                .map(|(c, s, l, t)| Self::new(c, s, l, &t))
                .collect::<Result<_>>()?,
        })
    }

    fn admits(&self, col: &IrColumn, start: usize, len: usize, ty: &D) -> Result<bool> {
        let (charge, children) = measure_column(col, start, len, ty)?;
        if let (Some((first, shared, ordered)), Some((next, next_ordered))) =
            (self.dictionary, charge.dictionary)
        {
            if shared && first == next && ordered == next_ordered {
                return Ok(true);
            }
            if ordered || next_ordered {
                return Ok(false);
            }
        }
        if self
            .total
            .checked_add(charge.used)
            .is_none_or(|total| total > self.max)
        {
            return Ok(false);
        }
        if children.len() != self.children.len() {
            return Ok(false);
        }
        for (budget, (c, s, l, t)) in self.children.iter().zip(children) {
            if !budget.admits(c, s, l, &t)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn add(&mut self, col: &IrColumn, start: usize, len: usize, ty: &D) -> Result<()> {
        let (charge, children) = measure_column(col, start, len, ty)?;
        self.total = self.total.saturating_add(charge.used);
        if let Some((first, shared, _)) = &mut self.dictionary {
            *shared &= charge.dictionary.is_some_and(|(id, _)| id == *first);
        }
        if children.len() != self.children.len() {
            return Err(invalid_ir_concat());
        }
        for (budget, (c, s, l, t)) in self.children.iter_mut().zip(children) {
            budget.add(c, s, l, &t)?;
        }
        Ok(())
    }
}
