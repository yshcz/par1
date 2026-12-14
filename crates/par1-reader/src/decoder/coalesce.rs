//! Small-batch coalescing for native columns.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData as C, Offsets, Scalar, Values};
use par1_ir::schema::{DataType as D, Field as IrField, Schema};
use par1_ir::{IrBatch, IrColumn, IrNulls, Offset};

use crate::gather::{
    GatherOffset, Span, append_list_offsets, gather, gather_validity, reinterpret_values,
    share_view_backing, values_scalar_bytes,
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

/// Estimates retained buffer bytes in a batch without scanning its rows.
/// As with the array-size budget, a shared allocation is charged to each
/// column that retains it. This is conservative across coalesced windows.
pub(crate) fn retained_batch_bytes(batch: &IrBatch) -> usize {
    sum_bytes(batch.columns().iter().map(retained_column_bytes))
}

fn sum_bytes(counts: impl Iterator<Item = usize>) -> usize {
    counts.fold(0, usize::saturating_add)
}

fn values_bytes<T>(values: &Values<T>) -> usize {
    match values {
        Values::Owned(v) => v.capacity().saturating_mul(size_of::<T>()),
        Values::Shared(b) => b.allocation_size(),
    }
}

fn offsets_bytes(offsets: &Offsets) -> usize {
    match offsets {
        Offsets::I32(v) => values_bytes(v),
        Offsets::I64(v) => values_bytes(v),
    }
}

pub(crate) fn retained_column_bytes(col: &IrColumn) -> usize {
    let bytes = match col.data() {
        C::Null => 0,
        C::Boolean(v) | C::UInt8(v) | C::FixedSizeBinary { values: v, .. } => values_bytes(v),
        C::Int8(v) => values_bytes(v),
        C::Int16(v) => values_bytes(v),
        C::Int32(v) | C::YearMonth(v) => values_bytes(v),
        C::Int64(v) => values_bytes(v),
        C::UInt16(v) | C::Float16(v) => values_bytes(v),
        C::UInt32(v) => values_bytes(v),
        C::UInt64(v) => values_bytes(v),
        C::Float32(v) => values_bytes(v),
        C::Float64(v) => values_bytes(v),
        C::Decimal128(v) => values_bytes(v),
        C::Decimal256(v) => values_bytes(v),
        C::DayTime(v) => values_bytes(v),
        C::MonthDayNano(v) => values_bytes(v),
        C::Binary { offsets, values } => {
            offsets_bytes(offsets).saturating_add(values_bytes(values))
        }
        C::View { views, buffers } => {
            values_bytes(views).saturating_add(sum_bytes(buffers.iter().map(values_bytes)))
        }
        C::Struct(children) => sum_bytes(children.iter().map(retained_column_bytes)),
        C::List {
            offsets,
            sizes,
            child,
        } => offsets_bytes(offsets)
            .saturating_add(sizes.as_ref().map_or(0, offsets_bytes))
            .saturating_add(retained_column_bytes(child)),
        C::FixedSizeList { child, .. } => retained_column_bytes(child),
        C::Dictionary { keys, values } => {
            retained_column_bytes(keys).saturating_add(retained_column_bytes(values))
        }
        C::RunEndEncoded { run_ends, values } => {
            retained_column_bytes(run_ends).saturating_add(retained_column_bytes(values))
        }
    };
    bytes
        .saturating_add(size_of::<IrColumn>())
        .saturating_add(col.nulls().map_or(0, |n| values_bytes(n.bits())))
}

/// Concatenates native columns of the same type without duplicating a single
/// column's owned buffers.
pub(crate) fn concat_ir_columns(ty: &D, mut columns: Vec<IrColumn>) -> Result<IrColumn> {
    if columns.is_empty() {
        return Ok(IrColumn::new_empty(ty)?);
    }
    if columns.len() == 1 {
        return Ok(columns.pop().expect("one column"));
    }
    let parts: Vec<IrColumn> = columns
        .into_iter()
        .map(share_view_backing)
        .collect::<Result<_>>()?;
    let spans: Vec<_> = parts
        .iter()
        .map(|column| span(column, 0, column.len()))
        .collect();
    concat_ir_spans(ty, &spans)
}

/// Retained bytes added by `col`, counting each shared `View` backing buffer
/// `(ptr, len)` at most once across `seen_view_bufs` so multiple joined windows
/// referencing the same page or dictionary buffer are only charged once.
pub(crate) fn unique_retained_column_bytes(
    col: &IrColumn,
    seen_view_bufs: &mut Vec<(*const u8, usize)>,
) -> usize {
    let C::View { views, buffers } = col.data() else {
        return retained_column_bytes(col);
    };
    let mut bytes = values_bytes(views)
        .saturating_add(size_of::<IrColumn>())
        .saturating_add(col.nulls().map_or(0, |n| values_bytes(n.bits())));
    for b in buffers {
        let key = (b.bytes().as_ptr(), b.bytes().len());
        if !seen_view_bufs.contains(&key) {
            seen_view_bufs.push(key);
            bytes = bytes.saturating_add(values_bytes(b));
        }
    }
    bytes
}

/// Concatenates batches without duplicating a single batch's owned buffers.
pub(crate) fn concat_ir_batches(
    schema: &Arc<Schema>,
    mut batches: Vec<IrBatch>,
) -> Result<IrBatch> {
    if batches
        .iter()
        .any(|batch| !Arc::ptr_eq(batch.schema_arc(), schema) && batch.schema() != schema.as_ref())
    {
        return Err(invalid_ir_concat());
    }
    if batches.len() == 1 {
        return Ok(batches.pop().expect("one batch"));
    }
    let rows = sum_rows(batches.iter().map(IrBatch::row_count))?;
    let mut parts: Vec<_> = schema
        .fields()
        .iter()
        .map(|_| Vec::with_capacity(batches.len()))
        .collect();
    for batch in batches {
        let (_, columns, _) = batch.into_parts();
        for (parts, column) in parts.iter_mut().zip(columns) {
            parts.push(share_view_backing(column)?);
        }
    }
    let mut columns = Vec::with_capacity(schema.fields().len());
    for (parts, field) in parts.iter().zip(schema.fields()) {
        let spans: Vec<_> = parts
            .iter()
            .map(|column| span(column, 0, column.len()))
            .collect();
        columns.push(concat_ir_spans(field.data_type(), &spans)?);
    }
    Ok(IrBatch::new(Arc::clone(schema), columns, rows)?)
}

fn span(column: &IrColumn, start: usize, len: usize) -> Span<'_> {
    Span {
        source: Some((column, start)),
        len,
    }
}

fn concat_ir_spans(ty: &D, spans: &[Span<'_>]) -> Result<IrColumn> {
    let len = sum_rows(spans.iter().map(|span| span.len))?;
    for span in spans {
        let (column, start) = span.source.ok_or_else(invalid_ir_concat)?;
        if start
            .checked_add(span.len)
            .is_none_or(|end| end > column.len())
        {
            return Err(invalid_ir_concat());
        }
    }
    if len == 0 {
        return Ok(IrColumn::new_empty(ty)?);
    }
    let data = match ty {
        D::Dictionary(key, value) => return concat_ir_dict(key, value, spans, len),
        D::Struct(fields) => {
            let children = fields
                .iter()
                .enumerate()
                .map(|(index, field)| {
                    let parts = spans
                        .iter()
                        .map(|part| {
                            let (column, start) = part.source.expect("validated span");
                            let C::Struct(children) = column.data() else {
                                return Err(invalid_ir_concat());
                            };
                            Ok(span(
                                children.get(index).ok_or_else(invalid_ir_concat)?,
                                column.offset() + start,
                                part.len,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    concat_ir_spans(field.data_type(), &parts)
                })
                .collect::<Result<_>>()?;
            C::Struct(children)
        }
        D::FixedSizeList(field, width) => {
            let size = usize::try_from(*width).map_err(|_| invalid_ir_concat())?;
            let children = spans
                .iter()
                .map(|part| {
                    let (column, start) = part.source.expect("validated span");
                    let C::FixedSizeList { child, .. } = column.data() else {
                        return Err(invalid_ir_concat());
                    };
                    let first = (column.offset() + start)
                        .checked_mul(size)
                        .ok_or_else(invalid_ir_concat)?;
                    let len = part.len.checked_mul(size).ok_or_else(invalid_ir_concat)?;
                    Ok(span(child, first, len))
                })
                .collect::<Result<Vec<_>>>()?;
            C::FixedSizeList {
                size,
                child: Box::new(concat_ir_spans(field.data_type(), &children)?),
            }
        }
        D::List(field) | D::Map(field, _) => {
            concat_ir_lists::<i32>(field, false, spans, len, Offsets::I32)?
        }
        D::LargeList(field) => concat_ir_lists::<i64>(field, false, spans, len, Offsets::I64)?,
        D::ListView(field) => concat_ir_lists::<i32>(field, true, spans, len, Offsets::I32)?,
        D::LargeListView(field) => concat_ir_lists::<i64>(field, true, spans, len, Offsets::I64)?,
        D::BinaryView | D::Utf8View => return concat_ir_views(spans, len),
        D::Binary | D::Utf8 => {
            // Check capacity from the endpoints before touching payloads.
            let mut total = 0usize;
            for part in spans {
                let (column, start) = part.source.expect("validated span");
                let C::Binary { offsets, .. } = column.data() else {
                    return Err(invalid_ir_concat());
                };
                let start = column.offset() + start;
                let first = read_offset(offsets, start)?;
                let last = read_offset(offsets, start + part.len)?;
                total = sum_rows([
                    total,
                    last.checked_sub(first).ok_or_else(invalid_ir_concat)?,
                ])?;
            }
            i32::try_from_usize(total)?;
            return gather(ty, true, spans);
        }
        _ => return gather(ty, true, spans),
    };
    Ok(IrColumn::new(
        data,
        0,
        len,
        concat_ir_validity(spans, len)?,
    )?)
}

fn concat_ir_validity(spans: &[Span<'_>], len: usize) -> Result<Option<IrNulls>> {
    gather_validity(spans, len, false)
}

fn read_offset(offsets: &Offsets, row: usize) -> Result<usize> {
    offsets.get(row)?.ok_or_else(invalid_ir_concat)
}

fn concat_ir_lists<O: GatherOffset>(
    field: &IrField,
    view: bool,
    spans: &[Span<'_>],
    len: usize,
    offsets_type: impl Fn(Values<O>) -> Offsets,
) -> Result<C> {
    let mut offsets = Vec::with_capacity(
        len.checked_add(usize::from(!view))
            .ok_or_else(invalid_ir_concat)?,
    );
    let mut sizes = Vec::with_capacity(if view { len } else { 0 });
    let mut children = Vec::with_capacity(spans.len());
    let mut base = 0usize;
    for part in spans.iter().filter(|part| part.len != 0) {
        let (column, start) = part.source.expect("validated span");
        let C::List {
            offsets: source,
            sizes: source_sizes,
            child,
        } = column.data()
        else {
            return Err(invalid_ir_concat());
        };
        let first = column.offset() + start;
        let end = first + part.len;
        if view {
            // Keep each source child once, even when views overlap or revisit it.
            let source_sizes = source_sizes.as_ref().ok_or_else(invalid_ir_concat)?;
            for row in first..end {
                let size = read_offset(source_sizes, row)?;
                let at = if size == 0 {
                    0
                } else {
                    read_offset(source, row)?
                };
                if at.checked_add(size).is_none_or(|end| end > child.len()) {
                    return Err(invalid_ir_concat());
                }
                offsets.push(O::try_from_usize(sum_rows([base, at])?)?);
                sizes.push(O::try_from_usize(size)?);
            }
            children.push(span(child, 0, child.len()));
            base = sum_rows([base, child.len()])?;
        } else {
            let source = O::values(source)?
                .get(first..=end)
                .ok_or_else(invalid_ir_concat)?;
            let range = append_list_offsets(&mut offsets, source, child.len(), &mut base)?;
            children.push(span(child, range.start, range.len()));
        }
    }
    let terminal = O::try_from_usize(base)?;
    if !view {
        offsets.push(terminal);
    }
    Ok(C::List {
        offsets: offsets_type(Values::Owned(offsets)),
        sizes: view.then(|| offsets_type(Values::Owned(sizes))),
        child: Box::new(concat_ir_spans(field.data_type(), &children)?),
    })
}

fn concat_ir_views(spans: &[Span<'_>], len: usize) -> Result<IrColumn> {
    let mut views = Vec::with_capacity(len);
    let mut buffers: Vec<Values<u8>> = Vec::new();
    for part in spans.iter().filter(|part| part.len != 0) {
        let (column, start) = part.source.expect("validated span");
        let C::View {
            views: source,
            buffers: backing,
        } = column.data()
        else {
            return Err(invalid_ir_concat());
        };
        let first = column.offset() + start;
        let valid = column.nulls().map(IrNulls::mask);
        let mut mapped = vec![None; backing.len()];
        for (row, &view) in source.as_slice()?[first..first + part.len]
            .iter()
            .enumerate()
        {
            if valid.is_some_and(|m| !m.is_valid(start + row)) {
                views.push(0);
                continue;
            }
            let mut view = view;
            if view as u32 > 12 {
                let index = (view >> 64) as u32 as usize;
                let id = mapped.get_mut(index).ok_or_else(invalid_ir_concat)?;
                let new = if let Some(id) = *id {
                    id
                } else {
                    let src = backing[index].bytes();
                    let key = (src.as_ptr(), src.len());
                    let existing = buffers
                        .iter()
                        .enumerate()
                        .rev()
                        .take(16)
                        .find(|(_, b)| (b.bytes().as_ptr(), b.bytes().len()) == key)
                        .map(|(i, _)| i);
                    let new = if let Some(i) = existing {
                        u32::try_from(i).map_err(|_| invalid_ir_concat())?
                    } else {
                        let new = u32::try_from(buffers.len()).map_err(|_| invalid_ir_concat())?;
                        buffers.push(backing[index].clone_shared()?);
                        new
                    };
                    *id = Some(new);
                    new
                };
                view = (view & !(u128::from(u32::MAX) << 64)) | (u128::from(new) << 64);
            }
            views.push(view);
        }
    }
    Ok(IrColumn::new(
        C::View {
            views: Values::Owned(views),
            buffers,
        },
        0,
        len,
        concat_ir_validity(spans, len)?,
    )?)
}

fn concat_ir_dict(key: &D, value: &D, spans: &[Span<'_>], len: usize) -> Result<IrColumn> {
    let mut dicts = Vec::with_capacity(spans.len());
    let mut key_spans = Vec::with_capacity(spans.len());
    for part in spans {
        let (column, start) = part.source.expect("validated span");
        let C::Dictionary { keys, values } = column.data() else {
            return Err(invalid_ir_concat());
        };
        let at = column.offset() + start;
        key_spans.push(span(keys, at, part.len));
        dicts.push(values);
    }
    let first = dicts[0];
    let shared = dicts.iter().all(|values| Arc::ptr_eq(first, values));
    let (keys, values) = if shared {
        let keys = gather(key, true, &key_spans)?;
        let keys = match concat_ir_validity(spans, len)? {
            Some(outer) => fold_dict_validity(keys, outer)?,
            None => keys,
        };
        (keys, Arc::clone(first))
    } else {
        let value_spans: Vec<_> = dicts.iter().map(|v| span(v, 0, v.len())).collect();
        let values = concat_ir_spans(value, &value_spans)?.into_shared();
        let kind = match key {
            D::Int8 => DictKeyKind::Int8,
            D::Int16 => DictKeyKind::Int16,
            D::Int32 => DictKeyKind::Int32,
            D::Int64 => DictKeyKind::Int64,
            D::UInt8 => DictKeyKind::UInt8,
            D::UInt16 => DictKeyKind::UInt16,
            D::UInt32 => DictKeyKind::UInt32,
            D::UInt64 => DictKeyKind::UInt64,
            _ => return Err(invalid_ir_concat()),
        };
        let keys = remap_ir_keys(kind, spans, &key_spans, &dicts, len)?;
        (keys, Arc::new(values))
    };
    Ok(IrColumn::new(
        C::Dictionary {
            keys: Box::new(keys),
            values,
        },
        0,
        len,
        None,
    )?)
}

fn fold_dict_validity(keys: IrColumn, outer: IrNulls) -> Result<IrColumn> {
    let (data, offset, len, inner) = keys.into_parts();
    let validity = if let Some(inner) = inner {
        use par1_ir::bit::BitChunks;

        // Gather already put both windows into output row order. Intersect
        // them word by word so validity lives only on the resulting keys.
        fn chunks(mask: par1_ir::Mask<'_>) -> BitChunks<'_> {
            BitChunks::new(mask.bytes(), mask.offset(), mask.len())
        }
        let outer = chunks(outer.mask());
        let inner = chunks(inner.mask());
        let mut bits = BitBufferBuilder::try_with_capacity(len)?;
        for (i, (outer, inner)) in outer.iter_padded().zip(inner.iter_padded()).enumerate() {
            bits.append_word(outer & inner, (len - i * 64).min(64));
        }
        IrNulls::from_valid_bits(bits.finish_bitmap())
    } else {
        outer
    };
    Ok(IrColumn::new(data, offset, len, Some(validity))?)
}

#[derive(Clone, Copy)]
enum DictKeyKind {
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
}

impl DictKeyKind {
    fn width(self) -> usize {
        match self {
            Self::Int8 | Self::UInt8 => 1,
            Self::Int16 | Self::UInt16 => 2,
            Self::Int32 | Self::UInt32 => 4,
            Self::Int64 | Self::UInt64 => 8,
        }
    }

    fn max_key(self) -> u64 {
        match self {
            Self::Int8 => i8::MAX as u64,
            Self::Int16 => i16::MAX as u64,
            Self::Int32 => i32::MAX as u64,
            Self::Int64 => i64::MAX as u64,
            Self::UInt8 => u64::from(u8::MAX),
            Self::UInt16 => u64::from(u16::MAX),
            Self::UInt32 => u64::from(u32::MAX),
            Self::UInt64 => u64::MAX,
        }
    }

    fn source_bytes(self, data: &C) -> Result<&[u8]> {
        match (self, data) {
            (Self::Int8, C::Int8(v)) => values_scalar_bytes(v),
            (Self::Int16, C::Int16(v)) => values_scalar_bytes(v),
            (Self::Int32, C::Int32(v)) => values_scalar_bytes(v),
            (Self::Int64, C::Int64(v)) => values_scalar_bytes(v),
            (Self::UInt8, C::UInt8(v)) => values_scalar_bytes(v),
            (Self::UInt16, C::UInt16(v)) => values_scalar_bytes(v),
            (Self::UInt32, C::UInt32(v)) => values_scalar_bytes(v),
            (Self::UInt64, C::UInt64(v)) => values_scalar_bytes(v),
            _ => Err(invalid_ir_concat()),
        }
    }

    /// SAFETY: `ptr` must be valid for reads of `self.width()` initialized bytes.
    #[inline]
    unsafe fn read(self, ptr: *const u8) -> Result<usize> {
        // SAFETY: caller guarantees `self.width()` readable bytes at `ptr`.
        let key = unsafe {
            match self {
                Self::Int8 => usize::try_from(ptr.cast::<i8>().read()).ok(),
                Self::Int16 => usize::try_from(ptr.cast::<i16>().read_unaligned()).ok(),
                Self::Int32 => usize::try_from(ptr.cast::<i32>().read_unaligned()).ok(),
                Self::Int64 => usize::try_from(ptr.cast::<i64>().read_unaligned()).ok(),
                Self::UInt8 => Some(usize::from(ptr.read())),
                Self::UInt16 => Some(usize::from(ptr.cast::<u16>().read_unaligned())),
                Self::UInt32 => usize::try_from(ptr.cast::<u32>().read_unaligned()).ok(),
                Self::UInt64 => usize::try_from(ptr.cast::<u64>().read_unaligned()).ok(),
            }
        };
        key.ok_or_else(invalid_ir_concat)
    }

    /// SAFETY: `ptr` must be valid for writes of `self.width()` bytes.
    #[inline]
    unsafe fn write(self, ptr: *mut u8, value: u64) {
        // SAFETY: caller guarantees `self.width()` writable bytes at `ptr`.
        unsafe {
            match self.width() {
                1 => ptr.write(value as u8),
                2 => ptr.cast::<u16>().write_unaligned(value as u16),
                4 => ptr.cast::<u32>().write_unaligned(value as u32),
                8 => ptr.cast::<u64>().write_unaligned(value),
                _ => unreachable!("valid dictionary key width"),
            }
        }
    }
}

#[inline(never)]
unsafe fn remap_ir_keys_bytes(
    kind: DictKeyKind,
    spans: &[Span<'_>],
    key_spans: &[Span<'_>],
    dicts: &[&Arc<IrColumn>],
    len: usize,
    mut dst: *mut u8,
) -> Result<Option<IrNulls>> {
    let width = kind.width();
    let max_key = kind.max_key();
    let mut valid = BitBufferBuilder::try_with_capacity(len)?;
    let mut nulls = 0;
    let mut base = 0usize;
    for ((part, key_part), values) in spans.iter().zip(key_spans).zip(dicts) {
        let (column, start) = part.source.expect("validated span");
        let (source, key_at) = key_part.source.expect("key span");
        let all = kind.source_bytes(source.data())?;
        let at = (source.offset() + key_at)
            .checked_mul(width)
            .ok_or_else(invalid_ir_concat)?;
        let byte_len = part.len.checked_mul(width).ok_or_else(invalid_ir_concat)?;
        let data = all
            .get(at..at.checked_add(byte_len).ok_or_else(invalid_ir_concat)?)
            .ok_or_else(invalid_ir_concat)?;
        let parent_valid = column.nulls().map(IrNulls::mask);
        let key_valid = source.nulls().map(IrNulls::mask);
        for i in 0..part.len {
            let is_valid = parent_valid.is_none_or(|v| v.is_valid(start + i))
                && key_valid.is_none_or(|v| v.is_valid(key_at + i));
            let out_val = if is_valid {
                // SAFETY: `i * width + width <= data.len()`.
                let key = unsafe { kind.read(data.as_ptr().add(i * width))? };
                if key >= values.len() {
                    return Err(invalid_ir_concat());
                }
                let remapped = sum_rows([base, key])?;
                let as_u64 = u64::try_from(remapped).map_err(|_| dict_key_overflow(remapped))?;
                if as_u64 > max_key {
                    return Err(dict_key_overflow(remapped));
                }
                as_u64
            } else {
                nulls += 1;
                0
            };
            // SAFETY: caller reserved `len * width` writable bytes at `dst`.
            unsafe {
                kind.write(dst, out_val);
                dst = dst.add(width);
            }
            valid.append(is_valid);
        }
        base = sum_rows([base, values.len()])?;
    }
    Ok((nulls != 0).then(|| IrNulls::from_valid_bits(valid.finish_bitmap())))
}

#[inline(never)]
fn remap_ir_keys_unit<U: Scalar>(
    kind: DictKeyKind,
    spans: &[Span<'_>],
    key_spans: &[Span<'_>],
    dicts: &[&Arc<IrColumn>],
    len: usize,
) -> Result<(Values<U>, Option<IrNulls>)> {
    let mut keys = Vec::<U>::with_capacity(len);
    // SAFETY: `keys` has capacity for `len` elements of `U` (`size_of::<U>() == kind.width()`).
    let valid = unsafe {
        let v = remap_ir_keys_bytes(
            kind,
            spans,
            key_spans,
            dicts,
            len,
            keys.as_mut_ptr().cast::<u8>(),
        )?;
        keys.set_len(len);
        v
    };
    Ok((Values::Owned(keys), valid))
}

#[inline(never)]
fn remap_ir_keys(
    kind: DictKeyKind,
    spans: &[Span<'_>],
    key_spans: &[Span<'_>],
    dicts: &[&Arc<IrColumn>],
    len: usize,
) -> Result<IrColumn> {
    let (data, valid) = match kind {
        DictKeyKind::Int8 => {
            let (k, v) = remap_ir_keys_unit::<u8>(kind, spans, key_spans, dicts, len)?;
            (C::Int8(reinterpret_values(k)), v)
        }
        DictKeyKind::UInt8 => {
            let (k, v) = remap_ir_keys_unit::<u8>(kind, spans, key_spans, dicts, len)?;
            (C::UInt8(k), v)
        }
        DictKeyKind::Int16 => {
            let (k, v) = remap_ir_keys_unit::<u16>(kind, spans, key_spans, dicts, len)?;
            (C::Int16(reinterpret_values(k)), v)
        }
        DictKeyKind::UInt16 => {
            let (k, v) = remap_ir_keys_unit::<u16>(kind, spans, key_spans, dicts, len)?;
            (C::UInt16(k), v)
        }
        DictKeyKind::Int32 => {
            let (k, v) = remap_ir_keys_unit::<u32>(kind, spans, key_spans, dicts, len)?;
            (C::Int32(reinterpret_values(k)), v)
        }
        DictKeyKind::UInt32 => {
            let (k, v) = remap_ir_keys_unit::<u32>(kind, spans, key_spans, dicts, len)?;
            (C::UInt32(k), v)
        }
        DictKeyKind::Int64 => {
            let (k, v) = remap_ir_keys_unit::<u64>(kind, spans, key_spans, dicts, len)?;
            (C::Int64(reinterpret_values(k)), v)
        }
        DictKeyKind::UInt64 => {
            let (k, v) = remap_ir_keys_unit::<u64>(kind, spans, key_spans, dicts, len)?;
            (C::UInt64(k), v)
        }
    };
    Ok(IrColumn::new(data, 0, len, valid)?)
}

/// Running representability bound for coalescing a single column across
/// joined windows.
pub(crate) struct IrColumnBudget(IrBudget);

impl IrColumnBudget {
    pub(crate) fn new(first: &IrColumn) -> Result<Self> {
        Ok(Self(IrBudget::new(IrWindow::whole(first))?))
    }

    pub(crate) fn admits(&self, next: &IrColumn) -> bool {
        self.0.admits(IrWindow::whole(next)).unwrap_or(false)
    }

    pub(crate) fn add(&mut self, next: &IrColumn) -> Result<()> {
        self.0.add(IrWindow::whole(next))
    }
}

/// Running representability bounds for native coalescing. Each check walks
/// only the incoming batch's column tree, not its rows or earlier batches.
pub(crate) struct IrCoalesceBudget {
    columns: Vec<IrBudget>,
}

impl IrCoalesceBudget {
    pub(crate) fn new(first: &IrBatch) -> Result<Self> {
        let columns = first
            .columns()
            .iter()
            .map(|col| IrBudget::new(IrWindow::whole(col)))
            .collect::<Result<_>>()?;
        Ok(Self { columns })
    }

    pub(crate) fn admits(&self, next: &IrBatch) -> bool {
        self.columns.len() == next.num_columns()
            && self
                .columns
                .iter()
                .zip(next.columns())
                .all(|(budget, col)| budget.admits(IrWindow::whole(col)).unwrap_or(false))
    }

    /// Records an admitted batch in the running totals.
    pub(crate) fn add(&mut self, next: &IrBatch) -> Result<()> {
        if self.columns.len() != next.num_columns() {
            return Err(invalid_ir_concat());
        }
        for (budget, col) in self.columns.iter_mut().zip(next.columns()) {
            budget.add(IrWindow::whole(col))?;
        }
        Ok(())
    }
}

struct IrBudget {
    total: usize,
    max: usize,
    dictionary: Option<(Arc<IrColumn>, bool)>,
    children: Vec<Self>,
}

impl IrBudget {
    fn new(window: IrWindow<'_>) -> Result<Self> {
        let (charge, children) = window.measure()?;
        Ok(Self {
            total: charge.used,
            max: charge.max,
            dictionary: charge.dictionary.map(|values| (Arc::clone(values), true)),
            children: children.iter().map(Self::new).collect::<Result<_>>()?,
        })
    }

    fn admits(&self, window: IrWindow<'_>) -> Result<bool> {
        let (charge, children) = window.measure()?;
        if let (Some((first, true)), Some(next)) = (&self.dictionary, charge.dictionary)
            && Arc::ptr_eq(first, next)
        {
            return Ok(true);
        }
        if self
            .total
            .checked_add(charge.used)
            .is_none_or(|total| total > self.max)
        {
            return Ok(false);
        }
        let children = children.iter();
        if children.len() != self.children.len() {
            return Ok(false);
        }
        for (budget, child) in self.children.iter().zip(children) {
            if !budget.admits(child)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn add(&mut self, window: IrWindow<'_>) -> Result<()> {
        let (charge, children) = window.measure()?;
        self.total = self.total.saturating_add(charge.used);
        if let Some((first, shared)) = &mut self.dictionary {
            *shared &= charge
                .dictionary
                .is_some_and(|next| Arc::ptr_eq(first, next));
        }
        let children = children.iter();
        if children.len() != self.children.len() {
            return Err(invalid_ir_concat());
        }
        for (budget, child) in self.children.iter_mut().zip(children) {
            budget.add(child)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct IrWindow<'a> {
    column: &'a IrColumn,
    start: usize,
    len: usize,
}

struct IrCharge<'a> {
    used: usize,
    max: usize,
    dictionary: Option<&'a Arc<IrColumn>>,
}

struct IrChildren<'a> {
    single: Option<IrWindow<'a>>,
    fields: &'a [IrColumn],
    start: usize,
    len: usize,
}

impl<'a> IrChildren<'a> {
    fn iter(&self) -> impl ExactSizeIterator<Item = IrWindow<'a>> + use<'a> {
        let Self {
            single,
            fields,
            start,
            len,
        } = *self;
        (0..fields.len() + usize::from(single.is_some())).map(move |i| match single {
            Some(child) => child,
            None => IrWindow {
                column: &fields[i],
                start,
                len,
            },
        })
    }
}

impl<'a> IrWindow<'a> {
    fn whole(column: &'a IrColumn) -> Self {
        Self {
            column,
            start: 0,
            len: column.len(),
        }
    }

    fn measure(self) -> Result<(IrCharge<'a>, IrChildren<'a>)> {
        if self
            .start
            .checked_add(self.len)
            .is_none_or(|end| end > self.column.len())
        {
            return Err(invalid_ir_concat());
        }
        let start = self.column.offset() + self.start;
        let end = start + self.len;
        let mut charge = IrCharge {
            used: 0,
            max: usize::MAX,
            dictionary: None,
        };
        let mut children = IrChildren {
            single: None,
            fields: &[],
            start,
            len: self.len,
        };
        let offset_span = |offsets: &Offsets| {
            let first = read_offset(offsets, start)?;
            let last = read_offset(offsets, end)?;
            Ok::<_, ParquetError>((
                first,
                last.checked_sub(first).ok_or_else(invalid_ir_concat)?,
            ))
        };
        match self.column.data() {
            C::Binary { offsets, .. } => {
                charge.used = offset_span(offsets)?.1;
                charge.max = offset_max(offsets);
            }
            C::List {
                offsets,
                sizes: None,
                child,
            } => {
                let (start, len) = offset_span(offsets)?;
                charge.used = len;
                charge.max = offset_max(offsets);
                children.single = Some(IrWindow {
                    column: child,
                    start,
                    len,
                });
            }
            C::List {
                offsets,
                sizes: Some(_),
                child,
            } => {
                // Views need not be ordered or disjoint. Concatenation keeps
                // the source child once and rebases every view into that copy.
                let len = if self.len == 0 { 0 } else { child.len() };
                charge.used = len;
                charge.max = offset_max(offsets);
                children.single = Some(IrWindow {
                    column: child,
                    start: 0,
                    len,
                });
            }
            C::FixedSizeList { child, size } => {
                let start = start.checked_mul(*size).ok_or_else(invalid_ir_concat)?;
                let len = self.len.checked_mul(*size).ok_or_else(invalid_ir_concat)?;
                children.single = Some(IrWindow {
                    column: child,
                    start,
                    len,
                });
            }
            C::Struct(fields) => children.fields = fields,
            C::Dictionary { keys, values } => {
                charge.used = values.len();
                charge.max = Self::key_capacity(keys.data())?;
                charge.dictionary = Some(values);
                children.single = Some(IrWindow::whole(values));
            }
            _ => {}
        }
        Ok((charge, children))
    }

    fn key_capacity(keys: &C) -> Result<usize> {
        let max = match keys {
            C::Int8(_) => i8::MAX as u64,
            C::Int16(_) => i16::MAX as u64,
            C::Int32(_) => i32::MAX as u64,
            C::Int64(_) => i64::MAX as u64,
            C::UInt8(_) => u8::MAX as u64,
            C::UInt16(_) => u16::MAX as u64,
            C::UInt32(_) => u32::MAX as u64,
            C::UInt64(_) => u64::MAX,
            _ => return Err(invalid_ir_concat()),
        };
        Ok(usize::try_from(max).unwrap_or(usize::MAX).saturating_add(1))
    }
}

fn offset_max(offsets: &Offsets) -> usize {
    match offsets {
        Offsets::I32(_) => <i32 as Offset>::MAX_OFFSET,
        Offsets::I64(_) => <i64 as Offset>::MAX_OFFSET,
    }
}

#[cfg(test)]
mod ir_tests {
    use super::*;

    fn batch(ty: D, column: IrColumn) -> IrBatch {
        let len = column.len();
        IrBatch::with_schema(
            Schema::new(vec![IrField::new("c", ty, true)]),
            vec![column],
            len,
        )
        .unwrap()
    }

    fn tiny_dict(values: Arc<IrColumn>, keys: Vec<i8>, validity: Option<IrNulls>) -> IrColumn {
        let len = keys.len();
        let keys = IrColumn::new(C::Int8(Values::Owned(keys)), 0, len, validity).unwrap();
        IrColumn::new(
            C::Dictionary {
                keys: Box::new(keys),
                values,
            },
            0,
            len,
            None,
        )
        .unwrap()
    }

    fn dict_type() -> D {
        D::Dictionary(Box::new(D::Int8), Box::new(D::Int32))
    }

    fn dict_values(values: Vec<i32>) -> Arc<IrColumn> {
        let len = values.len();
        Arc::new(
            IrColumn::new(C::Int32(Values::Owned(values)), 0, len, None)
                .unwrap()
                .into_shared(),
        )
    }

    #[test]
    fn compact_concat_moves_single_batch_and_preserves_zero_column_rows() {
        let values = vec![10, 20];
        let ptr = values.as_ptr();
        let first = batch(
            D::Int32,
            IrColumn::new(C::Int32(Values::Owned(values)), 0, 2, None).unwrap(),
        );
        let schema = Arc::clone(first.schema_arc());
        let result = concat_ir_batches(&schema, vec![first]).unwrap();
        let C::Int32(values) = result.columns()[0].data() else {
            panic!("expected i32")
        };
        assert_eq!(values.as_slice().unwrap().as_ptr(), ptr);

        let schema = Arc::new(Schema::new(vec![]));
        let batches = [2, 3].map(|len| IrBatch::new(Arc::clone(&schema), vec![], len).unwrap());
        let result = concat_ir_batches(&schema, batches.into()).unwrap();
        assert_eq!(result.row_count(), 5);
        assert_eq!(result.num_columns(), 0);
    }

    #[test]
    fn compact_concat_sliced_lists_counts_only_appended_bits() {
        let ty = D::List(Box::new(IrField::new("item", D::Int32, true)));
        let valid = |start: usize, len: usize| {
            let mut bits = BitBufferBuilder::new(start + len + 2);
            bits.append_slice(&(0..start + len + 2).map(|i| i % 3 != 0).collect::<Vec<_>>());
            IrNulls::from_valid_bits(bits.finish_bitmap())
                .slice(start, len)
                .unwrap()
        };
        let make = |len: usize, bias: i32| {
            batch(
                ty.clone(),
                IrColumn::new(
                    C::List {
                        offsets: Offsets::I32(Values::Owned((0..len as i32 + 3).collect())),
                        sizes: None,
                        child: Box::new(
                            IrColumn::new(
                                C::Int32(Values::Owned((bias..bias + len as i32 + 4).collect())),
                                2,
                                len + 2,
                                Some(valid(5, len + 2)),
                            )
                            .unwrap(),
                        ),
                    },
                    2,
                    len,
                    Some(valid(7, len)),
                )
                .unwrap(),
            )
        };
        let first = make(63, 0);
        let second = make(70, 100);
        let schema = Arc::clone(first.schema_arc());
        let result = concat_ir_batches(&schema, vec![first, second]).unwrap();
        let column = &result.columns()[0];
        let C::List { offsets, child, .. } = column.data() else {
            panic!("expected list");
        };
        assert!((0..=133).all(|i| offsets.get(i).unwrap() == Some(i)));
        let C::Int32(lanes) = child.data() else {
            panic!("expected Int32");
        };
        assert!(
            lanes
                .as_slice()
                .unwrap()
                .iter()
                .copied()
                .eq((4..67).chain(104..174))
        );
        for column in [column, child.as_ref()] {
            // Both windows start at validity bit 7: parent directly, child
            // after the list offsets skip two of the sliced child's rows.
            let expected = (0..63).chain(0..70).map(|i| (i + 7) % 3 != 0);
            let mask = column.nulls().unwrap().mask();
            assert_eq!(
                mask.known_valid_count(),
                Some(expected.clone().filter(|&v| v).count())
            );
            assert!(expected.enumerate().all(|(i, v)| mask.is_valid(i) == v));
        }
    }

    #[test]
    fn compact_concat_shared_dictionary_is_unchanged() {
        let values = dict_values(vec![15; 128]);
        let make = || batch(dict_type(), tiny_dict(Arc::clone(&values), vec![127], None));
        let first = make();
        let mut budget = IrCoalesceBudget::new(&first).unwrap();
        let second = make();
        assert!(budget.admits(&second));
        budget.add(&second).unwrap();
        assert!(budget.admits(&make()));
        let other = batch(dict_type(), tiny_dict(dict_values(vec![35]), vec![0], None));
        assert!(!budget.admits(&other));
        let schema = Arc::clone(first.schema_arc());
        let result = concat_ir_batches(&schema, vec![first, second]).unwrap();
        let C::Dictionary {
            keys,
            values: actual,
        } = result.columns()[0].data()
        else {
            panic!("expected dictionary")
        };
        assert!(Arc::ptr_eq(actual, &values));
        let C::Int8(keys) = keys.data() else {
            panic!("expected keys")
        };
        assert_eq!(keys.as_slice().unwrap(), &[127, 127]);
    }

    #[test]
    fn compact_coalesce_distinct_dictionary_disables_shared_bypass() {
        let values = dict_values(vec![15; 64]);
        let same = || batch(dict_type(), tiny_dict(Arc::clone(&values), vec![63], None));
        let mut budget = IrCoalesceBudget::new(&same()).unwrap();
        assert!(budget.admits(&same()));
        let different = batch(
            dict_type(),
            tiny_dict(dict_values(vec![15; 64]), vec![63], None),
        );
        assert!(budget.admits(&different));
        budget.add(&different).unwrap();
        assert!(!budget.admits(&same()));
    }

    #[test]
    fn compact_views_and_i32_offsets_across_sparse_and_dense_words() {
        use par1_kernel::plain::decode_bytes::view_of;

        use crate::compact::compact_column;
        use crate::selection::WindowSelection;

        let pattern: [&[u8]; 4] = [b"", b"a", b"external view value", b"abc"];
        let mut bytes = Vec::new();
        let mut offsets = vec![0];
        let mut views = Vec::new();
        for i in 0..160 {
            let value = pattern[i % pattern.len()];
            views.push(view_of(value, 0, bytes.len() as u32));
            bytes.extend_from_slice(value);
            offsets.push(bytes.len() as i32);
        }
        let mut keep = BitBufferBuilder::new(140);
        keep.append_slice(
            &(0..140)
                .map(|i| match i {
                    0..64 => i % 11 == 0,
                    64..128 => i % 7 != 0,
                    _ => i % 2 == 0,
                })
                .collect::<Vec<_>>(),
        );
        let selection = WindowSelection::from_mask(keep.finish_bitmap().mask());
        let source = IrColumn::new(
            C::Binary {
                offsets: Offsets::I32(Values::Owned(offsets)),
                values: Values::Owned(bytes.clone()),
            },
            5,
            140,
            None,
        )
        .unwrap();
        let backing = Values::Owned(bytes).into_shared();
        let ptr = backing.bytes().as_ptr();
        let view_column = IrColumn::new(
            C::View {
                views: Values::Owned(views.clone()),
                buffers: vec![backing],
            },
            5,
            140,
            None,
        )
        .unwrap();
        let binary = compact_column(source, &D::Binary, &selection).unwrap();
        let views_out = compact_column(view_column, &D::BinaryView, &selection).unwrap();
        let C::View {
            views: out,
            buffers,
        } = views_out.data()
        else {
            panic!("expected views")
        };
        assert_eq!(buffers[0].bytes().as_ptr(), ptr);
        let C::Binary { offsets, values } = binary.data() else {
            panic!("expected binary")
        };
        for (output, input) in selection.selected_indices().enumerate() {
            let input = input + 5;
            assert_eq!(out.as_slice().unwrap()[output], views[input]);
            let start = offsets.get(output).unwrap().unwrap();
            let end = offsets.get(output + 1).unwrap().unwrap();
            assert_eq!(&values.bytes()[start..end], pattern[input % pattern.len()]);
        }
    }

    #[test]
    fn compact_concat_dictionary_puts_outer_and_key_nulls_on_keys() {
        let values = dict_values(vec![10, 20]);
        let mask = |byte| IrNulls::new(Values::Owned(vec![byte]), 1, 3, None).unwrap();
        for shared in [false, true] {
            let make = |values, key_valid, outer_valid| {
                let dict = tiny_dict(values, vec![0, 1, 1], Some(mask(key_valid)));
                let (data, offset, len, _) = dict.into_parts();
                batch(
                    dict_type(),
                    IrColumn::new(data, offset, len, Some(mask(outer_valid))).unwrap(),
                )
            };
            let a = make(Arc::clone(&values), 0b1110, 0b1010);
            let b = make(
                if shared {
                    Arc::clone(&values)
                } else {
                    dict_values(vec![30, 40])
                },
                0b1100,
                0b0110,
            );
            let schema = Arc::clone(a.schema_arc());
            let out = concat_ir_batches(&schema, vec![a, b]).unwrap();
            let column = &out.columns()[0];
            assert!(column.nulls().is_none());
            let C::Dictionary {
                keys,
                values: actual,
            } = column.data()
            else {
                panic!("expected dictionary")
            };
            assert_eq!(Arc::ptr_eq(actual, &values), shared);
            let validity = keys.nulls().unwrap().mask();
            assert!(
                (0..6)
                    .map(|i| validity.is_valid(i))
                    .eq([true, false, true, false, true, false])
            );
            let C::Int8(data) = keys.data() else {
                panic!("expected Int8")
            };
            let data = data.as_slice().unwrap();
            assert_eq!(
                [data[0], data[2], data[4]],
                [0, 1, if shared { 1 } else { 3 }]
            );
        }
    }

    #[test]
    fn compact_concat_rejects_key_and_byte_offset_overflow() {
        let first = batch(
            dict_type(),
            tiny_dict(dict_values(vec![0; 128]), vec![127], None),
        );
        let second = batch(dict_type(), tiny_dict(dict_values(vec![1]), vec![0], None));
        let schema = Arc::clone(first.schema_arc());
        let error = concat_ir_batches(&schema, vec![first, second]).unwrap_err();
        assert!(
            matches!(error.kind(), par1_format::errors::ParquetErrorKind::InvalidInput(s) if s.contains("key 128 overflows"))
        );

        // Endpoints are sufficient to reject the combined size; no 2 GiB
        // backing buffer is needed to exercise the checked offset path.
        let bytes = |end| {
            batch(
                D::Binary,
                IrColumn::new(
                    C::Binary {
                        offsets: Offsets::I32(Values::Owned(vec![0, end])),
                        values: Values::Owned(Vec::new()),
                    },
                    0,
                    1,
                    None,
                )
                .unwrap(),
            )
        };
        let first = bytes(i32::MAX);
        let second = bytes(1);
        assert!(!IrCoalesceBudget::new(&first).unwrap().admits(&second));
        let schema = Arc::clone(first.schema_arc());
        let error = concat_ir_batches(&schema, vec![first, second]).unwrap_err();
        assert!(
            matches!(error.kind(), par1_format::errors::ParquetErrorKind::InvalidInput(s) if s.contains("exceeds the 32-bit offset type"))
        );
    }

    #[test]
    fn compact_concat_dictionary_views_requires_shared_backing() {
        let ty = D::Dictionary(Box::new(D::Int8), Box::new(D::Utf8View));
        let make = |shared: bool| {
            let backing = Values::Owned(b"long view value".to_vec());
            let view =
                backing.bytes().len() as u128 | (u128::from(u32::from_le_bytes(*b"long")) << 32);
            let backing = if shared {
                backing.into_shared()
            } else {
                backing
            };
            let ptr = backing.bytes().as_ptr();
            let values = IrColumn::new(
                C::View {
                    views: Values::Owned(vec![view]),
                    buffers: vec![backing],
                },
                0,
                1,
                None,
            )
            .unwrap();
            (
                batch(ty.clone(), tiny_dict(Arc::new(values), vec![0], None)),
                ptr,
            )
        };
        let (a, _) = make(false);
        let (b, _) = make(true);
        let schema = Arc::clone(a.schema_arc());
        assert!(concat_ir_batches(&schema, vec![a, b]).is_err());
        let (a, a_ptr) = make(true);
        let (b, b_ptr) = make(true);
        let out = concat_ir_batches(&schema, vec![a, b]).unwrap();
        let C::Dictionary { values, .. } = out.columns()[0].data() else {
            panic!("expected dictionary")
        };
        let C::View { buffers, .. } = values.data() else {
            panic!("expected views")
        };
        assert_eq!(buffers[0].bytes().as_ptr(), a_ptr);
        assert_eq!(buffers[1].bytes().as_ptr(), b_ptr);
    }

    #[test]
    fn compact_concat_nested_dictionary_remaps_only_valid_keys() {
        let make = |values, keys, validity| {
            let dictionary = tiny_dict(dict_values(values), keys, validity);
            let len = dictionary.len();
            let ty = D::List(Box::new(IrField::new("dict", dict_type(), true)));
            let list = C::List {
                offsets: Offsets::I32(Values::Owned(vec![0, 1, len as i32])),
                sizes: None,
                child: Box::new(dictionary),
            };
            batch(ty, IrColumn::new(list, 1, 1, None).unwrap())
        };
        let first = make(vec![10, 20], vec![0, 1], None);
        let second = make(
            vec![30],
            vec![0, -127, 0],
            Some(IrNulls::new(Values::Owned(vec![0b101]), 0, 3, Some(1)).unwrap()),
        );
        assert!(IrCoalesceBudget::new(&first).unwrap().admits(&second));
        let schema = Arc::clone(first.schema_arc());
        let result = concat_ir_batches(&schema, vec![first, second]).unwrap();
        let C::List { offsets, child, .. } = result.columns()[0].data() else {
            panic!("expected list")
        };
        assert_eq!(offsets.get(2).unwrap(), Some(3));
        let C::Dictionary { keys, values } = child.data() else {
            panic!("expected dictionary")
        };
        let C::Int8(data) = keys.data() else {
            panic!("expected keys")
        };
        assert_eq!(data.as_slice().unwrap(), &[1, 0, 2]);
        assert!(!keys.nulls().unwrap().mask().is_valid(1));
        let C::Int32(data) = values.data() else {
            panic!("expected values")
        };
        assert_eq!(data.as_slice().unwrap(), &[10, 20, 30]);
    }

    #[test]
    fn compact_coalesce_views_charge_actual_retained_children() {
        let make = |large: bool, child_len: usize| {
            let item = Box::new(IrField::new("item", D::Null, true));
            let ty = if large {
                D::LargeListView(item)
            } else {
                D::ListView(item)
            };
            let lane = |v: Vec<i32>| {
                if large {
                    Offsets::I64(Values::Owned(v.into_iter().map(i64::from).collect()))
                } else {
                    Offsets::I32(Values::Owned(v))
                }
            };
            let list = C::List {
                offsets: lane(vec![1, 2, 0, 2, 1]),
                sizes: Some(lane(vec![1, 2, 1, 2, 1])),
                child: Box::new(IrColumn::new(C::Null, 0, child_len, None).unwrap()),
            };
            batch(ty, IrColumn::new(list, 1, 3, None).unwrap())
        };
        let first = make(false, i32::MAX as usize - 5);
        let second = make(false, 5);
        let mut budget = IrCoalesceBudget::new(&first).unwrap();
        assert!(budget.admits(&second));
        budget.add(&second).unwrap();
        assert!(!budget.admits(&second));

        for large in [false, true] {
            let first = make(large, 4);
            let second = make(large, 5);
            assert!(IrCoalesceBudget::new(&first).unwrap().admits(&second));
            let schema = Arc::clone(first.schema_arc());
            let batch = concat_ir_batches(&schema, vec![first, second]).unwrap();
            let C::List {
                offsets,
                sizes,
                child,
            } = batch.columns()[0].data()
            else {
                panic!("expected view")
            };
            assert_eq!(child.len(), 9);
            assert!(
                (0..6)
                    .map(|i| offsets.get(i).unwrap().unwrap())
                    .eq([2, 0, 2, 6, 4, 6])
            );
            let sizes = sizes.as_ref().unwrap();
            assert!(
                (0..6)
                    .map(|i| sizes.get(i).unwrap().unwrap())
                    .eq([2, 1, 2, 2, 1, 2])
            );
        }
    }

    #[test]
    fn compact_coalesce_list_budgets_charge_only_the_active_child_window() {
        let make = |offsets, start| {
            let ty = D::List(Box::new(IrField::new("item", D::Null, true)));
            let list = C::List {
                offsets: Offsets::I32(Values::Owned(offsets)),
                sizes: None,
                child: Box::new(IrColumn::new(C::Null, 0, i32::MAX as usize, None).unwrap()),
            };
            batch(ty, IrColumn::new(list, start, 1, None).unwrap())
        };
        let first = make(vec![0, i32::MAX - 2], 0);
        let last_two = make(vec![0, i32::MAX - 2, i32::MAX], 1);
        let mut budget = IrCoalesceBudget::new(&first).unwrap();
        assert!(budget.admits(&last_two));
        budget.add(&last_two).unwrap();
        assert!(!budget.admits(&last_two));
    }

    #[test]
    fn concat_and_compact_views_ignore_null_slots_and_keep_seen_buffers_zero_copy() {
        fn long_view(bytes: &[u8], buf_idx: u32, off: u32) -> u128 {
            let prefix = u32::from_le_bytes(bytes[..4].try_into().unwrap());
            u128::from(bytes.len() as u32)
                | (u128::from(prefix) << 32)
                | (u128::from(buf_idx) << 64)
                | (u128::from(off) << 96)
        }

        // Build two backing buffers: one already seen (`seen_buf`, 4 KiB) and
        // one sparse new buffer (`new_buf`, 16 KiB) with only one 20-byte string.
        let mut seen_raw = vec![b'a'; 4096];
        seen_raw[0..20].copy_from_slice(b"already-seen-string!");
        let seen_buf = Values::Shared(bytes::Bytes::from(seen_raw).into());
        let seen_key = (seen_buf.bytes().as_ptr(), seen_buf.bytes().len());

        let mut new_raw = vec![b'b'; 16 * 1024];
        new_raw[100..120].copy_from_slice(b"sparse-newly-loaded!");
        let new_buf = Values::Shared(bytes::Bytes::from(new_raw).into());

        // Row 0: valid view into `seen_buf`.
        // Row 1: NULL with garbage `> 12B` view pointing to invalid buffer 99!
        // Row 2: valid view into `new_buf`.
        let garbage_null_view =
            u128::from(8000u32) | (u128::from(99u32) << 64) | (u128::from(1234u32) << 96);
        let views_vec = vec![
            long_view(b"already-seen-string!", 0, 0),
            garbage_null_view,
            long_view(b"sparse-newly-loaded!", 1, 100),
        ];
        let mut valid_bits = BitBufferBuilder::new(3);
        valid_bits.append_slice(&[true, false, true]);
        let nulls = Some(IrNulls::from_valid_bits(valid_bits.finish_bitmap()));

        let col = IrColumn::new(
            C::View {
                views: Values::Owned(views_vec.clone()),
                buffers: vec![
                    seen_buf.clone_shared().unwrap(),
                    new_buf.clone_shared().unwrap(),
                ],
            },
            0,
            3,
            nulls.clone(),
        )
        .unwrap();

        // 1. `concat_ir_batches` must ignore the NULL slot's invalid buffer index.
        let b1 = batch(D::Utf8View, col.clone());
        let b2 = batch(D::Utf8View, col.clone());
        let schema = Arc::clone(b1.schema_arc());
        let combined = concat_ir_batches(&schema, vec![b1, b2]).unwrap();
        let C::View {
            views: comb_views,
            buffers: comb_bufs,
        } = combined.columns()[0].data()
        else {
            panic!("expected View");
        };
        assert_eq!(comb_views.as_slice().unwrap()[1], 0);
        assert_eq!(comb_views.as_slice().unwrap()[4], 0);
        assert_eq!(comb_bufs.len(), 2);

        // 2. `compact_sparse_view_column` must ignore NULL slot bytes on pass 1,
        //    keep `seen_buf` zero-copy (same pointer), and compact only `new_buf`.
        let compacted =
            crate::compact::compact_sparse_view_column(col, &[seen_key], 4096, false).unwrap();
        let C::View {
            views: comp_views,
            buffers: comp_bufs,
        } = compacted.data()
        else {
            panic!("expected View");
        };
        assert_eq!(comp_bufs.len(), 2);
        assert_eq!(comp_bufs[0].bytes().as_ptr(), seen_key.0);
        assert_eq!(comp_bufs[1].bytes(), b"sparse-newly-loaded!");
        let vs = comp_views.as_slice().unwrap();
        assert_eq!((vs[0] >> 64) as u32, 0);
        assert_eq!(vs[1], 0);
        assert_eq!((vs[2] >> 64) as u32, 1);
        assert_eq!((vs[2] >> 96) as u32, 0);

        // 3. When only NULL slots look long (`total_live_bytes == 0`), drop
        //    buffers and zero the stale NULL slot.
        let all_null_col = IrColumn::new(
            C::View {
                views: Values::Owned(vec![garbage_null_view]),
                buffers: vec![new_buf],
            },
            0,
            1,
            Some(IrNulls::from_valid_bits({
                let mut b = BitBufferBuilder::new(1);
                b.append(false);
                b.finish_bitmap()
            })),
        )
        .unwrap();
        let cleaned =
            crate::compact::compact_sparse_view_column(all_null_col, &[], 4096, false).unwrap();
        let C::View {
            views: cleaned_views,
            buffers: cleaned_bufs,
        } = cleaned.data()
        else {
            panic!("expected View");
        };
        assert!(cleaned_bufs.is_empty());
        assert_eq!(cleaned_views.as_slice().unwrap(), &[0]);
    }
}
