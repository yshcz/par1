//! Small-batch coalescing for native columns and Arrow arrays.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{
    Array, ArrayRef, DictionaryArray, NullArray, PrimitiveArray, RecordBatch, RecordBatchOptions,
    StructArray, downcast_dictionary_array, make_array,
};
use arrow_buffer::{ArrowNativeType, BooleanBufferBuilder, NullBuffer};
use arrow_data::transform::MutableArrayData;
use arrow_schema::{DataType, SchemaRef};
use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData as C, Offsets, Scalar, Values};
use par1_ir::schema::{DataType as D, Field as IrField, Schema};
use par1_ir::{IrBatch, IrColumn, IrNulls, Offset};

use crate::gather::{Span, gather};

fn invalid_ir_concat() -> ParquetError {
    ParquetError::InvalidInput("column layout or range does not match native concatenation".into())
}

fn sum_rows(lengths: impl IntoIterator<Item = usize>) -> Result<usize> {
    lengths.into_iter().try_fold(0usize, |sum, len| {
        sum.checked_add(len).ok_or_else(invalid_ir_concat)
    })
}

/// Concatenates batches without duplicating a single batch's owned buffers.
#[cfg_attr(not(test), expect(dead_code))] // Used when the row-group decoder produces native batches.
pub(crate) fn concat_ir_batches(
    schema: &Arc<Schema>,
    mut batches: Vec<IrBatch>,
) -> Result<IrBatch> {
    if batches
        .iter()
        .any(|batch| batch.schema() != schema.as_ref())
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

// View payloads are retained by output tables. Promote their backing once
// while owning the inputs; scalar, offset, and validity buffers are copied
// into the concatenation and need no promotion. Dictionaries have their
// own shared values and retain their exact Arc identity.
fn share_view_backing(column: IrColumn) -> Result<IrColumn> {
    if !matches!(
        column.data(),
        C::View { .. } | C::Struct(_) | C::List { .. } | C::FixedSizeList { .. }
    ) {
        return Ok(column);
    }
    let (data, offset, len, nulls) = column.into_parts();
    let data = match data {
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
    if !spans
        .iter()
        .any(|part| part.source.expect("validated span").0.nulls().is_some())
    {
        return Ok(None);
    }
    let mut bits = BitBufferBuilder::try_with_capacity(len)?;
    for part in spans {
        let (column, start) = part.source.expect("validated span");
        if let Some(nulls) = column.nulls() {
            let mask = nulls.mask().window(start, part.len)?;
            bits.try_append_bitmap(mask.bytes(), mask.offset(), mask.len())?;
        } else {
            bits.try_append_n(part.len, true)?;
        }
    }
    Ok(Some(IrNulls::from_valid_bits(bits.finish_bitmap())))
}

fn read_offset(offsets: &Offsets, row: usize) -> Result<usize> {
    offsets.get(row)?.ok_or_else(invalid_ir_concat)
}

fn concat_ir_lists<O: Offset + Scalar>(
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
            let start = read_offset(source, first)?;
            let stop = read_offset(source, end)?;
            let count = stop.checked_sub(start).ok_or_else(invalid_ir_concat)?;
            let mut previous = start;
            for row in first..end {
                let at = read_offset(source, row)?;
                if !(previous..=stop).contains(&at) {
                    return Err(invalid_ir_concat());
                }
                offsets.push(O::try_from_usize(sum_rows([base, at - start])?)?);
                previous = at;
            }
            children.push(span(child, start, count));
            base = sum_rows([base, count])?;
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
    let mut buffers = Vec::new();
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
        let mut mapped = vec![None; backing.len()];
        for &view in &source.as_slice()?[first..first + part.len] {
            let mut view = view;
            if view as u32 > 12 {
                let index = (view >> 64) as u32 as usize;
                let id = mapped.get_mut(index).ok_or_else(invalid_ir_concat)?;
                let new = if let Some(id) = *id {
                    id
                } else {
                    let new = u32::try_from(buffers.len()).map_err(|_| invalid_ir_concat())?;
                    buffers.push(backing[index].clone_shared()?);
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
        macro_rules! remap {
            ($lane:ident, $ty:ty) => {
                remap_ir_keys::<$ty>(
                    spans,
                    &key_spans,
                    &dicts,
                    len,
                    |keys| match keys {
                        C::$lane(values) => Some(values),
                        _ => None,
                    },
                    C::$lane,
                )?
            };
        }
        let keys = match key {
            D::Int8 => remap!(Int8, i8),
            D::Int16 => remap!(Int16, i16),
            D::Int32 => remap!(Int32, i32),
            D::Int64 => remap!(Int64, i64),
            D::UInt8 => remap!(UInt8, u8),
            D::UInt16 => remap!(UInt16, u16),
            D::UInt32 => remap!(UInt32, u32),
            D::UInt64 => remap!(UInt64, u64),
            _ => return Err(invalid_ir_concat()),
        };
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

fn remap_ir_keys<K: Scalar + Default + TryFrom<usize>>(
    spans: &[Span<'_>],
    key_spans: &[Span<'_>],
    dicts: &[&Arc<IrColumn>],
    len: usize,
    get: impl Fn(&C) -> Option<&Values<K>>,
    wrap: impl FnOnce(Values<K>) -> C,
) -> Result<IrColumn>
where
    usize: TryFrom<K>,
{
    let mut keys = Vec::with_capacity(len);
    let mut valid = BitBufferBuilder::try_with_capacity(len)?;
    let mut nulls = 0;
    let mut base = 0usize;
    for ((part, key_part), values) in spans.iter().zip(key_spans).zip(dicts) {
        let (column, start) = part.source.expect("validated span");
        let (source, key_at) = key_part.source.expect("key span");
        let data = get(source.data())
            .ok_or_else(invalid_ir_concat)?
            .as_slice()?;
        let at = source.offset() + key_at;
        let data = data.get(at..at + part.len).ok_or_else(invalid_ir_concat)?;
        let parent_valid = column.nulls().map(IrNulls::mask);
        let key_valid = source.nulls().map(IrNulls::mask);
        for (i, &key) in data.iter().enumerate() {
            let is_valid = parent_valid.is_none_or(|v| v.is_valid(start + i))
                && key_valid.is_none_or(|v| v.is_valid(key_at + i));
            if is_valid {
                let key = usize::try_from(key).map_err(|_| invalid_ir_concat())?;
                if key >= values.len() {
                    return Err(invalid_ir_concat());
                }
                let key = sum_rows([base, key])?;
                keys.push(K::try_from(key).map_err(|_| {
                    ParquetError::InvalidInput(format!("Dictionary key {key} overflows key type"))
                })?);
            } else {
                nulls += 1;
                keys.push(K::default());
            }
            valid.append(is_valid);
        }
        base = sum_rows([base, values.len()])?;
    }
    let valid = (nulls != 0).then(|| IrNulls::from_valid_bits(valid.finish_bitmap()));
    Ok(IrColumn::new(wrap(Values::Owned(keys)), 0, len, valid)?)
}

/// Running representability bounds for native coalescing. Each check walks
/// only the incoming batch's column tree, not its rows or earlier batches.
#[cfg_attr(not(test), expect(dead_code))] // Used when the decoder produces native batches.
pub(crate) struct IrCoalesceBudget {
    columns: Vec<IrBudget>,
}

#[cfg_attr(not(test), expect(dead_code))]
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

/// Running totals that decide whether one more batch can join the batches
/// already accumulated for coalescing without overflowing 32-bit offsets
/// (`Utf8`/`Binary`/`List`/`Map`) or the key range of a `Dictionary` with
/// 8- or 16-bit keys (including inside nested containers).
///
/// Built from the first accumulated batch and updated with each batch that
/// joins, so each check costs one pass over the incoming batch's column
/// tree instead of a rescan of everything accumulated so far.
pub(crate) struct CoalesceBudget {
    columns: Vec<Budget>,
}

impl CoalesceBudget {
    pub(crate) fn new(first: &RecordBatch) -> Self {
        Self {
            columns: first
                .columns()
                .iter()
                .map(|c| Budget::new(c.as_ref()))
                .collect(),
        }
    }

    /// Whether `next` can be coalesced with every batch added so far.
    pub(crate) fn admits(&self, next: &RecordBatch) -> bool {
        self.columns
            .iter()
            .zip(next.columns())
            .all(|(budget, col)| budget.admits(col.as_ref()))
    }

    /// Records `next` as accumulated. Call only after [`Self::admits`].
    pub(crate) fn add(&mut self, next: &RecordBatch) {
        for (budget, col) in self.columns.iter_mut().zip(next.columns()) {
            budget.add(col.as_ref());
        }
    }
}

enum Budget {
    /// No limit applies to this array or anything under it.
    Unbounded,
    /// Bounded offsets spanning `total` child items, with the child's own
    /// budget for lists and maps.
    Offsets {
        total: usize,
        max: usize,
        child: Option<Box<Budget>>,
    },
    /// A dictionary whose keys address at most `max_keys` values. While
    /// every batch shares `values`, the batches keep sharing one dictionary
    /// and no limit applies.
    Dictionary {
        max_keys: usize,
        values: ArrayRef,
        shared: bool,
        total: usize,
    },
    Struct(Vec<Budget>),
    /// `LargeList`/`FixedSizeList`: only the values carry a limit.
    Values(Box<Budget>),
}

impl Budget {
    fn new(array: &dyn Array) -> Self {
        Self::new_weighted(array, 1)
    }

    fn new_weighted(array: &dyn Array, weight: usize) -> Self {
        match array.data_type() {
            DataType::Utf8 | DataType::Binary => Self::Offsets {
                total: offsets_span(array).saturating_mul(weight),
                max: i32::MAX as usize,
                child: None,
            },
            DataType::List(_)
            | DataType::Map(_, _)
            | DataType::ListView(_)
            | DataType::LargeListView(_) => Self::Offsets {
                total: offsets_span(array).saturating_mul(weight),
                max: if matches!(array.data_type(), DataType::LargeListView(_)) {
                    <i64 as Offset>::MAX_OFFSET
                } else {
                    i32::MAX as usize
                },
                child: Some(Box::new(Self::new_weighted(
                    nested_values(array),
                    child_weight(array, weight),
                ))),
            },
            DataType::Dictionary(key_type, _) => {
                let max_keys = match key_type.as_ref() {
                    DataType::Int8 => i8::MAX as usize,
                    DataType::UInt8 => u8::MAX as usize,
                    DataType::Int16 => i16::MAX as usize,
                    DataType::UInt16 => u16::MAX as usize,
                    _ => return Self::Unbounded,
                };
                let values = Arc::clone(array.as_any_dictionary().values());
                Self::Dictionary {
                    max_keys,
                    total: values.len().saturating_mul(weight),
                    values,
                    shared: true,
                }
            }
            DataType::Struct(_) => Self::Struct(
                array
                    .as_any()
                    .downcast_ref::<StructArray>()
                    .expect("StructArray downcast")
                    .columns()
                    .iter()
                    .map(|c| Self::new_weighted(c.as_ref(), weight))
                    .collect(),
            ),
            DataType::LargeList(_) | DataType::FixedSizeList(_, _) => {
                Self::Values(Box::new(Self::new_weighted(nested_values(array), weight)))
            }
            _ => Self::Unbounded,
        }
    }

    fn admits(&self, next: &dyn Array) -> bool {
        self.admits_weighted(next, 1)
    }

    fn admits_weighted(&self, next: &dyn Array, weight: usize) -> bool {
        match self {
            Self::Unbounded => true,
            Self::Offsets { total, max, child } => {
                total.saturating_add(offsets_span(next).saturating_mul(weight)) <= *max
                    && child.as_ref().is_none_or(|c| {
                        c.admits_weighted(nested_values(next), child_weight(next, weight))
                    })
            }
            Self::Dictionary {
                max_keys,
                values,
                shared,
                total,
            } => {
                let next_values = next.as_any_dictionary().values();
                (*shared && Arc::ptr_eq(values, next_values))
                    || total.saturating_add(next_values.len().saturating_mul(weight)) <= *max_keys
            }
            Self::Struct(children) => {
                let next = next
                    .as_any()
                    .downcast_ref::<StructArray>()
                    .expect("StructArray downcast");
                children
                    .iter()
                    .zip(next.columns())
                    .all(|(c, col)| c.admits_weighted(col.as_ref(), weight))
            }
            Self::Values(child) => child.admits_weighted(nested_values(next), weight),
        }
    }

    fn add(&mut self, next: &dyn Array) {
        self.add_weighted(next, 1);
    }

    fn add_weighted(&mut self, next: &dyn Array, weight: usize) {
        match self {
            Self::Unbounded => {}
            Self::Offsets { total, child, .. } => {
                *total = total.saturating_add(offsets_span(next).saturating_mul(weight));
                if let Some(c) = child {
                    c.add_weighted(nested_values(next), child_weight(next, weight));
                }
            }
            Self::Dictionary {
                values,
                shared,
                total,
                ..
            } => {
                let next_values = next.as_any_dictionary().values();
                *shared = *shared && Arc::ptr_eq(values, next_values);
                *total = total.saturating_add(next_values.len().saturating_mul(weight));
            }
            Self::Struct(children) => {
                let next = next
                    .as_any()
                    .downcast_ref::<StructArray>()
                    .expect("StructArray downcast");
                for (c, col) in children.iter_mut().zip(next.columns()) {
                    c.add_weighted(col.as_ref(), weight);
                }
            }
            Self::Values(child) => child.add_weighted(nested_values(next), weight),
        }
    }
}

/// The Arrow array transform copies one child range per list view. Each
/// range may cover the entire child, including when views overlap.
fn child_weight(array: &dyn Array, weight: usize) -> usize {
    match array.data_type() {
        DataType::ListView(_) | DataType::LargeListView(_) => weight.saturating_mul(array.len()),
        _ => weight,
    }
}

/// Number of child items spanned by adjacent offsets, or an upper bound
/// on the number copied by the Arrow array transform for a list view.
fn offsets_span(array: &dyn Array) -> usize {
    let offsets: &[i32] = match array.data_type() {
        DataType::Utf8 => array.as_string::<i32>().value_offsets(),
        DataType::Binary => array.as_binary::<i32>().value_offsets(),
        DataType::List(_) => array.as_list::<i32>().value_offsets(),
        DataType::Map(_, _) => array.as_map().value_offsets(),
        DataType::ListView(_) | DataType::LargeListView(_) => {
            return child_weight(array, 1).saturating_mul(nested_values(array).len());
        }
        _ => unreachable!("offsets_span on {}", array.data_type()),
    };
    offsets
        .last()
        .zip(offsets.first())
        .map_or(0, |(&end, &start)| (end - start).max(0) as usize)
}

/// The child array of a list, list view, or map (its entries struct).
fn nested_values(array: &dyn Array) -> &dyn Array {
    match array.data_type() {
        DataType::List(_) => array.as_list::<i32>().values().as_ref(),
        DataType::LargeList(_) => array.as_list::<i64>().values().as_ref(),
        DataType::ListView(_) => array
            .as_any()
            .downcast_ref::<arrow_array::ListViewArray>()
            .expect("ListViewArray downcast")
            .values()
            .as_ref(),
        DataType::LargeListView(_) => array
            .as_any()
            .downcast_ref::<arrow_array::LargeListViewArray>()
            .expect("LargeListViewArray downcast")
            .values()
            .as_ref(),
        DataType::FixedSizeList(_, _) => array.as_fixed_size_list().values().as_ref(),
        DataType::Map(_, _) => array.as_map().entries(),
        _ => unreachable!("nested_values on {}", array.data_type()),
    }
}

/// Concatenates one or more [`RecordBatch`]es sharing `schema` into a single
/// [`RecordBatch`].
pub(crate) fn concat_record_batches(
    schema: &SchemaRef,
    batches: &[RecordBatch],
) -> Result<RecordBatch> {
    debug_assert!(!batches.is_empty());
    if batches.len() == 1 {
        return Ok(batches[0].clone());
    }
    if schema.fields().is_empty() {
        let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
        let options = RecordBatchOptions::new().with_row_count(Some(total));
        return RecordBatch::try_new_with_options(Arc::clone(schema), Vec::new(), &options)
            .map_err(|e| ParquetError::General(format!("Cannot assemble record batch: {e}")));
    }
    let mut columns = Vec::with_capacity(schema.fields().len());
    for c in 0..schema.fields().len() {
        let parts: Vec<ArrayRef> = batches.iter().map(|b| Arc::clone(b.column(c))).collect();
        columns.push(concat_arrays(&parts)?);
    }
    RecordBatch::try_new(Arc::clone(schema), columns)
        .map_err(|e| ParquetError::General(format!("Cannot assemble record batch: {e}")))
}

/// Concatenates one or more arrays of identical data type.
fn concat_arrays(arrays: &[ArrayRef]) -> Result<ArrayRef> {
    if arrays.len() == 1 {
        return Ok(Arc::clone(&arrays[0]));
    }
    match arrays[0].data_type() {
        DataType::Null => {
            let total: usize = arrays.iter().map(|a| a.len()).sum();
            Ok(Arc::new(NullArray::new(total)))
        }
        DataType::Struct(fields) => {
            let total: usize = arrays.iter().map(|a| a.len()).sum();
            let any_nulls = arrays.iter().any(|a| a.nulls().is_some());
            let nulls = any_nulls.then(|| {
                let mut b = BooleanBufferBuilder::new(total);
                for a in arrays {
                    match a.nulls() {
                        Some(n) => b.append_buffer(n.inner()),
                        None => b.append_n(a.len(), true),
                    }
                }
                NullBuffer::new(b.finish())
            });
            let mut children = Vec::with_capacity(fields.len());
            for c in 0..fields.len() {
                let parts: Vec<ArrayRef> = arrays
                    .iter()
                    .map(|a| {
                        Arc::clone(
                            a.as_any()
                                .downcast_ref::<StructArray>()
                                .expect("StructArray downcast")
                                .column(c),
                        )
                    })
                    .collect();
                children.push(concat_arrays(&parts)?);
            }
            let out = StructArray::try_new(fields.clone(), children, nulls)
                .map_err(|e| ParquetError::General(format!("Cannot concat StructArray: {e}")))?;
            Ok(Arc::new(out))
        }
        DataType::Dictionary(_, _) => {
            let first = &arrays[0];
            downcast_dictionary_array! {
                first => concat_dict(first, arrays),
                _ => unreachable!("matched a dictionary type"),
            }
        }
        _ => {
            let array_data: Vec<_> = arrays.iter().map(|a| a.to_data()).collect();
            let refs: Vec<&_> = array_data.iter().collect();
            let total: usize = arrays.iter().map(|a| a.len()).sum();
            let mut mutable = MutableArrayData::try_new(refs, false, total)
                .map_err(|e| ParquetError::General(format!("Cannot concat arrays: {e}")))?;
            for (idx, a) in arrays.iter().enumerate() {
                mutable
                    .try_extend(idx, 0, a.len())
                    .map_err(|e| ParquetError::General(format!("Cannot concat arrays: {e}")))?;
            }
            Ok(make_array(mutable.freeze()))
        }
    }
}

/// Concatenates `arrays`, dictionaries of the key type of `first`, their
/// first element.
fn concat_dict<K: ArrowDictionaryKeyType>(
    first: &DictionaryArray<K>,
    arrays: &[ArrayRef],
) -> Result<ArrayRef> {
    let dicts: Vec<&DictionaryArray<K>> = arrays.iter().map(|a| a.as_dictionary()).collect();
    let shared = dicts
        .iter()
        .all(|d| Arc::ptr_eq(d.values(), first.values()));
    if shared {
        let key_parts: Vec<ArrayRef> = dicts
            .iter()
            .map(|d| Arc::new(d.keys().clone()) as ArrayRef)
            .collect();
        let keys_ref = concat_arrays(&key_parts)?;
        let keys = keys_ref
            .as_any()
            .downcast_ref::<PrimitiveArray<K>>()
            .expect("PrimitiveArray downcast")
            .clone();
        let out = DictionaryArray::<K>::try_new(keys, Arc::clone(dicts[0].values()))
            .map_err(|e| ParquetError::General(format!("Cannot concat DictionaryArray: {e}")))?;
        return Ok(Arc::new(out));
    }

    let total_rows: usize = dicts.iter().map(|d| d.len()).sum();
    let val_parts: Vec<ArrayRef> = dicts.iter().map(|d| Arc::clone(d.values())).collect();
    let combined_values = concat_arrays(&val_parts)?;

    let mut keys: Vec<Option<K::Native>> = Vec::with_capacity(total_rows);
    let mut val_offset = 0usize;
    for d in &dicts {
        for i in 0..d.len() {
            if d.is_null(i) {
                keys.push(None);
            } else {
                let k = d.keys().value(i).as_usize() + val_offset;
                let native = K::Native::from_usize(k).ok_or_else(|| {
                    ParquetError::General(format!("Dictionary key {k} overflows key type"))
                })?;
                keys.push(Some(native));
            }
        }
        val_offset += d.values().len();
    }
    let key_array = PrimitiveArray::<K>::from_iter(keys);
    let out = DictionaryArray::<K>::try_new(key_array, combined_values)
        .map_err(|e| ParquetError::General(format!("Cannot concat DictionaryArray: {e}")))?;
    Ok(Arc::new(out))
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
        assert!(matches!(error, ParquetError::InvalidInput(s) if s.contains("key 128 overflows")));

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
            matches!(error, ParquetError::InvalidInput(s) if s.contains("exceeds the 32-bit offset type"))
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
}

#[cfg(test)]
mod tests {
    use arrow_array::{Int32Array, StringArray, UInt8Array};

    #[test]
    fn compact_arrow_list_view_budget_bounds_overlap_and_nested_offsets() {
        use arrow_array::{LargeListViewArray, ListArray, ListViewArray};
        use arrow_buffer::OffsetBuffer;

        let leaf = Arc::new(Field::new("null", DataType::Null, true));
        let width = i32::MAX / 2 + 1;
        let child: ArrayRef = Arc::new(NullArray::new(width as usize));
        let view = ListViewArray::new(
            Arc::clone(&leaf),
            vec![0].into(),
            vec![width].into(),
            Arc::clone(&child),
            None,
        );
        let budget = Budget::new(&view);
        assert!(!budget.admits(&view));

        let lists = ListArray::new(leaf, OffsetBuffer::new(vec![0, width].into()), child, None);
        let field = Arc::new(Field::new("list", lists.data_type().clone(), false));
        let lists: ArrayRef = Arc::new(lists);
        let view = LargeListViewArray::new(field, vec![0].into(), vec![1].into(), lists, None);
        let budget = Budget::new(&view);
        // The outer i64 offsets fit, but the child's i32 offsets cannot.
        assert!(!budget.admits(&view));
    }
    use arrow_schema::{Field, Schema};

    use super::*;

    fn dict_batch(keys: UInt8Array, values: &ArrayRef) -> RecordBatch {
        let dict: ArrayRef =
            Arc::new(DictionaryArray::<UInt8Type>::try_new(keys, Arc::clone(values)).unwrap());
        let wrapped: ArrayRef = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("d", dict.data_type().clone(), false)),
            Arc::clone(&dict),
        )]));
        let schema = Schema::new(vec![
            Field::new("d", dict.data_type().clone(), false),
            Field::new("s", wrapped.data_type().clone(), false),
        ]);
        RecordBatch::try_new(Arc::new(schema), vec![dict, wrapped]).unwrap()
    }

    fn values(n: usize) -> ArrayRef {
        Arc::new(StringArray::from_iter_values((0..n).map(|i| i.to_string())))
    }

    #[test]
    fn budget_tracks_small_dictionary_keys_across_batches() {
        let keys = || UInt8Array::from(vec![0u8, 0]);
        let shared = values(200);
        let first = dict_batch(keys(), &shared);
        let mut budget = CoalesceBudget::new(&first);

        // A distinct dictionary must fit the key range together with every
        // value accumulated so far: 200 + 55 fits a `u8` key, one more not.
        assert!(budget.admits(&dict_batch(keys(), &values(55))));
        assert!(!budget.admits(&dict_batch(keys(), &values(56))));

        // Batches sharing one dictionary never run out of keys, but they
        // still count against a later distinct one.
        for _ in 0..3 {
            let next = dict_batch(keys(), &shared);
            assert!(budget.admits(&next));
            budget.add(&next);
        }
        assert!(!budget.admits(&dict_batch(keys(), &values(1))));
        budget.add(&dict_batch(keys(), &values(1)));
        assert!(!budget.admits(&dict_batch(keys(), &shared)));
    }

    #[test]
    fn budget_ignores_unbounded_columns() {
        let schema = Arc::new(Schema::new(vec![Field::new("i", DataType::Int32, false)]));
        let batch = |n: i32| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int32Array::from_iter_values(0..n))],
            )
            .unwrap()
        };
        let mut budget = CoalesceBudget::new(&batch(10));
        budget.add(&batch(1000));
        assert!(budget.admits(&batch(1000)));
    }
}
