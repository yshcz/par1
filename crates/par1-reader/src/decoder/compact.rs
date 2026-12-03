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
                    buffers.push(backing[index].clone());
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
    let (keys, values, validity) = if shared {
        (
            gather(key, true, &key_spans)?,
            Arc::clone(first),
            concat_ir_validity(spans, len)?,
        )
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
        (keys, Arc::new(values), None)
    };
    Ok(IrColumn::new(
        C::Dictionary {
            keys: Box::new(keys),
            values,
        },
        0,
        len,
        validity,
    )?)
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
    /// 32-bit offsets spanning `total` child items, with the child's own
    /// budget for `List`/`Map` values.
    Offsets {
        total: usize,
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
        match array.data_type() {
            DataType::Utf8 | DataType::Binary => Self::Offsets {
                total: offsets_span(array),
                child: None,
            },
            DataType::List(_) | DataType::Map(_, _) => Self::Offsets {
                total: offsets_span(array),
                child: Some(Box::new(Self::new(nested_values(array)))),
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
                    total: values.len(),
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
                    .map(|c| Self::new(c.as_ref()))
                    .collect(),
            ),
            DataType::LargeList(_) | DataType::FixedSizeList(_, _) => {
                Self::Values(Box::new(Self::new(nested_values(array))))
            }
            _ => Self::Unbounded,
        }
    }

    fn admits(&self, next: &dyn Array) -> bool {
        match self {
            Self::Unbounded => true,
            Self::Offsets { total, child } => {
                i32::try_from(total.saturating_add(offsets_span(next))).is_ok()
                    && child.as_ref().is_none_or(|c| c.admits(nested_values(next)))
            }
            Self::Dictionary {
                max_keys,
                values,
                shared,
                total,
            } => {
                let next_values = next.as_any_dictionary().values();
                (*shared && Arc::ptr_eq(values, next_values))
                    || total.saturating_add(next_values.len()) <= *max_keys
            }
            Self::Struct(children) => {
                let next = next
                    .as_any()
                    .downcast_ref::<StructArray>()
                    .expect("StructArray downcast");
                children
                    .iter()
                    .zip(next.columns())
                    .all(|(c, col)| c.admits(col.as_ref()))
            }
            Self::Values(child) => child.admits(nested_values(next)),
        }
    }

    fn add(&mut self, next: &dyn Array) {
        match self {
            Self::Unbounded => {}
            Self::Offsets { total, child } => {
                *total = total.saturating_add(offsets_span(next));
                if let Some(c) = child {
                    c.add(nested_values(next));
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
                *total = total.saturating_add(next_values.len());
            }
            Self::Struct(children) => {
                let next = next
                    .as_any()
                    .downcast_ref::<StructArray>()
                    .expect("StructArray downcast");
                for (c, col) in children.iter_mut().zip(next.columns()) {
                    c.add(col.as_ref());
                }
            }
            Self::Values(child) => child.add(nested_values(next)),
        }
    }
}

/// Number of child items the 32-bit offsets of a `Utf8`, `Binary`, `List`
/// or `Map` array span.
fn offsets_span(array: &dyn Array) -> usize {
    let offsets: &[i32] = match array.data_type() {
        DataType::Utf8 => array.as_string::<i32>().value_offsets(),
        DataType::Binary => array.as_binary::<i32>().value_offsets(),
        DataType::List(_) => array.as_list::<i32>().value_offsets(),
        DataType::Map(_, _) => array.as_map().value_offsets(),
        _ => unreachable!("offsets_span on {}", array.data_type()),
    };
    offsets
        .last()
        .zip(offsets.first())
        .map_or(0, |(&end, &start)| (end - start).max(0) as usize)
}

/// The child array of a `List`, `LargeList`, `FixedSizeList` or `Map`
/// (its entries struct).
fn nested_values(array: &dyn Array) -> &dyn Array {
    match array.data_type() {
        DataType::List(_) => array.as_list::<i32>().values().as_ref(),
        DataType::LargeList(_) => array.as_list::<i64>().values().as_ref(),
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
        let second = make();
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
}

#[cfg(test)]
mod tests {
    use arrow_array::{Int32Array, StringArray, UInt8Array};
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
