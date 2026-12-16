//! Small-batch coalescing, retained-byte accounting, and representability
//! budgeting over [`par1_ir::IrColumn`] and [`par1_ir::IrData`].

use std::borrow::Cow;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::AllocId;
use par1_ir::schema::{IrSchema, IrType as D};
use par1_ir::values::DictId;
use par1_ir::{IrBatch, IrColumn, IrData};

use crate::gather::{GatherOffset, Span, dict_key_max, gather_merging_dicts};

#[cold]
#[inline(never)]
fn invalid_ir_concat() -> ParquetError {
    ParquetError::invalid_input("column layout or range does not match native concatenation")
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
        IrData::Fixed { values, .. } => values.allocation_size(),
    };
    let validity_bytes = col.validity().map_or(0, |v| v.bits().allocation_size());
    payload
        .saturating_add(size_of::<IrColumn>())
        .saturating_add(validity_bytes)
}

/// Retained bytes added by `col`, charging each shared byte-view backing buffer
/// `(alloc_id, offset, len)` at most once across `seen_view_bufs`.
pub(crate) fn unique_retained_column_bytes(
    col: &IrColumn,
    seen_view_bufs: &mut Vec<(AllocId, usize, usize)>,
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
        let key = (b.alloc_id(), b.offset(), b.len());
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
    gather_merging_dicts(ty, &spans)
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
        columns.push(gather_merging_dicts(field.data_type(), &spans)?);
    }
    Ok(IrBatch::try_new(Arc::clone(schema), columns, rows)?)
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
