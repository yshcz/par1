//! Running representability budgets for coalescing decoded [`IrColumn`] chunks
//! across windows without overflowing 32-bit offsets or dictionary keys.

use std::borrow::Cow;

use par1_format::errors::{ParquetError, Result};
use par1_ir::column::DictId;
use par1_ir::schema::IrType;
use par1_ir::{IrColumn, IrData};

use crate::transform::gather::{GatherOffset, dict_key_max};

#[cold]
#[inline(never)]
fn invalid_coalesce_layout() -> ParquetError {
    ParquetError::invalid_input("column layout or range does not match native concatenation")
}

/// Running representability bound for coalescing a single column across windows.
pub(super) struct IrColumnBudget(IrBudget);

impl IrColumnBudget {
    pub(super) fn new(first: &IrColumn, ty: &IrType) -> Result<Self> {
        Ok(Self(IrBudget::new(first, 0, first.len(), ty)?))
    }

    pub(super) fn admits(&self, next: &IrColumn, ty: &IrType) -> bool {
        self.0.admits(next, 0, next.len(), ty).unwrap_or(false)
    }

    pub(super) fn add(&mut self, next: &IrColumn, ty: &IrType) -> Result<()> {
        self.0.add(next, 0, next.len(), ty)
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

type ChildWindow<'a> = (&'a IrColumn, usize, usize, Cow<'a, IrType>);

fn measure_column<'a>(
    col: &'a IrColumn,
    start: usize,
    len: usize,
    ty: &'a IrType,
) -> Result<(IrCharge, Vec<ChildWindow<'a>>)> {
    let end = start.checked_add(len).ok_or_else(invalid_coalesce_layout)?;
    if end > col.len() {
        return Err(invalid_coalesce_layout());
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
        (IrData::List { offsets, child }, IrType::List(f)) => {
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
        (IrData::List { offsets, child }, IrType::Map(map)) => {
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
        (IrData::LargeList { offsets, child }, IrType::LargeList(f)) => {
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
        (IrData::ListView { child, .. }, IrType::ListView(f)) => {
            let child_len = if len == 0 { 0 } else { child.len() };
            charge.used = child_len;
            charge.max = i32::max_usize();
            children.push((child.as_ref(), 0, child_len, Cow::Borrowed(f.data_type())));
        }
        (IrData::LargeListView { child, .. }, IrType::LargeListView(f)) => {
            let child_len = if len == 0 { 0 } else { child.len() };
            charge.used = child_len;
            charge.max = i64::max_usize();
            children.push((child.as_ref(), 0, child_len, Cow::Borrowed(f.data_type())));
        }
        (IrData::FixedSizeList { size, child, .. }, IrType::FixedSizeList(f, _)) => {
            let s = *size as usize;
            children.push((
                child.as_ref(),
                (col.offset() + start) * s,
                len * s,
                Cow::Borrowed(f.data_type()),
            ));
        }
        (IrData::Struct { fields: cols, .. }, IrType::Struct(fields))
            if cols.len() == fields.len() =>
        {
            children.reserve(cols.len());
            let cstart = col.offset() + start;
            for (c, f) in cols.iter().zip(fields.iter()) {
                children.push((c, cstart, len, Cow::Borrowed(f.data_type())));
            }
        }
        (IrData::Dict(dict), IrType::Dict { value, ordered, .. }) => {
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
            | IrData::Struct { .. }
            | IrData::Dict(_),
            _,
        ) => return Err(invalid_coalesce_layout()),
        _ => {}
    }
    Ok((charge, children))
}

impl IrBudget {
    fn new(col: &IrColumn, start: usize, len: usize, ty: &IrType) -> Result<Self> {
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

    fn admits(&self, col: &IrColumn, start: usize, len: usize, ty: &IrType) -> Result<bool> {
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

    fn add(&mut self, col: &IrColumn, start: usize, len: usize, ty: &IrType) -> Result<()> {
        let (charge, children) = measure_column(col, start, len, ty)?;
        self.total = self.total.saturating_add(charge.used);
        if let Some((first, shared, _)) = &mut self.dictionary {
            *shared &= charge.dictionary.is_some_and(|(id, _)| id == *first);
        }
        if children.len() != self.children.len() {
            return Err(invalid_coalesce_layout());
        }
        for (budget, (c, s, l, t)) in self.children.iter_mut().zip(children) {
            budget.add(c, s, l, &t)?;
        }
        Ok(())
    }
}
