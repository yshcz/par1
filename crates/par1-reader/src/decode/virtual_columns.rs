//! Execution planning, coordinate validation, schema extension, and batch
//! materialization for synthesized [`VirtualColumn`]s.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::FooterView;
use par1_ir::buffer::{BufPool, IrBuf};
use par1_ir::schema::{IrSchema, IrType};
use par1_ir::{IrColumn, IrData};

use crate::selection::{SelectedIndexChunk, SelectionView, WindowSelection};
use crate::settings::VirtualColumn;

/// Compact runtime discriminant for one synthesized virtual column (its field
/// name, nullability, and metadata live in the output [`IrSchema`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VirtualColumnKind {
    RowNumber,
    RowGroupIndex,
}

impl VirtualColumnKind {
    #[inline]
    const fn from_setting(col: &VirtualColumn) -> Self {
        match col {
            VirtualColumn::RowNumber(_) => Self::RowNumber,
            VirtualColumn::RowGroupIndex(_) => Self::RowGroupIndex,
        }
    }

    /// Width in bytes of one materialized scalar value of this kind.
    #[inline]
    pub(crate) const fn value_bytes(self) -> usize {
        match self {
            Self::RowNumber => size_of::<i64>(),
            Self::RowGroupIndex => size_of::<i32>(),
        }
    }
}

/// Pre-validated, scan-scoped execution plan for synthesized virtual columns.
///
/// Stored as `Option<Arc<VirtualColumnPlan>>` on [`OutputPlan`](super::OutputPlan)
/// so scans without virtual columns carry zero runtime allocation, zero
/// per-row-group `Arc` reference-count traffic, and no offset lookups.
#[derive(Debug)]
pub(crate) struct VirtualColumnPlan {
    kinds: Box<[VirtualColumnKind]>,
    row_bytes: usize,
    file_row_offsets: Box<[i64]>,
}

impl VirtualColumnPlan {
    /// Validates each configured [`VirtualColumn`]'s fixed [`IrType`] and
    /// appends its field after `base`'s physical fields, preserving `base`'s
    /// schema metadata (and pointer identity when `virtual_columns` is empty).
    pub(crate) fn validate_and_extend_schema(
        base: &Arc<IrSchema>,
        virtual_columns: &[VirtualColumn],
    ) -> Result<Arc<IrSchema>> {
        if virtual_columns.is_empty() {
            return Ok(Arc::clone(base));
        }
        for col in virtual_columns {
            match col {
                VirtualColumn::RowNumber(field) if *field.data_type() != IrType::Int64 => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "VirtualColumn::RowNumber field {:?} must have type Int64, got {}",
                        field.name(),
                        field.data_type()
                    )));
                }
                VirtualColumn::RowGroupIndex(field) if *field.data_type() != IrType::Int32 => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "VirtualColumn::RowGroupIndex field {:?} must have type Int32, got {}",
                        field.name(),
                        field.data_type()
                    )));
                }
                VirtualColumn::RowNumber(_) | VirtualColumn::RowGroupIndex(_) => {}
            }
        }
        let mut fields = Vec::with_capacity(base.fields().len() + virtual_columns.len());
        fields.extend(base.fields().iter().cloned());
        fields.extend(virtual_columns.iter().map(|col| col.field().clone()));
        Ok(Arc::new(IrSchema::new_with_metadata(
            fields,
            base.metadata().clone(),
        )))
    }

    /// Validates file-global coordinate bounds against `footer` for every row
    /// group index in `planned_rgs` (reading only row-group row counts so lazy
    /// footers decode zero column chunks) and builds a shared execution plan,
    /// or returns `Ok(None)` when `virtual_columns` is empty.
    pub(crate) fn build(
        virtual_columns: &[VirtualColumn],
        footer: FooterView<'_>,
        planned_rgs: impl IntoIterator<Item = usize>,
    ) -> Result<Option<Arc<Self>>> {
        if virtual_columns.is_empty() {
            return Ok(None);
        }

        let kinds: Box<[VirtualColumnKind]> = virtual_columns
            .iter()
            .map(VirtualColumnKind::from_setting)
            .collect();
        let row_bytes = kinds
            .iter()
            .fold(0usize, |acc, k| acc.saturating_add(k.value_bytes()));
        let has_row_number = kinds.contains(&VirtualColumnKind::RowNumber);
        let has_row_group_index = kinds.contains(&VirtualColumnKind::RowGroupIndex);

        let mut max_rg: Option<usize> = None;
        for rg_idx in planned_rgs {
            if has_row_group_index && i32::try_from(rg_idx).is_err() {
                return Err(row_group_index_overflow(rg_idx));
            }
            max_rg = Some(max_rg.map_or(rg_idx, |cur| cur.max(rg_idx)));
        }

        let file_row_offsets = if has_row_number && let Some(max_rg) = max_rg {
            let mut offsets = Vec::with_capacity(max_rg + 1);
            let mut acc: u64 = 0;
            for rg_idx in 0..=max_rg {
                let Some(rg) = footer.get_row_group(rg_idx) else {
                    return Err(ParquetError::general_fmt(format_args!(
                        "The file has {} row groups, no row group {rg_idx}",
                        footer.num_row_groups()
                    )));
                };
                let rg_rows = rg.num_rows();
                let rows_u64 = u64::try_from(rg_rows).map_err(|_| {
                    ParquetError::general_fmt(format_args!("Row group {rg_idx} has {rg_rows} rows"))
                })?;
                let offset = i64::try_from(acc).map_err(|_| {
                    ParquetError::general_fmt(format_args!(
                        "Row group {rg_idx} starting row offset {acc} exceeds i64::MAX for \
                         VirtualColumn::RowNumber"
                    ))
                })?;
                if rg_rows > 0 && offset.checked_add(rg_rows - 1).is_none() {
                    return Err(row_number_overflow(rg_idx));
                }
                offsets.push(offset);
                acc = acc.saturating_add(rows_u64);
            }
            offsets.into_boxed_slice()
        } else {
            Box::new([])
        };

        Ok(Some(Arc::new(Self {
            kinds,
            row_bytes,
            file_row_offsets,
        })))
    }

    /// Constructs a plan directly from kinds and explicit offsets for unit
    /// tests that exercise [`RowGroupDecoder`](super::RowGroupDecoder)
    /// coordinate bounds without a file footer.
    #[cfg(test)]
    pub(crate) fn for_test(kinds: Vec<VirtualColumnKind>, file_row_offsets: Vec<i64>) -> Arc<Self> {
        let kinds = kinds.into_boxed_slice();
        let row_bytes = kinds
            .iter()
            .fold(0usize, |acc, k| acc.saturating_add(k.value_bytes()));
        Arc::new(Self {
            kinds,
            row_bytes,
            file_row_offsets: file_row_offsets.into_boxed_slice(),
        })
    }

    /// Number of configured virtual columns.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.kinds.len()
    }

    /// Total scalar value bytes materialized per row across all virtual columns.
    #[inline]
    pub(crate) fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// File-global starting row index of row 0 in `row_group`.
    #[inline]
    pub(crate) fn file_row_offset(&self, row_group: usize) -> i64 {
        self.file_row_offsets.get(row_group).copied().unwrap_or(0)
    }

    /// Appends one materialized [`IrColumn`] per configured virtual column for
    /// the rows selected by `selection` inside a window anchored at `rg_start`.
    pub(crate) fn materialize_into(
        &self,
        row_group: usize,
        rg_start: usize,
        selection: &WindowSelection,
        output_columns: usize,
        mut pool: Option<&mut BufPool>,
        out: &mut Vec<IrColumn>,
    ) -> Result<()> {
        let view = selection.as_view();
        let take = view.selected_count();
        let file_row_offset = self.file_row_offset(row_group);
        for (v_idx, &kind) in self.kinds.iter().enumerate() {
            let schema_col_idx = output_columns + v_idx;
            let column = match kind {
                VirtualColumnKind::RowGroupIndex => materialize_row_group_index(
                    row_group,
                    take,
                    schema_col_idx,
                    pool.as_deref_mut(),
                )?,
                VirtualColumnKind::RowNumber => {
                    let base = checked_view_row_base(row_group, file_row_offset, rg_start, view)?;
                    let mut values = take_pooled_vec::<i64>(pool.as_deref_mut(), schema_col_idx);
                    values.reserve(take);
                    append_row_numbers(base, view, &mut values);
                    debug_assert_eq!(values.len(), take);
                    IrColumn::try_new(IrData::from_scalar(IrBuf::from_vec(values)), 0, take, None)?
                }
            };
            out.push(column);
        }
        Ok(())
    }
}

#[inline]
fn take_pooled_vec<T: par1_ir::column::Scalar>(
    pool: Option<&mut BufPool>,
    schema_col_idx: usize,
) -> Vec<T> {
    match pool {
        Some(pool) => pool.column_mut(schema_col_idx).take_primary(),
        None => Vec::new(),
    }
}

fn materialize_row_group_index(
    row_group: usize,
    take: usize,
    schema_col_idx: usize,
    pool: Option<&mut BufPool>,
) -> Result<IrColumn> {
    let rg = i32::try_from(row_group).map_err(|_| row_group_index_overflow(row_group))?;
    let mut values = take_pooled_vec::<i32>(pool, schema_col_idx);
    values.resize(take, rg);
    Ok(IrColumn::try_new(
        IrData::from_scalar(IrBuf::from_vec(values)),
        0,
        take,
        None,
    )?)
}

fn checked_view_row_base(
    row_group: usize,
    file_row_offset: i64,
    rg_start: usize,
    view: SelectionView<'_>,
) -> Result<i64> {
    let win_start = i64::try_from(rg_start).map_err(|_| row_number_overflow(row_group))?;
    let base = file_row_offset
        .checked_add(win_start)
        .ok_or_else(|| row_number_overflow(row_group))?;
    if let Some(bounds) = view.selected_bounds() {
        let max_rel = i64::try_from(bounds.end - 1).map_err(|_| row_number_overflow(row_group))?;
        if base.checked_add(max_rel).is_none() {
            return Err(row_number_overflow(row_group));
        }
    }
    Ok(base)
}

#[inline]
fn append_row_numbers(base: i64, view: SelectionView<'_>, values: &mut Vec<i64>) {
    view.for_each_selected_chunk(|chunk| match chunk {
        SelectedIndexChunk::Range(range) => values.extend(range.map(|i| base + i as i64)),
        SelectedIndexChunk::Index(idx) => values.push(base + idx as i64),
    });
}

#[cold]
fn row_number_overflow(row_group: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "Row group {row_group} row numbers exceed i64::MAX for VirtualColumn::RowNumber"
    ))
}

#[cold]
fn row_group_index_overflow(row_group: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "Row group index {row_group} exceeds i32::MAX for VirtualColumn::RowGroupIndex"
    ))
}
