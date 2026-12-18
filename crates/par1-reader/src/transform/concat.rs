//! Column and batch concatenation over already-decoded [`par1_ir::IrColumn`]
//! and [`par1_ir::IrBatch`] values.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::{IrSchema, IrType as D};
use par1_ir::{IrBatch, IrColumn};

use super::gather::{Span, gather_merging_dicts};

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
