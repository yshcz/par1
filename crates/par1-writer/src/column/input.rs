//! Checked access to leaf storage and its logical windows.

use par1_format::errors::{ParquetError, Result};
use par1_ir::column::{ColumnData, Scalar, Values};
use par1_ir::{IrColumn, Mask};

pub(crate) fn invalid(expected: &str) -> ParquetError {
    ParquetError::InvalidInput(format!("Incompatible column storage: expected {expected}"))
}

pub(crate) fn validity(input: &IrColumn) -> Option<Mask<'_>> {
    input.nulls().map(par1_ir::IrNulls::mask)
}

pub(crate) fn window<'a, T: Scalar>(values: &'a Values<T>, column: &IrColumn) -> Result<&'a [T]> {
    Ok(&values.as_slice()?[column.offset()..column.offset() + column.len()])
}

pub(crate) fn dictionary_values(column: &IrColumn) -> Option<&IrColumn> {
    match column.data() {
        ColumnData::Dictionary { values, .. } => Some(values),
        _ => None,
    }
}

/// Selects a window from a native validity mask.
pub(crate) fn mask_window(
    nulls: Option<Mask<'_>>,
    offset: usize,
    len: usize,
) -> Result<Option<Mask<'_>>> {
    Ok(nulls.map(|mask| mask.window(offset, len)).transpose()?)
}

/// Selects a native validity window whose valid count is already known.
pub(crate) fn known_mask_window(
    nulls: Option<Mask<'_>>,
    offset: usize,
    len: usize,
    valid: usize,
) -> Result<Option<Mask<'_>>> {
    Ok(nulls
        .filter(|_| valid != len)
        .map(|mask| mask.window_with_valid(offset, len, valid))
        .transpose()?)
}

/// Counts valid rows in a validated column window.
pub(crate) fn valid_values(nulls: Option<Mask<'_>>, offset: usize, rows: usize) -> usize {
    nulls
        .filter(|n| n.known_valid_count() != Some(n.len()))
        .map_or(rows, |mask| {
            mask.window(offset, rows)
                .expect("validated column window")
                .valid_count()
        })
}
