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
