//! Applies filters to a window of rows and tracks which rows survive.
//!
//! Filters on virtual columns alone can run before the reader requests
//! stored values. A filter that needs both kinds of columns receives
//! them together for the same selected rows.
//!
//! With adaptive ordering, the decoder uses the cost and number of rows
//! removed by earlier checks to decide which filters to try first.

mod plan;
mod prefilter;
mod recorder;
mod runtime;
mod selection;
mod single;
#[cfg(test)]
mod tests;
mod virtual_pass;

use par1_ir::schema::{BinaryLayout, IrType};

pub(crate) use plan::RowGroupFilterPlan;
#[cfg(test)]
pub(crate) use plan::cold_filter_keys;
pub(crate) use runtime::FilterRuntime;
pub(super) use runtime::{run_filters, run_virtual_prepass};

#[inline]
pub(super) fn is_view_ir_type(ty: &IrType) -> bool {
    matches!(ty, IrType::Utf8View) || ty.binary_layout() == Some(BinaryLayout::BinaryView)
}
