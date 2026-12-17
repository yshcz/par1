//! Pure column-level transformations, coalescing/budgeting helpers, byte-view
//! buffer rewriting, and retention policy thresholds over [`par1_ir::IrColumn`]
//! and [`par1_ir::IrData`].

pub(crate) mod coalesce;
mod common;
pub(crate) mod compact;
pub(crate) mod gather;
mod raw;
pub(crate) mod retention;
pub(crate) mod views;

pub(crate) use coalesce::{
    IrCoalesceBudget, IrColumnBudget, concat_ir_batches, concat_ir_columns, retained_batch_bytes,
    unique_retained_column_bytes,
};
pub(crate) use compact::{
    compact_column, compact_column_view, compact_shared_column, compact_sparse_view_column,
    compact_validity,
};
pub(crate) use gather::gather_u16_indices;
