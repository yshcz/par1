//! Pure column and batch transformations over already-decoded
//! [`par1_ir::IrColumn`] and [`par1_ir::IrBatch`] values.
//!
//! Operations in this module—compaction, span gathering, concatenation, and
//! byte-view retention accounting—consume [`crate::selection`] views and masks
//! without referencing decoder or reader state.

mod common;
pub(crate) mod compact;
mod compact_fixed;
pub(crate) mod concat;
pub(crate) mod gather;
pub(crate) mod retention;

pub(crate) use compact::{
    compact_column, compact_column_view, compact_shared_column, compact_sparse_view_column,
    compact_validity, compact_validity_view,
};
pub(crate) use concat::{concat_ir_batches, concat_ir_columns};
pub(crate) use gather::gather_u16_indices;
pub(crate) use retention::{retained_batch_bytes, unique_retained_column_bytes};
