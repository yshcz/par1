//! Decodes selected rows from one row group into output batches.
//!
//! The decoder works on a window of rows at a time. Filters narrow the
//! selection before the decoder assembles output columns. A row's position
//! within the group stays available throughout, so virtual columns can
//! recover its original file position even after filtering.

mod columns;
mod filters;
mod join;
mod output;
mod row_group;
mod state;
mod virtual_columns;
mod window;

pub use filters::AdaptiveFeedback;
pub(crate) use filters::FilterRuntime;
#[cfg(test)]
pub(crate) use filters::{ColdFilterKey, cold_filter_keys, rank_adaptive_filters};
pub(crate) use output::OutputPlan;
pub(crate) use row_group::{RowGroupDecoder, RowGroupInit};
#[cfg(test)]
pub(crate) use state::FilterMetrics;
pub use state::ScanMetrics;
pub(crate) use state::{
    BoundColumn, BoundLeaf, ChunkBytes, ChunkInput, ColumnUsage, DecodeState, DecodeStep,
    FilterBinding, LeafDemand, PROJECTION_NONE_FILTER_WINDOW, ResidencySource, Resident, RowBudget,
};
pub(crate) use virtual_columns::VirtualColumnPlan;
