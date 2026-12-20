//! Row-group decoding engine driven by [`ParquetScan`](crate::ParquetScan).

mod columns;
mod filters;
mod join;
mod output;
mod row_group;
mod state;
mod virtual_columns;
mod window;

pub(crate) use filters::{AdaptiveFeedback, FilterRuntime};
#[cfg(test)]
pub(crate) use filters::{cold_filter_keys, rank_adaptive_filters};
pub(crate) use output::OutputPlan;
pub(crate) use row_group::{RowGroupDecoder, RowGroupInit};
#[cfg(test)]
pub(crate) use state::FilterMetrics;
pub use state::ScanMetrics;
pub(crate) use state::{
    BoundColumn, BoundLeaf, ChunkBytes, ChunkInput, ColumnUsage, DecodeState, DecodeStep,
    FilterBinding, LeafDemand, PROJECTION_NONE_FILTER_WINDOW, ResidencySource, Resident, RowBudget,
};
#[cfg(test)]
pub(crate) use virtual_columns::VirtualColumnKind;
pub(crate) use virtual_columns::VirtualColumnPlan;
