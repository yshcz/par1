//! Row-group decoding engine driven by [`FileDecoder`](crate::FileDecoder).

mod columns;
mod filters;
mod join;
mod output;
mod row_group;
mod state;
mod window;

pub(crate) use filters::{AdaptiveFeedback, FilterRuntime};
#[cfg(test)]
pub(crate) use filters::{cold_filter_keys, rank_adaptive_filters};
pub(crate) use output::OutputPlan;
pub(crate) use row_group::{RowGroupDecoder, RowGroupInit};
pub use state::DecodeMetrics;
#[cfg(test)]
pub(crate) use state::FilterMetrics;
pub(crate) use state::{
    BoundColumn, BoundLeaf, ChunkBytes, ChunkInput, ColumnUsage, DecodeState, DecodeStep,
    FilterBinding, LeafDemand, PROJECTION_NONE_FILTER_WINDOW, ResidencySource, Resident, RowBudget,
};
