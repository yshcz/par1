//! Decodes selected rows from one row group into output batches.
//!
//! The decoder works on a window of rows at a time. Filters narrow the
//! selection before the decoder assembles output columns. A row's position
//! within the group stays available throughout, so virtual columns can
//! recover its original file position even after filtering.

mod binding;
mod budget;
mod columns;
mod demand;
mod expr_eval;
mod filters;
mod join;
mod metrics;
mod output;
mod residency;
mod row_group;
mod state;
mod survival;
mod virtual_columns;
mod window;

pub(crate) use binding::{BoundColumn, BoundLeaf, ColumnUsage, FilterBinding, RowBudget};
pub(crate) use demand::{DecodeStep, LeafDemand, ResidencySource, Resident};
#[cfg(test)]
pub(crate) use filters::cold_filter_keys;
pub(crate) use filters::{FilterRuntime, RowGroupFilterPlan};
pub use metrics::ScanMetrics;
pub(crate) use output::OutputPlan;
pub(crate) use residency::{ChunkBytes, ChunkInput};
pub(crate) use row_group::{RowGroupDecoder, RowGroupDecoderConfig};
pub(crate) use state::{DecodeState, PROJECTION_NONE_FILTER_WINDOW};
pub(crate) use virtual_columns::VirtualColumnPlan;
