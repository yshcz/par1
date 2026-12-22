//! Consolidated integration test binary for `par1-reader`.
//!
//! Compiling all integration modules into one binary compiles `common` and
//! shared Arrow/Parquet dev-dependency generics once instead of eleven times.

mod common;

mod api;
mod composition_invariants;
mod filter_pruning;
mod late_materialization;
mod metadata;
mod metadata_corpus;
mod nested;
mod read;
mod read_corpus;
mod reference_eval;
mod selective_decode;
mod traps;
mod virtual_columns;
mod virtual_filters_and_exclusions;
