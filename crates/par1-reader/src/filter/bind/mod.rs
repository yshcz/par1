//! Column target and scalar predicate binding against Parquet and IR schemas.

pub(crate) mod bound;
pub(crate) mod float;
pub(crate) mod scalar;
pub(crate) mod target;

pub(crate) use target::{
    FilterTarget, compile_pred_with_semantics, compile_virtual_pred, resolve_batch_columns,
    resolve_filter_target,
};
#[cfg(test)]
pub(crate) use target::{compile_pred, find_struct_leaf, resolve_target};
