//! Row-level filter evaluation over virtual coordinates and materialized
//! native columns and batches.

pub(crate) mod materialized;
pub(crate) mod virtual_eval;

pub(crate) use virtual_eval::{eval_virtual_leaf_mask, eval_virtual_window_expr};
