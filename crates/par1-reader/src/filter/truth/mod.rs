//! Three-valued Kleene logic primitives shared across pruning and evaluation:
//! - [`TruthSet`]: 3-bit possible-truth upper bound (`{T, F, U}`) for metadata
//!   pruning (row-group statistics, Bloom filters, and page indexes).
//! - [`TruthMask`]: per-row three-valued bitmap for window and batch evaluation.

pub(crate) mod mask;
pub(crate) mod set;

pub(crate) use mask::TruthMask;
pub(crate) use set::TruthSet;
