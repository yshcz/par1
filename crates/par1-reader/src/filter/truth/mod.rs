//! Three-valued logic (SQL `TRUE` / `FALSE` / `UNKNOWN`) row-mask operations.

mod mask;

pub(crate) use mask::TruthMask;
