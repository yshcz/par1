//! Native Parquet schema targets.

mod primitive;
mod tests;
mod visitor;

use par1_ir::schema::{ParquetField, ParquetFieldKind};

const MAX_NESTING_DEPTH: usize = 256;
