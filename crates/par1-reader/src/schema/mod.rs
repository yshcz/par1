//! Native Parquet schema targets.

mod primitive;
mod retarget;
mod tests;
mod visitor;

use par1_ir::schema::{FieldMatching, ParquetField, ParquetFieldKind};

const MAX_NESTING_DEPTH: usize = 256;

use std::sync::Arc;

use par1_ir::schema::TimeUnit;

struct SchemaOptions {
    force_view_types: bool,
    binary_as_string: bool,
    int96_time_unit: TimeUnit,
    int96_timezone: Option<Arc<str>>,
}

impl Default for SchemaOptions {
    fn default() -> Self {
        Self {
            force_view_types: false,
            binary_as_string: false,
            int96_time_unit: TimeUnit::Nanosecond,
            int96_timezone: None,
        }
    }
}
