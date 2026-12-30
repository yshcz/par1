//! Parquet write execution and option translation for DataFusion.

pub(crate) mod options;
mod parallel;
pub(crate) mod sink;

use std::sync::Arc;

use datafusion_common::Result;
use datafusion_datasource::file_sink_config::FileSinkConfig;
use datafusion_physical_expr_common::sort_expr::LexRequirement;
use datafusion_physical_plan::ExecutionPlan;

use crate::options::Par1Options;

pub use options::table_parquet_options_to_write_options;
pub use sink::{Par1Sink, create_writer_physical_plan};

pub(crate) fn create_writer_plan(
    input: Arc<dyn ExecutionPlan>,
    conf: FileSinkConfig,
    options: &Par1Options,
    order_requirements: Option<LexRequirement>,
) -> Result<Arc<dyn ExecutionPlan>> {
    sink::create_writer_physical_plan(
        input,
        conf,
        options.table_options().clone(),
        order_requirements,
    )
}
