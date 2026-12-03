//! Arrow callbacks over native filter inputs.

use std::sync::{Arc, OnceLock};

use crate::convert::{
    ArrowBatchConverter, ArrowColumnConverter, boolean_array_to_bitmap, schema_to_arrow,
    type_to_arrow,
};
use arrow_schema::{DataType as ArrowType, SchemaRef};
use par1_format::errors::Result;
use par1_ir::schema::DataType;
use par1_ir::{Bitmap, IrBatch, IrColumn};

use super::{ArrayEvaluator, BatchEvaluator};
use par1_reader::filter::{IrBatchEvaluator, IrColumnEvaluator};

pub(super) fn column_evaluator(evaluator: Arc<dyn ArrayEvaluator>) -> Arc<dyn IrColumnEvaluator> {
    Arc::new(Column {
        evaluator,
        data_type: OnceLock::new(),
    })
}

pub(super) fn batch_evaluator(evaluator: Arc<dyn BatchEvaluator>) -> Arc<dyn IrBatchEvaluator> {
    Arc::new(Batch {
        evaluator,
        schema: OnceLock::new(),
    })
}

struct Column {
    evaluator: Arc<dyn ArrayEvaluator>,
    data_type: OnceLock<ArrowType>,
}

impl IrColumnEvaluator for Column {
    fn evaluate(&self, values: &IrColumn, data_type: &DataType) -> Result<Bitmap> {
        let arrow_type = match self.data_type.get() {
            Some(arrow_type) => arrow_type,
            None => {
                let arrow_type = type_to_arrow(data_type)?;
                self.data_type.get_or_init(|| arrow_type)
            }
        };
        // The native dictionary evaluator already caches the opaque result
        // when it works on dictionary values. Do not serialize column
        // callbacks from independent row groups on a second cache.
        let mut converter = ArrowColumnConverter::new(arrow_type.clone());
        let values = values.clone_shared()?;
        // SAFETY: only the Arrow builder can install this private adapter,
        // and its native evaluator is never exposed to callers. The decoder
        // supplies validated, possibly compacted columns of the resolved
        // logical type, which is fixed for this registered filter.
        let array = unsafe { converter.convert_trusted(values)? };
        boolean_array_to_bitmap(&self.evaluator.evaluate(array.as_ref())?)
    }

    fn null_matches(&self) -> bool {
        self.evaluator.null_matches()
    }
}

struct Batch {
    evaluator: Arc<dyn BatchEvaluator>,
    schema: OnceLock<SchemaRef>,
}

impl IrBatchEvaluator for Batch {
    fn evaluate(&self, batch: &IrBatch) -> Result<Bitmap> {
        let schema = match self.schema.get() {
            Some(schema) => schema,
            None => {
                let schema = schema_to_arrow(batch.schema())?;
                self.schema.get_or_init(|| schema)
            }
        };
        let mut converter =
            ArrowBatchConverter::with_schemas(Arc::clone(batch.schema_arc()), Arc::clone(schema));
        let columns = batch
            .columns()
            .iter()
            .map(IrColumn::clone_shared)
            .collect::<par1_ir::Result<Vec<_>>>()?;
        let batch = IrBatch::new(Arc::clone(batch.schema_arc()), columns, batch.row_count())?;
        // SAFETY: only the Arrow builder installs this private evaluator,
        // which callers cannot invoke directly through a native filter.
        // The decoder sends validated, possibly compacted batches of the
        // fixed filter projection in schema order.
        let arrow = unsafe { converter.convert_trusted(batch)? };
        boolean_array_to_bitmap(&self.evaluator.evaluate(&arrow)?)
    }
}
