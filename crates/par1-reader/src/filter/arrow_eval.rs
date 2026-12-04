//! Temporary adapters from public Arrow callbacks to native residuals.

use std::sync::{Arc, Mutex};

use par1_arrow::convert::{
    ArrowBatchConverter, ArrowColumnConverter, boolean_array_to_bitmap, type_to_arrow,
};
use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::{DataType, Schema};
use par1_ir::{Bitmap, IrBatch, IrColumn};

use super::{ArrayEvaluator, BatchEvaluator, IrBatchEvaluator, IrColumnEvaluator};

pub(super) fn column_evaluator(
    evaluator: Arc<dyn ArrayEvaluator>,
    ty: &DataType,
) -> Result<Arc<dyn IrColumnEvaluator>> {
    Ok(Arc::new(Column {
        evaluator,
        converter: Mutex::new(ArrowColumnConverter::new(type_to_arrow(ty)?)),
    }))
}

pub(super) fn batch_evaluator(
    evaluator: Arc<dyn BatchEvaluator>,
    schema: Arc<Schema>,
) -> Result<Arc<dyn IrBatchEvaluator>> {
    Ok(Arc::new(Batch {
        evaluator,
        converter: Mutex::new(ArrowBatchConverter::try_new(schema)?),
    }))
}

struct Column {
    evaluator: Arc<dyn ArrayEvaluator>,
    converter: Mutex<ArrowColumnConverter>,
}

impl IrColumnEvaluator for Column {
    fn evaluate(&self, values: &IrColumn, _: &DataType) -> Result<Bitmap> {
        let values = values.clone_shared()?;
        let array = {
            let mut converter = self.converter.lock().map_err(|_| poisoned())?;
            // SAFETY: the column is a validated decoder output, possibly
            // narrowed or gathered by the native residual pipeline.
            unsafe { converter.convert_trusted(values)? }
        };
        boolean_array_to_bitmap(&self.evaluator.evaluate(array.as_ref())?)
    }

    fn null_matches(&self) -> bool {
        self.evaluator.null_matches()
    }
}

struct Batch {
    evaluator: Arc<dyn BatchEvaluator>,
    converter: Mutex<ArrowBatchConverter>,
}

impl IrBatchEvaluator for Batch {
    fn evaluate(&self, batch: &IrBatch) -> Result<Bitmap> {
        let arrow = {
            let columns = batch
                .columns()
                .iter()
                .map(IrColumn::clone_shared)
                .collect::<par1_ir::Result<Vec<_>>>()?;
            let batch = IrBatch::new(Arc::clone(batch.schema_arc()), columns, batch.row_count())?;
            let mut converter = self.converter.lock().map_err(|_| poisoned())?;
            // SAFETY: the batch contains validated decoder outputs in the
            // projection's schema order; compaction preserves their layout.
            unsafe { converter.convert_trusted(batch)? }
        };
        boolean_array_to_bitmap(&self.evaluator.evaluate(&arrow)?)
    }
}

fn poisoned() -> ParquetError {
    ParquetError::General("Arrow callback converter is poisoned".into())
}
