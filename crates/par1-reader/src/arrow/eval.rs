//! Arrow callbacks over native filter inputs.

use std::sync::{Arc, Mutex, OnceLock};

use arrow_schema::DataType as ArrowType;
use par1_arrow::convert::{
    ArrowBatchConverter, ArrowColumnConverter, boolean_array_to_bitmap, type_to_arrow,
};
use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::DataType;
use par1_ir::{Bitmap, IrBatch, IrColumn};

use super::{ArrayEvaluator, BatchEvaluator};
use crate::filter::{IrBatchEvaluator, IrColumnEvaluator};

pub(super) fn column_evaluator(evaluator: Arc<dyn ArrayEvaluator>) -> Arc<dyn IrColumnEvaluator> {
    Arc::new(Column {
        evaluator,
        data_type: OnceLock::new(),
    })
}

pub(super) fn batch_evaluator(evaluator: Arc<dyn BatchEvaluator>) -> Arc<dyn IrBatchEvaluator> {
    Arc::new(Batch {
        evaluator,
        converter: Mutex::new(None),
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
        // SAFETY: the column is a validated decoder output, possibly
        // narrowed or gathered by the native residual pipeline. The
        // resolved logical type is fixed for this filter throughout a read.
        let array = unsafe { converter.convert_trusted(values)? };
        boolean_array_to_bitmap(&self.evaluator.evaluate(array.as_ref())?)
    }

    fn null_matches(&self) -> bool {
        self.evaluator.null_matches()
    }
}

struct Batch {
    evaluator: Arc<dyn BatchEvaluator>,
    converter: Mutex<Option<ArrowBatchConverter>>,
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
            let mut state = self.converter.lock().map_err(|_| {
                ParquetError::General("Arrow callback converter is poisoned".into())
            })?;
            let converter = match &mut *state {
                Some(converter) => converter,
                slot @ None => slot.insert(ArrowBatchConverter::try_new(Arc::clone(
                    batch.schema_arc(),
                ))?),
            };
            // SAFETY: the batch contains validated decoder outputs in the
            // projection's schema order; compaction preserves their layout.
            unsafe { converter.convert_trusted(batch)? }
        };
        boolean_array_to_bitmap(&self.evaluator.evaluate(&arrow)?)
    }
}
