//! Arrow fixtures for tests of writer internals.

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::{Field, Schema as ArrowSchema};
use par1_arrow::{
    InputAdapter, LeafColumn, schema_from_arrow as ir_schema,
    type_from_arrow_checked as ir_data_type,
};
use par1_ir::IrBatch;
use par1_ir::schema::Schema;

use crate::IrLeaf;

pub(crate) fn batch(batch: &RecordBatch) -> IrBatch {
    InputAdapter::default().batch(batch).unwrap()
}

pub(crate) fn schema(schema: &ArrowSchema) -> Arc<Schema> {
    Arc::new(ir_schema(schema).unwrap())
}

pub(crate) fn leaves(field: &Field, array: &ArrayRef) -> Vec<IrLeaf> {
    let mut input = InputAdapter::default();
    LeafColumn::compute(field, array)
        .unwrap()
        .iter()
        .map(|leaf| {
            let array = input.column(leaf.array().as_ref()).unwrap();
            let ty = ir_data_type(leaf.array().data_type()).unwrap();
            if let Some(levels) = leaf.levels() {
                let (levels, rows) = levels
                    .to_compact_ir(array.len(), leaf.array().nulls())
                    .unwrap();
                IrLeaf::try_project(ty, &array, Arc::new(levels), rows).unwrap()
            } else {
                IrLeaf::try_new(ty, array, None).unwrap()
            }
        })
        .collect()
}
