//! Arrow filter hook adapters bridging [`ArrayFilter`] and [`BatchFilter`]
//! onto `par1-reader`'s native [`par1_reader::filter::ColumnFilter`] and
//! [`par1_reader::filter::BatchFilter`] traits.

use std::sync::{Arc, OnceLock};

use crate::convert::{
    ArrowBatchConverter, ArrowColumnConverter, boolean_array_to_bitmap, schema_to_arrow,
    type_to_arrow,
};
use arrow_schema::{DataType as ArrowType, SchemaRef};
use par1_format::errors::Result;
use par1_ir::schema::{IrSchema, IrType};
use par1_ir::{BitBuf, IrBatch, IrColumn};

use super::{ArrayFilter, BatchFilter};
use par1_reader::filter::{BatchFilter as NativeBatchFilter, ColumnFilter as NativeColumnFilter};

pub(super) fn column_filter(filter: Arc<dyn ArrayFilter>) -> Arc<dyn NativeColumnFilter> {
    Arc::new(ColumnAdapter {
        filter,
        data_type: OnceLock::new(),
    })
}

pub(super) fn batch_filter(filter: Arc<dyn BatchFilter>) -> Arc<dyn NativeBatchFilter> {
    Arc::new(BatchAdapter {
        filter,
        schemas: OnceLock::new(),
    })
}

struct ColumnAdapter {
    filter: Arc<dyn ArrayFilter>,
    data_type: OnceLock<(IrType, ArrowType)>,
}

impl NativeColumnFilter for ColumnAdapter {
    fn filter(&self, values: &IrColumn, data_type: &IrType) -> Result<BitBuf> {
        let arrow_type = match self.data_type.get() {
            Some((cached_ir, cached_arrow)) if cached_ir == data_type => cached_arrow.clone(),
            cached => {
                let arrow_type = type_to_arrow(data_type)?;
                if cached.is_none() {
                    let _ = self.data_type.set((data_type.clone(), arrow_type.clone()));
                }
                arrow_type
            }
        };
        // The native dictionary filter already caches the opaque result when
        // it runs on dictionary values. Do not serialize column hooks from
        // independent row groups on a second cache.
        let mut converter = ArrowColumnConverter::new(arrow_type);
        let array = converter.convert(values.clone())?;
        boolean_array_to_bitmap(&self.filter.filter(array.as_ref())?)
    }

    fn passes_null(&self) -> bool {
        self.filter.passes_null()
    }
}

struct BatchAdapter {
    filter: Arc<dyn BatchFilter>,
    schemas: OnceLock<(Arc<IrSchema>, SchemaRef)>,
}

impl NativeBatchFilter for BatchAdapter {
    fn filter(&self, batch: &IrBatch) -> Result<BitBuf> {
        let (native, arrow) = match self.schemas.get() {
            Some((cached_native, cached_arrow))
                if Arc::ptr_eq(batch.schema_arc(), cached_native)
                    || batch.schema() == cached_native.as_ref() =>
            {
                (Arc::clone(cached_native), Arc::clone(cached_arrow))
            }
            cached => {
                let arrow = schema_to_arrow(batch.schema())?;
                let native = Arc::clone(batch.schema_arc());
                if cached.is_none() {
                    let _ = self.schemas.set((Arc::clone(&native), Arc::clone(&arrow)));
                }
                (native, arrow)
            }
        };
        let mut converter = ArrowBatchConverter::with_schemas(native, arrow);
        let record_batch = converter.convert(batch.clone())?;
        boolean_array_to_bitmap(&self.filter.filter(&record_batch)?)
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{Array, BooleanArray, Float32Array, Int32Array};
    use par1_ir::buffer::IrBuf;
    use par1_ir::schema::IrField;

    use super::*;
    use crate::convert::bitmap_to_boolean_array;

    struct GreaterThanTen;

    impl ArrayFilter for GreaterThanTen {
        fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
            let mask = if let Some(ints) = values.as_any().downcast_ref::<Int32Array>() {
                ints.values().iter().map(|&v| v > 10).collect::<Vec<_>>()
            } else if let Some(floats) = values.as_any().downcast_ref::<Float32Array>() {
                floats
                    .values()
                    .iter()
                    .map(|&v| v > 10.0)
                    .collect::<Vec<_>>()
            } else {
                panic!("unexpected array type: {:?}", values.data_type());
            };
            Ok(BooleanArray::from(mask))
        }
    }

    #[test]
    fn adapters_recompute_plan_when_reused_across_types() {
        let int_col =
            IrColumn::from_typed(&IrType::Int32, IrBuf::from_vec(vec![5_i32, 15]), 0, 2, None)
                .unwrap();
        let float_col = IrColumn::from_typed(
            &IrType::Float32,
            IrBuf::from_vec(vec![20.0_f32, 2.0]),
            0,
            2,
            None,
        )
        .unwrap();

        let col_adapter = column_filter(Arc::new(GreaterThanTen));
        assert_eq!(
            bitmap_to_boolean_array(col_adapter.filter(&int_col, &IrType::Int32).unwrap()),
            BooleanArray::from(vec![false, true])
        );
        assert_eq!(
            bitmap_to_boolean_array(col_adapter.filter(&float_col, &IrType::Float32).unwrap()),
            BooleanArray::from(vec![true, false])
        );
        assert_eq!(
            bitmap_to_boolean_array(col_adapter.filter(&int_col, &IrType::Int32).unwrap()),
            BooleanArray::from(vec![false, true])
        );

        let int_schema = Arc::new(IrSchema::new(vec![IrField::new("v", IrType::Int32, false)]));
        let float_schema = Arc::new(IrSchema::new(vec![IrField::new(
            "v",
            IrType::Float32,
            false,
        )]));
        let int_batch = IrBatch::try_new(int_schema, vec![int_col], 2).unwrap();
        let float_batch = IrBatch::try_new(float_schema, vec![float_col], 2).unwrap();

        let batch_adapter = batch_filter(Arc::new(|batch: &arrow_array::RecordBatch| {
            GreaterThanTen.filter(batch.column(0).as_ref())
        }));
        assert_eq!(
            bitmap_to_boolean_array(batch_adapter.filter(&int_batch).unwrap()),
            BooleanArray::from(vec![false, true])
        );
        assert_eq!(
            bitmap_to_boolean_array(batch_adapter.filter(&float_batch).unwrap()),
            BooleanArray::from(vec![true, false])
        );
        assert_eq!(
            bitmap_to_boolean_array(batch_adapter.filter(&int_batch).unwrap()),
            BooleanArray::from(vec![false, true])
        );
    }
}
