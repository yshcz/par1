//! Runs Arrow filter callbacks inside a native scan.
//!
//! [`ColumnFilter`] receives one Arrow array and [`BatchFilter`] receives
//! the requested columns together. The adapter converts the returned
//! Boolean array to a native selection mask. A null result drops the row.

use std::sync::{Arc, OnceLock};

use crate::convert::{
    ArrowBatchConverter, ArrowColumnConverter, boolean_array_to_bitmap, type_to_arrow,
};
use crate::schema::ir_to_arrow::schema_to_arrow_with_kv;
use arrow_schema::{DataType as ArrowType, SchemaRef};
use par1_format::errors::Result;
use par1_format::metadata::KeyValue;
use par1_ir::schema::{IrSchema, IrType};
use par1_ir::{BitBuf, IrBatch, IrColumn};

use super::{BatchFilter, ColumnFilter};
use par1_reader::filter::{BatchFilter as NativeBatchFilter, ColumnFilter as NativeColumnFilter};

pub(super) fn column_filter(filter: Arc<dyn ColumnFilter>) -> Arc<dyn NativeColumnFilter> {
    Arc::new(ColumnAdapter {
        filter,
        data_type: OnceLock::new(),
    })
}

pub(super) fn batch_filter(
    filter: Arc<dyn BatchFilter>,
    key_value_metadata: Option<Arc<[KeyValue]>>,
) -> Arc<dyn NativeBatchFilter> {
    Arc::new(BatchAdapter {
        filter,
        key_value_metadata,
        schemas: OnceLock::new(),
    })
}

struct ColumnAdapter {
    filter: Arc<dyn ColumnFilter>,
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
    key_value_metadata: Option<Arc<[KeyValue]>>,
    schemas: OnceLock<(Arc<IrSchema>, SchemaRef)>,
}

impl NativeBatchFilter for BatchAdapter {
    fn filter(&self, batch: &IrBatch) -> Result<BitBuf> {
        let kv = self.key_value_metadata.as_deref();
        let (native, arrow) = match self.schemas.get() {
            Some((cached_native, cached_arrow))
                if Arc::ptr_eq(batch.schema_arc(), cached_native)
                    || batch.schema() == cached_native.as_ref() =>
            {
                (Arc::clone(cached_native), Arc::clone(cached_arrow))
            }
            cached => {
                let arrow = schema_to_arrow_with_kv(batch.schema(), kv)?;
                let native = Arc::clone(batch.schema_arc());
                if cached.is_none() {
                    let _ = self.schemas.set((Arc::clone(&native), Arc::clone(&arrow)));
                }
                (native, arrow)
            }
        };
        let mut converter = ArrowBatchConverter::with_schemas_with_kv(native, arrow, kv);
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

    impl ColumnFilter for GreaterThanTen {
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

        let batch_adapter = batch_filter(
            Arc::new(|batch: &arrow_array::RecordBatch| {
                GreaterThanTen.filter(batch.column(0).as_ref())
            }),
            None,
        );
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

    #[test]
    fn adapters_handle_virtual_columns_mixed_batches_and_zero_column_batches() {
        use std::collections::BTreeMap;

        use arrow_array::{Int64Array, RecordBatch};
        use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};

        use super::super::virtual_type::{RowGroupIndex, RowNumber};
        use crate::reader::is_virtual_column;
        use arrow_schema::extension::ExtensionType;

        // Single-column ColumnFilter targeting virtual Int64 values (row_number / row_group_index).
        struct EvenInt64;
        impl ColumnFilter for EvenInt64 {
            fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
                let ints = values
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("virtual column must convert to Int64Array");
                assert_eq!(ints.null_count(), 0);
                Ok(BooleanArray::from(
                    ints.values()
                        .iter()
                        .map(|&v| v % 2 == 0)
                        .collect::<Vec<_>>(),
                ))
            }
        }

        let rn_col = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(vec![10_i64, 11, 12, 13]),
            0,
            4,
            None,
        )
        .unwrap();
        let rg_col = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(vec![1_i64, 1, 2, 2]),
            0,
            4,
            None,
        )
        .unwrap();
        let col_adapter = column_filter(Arc::new(EvenInt64));
        assert_eq!(
            bitmap_to_boolean_array(col_adapter.filter(&rn_col, &IrType::Int64).unwrap()),
            BooleanArray::from(vec![true, false, true, false])
        );
        assert_eq!(
            bitmap_to_boolean_array(col_adapter.filter(&rg_col, &IrType::Int64).unwrap()),
            BooleanArray::from(vec![false, false, true, true])
        );

        // Pure-virtual BatchFilter preserving extension metadata & nullable=true.
        let rn_meta = BTreeMap::from([
            (
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                RowNumber::NAME.to_owned(),
            ),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
        ]);
        let rg_meta = BTreeMap::from([
            (
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                RowGroupIndex::NAME.to_owned(),
            ),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
        ]);
        let pure_virtual_schema = Arc::new(IrSchema::new(vec![
            IrField::new("row_number", IrType::Int64, true).with_metadata(rn_meta),
            IrField::new("row_group_index", IrType::Int64, false).with_metadata(rg_meta),
        ]));
        let pure_virtual_batch =
            IrBatch::try_new(pure_virtual_schema, vec![rn_col.clone(), rg_col], 4).unwrap();
        let pure_virtual_adapter = batch_filter(
            Arc::new(|batch: &RecordBatch| {
                assert_eq!(batch.num_columns(), 2);
                assert_eq!(batch.schema().field(0).name(), "row_number");
                assert!(batch.schema().field(0).is_nullable());
                assert!(is_virtual_column(batch.schema().field(0)));
                assert_eq!(
                    batch
                        .schema()
                        .field(0)
                        .try_extension_type::<RowNumber>()
                        .unwrap(),
                    RowNumber
                );
                assert_eq!(
                    batch
                        .schema()
                        .field(1)
                        .try_extension_type::<RowGroupIndex>()
                        .unwrap(),
                    RowGroupIndex
                );
                let rns = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let rgs = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let mask: Vec<bool> = rns
                    .values()
                    .iter()
                    .zip(rgs.values())
                    .map(|(&rn, &rg)| rn >= 11 && rg == 2)
                    .collect();
                Ok(BooleanArray::from(mask))
            }),
            None,
        );
        assert_eq!(
            bitmap_to_boolean_array(pure_virtual_adapter.filter(&pure_virtual_batch).unwrap()),
            BooleanArray::from(vec![false, false, true, true])
        );

        // Mixed physical + virtual BatchFilter (e.g., COALESCE(physical_id, row_number)).
        let phys_col = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(vec![100_i64, 0, 12, 50]),
            0,
            4,
            None,
        )
        .unwrap();
        let mixed_schema = Arc::new(IrSchema::new(vec![
            IrField::new("id", IrType::Int64, false),
            IrField::new("row_number", IrType::Int64, false),
        ]));
        let mixed_batch = IrBatch::try_new(mixed_schema, vec![phys_col, rn_col], 4).unwrap();
        let mixed_adapter = batch_filter(
            Arc::new(|batch: &RecordBatch| {
                let ids = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let rns = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let mask: Vec<bool> = ids
                    .values()
                    .iter()
                    .zip(rns.values())
                    .map(|(&id, &rn)| id == rn || id > 60)
                    .collect();
                Ok(BooleanArray::from(mask))
            }),
            None,
        );
        assert_eq!(
            bitmap_to_boolean_array(mixed_adapter.filter(&mixed_batch).unwrap()),
            BooleanArray::from(vec![true, false, true, false])
        );

        // Zero-column BatchFilter (`Columns::None`) preserves row count.
        let empty_schema = Arc::new(IrSchema::new(vec![]));
        let zero_col_batch = IrBatch::try_new(empty_schema, vec![], 3).unwrap();
        let zero_col_adapter = batch_filter(
            Arc::new(|batch: &RecordBatch| {
                assert_eq!(batch.num_columns(), 0);
                assert_eq!(batch.num_rows(), 3);
                Ok(BooleanArray::from(vec![true, false, true]))
            }),
            None,
        );
        assert_eq!(
            bitmap_to_boolean_array(zero_col_adapter.filter(&zero_col_batch).unwrap()),
            BooleanArray::from(vec![true, false, true])
        );
    }

    #[test]
    fn column_filter_blanket_impl_accepts_closures() {
        let filter = super::super::ScanFilter::column(
            "id",
            Arc::new(|values: &dyn Array| -> Result<BooleanArray> {
                let ints = values.as_any().downcast_ref::<Int32Array>().unwrap();
                Ok(BooleanArray::from(
                    ints.values()
                        .iter()
                        .map(|&v| v % 2 == 0)
                        .collect::<Vec<_>>(),
                ))
            }),
        );
        let super::super::ScanFilter::Column { filter, .. } = filter else {
            panic!("expected ScanFilter::Column");
        };
        assert!(!filter.passes_null());
        let adapter = column_filter(filter);
        let col = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec(vec![1_i32, 2, 3, 4]),
            0,
            4,
            None,
        )
        .unwrap();
        assert_eq!(
            bitmap_to_boolean_array(adapter.filter(&col, &IrType::Int32).unwrap()),
            BooleanArray::from(vec![false, true, false, true])
        );
    }
}
