//! Fallback single-column (`ScanFilter::Column`) and multi-column (`ScanFilter::Batch`)
//! DataFusion expression filters.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use arrow_array::types::{
    Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, DictionaryArray, RecordBatch, make_array, new_null_array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion};
use datafusion_common::{DataFusionError, Result, ScalarValue as DfScalarValue};
use datafusion_expr::ColumnarValue;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use par1_arrow::reader::{
    BatchFilter, ColumnFilter, ColumnSelector, Columns, ParquetFile, ScanFilter,
};

use crate::error::df_to_par1_error;

pub(super) fn build_opaque_filter(
    expr: &Arc<dyn PhysicalExpr>,
    metadata: &ParquetFile,
    dynamic: bool,
) -> Result<ScanFilter> {
    let physical_schema = metadata.arrow_schema();
    let referenced = collect_referenced_root_indices(expr, physical_schema)?;

    // Column filters cache null handling and dictionary results. Dynamic
    // expressions must see updates even within a row group.
    if referenced.len() == 1 && !dynamic {
        let root_idx = referenced[0];
        let root_field = Arc::clone(&physical_schema.fields()[root_idx]);
        if let Some(leaf) = metadata.leaf_mapping().leaf_for_name(root_field.name())
            && let Some(descr) = metadata.parquet_schema().columns().get(leaf)
            && descr.max_rep_level() == 0
            && !root_field.data_type().is_nested()
            && let Some(filter) = DfColumnArrayFilter::try_new(Arc::clone(expr), root_field)?
        {
            return Ok(ScanFilter::Column {
                column: ColumnSelector::Leaf(leaf),
                filter: Arc::new(filter),
            });
        }
    }

    let batch_filter = DfBatchFilter::try_new(Arc::clone(expr), &referenced, physical_schema)?;
    let columns = if referenced.is_empty() {
        Columns::None
    } else {
        Columns::Roots(referenced)
    };

    Ok(ScanFilter::Batch {
        columns,
        filter: Arc::new(batch_filter),
    })
}

/// [`ColumnFilter`] evaluating an opaque DataFusion [`PhysicalExpr`]
/// over a single flat column (or its dictionary values).
struct DfColumnArrayFilter {
    expr: Arc<dyn PhysicalExpr>,
    schema: SchemaRef,
    passes_null: bool,
}

impl DfColumnArrayFilter {
    fn try_new(expr: Arc<dyn PhysicalExpr>, field: Arc<Field>) -> Result<Option<Self>> {
        let name_to_compact = HashMap::from([(field.name().as_str(), 0_usize)]);
        let remapped = remap_columns_by_name(expr, &name_to_compact)?;
        let schema = Arc::new(Schema::new(vec![
            field.as_ref().clone().with_nullable(true),
        ]));

        // Evaluate once on a 1-row NULL array to determine `passes_null()`.
        // If evaluation fails on NULL (for example `10 / COALESCE(i, 0) > 0`),
        // return `Ok(None)` so the caller falls back to `ScanFilter::Batch` rather
        // than caching `passes_null = false`: dictionary-page offload skips
        // calling `filter()` on NULL rows and would otherwise drop the runtime
        // error, while files without NULLs still succeed without failing
        // eagerly during planning.
        let null_col = new_null_array(field.data_type(), 1);
        let null_batch = RecordBatch::try_new(Arc::clone(&schema), vec![null_col])?;
        let passes_null = match remapped.evaluate(&null_batch) {
            Ok(cv) => match evaluate_boolean_mask(cv, 1) {
                Ok(mask) => mask.is_valid(0) && mask.value(0),
                Err(_) => return Ok(None),
            },
            Err(_) => return Ok(None),
        };

        Ok(Some(Self {
            expr: remapped,
            schema,
            passes_null,
        }))
    }
}

impl ColumnFilter for DfColumnArrayFilter {
    fn filter(&self, values: &dyn Array) -> par1_arrow::reader::Result<BooleanArray> {
        let len = values.len();
        let col = make_array(values.to_data());
        let expected_type = self.schema.field(0).data_type();
        // Dictionary-page offload passes the dictionary value array `V` even
        // when the physical schema type is `Dictionary(K, V)`. Re-wrap `V`
        // with identity keys `0..len` so expressions bound against the
        // dictionary type evaluate without type mismatches.
        let (batch_schema, batch_col) = if col.data_type() == expected_type {
            (Arc::clone(&self.schema), col)
        } else if let DataType::Dictionary(key_type, val_type) = expected_type
            && col.data_type() == val_type.as_ref()
            && let Some(wrapped) = wrap_as_identity_dict(&col, key_type)
        {
            (Arc::clone(&self.schema), wrapped)
        } else {
            let field = self.schema.field(0);
            let schema = Arc::new(Schema::new(vec![
                Field::new(field.name(), col.data_type().clone(), true)
                    .with_metadata(field.metadata().clone()),
            ]));

            (schema, col)
        };

        let batch = RecordBatch::try_new(batch_schema, vec![batch_col])
            .map_err(|e| df_to_par1_error(DataFusionError::from(e)))?;

        let cv = self.expr.evaluate(&batch).map_err(df_to_par1_error)?;
        evaluate_boolean_mask(cv, len).map_err(df_to_par1_error)
    }

    fn passes_null(&self) -> bool {
        self.passes_null
    }
}

pub(super) fn wrap_as_identity_dict(values: &ArrayRef, key_type: &DataType) -> Option<ArrayRef> {
    let len = values.len();
    macro_rules! build_dict {
        ($key_ty:ty, $prim:ty) => {{
            let key_vals: Option<Vec<$prim>> =
                (0..len).map(|i| <$prim>::try_from(i).ok()).collect();
            let keys = arrow_array::PrimitiveArray::<$key_ty>::from(key_vals?);
            DictionaryArray::<$key_ty>::try_new(keys, Arc::clone(values))
                .ok()
                .map(|arr| Arc::new(arr) as ArrayRef)
        }};
    }
    match key_type {
        DataType::Int8 => build_dict!(Int8Type, i8),
        DataType::Int16 => build_dict!(Int16Type, i16),
        DataType::Int32 => build_dict!(Int32Type, i32),
        DataType::Int64 => build_dict!(Int64Type, i64),
        DataType::UInt8 => build_dict!(UInt8Type, u8),
        DataType::UInt16 => build_dict!(UInt16Type, u16),
        DataType::UInt32 => build_dict!(UInt32Type, u32),
        DataType::UInt64 => build_dict!(UInt64Type, u64),
        _ => None,
    }
}

/// [`BatchFilter`] evaluating an arbitrary DataFusion [`PhysicalExpr`]
/// over the minimal projected subset of columns it references.
struct DfBatchFilter {
    expr: Arc<dyn PhysicalExpr>,
}

impl DfBatchFilter {
    fn try_new(
        expr: Arc<dyn PhysicalExpr>,
        referenced_roots: &[usize],
        physical_schema: &SchemaRef,
    ) -> Result<Self> {
        let mut name_to_compact = HashMap::with_capacity(referenced_roots.len());
        for (compact, &orig) in referenced_roots.iter().enumerate() {
            let field = physical_schema.fields().get(orig).ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "Filter references out-of-range column index {orig} for schema with {} columns",
                    physical_schema.fields().len()
                ))
            })?;

            name_to_compact.insert(field.name().as_str(), compact);
        }
        let remapped = remap_columns_by_name(expr, &name_to_compact)?;
        Ok(Self { expr: remapped })
    }
}

impl BatchFilter for DfBatchFilter {
    fn filter(&self, batch: &RecordBatch) -> par1_arrow::reader::Result<BooleanArray> {
        let cv = self.expr.evaluate(batch).map_err(df_to_par1_error)?;
        evaluate_boolean_mask(cv, batch.num_rows()).map_err(df_to_par1_error)
    }
}

fn evaluate_boolean_mask(cv: ColumnarValue, num_rows: usize) -> Result<BooleanArray> {
    match cv {
        ColumnarValue::Array(arr) => arr
            .as_any()
            .downcast_ref::<BooleanArray>()
            .cloned()
            .ok_or_else(|| {
                DataFusionError::Execution(format!(
                    "Filter expression evaluated to {:?}, expected Boolean",
                    arr.data_type()
                ))
            }),
        ColumnarValue::Scalar(DfScalarValue::Boolean(Some(b))) => {
            Ok(BooleanArray::from(vec![b; num_rows]))
        }
        ColumnarValue::Scalar(DfScalarValue::Boolean(None) | DfScalarValue::Null) => {
            Ok(BooleanArray::from(vec![false; num_rows]))
        }
        ColumnarValue::Scalar(other) => Err(DataFusionError::Execution(format!(
            "Filter expression evaluated to scalar {}, expected Boolean",
            other.data_type()
        ))),
    }
}

fn collect_referenced_root_indices(
    expr: &Arc<dyn PhysicalExpr>,
    physical_schema: &SchemaRef,
) -> Result<Vec<usize>> {
    let mut indices = BTreeSet::new();
    expr.apply(|node| {
        if let Some(col) = node.downcast_ref::<Column>() {
            let idx = physical_schema.index_of(col.name()).map_err(|_| {
                DataFusionError::Internal(format!(
                    "Filter references column {:?} not present in physical file schema",
                    col.name()
                ))
            })?;

            indices.insert(idx);
        }

        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(indices.into_iter().collect())
}

fn remap_columns_by_name(
    expr: Arc<dyn PhysicalExpr>,
    name_to_compact: &HashMap<&str, usize>,
) -> Result<Arc<dyn PhysicalExpr>> {
    expr.transform_down(|node| {
        if let Some(col) = node.downcast_ref::<Column>() {
            let new_idx = *name_to_compact.get(col.name()).ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "Column {:?} missing from filter column map",
                    col.name()
                ))
            })?;

            return Ok(Transformed::yes(Arc::new(Column::new(col.name(), new_idx))));
        }

        Ok(Transformed::no(node))
    })
    .data()
}

#[cfg(test)]
mod tests {
    use std::fmt::{self, Display};
    use std::hash::{Hash, Hasher};

    use arrow_array::Int32Array;

    use super::*;

    /// Custom expression that returns an execution error whenever its input
    /// contains a NULL, and evaluates `arg > 1` otherwise.
    #[derive(Debug, Eq)]
    struct FailOnNullGtOne {
        arg: Arc<dyn PhysicalExpr>,
    }

    impl PartialEq for FailOnNullGtOne {
        fn eq(&self, other: &Self) -> bool {
            self.arg.as_ref() == other.arg.as_ref()
        }
    }

    impl Hash for FailOnNullGtOne {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.arg.hash(state);
        }
    }

    impl Display for FailOnNullGtOne {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "fail_on_null_gt_one({})", self.arg)
        }
    }

    impl PhysicalExpr for FailOnNullGtOne {
        fn data_type(&self, _input_schema: &Schema) -> Result<DataType> {
            Ok(DataType::Boolean)
        }

        fn nullable(&self, _input_schema: &Schema) -> Result<bool> {
            Ok(false)
        }

        fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
            let arr = self.arg.evaluate(batch)?.into_array(batch.num_rows())?;
            if arr.null_count() > 0 {
                return Err(DataFusionError::Execution(
                    "null input rejected".to_string(),
                ));
            }

            let ints = arr
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| DataFusionError::Execution("expected Int32Array".to_string()))?;

            let mask = BooleanArray::from(ints.values().iter().map(|&v| v > 1).collect::<Vec<_>>());
            Ok(ColumnarValue::Array(Arc::new(mask)))
        }

        fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
            vec![&self.arg]
        }

        fn with_new_children(
            self: Arc<Self>,
            mut children: Vec<Arc<dyn PhysicalExpr>>,
        ) -> Result<Arc<dyn PhysicalExpr>> {
            let arg = children.pop().expect("FailOnNullGtOne has one child");
            Ok(Arc::new(Self { arg }))
        }

        fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            self.arg.fmt_sql(f)
        }
    }

    #[test]
    fn column_filter_returns_none_when_null_probe_fails() {
        let field = Arc::new(Field::new("i", DataType::Int32, true));

        let failing_expr: Arc<dyn PhysicalExpr> = Arc::new(FailOnNullGtOne {
            arg: Arc::new(Column::new("i", 0)),
        });
        assert!(
            DfColumnArrayFilter::try_new(failing_expr, Arc::clone(&field))
                .unwrap()
                .is_none()
        );

        // Non-Boolean result on NULL probe also yields `Ok(None)`.
        let non_bool_expr: Arc<dyn PhysicalExpr> = Arc::new(Column::new("i", 0));
        assert!(
            DfColumnArrayFilter::try_new(non_bool_expr, field)
                .unwrap()
                .is_none()
        );
    }

    #[cfg(feature = "writer")]
    #[test]
    fn failing_null_probe_falls_back_to_batch_filter_and_preserves_error_semantics() {
        use bytes::Bytes;
        use par1_arrow::reader::{OpenOptions, ScanOptions, SchemaOptions};
        use par1_arrow::writer::{ParquetWriter, WriteOptions};

        let write_dict_i32 = |values: Vec<Option<i32>>| -> (Bytes, ParquetFile) {
            let schema = Arc::new(Schema::new(vec![Field::new("i", DataType::Int32, true)]));
            let batch =
                RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(values))]).unwrap();

            let mut buf = Vec::new();
            let opts = WriteOptions::new().with_dictionary(true);
            let mut writer = ParquetWriter::try_new_with(&mut buf, batch.schema(), opts).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();

            let bytes = Bytes::from(buf);
            let open =
                OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(false));
            let meta = ParquetFile::open(&bytes, open).unwrap();
            (bytes, meta)
        };

        let expr: Arc<dyn PhysicalExpr> = Arc::new(FailOnNullGtOne {
            arg: Arc::new(Column::new("i", 0)),
        });

        // Dictionary-encoded file with a NULL row: must lower to `ScanFilter::Batch`
        // and surface the runtime error instead of dropping the NULL row.
        let (bytes_with_null, meta_with_null) = write_dict_i32(vec![Some(1), None, Some(2)]);
        let filter = build_opaque_filter(&expr, &meta_with_null, false).unwrap();
        assert!(matches!(filter, ScanFilter::Batch { .. }));

        let reader = meta_with_null
            .scan(ScanOptions::new().with_filters(vec![filter]))
            .unwrap()
            .into_reader(bytes_with_null);
        let err = reader
            .collect::<par1_arrow::reader::Result<Vec<_>>>()
            .expect_err("NULL row must surface runtime error under ScanFilter::Batch");
        assert!(
            err.to_string().contains("null input rejected"),
            "unexpected error: {err}"
        );

        // Dictionary-encoded file without NULLs: lowering still chooses
        // `ScanFilter::Batch` without failing eagerly, and scanning succeeds.
        let (bytes_no_null, meta_no_null) = write_dict_i32(vec![Some(1), Some(2)]);
        let filter_ok = build_opaque_filter(&expr, &meta_no_null, false).unwrap();
        assert!(matches!(filter_ok, ScanFilter::Batch { .. }));

        let reader_ok = meta_no_null
            .scan(ScanOptions::new().with_filters(vec![filter_ok]))
            .unwrap()
            .into_reader(bytes_no_null);
        let batches: Vec<RecordBatch> = reader_ok
            .collect::<par1_arrow::reader::Result<_>>()
            .unwrap();
        let got: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(got, vec![2]);
    }
}
