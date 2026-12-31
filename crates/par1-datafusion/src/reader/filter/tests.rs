//! End-to-end predicate compilation against real file schemas.

use std::sync::Arc;

use arrow_array::types::Float16Type;
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, Float16Array, Float64Array, Int32Array, ListArray,
    RecordBatch, StringArray, StructArray, UInt64Array,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use datafusion_common::ScalarValue as DfScalarValue;
use datafusion_datasource::TableSchema;
use datafusion_expr::Operator;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions::{
    BinaryExpr, CastExpr, Column, DynamicFilterPhysicalExpr, InListExpr, IsNotNullExpr, IsNullExpr,
    LikeExpr, Literal, NotExpr, TryCastExpr, lit,
};
use datafusion_physical_expr_adapter::DefaultPhysicalExprAdapterFactory;
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use par1_arrow::reader::{
    ColumnPredicate, DynamicPredicate, FloatComparison, OpenOptions, ParquetFile, ScanFilter,
    ScanOptions, SchemaOptions, ValuePredicate,
};
use par1_arrow::writer::{ParquetWriter, WriteOptions};

use crate::reader::schema::FileSchemaAdapter;

use super::literal::PredicateLiteral;
use super::opaque::wrap_as_identity_dict;
use super::{LoweredFilters, can_pushdown_filter, lower_filters};

type F16 = <Float16Type as ArrowPrimitiveType>::Native;

fn write_and_open(batch: &RecordBatch) -> (Bytes, ParquetFile) {
    let mut buf = Vec::new();
    let mut writer =
        ParquetWriter::try_new_with(&mut buf, batch.schema(), WriteOptions::new()).unwrap();

    writer.write(batch).unwrap();
    writer.finish().unwrap();

    let bytes = Bytes::from(buf);
    let open = OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(false));

    let meta = ParquetFile::open(&bytes, open).unwrap();
    (bytes, meta)
}

fn scan_with_expr(
    bytes: &Bytes,
    meta: &ParquetFile,
    expr: &Arc<dyn PhysicalExpr>,
) -> (LoweredFilters, Vec<RecordBatch>) {
    let lowered = lower_filters(expr, meta).unwrap();
    if lowered.statically_false {
        return (lowered, vec![]);
    }

    let read_opts = ScanOptions::new()
        .with_float_comparison(FloatComparison::TotalOrder)
        .with_filters(lowered.filters.clone());

    let reader = meta.scan(read_opts).unwrap().into_reader(bytes.clone());
    let batches: Vec<RecordBatch> = reader.collect::<par1_arrow::reader::Result<_>>().unwrap();
    (lowered, batches)
}

fn collect_i32(batches: &[RecordBatch], col_idx: usize) -> Vec<Option<i32>> {
    batches
        .iter()
        .flat_map(|b| {
            let arr = b
                .column(col_idx)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();

            (0..arr.len())
                .map(|i| arr.is_valid(i).then(|| arr.value(i)))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn single_pred(filter: &ScanFilter) -> Option<&ColumnPredicate> {
    match filter {
        ScanFilter::Expr(expr) => expr.as_predicate(),
        _ => None,
    }
}

#[test]
fn equalities_form_one_in_predicate_or_a_negated_conjunction() {
    let ids = Int32Array::from(vec![Some(1), Some(2), Some(3), None]);
    let batch = RecordBatch::try_from_iter([("id", Arc::new(ids) as ArrayRef)]).unwrap();
    let (bytes, meta) = write_and_open(&batch);
    let eq = |value: i32| -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Eq,
            lit(value),
        ))
    };
    let either: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(eq(1), Operator::Or, eq(3)));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &either);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                predicate: ValuePredicate::In(_),
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(1), Some(3)]);

    let neither: Arc<dyn PhysicalExpr> = Arc::new(NotExpr::new(either));
    let (lowered, out) = scan_with_expr(&bytes, &meta, &neither);
    assert_eq!(lowered.filters.len(), 2);
    assert!(lowered.filters.iter().all(|filter| matches!(
        single_pred(filter),
        Some(ColumnPredicate {
            predicate: ValuePredicate::NotEq(_),
            ..
        })
    )));
    assert_eq!(collect_i32(&out, 0), vec![Some(2)]);
}

#[test]
fn disjunction_bound_keeps_the_residual_and_requires_every_branch() {
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![1, 1, 2, 2, 3])) as ArrayRef,
        ),
        (
            "tag",
            Arc::new(Int32Array::from(vec![
                Some(5),
                None,
                Some(5),
                Some(6),
                Some(6),
            ])) as ArrayRef,
        ),
    ])
    .unwrap();
    let (bytes, meta) = write_and_open(&batch);
    let binary =
        |left, op, right| -> Arc<dyn PhysicalExpr> { Arc::new(BinaryExpr::new(left, op, right)) };
    let id = |n: i32| binary(Arc::new(Column::new("id", 0)), Operator::Eq, lit(n));
    let tag = |n: i32| binary(Arc::new(Column::new("tag", 1)), Operator::Eq, lit(n));
    let first = binary(id(1), Operator::And, tag(5));
    let second = binary(tag(6), Operator::And, id(2));
    let expr = binary(Arc::clone(&first), Operator::Or, second);
    let (lowered, out) = scan_with_expr(&bytes, &meta, &expr);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f, ScanFilter::Batch { .. }]
            if matches!(
                single_pred(f),
                Some(ColumnPredicate {
                    predicate: ValuePredicate::In(_),
                    ..
                })
            )
    ));
    assert_eq!(collect_i32(&out, 0), [Some(1), Some(2)]);

    let bypass = binary(first, Operator::Or, tag(6));
    let (lowered, out) = scan_with_expr(&bytes, &meta, &bypass);
    assert!(matches!(
        lowered.filters.as_slice(),
        [ScanFilter::Batch { .. }]
    ));
    assert_eq!(collect_i32(&out, 0), [Some(1), Some(2), Some(3)]);
}

#[test]
fn native_comparisons_in_not_in_distinct_null_3vl_and_de_morgan() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new("u64_col", DataType::UInt64, true),
    ]));

    let big_u64 = u64::MAX - 5;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![
                Some(1),
                Some(2),
                Some(3),
                None,
                Some(5),
            ])),
            Arc::new(UInt64Array::from(vec![
                Some(10),
                Some(big_u64),
                Some(u64::MAX),
                None,
                Some(0),
            ])),
        ],
    )
    .unwrap();

    let (bytes, meta) = write_and_open(&batch);

    // `id IN (2, 5, NULL)` -> `In([2, 5])` (NULL stripped, NULL row fails).
    let in_with_null: Arc<dyn PhysicalExpr> = Arc::new(
        InListExpr::try_new(
            Arc::new(Column::new("id", 0)),
            vec![
                Arc::new(Literal::new(DfScalarValue::Int32(Some(2)))),
                Arc::new(Literal::new(DfScalarValue::Int32(Some(5)))),
                Arc::new(Literal::new(DfScalarValue::Int32(None))),
            ],
            false,
            &schema,
        )
        .unwrap(),
    );

    let (lowered, out) = scan_with_expr(&bytes, &meta, &in_with_null);
    assert!(matches!(lowered.filters.as_slice(), [ScanFilter::Expr(_)]));
    assert_eq!(collect_i32(&out, 0), vec![Some(2), Some(5)]);

    // `id BETWEEN 2 AND 4` (`id >= 2 AND id <= 4`) -> `ScanFilter::Expr`.
    let between: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::GtEq,
            Arc::new(Literal::new(DfScalarValue::Int32(Some(2)))),
        )),
        Operator::And,
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::LtEq,
            Arc::new(Literal::new(DfScalarValue::Int32(Some(4)))),
        )),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &between);
    assert!(
        lowered
            .filters
            .iter()
            .all(|f| matches!(f, ScanFilter::Expr(_)))
    );
    assert_eq!(collect_i32(&out, 0), vec![Some(2), Some(3)]);

    // `id IS NULL OR id = 2` accepts NULLs.
    let null_or_eq: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(IsNullExpr::new(Arc::new(Column::new("id", 0)))),
        Operator::Or,
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Eq,
            Arc::new(Literal::new(DfScalarValue::Int32(Some(2)))),
        )),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &null_or_eq);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                null_allowed: true,
                predicate: ValuePredicate::Eq(PredicateLiteral::Int32(2)),
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(2), None]);

    // `id NOT IN (2, NULL)` -> SQL 3VL statically false!
    let not_in_with_null: Arc<dyn PhysicalExpr> = Arc::new(
        InListExpr::try_new(
            Arc::new(Column::new("id", 0)),
            vec![
                Arc::new(Literal::new(DfScalarValue::Int32(Some(2)))),
                Arc::new(Literal::new(DfScalarValue::Int32(None))),
            ],
            true,
            &schema,
        )
        .unwrap(),
    );

    let (lowered, out) = scan_with_expr(&bytes, &meta, &not_in_with_null);
    assert!(lowered.statically_false);
    assert!(out.is_empty());

    // `id IS DISTINCT FROM 2` -> `NotEq(2)` with `null_allowed = true`.
    let distinct: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("id", 0)),
        Operator::IsDistinctFrom,
        Arc::new(Literal::new(DfScalarValue::Int32(Some(2)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &distinct);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                null_allowed: true,
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(1), Some(3), None, Some(5)]);

    // `id IS NULL OR id = 3` -> `Eq(3)` with `null_allowed = true`.
    let or_null: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(IsNullExpr::new(Arc::new(Column::new("id", 0)))),
        Operator::Or,
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Eq,
            Arc::new(Literal::new(DfScalarValue::Int32(Some(3)))),
        )),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &or_null);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                null_allowed: true,
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(3), None]);

    // `NOT (id = 2)` -> `NotEq(2)` with `null_allowed = false` (NULL rejected!).
    let not_eq: Arc<dyn PhysicalExpr> = Arc::new(NotExpr::new(Arc::new(BinaryExpr::new(
        Arc::new(Column::new("id", 0)),
        Operator::Eq,
        Arc::new(Literal::new(DfScalarValue::Int32(Some(2)))),
    ))));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &not_eq);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                null_allowed: false,
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(1), Some(3), Some(5)]);

    // `UInt64 > i64::MAX`: must lower via `Int128`, never wrap!
    let u64_gt: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("u64_col", 1)),
        Operator::GtEq,
        Arc::new(Literal::new(DfScalarValue::UInt64(Some(big_u64)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &u64_gt);
    assert!(matches!(lowered.filters.as_slice(), [ScanFilter::Expr(_)]));
    assert_eq!(collect_i32(&out, 0), vec![Some(2), Some(3)]);
}

#[test]
fn like_escape_ilike_and_string_udfs() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("s", DataType::Utf8, true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(StringArray::from(vec![
                Some("100%"),
                Some("1000"),
                Some("HelloWorld"),
                Some("foobar"),
                None,
            ])),
        ],
    )
    .unwrap();

    let (bytes, meta) = write_and_open(&batch);

    // `s LIKE '100\%'` uses `escape: Some(b'\\')` -> matches ONLY `"100%"`, NOT `"1000"`.
    let like_escaped: Arc<dyn PhysicalExpr> = Arc::new(LikeExpr::new(
        false,
        false,
        Arc::new(Column::new("s", 1)),
        Arc::new(Literal::new(DfScalarValue::Utf8(Some(
            r"100\%".to_string(),
        )))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &like_escaped);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                predicate: ValuePredicate::Like {
                    escape: Some(b'\\'),
                    negated: false,
                    ..
                },
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(1)]);

    // `s ILIKE 'hello%'` -> `ScanFilter::Column`.
    let ilike: Arc<dyn PhysicalExpr> = Arc::new(LikeExpr::new(
        false,
        true,
        Arc::new(Column::new("s", 1)),
        Arc::new(Literal::new(DfScalarValue::Utf8(Some(
            "hello%".to_string(),
        )))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &ilike);
    assert!(matches!(
        lowered.filters.as_slice(),
        [ScanFilter::Column { .. }]
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(3)]);

    // `starts_with(s, 'foo')` -> `StartsWith`.
    let starts: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "starts_with",
        datafusion_functions::string::starts_with(),
        vec![
            Arc::new(Column::new("s", 1)),
            Arc::new(Literal::new(DfScalarValue::Utf8(Some("foo".to_string())))),
        ],
        Arc::new(Field::new("r", DataType::Boolean, true)),
        Arc::new(datafusion_common::config::ConfigOptions::default()),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &starts);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                predicate: ValuePredicate::StartsWith(_),
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(4)]);

    // `s NOT LIKE '100\%'` -> `Like { negated: true, escape: Some(b'\\') }` (NULL fails).
    let not_like: Arc<dyn PhysicalExpr> = Arc::new(LikeExpr::new(
        true,
        false,
        Arc::new(Column::new("s", 1)),
        Arc::new(Literal::new(DfScalarValue::Utf8(Some(
            r"100\%".to_string(),
        )))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &not_like);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                predicate: ValuePredicate::Like {
                    escape: Some(b'\\'),
                    negated: true,
                    ..
                },
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(2), Some(3), Some(4)]);

    // `ends_with(s, 'bar')`, `contains(s, 'World')`, and `NOT contains(s, '100')`.
    let ends: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "ends_with",
        datafusion_functions::string::ends_with(),
        vec![
            Arc::new(Column::new("s", 1)),
            Arc::new(Literal::new(DfScalarValue::Utf8(Some("bar".to_string())))),
        ],
        Arc::new(Field::new("r", DataType::Boolean, true)),
        Arc::new(datafusion_common::config::ConfigOptions::default()),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &ends);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                predicate: ValuePredicate::EndsWith(_),
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(4)]);

    let contains_expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "contains",
        datafusion_functions::string::contains(),
        vec![
            Arc::new(Column::new("s", 1)),
            Arc::new(Literal::new(DfScalarValue::Utf8(Some("World".to_string())))),
        ],
        Arc::new(Field::new("r", DataType::Boolean, true)),
        Arc::new(datafusion_common::config::ConfigOptions::default()),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &contains_expr);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                predicate: ValuePredicate::Contains(_),
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(3)]);

    let not_contains: Arc<dyn PhysicalExpr> =
        Arc::new(NotExpr::new(Arc::new(ScalarFunctionExpr::new(
            "contains",
            datafusion_functions::string::contains(),
            vec![
                Arc::new(Column::new("s", 1)),
                Arc::new(Literal::new(DfScalarValue::Utf8(Some("100".to_string())))),
            ],
            Arc::new(Field::new("r", DataType::Boolean, true)),
            Arc::new(datafusion_common::config::ConfigOptions::default()),
        ))));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &not_contains);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                predicate: ValuePredicate::NotContains(_),
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(3), Some(4)]);
}

#[test]
fn float_nan_neg_zero_and_float16_use_native_total_order() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("f64_col", DataType::Float64, true),
        Field::new("f16_col", DataType::Float16, true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(Float64Array::from(vec![
                Some(-0.0),
                Some(1.0),
                Some(f64::NAN),
                Some(-f64::NAN),
                None,
            ])),
            Arc::new(Float16Array::from(vec![
                Some(F16::NEG_ZERO),
                Some(F16::from_f32(2.0)),
                Some(F16::NAN),
                Some(F16::from_f32(-5.0)),
                None,
            ])),
        ],
    )
    .unwrap();

    let (bytes, meta) = write_and_open(&batch);

    // `f64_col > 0.5`: in DataFusion totalOrder, `1.0` AND `+NaN` pass (`-NaN` fails).
    let gt_expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("f64_col", 1)),
        Operator::Gt,
        Arc::new(Literal::new(DfScalarValue::Float64(Some(0.5)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &gt_expr);
    assert!(matches!(lowered.filters.as_slice(), [ScanFilter::Expr(_)]));
    assert_eq!(collect_i32(&out, 0), vec![Some(2), Some(3)]);

    // `f64_col <= 1e308`: `-0.0`, `1.0`, and `-NaN` pass; `+NaN` must NOT leak.
    let le_max: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("f64_col", 1)),
        Operator::LtEq,
        Arc::new(Literal::new(DfScalarValue::Float64(Some(1e308)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &le_max);
    assert!(matches!(lowered.filters.as_slice(), [ScanFilter::Expr(_)]));
    assert_eq!(collect_i32(&out, 0), vec![Some(1), Some(2), Some(4)]);

    // `f64_col = 0.0`: `-0.0` MUST match `+0.0`!
    let eq_zero: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("f64_col", 1)),
        Operator::Eq,
        Arc::new(Literal::new(DfScalarValue::Float64(Some(0.0)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &eq_zero);
    assert!(matches!(lowered.filters.as_slice(), [ScanFilter::Expr(_)]));
    assert_eq!(collect_i32(&out, 0), vec![Some(1)]);

    // `f64_col = +NaN`: matches ONLY `+NaN`, NOT `-NaN`!
    let eq_nan: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("f64_col", 1)),
        Operator::Eq,
        Arc::new(Literal::new(DfScalarValue::Float64(Some(f64::NAN)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &eq_nan);
    assert!(matches!(lowered.filters.as_slice(), [ScanFilter::Expr(_)]));
    assert_eq!(collect_i32(&out, 0), vec![Some(3)]);

    // `f16_col = 0.0` (Float16): `-0.0` matches `+0.0` in the native predicate.
    let f16_zero: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("f16_col", 2)),
        Operator::Eq,
        Arc::new(Literal::new(DfScalarValue::Float16(Some(F16::ZERO)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &f16_zero);
    assert!(matches!(lowered.filters.as_slice(), [ScanFilter::Expr(_)]));
    assert_eq!(collect_i32(&out, 0), vec![Some(1)]);

    // `f64_col IS NULL` uses a native predicate.
    let is_null: Arc<dyn PhysicalExpr> =
        Arc::new(IsNullExpr::new(Arc::new(Column::new("f64_col", 1))));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &is_null);
    assert!(matches!(
        lowered.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                predicate: ValuePredicate::IsNull,
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(5)]);
}

#[test]
fn cast_inversion_boundaries_and_schema_evolution_never_drop_filter() {
    let phys_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![Field::new("x", DataType::Int32, true)])),
            true,
        ),
        Field::new(
            "items",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
    ]));

    let struct_col = StructArray::from(vec![(
        Arc::new(Field::new("x", DataType::Int32, true)),
        Arc::new(Int32Array::from(vec![Some(10), Some(20), Some(30)])) as arrow_array::ArrayRef,
    )]);

    let list_col = ListArray::new(
        Arc::new(Field::new("item", DataType::Int32, true)),
        OffsetBuffer::new(vec![0, 1, 2, 3].into()),
        Arc::new(Int32Array::from(vec![1, 2, 3])),
        None,
    );

    let batch = RecordBatch::try_new(
        Arc::clone(&phys_schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), Some(2), None])),
            Arc::new(struct_col),
            Arc::new(list_col),
        ],
    )
    .unwrap();

    let (bytes, meta) = write_and_open(&batch);

    // Lossless widening `CAST(id AS Int64) = 2` -> `ScanFilter::Expr`.
    let widening: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(CastExpr::new(
            Arc::new(Column::new("id", 0)),
            DataType::Int64,
            None,
        )),
        Operator::Eq,
        Arc::new(Literal::new(DfScalarValue::Int64(Some(2)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &widening);
    assert!(matches!(lowered.filters.as_slice(), [ScanFilter::Expr(_)]));
    assert_eq!(collect_i32(&out, 0), vec![Some(2)]);

    // Lossy/unsafe `TRY_CAST(id AS Int8) = 2` -> `ScanFilter::Column`.
    let try_cast: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(TryCastExpr::new(
            Arc::new(Column::new("id", 0)),
            DataType::Int8,
        )),
        Operator::Eq,
        Arc::new(Literal::new(DfScalarValue::Int8(Some(2)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &try_cast);
    assert!(matches!(
        lowered.filters.as_slice(),
        [ScanFilter::Column { .. }]
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(2)]);

    // Schema evolution regression (apache/datafusion#25268): logical table has
    // `s: Struct<x: Int64>`, physical file has `s: Struct<x: Int32>`.
    // Keep the predicate even if the adapter inserts a cast on the struct.
    let logical_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![Field::new("x", DataType::Int64, true)])),
            true,
        ),
    ]));

    let table_schema = TableSchema::from(Arc::clone(&logical_schema));
    let get_field_expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "get_field",
        datafusion_functions::core::get_field(),
        vec![
            Arc::new(Column::new("s", 1)),
            Arc::new(Literal::new(DfScalarValue::Utf8(Some("x".to_string())))),
        ],
        Arc::new(Field::new("x", DataType::Int64, true)),
        Arc::new(datafusion_common::config::ConfigOptions::default()),
    ));

    let logical_pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        get_field_expr,
        Operator::Eq,
        Arc::new(Literal::new(DfScalarValue::Int64(Some(20)))),
    ));

    assert!(can_pushdown_filter(&logical_pred, logical_schema.as_ref()));

    let factory: Arc<dyn datafusion_physical_expr_adapter::PhysicalExprAdapterFactory> =
        Arc::new(DefaultPhysicalExprAdapterFactory);

    let adapted =
        FileSchemaAdapter::try_new(&table_schema, &[], meta.arrow_schema(), factory.as_ref())
            .unwrap()
            .predicate(&logical_pred)
            .unwrap();

    let (lowered, out) = scan_with_expr(&bytes, &meta, &adapted);
    // DataFusion's default adapter pushes the widening cast outside `get_field`,
    // so our compiler inverts it all the way to `ColumnSelector::Path`.
    assert!(!lowered.filters.is_empty());
    assert_eq!(collect_i32(&out, 0), vec![Some(2)]);

    // A cast from Int32 to Utf8 inside a struct cannot be inverted
    // for LIKE. Evaluate the full expression on a batch.
    let lossy_logical_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![Field::new("x", DataType::Utf8, true)])),
            true,
        ),
    ]));

    let lossy_table_schema = TableSchema::from(Arc::clone(&lossy_logical_schema));
    let lossy_get_field: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "get_field",
        datafusion_functions::core::get_field(),
        vec![
            Arc::new(Column::new("s", 1)),
            Arc::new(Literal::new(DfScalarValue::Utf8(Some("x".to_string())))),
        ],
        Arc::new(Field::new("x", DataType::Utf8, true)),
        Arc::new(datafusion_common::config::ConfigOptions::default()),
    ));

    let lossy_pred: Arc<dyn PhysicalExpr> = Arc::new(LikeExpr::new(
        false,
        false,
        lossy_get_field,
        Arc::new(Literal::new(DfScalarValue::Utf8(Some("2%".to_string())))),
    ));

    assert!(can_pushdown_filter(
        &lossy_pred,
        lossy_logical_schema.as_ref()
    ));
    let adapted_lossy = FileSchemaAdapter::try_new(
        &lossy_table_schema,
        &[],
        meta.arrow_schema(),
        factory.as_ref(),
    )
    .unwrap()
    .predicate(&lossy_pred)
    .unwrap();

    let (lowered_lossy, out_lossy) = scan_with_expr(&bytes, &meta, &adapted_lossy);
    assert!(
        matches!(lowered_lossy.filters.as_slice(), [ScanFilter::Batch { .. }]),
        "adapted={adapted_lossy:?}, lowered_filters_len={}, statically_false={}",
        lowered_lossy.filters.len(),
        lowered_lossy.statically_false
    );
    assert_eq!(collect_i32(&out_lossy, 0), vec![Some(2)]);

    // Repeated `List` column filter MUST lower to `ScanFilter::Batch`.
    let list_not_null: Arc<dyn PhysicalExpr> =
        Arc::new(IsNotNullExpr::new(Arc::new(Column::new("items", 2))));

    let (lowered_list, out_list) = scan_with_expr(&bytes, &meta, &list_not_null);
    assert!(matches!(
        lowered_list.filters.as_slice(),
        [ScanFilter::Batch { .. }]
    ));
    assert_eq!(collect_i32(&out_list, 0), vec![Some(1), Some(2), None]);

    // Widening cast out-of-range overflow boundary (`CAST(id AS Int64) = i64::MAX`).
    let overflow_eq: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(CastExpr::new(
            Arc::new(Column::new("id", 0)),
            DataType::Int64,
            None,
        )),
        Operator::Eq,
        Arc::new(Literal::new(DfScalarValue::Int64(Some(i64::MAX)))),
    ));

    let (lowered_ovf, out_ovf) = scan_with_expr(&bytes, &meta, &overflow_eq);
    assert!(lowered_ovf.statically_false);
    assert!(out_ovf.is_empty());

    // `CAST(id AS Int64) < i64::MAX` is tautologically true for all non-null `Int32`,
    // but NULL must still fail (`IsNotNull`).
    let overflow_lt: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(CastExpr::new(
            Arc::new(Column::new("id", 0)),
            DataType::Int64,
            None,
        )),
        Operator::Lt,
        Arc::new(Literal::new(DfScalarValue::Int64(Some(i64::MAX)))),
    ));

    let (lowered_lt, out_lt) = scan_with_expr(&bytes, &meta, &overflow_lt);
    assert!(matches!(
        lowered_lt.filters.as_slice(),
        [f] if matches!(
            single_pred(f),
            Some(ColumnPredicate {
                predicate: ValuePredicate::IsNotNull,
                ..
            })
        )
    ));
    assert_eq!(collect_i32(&out_lt, 0), vec![Some(1), Some(2)]);
}

#[test]
fn date32_to_date64_cast_inversion_handles_non_midnight_boundaries() {
    use arrow_array::Date32Array;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("d", DataType::Date32, true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(Date32Array::from(vec![Some(0), Some(1), Some(2), None])),
        ],
    )
    .unwrap();

    let (bytes, meta) = write_and_open(&batch);

    // Non-midnight Date64 equality (`day 1 + 1ms`) is impossible for `Date32`.
    let eq_non_midnight: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(CastExpr::new(
            Arc::new(Column::new("d", 1)),
            DataType::Date64,
            None,
        )),
        Operator::Eq,
        Arc::new(Literal::new(DfScalarValue::Date64(Some(86_400_001)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &eq_non_midnight);
    assert!(lowered.statically_false);
    assert!(out.is_empty());

    // `CAST(d AS Date64) > 86_400_001` (`day 1 + 1ms`) requires `d > 1` -> only day 2!
    let gt_non_midnight: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(CastExpr::new(
            Arc::new(Column::new("d", 1)),
            DataType::Date64,
            None,
        )),
        Operator::Gt,
        Arc::new(Literal::new(DfScalarValue::Date64(Some(86_400_001)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &gt_non_midnight);
    assert!(matches!(lowered.filters.as_slice(), [ScanFilter::Expr(_)]));
    assert_eq!(collect_i32(&out, 0), vec![Some(3)]);
}

#[test]
fn column_nulls_batch_expressions_and_dynamic_bridge_monotonicity() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new("b", DataType::Int32, true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), Some(2), Some(3), None])),
            Arc::new(Int32Array::from(vec![Some(4), Some(3), Some(1), Some(5)])),
        ],
    )
    .unwrap();

    let (bytes, meta) = write_and_open(&batch);

    // A null id fails `id + 1 > 2`.
    let opaque_no_null: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Plus,
            Arc::new(Literal::new(DfScalarValue::Int32(Some(1)))),
        )),
        Operator::Gt,
        Arc::new(Literal::new(DfScalarValue::Int32(Some(2)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &opaque_no_null);
    assert!(matches!(
        lowered.filters.as_slice(),
        [ScanFilter::Column { filter, .. }] if !filter.passes_null()
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(2), Some(3)]);

    // A null id passes `id IS NULL OR id + 1 = 3`.
    let opaque_with_null: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(IsNullExpr::new(Arc::new(Column::new("id", 0)))),
        Operator::Or,
        Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("id", 0)),
                Operator::Plus,
                Arc::new(Literal::new(DfScalarValue::Int32(Some(1)))),
            )),
            Operator::Eq,
            Arc::new(Literal::new(DfScalarValue::Int32(Some(3)))),
        )),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &opaque_with_null);
    assert!(matches!(
        lowered.filters.as_slice(),
        [ScanFilter::Column { filter, .. }] if filter.passes_null()
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(2), None]);

    // Both columns are needed to evaluate `id + b = 5`.
    let multi_col: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Plus,
            Arc::new(Column::new("b", 1)),
        )),
        Operator::Eq,
        Arc::new(Literal::new(DfScalarValue::Int32(Some(5)))),
    ));

    let (lowered, out) = scan_with_expr(&bytes, &meta, &multi_col);
    assert!(matches!(
        lowered.filters.as_slice(),
        [ScanFilter::Batch { .. }]
    ));
    assert_eq!(collect_i32(&out, 0), vec![Some(1), Some(2)]);

    // `DynamicFilterPhysicalExpr` end-to-end + monotonicity check:
    // start at `true` -> tighten to `id <= 2` -> replace with unlowerable `id + b = 5`
    // and verify `DfDynamicFilterBridge` never widens back to `None`.
    let dyn_inner = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("id", 0))],
        Arc::new(Literal::new(DfScalarValue::Boolean(Some(true)))),
    ));

    let dyn_expr: Arc<dyn PhysicalExpr> = Arc::clone(&dyn_inner) as Arc<dyn PhysicalExpr>;
    let lowered_dyn = lower_filters(&dyn_expr, &meta).unwrap();
    assert!(matches!(
        lowered_dyn.filters.as_slice(),
        [ScanFilter::Dynamic(_), ScanFilter::Batch { .. }]
    ));

    let ScanFilter::Dynamic(DynamicPredicate { source, .. }) = &lowered_dyn.filters[0] else {
        panic!("expected ScanFilter::Dynamic");
    };

    assert_eq!(source.snapshot().predicate, None);

    // Mutate the dynamic filter AFTER `lower_filters` from `lit(true)` (NULLs
    // pass) to `id <= 2` (NULLs must fail) and execute the ALREADY-LOWERED
    // filters to verify `ScanFilter::Batch` never froze `passes_null()`.
    dyn_inner
        .update(Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::LtEq,
            Arc::new(Literal::new(DfScalarValue::Int32(Some(2)))),
        )))
        .unwrap();
    let tightened = source.snapshot().predicate;
    assert!(tightened.is_some());

    let reader = meta
        .scan(ScanOptions::new().with_filters(lowered_dyn.filters.clone()))
        .unwrap()
        .into_reader(bytes.clone());

    let dyn_out: Vec<RecordBatch> = reader.collect::<par1_arrow::reader::Result<_>>().unwrap();
    assert_eq!(collect_i32(&dyn_out, 0), vec![Some(1), Some(2)]);

    // Only the range in `id >= 1 AND id <> 2` becomes a dynamic
    // bound. The batch predicate must still exclude 2.
    let conj_dyn_inner = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("id", 0))],
        Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("id", 0)),
                Operator::GtEq,
                Arc::new(Literal::new(DfScalarValue::Int32(Some(1)))),
            )),
            Operator::And,
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("id", 0)),
                Operator::NotEq,
                Arc::new(Literal::new(DfScalarValue::Int32(Some(2)))),
            )),
        )),
    ));

    let conj_dyn_expr: Arc<dyn PhysicalExpr> = conj_dyn_inner;
    let (lowered_conj, conj_out) = scan_with_expr(&bytes, &meta, &conj_dyn_expr);
    assert!(matches!(
        lowered_conj.filters.as_slice(),
        [ScanFilter::Dynamic(_), ScanFilter::Batch { .. }]
    ));
    assert_eq!(collect_i32(&conj_out, 0), vec![Some(1), Some(3)]);

    // Updating to an unlowerable expression MUST NOT widen the dynamic bound back to `None`.
    dyn_inner.update(Arc::clone(&multi_col)).unwrap();
    assert_eq!(source.snapshot().predicate, tightened);
    // Repeated poll on the same unlowerable generation hits O(1) cache cleanly.
    assert_eq!(source.snapshot().predicate, tightened);

    // `wrap_as_identity_dict` accepts max-size Int8 (128) and UInt8 (256) arrays.
    let int8_vals: ArrayRef = Arc::new(Int32Array::from_iter_values(0..128));
    assert!(wrap_as_identity_dict(&int8_vals, &DataType::Int8).is_some());
    let uint8_vals: ArrayRef = Arc::new(Int32Array::from_iter_values(0..256));
    assert!(wrap_as_identity_dict(&uint8_vals, &DataType::UInt8).is_some());
    let too_big: ArrayRef = Arc::new(Int32Array::from_iter_values(0..257));
    assert!(wrap_as_identity_dict(&too_big, &DataType::UInt8).is_none());
}

#[test]
fn dynamic_bound_under_or_cannot_exclude_rows_from_the_other_branch() {
    use datafusion_physical_expr::expressions::lit;

    let batch =
        RecordBatch::try_from_iter([("id", Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef)])
            .unwrap();

    let (bytes, meta) = write_and_open(&batch);
    let id: Arc<dyn PhysicalExpr> = Arc::new(Column::new("id", 0));
    let dynamic = DynamicFilterPhysicalExpr::new(
        vec![Arc::clone(&id)],
        Arc::new(BinaryExpr::new(Arc::clone(&id), Operator::LtEq, lit(1_i32))),
    );

    let expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(dynamic),
        Operator::Or,
        Arc::new(BinaryExpr::new(id, Operator::Eq, lit(3_i32))),
    ));

    let (lowered, batches) = scan_with_expr(&bytes, &meta, &expr);
    assert!(matches!(
        lowered.filters.as_slice(),
        [ScanFilter::Batch { .. }]
    ));
    assert_eq!(collect_i32(&batches, 0), vec![Some(1), Some(3)]);
}
