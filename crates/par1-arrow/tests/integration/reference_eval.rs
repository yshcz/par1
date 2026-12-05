//! Self-tests for the `par1` SQL-semantics reference evaluator
//! (`common::reference_eval`).
//!
//! Explicitly verifies every tricky semantic boundary and regression
//! counterexample before follow-up pruning and filter tests build on top of it:
//! - Float `±0.0` equality with sign-bit preservation, `NaN` across all
//!   predicates, and non-representable `f32` against `Float16`.
//! - `UInt8 Eq(-1)` with `null_allowed = true` and `IsNull AND Eq(..., true)`.
//! - `optional struct s { required int x; }` with `s = NULL` and child slot `0`
//!   (and multi-level struct ancestry), preserving original child/parent
//!   buffers in output.
//! - `Decimal32`/`64`/`128`/`256` with `Int128` and big-endian `Bytes`
//!   including empty `BYTE_ARRAY` = `0` and `PARQUET-686` signed/unsigned
//!   boundary bytes.
//! - `StartsWith`/`EndsWith` across `Utf8`/`LargeUtf8`/`Utf8View`/`Binary`/
//!   `LargeBinary`/`BinaryView`/`FixedSizeBinary`/`Dictionary`.
//! - All four `Filter` variants (`Column`, `ColumnEval`, `DynamicColumn`,
//!   `Batch`), `Projection::None`, partial nested projections, and
//!   discontinuous `RowSelection` + duplicate/reordered `RowGroupSpec` +
//!   global `offset`/`limit`.

use crate::common;

use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_array::types::Float16Type;
use arrow_array::*;
use arrow_buffer::{IntervalDayTime, NullBuffer, OffsetBuffer, ScalarBuffer, i256};
use arrow_schema::{DataType, Field, Fields, IntervalUnit, TimeUnit};
use bytes::Bytes;
use common::reference_eval::{
    ReferenceQuery, assert_arrays_eq_exact, assert_batches_eq_exact, eval_predicate_on_array,
    evaluate_batches, evaluate_file, schema_of,
};
use par1_arrow::reader::*;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;

type F16 = <Float16Type as ArrowPrimitiveType>::Native;

fn write_parquet_rgs(batches: &[RecordBatch]) -> Bytes {
    assert!(!batches.is_empty());
    let mut out = Vec::new();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(usize::MAX))
        .build();
    let mut writer = ArrowWriter::try_new(&mut out, batches[0].schema(), Some(props)).unwrap();
    for (idx, b) in batches.iter().enumerate() {
        writer.write(b).unwrap();
        if idx + 1 < batches.len() {
            writer.flush().unwrap();
        }
    }
    writer.close().unwrap();
    Bytes::from(out)
}

fn open_meta(bytes: &Bytes) -> ReaderMetadata {
    ReaderMetadata::open(bytes, OpenConfig::default()).unwrap()
}

fn collect_i32(batches: &[RecordBatch], col: usize) -> Vec<Option<i32>> {
    let mut out = Vec::new();
    for b in batches {
        let a = b.column(col).as_any().downcast_ref::<Int32Array>().unwrap();
        for i in 0..a.len() {
            out.push(a.is_valid(i).then(|| a.value(i)));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. Float ±0.0, NaN, and Float16 precision

#[test]
fn float_sql_semantics_zero_nan_and_f16() {
    // Float64: [-0.0, +0.0, NaN, 5.0, NULL]
    let f64_arr = Float64Array::from(vec![Some(-0.0), Some(0.0), Some(f64::NAN), Some(5.0), None]);

    // -0.0 == +0.0; NaN fails Eq (even Eq(NaN)).
    assert_eq!(
        eval_predicate_on_array(
            &f64_arr,
            None,
            &ColumnPredicate::Eq(ScalarValue::Float64(0.0)),
            false
        )
        .unwrap(),
        vec![true, true, false, false, false]
    );
    assert_eq!(
        eval_predicate_on_array(
            &f64_arr,
            None,
            &ColumnPredicate::Eq(ScalarValue::Float64(f64::NAN)),
            false
        )
        .unwrap(),
        vec![false, false, false, false, false]
    );
    // NaN passes NotEq(5.0) and NotEq(NaN); -0.0 fails NotEq(+0.0).
    assert_eq!(
        eval_predicate_on_array(
            &f64_arr,
            None,
            &ColumnPredicate::NotEq(ScalarValue::Float64(5.0)),
            false
        )
        .unwrap(),
        vec![true, true, true, false, false]
    );
    assert_eq!(
        eval_predicate_on_array(
            &f64_arr,
            None,
            &ColumnPredicate::NotEq(ScalarValue::Float64(0.0)),
            false
        )
        .unwrap(),
        vec![false, false, true, true, false]
    );
    assert_eq!(
        eval_predicate_on_array(
            &f64_arr,
            None,
            &ColumnPredicate::NotEq(ScalarValue::Float64(f64::NAN)),
            false
        )
        .unwrap(),
        vec![true, true, true, true, false]
    );
    // Range: NaN fails even unbounded Range; -0.0 matches [0.0, 0.0] and fails (0.0, ..).
    assert_eq!(
        eval_predicate_on_array(
            &f64_arr,
            None,
            &ColumnPredicate::Range {
                lower: Some((ScalarValue::Float64(0.0), true)),
                upper: Some((ScalarValue::Float64(0.0), true)),
            },
            false
        )
        .unwrap(),
        vec![true, true, false, false, false]
    );
    assert_eq!(
        eval_predicate_on_array(
            &f64_arr,
            None,
            &ColumnPredicate::Range {
                lower: None,
                upper: None,
            },
            false
        )
        .unwrap(),
        vec![true, true, false, true, false]
    );
    // In / NotIn: NaN fails In([NaN, 5.0]) and passes NotIn([NaN, 5.0]).
    let set = Arc::from([ScalarValue::Float64(f64::NAN), ScalarValue::Float64(0.0)]);
    assert_eq!(
        eval_predicate_on_array(
            &f64_arr,
            None,
            &ColumnPredicate::In(Arc::clone(&set)),
            false
        )
        .unwrap(),
        vec![true, true, false, false, false]
    );
    assert_eq!(
        eval_predicate_on_array(&f64_arr, None, &ColumnPredicate::NotIn(set), false).unwrap(),
        vec![false, false, true, true, false]
    );
    // IsNull / IsNotNull: NaN is NOT NULL!
    assert_eq!(
        eval_predicate_on_array(&f64_arr, None, &ColumnPredicate::IsNull, false).unwrap(),
        vec![false, false, false, false, true]
    );
    assert_eq!(
        eval_predicate_on_array(&f64_arr, None, &ColumnPredicate::IsNotNull, false).unwrap(),
        vec![true, true, true, true, false]
    );

    // End-to-end Parquet file: Eq(+0.0) selects -0.0 and PRESERVES its sign bit.
    let schema = schema_of(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("f32", DataType::Float32, true),
        Field::new("f64", DataType::Float64, true),
        Field::new("f16", DataType::Float16, true),
    ]);
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])),
            Arc::new(Float32Array::from(vec![
                Some(-0.0_f32),
                Some(0.0_f32),
                Some(f32::NAN),
                Some(1.0_f32),
                None,
            ])),
            Arc::new(f64_arr),
            Arc::new(Float16Array::from(vec![
                Some(F16::from_f32(-0.0)),
                Some(F16::from_f32(0.0)),
                Some(F16::NAN),
                Some(F16::from_f32(1.0)),
                None,
            ])),
        ],
    )
    .unwrap();
    let file = write_parquet_rgs(&[batch]);
    let meta = open_meta(&file);

    // Filter f32 == +0.0 -> keeps rows 0 (-0.0) and 1 (+0.0) with original sign bits!
    let res = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("f32".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Float32(0.0)),
            null_allowed: false,
        }),
    )
    .unwrap();
    assert_eq!(collect_i32(&res.batches, 0), vec![Some(0), Some(1)]);
    let out_f32 = res.batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<Float32Array>()
        .unwrap();
    assert_eq!(out_f32.value(0).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(out_f32.value(1).to_bits(), 0.0_f32.to_bits());
    let out_f64 = res.batches[0]
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(out_f64.value(0).to_bits(), (-0.0_f64).to_bits());
    let out_f16 = res.batches[0]
        .column(3)
        .as_any()
        .downcast_ref::<Float16Array>()
        .unwrap();
    assert_eq!(out_f16.value(0).to_bits(), F16::from_f32(-0.0).to_bits());

    // Non-representable f32 (1.0001_f32 rounds to 1.0 in f16) must NOT match Float16(1.0)!
    let res_f16 = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("f16".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Float32(1.0001_f32)),
            null_allowed: false,
        }),
    )
    .unwrap();
    assert_eq!(res_f16.total_rows(), 0);

    // Exact Float16 match via 2-byte LE Bytes also works for -0.0 == +0.0.
    let res_f16_bytes = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("f16".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::copy_from_slice(
                &F16::from_f32(0.0).to_le_bytes(),
            ))),
            null_allowed: false,
        }),
    )
    .unwrap();
    assert_eq!(
        collect_i32(&res_f16_bytes.batches, 0),
        vec![Some(0), Some(1)]
    );
}

// ---------------------------------------------------------------------------
// 2. UInt8 Eq(-1) + null_allowed = true & IsNull AND Eq(..., true)

#[test]
fn uint8_out_of_domain_with_null_allowed() {
    let schema = schema_of(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("u", DataType::UInt8, true),
    ]);
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
            Arc::new(UInt8Array::from(vec![Some(0), None, Some(255), None])),
        ],
    )
    .unwrap();
    let file = write_parquet_rgs(&[batch]);
    let meta = open_meta(&file);

    // UInt8 Eq(-1) with null_allowed = true MUST preserve NULL rows (1, 3).
    let res = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("u".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(-1)),
            null_allowed: true,
        }),
    )
    .unwrap();
    assert_eq!(collect_i32(&res.batches, 0), vec![Some(1), Some(3)]);

    // With null_allowed = false: 0 rows survive.
    let res_false = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("u".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(-1)),
            null_allowed: false,
        }),
    )
    .unwrap();
    assert_eq!(res_false.total_rows(), 0);

    // IsNull AND Eq(7, null_allowed = true) preserves NULL rows (1, 3).
    let res_conj = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new()
            .with_filter(Filter::Column {
                target: ColumnTarget::Name("u".into()),
                predicate: ColumnPredicate::IsNull,
                null_allowed: false,
            })
            .with_filter(Filter::Column {
                target: ColumnTarget::Name("u".into()),
                predicate: ColumnPredicate::Eq(ScalarValue::Int32(7)),
                null_allowed: true,
            }),
    )
    .unwrap();
    assert_eq!(collect_i32(&res_conj.batches, 0), vec![Some(1), Some(3)]);
}

// ---------------------------------------------------------------------------
// 3. Struct ancestor NULL synthesis (optional struct { required int x })

#[test]
fn struct_ancestor_null_synthesis_preserves_buffers() {
    // optional struct s { required int x; optional utf8 y; }
    // Row 0: s = { x: 0, y: "a" }   (s is valid, x == 0)
    // Row 1: s = NULL (child slot x == 0, y == "z") -> s.x is logically NULL!
    // Row 2: s = { x: 5, y: NULL }  (s is valid, x == 5)
    let x_field = Arc::new(Field::new("x", DataType::Int32, false));
    let y_field = Arc::new(Field::new("y", DataType::Utf8, true));
    let s_fields = Fields::from(vec![Arc::clone(&x_field), Arc::clone(&y_field)]);

    let s_nulls = NullBuffer::from(vec![true, false, true]);
    let s_arr = StructArray::try_new(
        s_fields.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 0, 5])),
            Arc::new(StringArray::from(vec![Some("a"), Some("z"), None])),
        ],
        Some(s_nulls),
    )
    .unwrap();

    // Two-level nesting: optional outer { required inner { required int k; } }
    // Row 0: outer = { inner: { k: 0 } }
    // Row 1: outer = NULL (inner valid, k == 0) -> outer.inner.k is logically NULL!
    // Row 2: outer = { inner: { k: 9 } }
    let k_field = Arc::new(Field::new("k", DataType::Int32, false));
    let inner_fields = Fields::from(vec![k_field]);
    let inner_arr = StructArray::try_new(
        inner_fields.clone(),
        vec![Arc::new(Int32Array::from(vec![0, 0, 9]))],
        None,
    )
    .unwrap();
    let outer_fields = Fields::from(vec![Arc::new(Field::new(
        "inner",
        DataType::Struct(inner_fields),
        false,
    ))]);
    let outer_arr = StructArray::try_new(
        outer_fields.clone(),
        vec![Arc::new(inner_arr)],
        Some(NullBuffer::from(vec![true, false, true])),
    )
    .unwrap();

    let schema = schema_of(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("s", DataType::Struct(s_fields), true),
        Field::new("outer", DataType::Struct(outer_fields), true),
    ]);
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![10, 20, 30])),
            Arc::new(s_arr),
            Arc::new(outer_arr),
        ],
    )
    .unwrap();

    let file = write_parquet_rgs(std::slice::from_ref(&batch));
    let meta = open_meta(&file);

    // s.x == 0 (null_allowed = false): MUST only match row 0 (id = 10), NOT row 1 (s = NULL, slot = 0)!
    for res in [
        evaluate_file(
            &file,
            &meta,
            &ReferenceQuery::new().with_filter(Filter::Column {
                target: ColumnTarget::Path(vec!["s".into(), "x".into()]),
                predicate: ColumnPredicate::Eq(ScalarValue::Int32(0)),
                null_allowed: false,
            }),
        )
        .unwrap(),
        evaluate_batches(
            &meta,
            std::slice::from_ref(&batch),
            &ReferenceQuery::new().with_filter(Filter::Column {
                target: ColumnTarget::Path(vec!["s".into(), "x".into()]),
                predicate: ColumnPredicate::Eq(ScalarValue::Int32(0)),
                null_allowed: false,
            }),
        )
        .unwrap(),
    ] {
        assert_eq!(collect_i32(&res.batches, 0), vec![Some(10)]);
    }

    // s.x IS NULL: MUST match row 1 (id = 20), preserving original parent validity & child buffers!
    let res_null = evaluate_batches(
        &meta,
        std::slice::from_ref(&batch),
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Path(vec!["s".into(), "x".into()]),
            predicate: ColumnPredicate::IsNull,
            null_allowed: false,
        }),
    )
    .unwrap();
    assert_eq!(collect_i32(&res_null.batches, 0), vec![Some(20)]);
    let out_s = res_null.batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert!(out_s.is_null(0), "parent struct row must stay NULL");
    let out_x = out_s
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert!(
        out_x.nulls().is_none(),
        "required child buffer must stay non-null"
    );
    assert_eq!(
        out_x.value(0),
        0,
        "underlying child slot preserved verbatim"
    );
    let out_y = out_s
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(out_y.value(0), "z", "sibling child slot preserved verbatim");

    // 2-level optional outer -> required inner -> required k == 0 excludes row 1!
    let res_deep = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Path(vec!["outer".into(), "inner".into(), "k".into()]),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(0)),
            null_allowed: false,
        }),
    )
    .unwrap();
    assert_eq!(collect_i32(&res_deep.batches, 0), vec![Some(10)]);

    // Partial Struct projection (project only s.y while filtering on s.x).
    let res_partial = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new()
            .with_projection(Projection::paths([["s", "y"]]))
            .with_filter(Filter::Column {
                target: ColumnTarget::Path(vec!["s".into(), "x".into()]),
                predicate: ColumnPredicate::Eq(ScalarValue::Int32(0)),
                null_allowed: true,
            }),
    )
    .unwrap();
    assert_eq!(res_partial.total_rows(), 2); // rows 0 and 1
    let partial_s = res_partial.batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(partial_s.num_columns(), 1);
    assert!(partial_s.is_valid(0));
    assert!(partial_s.is_null(1));

    // Filter::ColumnEval on s.x also respects Struct ancestor NULL synthesis:
    // Row 1 has s = NULL and child slot 0 (even), so allow_null=false rejects it
    // while allow_null=true accepts it.
    let res_eval_no_null = evaluate_batches(
        &meta,
        std::slice::from_ref(&batch),
        &ReferenceQuery::new().with_filter(Filter::ColumnEval {
            target: ColumnTarget::Path(vec!["s".into(), "x".into()]),
            evaluator: Arc::new(EvenEval { allow_null: false }),
        }),
    )
    .unwrap();
    assert_eq!(collect_i32(&res_eval_no_null.batches, 0), vec![Some(10)]);

    let res_eval_with_null = evaluate_batches(
        &meta,
        &[batch],
        &ReferenceQuery::new().with_filter(Filter::ColumnEval {
            target: ColumnTarget::Path(vec!["s".into(), "x".into()]),
            evaluator: Arc::new(EvenEval { allow_null: true }),
        }),
    )
    .unwrap();
    assert_eq!(
        collect_i32(&res_eval_with_null.batches, 0),
        vec![Some(10), Some(20)]
    );
}

// ---------------------------------------------------------------------------
// 4. Decimal32/64/128/256 with Int128 & big-endian Bytes (incl. empty = 0)

#[test]
fn decimals_and_empty_be_bytes_zero() {
    let d32 = Decimal32Array::from(vec![
        Some(-128),
        Some(0),
        Some(127),
        Some(128),
        Some(256),
        None,
    ])
    .with_precision_and_scale(9, 2)
    .unwrap();
    let d64 = Decimal64Array::from(vec![Some(-1), Some(0), Some(128), None])
        .with_precision_and_scale(15, 2)
        .unwrap();
    let d128 = Decimal128Array::from(vec![Some(-1), Some(0), Some(128), Some(256), None])
        .with_precision_and_scale(30, 5)
        .unwrap();
    let huge = i256::from_i128(1) << 200;
    let d256 = Decimal256Array::from(vec![
        Some(i256::from_i128(-128)),
        Some(i256::ZERO),
        Some(i256::from_i128(256)),
        Some(huge),
        None,
    ])
    .with_precision_and_scale(65, 4)
    .unwrap();

    // Empty BYTE_ARRAY decimal == 0 (must not panic).
    let empty_zero = ScalarValue::Bytes(Bytes::new());
    assert_eq!(
        eval_predicate_on_array(&d32, None, &ColumnPredicate::Eq(empty_zero.clone()), false)
            .unwrap(),
        vec![false, true, false, false, false, false]
    );
    assert_eq!(
        eval_predicate_on_array(&d64, None, &ColumnPredicate::Eq(empty_zero.clone()), false)
            .unwrap(),
        vec![false, true, false, false]
    );
    assert_eq!(
        eval_predicate_on_array(&d128, None, &ColumnPredicate::Eq(empty_zero.clone()), false)
            .unwrap(),
        vec![false, true, false, false, false]
    );
    assert_eq!(
        eval_predicate_on_array(&d256, None, &ColumnPredicate::Eq(empty_zero), false).unwrap(),
        vec![false, true, false, false, false]
    );

    // PARQUET-686 signed two's-complement BE bytes:
    // [0x80] == -128, [0xff] == -1, [0x00, 0x7f] == 127, [0x00, 0x80] == 128, [0x01, 0x00] == 256.
    assert_eq!(
        eval_predicate_on_array(
            &d32,
            None,
            &ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(&[0x80]))),
            false
        )
        .unwrap(),
        vec![true, false, false, false, false, false]
    );
    assert_eq!(
        eval_predicate_on_array(
            &d32,
            None,
            &ColumnPredicate::Range {
                lower: Some((ScalarValue::Bytes(Bytes::from_static(&[0x00, 0x7f])), false)),
                upper: Some((ScalarValue::Bytes(Bytes::from_static(&[0x01, 0x00])), true)),
            },
            false
        )
        .unwrap(),
        vec![false, false, false, true, true, false]
    );
    // Int128 scalar on Decimal128 & Decimal256.
    assert_eq!(
        eval_predicate_on_array(
            &d128,
            None,
            &ColumnPredicate::Eq(ScalarValue::Int128(128)),
            false
        )
        .unwrap(),
        vec![false, false, true, false, false]
    );
    // Full 32-byte BE representation of 2^200 on Decimal256.
    assert_eq!(
        eval_predicate_on_array(
            &d256,
            None,
            &ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::copy_from_slice(
                &huge.to_be_bytes()
            ))),
            false
        )
        .unwrap(),
        vec![false, false, false, true, false]
    );
    // >32-byte out-of-range positive & negative decimal literals never overflow.
    let mut above_max = vec![0x01u8];
    above_max.extend_from_slice(&[0x00u8; 32]);
    assert_eq!(
        eval_predicate_on_array(
            &d256,
            None,
            &ColumnPredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Bytes(Bytes::from(above_max)), false)),
            },
            false
        )
        .unwrap(),
        vec![true, true, true, true, false]
    );
}

// ---------------------------------------------------------------------------
// 5. StartsWith / EndsWith across Utf8 / View / Binary / FixedSizeBinary / Dictionary

#[test]
fn bytes_views_and_dictionary_predicates() {
    let vals = vec![
        Some("alpha_one"),
        Some("alpha_two_long_string_exceeding_12_bytes"),
        Some("beta_one"),
        Some("é_prefix_漢"),
        None,
    ];
    let s_arr = StringArray::from(vals.clone());
    let ls_arr = LargeStringArray::from(vals.clone());
    let sv_arr = StringViewArray::from(vals.clone());
    let b_arr = BinaryArray::from(vec![
        Some(b"alpha_one".as_slice()),
        Some(b"alpha_two_long_string_exceeding_12_bytes".as_slice()),
        Some(b"beta_one".as_slice()),
        Some("é_prefix_漢".as_bytes()),
        None,
    ]);
    let bv_arr = BinaryViewArray::from(vec![
        Some(b"alpha_one".as_slice()),
        Some(b"alpha_two_long_string_exceeding_12_bytes".as_slice()),
        Some(b"beta_one".as_slice()),
        Some("é_prefix_漢".as_bytes()),
        None,
    ]);
    // Dictionary with both a NULL key AND a NULL value in the dictionary table!
    let dict_values = Arc::new(StringArray::from(vec![
        Some("alpha_one"),
        Some("alpha_two_long_string_exceeding_12_bytes"),
        Some("beta_one"),
        None, // index 3 is NULL in values
    ]));
    let dict_keys = Int32Array::from(vec![Some(0), Some(1), Some(2), Some(3), None]);
    let dict_arr = DictionaryArray::try_new(dict_keys, dict_values).unwrap();

    for arr in [
        &s_arr as &dyn Array,
        &ls_arr as &dyn Array,
        &sv_arr as &dyn Array,
        &b_arr as &dyn Array,
        &bv_arr as &dyn Array,
    ] {
        assert_eq!(
            eval_predicate_on_array(
                arr,
                None,
                &ColumnPredicate::StartsWith(Bytes::from_static(b"alpha")),
                false
            )
            .unwrap(),
            vec![true, true, false, false, false]
        );
        assert_eq!(
            eval_predicate_on_array(
                arr,
                None,
                &ColumnPredicate::EndsWith(Bytes::from_static(b"_one")),
                false
            )
            .unwrap(),
            vec![true, false, true, false, false]
        );
        assert_eq!(
            eval_predicate_on_array(
                arr,
                None,
                &ColumnPredicate::EndsWith(Bytes::from_static("漢".as_bytes())),
                true
            )
            .unwrap(),
            vec![false, false, false, true, true]
        );
    }

    // Dictionary: both key-null (row 4) and value-null (row 3) behave as NULL!
    assert_eq!(
        eval_predicate_on_array(
            &dict_arr,
            None,
            &ColumnPredicate::StartsWith(Bytes::from_static(b"alpha")),
            false
        )
        .unwrap(),
        vec![true, true, false, false, false]
    );
    assert_eq!(
        eval_predicate_on_array(&dict_arr, None, &ColumnPredicate::IsNull, false).unwrap(),
        vec![false, false, false, true, true]
    );
    assert_eq!(
        eval_predicate_on_array(
            &dict_arr,
            None,
            &ColumnPredicate::EndsWith(Bytes::from_static(b"_one")),
            true
        )
        .unwrap(),
        vec![true, false, true, true, true]
    );
}

// ---------------------------------------------------------------------------
// 6. Filter::ColumnEval, DynamicColumn, Batch, Projection::None,
//    discontinuous RowSelection + duplicate/reordered RG plan + offset/limit

struct EvenEval {
    allow_null: bool,
}

impl ArrayEvaluator for EvenEval {
    fn evaluate(&self, values: &dyn Array) -> Result<BooleanArray> {
        let a = values.as_any().downcast_ref::<Int32Array>().unwrap();
        // Deliberately emit a NULL boolean on value == 99 (must count as false).
        Ok((0..a.len())
            .map(|i| {
                if a.is_null(i) || a.value(i) == 99 {
                    None
                } else {
                    Some(a.value(i) % 2 == 0)
                }
            })
            .collect())
    }

    fn null_matches(&self) -> bool {
        self.allow_null
    }
}

struct ToggleDynamic {
    generation: AtomicU64,
    threshold: Option<i32>,
}

impl DynamicColumnFilter for ToggleDynamic {
    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    fn current(&self) -> Option<ColumnPredicate> {
        self.threshold.map(|t| ColumnPredicate::Range {
            lower: Some((ScalarValue::Int32(t), true)),
            upper: None,
        })
    }
}

#[test]
fn all_filter_variants_projection_none_and_discontinuous_plan() {
    let schema = schema_of(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("x", DataType::Int32, true),
        Field::new("y", DataType::Int32, false),
    ]);
    // RG 0: ids [0, 1, 2, 3], x = [Some(2), Some(99), None, Some(4)], y = [10, 20, 30, 40]
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
            Arc::new(Int32Array::from(vec![Some(2), Some(99), None, Some(4)])),
            Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
        ],
    )
    .unwrap();
    // RG 1: ids [10, 11, 12, 13, 14], x = [Some(6), Some(7), None, Some(8), Some(10)], y = [1, 2, 3, 4, 5]
    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![10, 11, 12, 13, 14])),
            Arc::new(Int32Array::from(vec![
                Some(6),
                Some(7),
                None,
                Some(8),
                Some(10),
            ])),
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
        ],
    )
    .unwrap();
    let file = write_parquet_rgs(&[rg0, rg1]);
    let meta = open_meta(&file);

    // Filter::ColumnEval with null_matches = true:
    // RG0: id 0 (x=2 even -> true), id 1 (x=99 -> NULL bool -> false), id 2 (x=NULL -> null_matches=true), id 3 (x=4 -> true).
    let res_eval = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new()
            .with_row_groups([0])
            .with_filter(Filter::ColumnEval {
                target: ColumnTarget::Name("x".into()),
                evaluator: Arc::new(EvenEval { allow_null: true }),
            }),
    )
    .unwrap();
    assert_eq!(
        collect_i32(&res_eval.batches, 0),
        vec![Some(0), Some(2), Some(3)]
    );

    // Filter::DynamicColumn with current() == None passes every row.
    let dyn_none = Arc::new(ToggleDynamic {
        generation: AtomicU64::new(0),
        threshold: None,
    });
    let res_dyn_none = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new().with_filter(Filter::DynamicColumn {
            target: ColumnTarget::Name("x".into()),
            source: dyn_none,
        }),
    )
    .unwrap();
    assert_eq!(res_dyn_none.total_rows(), 9);

    // Filter::DynamicColumn with current() == Some(x >= 8) keeps rows with id 1 (99), 13 (8), 14 (10).
    let dyn_some = Arc::new(ToggleDynamic {
        generation: AtomicU64::new(1),
        threshold: Some(8),
    });
    let res_dyn_some = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new().with_filter(Filter::DynamicColumn {
            target: ColumnTarget::Name("x".into()),
            source: dyn_some,
        }),
    )
    .unwrap();
    assert_eq!(
        collect_i32(&res_dyn_some.batches, 0),
        vec![Some(1), Some(13), Some(14)]
    );

    // Filter::Batch: x + y >= 12 (NULL when x is NULL -> counts as false).
    let batch_filter = Filter::Batch {
        projection: Projection::names(["x", "y"]),
        evaluator: Arc::new(|b: &RecordBatch| {
            let x = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
            let y = b.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
            Ok((0..b.num_rows())
                .map(|i| x.is_valid(i).then(|| x.value(i) + y.value(i) >= 12))
                .collect())
        }),
    };
    let res_batch = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new().with_filter(batch_filter),
    )
    .unwrap();
    // RG0: 2+10=12 (T), 99+20=119 (T), NULL (F), 4+40=44 (T)
    // RG1: 6+1=7 (F), 7+2=9 (F), NULL (F), 8+4=12 (T), 10+5=15 (T)
    assert_eq!(
        collect_i32(&res_batch.batches, 0),
        vec![Some(0), Some(1), Some(3), Some(13), Some(14)]
    );

    // Projection::None + filter-only column returns 0-column batches with exact row count.
    let res_none = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new()
            .with_projection(Projection::None)
            .with_filter(Filter::Column {
                target: ColumnTarget::Name("y".into()),
                predicate: ColumnPredicate::Range {
                    lower: Some((ScalarValue::Int32(4), true)),
                    upper: None,
                },
                null_allowed: false,
            }),
    )
    .unwrap();
    assert_eq!(res_none.schema.fields().len(), 0);
    // RG0: all 4 rows (y >= 10); RG1: 2 rows (y = 4, 5) => 6 surviving rows.
    assert_eq!(res_none.total_rows(), 6);

    // Duplicate/reordered RG plan [1, 1, 0] with distinct discontinuous RowSelections,
    // one apply_filters = false, plus global offset = 2, limit = 3.
    // Plan entry 0: RG 1, sel {0, 3, 4} (ids 10, 13, 14), apply_filters=true (x >= 8 -> ids 13, 14)
    // Plan entry 1: RG 1, sel {1, 2} (ids 11, 12), apply_filters=false -> ids 11, 12
    // Plan entry 2: RG 0, sel {0, 3} (ids 0, 3), apply_filters=false -> ids 0, 3
    // Pre-offset stream: [13, 14, 11, 12, 0, 3].
    // With offset = 2 (consumes all of plan entry 0!), limit = 3 => [11, 12, 0]!
    let plan = vec![
        RowGroupSpec::all(1).with_selection(RowSelection::from_ranges(5, [0..1, 3..5])),
        RowGroupSpec::all(1)
            .with_selection(RowSelection::from_ranges(5, std::iter::once(1..3)))
            .with_apply_filters(false),
        RowGroupSpec::all(0)
            .with_selection(RowSelection::from_ranges(4, [0..1, 3..4]))
            .with_apply_filters(false),
    ];
    let res_plan = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new()
            .with_row_group_specs(plan)
            .with_filter(Filter::Column {
                target: ColumnTarget::Name("x".into()),
                predicate: ColumnPredicate::Range {
                    lower: Some((ScalarValue::Int32(8), true)),
                    upper: None,
                },
                null_allowed: false,
            })
            .with_offset(2)
            .with_limit(3),
    )
    .unwrap();
    assert_eq!(
        collect_i32(&res_plan.batches, 0),
        vec![Some(11), Some(12), Some(0)]
    );
    // Plan entry 0 emitted 0 rows (fully consumed by offset), so only 2 batches emitted.
    assert_eq!(res_plan.batches.len(), 2);
}

// ---------------------------------------------------------------------------
// 7. Broad Arrow type matrix & exact batch comparison

#[test]
fn broad_arrow_type_matrix_and_exact_comparison() {
    let schema = schema_of(vec![
        Field::new("b", DataType::Boolean, true),
        Field::new("i8", DataType::Int8, true),
        Field::new("i64", DataType::Int64, true),
        Field::new("u64", DataType::UInt64, true),
        Field::new("d32", DataType::Date32, true),
        Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        Field::new("dur", DataType::Duration(TimeUnit::Millisecond), true),
        Field::new("fsb", DataType::FixedSizeBinary(3), true),
        Field::new("iv_ym", DataType::Interval(IntervalUnit::YearMonth), true),
        Field::new("iv_dt", DataType::Interval(IntervalUnit::DayTime), true),
        Field::new("n", DataType::Null, true),
        Field::new(
            "list",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
    ]);

    let list_arr = ListArray::try_new(
        Arc::new(Field::new("item", DataType::Int32, true)),
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 2, 2, 3])),
        Arc::new(Int32Array::from(vec![Some(1), Some(2), Some(3)])),
        Some(NullBuffer::from(vec![true, false, true])),
    )
    .unwrap();

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(BooleanArray::from(vec![Some(false), Some(true), None])),
            Arc::new(Int8Array::from(vec![Some(-5), Some(10), None])),
            Arc::new(Int64Array::from(vec![Some(100), Some(200), Some(300)])),
            Arc::new(UInt64Array::from(vec![Some(0), Some(u64::MAX), None])),
            Arc::new(Date32Array::from(vec![Some(10), Some(20), Some(30)])),
            Arc::new(TimestampMicrosecondArray::from(vec![
                Some(1_000),
                Some(2_000),
                Some(3_000),
            ])),
            Arc::new(DurationMillisecondArray::from(vec![
                Some(5),
                Some(15),
                Some(25),
            ])),
            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    vec![Some(b"abc".as_slice()), Some(b"xyz".as_slice()), None].into_iter(),
                    3,
                )
                .unwrap(),
            ),
            Arc::new(IntervalYearMonthArray::from(vec![Some(1), Some(12), None])),
            Arc::new(IntervalDayTimeArray::from(vec![
                Some(IntervalDayTime::new(1, 500)),
                Some(IntervalDayTime::new(2, 100)),
                None,
            ])),
            Arc::new(NullArray::new(3)),
            Arc::new(list_arr),
        ],
    )
    .unwrap();

    let file = write_parquet_rgs(std::slice::from_ref(&batch));
    let meta = open_meta(&file);

    // Filter UInt64 == u64::MAX via Int128 scalar -> row 1.
    let res = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("u64".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int128(i128::from(u64::MAX))),
            null_allowed: false,
        }),
    )
    .unwrap();
    assert_eq!(res.total_rows(), 1);
    let expected = batch.slice(1, 1);
    assert_batches_eq_exact(&res.batches, &[expected], "u64::MAX row");

    // Null column: IsNull selects all 3 rows; Eq with null_allowed=false selects 0.
    assert_eq!(
        eval_predicate_on_array(
            batch.column(10).as_ref(),
            None,
            &ColumnPredicate::IsNull,
            false
        )
        .unwrap(),
        vec![true, true, true]
    );
    assert_eq!(
        eval_predicate_on_array(
            batch.column(10).as_ref(),
            None,
            &ColumnPredicate::Eq(ScalarValue::Int32(0)),
            false
        )
        .unwrap(),
        vec![false, false, false]
    );

    // assert_arrays_eq_exact catches -0.0 vs +0.0 mismatch.
    let neg_zero: ArrayRef = Arc::new(Float64Array::from(vec![-0.0_f64]));
    let pos_zero: ArrayRef = Arc::new(Float64Array::from(vec![0.0_f64]));
    assert!(
        std::panic::catch_unwind(AssertUnwindSafe(|| {
            assert_arrays_eq_exact(&neg_zero, &pos_zero, "sign bit");
        }))
        .is_err()
    );

    // End-to-end gather through evaluate_file on Utf8View, BinaryView, Dictionary, and Map.
    let view_schema = schema_of(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("sv", DataType::Utf8View, true),
        Field::new("bv", DataType::BinaryView, true),
        Field::new(
            "dict",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ),
    ]);
    let dict_vals = Arc::new(StringArray::from(vec!["cat", "dog"]));
    let dict_keys = Int32Array::from(vec![Some(0), None, Some(1)]);
    let view_batch = RecordBatch::try_new(
        view_schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2])),
            Arc::new(StringViewArray::from(vec![
                Some("short"),
                Some("longer_than_twelve_bytes_string"),
                None,
            ])),
            Arc::new(BinaryViewArray::from(vec![
                Some(b"short".as_slice()),
                Some(b"longer_than_twelve_bytes_binary".as_slice()),
                None,
            ])),
            Arc::new(DictionaryArray::try_new(dict_keys, dict_vals).unwrap()),
        ],
    )
    .unwrap();
    let view_file = write_parquet_rgs(&[view_batch]);
    let view_meta = open_meta(&view_file);
    let res_views = evaluate_file(
        &view_file,
        &view_meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Leaf(1),
            predicate: ColumnPredicate::StartsWith(Bytes::from_static(b"longer_")),
            null_allowed: false,
        }),
    )
    .unwrap();
    assert_eq!(collect_i32(&res_views.batches, 0), vec![Some(1)]);
}

#[test]
fn contains_and_like_match_reference_across_string_binary_dict_and_fixed() {
    let schema = schema_of(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("sv", DataType::Utf8View, true),
        Field::new("bv", DataType::BinaryView, true),
        Field::new("fx", DataType::FixedSizeBinary(6), true),
        Field::new(
            "dict",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ),
    ]);

    let strings: Vec<Option<&str>> = vec![
        Some(""),
        Some("google"),
        Some("https://www.google.com/search?q=1"),
        Some("Привет Google headline"),
        Some("a%b_c\\tail"),
        Some("aébc漢"),
        Some("line1\nline2_google"),
        Some("foo123bar"),
        Some("foo123baz"),
        None,
    ];
    let binaries: Vec<Option<&[u8]>> = vec![
        Some(b""),
        Some(b"google"),
        Some(b"xx\xffyy"),
        Some("aéb".as_bytes()),
        Some(b"a\xffb"),
        Some(b"prefix_google_suffix"),
        Some(b"012345"),
        Some(b"foo%bar"),
        Some(b"a_b"),
        None,
    ];
    let fixed: Vec<Option<[u8; 6]>> = vec![
        Some(*b"google"),
        Some(*b"Google"),
        Some(*b"a_bcde"),
        Some(*b"123456"),
        Some(*b"go_gle"),
        Some(*b"xxgogl"),
        Some(*b"abc\xffde"),
        Some(*b"foobar"),
        Some(*b"bazqux"),
        None,
    ];
    let dict_vals = Arc::new(StringArray::from(vec![
        Some("https://google.com"),
        Some("https://example.org"),
        Some("Привет Google"),
        Some("a%b_c"),
    ]));
    let dict_keys = Int32Array::from(vec![
        Some(0),
        Some(1),
        Some(2),
        Some(3),
        None,
        Some(0),
        Some(2),
        Some(1),
        Some(3),
        Some(0),
    ]);

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from((0..10).collect::<Vec<i32>>())),
            Arc::new(StringViewArray::from(strings)),
            Arc::new(BinaryViewArray::from(binaries)),
            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(fixed.into_iter(), 6).unwrap(),
            ),
            Arc::new(DictionaryArray::try_new(dict_keys, dict_vals).unwrap()),
        ],
    )
    .unwrap();

    for dict_enabled in [false, true] {
        let mut out = Vec::new();
        let props = WriterProperties::builder()
            .set_dictionary_enabled(dict_enabled)
            .build();
        let mut writer = ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let file = Bytes::from(out);

        let preds: Vec<(&str, ColumnPredicate)> = vec![
            (
                "sv",
                ColumnPredicate::Contains(Bytes::from_static(b"google")),
            ),
            (
                "sv",
                ColumnPredicate::NotContains(Bytes::from_static(b"google")),
            ),
            ("sv", ColumnPredicate::Contains(Bytes::new())),
            ("sv", ColumnPredicate::NotContains(Bytes::new())),
            (
                "sv",
                ColumnPredicate::Like {
                    pattern: Bytes::from_static(b"%google%"),
                    escape: Some(b'\\'),
                    negated: false,
                },
            ),
            (
                "sv",
                ColumnPredicate::Like {
                    pattern: Bytes::from_static(b"%Google%"),
                    escape: Some(b'\\'),
                    negated: true,
                },
            ),
            (
                "sv",
                ColumnPredicate::Like {
                    pattern: Bytes::from_static(b"a_b%c_"),
                    escape: Some(b'\\'),
                    negated: false,
                },
            ),
            (
                "sv",
                ColumnPredicate::Like {
                    pattern: Bytes::from_static(b"a\\%b\\_c\\\\tail"),
                    escape: Some(b'\\'),
                    negated: false,
                },
            ),
            (
                "sv",
                ColumnPredicate::Like {
                    pattern: Bytes::from_static(b"foo%bar"),
                    escape: Some(b'\\'),
                    negated: false,
                },
            ),
            (
                "sv",
                ColumnPredicate::Like {
                    pattern: Bytes::from_static(b"foo%bar"),
                    escape: Some(b'\\'),
                    negated: true,
                },
            ),
            (
                "sv",
                ColumnPredicate::Like {
                    pattern: Bytes::from_static(b"https://%"),
                    escape: Some(b'\\'),
                    negated: true,
                },
            ),
            (
                "bv",
                ColumnPredicate::Like {
                    pattern: Bytes::from_static(b"a_b"),
                    escape: None,
                    negated: false,
                },
            ),
            (
                "bv",
                ColumnPredicate::Like {
                    pattern: Bytes::from_static(b"%\xff%"),
                    escape: None,
                    negated: false,
                },
            ),
            (
                "fx",
                ColumnPredicate::Like {
                    pattern: Bytes::from_static(b"go_gle"),
                    escape: None,
                    negated: false,
                },
            ),
            (
                "fx",
                ColumnPredicate::Contains(Bytes::from_static(b"too_long_needle")),
            ),
            (
                "dict",
                ColumnPredicate::Like {
                    pattern: Bytes::from_static(b"%Google%"),
                    escape: Some(b'\\'),
                    negated: false,
                },
            ),
            (
                "dict",
                ColumnPredicate::Like {
                    pattern: Bytes::from_static(b"a\\%b\\_c"),
                    escape: Some(b'\\'),
                    negated: false,
                },
            ),
        ];

        for (col, pred) in preds {
            for null_allowed in [false, true] {
                let filter = Filter::Column {
                    target: ColumnTarget::Name(col.into()),
                    predicate: pred.clone(),
                    null_allowed,
                };
                let meta = open_meta(&file);
                let expected = evaluate_file(
                    &file,
                    &meta,
                    &ReferenceQuery::new().with_filter(filter.clone()),
                )
                .unwrap();
                let got: Vec<RecordBatch> = FileDecoderBuilder::new(meta)
                    .with_filter(filter)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .build_reader(file.clone())
                    .unwrap()
                    .collect::<Result<Vec<_>>>()
                    .unwrap();
                assert_batches_eq_exact(
                    &got,
                    &expected.batches,
                    &format!("dict={dict_enabled} col={col} pred={pred:?} null={null_allowed}"),
                );
            }
        }
    }
}
