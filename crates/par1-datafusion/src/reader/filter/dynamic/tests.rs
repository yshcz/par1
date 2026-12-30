use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use arrow_schema::{DataType, Field, Schema};
use datafusion_common::ScalarValue as DfScalarValue;
use datafusion_expr::Operator;
use datafusion_physical_expr::expressions::{
    BinaryExpr, Column, DynamicFilterPhysicalExpr, InListExpr, IsNullExpr, Literal, col, lit,
};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use par1_arrow::reader::ScalarValue as PredicateLiteral;
use par1_arrow::reader::{DynamicPredicateSource, ValuePredicate};

use super::compile::{DynamicPredicateCompiler, MAX_DYNAMIC_IN_LIST_LEN};
use super::{ColumnOutcome, DfDynamicFilterBridge, SnapshotCache};

#[test]
fn bridge_snapshots_are_atomic_monotonic_and_keep_nulls_first() {
    let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
    let col_a = col("a", &schema).unwrap();
    let dyn_expr = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::clone(&col_a)],
        lit(true),
    ));

    let bridge = DfDynamicFilterBridge::new(Arc::clone(&dyn_expr), Arc::clone(&schema.fields()[0]));
    assert_eq!(bridge.generation(), 1);

    // Initial generation 1: lit(true) -> pass-all.
    let snap1 = bridge.snapshot();
    assert_eq!(snap1.generation, 1);
    assert!(snap1.predicate.is_none());

    // Update to TopK NULLS FIRST predicate: `a < 42 OR a IS NULL`.
    let lt_42: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&col_a),
        Operator::Lt,
        lit(42i32),
    ));

    let is_null: Arc<dyn PhysicalExpr> = Arc::new(IsNullExpr::new(Arc::clone(&col_a)));
    dyn_expr
        .update(Arc::new(BinaryExpr::new(lt_42, Operator::Or, is_null)))
        .unwrap();
    let snap2 = bridge.snapshot();
    assert_eq!(snap2.generation, 2);
    assert!(snap2.null_allowed);
    assert_eq!(
        snap2.predicate,
        Some(ValuePredicate::Range {
            lower: None,
            upper: Some((PredicateLiteral::Int32(42), false)),
        })
    );

    // Concurrent tightening never regresses generation or mismatches pred.
    let stop = Arc::new(AtomicBool::new(false));
    let bridge = Arc::new(bridge);
    let reader_bridge = Arc::clone(&bridge);
    let reader_stop = Arc::clone(&stop);
    let reader = thread::spawn(move || {
        let mut prev_gen = 0u64;
        while !reader_stop.load(Ordering::Relaxed) {
            let s = reader_bridge.snapshot();
            assert!(s.generation >= prev_gen, "generation regressed");
            prev_gen = s.generation;
            if s.generation >= 2 {
                let threshold = 44 - i32::try_from(s.generation).unwrap();
                assert_eq!(
                    s.predicate,
                    Some(ValuePredicate::Range {
                        lower: None,
                        upper: Some((PredicateLiteral::Int32(threshold), false)),
                    })
                );
            }
        }
    });

    for threshold in (1..42).rev() {
        let expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::clone(&col_a),
            Operator::Lt,
            lit(threshold),
        ));

        dyn_expr.update(expr).unwrap();
    }
    stop.store(true, Ordering::Relaxed);
    reader.join().unwrap();

    let final_snap = bridge.snapshot();
    assert_eq!(final_snap.generation, dyn_expr.snapshot_generation());
    assert!(!final_snap.null_allowed);
    assert_eq!(
        final_snap.predicate,
        Some(ValuePredicate::Range {
            lower: None,
            upper: Some((PredicateLiteral::Int32(1), false)),
        })
    );

    // An unlowerable update after a tightened snapshot must retain the
    // previous tightened bound instead of widening back to `None`.
    let unlowerable: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(BinaryExpr::new(
            Arc::clone(&col_a),
            Operator::Plus,
            lit(1i32),
        )),
        Operator::Lt,
        lit(1i32),
    ));

    dyn_expr.update(unlowerable).unwrap();
    assert_eq!(
        bridge.snapshot(),
        final_snap,
        "unlowerable update must retain prior tightened snapshot"
    );
}

#[test]
fn dynamic_filter_snapshot_lowering_handles_topk_nulls_first_and_composite() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Int64, true),
    ]));

    let compiler = DynamicPredicateCompiler::new(Arc::clone(&schema.fields()[0]));

    // Single-key TopK NULLS FIRST: `a IS NULL OR a < 100`.
    let nulls_first: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(IsNullExpr::new(Arc::new(Column::new("a", 0)))),
        Operator::Or,
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("a", 0)),
            Operator::Lt,
            Arc::new(Literal::new(DfScalarValue::Int64(Some(100)))),
        )),
    ));

    assert_eq!(
        compiler.compile(&nulls_first),
        Some(ColumnOutcome::Pred {
            null_allowed: true,
            predicate: ValuePredicate::Range {
                lower: None,
                upper: Some((PredicateLiteral::Int64(100), false)),
            }
        })
    );

    // Multi-key TopK: `(a < 50) OR (a = 50 AND b < 10)` -> leading bound `a <= 50`.
    let composite_topk: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("a", 0)),
            Operator::Lt,
            Arc::new(Literal::new(DfScalarValue::Int64(Some(50)))),
        )),
        Operator::Or,
        Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("a", 0)),
                Operator::Eq,
                Arc::new(Literal::new(DfScalarValue::Int64(Some(50)))),
            )),
            Operator::And,
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("b", 1)),
                Operator::Lt,
                Arc::new(Literal::new(DfScalarValue::Int64(Some(10)))),
            )),
        )),
    ));

    assert_eq!(
        compiler.compile(&composite_topk),
        Some(ColumnOutcome::Pred {
            null_allowed: false,
            predicate: ValuePredicate::Range {
                lower: None,
                upper: Some((PredicateLiteral::Int64(50), true)),
            }
        })
    );

    // Oversized HashJoin IN list (> MAX_DYNAMIC_IN_LIST_LEN) compresses to `[min, max]`.
    let big_list: Vec<Arc<dyn PhysicalExpr>> = (10_i64..=(10 + MAX_DYNAMIC_IN_LIST_LEN as i64 + 5))
        .map(|v| Arc::new(Literal::new(DfScalarValue::Int64(Some(v)))) as Arc<dyn PhysicalExpr>)
        .collect();

    let big_in: Arc<dyn PhysicalExpr> = Arc::new(
        InListExpr::try_new(Arc::new(Column::new("a", 0)), big_list, false, &schema).unwrap(),
    );

    assert_eq!(
        compiler.compile(&big_in),
        Some(ColumnOutcome::Pred {
            null_allowed: false,
            predicate: ValuePredicate::Range {
                lower: Some((PredicateLiteral::Int64(10), true)),
                upper: Some((
                    PredicateLiteral::Int64(10 + MAX_DYNAMIC_IN_LIST_LEN as i64 + 5),
                    true
                )),
            }
        })
    );
}
#[test]
fn late_and_unsupported_updates_preserve_the_last_published_bound() {
    let mut cache = SnapshotCache::default();
    cache.publish(
        2,
        Some(ColumnOutcome::pred(ValuePredicate::Eq(
            PredicateLiteral::Int32(7),
        ))),
    );
    let published = cache.emitted.clone();

    cache.publish(4, None);
    cache.publish(3, Some(ColumnOutcome::AlwaysFalse));
    assert_eq!(cache.last_seen, Some(4));
    assert_eq!(cache.emitted, published);

    cache.publish(5, Some(ColumnOutcome::AlwaysTrue));
    assert_eq!(cache.emitted, published);
    cache.publish(6, Some(ColumnOutcome::AlwaysFalse));
    assert_eq!(
        cache.emitted.predicate,
        Some(ValuePredicate::In(Arc::from([])))
    );
    assert_eq!(cache.emitted.generation, 6);
}

#[test]
fn topk_thresholds_follow_datafusion_comparisons() {
    let field = Arc::new(Field::new("a", DataType::Float64, false));
    let compiler = DynamicPredicateCompiler::new(field);
    let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 0));

    // BinaryExpr treats both signs of zero as equal even though sorting
    // distinguishes them. The inclusive bound must retain both rows.
    let threshold = |left: f64, right: f64| -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                Arc::clone(&column),
                Operator::Lt,
                lit(left),
            )),
            Operator::Or,
            Arc::new(BinaryExpr::new(
                Arc::clone(&column),
                Operator::Eq,
                lit(right),
            )),
        ))
    };
    let expr = threshold(-0.0, 0.0);

    assert_eq!(
        compiler.compile(&expr),
        Some(ColumnOutcome::pred(ValuePredicate::Range {
            lower: None,
            upper: Some((PredicateLiteral::Float64(0.0), true)),
        }))
    );

    let batch = arrow_array::RecordBatch::try_from_iter([(
        "a",
        Arc::new(arrow_array::Float64Array::from(vec![-1., -0., 0., 1.])) as arrow_array::ArrayRef,
    )])
    .unwrap();
    let bound = BinaryExpr::new(Arc::new(Column::new("a", 0)), Operator::LtEq, lit(0.0_f64));
    let evaluate = |expr: &dyn PhysicalExpr| {
        expr.evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap()
    };
    assert_eq!(
        evaluate(expr.as_ref()).to_data(),
        evaluate(&bound).to_data()
    );

    let nan = f64::NAN;
    assert!(compiler.compile(&threshold(nan, nan)).is_some());
    for other in [-nan, f64::from_bits(nan.to_bits() + 1)] {
        assert_eq!(compiler.compile(&threshold(nan, other)), None);
    }
}
