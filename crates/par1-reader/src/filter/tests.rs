use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use par1_format::schema::{SchemaDescriptor, SchemaType};
use par1_format::types::{
    ConvertedType, GeometryType, IntType, LogicalType, PhysicalType, Repetition,
};
use par1_ir::bitmap::BitBuilder;
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::column::{DictKeys, Int256, Scalar, SharedDict};
use par1_ir::offset::Offsets;
use par1_ir::schema::read::{
    Int96Timestamp, ReadSchemaOptions, SchemaMapping, parquet_to_requested, parquet_to_schema,
};
use par1_ir::schema::{DictKey, FieldMatching, IrField, IrSchema, IrType, TimeUnit};
use par1_ir::values::Utf8Values;
use par1_ir::{BitBuf, IrBatch, IrColumn, Validity};

use super::bind::target::{
    compile_pred, compile_pred_with_semantics, find_struct_leaf, resolve_target,
};
use super::compile::{CompiledFilter, ScanFilterPlan};
use super::eval::materialized::{filter_column, run_batch_filter, run_column_filter, struct_leaf};
use super::predicate::{
    BytesPredicate, Comparison, CompileContext, F16, FloatOrder, FloatPredicate, MS_PER_DAY_I64,
    OrdPredicate, PhysicalPredicateKind, PruningCapabilities, TypedPredicate,
};
use super::*;
use crate::settings::Columns;

fn make_schema(fields: Vec<SchemaType>) -> (SchemaDescriptor, SchemaMapping) {
    let root = SchemaType::group_builder("schema")
        .with_fields(fields)
        .build()
        .unwrap();
    let descr = SchemaDescriptor::new(root);
    let mapping = parquet_to_schema(&descr, None, &ReadSchemaOptions::default(), None).unwrap();
    (descr, mapping)
}

fn requested_mapping(descr: &SchemaDescriptor, schema: &IrSchema) -> SchemaMapping {
    parquet_to_requested(descr, schema, FieldMatching::Name).unwrap()
}

fn prim(
    name: &str,
    rep: Repetition,
    phys: PhysicalType,
    logical: Option<LogicalType>,
    converted: Option<ConvertedType>,
    len: Option<i32>,
    field_id: Option<i32>,
) -> SchemaType {
    let mut b = SchemaType::primitive_builder(name, phys).with_repetition(rep);
    if let Some(l) = logical {
        b = b.with_logical_type(l);
    }
    if let Some(c) = converted {
        b = b.with_converted_type(c);
    }
    if let Some(l) = len {
        b = b.with_length(l);
    }
    if let Some(id) = field_id {
        b = b.with_id(id);
    }
    SchemaType::Primitive(Arc::new(b.build().unwrap()))
}

fn bits(values: impl IntoIterator<Item = bool>) -> BitBuf {
    let mut bits = BitBuilder::new(0);
    for value in values {
        bits.append(value);
    }
    bits.finish_bit_buf()
}

fn bools(buf: &BitBuf) -> Vec<bool> {
    let mask = buf.mask();
    (0..mask.len()).map(|i| mask.is_valid(i)).collect()
}

fn lanes<T: Scalar + Default>(values: &[Option<T>], data_type: IrType) -> IrColumn {
    let validity = Validity::from_bit_buf(bits(values.iter().map(Option::is_some)));
    let slots = IrBuf::from_vec(values.iter().map(|v| v.unwrap_or_default()).collect());
    IrColumn::from_typed(&data_type, slots, 0, values.len(), validity).unwrap()
}

fn strings(values: &[Option<&str>]) -> IrColumn {
    let mut offsets = vec![0i32];
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(value.unwrap_or_default().as_bytes());
        offsets.push(i32::try_from(bytes.len()).unwrap());
    }
    let validity = Validity::from_bit_buf(bits(values.iter().map(Option::is_some)));
    let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, values.len()).unwrap();
    let leaf = Utf8Values::try_new(offsets, RawBuf::from_vec(bytes)).unwrap();
    IrColumn::from_utf8(leaf, validity).unwrap()
}

fn eval_dynamic_snapshot(
    column: &IrColumn,
    filter: &CompiledFilter,
    snapshot: &PredicateSnapshot,
) -> Result<BitBuf> {
    let Some(snapshot) = filter.compile_dynamic_snapshot(snapshot)? else {
        return Ok(bits(std::iter::repeat_n(true, column.len())));
    };
    filter_column(column, None, &snapshot)
}

#[test]
fn uint8_out_of_domain_folding_and_null_conjunction() {
    let (descr, mapping) = make_schema(vec![prim(
        "u",
        Repetition::OPTIONAL,
        PhysicalType::INT32,
        Some(LogicalType::Integer(IntType {
            bit_width: 8,
            is_signed: false,
        })),
        None,
        None,
        None,
    )]);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };

    // UInt8 Eq(-1), null_allowed = true -> folds to IsNull (NOT AlwaysFalse!).
    let target = resolve_target(&ctx, &ColumnSelector::Name("u".into())).unwrap();
    let compiled_true = compile_pred(
        &target,
        descr.column(0),
        false,
        &ValuePredicate::Eq(ScalarValue::Int32(-1)),
        true,
    )
    .unwrap();
    assert_eq!(compiled_true.kind, PhysicalPredicateKind::IsNull);
    assert!(compiled_true.passes_null());

    // UInt8 Eq(-1), null_allowed = false -> AlwaysFalse.
    let compiled_false = compile_pred(
        &target,
        descr.column(0),
        false,
        &ValuePredicate::Eq(ScalarValue::Int32(-1)),
        false,
    )
    .unwrap();
    assert_eq!(compiled_false.kind, PhysicalPredicateKind::AlwaysFalse);
    assert!(!compiled_false.passes_null());

    // Evaluate both against [0, NULL, 255, NULL].
    let arr = lanes(&[Some(0u8), None, Some(255), None], IrType::UInt8);
    assert_eq!(
        bools(&filter_column(&arr, None, &compiled_true).unwrap()),
        vec![false, true, false, true]
    );
    assert_eq!(
        bools(&filter_column(&arr, None, &compiled_false).unwrap()),
        vec![false, false, false, false]
    );

    // IsNull AND Eq(7, null_allowed = true) -> intersects to IsNull (NOT statically_false!).
    let cfs = ScanFilterPlan::compile(
        &ctx,
        &[
            ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("u".into()),
                ValuePredicate::IsNull,
            )),
            ColumnPredicate::new(
                ColumnSelector::Name("u".into()),
                ValuePredicate::Eq(ScalarValue::Int32(7)),
            )
            .or_null()
            .into(),
        ],
        FilterOrder::Adaptive,
    )
    .unwrap();
    assert!(!cfs.is_statically_false());
    let merged = cfs.pruning_preds();
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].kind, PhysicalPredicateKind::IsNull);

    // IsNull AND Eq(7, null_allowed = false) -> statically_false!
    let cfs_contra = ScanFilterPlan::compile(
        &ctx,
        &[
            ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("u".into()),
                ValuePredicate::IsNull,
            )),
            ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("u".into()),
                ValuePredicate::Eq(ScalarValue::Int32(7)),
            )),
        ],
        FilterOrder::Adaptive,
    )
    .unwrap();
    assert!(cfs_contra.is_statically_false());

    // Wrapping narrow-int (INT32 -> UInt8) enables pruning guarded by the exact
    // target domain `(0, 255)` so conforming row groups/pages prune while
    // out-of-domain wrapping files fall back conservatively, and residual
    // evaluation remains exact.
    let eq_7 = compile_pred(
        &target,
        descr.column(0),
        false,
        &ValuePredicate::Eq(ScalarValue::Int32(7)),
        false,
    )
    .unwrap();
    assert_eq!(
        eq_7.caps,
        PruningCapabilities {
            stats_order: true,
            stats_eq: true,
            bloom: true,
            geo_bbox: false,
            domain_guard: Some((0, 255)),
        }
    );
    let arr2 = lanes(&[Some(0u8), Some(7), None], IrType::UInt8);
    assert_eq!(
        bools(&filter_column(&arr2, None, &eq_7).unwrap()),
        vec![false, true, false]
    );
}

#[test]
fn float_sql_semantics_f16_f32_f64() {
    let (descr, mapping) = make_schema(vec![
        prim(
            "f16",
            Repetition::OPTIONAL,
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            Some(LogicalType::Float16),
            None,
            Some(2),
            None,
        ),
        prim(
            "f32",
            Repetition::OPTIONAL,
            PhysicalType::FLOAT,
            None,
            None,
            None,
            None,
        ),
        prim(
            "f64",
            Repetition::OPTIONAL,
            PhysicalType::DOUBLE,
            None,
            None,
            None,
            None,
        ),
    ]);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };

    // f64: [-0.0, +0.0, NaN, 5.0, NULL]
    let t64 = resolve_target(&ctx, &ColumnSelector::Name("f64".into())).unwrap();
    let arr64 = lanes(
        &[Some(-0.0f64), Some(0.0), Some(f64::NAN), Some(5.0), None],
        IrType::Float64,
    );

    let eval64 = |pred: ValuePredicate, null_allowed: bool| {
        let c = compile_pred(&t64, descr.column(2), false, &pred, null_allowed).unwrap();
        bools(&filter_column(&arr64, None, &c).unwrap())
    };

    assert_eq!(
        eval64(ValuePredicate::Eq(ScalarValue::Float64(0.0)), false),
        vec![true, true, false, false, false]
    );
    assert_eq!(
        eval64(ValuePredicate::Eq(ScalarValue::Float64(f64::NAN)), false),
        vec![false, false, false, false, false]
    );
    assert_eq!(
        eval64(ValuePredicate::Eq(ScalarValue::Float64(f64::NAN)), true),
        vec![false, false, false, false, true]
    );
    assert_eq!(
        eval64(ValuePredicate::NotEq(ScalarValue::Float64(5.0)), false),
        vec![true, true, true, false, false]
    );
    assert_eq!(
        eval64(ValuePredicate::NotEq(ScalarValue::Float64(f64::NAN)), false),
        vec![true, true, true, true, false]
    );
    // Unbounded Range still rejects NaN!
    assert_eq!(
        eval64(
            ValuePredicate::Range {
                lower: None,
                upper: None,
            },
            false
        ),
        vec![true, true, false, true, false]
    );
    assert_eq!(
        eval64(
            ValuePredicate::In(Arc::from([
                ScalarValue::Float64(f64::NAN),
                ScalarValue::Float64(0.0),
            ])),
            false
        ),
        vec![true, true, false, false, false]
    );
    assert_eq!(
        eval64(
            ValuePredicate::NotIn(Arc::from([
                ScalarValue::Float64(f64::NAN),
                ScalarValue::Float64(0.0),
            ])),
            false
        ),
        vec![false, false, true, true, false]
    );
    assert_eq!(
        eval64(ValuePredicate::IsNull, false),
        vec![false, false, false, false, true]
    );
    assert_eq!(
        eval64(ValuePredicate::IsNotNull, false),
        vec![true, true, true, true, false]
    );

    // f32: non-representable f64 folds to the exact bound.
    let t32 = resolve_target(&ctx, &ColumnSelector::Name("f32".into())).unwrap();
    let f32_non_rep = compile_pred(
        &t32,
        descr.column(1),
        false,
        &ValuePredicate::Eq(ScalarValue::Float64(1.000_000_000_1)),
        true,
    )
    .unwrap();
    assert_eq!(f32_non_rep.kind, PhysicalPredicateKind::IsNull);

    // f16: non-representable f32 Eq folds to AlwaysFalse / IsNull.
    let t16 = resolve_target(&ctx, &ColumnSelector::Name("f16".into())).unwrap();
    let f16_non_rep = compile_pred(
        &t16,
        descr.column(0),
        false,
        &ValuePredicate::Eq(ScalarValue::Float32(1.0001_f32)),
        false,
    )
    .unwrap();
    assert_eq!(f16_non_rep.kind, PhysicalPredicateKind::AlwaysFalse);

    let f16_non_rep_null = compile_pred(
        &t16,
        descr.column(0),
        false,
        &ValuePredicate::Eq(ScalarValue::Float32(1.0001_f32)),
        true,
    )
    .unwrap();
    assert_eq!(f16_non_rep_null.kind, PhysicalPredicateKind::IsNull);

    // Exhaustive Float16 Range check against ALL 65,536 f16 bit patterns!
    let all_f16: Vec<F16> = (0u16..=u16::MAX).map(F16::from_bits).collect();
    let all_f16_arr = IrColumn::from_typed(
        &IrType::Float16,
        IrBuf::from_vec((0u16..=u16::MAX).collect()),
        0,
        65536,
        None,
    )
    .unwrap();

    type FloatRangeBound = (Option<(f64, bool)>, Option<(f64, bool)>);
    let probe_bounds: &[FloatRangeBound] = &[
        (Some((1.0001_f64, true)), Some((1.0001_f64, true))), // empty between adjacent f16s
        (Some((1.0001_f64, true)), Some((2.001_f64, false))),
        (Some((-1e-10_f64, true)), Some((1e-10_f64, true))), // only -0.0 and +0.0
        (Some((-0.0_f64, false)), Some((0.0_f64, true))),    // empty: > -0.0 && <= +0.0
        (Some((-0.0_f64, true)), Some((0.0_f64, true))),     // -0.0 and +0.0 -> Eq(0.0)
        (Some((65504.0_f64, false)), None),                  // only +inf
        (Some((100_000.0_f64, true)), None),                 // only +inf
        (None, Some((100_000.0_f64, true))),                 // all <= 65504.0 (not +inf, not NaN)
        (Some((f64::INFINITY, false)), None),                // empty (> +inf)
        (None, Some((f64::NEG_INFINITY, false))),            // empty (< -inf)
        (Some((f64::NEG_INFINITY, true)), Some((f64::INFINITY, true))), // all non-NaN
    ];

    for &(lo, hi) in probe_bounds {
        let pred = ValuePredicate::Range {
            lower: lo.map(|(v, inc)| (ScalarValue::Float64(v), inc)),
            upper: hi.map(|(v, inc)| (ScalarValue::Float64(v), inc)),
        };
        let compiled = compile_pred(&t16, descr.column(0), false, &pred, false).unwrap();
        let actual = filter_column(&all_f16_arr, None, &compiled).unwrap();
        for (i, &v) in all_f16.iter().enumerate() {
            let vf = v.to_f64();
            let expected = if vf.is_nan() {
                false
            } else {
                let lo_ok = match lo {
                    None => true,
                    Some((l, true)) => vf >= l,
                    Some((l, false)) => vf > l,
                };
                let hi_ok = match hi {
                    None => true,
                    Some((h, true)) => vf <= h,
                    Some((h, false)) => vf < h,
                };
                lo_ok && hi_ok
            };
            assert_eq!(
                actual.mask().is_valid(i),
                expected,
                "f16 bits=0x{:04x} (val={vf}) mismatch for range lo={lo:?}, hi={hi:?}, compiled={:?}",
                v.to_bits(),
                compiled.kind
            );
        }
    }
}

#[test]
fn utf8_replace_disables_order_pruning_and_evals_replaced_values() {
    let (descr, mapping) = make_schema(vec![prim(
        "s",
        Repetition::OPTIONAL,
        PhysicalType::BYTE_ARRAY,
        Some(LogicalType::String),
        None,
        None,
        None,
    )]);

    // Under Utf8Mode::Strict: Range and Eq have full capabilities.
    let strict_ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };
    let t_strict = resolve_target(&strict_ctx, &ColumnSelector::Name("s".into())).unwrap();
    let range_strict = compile_pred(
        &t_strict,
        descr.column(0),
        false,
        &ValuePredicate::Range {
            lower: None,
            upper: Some((
                ScalarValue::Bytes(Bytes::from_static("\u{10000}".as_bytes())),
                false,
            )),
        },
        false,
    )
    .unwrap();
    assert!(range_strict.caps.stats_order);

    // Under Utf8Mode::Replace: order pruning is DISABLED!
    let replace_ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: true,
        semantics: crate::settings::PredicateSemantics::new(),
    };
    let t_rep = resolve_target(&replace_ctx, &ColumnSelector::Name("s".into())).unwrap();
    let range_rep = compile_pred(
        &t_rep,
        descr.column(0),
        true,
        &ValuePredicate::Range {
            lower: None,
            upper: Some((
                ScalarValue::Bytes(Bytes::from_static("\u{10000}".as_bytes())),
                false,
            )),
        },
        false,
    )
    .unwrap();
    assert!(!range_rep.caps.stats_order);
    assert!(!range_rep.caps.bloom);

    // StartsWith under Replace: order pruning disabled.
    let sw_rep = compile_pred(
        &t_rep,
        descr.column(0),
        true,
        &ValuePredicate::StartsWith(Bytes::from_static(b"abc")),
        false,
    )
    .unwrap();
    assert!(!sw_rep.caps.stats_order);
    assert!(!sw_rep.caps.bloom);

    // Eq("\u{FFFD}") under Replace: ambiguous preimage -> disables stats_eq & bloom!
    let eq_fffd = compile_pred(
        &t_rep,
        descr.column(0),
        true,
        &ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(
            "\u{FFFD}".as_bytes(),
        ))),
        false,
    )
    .unwrap();
    assert!(!eq_fffd.caps.stats_order);
    assert!(!eq_fffd.caps.stats_eq);
    assert!(!eq_fffd.caps.bloom);

    // Eq("abc") under Replace: unique preimage -> stats_eq & bloom remain enabled,
    // while stats_order remains disabled.
    let eq_abc = compile_pred(
        &t_rep,
        descr.column(0),
        true,
        &ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"abc"))),
        false,
    )
    .unwrap();
    assert!(!eq_abc.caps.stats_order);
    assert!(eq_abc.caps.stats_eq);
    assert!(eq_abc.caps.bloom);

    // Residual eval on post-replacement strings: [U+10000, U+FFFD, U+80000] + x < U+10000
    // MUST match the middle U+FFFD row!
    let replaced = strings(&[Some("\u{10000}"), Some("\u{FFFD}"), Some("\u{80000}")]);
    assert_eq!(
        bools(&filter_column(&replaced, None, &range_rep).unwrap()),
        vec![false, true, false]
    );
}

#[test]
fn decimals_be_bytes_empty_zero_and_bloom_guard() {
    let ba_dec = SchemaType::Primitive(Arc::new(
        SchemaType::primitive_builder("d_ba", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_precision(30)
            .with_scale(2)
            .with_logical_type(LogicalType::Decimal(par1_format::types::DecimalType {
                scale: 2,
                precision: 30,
            }))
            .build()
            .unwrap(),
    ));
    let flba_dec = SchemaType::Primitive(Arc::new(
        SchemaType::primitive_builder("d_flba", PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_length(32)
            .with_precision(60)
            .with_scale(4)
            .with_logical_type(LogicalType::Decimal(par1_format::types::DecimalType {
                scale: 4,
                precision: 60,
            }))
            .build()
            .unwrap(),
    ));
    let i32_dec = SchemaType::Primitive(Arc::new(
        SchemaType::primitive_builder("d_i32", PhysicalType::INT32)
            .with_repetition(Repetition::OPTIONAL)
            .with_precision(7)
            .with_scale(2)
            .with_logical_type(LogicalType::Decimal(par1_format::types::DecimalType {
                scale: 2,
                precision: 7,
            }))
            .build()
            .unwrap(),
    ));
    let i64_dec = SchemaType::Primitive(Arc::new(
        SchemaType::primitive_builder("d_i64", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .with_precision(15)
            .with_scale(3)
            .with_logical_type(LogicalType::Decimal(par1_format::types::DecimalType {
                scale: 3,
                precision: 15,
            }))
            .build()
            .unwrap(),
    ));
    let descr = SchemaDescriptor::new(
        SchemaType::group_builder("schema")
            .with_fields(vec![ba_dec, flba_dec, i32_dec, i64_dec])
            .build()
            .unwrap(),
    );
    let req = IrSchema::new(vec![
        IrField::new("d_ba", IrType::Decimal128(30, 2), true),
        IrField::new("d_flba", IrType::Decimal256(60, 4), true),
        IrField::new("d_i32", IrType::Decimal32(7, 2), true),
        IrField::new("d_i64", IrType::Decimal64(15, 3), true),
    ]);
    let mapping = requested_mapping(&descr, &req);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };

    // Variable-length BYTE_ARRAY DECIMAL disables Bloom pruning!
    let t_ba = resolve_target(&ctx, &ColumnSelector::Name("d_ba".into())).unwrap();
    let eq_empty_zero = compile_pred(
        &t_ba,
        descr.column(0),
        false,
        &ValuePredicate::Eq(ScalarValue::Bytes(Bytes::new())),
        false,
    )
    .unwrap();
    assert_eq!(
        eq_empty_zero.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Decimal128(OrdPredicate::Eq(0)),
            null_allowed: false,
        }
    );
    assert!(!eq_empty_zero.caps.bloom);
    assert!(eq_empty_zero.caps.stats_eq);

    let d128_arr = lanes(
        &[Some(-128i128), Some(0), Some(128), None],
        IrType::Decimal128(30, 2),
    );
    assert_eq!(
        bools(&filter_column(&d128_arr, None, &eq_empty_zero).unwrap()),
        vec![false, true, false, false]
    );

    // Signed BE bytes: [0x80] == -128, [0x00, 0x80] == +128.
    let range_ba = compile_pred(
        &t_ba,
        descr.column(0),
        false,
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Bytes(Bytes::from_static(&[0x80])), true)),
            upper: Some((ScalarValue::Bytes(Bytes::from_static(&[0x00, 0x80])), false)),
        },
        false,
    )
    .unwrap();
    assert_eq!(
        bools(&filter_column(&d128_arr, None, &range_ba).unwrap()),
        vec![true, true, false, false]
    );

    // Decimal256 on FLBA: Bloom IS allowed; supports Int128 and 32-byte BE.
    let t_flba = resolve_target(&ctx, &ColumnSelector::Name("d_flba".into())).unwrap();
    let huge = Int256 {
        low: 0,
        high: 1 << 72,
    };
    let eq_256 = compile_pred(
        &t_flba,
        descr.column(1),
        false,
        &ValuePredicate::Eq(ScalarValue::Bytes(Bytes::copy_from_slice(
            &huge.to_be_bytes(),
        ))),
        false,
    )
    .unwrap();
    assert!(eq_256.caps.bloom);
    let d256_arr = lanes(
        &[Some(Int256::ZERO), Some(huge), None],
        IrType::Decimal256(60, 4),
    );
    assert_eq!(
        bools(&filter_column(&d256_arr, None, &eq_256).unwrap()),
        vec![false, true, false]
    );

    // Decimal32 / Decimal64 with Int128 & empty bytes.
    let t_32 = resolve_target(&ctx, &ColumnSelector::Name("d_i32".into())).unwrap();
    let c32 = compile_pred(
        &t_32,
        descr.column(2),
        false,
        &ValuePredicate::Eq(ScalarValue::Bytes(Bytes::new())),
        false,
    )
    .unwrap();
    let d32_arr = lanes(&[Some(-1i32), Some(0), Some(1)], IrType::Decimal32(7, 2));
    assert_eq!(
        bools(&filter_column(&d32_arr, None, &c32).unwrap()),
        vec![false, true, false]
    );

    let t_64 = resolve_target(&ctx, &ColumnSelector::Name("d_i64".into())).unwrap();
    let c64 = compile_pred(
        &t_64,
        descr.column(3),
        false,
        &ValuePredicate::Eq(ScalarValue::Int128(-1)),
        false,
    )
    .unwrap();
    let d64_arr = lanes(&[Some(-1i64), Some(0), Some(1)], IrType::Decimal64(15, 3));
    assert_eq!(
        bools(&filter_column(&d64_arr, None, &c64).unwrap()),
        vec![true, false, false]
    );
}

#[test]
fn date64_from_int32_days_and_int64_ms() {
    let descr = SchemaDescriptor::new(
        SchemaType::group_builder("schema")
            .with_fields(vec![
                prim(
                    "d_from_i32",
                    Repetition::OPTIONAL,
                    PhysicalType::INT32,
                    Some(LogicalType::Date),
                    None,
                    None,
                    None,
                ),
                prim(
                    "d_from_i64",
                    Repetition::OPTIONAL,
                    PhysicalType::INT64,
                    None,
                    None,
                    None,
                    None,
                ),
            ])
            .build()
            .unwrap(),
    );
    let req = IrSchema::new(vec![
        IrField::new("d_from_i32", IrType::Date64, true),
        IrField::new("d_from_i64", IrType::Date64, true),
    ]);
    let mapping = requested_mapping(&descr, &req);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };

    let t_days = resolve_target(&ctx, &ColumnSelector::Name("d_from_i32".into())).unwrap();
    // Days: -2, -1, 0, +1, +2, NULL
    let arr = lanes(
        &[
            Some(-2 * MS_PER_DAY_I64),
            Some(-MS_PER_DAY_I64),
            Some(0),
            Some(MS_PER_DAY_I64),
            Some(2 * MS_PER_DAY_I64),
            None,
        ],
        IrType::Date64,
    );

    // Non-multiple of MS_PER_DAY: Eq(-1) folds to AlwaysFalse (or IsNull when null_allowed=true).
    let eq_neg1 = compile_pred(
        &t_days,
        descr.column(0),
        false,
        &ValuePredicate::Eq(ScalarValue::Int64(-1)),
        true,
    )
    .unwrap();
    assert_eq!(eq_neg1.kind, PhysicalPredicateKind::IsNull);
    assert_eq!(
        bools(&filter_column(&arr, None, &eq_neg1).unwrap()),
        vec![false, false, false, false, false, true]
    );

    // Exact negative day: Eq(-MS_PER_DAY) -> Date64FromDays(Eq(-1)).
    let eq_day_neg1 = compile_pred(
        &t_days,
        descr.column(0),
        false,
        &ValuePredicate::Eq(ScalarValue::Int64(-MS_PER_DAY_I64)),
        false,
    )
    .unwrap();
    assert_eq!(
        eq_day_neg1.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Date64FromDays(OrdPredicate::Eq(-1)),
            null_allowed: false,
        }
    );
    assert_eq!(
        bools(&filter_column(&arr, None, &eq_day_neg1).unwrap()),
        vec![false, true, false, false, false, false]
    );

    // Negative & positive inclusive/exclusive Range checks:
    // Range [-MS_PER_DAY - 1, -1] => days [-1, -1] => Eq(-1)!
    let r1 = compile_pred(
        &t_days,
        descr.column(0),
        false,
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Int64(-MS_PER_DAY_I64 - 1), true)),
            upper: Some((ScalarValue::Int64(-1), true)),
        },
        false,
    )
    .unwrap();
    assert_eq!(
        r1.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Date64FromDays(OrdPredicate::Eq(-1)),
            null_allowed: false,
        }
    );
    assert_eq!(
        bools(&filter_column(&arr, None, &r1).unwrap()),
        vec![false, true, false, false, false, false]
    );

    // Range (-MS_PER_DAY, MS_PER_DAY) => days [0, 0] => Eq(0)!
    let r2 = compile_pred(
        &t_days,
        descr.column(0),
        false,
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Int64(-MS_PER_DAY_I64), false)),
            upper: Some((ScalarValue::Int64(MS_PER_DAY_I64), false)),
        },
        false,
    )
    .unwrap();
    assert_eq!(
        r2.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Date64FromDays(OrdPredicate::Eq(0)),
            null_allowed: false,
        }
    );
    assert_eq!(
        bools(&filter_column(&arr, None, &r2).unwrap()),
        vec![false, false, true, false, false, false]
    );

    // Range (1, MS_PER_DAY - 1) => empty (lo_day=1 > hi_day=0) => AlwaysFalse!
    let r3 = compile_pred(
        &t_days,
        descr.column(0),
        false,
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Int64(1), false)),
            upper: Some((ScalarValue::Int64(MS_PER_DAY_I64 - 1), false)),
        },
        false,
    )
    .unwrap();
    assert_eq!(r3.kind, PhysicalPredicateKind::AlwaysFalse);

    // Range [-MS_PER_DAY - 1, 1) => days [-1, 0]!
    let r4 = compile_pred(
        &t_days,
        descr.column(0),
        false,
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Int64(-MS_PER_DAY_I64 - 1), true)),
            upper: Some((ScalarValue::Int64(1), false)),
        },
        false,
    )
    .unwrap();
    assert_eq!(
        r4.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Date64FromDays(OrdPredicate::Range {
                lower: Some(-1),
                upper: Some(0),
            }),
            null_allowed: false,
        }
    );
    assert_eq!(
        bools(&filter_column(&arr, None, &r4).unwrap()),
        vec![false, true, true, false, false, false]
    );

    // INT64 -> Date64 identity: Eq(-1) stays Int64(Eq(-1)) and matches -1 ms directly!
    let t_i64 = resolve_target(&ctx, &ColumnSelector::Name("d_from_i64".into())).unwrap();
    let eq_i64 = compile_pred(
        &t_i64,
        descr.column(1),
        false,
        &ValuePredicate::Eq(ScalarValue::Int64(-1)),
        false,
    )
    .unwrap();
    assert_eq!(
        eq_i64.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Int64(OrdPredicate::Eq(-1)),
            null_allowed: false,
        }
    );
    let arr_ms = lanes(&[Some(-1i64), Some(0), None], IrType::Date64);
    assert_eq!(
        bools(&filter_column(&arr_ms, None, &eq_i64).unwrap()),
        vec![true, false, false]
    );
}

#[test]
fn lossy_undefined_and_boolean_pruning_capability_guards() {
    let descr = SchemaDescriptor::new(
        SchemaType::group_builder("schema")
            .with_fields(vec![
                prim(
                    "b",
                    Repetition::OPTIONAL,
                    PhysicalType::BOOLEAN,
                    None,
                    None,
                    None,
                    None,
                ),
                prim(
                    "ts96",
                    Repetition::OPTIONAL,
                    PhysicalType::INT96,
                    None,
                    None,
                    None,
                    None,
                ),
                prim(
                    "geo",
                    Repetition::OPTIONAL,
                    PhysicalType::BYTE_ARRAY,
                    Some(LogicalType::Geometry(GeometryType { crs: None })),
                    None,
                    None,
                    None,
                ),
            ])
            .build()
            .unwrap(),
    );
    let opts = ReadSchemaOptions {
        int96: Some(Int96Timestamp {
            unit: TimeUnit::Microsecond,
            timezone: None,
        }),
        ..ReadSchemaOptions::default()
    };
    let mapping = parquet_to_schema(&descr, None, &opts, None).unwrap();
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };

    // BOOLEAN: stats pruning allowed, Bloom pruning disabled.
    let t_b = resolve_target(&ctx, &ColumnSelector::Name("b".into())).unwrap();
    let c_b = compile_pred(
        &t_b,
        descr.column(0),
        false,
        &ValuePredicate::Eq(ScalarValue::Bool(true)),
        false,
    )
    .unwrap();
    assert!(c_b.caps.stats_order);
    assert!(c_b.caps.stats_eq);
    assert!(!c_b.caps.bloom);

    // INT96 (LossyTarget::Int96BelowUnit): all value pruning disabled.
    let t_96 = resolve_target(&ctx, &ColumnSelector::Name("ts96".into())).unwrap();
    assert!(t_96.lossy.is_some());
    let c_96 = compile_pred(
        &t_96,
        descr.column(1),
        false,
        &ValuePredicate::Eq(ScalarValue::Int64(100)),
        false,
    )
    .unwrap();
    assert_eq!(c_96.caps, PruningCapabilities::NONE);

    // GEOMETRY (SortOrder::UNDEFINED): all value pruning disabled.
    let t_geo = resolve_target(&ctx, &ColumnSelector::Name("geo".into())).unwrap();
    let c_geo = compile_pred(
        &t_geo,
        descr.column(2),
        false,
        &ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"\x01\x02"))),
        false,
    )
    .unwrap();
    assert_eq!(c_geo.caps, PruningCapabilities::NONE);
}

#[test]
fn struct_ancestor_null_synthesis_and_non_flat_detection() {
    // optional group s { required int32 x; } -> x has max_def_level == 1, max_rep_level == 0!
    let s_group = SchemaType::Group(
        SchemaType::group_builder("s")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![prim(
                "x",
                Repetition::REQUIRED,
                PhysicalType::INT32,
                None,
                None,
                None,
                Some(42),
            )])
            .build()
            .unwrap(),
    );
    let (descr, mapping) = make_schema(vec![s_group]);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };

    assert_eq!(descr.column(0).max_def_level(), 1);
    assert_eq!(descr.column(0).max_rep_level(), 0);

    // Must detect struct lineage even though max_def <= 1!
    let t = resolve_target(&ctx, &ColumnSelector::Path(vec!["s".into(), "x".into()])).unwrap();
    let mut struct_path = Vec::new();
    assert!(find_struct_leaf(&mapping.fields()[0], t.leaf, &mut struct_path).is_some());
    assert_eq!(struct_path, vec![0]);
    // FieldId resolution also finds the same leaf.
    assert_eq!(
        resolve_target(&ctx, &ColumnSelector::FieldId(42)).unwrap(),
        t
    );

    // Row 1 is null in the parent, even though its child holds a zero.
    let s = IrColumn::from_struct(
        vec![lanes(&[Some(0i32), Some(0), Some(5)], IrType::Int32)],
        0,
        3,
        Validity::from_bit_buf(bits([true, false, true])),
    )
    .unwrap();
    let leaf = struct_leaf(&s, &struct_path).unwrap();
    assert!(leaf.ancestor_mask().is_some());

    // s.x == 0 (null_allowed = false) -> row 1 (s = NULL, slot 0) is FALSE!
    let eq0 = compile_pred(
        &t,
        descr.column(0),
        false,
        &ValuePredicate::Eq(ScalarValue::Int32(0)),
        false,
    )
    .unwrap();
    assert_eq!(bools(&leaf.filter(&eq0).unwrap()), vec![true, false, false]);

    // s.x IS NULL -> row 1 is TRUE!
    let is_null = compile_pred(&t, descr.column(0), false, &ValuePredicate::IsNull, false).unwrap();
    assert_eq!(
        bools(&leaf.filter(&is_null).unwrap()),
        vec![false, true, false]
    );

    // The child's original storage is unchanged.
    assert!(leaf.column().validity().is_none());
    let values = leaf
        .column()
        .as_scalar_slice::<i32>()
        .expect("expected INT32");
    assert_eq!(values[1], 0);
}

#[test]
fn repeated_leaf_and_invalid_targets_rejected() {
    let elem = prim(
        "element",
        Repetition::OPTIONAL,
        PhysicalType::INT32,
        None,
        None,
        None,
        None,
    );
    let list_inner = SchemaType::Group(
        SchemaType::group_builder("list")
            .with_repetition(Repetition::REPEATED)
            .with_fields(vec![elem])
            .build()
            .unwrap(),
    );
    let list_col = SchemaType::Group(
        SchemaType::group_builder("items")
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::List)
            .with_fields(vec![list_inner])
            .build()
            .unwrap(),
    );
    let (descr, mapping) = make_schema(vec![list_col]);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };

    assert!(descr.column(0).max_rep_level() > 0);
    let err = resolve_target(&ctx, &ColumnSelector::Leaf(0)).unwrap_err();
    assert!(
        matches!(err.kind(), par1_format::errors::ParquetErrorKind::InvalidInput(msg) if msg.contains("ScanFilter::Batch")),
        "expected InvalidInput mentioning ScanFilter::Batch, got {err:?}"
    );
    let err_name = resolve_target(&ctx, &ColumnSelector::Name("items".into())).unwrap_err();
    assert!(matches!(
        err_name.kind(),
        par1_format::errors::ParquetErrorKind::InvalidInput(_)
    ));
    let err_missing =
        resolve_target(&ctx, &ColumnSelector::Name("does_not_exist".into())).unwrap_err();
    assert!(matches!(
        err_missing.kind(),
        par1_format::errors::ParquetErrorKind::InvalidInput(_)
    ));

    // All three single-column filter variants reject repeated leaves via ScanFilterPlan::compile.
    for filter in [
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Leaf(0),
            ValuePredicate::IsNull,
        )),
        ScanFilter::Column {
            column: ColumnSelector::Leaf(0),
            filter: Arc::new(Mod2Eval {
                allow_null: false,
                wrong_len: false,
            }),
        },
        ScanFilter::dynamic(
            ColumnSelector::Leaf(0),
            Arc::new(StubDynamic {
                gen_num: AtomicU64::new(0),
                pred: None,
            }),
        ),
    ] {
        let err = ScanFilterPlan::compile(&ctx, &[filter], FilterOrder::Adaptive).unwrap_err();
        assert!(matches!(
            err.kind(),
            par1_format::errors::ParquetErrorKind::InvalidInput(_)
        ));
    }

    // Type mismatch (ScalarValue::Bytes or StartsWith on Int32) fails with InvalidInput.
    let (i32_descr, i32_mapping) = make_schema(vec![prim(
        "n",
        Repetition::OPTIONAL,
        PhysicalType::INT32,
        None,
        None,
        None,
        None,
    )]);
    let i32_ctx = CompileContext {
        parquet_schema: &i32_descr,
        mapping: &i32_mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };
    for bad_pred in [
        ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"hi"))),
        ValuePredicate::StartsWith(Bytes::from_static(b"hi")),
    ] {
        let err = ScanFilterPlan::compile(
            &i32_ctx,
            &[ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("n".into()),
                bad_pred,
            ))],
            FilterOrder::Adaptive,
        )
        .unwrap_err();
        assert!(matches!(
            err.kind(),
            par1_format::errors::ParquetErrorKind::InvalidInput(_)
        ));
    }
}

struct Mod2Eval {
    allow_null: bool,
    wrong_len: bool,
}

fn int32_pass(column: &IrColumn, passes: impl Fn(i32) -> bool) -> Result<BitBuf> {
    let values = column.as_scalar_slice::<i32>().expect("expected INT32");
    let validity = column.mask();
    Ok(bits((0..column.len()).map(|i| {
        validity.is_none_or(|mask| mask.is_valid(i)) && passes(values[i])
    })))
}

impl ColumnFilter for Mod2Eval {
    fn filter(&self, values: &IrColumn, data_type: &IrType) -> Result<BitBuf> {
        assert_eq!(*data_type, IrType::Int32);
        if self.wrong_len {
            return Ok(bits([true]));
        }
        int32_pass(values, |value| value != 99 && value % 2 == 0)
    }

    fn passes_null(&self) -> bool {
        self.allow_null
    }
}

struct StubDynamic {
    gen_num: AtomicU64,
    pred: Option<ValuePredicate>,
}

impl DynamicPredicateSource for StubDynamic {
    fn snapshot(&self) -> PredicateSnapshot {
        PredicateSnapshot::new(self.gen_num.load(Ordering::Relaxed), self.pred.clone())
    }
}

#[test]
fn dictionary_evaluators_dynamic_and_fixed_order_preserved() {
    let descr = SchemaDescriptor::new(
        SchemaType::group_builder("schema")
            .with_fields(vec![
                prim(
                    "x",
                    Repetition::OPTIONAL,
                    PhysicalType::INT32,
                    None,
                    None,
                    None,
                    None,
                ),
                prim(
                    "s",
                    Repetition::OPTIONAL,
                    PhysicalType::BYTE_ARRAY,
                    Some(LogicalType::String),
                    None,
                    None,
                    None,
                ),
            ])
            .build()
            .unwrap(),
    );
    let req = IrSchema::new(vec![
        IrField::new("x", IrType::Int32, true),
        IrField::new(
            "s",
            IrType::Dict {
                key: DictKey::I32,
                value: Box::new(IrType::Utf8),
                ordered: false,
            },
            true,
        ),
    ]);
    let mapping = requested_mapping(&descr, &req);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };

    // A null key, a null dictionary value, and a null ancestor.
    let t_s = resolve_target(&ctx, &ColumnSelector::Name("s".into())).unwrap();
    let pred_sw = compile_pred(
        &t_s,
        descr.column(1),
        false,
        &ValuePredicate::StartsWith(Bytes::from_static(b"al")),
        false,
    )
    .unwrap();
    let dict_vals = SharedDict::new(strings(&[Some("alpha"), Some("beta"), None]));
    let dict_arr = IrColumn::try_new_dict(
        DictKeys::I32(IrBuf::from_vec(vec![0, 1, 2, 0, 0])),
        dict_vals,
        0,
        5,
        Validity::from_bit_buf(bits([true, true, true, false, true])),
    )
    .unwrap();
    let ancestor = bits([true, true, true, true, false]);
    assert_eq!(
        bools(&filter_column(&dict_arr, Some(ancestor.mask()), &pred_sw).unwrap()),
        vec![true, false, false, false, false]
    );
    let pred_is_null =
        compile_pred(&t_s, descr.column(1), false, &ValuePredicate::IsNull, false).unwrap();
    assert_eq!(
        bools(&filter_column(&dict_arr, Some(ancestor.mask()), &pred_is_null).unwrap()),
        vec![false, false, true, true, true]
    );

    // The core overrides callback pass bits at logical nulls and checks length.
    let x = lanes(&[Some(2i32), Some(99), None, Some(4)], IrType::Int32);
    let ancestor_x = bits([true, true, true, false]);
    for (allow_null, expected) in [
        (false, [true, false, false, false]),
        (true, [true, false, true, true]),
    ] {
        let evaluator = Mod2Eval {
            allow_null,
            wrong_len: false,
        };
        let pass =
            run_column_filter(&x, &IrType::Int32, Some(ancestor_x.mask()), &evaluator).unwrap();
        assert_eq!(bools(&pass), expected);
    }
    assert!(matches!(
        (run_column_filter(
            &x,
            &IrType::Int32,
            None,
            &Mod2Eval {
                allow_null: false,
                wrong_len: true
            }
        ))
        .as_ref()
        .map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::InvalidInput(_))
    ));

    let schema = Arc::new(IrSchema::new(vec![IrField::new("x", IrType::Int32, true)]));
    let batch = IrBatch::try_new(schema, vec![x.clone()], 4).unwrap();
    let batch_ok = |b: &IrBatch| int32_pass(b.column(0).unwrap(), |i| i >= 4);
    assert_eq!(
        bools(&run_batch_filter(&batch, &batch_ok).unwrap()),
        [false, true, false, true]
    );
    let batch_bad = |_: &IrBatch| Ok(bits([true]));
    assert!(matches!(
        (run_batch_filter(&batch, &batch_bad))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::InvalidInput(_))
    ));

    // FilterOrder::Fixed MUST preserve ScanFilter::Batch before ScanFilter::Column and DynamicColumn!
    let dyn_source = Arc::new(StubDynamic {
        gen_num: AtomicU64::new(1),
        pred: Some(ValuePredicate::Eq(ScalarValue::Int32(2))),
    });
    let compiled = ScanFilterPlan::compile(
        &ctx,
        &[
            ScanFilter::Batch {
                columns: Columns::names(["x"]),
                filter: Arc::new(batch_ok),
            },
            ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("x".into()),
                ValuePredicate::IsNotNull,
            )),
            ScanFilter::dynamic(
                ColumnSelector::Name("x".into()),
                Arc::clone(&dyn_source) as Arc<dyn DynamicPredicateSource>,
            ),
            ScanFilter::Column {
                column: ColumnSelector::Name("x".into()),
                filter: Arc::new(Mod2Eval {
                    allow_null: false,
                    wrong_len: false,
                }),
            },
        ],
        FilterOrder::Fixed,
    )
    .unwrap();
    assert_eq!(compiled.order(), FilterOrder::Fixed);
    assert_eq!(compiled.filters().len(), 4);
    assert_eq!(compiled.filters()[0].id(), 0);
    assert_eq!(compiled.filters()[1].id(), 1);
    assert_eq!(compiled.filters()[2].id(), 2);
    assert_eq!(compiled.filters()[3].id(), 3);
    assert!(matches!(
        compiled.filters()[0],
        CompiledFilter::Batch { id: 0, .. }
    ));
    assert!(matches!(
        compiled.filters()[1],
        CompiledFilter::Predicate { id: 1, .. }
    ));
    assert!(matches!(
        compiled.filters()[2],
        CompiledFilter::Dynamic { id: 2, .. }
    ));
    if let CompiledFilter::Batch {
        filter: evaluator,
        columns,
        ..
    } = &compiled.filters()[0]
    {
        let schema = Arc::clone(columns.schema());
        let batch = IrBatch::try_new(schema, vec![x.clone()], 4).unwrap();
        assert_eq!(
            bools(&run_batch_filter(&batch, evaluator.as_ref()).unwrap()),
            vec![false, true, false, true]
        );
    } else {
        panic!("expected Batch filter at index 0");
    }
    if let CompiledFilter::Column {
        filter: evaluator, ..
    } = &compiled.filters()[3]
    {
        assert_eq!(
            bools(&run_column_filter(&x, &IrType::Int32, None, evaluator.as_ref()).unwrap()),
            vec![true, false, false, true]
        );
    } else {
        panic!("expected Column filter at index 3");
    }

    // Dynamic snapshot evaluation: None passes all, NULL rows included, even
    // when `null_allowed` is unset.
    let dynamic = &compiled.filters()[2];
    assert_eq!(
        bools(&eval_dynamic_snapshot(&x, dynamic, &PredicateSnapshot::new(0, None)).unwrap()),
        vec![true, true, true, true]
    );
    // Some(Eq(2)) rejects NULLs without `null_allowed`.
    let snapshot = dyn_source.snapshot();
    assert!(!snapshot.null_allowed);
    assert_eq!(
        bools(&eval_dynamic_snapshot(&x, dynamic, &snapshot).unwrap()),
        vec![true, false, false, false]
    );
    // With `null_allowed` (top-K over `NULLS FIRST`) NULL rows pass as well.
    assert_eq!(
        bools(&eval_dynamic_snapshot(&x, dynamic, &snapshot.with_null_allowed(true)).unwrap()),
        vec![true, false, true, false]
    );
    // Dynamic IsNull still passes NULLs!
    let is_null = PredicateSnapshot::new(1, Some(ValuePredicate::IsNull));
    assert_eq!(
        bools(&eval_dynamic_snapshot(&x, dynamic, &is_null).unwrap()),
        vec![false, false, true, false]
    );
}

#[test]
fn range_validates_upper_even_when_lower_folds_empty() {
    let dec = SchemaType::Primitive(Arc::new(
        SchemaType::primitive_builder("d", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .with_precision(15)
            .with_scale(2)
            .with_logical_type(LogicalType::Decimal(par1_format::types::DecimalType {
                scale: 2,
                precision: 15,
            }))
            .build()
            .unwrap(),
    ));
    let (descr, mapping) = make_schema(vec![
        prim(
            "b",
            Repetition::OPTIONAL,
            PhysicalType::BOOLEAN,
            None,
            None,
            None,
            None,
        ),
        prim(
            "u",
            Repetition::OPTIONAL,
            PhysicalType::INT32,
            Some(LogicalType::Integer(IntType {
                bit_width: 8,
                is_signed: false,
            })),
            None,
            None,
            None,
        ),
        prim(
            "i",
            Repetition::OPTIONAL,
            PhysicalType::INT32,
            None,
            None,
            None,
            None,
        ),
        prim(
            "f16",
            Repetition::OPTIONAL,
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            Some(LogicalType::Float16),
            None,
            Some(2),
            None,
        ),
        prim(
            "f32",
            Repetition::OPTIONAL,
            PhysicalType::FLOAT,
            None,
            None,
            None,
            None,
        ),
        prim(
            "f64",
            Repetition::OPTIONAL,
            PhysicalType::DOUBLE,
            None,
            None,
            None,
            None,
        ),
        dec,
    ]);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };

    let cases: &[(&str, ValuePredicate)] = &[
        // Bool: exclusive `> true` lower is empty, mismatched upper must still fail.
        (
            "b",
            ValuePredicate::Range {
                lower: Some((ScalarValue::Bool(true), false)),
                upper: Some((ScalarValue::Int32(1), true)),
            },
        ),
        // UInt8: exclusive `> 255` lower is empty, mismatched upper must still fail.
        (
            "u",
            ValuePredicate::Range {
                lower: Some((ScalarValue::Int32(255), false)),
                upper: Some((ScalarValue::Bool(true), true)),
            },
        ),
        // Float16: NaN and `> +inf` lowers must still validate mismatched upper.
        (
            "f16",
            ValuePredicate::Range {
                lower: Some((ScalarValue::Float32(f32::NAN), true)),
                upper: Some((ScalarValue::Bytes(Bytes::from_static(b"bad")), true)),
            },
        ),
        (
            "f16",
            ValuePredicate::Range {
                lower: Some((ScalarValue::Float64(f64::INFINITY), false)),
                upper: Some((ScalarValue::Bool(false), true)),
            },
        ),
        // Float32: NaN lower must still validate mismatched upper.
        (
            "f32",
            ValuePredicate::Range {
                lower: Some((ScalarValue::Float32(f32::NAN), true)),
                upper: Some((ScalarValue::Bool(true), true)),
            },
        ),
        // Float64: NaN and `> +inf` lowers must still validate mismatched upper.
        (
            "f64",
            ValuePredicate::Range {
                lower: Some((ScalarValue::Float64(f64::NAN), true)),
                upper: Some((ScalarValue::Bytes(Bytes::from_static(b"bad")), true)),
            },
        ),
        (
            "f64",
            ValuePredicate::Range {
                lower: Some((ScalarValue::Float64(f64::INFINITY), false)),
                upper: Some((ScalarValue::Int32(0), true)),
            },
        ),
        // Decimal: out-of-range lower (> i128::MAX) must still validate mismatched upper.
        (
            "d",
            ValuePredicate::Range {
                lower: Some((ScalarValue::Bytes(Bytes::from(vec![0x01; 33])), true)),
                upper: Some((ScalarValue::Bool(true), true)),
            },
        ),
    ];

    for (col, pred) in cases {
        let target = resolve_target(&ctx, &ColumnSelector::Name((*col).into())).unwrap();
        let err = compile_pred(&target, descr.column(target.leaf), false, pred, false).unwrap_err();
        assert!(
            matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::InvalidInput(_)
            ),
            "column {col}: expected InvalidInput for mismatched upper, got {err:?}"
        );
    }

    // Intersecting `Eq(10)` with `Range [0, 20]` on Int32 keeps `bloom = true`.
    let t_i = resolve_target(&ctx, &ColumnSelector::Name("i".into())).unwrap();
    let eq_10 = compile_pred(
        &t_i,
        descr.column(t_i.leaf),
        false,
        &ValuePredicate::Eq(ScalarValue::Int32(10)),
        false,
    )
    .unwrap();
    let range_0_20 = compile_pred(
        &t_i,
        descr.column(t_i.leaf),
        false,
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Int32(0), true)),
            upper: Some((ScalarValue::Int32(20), true)),
        },
        false,
    )
    .unwrap();
    let merged = eq_10.intersect_exact(&range_0_20).unwrap();
    assert_eq!(
        merged.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Int32(OrdPredicate::Eq(10)),
            null_allowed: false,
        }
    );
    assert!(merged.caps.bloom);
}

#[test]
fn contains_and_like_compilation_lowering_and_pruning_capabilities() {
    let (descr, mapping) = make_schema(vec![
        prim(
            "s",
            Repetition::OPTIONAL,
            PhysicalType::BYTE_ARRAY,
            Some(LogicalType::String),
            None,
            None,
            None,
        ),
        prim(
            "b",
            Repetition::OPTIONAL,
            PhysicalType::BYTE_ARRAY,
            None,
            None,
            None,
            None,
        ),
        prim(
            "fx",
            Repetition::OPTIONAL,
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            None,
            None,
            Some(4),
            None,
        ),
        prim(
            "i",
            Repetition::OPTIONAL,
            PhysicalType::INT32,
            None,
            None,
            None,
            None,
        ),
    ]);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };

    let t_s = resolve_target(&ctx, &ColumnSelector::Name("s".into())).unwrap();
    let t_b = resolve_target(&ctx, &ColumnSelector::Name("b".into())).unwrap();
    let t_fx = resolve_target(&ctx, &ColumnSelector::Name("fx".into())).unwrap();
    let t_i = resolve_target(&ctx, &ColumnSelector::Name("i".into())).unwrap();

    // Empty Contains / NotContains fold to IsNotNull / AlwaysTrue / AlwaysFalse / IsNull.
    let c_empty = compile_pred(
        &t_s,
        descr.column(t_s.leaf),
        false,
        &ValuePredicate::Contains(Bytes::new()),
        false,
    )
    .unwrap();
    assert_eq!(c_empty.kind, PhysicalPredicateKind::IsNotNull);

    let nc_empty = compile_pred(
        &t_s,
        descr.column(t_s.leaf),
        false,
        &ValuePredicate::NotContains(Bytes::new()),
        true,
    )
    .unwrap();
    assert_eq!(nc_empty.kind, PhysicalPredicateKind::IsNull);

    // LIKE '%google%' -> Contains("google") with value pruning disabled.
    let like_contains = compile_pred(
        &t_s,
        descr.column(t_s.leaf),
        false,
        &ValuePredicate::Like {
            pattern: Bytes::from_static(b"%google%"),
            escape: Some(b'\\'),
            negated: false,
        },
        false,
    )
    .unwrap();
    assert!(matches!(
        like_contains.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::Contains(ref c)),
            null_allowed: false,
        } if c.needle.as_ref() == b"google"
    ));
    assert_eq!(like_contains.caps, PruningCapabilities::NONE);

    // NOT LIKE '%google%' -> NotContains("google") with value pruning disabled.
    let nlike_contains = compile_pred(
        &t_s,
        descr.column(t_s.leaf),
        false,
        &ValuePredicate::Like {
            pattern: Bytes::from_static(b"%google%"),
            escape: Some(b'\\'),
            negated: true,
        },
        false,
    )
    .unwrap();
    assert!(matches!(
        nlike_contains.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::NotContains(ref c)),
            null_allowed: false,
        } if c.needle.as_ref() == b"google"
    ));
    assert_eq!(nlike_contains.caps, PruningCapabilities::NONE);

    // LIKE 'abc%' lowers to StartsWith with order pruning preserved.
    let like_prefix = compile_pred(
        &t_s,
        descr.column(t_s.leaf),
        false,
        &ValuePredicate::Like {
            pattern: Bytes::from_static(b"abc%"),
            escape: Some(b'\\'),
            negated: false,
        },
        false,
    )
    .unwrap();
    assert_eq!(
        like_prefix.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::StartsWith(Bytes::from_static(b"abc"))),
            null_allowed: false,
        }
    );
    assert!(like_prefix.caps.stats_order);

    // LIKE 'exact' lowers to Eq with full eq + order + bloom pruning.
    let like_exact = compile_pred(
        &t_s,
        descr.column(t_s.leaf),
        false,
        &ValuePredicate::Like {
            pattern: Bytes::from_static(b"exact"),
            escape: Some(b'\\'),
            negated: false,
        },
        false,
    )
    .unwrap();
    assert_eq!(
        like_exact.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::Cmp(Comparison::Eq(Bytes::from_static(
                b"exact"
            )))),
            null_allowed: false,
        }
    );
    assert!(like_exact.caps.stats_eq);
    assert!(like_exact.caps.bloom);

    // FixedSizeBinary folds impossible widths.
    let fx_too_long = compile_pred(
        &t_fx,
        descr.column(t_fx.leaf),
        false,
        &ValuePredicate::Contains(Bytes::from_static(b"12345")),
        false,
    )
    .unwrap();
    assert_eq!(fx_too_long.kind, PhysicalPredicateKind::AlwaysFalse);

    let fx_not_too_long = compile_pred(
        &t_fx,
        descr.column(t_fx.leaf),
        false,
        &ValuePredicate::NotContains(Bytes::from_static(b"12345")),
        false,
    )
    .unwrap();
    assert_eq!(fx_not_too_long.kind, PhysicalPredicateKind::IsNotNull);

    // Binary allows arbitrary raw bytes in LIKE; UTF-8 rejects invalid UTF-8 pattern.
    assert!(
        compile_pred(
            &t_b,
            descr.column(t_b.leaf),
            false,
            &ValuePredicate::Like {
                pattern: Bytes::from_static(b"%\xff_%"),
                escape: None,
                negated: false,
            },
            false,
        )
        .is_ok()
    );
    assert!(matches!(
        (compile_pred(
            &t_s,
            descr.column(t_s.leaf),
            false,
            &ValuePredicate::Like {
                pattern: Bytes::from_static(b"%\xff%"),
                escape: Some(b'\\'),
                negated: false,
            },
            false,
        ))
        .as_ref()
        .map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::InvalidInput(_))
    ));

    // Non-bytes columns reject Contains / NotContains / Like.
    for pred in [
        ValuePredicate::Contains(Bytes::from_static(b"a")),
        ValuePredicate::NotContains(Bytes::from_static(b"a")),
        ValuePredicate::Like {
            pattern: Bytes::from_static(b"%a%"),
            escape: Some(b'\\'),
            negated: false,
        },
    ] {
        assert!(matches!(
            (compile_pred(&t_i, descr.column(t_i.leaf), false, &pred, false))
                .as_ref()
                .map_err(|e| e.kind()),
            Err(par1_format::errors::ParquetErrorKind::InvalidInput(_))
        ));
    }

    // FixedSizeBinary(4) LIKE lowering & impossible-width folding.
    let fx_like = |pattern: &'static [u8], escape: Option<u8>, negated: bool| {
        compile_pred(
            &t_fx,
            descr.column(t_fx.leaf),
            false,
            &ValuePredicate::Like {
                pattern: Bytes::from_static(pattern),
                escape,
                negated,
            },
            false,
        )
        .unwrap()
        .kind
    };
    let val = |bp: BytesPredicate| PhysicalPredicateKind::Value {
        pred: TypedPredicate::Bytes(bp),
        null_allowed: false,
    };
    assert_eq!(
        fx_like(b"abcd", Some(b'\\'), false),
        val(BytesPredicate::Cmp(Comparison::Eq(Bytes::from_static(
            b"abcd"
        ))))
    );
    assert_eq!(
        fx_like(b"abc", Some(b'\\'), false),
        PhysicalPredicateKind::AlwaysFalse
    );
    assert_eq!(
        fx_like(b"abc", Some(b'\\'), true),
        PhysicalPredicateKind::IsNotNull
    );
    assert_eq!(
        fx_like(b"ab%", Some(b'\\'), false),
        val(BytesPredicate::StartsWith(Bytes::from_static(b"ab")))
    );
    assert_eq!(
        fx_like(b"abcde%", Some(b'\\'), false),
        PhysicalPredicateKind::AlwaysFalse
    );
    assert_eq!(
        fx_like(b"%cd", Some(b'\\'), false),
        val(BytesPredicate::EndsWith(Bytes::from_static(b"cd")))
    );
    assert_eq!(
        fx_like(b"%abcde", Some(b'\\'), false),
        PhysicalPredicateKind::AlwaysFalse
    );
    assert_eq!(
        fx_like(b"a_b", None, false),
        PhysicalPredicateKind::AlwaysFalse
    );
    assert_eq!(
        fx_like(b"a_b", None, true),
        PhysicalPredicateKind::IsNotNull
    );
    assert!(matches!(
        fx_like(b"a_cd", None, false),
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::Like(_)),
            null_allowed: false,
        }
    ));
    assert!(matches!(
        fx_like(b"%_%", None, false),
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::Like(_)),
            null_allowed: false,
        }
    ));
}

#[test]
fn null_column_is_null_and_is_not_null_compile_canonically() {
    let (descr, mapping) = make_schema(vec![prim(
        "n",
        Repetition::OPTIONAL,
        PhysicalType::INT32,
        Some(LogicalType::Unknown),
        None,
        None,
        None,
    )]);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };
    let target = resolve_target(&ctx, &ColumnSelector::Name("n".into())).unwrap();
    assert_eq!(target.value_type(), &IrType::Null);
    let col = IrColumn::from_null(3);

    for null_allowed in [false, true] {
        let is_null = compile_pred(
            &target,
            descr.column(0),
            false,
            &ValuePredicate::IsNull,
            null_allowed,
        )
        .unwrap();
        assert_eq!(is_null.kind, PhysicalPredicateKind::AlwaysTrue);
        assert!(is_null.is_terminal());
        assert!(is_null.passes_null());
        assert_eq!(
            bools(&filter_column(&col, None, &is_null).unwrap()),
            vec![true, true, true]
        );
    }

    let is_not_null_false = compile_pred(
        &target,
        descr.column(0),
        false,
        &ValuePredicate::IsNotNull,
        false,
    )
    .unwrap();
    assert_eq!(is_not_null_false.kind, PhysicalPredicateKind::AlwaysFalse);
    assert!(is_not_null_false.is_terminal());
    assert!(!is_not_null_false.passes_null());
    assert_eq!(
        bools(&filter_column(&col, None, &is_not_null_false).unwrap()),
        vec![false, false, false]
    );

    let is_not_null_true = compile_pred(
        &target,
        descr.column(0),
        false,
        &ValuePredicate::IsNotNull,
        true,
    )
    .unwrap();
    assert_eq!(is_not_null_true.kind, PhysicalPredicateKind::AlwaysTrue);
    assert!(is_not_null_true.is_terminal());
    assert!(is_not_null_true.passes_null());
    assert_eq!(
        bools(&filter_column(&col, None, &is_not_null_true).unwrap()),
        vec![true, true, true]
    );
}

#[test]
fn float_and_bytes_predicate_intersection() {
    let (descr, mapping) = make_schema(vec![
        prim(
            "f16",
            Repetition::OPTIONAL,
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            Some(LogicalType::Float16),
            None,
            Some(2),
            None,
        ),
        prim(
            "f32",
            Repetition::OPTIONAL,
            PhysicalType::FLOAT,
            None,
            None,
            None,
            None,
        ),
        prim(
            "f64",
            Repetition::OPTIONAL,
            PhysicalType::DOUBLE,
            None,
            None,
            None,
            None,
        ),
        prim(
            "s",
            Repetition::OPTIONAL,
            PhysicalType::BYTE_ARRAY,
            Some(LogicalType::String),
            None,
            None,
            None,
        ),
        prim(
            "fx",
            Repetition::OPTIONAL,
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            None,
            None,
            Some(4),
            None,
        ),
    ]);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };
    let compile = |name: &str, pred: ValuePredicate, null_allowed: bool| {
        let target = resolve_target(&ctx, &ColumnSelector::Name(name.into())).unwrap();
        compile_pred(
            &target,
            descr.column(target.leaf),
            false,
            &pred,
            null_allowed,
        )
        .unwrap()
    };

    // Unbounded float range conjunction must never fold to IsNotNull / AlwaysTrue because NaN fails Range.
    let arr64 = lanes(
        &[Some(-0.0f64), Some(f64::NAN), Some(1.0), None],
        IrType::Float64,
    );
    for null_allowed in [false, true] {
        let ge_neg_inf = compile(
            "f64",
            ValuePredicate::Range {
                lower: Some((ScalarValue::Float64(f64::NEG_INFINITY), true)),
                upper: None,
            },
            null_allowed,
        );
        let le_pos_inf = compile(
            "f64",
            ValuePredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Float64(f64::INFINITY), true)),
            },
            null_allowed,
        );
        let merged = ge_neg_inf.intersect_exact(&le_pos_inf).unwrap();
        assert_eq!(
            merged.kind,
            PhysicalPredicateKind::Value {
                pred: TypedPredicate::Float64(
                    FloatPredicate::Range {
                        lower: None,
                        upper: None,
                    },
                    FloatOrder::Ieee,
                ),
                null_allowed,
            }
        );
        assert_eq!(
            bools(&filter_column(&arr64, None, &merged).unwrap()),
            vec![true, false, true, null_allowed]
        );
    }

    // Float64 tightening, signed-zero collapse, empty range, and In ∩ Range.
    let ge_zero = compile(
        "f64",
        ValuePredicate::Range {
            lower: Some((ScalarValue::Float64(-0.0), true)),
            upper: None,
        },
        false,
    );
    let le_zero = compile(
        "f64",
        ValuePredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Float64(0.0), true)),
        },
        false,
    );
    assert_eq!(
        ge_zero.intersect_exact(&le_zero).unwrap().kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float64(FloatPredicate::Eq(0.0), FloatOrder::Ieee),
            null_allowed: false,
        }
    );

    let ge_one = compile(
        "f64",
        ValuePredicate::Range {
            lower: Some((ScalarValue::Float64(1.0), true)),
            upper: None,
        },
        false,
    );
    let gt_one = compile(
        "f64",
        ValuePredicate::Range {
            lower: Some((ScalarValue::Float64(1.0), false)),
            upper: None,
        },
        false,
    );
    let le_one = compile(
        "f64",
        ValuePredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Float64(1.0), true)),
        },
        false,
    );
    assert_eq!(
        ge_one.intersect_exact(&gt_one).unwrap().kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float64(
                FloatPredicate::Range {
                    lower: Some((1.0, false)),
                    upper: None,
                },
                FloatOrder::Ieee,
            ),
            null_allowed: false,
        }
    );
    assert_eq!(
        gt_one.intersect_exact(&le_one).unwrap().kind,
        PhysicalPredicateKind::AlwaysFalse
    );

    let in_f64 = compile(
        "f64",
        ValuePredicate::In(Arc::from([
            ScalarValue::Float64(0.0),
            ScalarValue::Float64(1.0),
            ScalarValue::Float64(2.0),
        ])),
        false,
    );
    let range_f64 = compile(
        "f64",
        ValuePredicate::Range {
            lower: Some((ScalarValue::Float64(0.0), false)),
            upper: Some((ScalarValue::Float64(2.0), true)),
        },
        false,
    );
    assert_eq!(
        in_f64.intersect_exact(&range_f64).unwrap().kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float64(FloatPredicate::In(vec![1.0, 2.0]), FloatOrder::Ieee),
            null_allowed: false,
        }
    );

    // Float32 tightening and Float16 unbounded range preservation.
    let f32_lo = compile(
        "f32",
        ValuePredicate::Range {
            lower: Some((ScalarValue::Float32(1.0), true)),
            upper: None,
        },
        false,
    );
    let f32_hi = compile(
        "f32",
        ValuePredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Float32(2.0), false)),
        },
        false,
    );
    assert_eq!(
        f32_lo.intersect_exact(&f32_hi).unwrap().kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float32(
                FloatPredicate::Range {
                    lower: Some((1.0, true)),
                    upper: Some((2.0, false)),
                },
                FloatOrder::Ieee,
            ),
            null_allowed: false,
        }
    );
    let f16_unbounded = compile(
        "f16",
        ValuePredicate::Range {
            lower: None,
            upper: None,
        },
        false,
    );
    assert_eq!(
        f16_unbounded.intersect_exact(&f16_unbounded).unwrap().kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float16(
                FloatPredicate::Range {
                    lower: None,
                    upper: None,
                },
                FloatOrder::Ieee,
            ),
            null_allowed: false,
        }
    );

    // Bytes tightening, In ∩ In, and In ∩ Range.
    let bs = |v: &'static [u8]| Bytes::from_static(v);
    let s_ge_b = compile(
        "s",
        ValuePredicate::Range {
            lower: Some((ScalarValue::Bytes(bs(b"b")), true)),
            upper: None,
        },
        false,
    );
    let s_lt_d = compile(
        "s",
        ValuePredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Bytes(bs(b"d")), false)),
        },
        false,
    );
    assert_eq!(
        s_ge_b.intersect_exact(&s_lt_d).unwrap().kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::Cmp(Comparison::Range {
                lower: Some((bs(b"b"), true)),
                upper: Some((bs(b"d"), false)),
            })),
            null_allowed: false,
        }
    );
    let s_in_a = compile(
        "s",
        ValuePredicate::In(Arc::from([
            ScalarValue::Bytes(bs(b"a")),
            ScalarValue::Bytes(bs(b"b")),
            ScalarValue::Bytes(bs(b"c")),
        ])),
        false,
    );
    let s_in_b = compile(
        "s",
        ValuePredicate::In(Arc::from([
            ScalarValue::Bytes(bs(b"b")),
            ScalarValue::Bytes(bs(b"c")),
            ScalarValue::Bytes(bs(b"d")),
        ])),
        false,
    );
    assert_eq!(
        s_in_a.intersect_exact(&s_in_b).unwrap().kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::Cmp(Comparison::In(vec![
                bs(b"b"),
                bs(b"c")
            ]))),
            null_allowed: false,
        }
    );

    // FixedSizeBinary(4) range collapsing to a mismatched-width Eq folds to empty.
    for (null_allowed, expected) in [
        (false, PhysicalPredicateKind::AlwaysFalse),
        (true, PhysicalPredicateKind::IsNull),
    ] {
        let fx_lo = compile(
            "fx",
            ValuePredicate::Range {
                lower: Some((ScalarValue::Bytes(bs(b"ab")), true)),
                upper: None,
            },
            null_allowed,
        );
        let fx_hi = compile(
            "fx",
            ValuePredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Bytes(bs(b"ab")), true)),
            },
            null_allowed,
        );
        assert_eq!(fx_lo.intersect_exact(&fx_hi).unwrap().kind, expected);
    }
}

#[test]
fn column_condition_converts_to_filter() {
    let cond = col("age").ge(18i32);
    let filter: ScanFilter = cond.into();
    match filter {
        ScanFilter::Expr(expr) => {
            let cond = expr.as_predicate().expect("single predicate");
            assert_eq!(cond.column, ColumnSelector::Name("age".into()));
            assert_eq!(
                cond.predicate,
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int32(18), true)),
                    upper: None,
                }
            );
            assert!(!cond.null_allowed);
        }
        other => panic!("expected ScanFilter::Expr, got {other:?}"),
    }

    let nullable: ScanFilter = col("age").ge(18i32).or_null().into();
    match nullable {
        ScanFilter::Expr(expr) => {
            let cond = expr.as_predicate().expect("single predicate");
            assert!(cond.null_allowed);
        }
        other => panic!("expected ScanFilter::Expr, got {other:?}"),
    }
}

#[test]
fn interval_filter_compilation_and_evaluation() {
    use par1_format::errors::ParquetErrorKind;
    use par1_ir::column::DayTime;
    use par1_ir::schema::IntervalUnit;

    let descr = SchemaDescriptor::new(
        SchemaType::group_builder("schema")
            .with_fields(vec![
                prim(
                    "iv_dt",
                    Repetition::OPTIONAL,
                    PhysicalType::FIXED_LEN_BYTE_ARRAY,
                    None,
                    Some(ConvertedType::INTERVAL),
                    Some(12),
                    None,
                ),
                prim(
                    "iv_dt_dict",
                    Repetition::OPTIONAL,
                    PhysicalType::FIXED_LEN_BYTE_ARRAY,
                    None,
                    Some(ConvertedType::INTERVAL),
                    Some(12),
                    None,
                ),
                prim(
                    "iv_mdn",
                    Repetition::OPTIONAL,
                    PhysicalType::FIXED_LEN_BYTE_ARRAY,
                    None,
                    Some(ConvertedType::INTERVAL),
                    Some(12),
                    None,
                ),
                prim(
                    "iv_ym",
                    Repetition::OPTIONAL,
                    PhysicalType::FIXED_LEN_BYTE_ARRAY,
                    None,
                    Some(ConvertedType::INTERVAL),
                    Some(12),
                    None,
                ),
            ])
            .build()
            .unwrap(),
    );
    let req = IrSchema::new(vec![
        IrField::new("iv_dt", IrType::Interval(IntervalUnit::DayTime), true),
        IrField::new(
            "iv_dt_dict",
            IrType::Dict {
                key: DictKey::I32,
                value: Box::new(IrType::Interval(IntervalUnit::DayTime)),
                ordered: false,
            },
            true,
        ),
        IrField::new("iv_mdn", IrType::Interval(IntervalUnit::MonthDayNano), true),
        IrField::new("iv_ym", IrType::Interval(IntervalUnit::YearMonth), true),
    ]);
    let mapping = requested_mapping(&descr, &req);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        utf8_replace: false,
        virtual_columns: &[],
        semantics: crate::settings::PredicateSemantics::new(),
    };

    let one_day_le = Bytes::copy_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0]);
    let two_days_le = Bytes::copy_from_slice(&[2, 0, 0, 0, 0, 0, 0, 0]);
    let value_preds = [
        ValuePredicate::Eq(ScalarValue::Bytes(one_day_le.clone())),
        ValuePredicate::NotEq(ScalarValue::Bytes(one_day_le.clone())),
        ValuePredicate::Range {
            lower: Some((ScalarValue::Bytes(one_day_le.clone()), false)),
            upper: None,
        },
        ValuePredicate::Range {
            lower: Some((ScalarValue::Bytes(one_day_le.clone()), true)),
            upper: Some((ScalarValue::Bytes(two_days_le.clone()), true)),
        },
        ValuePredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Bytes(one_day_le.clone()), false)),
        },
        ValuePredicate::In(Arc::from([ScalarValue::Bytes(one_day_le.clone())])),
        ValuePredicate::NotIn(Arc::from([ScalarValue::Bytes(one_day_le.clone())])),
        ValuePredicate::StartsWith(Bytes::from_static(&[1, 0])),
        ValuePredicate::EndsWith(Bytes::from_static(&[0, 0])),
        ValuePredicate::Contains(Bytes::from_static(&[1])),
        ValuePredicate::NotContains(Bytes::from_static(&[1])),
        ValuePredicate::Like {
            pattern: Bytes::from_static(b"%"),
            escape: None,
            negated: false,
        },
    ];

    // Both DayTime (plain and dictionary) and MonthDayNano reject every value
    // predicate with InvalidInput while continuing to support IsNull / IsNotNull.
    for (col_name, leaf_idx) in [("iv_dt", 0usize), ("iv_dt_dict", 1), ("iv_mdn", 2)] {
        let target = resolve_target(&ctx, &ColumnSelector::Name(col_name.into())).unwrap();
        for pred in &value_preds {
            for null_allowed in [false, true] {
                let err = compile_pred(&target, descr.column(leaf_idx), false, pred, null_allowed)
                    .unwrap_err();
                assert!(
                    matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                    "{col_name} should reject {pred:?} (null_allowed={null_allowed}) with InvalidInput, got {err}"
                );
            }
        }
        let is_null = compile_pred(
            &target,
            descr.column(leaf_idx),
            false,
            &ValuePredicate::IsNull,
            false,
        )
        .unwrap();
        assert_eq!(is_null.kind, PhysicalPredicateKind::IsNull);
        let is_not_null = compile_pred(
            &target,
            descr.column(leaf_idx),
            false,
            &ValuePredicate::IsNotNull,
            false,
        )
        .unwrap();
        assert_eq!(is_not_null.kind, PhysicalPredicateKind::IsNotNull);
    }

    // Nullability predicates and opaque ColumnFilter hooks work on DayTime.
    let dt_col = lanes(
        &[
            Some(DayTime {
                days: 1,
                milliseconds: 0,
            }),
            Some(DayTime {
                days: 256,
                milliseconds: 0,
            }),
            Some(DayTime {
                days: 0,
                milliseconds: 500,
            }),
            Some(DayTime {
                days: -2,
                milliseconds: -100,
            }),
            None,
        ],
        IrType::Interval(IntervalUnit::DayTime),
    );
    let t_dt = resolve_target(&ctx, &ColumnSelector::Name("iv_dt".into())).unwrap();
    let dt_null = compile_pred(
        &t_dt,
        descr.column(0),
        false,
        &ValuePredicate::IsNull,
        false,
    )
    .unwrap();
    let dt_not_null = compile_pred(
        &t_dt,
        descr.column(0),
        false,
        &ValuePredicate::IsNotNull,
        false,
    )
    .unwrap();
    assert_eq!(
        bools(&filter_column(&dt_col, None, &dt_null).unwrap()),
        vec![false, false, false, false, true]
    );
    assert_eq!(
        bools(&filter_column(&dt_col, None, &dt_not_null).unwrap()),
        vec![true, true, true, true, false]
    );

    let gt_one_day = |col: &IrColumn, ty: &IrType| -> Result<BitBuf> {
        assert_eq!(*ty, IrType::Interval(IntervalUnit::DayTime));
        let vals = col.as_scalar_slice::<DayTime>().unwrap();
        Ok(bits(vals.iter().map(|v| (v.days, v.milliseconds) > (1, 0))))
    };
    assert_eq!(
        bools(
            &run_column_filter(
                &dt_col,
                &IrType::Interval(IntervalUnit::DayTime),
                None,
                &gt_one_day
            )
            .unwrap()
        ),
        vec![false, true, false, false, false]
    );

    // YearMonth binds as signed i32 months with all value pruning disabled.
    let t_ym = resolve_target(&ctx, &ColumnSelector::Name("iv_ym".into())).unwrap();
    let ym_gt1 = compile_pred(
        &t_ym,
        descr.column(3),
        false,
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Int32(1), false)),
            upper: None,
        },
        false,
    )
    .unwrap();
    assert_eq!(ym_gt1.caps, PruningCapabilities::NONE);
    let ym_col = lanes(
        &[Some(-12i32), Some(0), Some(1), Some(256), None],
        IrType::Interval(IntervalUnit::YearMonth),
    );
    assert_eq!(
        bools(&filter_column(&ym_col, None, &ym_gt1).unwrap()),
        vec![false, false, false, true, false]
    );
}

#[test]
fn leap_second_scalars_compile_exact_bounds_and_reject_mismatches() {
    use par1_format::types::TimeUnit as FormatTimeUnit;
    use par1_ir::schema::TimeUnit;

    let (descr, mapping) = make_schema(vec![
        prim(
            "t_ms",
            Repetition::OPTIONAL,
            PhysicalType::INT32,
            Some(LogicalType::time(false, FormatTimeUnit::MILLIS)),
            None,
            None,
            None,
        ),
        prim(
            "t_us",
            Repetition::OPTIONAL,
            PhysicalType::INT64,
            Some(LogicalType::time(false, FormatTimeUnit::MICROS)),
            None,
            None,
            None,
        ),
        prim(
            "t_ns",
            Repetition::OPTIONAL,
            PhysicalType::INT64,
            Some(LogicalType::time(false, FormatTimeUnit::NANOS)),
            None,
            None,
            None,
        ),
        prim(
            "ts_naive",
            Repetition::OPTIONAL,
            PhysicalType::INT64,
            Some(LogicalType::timestamp(false, FormatTimeUnit::MILLIS)),
            None,
            None,
            None,
        ),
        prim(
            "ts_utc",
            Repetition::OPTIONAL,
            PhysicalType::INT64,
            Some(LogicalType::timestamp(true, FormatTimeUnit::NANOS)),
            None,
            None,
            None,
        ),
        prim(
            "n",
            Repetition::OPTIONAL,
            PhysicalType::INT64,
            None,
            None,
            None,
            None,
        ),
    ]);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        utf8_replace: false,
        virtual_columns: &[],
        semantics: crate::settings::PredicateSemantics::new(),
    };

    // 1. Mid-day leap second (12:34:60.xxx, after_sec = 45_299) on TIME_MILLIS.
    let t_ms = resolve_target(&ctx, &ColumnSelector::Name("t_ms".into())).unwrap();
    let mid_leap = ScalarValue::TimeLeapSecond { after_sec: 45_299 };
    assert_eq!(
        compile_pred(
            &t_ms,
            descr.column(0),
            false,
            &ValuePredicate::Eq(mid_leap.clone()),
            false,
        )
        .unwrap()
        .kind,
        PhysicalPredicateKind::AlwaysFalse
    );
    assert_eq!(
        compile_pred(
            &t_ms,
            descr.column(0),
            false,
            &ValuePredicate::Eq(mid_leap.clone()),
            true,
        )
        .unwrap()
        .kind,
        PhysicalPredicateKind::IsNull
    );
    assert_eq!(
        compile_pred(
            &t_ms,
            descr.column(0),
            false,
            &ValuePredicate::NotEq(mid_leap.clone()),
            false,
        )
        .unwrap()
        .kind,
        PhysicalPredicateKind::IsNotNull
    );
    let lt_mid = compile_pred(
        &t_ms,
        descr.column(0),
        false,
        &ValuePredicate::Range {
            lower: None,
            upper: Some((mid_leap.clone(), false)),
        },
        false,
    )
    .unwrap();
    let le_mid = compile_pred(
        &t_ms,
        descr.column(0),
        false,
        &ValuePredicate::Range {
            lower: None,
            upper: Some((mid_leap.clone(), true)),
        },
        false,
    )
    .unwrap();
    let gt_mid = compile_pred(
        &t_ms,
        descr.column(0),
        false,
        &ValuePredicate::Range {
            lower: Some((mid_leap.clone(), false)),
            upper: None,
        },
        false,
    )
    .unwrap();
    let ge_mid = compile_pred(
        &t_ms,
        descr.column(0),
        false,
        &ValuePredicate::Range {
            lower: Some((mid_leap.clone(), true)),
            upper: None,
        },
        false,
    )
    .unwrap();
    let ms_col = lanes(
        &[
            Some(45_299_999i32),
            Some(45_300_000),
            Some(45_300_500),
            None,
        ],
        IrType::Time32(TimeUnit::Millisecond),
    );
    assert_eq!(
        bools(&filter_column(&ms_col, None, &lt_mid).unwrap()),
        vec![true, false, false, false]
    );
    assert_eq!(
        bools(&filter_column(&ms_col, None, &le_mid).unwrap()),
        vec![true, false, false, false]
    );
    assert_eq!(
        bools(&filter_column(&ms_col, None, &gt_mid).unwrap()),
        vec![false, true, true, false]
    );
    assert_eq!(
        bools(&filter_column(&ms_col, None, &ge_mid).unwrap()),
        vec![false, true, true, false]
    );

    // Between two leap seconds inside the same second folds to AlwaysFalse.
    let empty_between = compile_pred(
        &t_ms,
        descr.column(0),
        false,
        &ValuePredicate::Range {
            lower: Some((mid_leap.clone(), true)),
            upper: Some((mid_leap.clone(), true)),
        },
        false,
    )
    .unwrap();
    assert_eq!(empty_between.kind, PhysicalPredicateKind::AlwaysFalse);

    // 2. Extreme i64::MIN / i64::MAX after_sec must not overflow i128 arithmetic.
    for (col_name, leaf_idx, leap_min, leap_max) in [
        (
            "t_ms",
            0,
            ScalarValue::TimeLeapSecond {
                after_sec: i64::MIN,
            },
            ScalarValue::TimeLeapSecond {
                after_sec: i64::MAX,
            },
        ),
        (
            "t_us",
            1,
            ScalarValue::TimeLeapSecond {
                after_sec: i64::MIN,
            },
            ScalarValue::TimeLeapSecond {
                after_sec: i64::MAX,
            },
        ),
        (
            "t_ns",
            2,
            ScalarValue::TimeLeapSecond {
                after_sec: i64::MIN,
            },
            ScalarValue::TimeLeapSecond {
                after_sec: i64::MAX,
            },
        ),
        (
            "ts_naive",
            3,
            ScalarValue::TimestampLeapSecond {
                after_sec: i64::MIN,
                utc: false,
            },
            ScalarValue::TimestampLeapSecond {
                after_sec: i64::MAX,
                utc: false,
            },
        ),
        (
            "ts_utc",
            4,
            ScalarValue::TimestampLeapSecond {
                after_sec: i64::MIN,
                utc: true,
            },
            ScalarValue::TimestampLeapSecond {
                after_sec: i64::MAX,
                utc: true,
            },
        ),
    ] {
        let target = resolve_target(&ctx, &ColumnSelector::Name(col_name.into())).unwrap();
        assert_eq!(
            compile_pred(
                &target,
                descr.column(leaf_idx),
                false,
                &ValuePredicate::Eq(leap_min.clone()),
                false,
            )
            .unwrap()
            .kind,
            PhysicalPredicateKind::AlwaysFalse
        );
        assert_eq!(
            compile_pred(
                &target,
                descr.column(leaf_idx),
                false,
                &ValuePredicate::Range {
                    lower: None,
                    upper: Some((leap_min, true)),
                },
                false,
            )
            .unwrap()
            .kind,
            PhysicalPredicateKind::AlwaysFalse
        );
        assert_eq!(
            compile_pred(
                &target,
                descr.column(leaf_idx),
                false,
                &ValuePredicate::Range {
                    lower: Some((leap_max.clone(), true)),
                    upper: None,
                },
                false,
            )
            .unwrap()
            .kind,
            PhysicalPredicateKind::AlwaysFalse
        );
        assert_eq!(
            compile_pred(
                &target,
                descr.column(leaf_idx),
                false,
                &ValuePredicate::Range {
                    lower: None,
                    upper: Some((leap_max, true)),
                },
                false,
            )
            .unwrap()
            .kind,
            PhysicalPredicateKind::IsNotNull
        );
    }

    // 3. Type and UTC mismatches still return InvalidInput.
    let ts_naive = resolve_target(&ctx, &ColumnSelector::Name("ts_naive".into())).unwrap();
    let ts_utc = resolve_target(&ctx, &ColumnSelector::Name("ts_utc".into())).unwrap();
    let int_col = resolve_target(&ctx, &ColumnSelector::Name("n".into())).unwrap();
    for (target, leaf_idx, scalar) in [
        (
            &ts_naive,
            3,
            ScalarValue::TimestampLeapSecond {
                after_sec: 1_483_228_799,
                utc: true,
            },
        ),
        (
            &ts_utc,
            4,
            ScalarValue::TimestampLeapSecond {
                after_sec: 1_483_228_799,
                utc: false,
            },
        ),
        (&ts_utc, 4, mid_leap.clone()),
        (
            &t_ms,
            0,
            ScalarValue::TimestampLeapSecond {
                after_sec: 0,
                utc: false,
            },
        ),
        (&int_col, 5, mid_leap),
        (
            &int_col,
            5,
            ScalarValue::TimestampLeapSecond {
                after_sec: 0,
                utc: true,
            },
        ),
    ] {
        let err = compile_pred(
            target,
            descr.column(leaf_idx),
            false,
            &ValuePredicate::Eq(scalar),
            false,
        )
        .unwrap_err();
        assert!(
            matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::InvalidInput(_)
            ),
            "expected InvalidInput, got {err:?}"
        );
    }
}

#[test]
fn resolve_target_steps_honors_per_level_field_ids_and_rejects_invalid_paths() {
    use par1_ir::pred::ColumnStep;

    let make_struct = |name: &str, id: Option<i32>, child_name: &str, child_id: Option<i32>| {
        let mut child = SchemaType::primitive_builder(child_name, PhysicalType::INT32)
            .with_repetition(Repetition::OPTIONAL);
        if let Some(cid) = child_id {
            child = child.with_id(cid);
        }
        let mut group = SchemaType::group_builder(name)
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![SchemaType::Primitive(Arc::new(
                child.build().unwrap(),
            ))]);
        if let Some(gid) = id {
            group = group.with_id(gid);
        }
        SchemaType::Group(group.build().unwrap())
    };

    let (descr, mapping) = make_schema(vec![
        make_struct("old_meta", Some(10), "b", Some(1)),
        make_struct("new_meta", Some(20), "b", Some(1)),
    ]);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        utf8_replace: false,
        virtual_columns: &[],
        semantics: crate::settings::PredicateSemantics::new(),
    };

    // Parent field_id 10 selects old_meta.b (leaf 0) even though new_meta.b exists by name.
    let leaf0 = resolve_target(
        &ctx,
        &ColumnSelector::steps([ColumnStep::field_id("new_meta", 10), ColumnStep::name("b")]),
    )
    .unwrap();
    assert_eq!(leaf0.leaf, 0);

    // Subtree-scoped child field_id 1 resolves unambiguously inside new_meta (leaf 1).
    let leaf1 = resolve_target(
        &ctx,
        &ColumnSelector::steps([ColumnStep::name("new_meta"), ColumnStep::field_id("b", 1)]),
    )
    .unwrap();
    assert_eq!(leaf1.leaf, 1);

    // Invalid step selectors: empty, group-not-leaf, missing root field_id (even
    // though nested children carry field_id 1), missing intermediate, missing leaf.
    for bad in [
        ColumnSelector::Steps(vec![]),
        ColumnSelector::steps([ColumnStep::field_id("new_meta", 10)]),
        ColumnSelector::steps([ColumnStep::field_id("top", 1)]),
        ColumnSelector::steps([ColumnStep::field_id("missing", 99), ColumnStep::name("b")]),
        ColumnSelector::steps([
            ColumnStep::field_id("new_meta", 10),
            ColumnStep::name("nope"),
        ]),
    ] {
        let err = resolve_target(&ctx, &bad).unwrap_err();
        assert!(
            matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::InvalidInput(_)
            ),
            "expected InvalidInput for {bad:?}, got {err:?}"
        );
    }

    // Ambiguous sibling field_id at the same level fails cleanly.
    let (amb_descr, amb_mapping) = make_schema(vec![
        make_struct("a", Some(7), "b", None),
        make_struct("c", Some(7), "b", None),
    ]);
    let amb_ctx = CompileContext {
        parquet_schema: &amb_descr,
        mapping: &amb_mapping,
        utf8_replace: false,
        virtual_columns: &[],
        semantics: crate::settings::PredicateSemantics::new(),
    };
    let amb_err = resolve_target(
        &amb_ctx,
        &ColumnSelector::steps([ColumnStep::field_id("a", 7), ColumnStep::name("b")]),
    )
    .unwrap_err();
    assert!(
        matches!(
            amb_err.kind(),
            par1_format::errors::ParquetErrorKind::InvalidInput(msg) if msg.contains("ambiguous")
        ),
        "expected ambiguous InvalidInput, got {amb_err:?}"
    );
}

#[test]
fn virtual_filter_compilation_targeting_ambiguity_and_batch_dedup() {
    use std::collections::BTreeMap;

    use par1_format::errors::ParquetErrorKind;

    use super::predicate::{VirtualPredicate, VirtualPredicateKind};
    use crate::settings::{VirtualColumn, VirtualColumnKind};

    let nested_group = SchemaType::group_builder("meta")
        .with_repetition(Repetition::OPTIONAL)
        .with_fields(vec![prim(
            "x",
            Repetition::REQUIRED,
            PhysicalType::INT32,
            None,
            None,
            None,
            Some(99),
        )])
        .build()
        .unwrap();
    let (descr, mapping) = make_schema(vec![
        prim(
            "id",
            Repetition::REQUIRED,
            PhysicalType::INT64,
            None,
            None,
            None,
            Some(1),
        ),
        prim(
            "val",
            Repetition::OPTIONAL,
            PhysicalType::INT32,
            None,
            None,
            None,
            Some(2),
        ),
        SchemaType::Group(nested_group),
    ]);

    let mut rn_with_field_id_meta = IrField::new("rn_fid", IrType::Int64, false);
    rn_with_field_id_meta = rn_with_field_id_meta
        .with_metadata(BTreeMap::from([("PARQUET:field_id".into(), "42".into())]));
    let vcols = vec![
        VirtualColumn::row_number_with_offset("row_id", 10_000),
        VirtualColumn::row_number_with_offset("neg_rn", -100),
        VirtualColumn::row_group_index("rg_idx"),
        VirtualColumn::RowNumber {
            field: rn_with_field_id_meta,
            offset: 0,
        },
    ];
    let ctl = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &vcols,
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };

    // 1. Explicit selectors always use offset 0 regardless of registered virtual columns.
    let plan = ScanFilterPlan::compile(
        &ctl,
        &[
            row_number().between(10_i64, 20_i64).into(),
            row_group_index().is_in([0_i64, 2_i64]).into(),
            col("row_id").ge(10_010_i64).into(),
            col("neg_rn").between(-95_i64, -90_i64).into(),
            col("rg_idx").ne(1_i64).into(),
        ],
        FilterOrder::Adaptive,
    )
    .unwrap();
    assert!(plan.has_virtual_filters());
    assert!(plan.has_row_number_filters());
    assert!(plan.has_row_group_index_filters());
    assert!(!plan.has_physical_stats_filters());
    assert_eq!(plan.max_virtual_row_number_offset(), Some(10_000));
    assert!(!plan.is_statically_false());
    assert!(plan.pruning_preds().is_empty());
    assert!(plan.merged_static(&[]).is_empty());

    assert_eq!(
        match &plan.filters()[0] {
            CompiledFilter::VirtualPredicate { pred, .. } => pred,
            other => panic!("expected VirtualPredicate, got {other:?}"),
        },
        &VirtualPredicate {
            target: VirtualColumnKind::RowNumber { offset: 0 },
            kind: VirtualPredicateKind::Ord(OrdPredicate::Range {
                lower: Some(10),
                upper: Some(20),
            }),
        }
    );
    assert_eq!(
        match &plan.filters()[2] {
            CompiledFilter::VirtualPredicate { pred, .. } => pred,
            other => panic!("expected VirtualPredicate, got {other:?}"),
        },
        &VirtualPredicate {
            target: VirtualColumnKind::RowNumber { offset: 10_000 },
            kind: VirtualPredicateKind::Ord(OrdPredicate::Range {
                lower: Some(10_010),
                upper: None,
            }),
        }
    );
    assert_eq!(
        match &plan.filters()[3] {
            CompiledFilter::VirtualPredicate { pred, .. } => pred,
            other => panic!("expected VirtualPredicate, got {other:?}"),
        },
        &VirtualPredicate {
            target: VirtualColumnKind::RowNumber { offset: -100 },
            kind: VirtualPredicateKind::Ord(OrdPredicate::Range {
                lower: Some(-95),
                upper: Some(-90),
            }),
        }
    );
    // Same-target RowGroupIndex predicates merge: In([0, 2]) AND NotEq(1) stays unmerged or valid.
    assert!(plan.merged_virtual_static().len() >= 4);

    // 2. Nullability, constant folding, and same-target contradiction detection.
    for cond in [
        row_number().is_null(),
        row_number().is_null().or_null(),
        row_number().gt(i64::MAX).or_null(),
        row_group_index().is_in(Vec::<i64>::new()),
    ] {
        let p = ScanFilterPlan::compile(&ctl, &[cond.into()], FilterOrder::Fixed).unwrap();
        assert!(p.is_statically_false());
        assert!(matches!(
            p.filters()[0],
            CompiledFilter::VirtualPredicate {
                pred: VirtualPredicate {
                    kind: VirtualPredicateKind::AlwaysFalse,
                    ..
                },
                ..
            }
        ));
    }
    for cond in [
        row_number().is_not_null(),
        row_number().ge(i64::MIN),
        row_number().not_in(Vec::<i64>::new()),
    ] {
        let p = ScanFilterPlan::compile(&ctl, &[cond.into()], FilterOrder::Fixed).unwrap();
        assert!(!p.is_statically_false());
        assert!(matches!(
            p.filters()[0],
            CompiledFilter::VirtualPredicate {
                pred: VirtualPredicate {
                    kind: VirtualPredicateKind::AlwaysTrue,
                    ..
                },
                ..
            }
        ));
    }

    // Same-target contradiction folds into `statically_false`.
    let contra = ScanFilterPlan::compile(
        &ctl,
        &[
            row_number().ge(20_i64).into(),
            row_number().le(10_i64).into(),
        ],
        FilterOrder::Fixed,
    )
    .unwrap();
    assert!(contra.is_statically_false());

    // Type mismatch / string predicates on virtual columns -> InvalidInput.
    for bad in [
        row_number().eq("foo"),
        row_number().starts_with("1"),
        row_group_index().like("0%"),
    ] {
        let err = ScanFilterPlan::compile(&ctl, &[bad.into()], FilterOrder::Fixed).unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    // FieldId targets physical columns only, never virtual column metadata.
    let err = ScanFilterPlan::compile(
        &ctl,
        &[ColumnSelector::field_id(42).eq(0_i64).into()],
        FilterOrder::Fixed,
    )
    .unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));

    // 3. Physical-vs-virtual and duplicate-virtual ambiguity rejection.
    let ambig_vcols = vec![
        VirtualColumn::row_number("id"), // collides with physical flat "id"
        VirtualColumn::row_group_index("meta"), // collides with physical nested "meta"
        VirtualColumn::row_number("dup"),
        VirtualColumn::row_number_with_offset("dup", 10),
    ];
    let ambig_ctl = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &ambig_vcols,
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };
    for name in ["id", "meta", "dup"] {
        let err = ScanFilterPlan::compile(
            &ambig_ctl,
            &[col(name).eq(1_i64).into()],
            FilterOrder::Fixed,
        )
        .unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput for ambiguous name {name:?}, got {err:?}"
        );
        // Batch filter with Columns::Names and Columns::Selectors rejects the same ambiguity.
        for cols in [Columns::names([name]), Columns::from([col(name)])] {
            let err = ScanFilterPlan::compile(
                &ambig_ctl,
                &[ScanFilter::Batch {
                    columns: cols,
                    filter: Arc::new(|b: &IrBatch| {
                        Ok(bits(std::iter::repeat_n(true, b.num_rows())))
                    }),
                }],
                FilterOrder::Fixed,
            )
            .unwrap_err();
            assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
        }
    }
    // Explicit selectors still disambiguate cleanly in the same schema.
    let disambig = ScanFilterPlan::compile(
        &ambig_ctl,
        &[
            row_number().eq(1_i64).into(),
            ColumnSelector::leaf(0).eq(1_i64).into(),
        ],
        FilterOrder::Fixed,
    )
    .unwrap();
    assert!(disambig.has_virtual_filters());
    assert!(disambig.has_physical_stats_filters());

    // 4. ScanFilter::Dynamic & ScanFilter::Column compile to VirtualDynamic / VirtualColumn.
    struct EmptyDyn;
    impl DynamicPredicateSource for EmptyDyn {
        fn snapshot(&self) -> PredicateSnapshot {
            PredicateSnapshot::new(0, None)
        }
    }
    let dyn_and_col = ScanFilterPlan::compile(
        &ctl,
        &[
            ScanFilter::dynamic(col("row_id"), Arc::new(EmptyDyn)),
            ScanFilter::Column {
                column: row_group_index(),
                filter: Arc::new(|c: &IrColumn, _ty: &IrType| {
                    Ok(bits(std::iter::repeat_n(true, c.len())))
                }),
            },
        ],
        FilterOrder::Adaptive,
    )
    .unwrap();
    assert!(matches!(
        dyn_and_col.filters()[0],
        CompiledFilter::VirtualDynamic {
            target: VirtualColumnKind::RowNumber { offset: 10_000 },
            ..
        }
    ));
    assert!(matches!(
        dyn_and_col.filters()[1],
        CompiledFilter::VirtualColumn {
            target: VirtualColumnKind::RowGroupIndex,
            ..
        }
    ));
    assert!(dyn_and_col.has_row_number_filters());
    assert!(dyn_and_col.has_row_group_index_filters());
    assert!(!dyn_and_col.has_physical_stats_filters());

    // 5. ScanFilter::Batch resolution & BatchVirtualKey deduplication.
    let noop_batch: Arc<dyn BatchFilter> =
        Arc::new(|b: &IrBatch| Ok(bits(std::iter::repeat_n(true, b.num_rows()))));
    let batch_vcols = vec![
        VirtualColumn::row_number("my_rn"),
        VirtualColumn::row_number_with_offset("shifted_rn", 500),
    ];
    let batch_ctl = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &batch_vcols,
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };

    // Columns::All remains physical-only even when virtual columns are registered.
    let all_batch = ScanFilterPlan::compile(
        &batch_ctl,
        &[ScanFilter::Batch {
            columns: Columns::All,
            filter: Arc::clone(&noop_batch),
        }],
        FilterOrder::Fixed,
    )
    .unwrap();
    assert!(!all_batch.has_virtual_filters());
    if let CompiledFilter::Batch { columns, .. } = &all_batch.filters()[0] {
        assert!(columns.virtual_cols.is_empty());
        assert_eq!(columns.schema().fields().len(), 3);
    } else {
        panic!("expected Batch");
    }

    // Columns::from([col("my_rn"), row_number()]) preserves BOTH (distinct BatchVirtualKey),
    // while repeating each selector deduplicates cleanly.
    let dedup_batch = ScanFilterPlan::compile(
        &batch_ctl,
        &[ScanFilter::Batch {
            columns: Columns::from([
                col("val"),
                col("my_rn"),
                row_number(),
                col("my_rn"),
                row_number(),
                col("id"),
                row_group_index(),
                row_group_index(),
            ]),
            filter: Arc::clone(&noop_batch),
        }],
        FilterOrder::Fixed,
    )
    .unwrap();
    assert!(dedup_batch.has_virtual_filters());
    assert!(dedup_batch.has_row_number_filters());
    assert!(dedup_batch.has_row_group_index_filters());
    if let CompiledFilter::Batch { columns, .. } = &dedup_batch.filters()[0] {
        // Physical columns appear first in file schema order (`id`, `val`),
        // followed by deduplicated virtual columns in first-appearance order.
        let names: Vec<&str> = columns.schema().fields().iter().map(|f| f.name()).collect();
        assert_eq!(
            names,
            vec!["id", "val", "my_rn", "row_number", "row_group_index"]
        );
        assert_eq!(columns.leaves(), &[0, 1]);
        assert_eq!(
            columns.virtual_cols,
            vec![
                VirtualColumnKind::RowNumber { offset: 0 },
                VirtualColumnKind::RowNumber { offset: 0 },
                VirtualColumnKind::RowGroupIndex,
            ]
        );
    } else {
        panic!("expected Batch");
    }

    // Pure-virtual ScanFilter::Batch has 0 physical leaves.
    let pure_virt = ScanFilterPlan::compile(
        &batch_ctl,
        &[ScanFilter::Batch {
            columns: Columns::names(["shifted_rn", "shifted_rn"]),
            filter: Arc::clone(&noop_batch),
        }],
        FilterOrder::Fixed,
    )
    .unwrap();
    assert_eq!(pure_virt.max_virtual_row_number_offset(), Some(500));
    if let CompiledFilter::Batch { columns, .. } = &pure_virt.filters()[0] {
        assert!(columns.leaves().is_empty());
        assert_eq!(columns.schema().fields().len(), 1);
        assert_eq!(columns.schema().fields()[0].name(), "shifted_rn");
        assert_eq!(
            columns.virtual_cols,
            vec![VirtualColumnKind::RowNumber { offset: 500 }]
        );
    } else {
        panic!("expected Batch");
    }

    // ScanFilter::Batch resolves ColumnSelector::Steps alongside virtual selectors and rejects empty/missing steps.
    let g_steps_1 = SchemaType::group_builder("g_old")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(10)
        .with_fields(vec![SchemaType::Primitive(Arc::new(
            SchemaType::primitive_builder("x", PhysicalType::INT32)
                .with_repetition(Repetition::REQUIRED)
                .with_id(1)
                .build()
                .unwrap(),
        ))])
        .build()
        .unwrap();
    let g_steps_2 = SchemaType::group_builder("g_new")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(20)
        .with_fields(vec![SchemaType::Primitive(Arc::new(
            SchemaType::primitive_builder("x", PhysicalType::INT32)
                .with_repetition(Repetition::REQUIRED)
                .with_id(1)
                .build()
                .unwrap(),
        ))])
        .build()
        .unwrap();
    let steps_descr = SchemaDescriptor::new(
        SchemaType::group_builder("schema")
            .with_fields(vec![
                SchemaType::Group(g_steps_1),
                SchemaType::Group(g_steps_2),
            ])
            .build()
            .unwrap(),
    );
    let steps_mapping =
        parquet_to_schema(&steps_descr, None, &ReadSchemaOptions::default(), None).unwrap();
    let steps_ctl = CompileContext {
        parquet_schema: &steps_descr,
        mapping: &steps_mapping,
        utf8_replace: false,
        virtual_columns: &[],
        semantics: crate::settings::PredicateSemantics::new(),
    };
    let steps_plan = ScanFilterPlan::compile(
        &steps_ctl,
        &[ScanFilter::Batch {
            columns: Columns::from([
                ColumnSelector::steps([
                    ColumnStep::field_id("renamed", 20),
                    ColumnStep::field_id("x", 1),
                ]),
                row_number(),
            ]),
            filter: Arc::clone(&noop_batch),
        }],
        FilterOrder::Fixed,
    )
    .unwrap();
    if let CompiledFilter::Batch { columns, .. } = &steps_plan.filters()[0] {
        assert_eq!(columns.leaves(), &[1]);
        assert_eq!(
            columns.virtual_cols,
            vec![VirtualColumnKind::RowNumber { offset: 0 }]
        );
    } else {
        panic!("expected Batch");
    }

    for bad_steps in [
        ColumnSelector::Steps(Vec::new()),
        ColumnSelector::steps([ColumnStep::field_id("missing", 99), ColumnStep::name("x")]),
    ] {
        let err = ScanFilterPlan::compile(
            &steps_ctl,
            &[ScanFilter::Batch {
                columns: Columns::from([bad_steps]),
                filter: Arc::clone(&noop_batch),
            }],
            FilterOrder::Fixed,
        )
        .unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
    }
}

#[test]
fn compiled_condition_evaluates_scalars_nulls_ancestors_and_dicts() {
    // Int64 with NULLs and null_allowed = false vs true.
    let col_i64 = lanes(&[Some(10i64), None, Some(25), Some(30)], IrType::Int64);
    let pred = ValuePredicate::Range {
        lower: Some((ScalarValue::Int64(20), true)),
        upper: None,
    };
    let strict = PhysicalPredicateKind::compile_ir(&IrType::Int64, &pred, false).unwrap();
    assert!(!strict.passes_null());
    assert_eq!(
        bools(&strict.evaluate_ir(&col_i64, None).unwrap()),
        vec![false, false, true, true]
    );

    let or_null = PhysicalPredicateKind::compile_ir(&IrType::Int64, &pred, true).unwrap();
    assert!(or_null.passes_null());
    assert_eq!(
        bools(&or_null.evaluate_ir(&col_i64, None).unwrap()),
        vec![false, true, true, true]
    );

    // Enclosing struct ancestor validity marks row 2 as logically NULL.
    let ancestor = bits([true, true, false, true]);
    assert_eq!(
        bools(&strict.evaluate_ir(&col_i64, Some(ancestor.mask())).unwrap()),
        vec![false, false, false, true]
    );
    assert_eq!(
        bools(
            &or_null
                .evaluate_ir(&col_i64, Some(ancestor.mask()))
                .unwrap()
        ),
        vec![false, true, true, true]
    );

    // Dictionary-wrapped UTF-8 column.
    let dict_values = SharedDict::new(strings(&[Some("Seoul"), Some("Tokyo"), Some("Busan")]));
    let dict_keys = DictKeys::U32(IrBuf::from_vec(vec![0u32, 1, 2, 0]));
    let dict_validity = Validity::from_bit_buf(bits([true, true, false, true]));
    let dict = par1_ir::column::Dictionary::try_new(dict_keys, dict_values, 0, 4).unwrap();
    let dict_col = IrColumn::from_dict(dict, dict_validity).unwrap();
    let dict_ty = IrType::Dict {
        key: DictKey::U32,
        value: Box::new(IrType::Utf8),
        ordered: false,
    };
    let dict_cond = PhysicalPredicateKind::compile_ir(
        &dict_ty,
        &ValuePredicate::StartsWith(Bytes::from_static(b"Se")),
        false,
    )
    .unwrap();
    assert_eq!(
        bools(&dict_cond.evaluate_ir(&dict_col, None).unwrap()),
        vec![true, false, false, true]
    );

    // Date64 evaluates directly in milliseconds (including sub-day values).
    let d64_col = lanes(
        &[Some(0i64), Some(1), Some(MS_PER_DAY_I64), None],
        IrType::Date64,
    );
    let d64_cond = PhysicalPredicateKind::compile_ir(
        &IrType::Date64,
        &ValuePredicate::Eq(ScalarValue::Int64(1)),
        false,
    )
    .unwrap();
    assert_eq!(
        bools(&d64_cond.evaluate_ir(&d64_col, None).unwrap()),
        vec![false, true, false, false]
    );

    // Decimal128 equality.
    let dec_ty = IrType::Decimal128(10, 2);
    let dec_col = lanes(&[Some(100i128), None, Some(250i128)], dec_ty.clone());
    let dec_cond = PhysicalPredicateKind::compile_ir(
        &dec_ty,
        &ValuePredicate::Eq(ScalarValue::Int128(250)),
        false,
    )
    .unwrap();
    assert_eq!(
        bools(&dec_cond.evaluate_ir(&dec_col, None).unwrap()),
        vec![false, false, true]
    );

    // IsNull / IsNotNull (both null_allowed = false and true) on Struct and Null.
    let struct_ty = IrType::Struct(Box::new([IrField::new("x", IrType::Int32, true)]));
    let child = lanes(&[Some(1i32), Some(2), Some(3)], IrType::Int32);
    let struct_validity = Validity::from_bit_buf(bits([true, false, true]));
    let struct_col = IrColumn::from_struct(vec![child], 0, 3, struct_validity).unwrap();
    let is_null =
        PhysicalPredicateKind::compile_ir(&struct_ty, &ValuePredicate::IsNull, false).unwrap();
    assert!(is_null.passes_null());
    assert_eq!(
        bools(&is_null.evaluate_ir(&struct_col, None).unwrap()),
        vec![false, true, false]
    );
    let is_null_allowed =
        PhysicalPredicateKind::compile_ir(&struct_ty, &ValuePredicate::IsNull, true).unwrap();
    assert!(is_null_allowed.passes_null());
    assert_eq!(
        bools(&is_null_allowed.evaluate_ir(&struct_col, None).unwrap()),
        vec![false, true, false]
    );
    let is_not_null =
        PhysicalPredicateKind::compile_ir(&struct_ty, &ValuePredicate::IsNotNull, false).unwrap();
    assert!(!is_not_null.passes_null());
    assert_eq!(
        bools(&is_not_null.evaluate_ir(&struct_col, None).unwrap()),
        vec![true, false, true]
    );
    let is_not_null_allowed =
        PhysicalPredicateKind::compile_ir(&struct_ty, &ValuePredicate::IsNotNull, true).unwrap();
    assert!(is_not_null_allowed.passes_null());
    assert_eq!(
        bools(&is_not_null_allowed.evaluate_ir(&struct_col, None).unwrap()),
        vec![true, true, true]
    );

    // IrType::Null and constant-folded out-of-domain Int8 with ancestor validity.
    let null_col = IrColumn::from_null(3);
    assert_eq!(
        bools(
            &PhysicalPredicateKind::compile_ir(&IrType::Null, &ValuePredicate::IsNull, false)
                .unwrap()
                .evaluate_ir(&null_col, None)
                .unwrap()
        ),
        vec![true, true, true]
    );
    assert_eq!(
        bools(
            &PhysicalPredicateKind::compile_ir(&IrType::Null, &ValuePredicate::IsNotNull, false)
                .unwrap()
                .evaluate_ir(&null_col, None)
                .unwrap()
        ),
        vec![false, false, false]
    );
    assert_eq!(
        bools(
            &PhysicalPredicateKind::compile_ir(&IrType::Null, &ValuePredicate::IsNotNull, true)
                .unwrap()
                .evaluate_ir(&null_col, None)
                .unwrap()
        ),
        vec![true, true, true]
    );

    let i8_col = lanes(&[Some(1i8), None, Some(2)], IrType::Int8);
    let ood_or_null = PhysicalPredicateKind::compile_ir(
        &IrType::Int8,
        &ValuePredicate::Eq(ScalarValue::Int32(999)),
        true,
    )
    .unwrap();
    assert!(ood_or_null.passes_null());
    let ancestor3 = bits([true, true, false]);
    assert_eq!(
        bools(
            &ood_or_null
                .evaluate_ir(&i8_col, Some(ancestor3.mask()))
                .unwrap()
        ),
        vec![false, true, true]
    );

    // Sliced column (offset > 0), empty column (len == 0), and dict value+key+ancestor NULLs.
    let sliced = col_i64.slice(1, 3).unwrap();
    assert_eq!(
        bools(&strict.evaluate_ir(&sliced, None).unwrap()),
        vec![false, true, true]
    );
    let empty = col_i64.slice(0, 0).unwrap();
    assert_eq!(
        bools(&strict.evaluate_ir(&empty, None).unwrap()),
        Vec::<bool>::new()
    );

    let dict_vals_with_null = SharedDict::new(strings(&[Some("Seoul"), None]));
    let dict_keys_2 = DictKeys::U32(IrBuf::from_vec(vec![0u32, 1, 0, 0]));
    let dict_col_2 = IrColumn::from_dict(
        par1_ir::column::Dictionary::try_new(dict_keys_2, dict_vals_with_null, 0, 4).unwrap(),
        Validity::from_bit_buf(bits([true, true, false, true])),
    )
    .unwrap();
    let dict_ancestor = bits([true, true, true, false]);
    assert_eq!(
        bools(
            &dict_cond
                .evaluate_ir(&dict_col_2, Some(dict_ancestor.mask()))
                .unwrap()
        ),
        vec![true, false, false, false]
    );
}

#[test]
fn compiled_condition_rejects_mismatched_types_and_lengths() {
    use par1_format::errors::ParquetErrorKind;
    use par1_ir::schema::IntervalUnit;

    // Incompatible predicate scalar for column type.
    let err = PhysicalPredicateKind::compile_ir(
        &IrType::Int32,
        &ValuePredicate::StartsWith(Bytes::from_static(b"a")),
        false,
    )
    .unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));

    // Non-nullability predicate on nested struct or DayTime interval type.
    let struct_ty = IrType::Struct(Box::new([IrField::new("x", IrType::Int32, true)]));
    let err = PhysicalPredicateKind::compile_ir(
        &struct_ty,
        &ValuePredicate::Eq(ScalarValue::Int32(1)),
        false,
    )
    .unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));

    let err = PhysicalPredicateKind::compile_ir(
        &IrType::Interval(IntervalUnit::DayTime),
        &ValuePredicate::Eq(ScalarValue::Int32(1)),
        false,
    )
    .unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));

    // Mismatched column layout at evaluation time.
    let i64_cond = PhysicalPredicateKind::compile_ir(
        &IrType::Int64,
        &ValuePredicate::Eq(ScalarValue::Int64(1)),
        false,
    )
    .unwrap();
    let utf8_col = strings(&[Some("a")]);
    assert!(i64_cond.evaluate_ir(&utf8_col, None).is_err());

    // Mismatched ancestor validity length returns InvalidInput.
    let i64_col = lanes(&[Some(1i64), Some(2)], IrType::Int64);
    let short_ancestor = bits([true]);
    let err = i64_cond
        .evaluate_ir(&i64_col, Some(short_ancestor.mask()))
        .unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
}

#[test]
fn bbox_intersects_compile_caps_validation_and_intersect() {
    use par1_format::geospatial::BoundingBox;

    let (descr, mapping) = make_schema(vec![
        prim(
            "geom",
            Repetition::OPTIONAL,
            PhysicalType::BYTE_ARRAY,
            Some(LogicalType::geometry(None)),
            None,
            None,
            None,
        ),
        prim(
            "geog",
            Repetition::OPTIONAL,
            PhysicalType::BYTE_ARRAY,
            Some(LogicalType::geography(None, None)),
            None,
            None,
            None,
        ),
        prim(
            "bin",
            Repetition::OPTIONAL,
            PhysicalType::BYTE_ARRAY,
            None,
            None,
            None,
            None,
        ),
        prim(
            "str",
            Repetition::OPTIONAL,
            PhysicalType::BYTE_ARRAY,
            Some(LogicalType::String),
            None,
            None,
            None,
        ),
        prim(
            "num",
            Repetition::OPTIONAL,
            PhysicalType::INT32,
            None,
            None,
            None,
            None,
        ),
        prim(
            "flba",
            Repetition::OPTIONAL,
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            None,
            None,
            Some(16),
            None,
        ),
    ]);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        utf8_replace: false,
        virtual_columns: &[],
        semantics: crate::settings::PredicateSemantics::new(),
    };

    let q1 = BoundingBox::new(0.0, 10.0, 0.0, 10.0);
    let q2 = BoundingBox::new(20.0, 30.0, 20.0, 30.0);

    // Geometry: geo_bbox = true, stats_order/stats_eq/bloom = false, kind = Geometry.
    let t_geom = resolve_target(&ctx, &col("geom")).unwrap();
    let c_geom = compile_pred(
        &t_geom,
        descr.column(0),
        false,
        &ValuePredicate::BboxIntersects(q1),
        false,
    )
    .unwrap();
    assert_eq!(
        c_geom.caps,
        PruningCapabilities {
            geo_bbox: true,
            ..PruningCapabilities::NONE
        }
    );
    assert!(matches!(
        c_geom.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::BboxIntersects {
                bbox,
                kind: par1_ir::geospatial::GeospatialKind::Geometry,
            }),
            null_allowed: false,
        } if bbox == q1
    ));

    // Geography: geo_bbox = true, kind = Geography.
    let t_geog = resolve_target(&ctx, &col("geog")).unwrap();
    let c_geog = compile_pred(
        &t_geog,
        descr.column(1),
        false,
        &ValuePredicate::BboxIntersects(q1),
        false,
    )
    .unwrap();
    assert_eq!(
        c_geog.caps,
        PruningCapabilities {
            geo_bbox: true,
            ..PruningCapabilities::NONE
        }
    );
    assert!(matches!(
        c_geog.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::BboxIntersects {
                kind: par1_ir::geospatial::GeospatialKind::Geography,
                ..
            }),
            ..
        }
    ));

    // Plain unannotated Binary without geospatial metadata fails with InvalidInput.
    let t_bin = resolve_target(&ctx, &col("bin")).unwrap();
    let err_bin = compile_pred(
        &t_bin,
        descr.column(2),
        false,
        &ValuePredicate::BboxIntersects(q1),
        false,
    )
    .unwrap_err();
    assert!(
        matches!(
            err_bin.kind(),
            par1_format::errors::ParquetErrorKind::InvalidInput(_)
        ),
        "unannotated plain binary: {err_bin}"
    );

    // Plain Binary with resolved geospatial type (from embedded ARROW:schema or
    // requested schema) compiles for row-level eval with geo_bbox = false and exact
    // planar/geodesic semantics.
    let mut t_bin_geom = t_bin.clone();
    t_bin_geom.data_type = IrType::geometry(None);
    let c_bin_geom = compile_pred(
        &t_bin_geom,
        descr.column(2),
        false,
        &ValuePredicate::BboxIntersects(q1),
        false,
    )
    .unwrap();
    assert_eq!(c_bin_geom.caps, PruningCapabilities::NONE);
    assert!(matches!(
        c_bin_geom.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::BboxIntersects {
                kind: par1_ir::geospatial::GeospatialKind::Geometry,
                ..
            }),
            ..
        }
    ));

    let mut t_bin_geog = t_bin.clone();
    t_bin_geog.data_type = IrType::geography(None, None);
    let c_bin_geog = compile_pred(
        &t_bin_geog,
        descr.column(2),
        false,
        &ValuePredicate::BboxIntersects(q1),
        false,
    )
    .unwrap();
    assert_eq!(c_bin_geog.caps, PruningCapabilities::NONE);
    assert!(matches!(
        c_bin_geog.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::BboxIntersects {
                kind: par1_ir::geospatial::GeospatialKind::Geography,
                ..
            }),
            ..
        }
    ));

    // Native GEOMETRY/GEOGRAPHY requested as plain Binary still compiles with
    // authoritative native semantics and geo_bbox pruning enabled.
    let mut t_geog_plain = t_geog.clone();
    t_geog_plain.data_type = IrType::Binary;
    let c_geog_plain = compile_pred(
        &t_geog_plain,
        descr.column(1),
        false,
        &ValuePredicate::BboxIntersects(q1),
        false,
    )
    .unwrap();
    assert!(c_geog_plain.caps.geo_bbox);
    assert!(matches!(
        c_geog_plain.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Bytes(BytesPredicate::BboxIntersects {
                kind: par1_ir::geospatial::GeospatialKind::Geography,
                ..
            }),
            ..
        }
    ));

    // Non-binary columns (Utf8, Int32, FixedSizeBinary) fail with InvalidInput.
    for (name, col_idx) in [("str", 3), ("num", 4), ("flba", 5)] {
        let target = resolve_target(&ctx, &col(name)).unwrap();
        let err = compile_pred(
            &target,
            descr.column(col_idx),
            false,
            &ValuePredicate::BboxIntersects(q1),
            false,
        )
        .unwrap_err();
        assert!(
            matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::InvalidInput(_)
            ),
            "column {name}: {err}"
        );
    }

    // Invalid query bbox fails with InvalidInput.
    for bad in [
        BoundingBox::new(f64::NAN, 1.0, 0.0, 1.0),
        BoundingBox::new(0.0, 1.0, 5.0, 1.0),
        BoundingBox::new(0.0, 1.0, 0.0, 1.0).with_z_range(2.0, 1.0),
    ] {
        let err = compile_pred(
            &t_geom,
            descr.column(0),
            false,
            &ValuePredicate::BboxIntersects(bad),
            false,
        )
        .unwrap_err();
        assert!(matches!(
            err.kind(),
            par1_format::errors::ParquetErrorKind::InvalidInput(_)
        ));
    }

    // Two BboxIntersects on the same leaf MUST NOT intersect into one query box.
    let c_geom2 = compile_pred(
        &t_geom,
        descr.column(0),
        false,
        &ValuePredicate::BboxIntersects(q2),
        false,
    )
    .unwrap();
    assert!(c_geom.intersect_exact(&c_geom2).is_none());

    // IsNull / IsNotNull folding still works and preserves geo_bbox capability.
    let c_geom_or_null = compile_pred(
        &t_geom,
        descr.column(0),
        false,
        &ValuePredicate::BboxIntersects(q1),
        true,
    )
    .unwrap();
    let is_not_null = compile_pred(
        &t_geom,
        descr.column(0),
        false,
        &ValuePredicate::IsNotNull,
        false,
    )
    .unwrap();
    let folded = c_geom_or_null.intersect_exact(&is_not_null).unwrap();
    assert!(!folded.passes_null());
    assert!(folded.caps.geo_bbox);

    let is_null = compile_pred(
        &t_geom,
        descr.column(0),
        false,
        &ValuePredicate::IsNull,
        false,
    )
    .unwrap();
    assert_eq!(
        c_geom.intersect_exact(&is_null).unwrap().kind,
        PhysicalPredicateKind::AlwaysFalse
    );
    assert_eq!(
        c_geom_or_null.intersect_exact(&is_null).unwrap().kind,
        PhysicalPredicateKind::IsNull
    );
}

#[test]
fn float_compare_mode_binding_intersection_and_eval_all_widths() {
    let f16_field = prim(
        "f16",
        Repetition::OPTIONAL,
        PhysicalType::FIXED_LEN_BYTE_ARRAY,
        Some(LogicalType::Float16),
        None,
        Some(2),
        None,
    );
    let f32_field = prim(
        "f32",
        Repetition::OPTIONAL,
        PhysicalType::FLOAT,
        None,
        None,
        None,
        None,
    );
    let f64_field = prim(
        "f64",
        Repetition::OPTIONAL,
        PhysicalType::DOUBLE,
        None,
        None,
        None,
        None,
    );
    let (descr, mapping) = make_schema(vec![f16_field, f32_field, f64_field]);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: Default::default(),
    };
    let t16 = resolve_target(&ctx, &ColumnSelector::Name("f16".into())).unwrap();
    let t32 = resolve_target(&ctx, &ColumnSelector::Name("f32".into())).unwrap();
    let t64 = resolve_target(&ctx, &ColumnSelector::Name("f64".into())).unwrap();

    // 1. Native-width NaN preservation under TotalOrder: sNaN and distinct qNaN payloads
    //    must retain their exact bits (never widened through f64).
    let f16_snan = F16::from_bits(0x7c01);
    let f16_qnan1 = F16::from_bits(0x7e01);
    let f16_qnan2 = F16::from_bits(0x7e02);
    let f16_neg_nan = F16::from_bits(0xfe01);
    let c_f16_snan = compile_pred_with_semantics(
        &t16,
        descr.column(0),
        false,
        FloatOrder::TotalOrder.semantics(),
        &ValuePredicate::Eq(ScalarValue::Bytes(Bytes::copy_from_slice(
            &f16_snan.to_le_bytes(),
        ))),
        false,
    )
    .unwrap();
    assert!(!c_f16_snan.caps.bloom);
    match &c_f16_snan.kind {
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float16(FloatPredicate::Eq(v), FloatOrder::TotalOrder),
            ..
        } => assert_eq!(v.to_bits(), f16_snan.to_bits()),
        other => panic!("expected Float16 TotalOrder Eq(sNaN), got {other:?}"),
    }

    let f32_snan = f32::from_bits(0x7f80_0001);
    let f32_qnan1 = f32::from_bits(0x7fc0_0001);
    let f32_qnan2 = f32::from_bits(0x7fc0_0002);
    let f32_neg_nan = f32::from_bits(0xffc0_0001);
    let c_f32_snan = compile_pred_with_semantics(
        &t32,
        descr.column(1),
        false,
        FloatOrder::TotalOrder.semantics(),
        &ValuePredicate::Eq(ScalarValue::Float32(f32_snan)),
        false,
    )
    .unwrap();
    assert!(!c_f32_snan.caps.bloom);
    match &c_f32_snan.kind {
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float32(FloatPredicate::Eq(v), FloatOrder::TotalOrder),
            ..
        } => assert_eq!(v.to_bits(), f32_snan.to_bits()),
        other => panic!("expected Float32 TotalOrder Eq(sNaN), got {other:?}"),
    }

    let f64_snan = f64::from_bits(0x7ff0_0000_0000_0001);
    let f64_qnan1 = f64::from_bits(0x7ff8_0000_0000_0001);
    let f64_qnan2 = f64::from_bits(0x7ff8_0000_0000_0002);
    let f64_neg_nan = f64::from_bits(0xfff8_0000_0000_0001);

    // TotalOrder IN deduplicates identical NaN bits while keeping distinct payloads.
    let c_f32_in = compile_pred_with_semantics(
        &t32,
        descr.column(1),
        false,
        FloatOrder::TotalOrder.semantics(),
        &ValuePredicate::In(Arc::from([
            ScalarValue::Float32(f32_qnan2),
            ScalarValue::Float32(-0.0),
            ScalarValue::Float32(f32_qnan1),
            ScalarValue::Float32(0.0),
            ScalarValue::Float32(f32_qnan1),
            ScalarValue::Float32(f32_neg_nan),
        ])),
        false,
    )
    .unwrap();
    assert!(!c_f32_in.caps.bloom);
    match &c_f32_in.kind {
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float32(FloatPredicate::In(vs), FloatOrder::TotalOrder),
            ..
        } => {
            let bits: Vec<u32> = vs.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                bits,
                vec![
                    f32_neg_nan.to_bits(),
                    0.0f32.to_bits(),
                    f32_qnan1.to_bits(),
                    f32_qnan2.to_bits(),
                ]
            );
        }
        other => panic!("expected Float32 TotalOrder In, got {other:?}"),
    }

    // Finite Eq / In keeps bloom enabled in all 3 modes.
    for mode in [
        FloatOrder::Ieee,
        FloatOrder::TotalOrder,
        FloatOrder::NanGreatest,
    ] {
        let eq_zero = compile_pred_with_semantics(
            &t64,
            descr.column(2),
            false,
            mode.semantics(),
            &ValuePredicate::Eq(ScalarValue::Float64(-0.0)),
            false,
        )
        .unwrap();
        assert!(
            eq_zero.caps.bloom,
            "finite Eq(-0.0) must keep bloom in {mode:?}"
        );
    }

    // 2. NanGreatest range & set folding.
    let ng_gt_nan = compile_pred_with_semantics(
        &t64,
        descr.column(2),
        false,
        FloatOrder::NanGreatest.semantics(),
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Float64(f64_qnan1), false)),
            upper: None,
        },
        false,
    )
    .unwrap();
    assert_eq!(ng_gt_nan.kind, PhysicalPredicateKind::AlwaysFalse);

    let ng_le_nan = compile_pred_with_semantics(
        &t64,
        descr.column(2),
        false,
        FloatOrder::NanGreatest.semantics(),
        &ValuePredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Float64(f64_neg_nan), true)),
        },
        false,
    )
    .unwrap();
    assert_eq!(ng_le_nan.kind, PhysicalPredicateKind::IsNotNull);

    let ng_ge_nan = compile_pred_with_semantics(
        &t64,
        descr.column(2),
        false,
        FloatOrder::NanGreatest.semantics(),
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Float64(f64_neg_nan), true)),
            upper: None,
        },
        false,
    )
    .unwrap();
    assert!(!ng_ge_nan.caps.bloom);
    assert!(matches!(
        ng_ge_nan.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float64(FloatPredicate::Eq(v), FloatOrder::NanGreatest),
            null_allowed: false,
        } if v.is_nan()
    ));

    let ng_gt_inf = compile_pred_with_semantics(
        &t64,
        descr.column(2),
        false,
        FloatOrder::NanGreatest.semantics(),
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Float64(f64::INFINITY), false)),
            upper: None,
        },
        false,
    )
    .unwrap();
    assert!(matches!(
        ng_gt_inf.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float64(FloatPredicate::Eq(v), FloatOrder::NanGreatest),
            null_allowed: false,
        } if v.is_nan()
    ));

    let ng_lt_nan = compile_pred_with_semantics(
        &t64,
        descr.column(2),
        false,
        FloatOrder::NanGreatest.semantics(),
        &ValuePredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Float64(f64_qnan1), false)),
        },
        false,
    )
    .unwrap();
    assert!(matches!(
        ng_lt_nan.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float64(FloatPredicate::NotEq(v), FloatOrder::NanGreatest),
            null_allowed: false,
        } if v.is_nan()
    ));

    // NanGreatest: In([+qNaN, -qNaN, sNaN]) collapses to Eq(NaN);
    // NotEq(NaN) AND x >= 0.0 merges into bounded Range [0.0, +inf].
    let ng_in_nans = compile_pred_with_semantics(
        &t64,
        descr.column(2),
        false,
        FloatOrder::NanGreatest.semantics(),
        &ValuePredicate::In(Arc::from([
            ScalarValue::Float64(f64_qnan1),
            ScalarValue::Float64(f64_neg_nan),
            ScalarValue::Float64(f64_snan),
        ])),
        false,
    )
    .unwrap();
    assert!(!ng_in_nans.caps.bloom);
    assert!(matches!(
        ng_in_nans.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float64(FloatPredicate::Eq(v), FloatOrder::NanGreatest),
            ..
        } if v.is_nan()
    ));

    let ng_ge_zero = compile_pred_with_semantics(
        &t64,
        descr.column(2),
        false,
        FloatOrder::NanGreatest.semantics(),
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Float64(0.0), true)),
            upper: None,
        },
        false,
    )
    .unwrap();
    let ng_merged = ng_ge_zero.intersect_exact(&ng_lt_nan).unwrap();
    assert_eq!(
        ng_merged.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float64(
                FloatPredicate::Range {
                    lower: Some((0.0, true)),
                    upper: Some((f64::INFINITY, true)),
                },
                FloatOrder::NanGreatest,
            ),
            null_allowed: false,
        }
    );

    // 3. TotalOrder: x > +inf and x < -inf stay non-empty; x >= -inf and x <= +inf
    //    keep their bounds (excluding -NaN and +NaN respectively); unbounded Range folds.
    let to_gt_inf = compile_pred_with_semantics(
        &t64,
        descr.column(2),
        false,
        FloatOrder::TotalOrder.semantics(),
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Float64(f64::INFINITY), false)),
            upper: None,
        },
        false,
    )
    .unwrap();
    assert_eq!(
        to_gt_inf.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float64(
                FloatPredicate::Range {
                    lower: Some((f64::INFINITY, false)),
                    upper: None,
                },
                FloatOrder::TotalOrder,
            ),
            null_allowed: false,
        }
    );

    let to_lt_neg_inf = compile_pred_with_semantics(
        &t64,
        descr.column(2),
        false,
        FloatOrder::TotalOrder.semantics(),
        &ValuePredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Float64(f64::NEG_INFINITY), false)),
        },
        false,
    )
    .unwrap();
    assert_eq!(
        to_lt_neg_inf.kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float64(
                FloatPredicate::Range {
                    lower: None,
                    upper: Some((f64::NEG_INFINITY, false)),
                },
                FloatOrder::TotalOrder,
            ),
            null_allowed: false,
        }
    );

    let to_ge_neg_inf = compile_pred_with_semantics(
        &t64,
        descr.column(2),
        false,
        FloatOrder::TotalOrder.semantics(),
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Float64(f64::NEG_INFINITY), true)),
            upper: None,
        },
        false,
    )
    .unwrap();
    let to_le_pos_inf = compile_pred_with_semantics(
        &t64,
        descr.column(2),
        false,
        FloatOrder::TotalOrder.semantics(),
        &ValuePredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Float64(f64::INFINITY), true)),
        },
        false,
    )
    .unwrap();
    assert_eq!(
        to_ge_neg_inf.intersect_exact(&to_le_pos_inf).unwrap().kind,
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Float64(
                FloatPredicate::Range {
                    lower: Some((f64::NEG_INFINITY, true)),
                    upper: Some((f64::INFINITY, true)),
                },
                FloatOrder::TotalOrder,
            ),
            null_allowed: false,
        }
    );

    let to_unbounded = compile_pred_with_semantics(
        &t64,
        descr.column(2),
        false,
        FloatOrder::TotalOrder.semantics(),
        &ValuePredicate::Range {
            lower: None,
            upper: None,
        },
        false,
    )
    .unwrap();
    assert_eq!(to_unbounded.kind, PhysicalPredicateKind::IsNotNull);

    // 4. Row-level evaluation across f32 and f64 with -NaN, -inf, -0.0, +0.0, +inf, +sNaN, +qNaN1/2.
    let vals32 = vec![
        f32_neg_nan,
        f32::NEG_INFINITY,
        -1.0,
        -0.0,
        0.0,
        42.0,
        f32::INFINITY,
        f32_snan,
        f32_qnan1,
        f32_qnan2,
    ];
    let col32 = IrColumn::from_typed(
        &IrType::Float32,
        IrBuf::from_vec(vals32.clone()),
        0,
        vals32.len(),
        None,
    )
    .unwrap();
    let eval32 = |mode: FloatOrder, pred: ValuePredicate| -> Vec<bool> {
        let compiled = compile_pred_with_semantics(
            &t32,
            descr.column(1),
            false,
            mode.semantics(),
            &pred,
            false,
        )
        .unwrap();
        let mask = filter_column(&col32, None, &compiled).unwrap();
        (0..vals32.len()).map(|i| mask.mask().is_valid(i)).collect()
    };

    // f32 <= 1e38: Ieee excludes all NaNs; TotalOrder keeps -NaN and excludes +NaNs;
    // NanGreatest excludes all NaNs.
    let le_big32 = ValuePredicate::Range {
        lower: None,
        upper: Some((ScalarValue::Float32(1e38), true)),
    };
    assert_eq!(
        eval32(FloatOrder::Ieee, le_big32.clone()),
        vec![
            false, true, true, true, true, true, false, false, false, false
        ]
    );
    assert_eq!(
        eval32(FloatOrder::TotalOrder, le_big32.clone()),
        vec![
            true, true, true, true, true, true, false, false, false, false
        ]
    );
    assert_eq!(
        eval32(FloatOrder::NanGreatest, le_big32),
        vec![
            false, true, true, true, true, true, false, false, false, false
        ]
    );

    // f32 == qnan1: Ieee false everywhere; TotalOrder matches ONLY qnan1; NanGreatest matches ALL NaNs.
    assert_eq!(
        eval32(
            FloatOrder::Ieee,
            ValuePredicate::Eq(ScalarValue::Float32(f32_qnan1))
        ),
        vec![false; 10]
    );
    assert_eq!(
        eval32(
            FloatOrder::TotalOrder,
            ValuePredicate::Eq(ScalarValue::Float32(f32_qnan1))
        ),
        vec![
            false, false, false, false, false, false, false, false, true, false
        ]
    );
    assert_eq!(
        eval32(
            FloatOrder::NanGreatest,
            ValuePredicate::Eq(ScalarValue::Float32(f32_qnan1))
        ),
        vec![
            true, false, false, false, false, false, false, true, true, true
        ]
    );

    // f32 == 0.0: -0.0 and +0.0 both match in all 3 modes.
    for mode in [
        FloatOrder::Ieee,
        FloatOrder::TotalOrder,
        FloatOrder::NanGreatest,
    ] {
        assert_eq!(
            eval32(mode, ValuePredicate::Eq(ScalarValue::Float32(0.0))),
            vec![
                false, false, false, true, true, false, false, false, false, false
            ],
            "Eq(0.0) mismatch in {mode:?}"
        );
    }

    // f64: WHERE f64 <= 1e308 on [42.0, +qNaN1, -NaN, +qNaN2].
    let vals64 = vec![42.0, f64_qnan1, f64_neg_nan, f64_qnan2, -0.0, 0.0];
    let col64 = IrColumn::from_typed(
        &IrType::Float64,
        IrBuf::from_vec(vals64.clone()),
        0,
        vals64.len(),
        None,
    )
    .unwrap();
    let eval64 = |mode: FloatOrder, pred: ValuePredicate| -> Vec<bool> {
        let compiled = compile_pred_with_semantics(
            &t64,
            descr.column(2),
            false,
            mode.semantics(),
            &pred,
            false,
        )
        .unwrap();
        let mask = filter_column(&col64, None, &compiled).unwrap();
        (0..vals64.len()).map(|i| mask.mask().is_valid(i)).collect()
    };
    let le_1e308 = ValuePredicate::Range {
        lower: None,
        upper: Some((ScalarValue::Float64(1e308), true)),
    };
    assert_eq!(
        eval64(FloatOrder::Ieee, le_1e308.clone()),
        vec![true, false, false, false, true, true]
    );
    assert_eq!(
        eval64(FloatOrder::TotalOrder, le_1e308.clone()),
        vec![true, false, true, false, true, true]
    );
    assert_eq!(
        eval64(FloatOrder::NanGreatest, le_1e308),
        vec![true, false, false, false, true, true]
    );
    assert_eq!(
        eval64(
            FloatOrder::TotalOrder,
            ValuePredicate::Eq(ScalarValue::Float64(f64_qnan1))
        ),
        vec![false, true, false, false, false, false]
    );
    assert_eq!(
        eval64(
            FloatOrder::NanGreatest,
            ValuePredicate::Eq(ScalarValue::Float64(f64_qnan1))
        ),
        vec![false, true, true, true, false, false]
    );

    // 5. Exhaustive Float16 check over ALL 65,536 bit patterns under TotalOrder and NanGreatest.
    let all_f16: Vec<F16> = (0u16..=u16::MAX).map(F16::from_bits).collect();
    let all_f16_arr = IrColumn::from_typed(
        &IrType::Float16,
        IrBuf::from_vec((0u16..=u16::MAX).collect()),
        0,
        65536,
        None,
    )
    .unwrap();
    let f16_scalar = |v: F16| ScalarValue::Bytes(Bytes::copy_from_slice(&v.to_le_bytes()));
    let f16_ref_cmp = |a: F16, b: F16, mode: FloatOrder| -> std::cmp::Ordering {
        let norm = |v: F16| if v == F16::ZERO { F16::ZERO } else { v };
        match mode {
            FloatOrder::TotalOrder => norm(a).total_cmp(&norm(b)),
            FloatOrder::NanGreatest => match (a.is_nan(), b.is_nan()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                (false, false) => norm(a).total_cmp(&norm(b)),
            },
            FloatOrder::Ieee => unreachable!(),
        }
    };
    let f16_probes: Vec<ValuePredicate> = vec![
        ValuePredicate::Eq(f16_scalar(F16::NEG_ZERO)),
        ValuePredicate::Eq(f16_scalar(f16_snan)),
        ValuePredicate::Eq(f16_scalar(f16_qnan1)),
        ValuePredicate::NotEq(f16_scalar(f16_qnan1)),
        ValuePredicate::In(Arc::from([
            f16_scalar(F16::ZERO),
            f16_scalar(f16_neg_nan),
            f16_scalar(f16_qnan1),
        ])),
        ValuePredicate::NotIn(Arc::from([
            f16_scalar(F16::NEG_ZERO),
            f16_scalar(f16_qnan2),
        ])),
        ValuePredicate::Range {
            lower: Some((f16_scalar(F16::INFINITY), false)),
            upper: None,
        },
        ValuePredicate::Range {
            lower: None,
            upper: Some((f16_scalar(F16::NEG_INFINITY), false)),
        },
        ValuePredicate::Range {
            lower: Some((f16_scalar(F16::NEG_INFINITY), true)),
            upper: Some((f16_scalar(F16::INFINITY), true)),
        },
        ValuePredicate::Range {
            lower: None,
            upper: Some((f16_scalar(F16::from_f64(10.0)), true)),
        },
        ValuePredicate::Range {
            lower: Some((f16_scalar(F16::from_f64(10.0)), false)),
            upper: None,
        },
        ValuePredicate::Range {
            lower: Some((f16_scalar(f16_neg_nan), true)),
            upper: Some((f16_scalar(f16_qnan1), false)),
        },
        ValuePredicate::Range {
            lower: Some((ScalarValue::Float64(1.0001), true)),
            upper: Some((ScalarValue::Float64(2.001), false)),
        },
    ];
    for mode in [FloatOrder::TotalOrder, FloatOrder::NanGreatest] {
        for pred in &f16_probes {
            let compiled = compile_pred_with_semantics(
                &t16,
                descr.column(0),
                false,
                mode.semantics(),
                pred,
                false,
            )
            .unwrap();
            let actual = filter_column(&all_f16_arr, None, &compiled).unwrap();
            for (i, &v) in all_f16.iter().enumerate() {
                let expected = match pred {
                    ValuePredicate::Eq(ScalarValue::Bytes(b)) => {
                        let rhs = F16::from_le_bytes([b[0], b[1]]);
                        f16_ref_cmp(v, rhs, mode).is_eq()
                    }
                    ValuePredicate::NotEq(ScalarValue::Bytes(b)) => {
                        let rhs = F16::from_le_bytes([b[0], b[1]]);
                        !f16_ref_cmp(v, rhs, mode).is_eq()
                    }
                    ValuePredicate::In(vs) => vs.iter().any(|s| {
                        let ScalarValue::Bytes(b) = s else {
                            unreachable!()
                        };
                        f16_ref_cmp(v, F16::from_le_bytes([b[0], b[1]]), mode).is_eq()
                    }),
                    ValuePredicate::NotIn(vs) => vs.iter().all(|s| {
                        let ScalarValue::Bytes(b) = s else {
                            unreachable!()
                        };
                        !f16_ref_cmp(v, F16::from_le_bytes([b[0], b[1]]), mode).is_eq()
                    }),
                    ValuePredicate::Range { lower, upper } => {
                        let lo_ok = match lower {
                            None => true,
                            Some((ScalarValue::Bytes(b), inc)) => {
                                let ord = f16_ref_cmp(v, F16::from_le_bytes([b[0], b[1]]), mode);
                                if *inc { ord.is_ge() } else { ord.is_gt() }
                            }
                            Some((ScalarValue::Float64(l), inc)) => {
                                if v.is_nan() {
                                    match mode {
                                        FloatOrder::NanGreatest => true,
                                        FloatOrder::TotalOrder => !v.is_sign_negative(),
                                        FloatOrder::Ieee => false,
                                    }
                                } else if *inc {
                                    v.to_f64() >= *l
                                } else {
                                    v.to_f64() > *l
                                }
                            }
                            _ => unreachable!(),
                        };
                        let hi_ok = match upper {
                            None => true,
                            Some((ScalarValue::Bytes(b), inc)) => {
                                let ord = f16_ref_cmp(v, F16::from_le_bytes([b[0], b[1]]), mode);
                                if *inc { ord.is_le() } else { ord.is_lt() }
                            }
                            Some((ScalarValue::Float64(h), inc)) => {
                                if v.is_nan() {
                                    match mode {
                                        FloatOrder::NanGreatest => false,
                                        FloatOrder::TotalOrder => v.is_sign_negative(),
                                        FloatOrder::Ieee => false,
                                    }
                                } else if *inc {
                                    v.to_f64() <= *h
                                } else {
                                    v.to_f64() < *h
                                }
                            }
                            _ => unreachable!(),
                        };
                        lo_ok && hi_ok
                    }
                    _ => unreachable!(),
                };
                assert_eq!(
                    actual.mask().is_valid(i),
                    expected,
                    "f16 0x{:04x} mismatch in {mode:?} for {pred:?} (compiled={:?})",
                    v.to_bits(),
                    compiled.kind
                );
            }
        }
    }
}
