use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use par1_format::errors::ParquetError;
use par1_format::schema::{SchemaDescriptor, Type as SchemaType};
use par1_format::types::{
    ConvertedType, GeometryType, IntType, LogicalType, Repetition, Type as PhysicalType,
};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData as C, Int256, Offsets, Scalar, Values};
use par1_ir::schema::{DataType, Field, FieldMatching, Schema, TimeUnit};
use par1_ir::{Bitmap, IrBatch, IrColumn, IrNulls};

use super::compile::{
    BytesPred, CompileContext, CompiledFilter, CompiledFilters, F16, MS_PER_DAY_I64, OrdPred,
    PruningCapabilities, TypedPredicate, compile_column_predicate, find_struct_leaf,
    resolve_target,
};
use super::eval::{
    eval_batch_evaluator, eval_column as eval_column_predicate, eval_column_evaluator, struct_leaf,
};
use super::*;
use crate::schema::{SchemaMapping, SchemaOptions, parquet_to_requested, parquet_to_schema};
use crate::settings::Projection;

fn make_schema(fields: Vec<SchemaType>) -> (SchemaDescriptor, SchemaMapping) {
    let root = SchemaType::group_builder("schema")
        .with_fields(fields)
        .build()
        .unwrap();
    let descr = SchemaDescriptor::new(root);
    let mapping = parquet_to_schema(&descr, None, &SchemaOptions::default(), None).unwrap();
    (descr, mapping)
}

fn requested_mapping(descr: &SchemaDescriptor, schema: &Schema) -> SchemaMapping {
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

fn bits(values: impl IntoIterator<Item = bool>) -> Bitmap {
    let mut bits = BitBufferBuilder::new(0);
    for value in values {
        bits.append(value);
    }
    bits.finish_bitmap()
}

fn bools(buf: &Bitmap) -> Vec<bool> {
    let mask = buf.mask();
    (0..mask.len()).map(|i| mask.is_valid(i)).collect()
}

fn lanes<T: Scalar + Default>(values: &[Option<T>], data: impl FnOnce(Values<T>) -> C) -> IrColumn {
    let validity = values
        .iter()
        .any(Option::is_none)
        .then(|| IrNulls::from_valid_bits(bits(values.iter().map(Option::is_some))));
    let slots = Values::Owned(values.iter().map(|v| v.unwrap_or_default()).collect());
    IrColumn::new(data(slots), 0, values.len(), validity).unwrap()
}

fn strings(values: &[Option<&str>]) -> IrColumn {
    let mut offsets = vec![0];
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(value.unwrap_or_default().as_bytes());
        offsets.push(i32::try_from(bytes.len()).unwrap());
    }
    let validity = values
        .iter()
        .any(Option::is_none)
        .then(|| IrNulls::from_valid_bits(bits(values.iter().map(Option::is_some))));
    IrColumn::new(
        C::Binary {
            offsets: Offsets::I32(Values::Owned(offsets)),
            values: Values::Owned(bytes),
        },
        0,
        values.len(),
        validity,
    )
    .unwrap()
}

fn eval_dynamic_snapshot(
    column: &IrColumn,
    filter: &CompiledFilter,
    predicate: Option<&ColumnPredicate>,
) -> Result<Bitmap> {
    let Some(snapshot) = filter.compile_dynamic_snapshot(predicate)? else {
        return Ok(bits(std::iter::repeat_n(true, column.len())));
    };
    eval_column_predicate(column, None, &snapshot)
}

// ---------------------------------------------------------------------------
// 1. UInt8 Eq(-1) + null_allowed = true folding & IsNull AND Eq(7, true)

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
        utf8_replace: false,
    };

    // UInt8 Eq(-1), null_allowed = true -> folds to IsNull (NOT AlwaysFalse!).
    let target = resolve_target(&ctx, &ColumnTarget::Name("u".into())).unwrap();
    let compiled_true = compile_column_predicate(
        &target,
        descr.column(0),
        false,
        &ColumnPredicate::Eq(ScalarValue::Int32(-1)),
        true,
    )
    .unwrap();
    assert_eq!(compiled_true.predicate, TypedPredicate::IsNull);
    assert!(compiled_true.passes_null());

    // UInt8 Eq(-1), null_allowed = false -> AlwaysFalse.
    let compiled_false = compile_column_predicate(
        &target,
        descr.column(0),
        false,
        &ColumnPredicate::Eq(ScalarValue::Int32(-1)),
        false,
    )
    .unwrap();
    assert_eq!(compiled_false.predicate, TypedPredicate::AlwaysFalse);
    assert!(!compiled_false.passes_null());

    // Evaluate both against [0, NULL, 255, NULL].
    let arr = lanes(&[Some(0), None, Some(255), None], C::UInt8);
    assert_eq!(
        bools(&eval_column_predicate(&arr, None, &compiled_true).unwrap()),
        vec![false, true, false, true]
    );
    assert_eq!(
        bools(&eval_column_predicate(&arr, None, &compiled_false).unwrap()),
        vec![false, false, false, false]
    );

    // IsNull AND Eq(7, null_allowed = true) -> intersects to IsNull (NOT statically_false!).
    let cfs = CompiledFilters::compile(
        &ctx,
        &[
            Filter::Column {
                target: ColumnTarget::Name("u".into()),
                predicate: ColumnPredicate::IsNull,
                null_allowed: false,
            },
            Filter::Column {
                target: ColumnTarget::Name("u".into()),
                predicate: ColumnPredicate::Eq(ScalarValue::Int32(7)),
                null_allowed: true,
            },
        ],
        FilterOrder::Adaptive,
    )
    .unwrap();
    assert!(!cfs.is_statically_false());
    let merged = cfs.pruning_column_predicates();
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].predicate, TypedPredicate::IsNull);

    // IsNull AND Eq(7, null_allowed = false) -> statically_false!
    let cfs_contra = CompiledFilters::compile(
        &ctx,
        &[
            Filter::Column {
                target: ColumnTarget::Name("u".into()),
                predicate: ColumnPredicate::IsNull,
                null_allowed: false,
            },
            Filter::Column {
                target: ColumnTarget::Name("u".into()),
                predicate: ColumnPredicate::Eq(ScalarValue::Int32(7)),
                null_allowed: false,
            },
        ],
        FilterOrder::Adaptive,
    )
    .unwrap();
    assert!(cfs_contra.is_statically_false());

    // Wrapping narrow-int (INT32 -> UInt8) enables pruning guarded by the exact
    // target domain `(0, 255)` so conforming row groups/pages prune while
    // out-of-domain wrapping files fall back conservatively, and residual
    // evaluation remains exact.
    let eq_7 = compile_column_predicate(
        &target,
        descr.column(0),
        false,
        &ColumnPredicate::Eq(ScalarValue::Int32(7)),
        false,
    )
    .unwrap();
    assert_eq!(
        eq_7.capabilities,
        PruningCapabilities {
            can_prune_stats_order: true,
            can_prune_stats_eq: true,
            can_prune_bloom: true,
            domain_guard: Some((0, 255)),
        }
    );
    let arr2 = lanes(&[Some(0), Some(7), None], C::UInt8);
    assert_eq!(
        bools(&eval_column_predicate(&arr2, None, &eq_7).unwrap()),
        vec![false, true, false]
    );
}

// ---------------------------------------------------------------------------
// 2. Float ±0.0, NaN, and exhaustive Float16 rounding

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
        utf8_replace: false,
    };

    // f64: [-0.0, +0.0, NaN, 5.0, NULL]
    let t64 = resolve_target(&ctx, &ColumnTarget::Name("f64".into())).unwrap();
    let arr64 = lanes(
        &[Some(-0.0), Some(0.0), Some(f64::NAN), Some(5.0), None],
        C::Float64,
    );

    let eval64 = |pred: ColumnPredicate, null_allowed: bool| {
        let c =
            compile_column_predicate(&t64, descr.column(2), false, &pred, null_allowed).unwrap();
        bools(&eval_column_predicate(&arr64, None, &c).unwrap())
    };

    assert_eq!(
        eval64(ColumnPredicate::Eq(ScalarValue::Float64(0.0)), false),
        vec![true, true, false, false, false]
    );
    assert_eq!(
        eval64(ColumnPredicate::Eq(ScalarValue::Float64(f64::NAN)), false),
        vec![false, false, false, false, false]
    );
    assert_eq!(
        eval64(ColumnPredicate::Eq(ScalarValue::Float64(f64::NAN)), true),
        vec![false, false, false, false, true]
    );
    assert_eq!(
        eval64(ColumnPredicate::NotEq(ScalarValue::Float64(5.0)), false),
        vec![true, true, true, false, false]
    );
    assert_eq!(
        eval64(
            ColumnPredicate::NotEq(ScalarValue::Float64(f64::NAN)),
            false
        ),
        vec![true, true, true, true, false]
    );
    // Unbounded Range still rejects NaN!
    assert_eq!(
        eval64(
            ColumnPredicate::Range {
                lower: None,
                upper: None,
            },
            false
        ),
        vec![true, true, false, true, false]
    );
    assert_eq!(
        eval64(
            ColumnPredicate::In(Arc::from([
                ScalarValue::Float64(f64::NAN),
                ScalarValue::Float64(0.0),
            ])),
            false
        ),
        vec![true, true, false, false, false]
    );
    assert_eq!(
        eval64(
            ColumnPredicate::NotIn(Arc::from([
                ScalarValue::Float64(f64::NAN),
                ScalarValue::Float64(0.0),
            ])),
            false
        ),
        vec![false, false, true, true, false]
    );
    assert_eq!(
        eval64(ColumnPredicate::IsNull, false),
        vec![false, false, false, false, true]
    );
    assert_eq!(
        eval64(ColumnPredicate::IsNotNull, false),
        vec![true, true, true, true, false]
    );

    // f32: non-representable f64 folds to the exact bound.
    let t32 = resolve_target(&ctx, &ColumnTarget::Name("f32".into())).unwrap();
    let f32_non_rep = compile_column_predicate(
        &t32,
        descr.column(1),
        false,
        &ColumnPredicate::Eq(ScalarValue::Float64(1.000_000_000_1)),
        true,
    )
    .unwrap();
    assert_eq!(f32_non_rep.predicate, TypedPredicate::IsNull);

    // f16: non-representable f32 Eq folds to AlwaysFalse / IsNull.
    let t16 = resolve_target(&ctx, &ColumnTarget::Name("f16".into())).unwrap();
    let f16_non_rep = compile_column_predicate(
        &t16,
        descr.column(0),
        false,
        &ColumnPredicate::Eq(ScalarValue::Float32(1.0001_f32)),
        false,
    )
    .unwrap();
    assert_eq!(f16_non_rep.predicate, TypedPredicate::AlwaysFalse);

    let f16_non_rep_null = compile_column_predicate(
        &t16,
        descr.column(0),
        false,
        &ColumnPredicate::Eq(ScalarValue::Float32(1.0001_f32)),
        true,
    )
    .unwrap();
    assert_eq!(f16_non_rep_null.predicate, TypedPredicate::IsNull);

    // Exhaustive Float16 Range check against ALL 65,536 f16 bit patterns!
    let all_f16: Vec<F16> = (0u16..=u16::MAX).map(F16::from_bits).collect();
    let all_f16_arr = IrColumn::new(
        C::Float16(Values::Owned((0u16..=u16::MAX).collect())),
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
        let pred = ColumnPredicate::Range {
            lower: lo.map(|(v, inc)| (ScalarValue::Float64(v), inc)),
            upper: hi.map(|(v, inc)| (ScalarValue::Float64(v), inc)),
        };
        let compiled =
            compile_column_predicate(&t16, descr.column(0), false, &pred, false).unwrap();
        let actual = eval_column_predicate(&all_f16_arr, None, &compiled).unwrap();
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
                compiled.predicate
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Utf8Mode::Replace capability guards & post-replacement evaluation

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
        utf8_replace: false,
    };
    let t_strict = resolve_target(&strict_ctx, &ColumnTarget::Name("s".into())).unwrap();
    let range_strict = compile_column_predicate(
        &t_strict,
        descr.column(0),
        false,
        &ColumnPredicate::Range {
            lower: None,
            upper: Some((
                ScalarValue::Bytes(Bytes::from_static("\u{10000}".as_bytes())),
                false,
            )),
        },
        false,
    )
    .unwrap();
    assert!(range_strict.capabilities.can_prune_stats_order);

    // Under Utf8Mode::Replace: order pruning is DISABLED!
    let replace_ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        utf8_replace: true,
    };
    let t_rep = resolve_target(&replace_ctx, &ColumnTarget::Name("s".into())).unwrap();
    let range_rep = compile_column_predicate(
        &t_rep,
        descr.column(0),
        true,
        &ColumnPredicate::Range {
            lower: None,
            upper: Some((
                ScalarValue::Bytes(Bytes::from_static("\u{10000}".as_bytes())),
                false,
            )),
        },
        false,
    )
    .unwrap();
    assert!(!range_rep.capabilities.can_prune_stats_order);
    assert!(!range_rep.capabilities.can_prune_bloom);

    // StartsWith under Replace: order pruning disabled.
    let sw_rep = compile_column_predicate(
        &t_rep,
        descr.column(0),
        true,
        &ColumnPredicate::StartsWith(Bytes::from_static(b"abc")),
        false,
    )
    .unwrap();
    assert!(!sw_rep.capabilities.can_prune_stats_order);
    assert!(!sw_rep.capabilities.can_prune_bloom);

    // Eq("\u{FFFD}") under Replace: ambiguous preimage -> disables stats_eq & bloom!
    let eq_fffd = compile_column_predicate(
        &t_rep,
        descr.column(0),
        true,
        &ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(
            "\u{FFFD}".as_bytes(),
        ))),
        false,
    )
    .unwrap();
    assert!(!eq_fffd.capabilities.can_prune_stats_order);
    assert!(!eq_fffd.capabilities.can_prune_stats_eq);
    assert!(!eq_fffd.capabilities.can_prune_bloom);

    // Eq("abc") under Replace: unique preimage -> stats_eq & bloom remain enabled,
    // while stats_order remains disabled.
    let eq_abc = compile_column_predicate(
        &t_rep,
        descr.column(0),
        true,
        &ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"abc"))),
        false,
    )
    .unwrap();
    assert!(!eq_abc.capabilities.can_prune_stats_order);
    assert!(eq_abc.capabilities.can_prune_stats_eq);
    assert!(eq_abc.capabilities.can_prune_bloom);

    // Residual eval on post-replacement strings: [U+10000, U+FFFD, U+80000] + x < U+10000
    // MUST match the middle U+FFFD row!
    let replaced = strings(&[Some("\u{10000}"), Some("\u{FFFD}"), Some("\u{80000}")]);
    assert_eq!(
        bools(&eval_column_predicate(&replaced, None, &range_rep).unwrap()),
        vec![false, true, false]
    );
}

// ---------------------------------------------------------------------------
// 4. Decimal32/64/128/256 with Int128 & signed BE Bytes (b"" == 0)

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
    let req = Schema::new(vec![
        Field::new("d_ba", DataType::Decimal128(30, 2), true),
        Field::new("d_flba", DataType::Decimal256(60, 4), true),
        Field::new("d_i32", DataType::Decimal32(7, 2), true),
        Field::new("d_i64", DataType::Decimal64(15, 3), true),
    ]);
    let mapping = requested_mapping(&descr, &req);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        utf8_replace: false,
    };

    // Variable-length BYTE_ARRAY DECIMAL disables Bloom pruning!
    let t_ba = resolve_target(&ctx, &ColumnTarget::Name("d_ba".into())).unwrap();
    let eq_empty_zero = compile_column_predicate(
        &t_ba,
        descr.column(0),
        false,
        &ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::new())),
        false,
    )
    .unwrap();
    assert_eq!(
        eq_empty_zero.predicate,
        TypedPredicate::Decimal128(OrdPred::Eq(0))
    );
    assert!(!eq_empty_zero.capabilities.can_prune_bloom);
    assert!(eq_empty_zero.capabilities.can_prune_stats_eq);

    let d128_arr = lanes(&[Some(-128), Some(0), Some(128), None], C::Decimal128);
    assert_eq!(
        bools(&eval_column_predicate(&d128_arr, None, &eq_empty_zero).unwrap()),
        vec![false, true, false, false]
    );

    // Signed BE bytes: [0x80] == -128, [0x00, 0x80] == +128.
    let range_ba = compile_column_predicate(
        &t_ba,
        descr.column(0),
        false,
        &ColumnPredicate::Range {
            lower: Some((ScalarValue::Bytes(Bytes::from_static(&[0x80])), true)),
            upper: Some((ScalarValue::Bytes(Bytes::from_static(&[0x00, 0x80])), false)),
        },
        false,
    )
    .unwrap();
    assert_eq!(
        bools(&eval_column_predicate(&d128_arr, None, &range_ba).unwrap()),
        vec![true, true, false, false]
    );

    // Decimal256 on FLBA: Bloom IS allowed; supports Int128 and 32-byte BE.
    let t_flba = resolve_target(&ctx, &ColumnTarget::Name("d_flba".into())).unwrap();
    let huge = Int256 {
        low: 0,
        high: 1 << 72,
    };
    let eq_256 = compile_column_predicate(
        &t_flba,
        descr.column(1),
        false,
        &ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::copy_from_slice(
            &huge.to_be_bytes(),
        ))),
        false,
    )
    .unwrap();
    assert!(eq_256.capabilities.can_prune_bloom);
    let d256_arr = lanes(&[Some(Int256::ZERO), Some(huge), None], C::Decimal256);
    assert_eq!(
        bools(&eval_column_predicate(&d256_arr, None, &eq_256).unwrap()),
        vec![false, true, false]
    );

    // Decimal32 / Decimal64 with Int128 & empty bytes.
    let t_32 = resolve_target(&ctx, &ColumnTarget::Name("d_i32".into())).unwrap();
    let c32 = compile_column_predicate(
        &t_32,
        descr.column(2),
        false,
        &ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::new())),
        false,
    )
    .unwrap();
    let d32_arr = lanes(&[Some(-1), Some(0), Some(1)], C::Int32);
    assert_eq!(
        bools(&eval_column_predicate(&d32_arr, None, &c32).unwrap()),
        vec![false, true, false]
    );

    let t_64 = resolve_target(&ctx, &ColumnTarget::Name("d_i64".into())).unwrap();
    let c64 = compile_column_predicate(
        &t_64,
        descr.column(3),
        false,
        &ColumnPredicate::Eq(ScalarValue::Int128(-1)),
        false,
    )
    .unwrap();
    let d64_arr = lanes(&[Some(-1), Some(0), Some(1)], C::Int64);
    assert_eq!(
        bools(&eval_column_predicate(&d64_arr, None, &c64).unwrap()),
        vec![true, false, false]
    );
}

// ---------------------------------------------------------------------------
// 5. INT32 DATE -> Date64 (Euclidean day rounding) & INT64 -> Date64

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
    let req = Schema::new(vec![
        Field::new("d_from_i32", DataType::Date64, true),
        Field::new("d_from_i64", DataType::Date64, true),
    ]);
    let mapping = requested_mapping(&descr, &req);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        utf8_replace: false,
    };

    let t_days = resolve_target(&ctx, &ColumnTarget::Name("d_from_i32".into())).unwrap();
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
        C::Int64,
    );

    // Non-multiple of MS_PER_DAY: Eq(-1) folds to AlwaysFalse (or IsNull when null_allowed=true).
    let eq_neg1 = compile_column_predicate(
        &t_days,
        descr.column(0),
        false,
        &ColumnPredicate::Eq(ScalarValue::Int64(-1)),
        true,
    )
    .unwrap();
    assert_eq!(eq_neg1.predicate, TypedPredicate::IsNull);
    assert_eq!(
        bools(&eval_column_predicate(&arr, None, &eq_neg1).unwrap()),
        vec![false, false, false, false, false, true]
    );

    // Exact negative day: Eq(-MS_PER_DAY) -> Date64FromDays(Eq(-1)).
    let eq_day_neg1 = compile_column_predicate(
        &t_days,
        descr.column(0),
        false,
        &ColumnPredicate::Eq(ScalarValue::Int64(-MS_PER_DAY_I64)),
        false,
    )
    .unwrap();
    assert_eq!(
        eq_day_neg1.predicate,
        TypedPredicate::Date64FromDays(OrdPred::Eq(-1))
    );
    assert_eq!(
        bools(&eval_column_predicate(&arr, None, &eq_day_neg1).unwrap()),
        vec![false, true, false, false, false, false]
    );

    // Negative & positive inclusive/exclusive Range checks:
    // Range [-MS_PER_DAY - 1, -1] => days [-1, -1] => Eq(-1)!
    let r1 = compile_column_predicate(
        &t_days,
        descr.column(0),
        false,
        &ColumnPredicate::Range {
            lower: Some((ScalarValue::Int64(-MS_PER_DAY_I64 - 1), true)),
            upper: Some((ScalarValue::Int64(-1), true)),
        },
        false,
    )
    .unwrap();
    assert_eq!(
        r1.predicate,
        TypedPredicate::Date64FromDays(OrdPred::Eq(-1))
    );
    assert_eq!(
        bools(&eval_column_predicate(&arr, None, &r1).unwrap()),
        vec![false, true, false, false, false, false]
    );

    // Range (-MS_PER_DAY, MS_PER_DAY) => days [0, 0] => Eq(0)!
    let r2 = compile_column_predicate(
        &t_days,
        descr.column(0),
        false,
        &ColumnPredicate::Range {
            lower: Some((ScalarValue::Int64(-MS_PER_DAY_I64), false)),
            upper: Some((ScalarValue::Int64(MS_PER_DAY_I64), false)),
        },
        false,
    )
    .unwrap();
    assert_eq!(r2.predicate, TypedPredicate::Date64FromDays(OrdPred::Eq(0)));
    assert_eq!(
        bools(&eval_column_predicate(&arr, None, &r2).unwrap()),
        vec![false, false, true, false, false, false]
    );

    // Range (1, MS_PER_DAY - 1) => empty (lo_day=1 > hi_day=0) => AlwaysFalse!
    let r3 = compile_column_predicate(
        &t_days,
        descr.column(0),
        false,
        &ColumnPredicate::Range {
            lower: Some((ScalarValue::Int64(1), false)),
            upper: Some((ScalarValue::Int64(MS_PER_DAY_I64 - 1), false)),
        },
        false,
    )
    .unwrap();
    assert_eq!(r3.predicate, TypedPredicate::AlwaysFalse);

    // Range [-MS_PER_DAY - 1, 1) => days [-1, 0]!
    let r4 = compile_column_predicate(
        &t_days,
        descr.column(0),
        false,
        &ColumnPredicate::Range {
            lower: Some((ScalarValue::Int64(-MS_PER_DAY_I64 - 1), true)),
            upper: Some((ScalarValue::Int64(1), false)),
        },
        false,
    )
    .unwrap();
    assert_eq!(
        r4.predicate,
        TypedPredicate::Date64FromDays(OrdPred::Range {
            lower: Some(-1),
            upper: Some(0),
        })
    );
    assert_eq!(
        bools(&eval_column_predicate(&arr, None, &r4).unwrap()),
        vec![false, true, true, false, false, false]
    );

    // INT64 -> Date64 identity: Eq(-1) stays Int64(Eq(-1)) and matches -1 ms directly!
    let t_i64 = resolve_target(&ctx, &ColumnTarget::Name("d_from_i64".into())).unwrap();
    let eq_i64 = compile_column_predicate(
        &t_i64,
        descr.column(1),
        false,
        &ColumnPredicate::Eq(ScalarValue::Int64(-1)),
        false,
    )
    .unwrap();
    assert_eq!(eq_i64.predicate, TypedPredicate::Int64(OrdPred::Eq(-1)));
    let arr_ms = lanes(&[Some(-1), Some(0), None], C::Int64);
    assert_eq!(
        bools(&eval_column_predicate(&arr_ms, None, &eq_i64).unwrap()),
        vec![true, false, false]
    );
}

// ---------------------------------------------------------------------------
// 6. LossyTarget / SortOrder::UNDEFINED / BOOLEAN Bloom guards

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
    let opts = SchemaOptions {
        int96_time_unit: TimeUnit::Microsecond,
        ..SchemaOptions::default()
    };
    let mapping = parquet_to_schema(&descr, None, &opts, None).unwrap();
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        utf8_replace: false,
    };

    // BOOLEAN: stats pruning allowed, Bloom pruning disabled.
    let t_b = resolve_target(&ctx, &ColumnTarget::Name("b".into())).unwrap();
    let c_b = compile_column_predicate(
        &t_b,
        descr.column(0),
        false,
        &ColumnPredicate::Eq(ScalarValue::Bool(true)),
        false,
    )
    .unwrap();
    assert!(c_b.capabilities.can_prune_stats_order);
    assert!(c_b.capabilities.can_prune_stats_eq);
    assert!(!c_b.capabilities.can_prune_bloom);

    // INT96 (LossyTarget::Int96BelowUnit): all value pruning disabled.
    let t_96 = resolve_target(&ctx, &ColumnTarget::Name("ts96".into())).unwrap();
    assert!(t_96.lossy.is_some());
    let c_96 = compile_column_predicate(
        &t_96,
        descr.column(1),
        false,
        &ColumnPredicate::Eq(ScalarValue::Int64(100)),
        false,
    )
    .unwrap();
    assert_eq!(c_96.capabilities, PruningCapabilities::NONE);

    // GEOMETRY (SortOrder::UNDEFINED): all value pruning disabled.
    let t_geo = resolve_target(&ctx, &ColumnTarget::Name("geo".into())).unwrap();
    let c_geo = compile_column_predicate(
        &t_geo,
        descr.column(2),
        false,
        &ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"\x01\x02"))),
        false,
    )
    .unwrap();
    assert_eq!(c_geo.capabilities, PruningCapabilities::NONE);
}

// ---------------------------------------------------------------------------
// 7. optional struct s { required int x; } with s = NULL & child slot 0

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
        utf8_replace: false,
    };

    assert_eq!(descr.column(0).max_def_level(), 1);
    assert_eq!(descr.column(0).max_rep_level(), 0);

    // Must detect struct lineage even though max_def <= 1!
    let t = resolve_target(&ctx, &ColumnTarget::Path(vec!["s".into(), "x".into()])).unwrap();
    let mut struct_path = Vec::new();
    assert!(find_struct_leaf(&mapping.fields()[0], t.leaf, &mut struct_path).is_some());
    assert_eq!(struct_path, vec![0]);
    // FieldId resolution also finds the same leaf.
    assert_eq!(resolve_target(&ctx, &ColumnTarget::FieldId(42)).unwrap(), t);

    // Row 1 is null in the parent, even though its child holds a zero.
    let s = IrColumn::new(
        C::Struct(vec![lanes(&[Some(0), Some(0), Some(5)], C::Int32)]),
        0,
        3,
        Some(IrNulls::from_valid_bits(bits([true, false, true]))),
    )
    .unwrap();
    let leaf = struct_leaf(&s, &struct_path).unwrap();
    assert!(leaf.ancestor_mask().is_some());

    // s.x == 0 (null_allowed = false) -> row 1 (s = NULL, slot 0) is FALSE!
    let eq0 = compile_column_predicate(
        &t,
        descr.column(0),
        false,
        &ColumnPredicate::Eq(ScalarValue::Int32(0)),
        false,
    )
    .unwrap();
    assert_eq!(bools(&leaf.eval(&eq0).unwrap()), vec![true, false, false]);

    // s.x IS NULL -> row 1 is TRUE!
    let is_null =
        compile_column_predicate(&t, descr.column(0), false, &ColumnPredicate::IsNull, false)
            .unwrap();
    assert_eq!(
        bools(&leaf.eval(&is_null).unwrap()),
        vec![false, true, false]
    );

    // The child's original storage is unchanged.
    assert!(leaf.column.nulls().is_none());
    let C::Int32(values) = leaf.column.data() else {
        panic!("expected INT32")
    };
    assert_eq!(values.as_slice().unwrap()[1], 0);
}

// ---------------------------------------------------------------------------
// 8. Repeated leaf (max_rep > 0) rejected with InvalidInput at compile time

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
        utf8_replace: false,
    };

    assert!(descr.column(0).max_rep_level() > 0);
    let err = resolve_target(&ctx, &ColumnTarget::Leaf(0)).unwrap_err();
    assert!(
        matches!(err, ParquetError::InvalidInput(ref msg) if msg.contains("Filter::Batch")),
        "expected InvalidInput mentioning Filter::Batch, got {err:?}"
    );
    let err_name = resolve_target(&ctx, &ColumnTarget::Name("items".into())).unwrap_err();
    assert!(matches!(err_name, ParquetError::InvalidInput(_)));
    let err_missing =
        resolve_target(&ctx, &ColumnTarget::Name("does_not_exist".into())).unwrap_err();
    assert!(matches!(err_missing, ParquetError::InvalidInput(_)));

    // All three single-column filter variants reject repeated leaves via CompiledFilters::compile.
    for filter in [
        Filter::Column {
            target: ColumnTarget::Leaf(0),
            predicate: ColumnPredicate::IsNull,
            null_allowed: false,
        },
        Filter::ColumnEval {
            target: ColumnTarget::Leaf(0),
            evaluator: Arc::new(Mod2Eval {
                allow_null: false,
                wrong_len: false,
            }),
        },
        Filter::DynamicColumn {
            target: ColumnTarget::Leaf(0),
            source: Arc::new(StubDynamic {
                gen_num: AtomicU64::new(0),
                pred: None,
            }),
        },
    ] {
        let err = CompiledFilters::compile(&ctx, &[filter], FilterOrder::Adaptive).unwrap_err();
        assert!(matches!(err, ParquetError::InvalidInput(_)));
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
        utf8_replace: false,
    };
    for bad_pred in [
        ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"hi"))),
        ColumnPredicate::StartsWith(Bytes::from_static(b"hi")),
    ] {
        let err = CompiledFilters::compile(
            &i32_ctx,
            &[Filter::Column {
                target: ColumnTarget::Name("n".into()),
                predicate: bad_pred,
                null_allowed: false,
            }],
            FilterOrder::Adaptive,
        )
        .unwrap_err();
        assert!(matches!(err, ParquetError::InvalidInput(_)));
    }
}

// ---------------------------------------------------------------------------
// 9. Dictionary values, opaque callbacks, dynamic predicates, and fixed order

struct Mod2Eval {
    allow_null: bool,
    wrong_len: bool,
}

fn int32_pass(column: &IrColumn, passes: impl Fn(i32) -> bool) -> Result<Bitmap> {
    let C::Int32(values) = column.data() else {
        panic!("expected INT32")
    };
    let values = values.as_slice()?;
    let validity = column.nulls().map(IrNulls::mask);
    Ok(bits((0..column.len()).map(|i| {
        validity.is_none_or(|mask| mask.is_valid(i)) && passes(values[column.offset() + i])
    })))
}

impl IrColumnEvaluator for Mod2Eval {
    fn evaluate(&self, values: &IrColumn, ty: &DataType) -> Result<Bitmap> {
        assert_eq!(*ty, DataType::Int32);
        if self.wrong_len {
            return Ok(bits([true]));
        }
        int32_pass(values, |value| value != 99 && value % 2 == 0)
    }

    fn null_matches(&self) -> bool {
        self.allow_null
    }
}

struct StubDynamic {
    gen_num: AtomicU64,
    pred: Option<ColumnPredicate>,
}

impl DynamicColumnFilter for StubDynamic {
    fn generation(&self) -> u64 {
        self.gen_num.load(Ordering::Relaxed)
    }

    fn current(&self) -> Option<ColumnPredicate> {
        self.pred.clone()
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
    let req = Schema::new(vec![
        Field::new("x", DataType::Int32, true),
        Field::new(
            "s",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ),
    ]);
    let mapping = requested_mapping(&descr, &req);
    let ctx = CompileContext {
        parquet_schema: &descr,
        mapping: &mapping,
        utf8_replace: false,
    };

    // A null key, a null dictionary value, and a null ancestor.
    let t_s = resolve_target(&ctx, &ColumnTarget::Name("s".into())).unwrap();
    let pred_sw = compile_column_predicate(
        &t_s,
        descr.column(1),
        false,
        &ColumnPredicate::StartsWith(Bytes::from_static(b"al")),
        false,
    )
    .unwrap();
    let dict_vals = Arc::new(strings(&[Some("alpha"), Some("beta"), None]));
    let dict_keys = lanes(&[Some(0), Some(1), Some(2), None, Some(0)], C::Int32);
    let dict_arr = IrColumn::new(
        C::Dictionary {
            keys: Box::new(dict_keys),
            values: dict_vals,
        },
        0,
        5,
        None,
    )
    .unwrap();
    let ancestor = bits([true, true, true, true, false]);
    assert_eq!(
        bools(&eval_column_predicate(&dict_arr, Some(ancestor.mask()), &pred_sw).unwrap()),
        vec![true, false, false, false, false]
    );
    let pred_is_null = compile_column_predicate(
        &t_s,
        descr.column(1),
        false,
        &ColumnPredicate::IsNull,
        false,
    )
    .unwrap();
    assert_eq!(
        bools(&eval_column_predicate(&dict_arr, Some(ancestor.mask()), &pred_is_null).unwrap()),
        vec![false, false, true, true, true]
    );

    // The core overrides callback pass bits at logical nulls and checks length.
    let x = lanes(&[Some(2), Some(99), None, Some(4)], C::Int32).into_shared();
    let ancestor_x = bits([true, true, true, false]);
    for (allow_null, expected) in [
        (false, [true, false, false, false]),
        (true, [true, false, true, true]),
    ] {
        let evaluator = Mod2Eval {
            allow_null,
            wrong_len: false,
        };
        let pass = eval_column_evaluator(
            &x,
            &DataType::Int32,
            0,
            4,
            Some(ancestor_x.mask()),
            &evaluator,
        )
        .unwrap();
        assert_eq!(bools(&pass), expected);
    }
    assert!(matches!(
        eval_column_evaluator(
            &x,
            &DataType::Int32,
            0,
            4,
            None,
            &Mod2Eval {
                allow_null: false,
                wrong_len: true
            }
        ),
        Err(ParquetError::InvalidInput(_))
    ));

    let batch = IrBatch::with_schema(
        Schema::new(vec![Field::new("x", DataType::Int32, true)]),
        vec![x.clone_shared().unwrap()],
        4,
    )
    .unwrap();
    let batch_ok = |b: &IrBatch| int32_pass(b.column(0).unwrap(), |i| i >= 4);
    assert_eq!(
        bools(&eval_batch_evaluator(&batch, &batch_ok).unwrap()),
        [false, true, false, true]
    );
    let batch_bad = |_: &IrBatch| Ok(bits([true]));
    assert!(matches!(
        eval_batch_evaluator(&batch, &batch_bad),
        Err(ParquetError::InvalidInput(_))
    ));

    // FilterOrder::Fixed MUST preserve Filter::Batch before Filter::Column and DynamicColumn!
    let dyn_source = Arc::new(StubDynamic {
        gen_num: AtomicU64::new(1),
        pred: Some(ColumnPredicate::Eq(ScalarValue::Int32(2))),
    });
    let compiled = CompiledFilters::compile(
        &ctx,
        &[
            Filter::Batch {
                projection: Projection::names(["x"]),
                evaluator: Arc::new(batch_ok),
            },
            Filter::Column {
                target: ColumnTarget::Name("x".into()),
                predicate: ColumnPredicate::IsNotNull,
                null_allowed: false,
            },
            Filter::DynamicColumn {
                target: ColumnTarget::Name("x".into()),
                source: Arc::clone(&dyn_source) as Arc<dyn DynamicColumnFilter>,
            },
            Filter::ColumnEval {
                target: ColumnTarget::Name("x".into()),
                evaluator: Arc::new(Mod2Eval {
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
        CompiledFilter::Column { id: 1, .. }
    ));
    assert!(matches!(
        compiled.filters()[2],
        CompiledFilter::DynamicColumn { id: 2, .. }
    ));
    if let CompiledFilter::Batch {
        evaluator,
        projection,
        ..
    } = &compiled.filters()[0]
    {
        let batch = IrBatch::new(
            Arc::clone(projection.schema()),
            vec![x.clone_shared().unwrap()],
            4,
        )
        .unwrap();
        assert_eq!(
            bools(&eval_batch_evaluator(&batch, evaluator.as_ref()).unwrap()),
            vec![false, true, false, true]
        );
    } else {
        panic!("expected Batch filter at index 0");
    }
    if let CompiledFilter::ColumnEval {
        evaluator, target, ..
    } = &compiled.filters()[3]
    {
        assert_eq!(
            bools(
                &eval_column_evaluator(&x, &target.data_type, 0, 4, None, evaluator.as_ref())
                    .unwrap()
            ),
            vec![true, false, false, true]
        );
    } else {
        panic!("expected ColumnEval filter at index 3");
    }

    // Dynamic snapshot evaluation: None passes all; Some(Eq(2)) rejects NULLs (no null_allowed).
    assert_eq!(
        bools(&eval_dynamic_snapshot(&x, &compiled.filters()[2], None).unwrap()),
        vec![true, true, true, true]
    );
    assert_eq!(
        bools(
            &eval_dynamic_snapshot(&x, &compiled.filters()[2], dyn_source.current().as_ref())
                .unwrap()
        ),
        vec![true, false, false, false]
    );
    // Dynamic IsNull still passes NULLs!
    assert_eq!(
        bools(
            &eval_dynamic_snapshot(&x, &compiled.filters()[2], Some(&ColumnPredicate::IsNull))
                .unwrap()
        ),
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
        utf8_replace: false,
    };

    let cases: &[(&str, ColumnPredicate)] = &[
        // Bool: exclusive `> true` lower is empty, mismatched upper must still fail.
        (
            "b",
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Bool(true), false)),
                upper: Some((ScalarValue::Int32(1), true)),
            },
        ),
        // UInt8: exclusive `> 255` lower is empty, mismatched upper must still fail.
        (
            "u",
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Int32(255), false)),
                upper: Some((ScalarValue::Bool(true), true)),
            },
        ),
        // Float16: NaN and `> +inf` lowers must still validate mismatched upper.
        (
            "f16",
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Float32(f32::NAN), true)),
                upper: Some((ScalarValue::Bytes(Bytes::from_static(b"bad")), true)),
            },
        ),
        (
            "f16",
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Float64(f64::INFINITY), false)),
                upper: Some((ScalarValue::Bool(false), true)),
            },
        ),
        // Float32: NaN lower must still validate mismatched upper.
        (
            "f32",
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Float32(f32::NAN), true)),
                upper: Some((ScalarValue::Bool(true), true)),
            },
        ),
        // Float64: NaN and `> +inf` lowers must still validate mismatched upper.
        (
            "f64",
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Float64(f64::NAN), true)),
                upper: Some((ScalarValue::Bytes(Bytes::from_static(b"bad")), true)),
            },
        ),
        (
            "f64",
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Float64(f64::INFINITY), false)),
                upper: Some((ScalarValue::Int32(0), true)),
            },
        ),
        // Decimal: out-of-range lower (> i128::MAX) must still validate mismatched upper.
        (
            "d",
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Bytes(Bytes::from(vec![0x01; 33])), true)),
                upper: Some((ScalarValue::Bool(true), true)),
            },
        ),
    ];

    for (col, pred) in cases {
        let target = resolve_target(&ctx, &ColumnTarget::Name((*col).into())).unwrap();
        let err = compile_column_predicate(&target, descr.column(target.leaf), false, pred, false)
            .unwrap_err();
        assert!(
            matches!(err, ParquetError::InvalidInput(_)),
            "column {col}: expected InvalidInput for mismatched upper, got {err:?}"
        );
    }

    // Intersecting `Eq(10)` with `Range [0, 20]` on Int32 keeps `can_prune_bloom = true`.
    let t_i = resolve_target(&ctx, &ColumnTarget::Name("i".into())).unwrap();
    let eq_10 = compile_column_predicate(
        &t_i,
        descr.column(t_i.leaf),
        false,
        &ColumnPredicate::Eq(ScalarValue::Int32(10)),
        false,
    )
    .unwrap();
    let range_0_20 = compile_column_predicate(
        &t_i,
        descr.column(t_i.leaf),
        false,
        &ColumnPredicate::Range {
            lower: Some((ScalarValue::Int32(0), true)),
            upper: Some((ScalarValue::Int32(20), true)),
        },
        false,
    )
    .unwrap();
    let merged = eq_10.intersect(&range_0_20).unwrap();
    assert_eq!(merged.predicate, TypedPredicate::Int32(OrdPred::Eq(10)));
    assert!(merged.capabilities.can_prune_bloom);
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
        utf8_replace: false,
    };

    let t_s = resolve_target(&ctx, &ColumnTarget::Name("s".into())).unwrap();
    let t_b = resolve_target(&ctx, &ColumnTarget::Name("b".into())).unwrap();
    let t_fx = resolve_target(&ctx, &ColumnTarget::Name("fx".into())).unwrap();
    let t_i = resolve_target(&ctx, &ColumnTarget::Name("i".into())).unwrap();

    // Empty Contains / NotContains fold to IsNotNull / AlwaysTrue / AlwaysFalse / IsNull.
    let c_empty = compile_column_predicate(
        &t_s,
        descr.column(t_s.leaf),
        false,
        &ColumnPredicate::Contains(Bytes::new()),
        false,
    )
    .unwrap();
    assert_eq!(c_empty.predicate, TypedPredicate::IsNotNull);

    let nc_empty = compile_column_predicate(
        &t_s,
        descr.column(t_s.leaf),
        false,
        &ColumnPredicate::NotContains(Bytes::new()),
        true,
    )
    .unwrap();
    assert_eq!(nc_empty.predicate, TypedPredicate::IsNull);

    // LIKE '%google%' -> Contains("google") with value pruning disabled.
    let like_contains = compile_column_predicate(
        &t_s,
        descr.column(t_s.leaf),
        false,
        &ColumnPredicate::Like {
            pattern: Bytes::from_static(b"%google%"),
            escape: Some(b'\\'),
            negated: false,
        },
        false,
    )
    .unwrap();
    assert!(matches!(
        like_contains.predicate,
        TypedPredicate::Bytes(BytesPred::Contains(ref c)) if c.needle.as_ref() == b"google"
    ));
    assert_eq!(like_contains.capabilities, PruningCapabilities::NONE);

    // NOT LIKE '%google%' -> NotContains("google") with value pruning disabled.
    let nlike_contains = compile_column_predicate(
        &t_s,
        descr.column(t_s.leaf),
        false,
        &ColumnPredicate::Like {
            pattern: Bytes::from_static(b"%google%"),
            escape: Some(b'\\'),
            negated: true,
        },
        false,
    )
    .unwrap();
    assert!(matches!(
        nlike_contains.predicate,
        TypedPredicate::Bytes(BytesPred::NotContains(ref c)) if c.needle.as_ref() == b"google"
    ));
    assert_eq!(nlike_contains.capabilities, PruningCapabilities::NONE);

    // LIKE 'abc%' lowers to StartsWith with order pruning preserved.
    let like_prefix = compile_column_predicate(
        &t_s,
        descr.column(t_s.leaf),
        false,
        &ColumnPredicate::Like {
            pattern: Bytes::from_static(b"abc%"),
            escape: Some(b'\\'),
            negated: false,
        },
        false,
    )
    .unwrap();
    assert_eq!(
        like_prefix.predicate,
        TypedPredicate::Bytes(BytesPred::StartsWith(Bytes::from_static(b"abc")))
    );
    assert!(like_prefix.capabilities.can_prune_stats_order);

    // LIKE 'exact' lowers to Eq with full eq + order + bloom pruning.
    let like_exact = compile_column_predicate(
        &t_s,
        descr.column(t_s.leaf),
        false,
        &ColumnPredicate::Like {
            pattern: Bytes::from_static(b"exact"),
            escape: Some(b'\\'),
            negated: false,
        },
        false,
    )
    .unwrap();
    assert_eq!(
        like_exact.predicate,
        TypedPredicate::Bytes(BytesPred::Eq(Bytes::from_static(b"exact")))
    );
    assert!(like_exact.capabilities.can_prune_stats_eq);
    assert!(like_exact.capabilities.can_prune_bloom);

    // FixedSizeBinary folds impossible widths.
    let fx_too_long = compile_column_predicate(
        &t_fx,
        descr.column(t_fx.leaf),
        false,
        &ColumnPredicate::Contains(Bytes::from_static(b"12345")),
        false,
    )
    .unwrap();
    assert_eq!(fx_too_long.predicate, TypedPredicate::AlwaysFalse);

    let fx_not_too_long = compile_column_predicate(
        &t_fx,
        descr.column(t_fx.leaf),
        false,
        &ColumnPredicate::NotContains(Bytes::from_static(b"12345")),
        false,
    )
    .unwrap();
    assert_eq!(fx_not_too_long.predicate, TypedPredicate::IsNotNull);

    // Binary allows arbitrary raw bytes in LIKE; UTF-8 rejects invalid UTF-8 pattern.
    assert!(
        compile_column_predicate(
            &t_b,
            descr.column(t_b.leaf),
            false,
            &ColumnPredicate::Like {
                pattern: Bytes::from_static(b"%\xff_%"),
                escape: None,
                negated: false,
            },
            false,
        )
        .is_ok()
    );
    assert!(matches!(
        compile_column_predicate(
            &t_s,
            descr.column(t_s.leaf),
            false,
            &ColumnPredicate::Like {
                pattern: Bytes::from_static(b"%\xff%"),
                escape: Some(b'\\'),
                negated: false,
            },
            false,
        ),
        Err(ParquetError::InvalidInput(_))
    ));

    // Non-bytes columns reject Contains / NotContains / Like.
    for pred in [
        ColumnPredicate::Contains(Bytes::from_static(b"a")),
        ColumnPredicate::NotContains(Bytes::from_static(b"a")),
        ColumnPredicate::Like {
            pattern: Bytes::from_static(b"%a%"),
            escape: Some(b'\\'),
            negated: false,
        },
    ] {
        assert!(matches!(
            compile_column_predicate(&t_i, descr.column(t_i.leaf), false, &pred, false),
            Err(ParquetError::InvalidInput(_))
        ));
    }

    // FixedSizeBinary(4) LIKE lowering & impossible-width folding.
    let fx_like = |pattern: &'static [u8], escape: Option<u8>, negated: bool| {
        compile_column_predicate(
            &t_fx,
            descr.column(t_fx.leaf),
            false,
            &ColumnPredicate::Like {
                pattern: Bytes::from_static(pattern),
                escape,
                negated,
            },
            false,
        )
        .unwrap()
        .predicate
    };
    assert_eq!(
        fx_like(b"abcd", Some(b'\\'), false),
        TypedPredicate::Bytes(BytesPred::Eq(Bytes::from_static(b"abcd")))
    );
    assert_eq!(
        fx_like(b"abc", Some(b'\\'), false),
        TypedPredicate::AlwaysFalse
    );
    assert_eq!(
        fx_like(b"abc", Some(b'\\'), true),
        TypedPredicate::IsNotNull
    );
    assert_eq!(
        fx_like(b"ab%", Some(b'\\'), false),
        TypedPredicate::Bytes(BytesPred::StartsWith(Bytes::from_static(b"ab")))
    );
    assert_eq!(
        fx_like(b"abcde%", Some(b'\\'), false),
        TypedPredicate::AlwaysFalse
    );
    assert_eq!(
        fx_like(b"%cd", Some(b'\\'), false),
        TypedPredicate::Bytes(BytesPred::EndsWith(Bytes::from_static(b"cd")))
    );
    assert_eq!(
        fx_like(b"%abcde", Some(b'\\'), false),
        TypedPredicate::AlwaysFalse
    );
    assert_eq!(fx_like(b"a_b", None, false), TypedPredicate::AlwaysFalse);
    assert_eq!(fx_like(b"a_b", None, true), TypedPredicate::IsNotNull);
    assert!(matches!(
        fx_like(b"a_cd", None, false),
        TypedPredicate::Bytes(BytesPred::Like(_))
    ));
    assert!(matches!(
        fx_like(b"%_%", None, false),
        TypedPredicate::Bytes(BytesPred::Like(_))
    ));
}
