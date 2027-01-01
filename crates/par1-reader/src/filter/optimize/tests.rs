use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, Float64Array, Int32Array, Int64Array, ListArray, RecordBatch, StringArray,
    StructArray,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use par1_arrow::writer::ParquetWriter;
use par1_ir::BitBuilder;
use par1_ir::schema::IrType;

use super::{MAX_FILTER_DEPTH, MAX_FILTER_NODES, check_expr_limits, flatten_and};
use crate::file::ParquetFile;
use crate::filter::bind::{BoundTarget, ColumnUse, FilterBinder};
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::predicate::CompileContext;
use crate::filter::truth::TruthMask;
use crate::filter::{
    Collation, ColumnSelector, FilterExpr, FilterOrder, FloatComparison, PredicateSemantics,
    ScalarValue, ScanFilter, ValuePredicate, col, row_number,
};
use crate::settings::{Columns, OpenOptions, PruningOptions, Rows, Utf8Mode, VirtualColumn};
use crate::{ParquetReader, ScanOptions};

fn field_with_id(name: &str, dt: DataType, nullable: bool, id: i32) -> Field {
    let mut meta = HashMap::new();
    meta.insert("PARQUET:field_id".to_owned(), id.to_string());
    Field::new(name, dt, nullable).with_metadata(meta)
}

fn write_arrow_fixture(batch: &RecordBatch) -> (Bytes, ParquetFile) {
    let mut writer = ParquetWriter::try_new(Vec::new(), batch.schema()).unwrap();
    writer.write(batch).unwrap();
    let (_meta, raw) = writer.finish_into_inner().unwrap();
    let bytes = Bytes::from(raw);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    (bytes, file)
}

fn make_sample_fixture() -> (Bytes, ParquetFile) {
    let city_field = Arc::new(field_with_id("city", DataType::Utf8, true, 101));
    let req_fields = Fields::from(vec![Arc::clone(&city_field)]);
    let item_field = Arc::new(field_with_id("item", DataType::Int32, false, 301));

    let schema = Arc::new(Schema::new(vec![
        field_with_id("id", DataType::Int64, false, 1),
        field_with_id("score", DataType::Int32, true, 2),
        field_with_id("request", DataType::Struct(req_fields.clone()), true, 100),
        field_with_id("tags", DataType::List(Arc::clone(&item_field)), true, 300),
        field_with_id("metric", DataType::Float64, true, 4),
    ]));

    // Rows:
    // 0: id=1, score=Some(95), request=Some({ city: Some("Seoul") }), tags=Some([1, 2]), metric=Some(1.0)
    // 1: id=2, score=None,     request=Some({ city: Some("Busan") }), tags=None,         metric=Some(f64::NAN)
    // 2: id=3, score=Some(50), request=None (struct NULL),            tags=Some([3]),    metric=Some(5.0)
    // 3: id=4, score=Some(80), request=Some({ city: Some("tokyo") }), tags=Some([]),     metric=None
    // 4: id=5, score=None,     request=Some({ city: None }),          tags=None,         metric=Some(10.0)
    let ids: ArrayRef = Arc::new(Int64Array::from(vec![1_i64, 2, 3, 4, 5]));
    let scores: ArrayRef = Arc::new(Int32Array::from(vec![
        Some(95),
        None,
        Some(50),
        Some(80),
        None,
    ]));
    let city: ArrayRef = Arc::new(StringArray::from(vec![
        Some("Seoul"),
        Some("Busan"),
        Some("Seoul"), // masked by parent struct NULL at row 2
        Some("tokyo"),
        None,
    ]));
    let req_nulls = NullBuffer::from(vec![true, true, false, true, true]);
    let request: ArrayRef = Arc::new(StructArray::new(req_fields, vec![city], Some(req_nulls)));

    let tag_values: ArrayRef = Arc::new(Int32Array::from(vec![1_i32, 2, 3]));
    let tag_offsets = OffsetBuffer::new(vec![0_i32, 2, 2, 3, 3, 3].into());
    let tag_nulls = NullBuffer::from(vec![true, false, true, true, false]);
    let tags: ArrayRef = Arc::new(ListArray::new(
        item_field,
        tag_offsets,
        tag_values,
        Some(tag_nulls),
    ));

    let metrics: ArrayRef = Arc::new(Float64Array::from(vec![
        Some(1.0),
        Some(f64::NAN),
        Some(5.0),
        None,
        Some(10.0),
    ]));

    let batch = RecordBatch::try_new(schema, vec![ids, scores, request, tags, metrics]).unwrap();
    write_arrow_fixture(&batch)
}

fn read_ids(bytes: &Bytes, file: &ParquetFile, opts: ScanOptions) -> Vec<i64> {
    let opts = opts.with_columns(Columns::roots([0]));
    let reader: ParquetReader<Bytes> = file.scan(opts).unwrap().into_reader(bytes.clone());
    let mut out = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        out.extend_from_slice(batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    }
    out
}

fn compile_plan(file: &ParquetFile, filters: &[ScanFilter]) -> crate::Result<ScanFilterPlan> {
    let ctl = CompileContext {
        parquet_schema: file.parquet_schema(),
        mapping: file.leaf_mapping().mapping(),
        virtual_columns: &[],
        utf8_replace: file.schema_options().utf8_mode() == Utf8Mode::Replace,
        semantics: PredicateSemantics::new(),
    };
    ScanFilterPlan::compile(&ctl, filters, FilterOrder::Fixed)
}

#[test]
fn enforces_max_depth_and_max_node_budget() {
    let mut deep = FilterExpr::from(col("id").eq(1_i64));
    for _ in 0..MAX_FILTER_DEPTH {
        deep = !deep;
    }
    assert!(check_expr_limits(&deep).is_err());

    let wide = FilterExpr::all((0..=MAX_FILTER_NODES).map(|i| col("id").eq(i as i64)));
    assert!(check_expr_limits(&wide).is_err());

    // Alternating NOT/OR at max legal depth (255) must compile, evaluate, and drop
    // cleanly without overflowing a constrained thread stack.
    let (bytes, file) = make_sample_fixture();
    let handle = std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(move || {
            let mut expr = col("id").eq(3_i64).or(false);
            // 127 pairs of !(OR(expr, FALSE)) => root at 0, leaf at max legal depth 255;
            // odd negation count flips `id == 3` to `id != 3`.
            for _ in 0..127 {
                expr = !(expr.or(false));
            }
            read_ids(&bytes, &file, ScanOptions::new().with_filter(expr))
        })
        .unwrap();
    assert_eq!(handle.join().unwrap(), vec![1, 2, 4, 5]);
}

#[test]
fn flattens_nested_and_singleton_or_and_double_negation() {
    let a = FilterExpr::from(col("a").eq(1_i64));
    let b = FilterExpr::from(col("b").eq(2_i64));
    let wrapped = !!FilterExpr::any([FilterExpr::all([a.clone(), b.clone()])]);
    let mut out = Vec::new();
    flatten_and(&wrapped, &mut out);
    assert_eq!(out, vec![&a, &b]);
}

#[test]
fn truth_mask_satisfies_sql_three_valued_kleene_algebra() {
    // 0 = FALSE, 1 = TRUE, 2 = UNKNOWN (NULL), spanning >64 rows.
    let states_a: Vec<u8> = (0..75_u8).map(|i| i % 3).collect();
    let states_b: Vec<u8> = (0..75_u8).map(|i| (i / 3) % 3).collect();

    let build = |states: &[u8]| {
        let mut val = BitBuilder::new(states.len());
        let mut known = BitBuilder::new(states.len());
        for &s in states {
            val.append(s == 1);
            known.append(s != 2);
        }
        TruthMask::new(val.finish_bit_buf(), Some(known.finish_bit_buf()))
    };

    let mask_a = build(&states_a);
    let mask_b = build(&states_b);

    let not_a = build(&states_a).not().into_selection();
    for (i, &a) in states_a.iter().enumerate() {
        assert_eq!(not_a.mask().is_valid(i), a == 0, "NOT mismatch at {i}");
    }

    let and_ab = mask_a.and(&mask_b);
    let not_and_ab = mask_a.and(&mask_b).not().into_selection();
    let and_sel = and_ab.into_selection();
    for (i, (&a, &b)) in states_a.iter().zip(&states_b).enumerate() {
        let expected = match (a, b) {
            (1, 1) => 1_u8,
            (0, _) | (_, 0) => 0_u8,
            _ => 2_u8,
        };
        assert_eq!(and_sel.mask().is_valid(i), expected == 1);
        assert_eq!(not_and_ab.mask().is_valid(i), expected == 0);
    }

    let or_ab = mask_a.or(&mask_b);
    let not_or_ab = mask_a.or(&mask_b).not().into_selection();
    let or_sel = or_ab.into_selection();
    for (i, (&a, &b)) in states_a.iter().zip(&states_b).enumerate() {
        let expected = match (a, b) {
            (1, _) | (_, 1) => 1_u8,
            (0, 0) => 0_u8,
            _ => 2_u8,
        };
        assert_eq!(or_sel.mask().is_valid(i), expected == 1);
        assert_eq!(not_or_ab.mask().is_valid(i), expected == 0);
    }

    // TruthMask::unknown obeys Kleene laws under NOT, AND, and OR.
    let unk = TruthMask::unknown(75);
    let not_unk = TruthMask::unknown(75).not().into_selection();
    let false_and_unk_not = TruthMask::constant(75, false)
        .and(&unk)
        .not()
        .into_selection();
    let true_or_unk = TruthMask::constant(75, true).or(&unk).into_selection();
    let false_or_unk_not = TruthMask::constant(75, false)
        .or(&unk)
        .not()
        .into_selection();
    for i in 0..75 {
        assert!(!not_unk.mask().is_valid(i));
        assert!(false_and_unk_not.mask().is_valid(i));
        assert!(true_or_unk.mask().is_valid(i));
        assert!(!false_or_unk_not.mask().is_valid(i));
    }
}

#[test]
fn lowers_and_evaluates_pushdown_group_nulls_and_three_valued_exprs() {
    let (bytes, file) = make_sample_fixture();

    // Top-level AND of primitive leaves lowers directly to CompiledFilter::Predicate.
    let leaf_expr = col("score")
        .ge(80_i32)
        .and(!ColumnSelector::path(["request", "city"]).is_null());
    let plan = compile_plan(&file, &[leaf_expr.clone().into()]).unwrap();
    assert_eq!(plan.filters().len(), 2);
    assert!(
        plan.filters()
            .iter()
            .all(|f| matches!(f, CompiledFilter::Predicate { .. }))
    );
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(leaf_expr)),
        vec![1, 4]
    );

    // Group null checks on Struct and List lower to CompiledFilter::Expr.
    for group_expr in [
        !col("request").is_null(),
        !ColumnSelector::path(["request"]).is_null(),
        !ColumnSelector::FieldId(100).is_null(),
    ] {
        let plan = compile_plan(&file, &[group_expr.clone().into()]).unwrap();
        assert_eq!(plan.filters().len(), 1);
        assert!(matches!(plan.filters()[0], CompiledFilter::Expr { .. }));
        assert_eq!(
            read_ids(&bytes, &file, ScanOptions::new().with_filter(group_expr)),
            vec![1, 2, 4, 5]
        );
    }
    assert_eq!(
        read_ids(
            &bytes,
            &file,
            ScanOptions::new().with_filter(FilterExpr::from(col("tags").is_null())),
        ),
        vec![2, 5]
    );

    // Three-valued OR, NOT, nested struct nulls, and virtual columns.
    let or_expr = col("score")
        .ge(90_i32)
        .or(ColumnSelector::path(["request", "city"]).eq("Busan"))
        .or(row_number().eq(3_i64));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(or_expr)),
        vec![1, 2, 4]
    );

    let not_score = !col("score").ge(80_i32);
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(not_score)),
        vec![3]
    );

    // Row 2 has NULL parent struct (`request = None`), so `NOT(request.city = "Seoul")`
    // is UNKNOWN at row 2 and row 4 -> only Busan (2) and tokyo (4) survive.
    let not_city = !ColumnSelector::path(["request", "city"]).eq("Seoul");
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(not_city)),
        vec![2, 4]
    );

    // Named virtual column + physical columns in OR.
    let line_vc = VirtualColumn::row_number_with_offset("line", 10);
    let mixed = col("line")
        .eq(11_i64)
        .or(ColumnSelector::Leaf(1).eq(50_i32))
        .or(ColumnSelector::FieldId(101).eq("tokyo"));
    assert_eq!(
        read_ids(
            &bytes,
            &file,
            ScanOptions::new()
                .with_virtual_column(line_vc)
                .with_filter(mixed),
        ),
        vec![2, 3, 4]
    );
}

#[test]
fn validates_all_branches_and_handles_three_valued_literals_and_unfiltered_groups() {
    let (bytes, file) = make_sample_fixture();

    // Every branch is validated even under TRUE OR <bad> / FALSE AND <bad>.
    assert!(
        file.scan(ScanOptions::new().with_filter(FilterExpr::from(true).or(col("missing").eq(1))))
            .is_err()
    );
    assert!(
        file.scan(
            ScanOptions::new().with_filter(FilterExpr::from(false).and(col("missing").eq(1)))
        )
        .is_err()
    );
    assert!(
        file.scan(ScanOptions::new().with_filter(!col("missing").is_not_null().or_null()),)
            .is_err()
    );

    // Pure three-valued constants: TRUE and NOT(FALSE) keep all rows;
    // FALSE, UNKNOWN, NOT(TRUE), NOT(UNKNOWN), and (FALSE OR UNKNOWN) drop all rows.
    for keep_all in [
        FilterExpr::from(true),
        FilterExpr::all(std::iter::empty::<FilterExpr>()),
        !FilterExpr::from(false),
        !FilterExpr::any(std::iter::empty::<FilterExpr>()),
        FilterExpr::from(false).or(FilterExpr::from(true)),
        FilterExpr::unknown().or(FilterExpr::from(true)),
    ] {
        assert_eq!(
            read_ids(&bytes, &file, ScanOptions::new().with_filter(keep_all)),
            vec![1, 2, 3, 4, 5]
        );
    }

    for drop_all in [
        FilterExpr::from(false),
        FilterExpr::unknown(),
        FilterExpr::any(std::iter::empty::<FilterExpr>()),
        !FilterExpr::from(true),
        !FilterExpr::unknown(),
        !FilterExpr::all(std::iter::empty::<FilterExpr>()),
        !col("score").is_not_null().or_null(),
        FilterExpr::from(false).or(FilterExpr::unknown()),
        !FilterExpr::from(false).or(FilterExpr::unknown()),
    ] {
        // Also verify with pruning disabled so statically_false still excludes filtered groups.
        assert_eq!(
            read_ids(
                &bytes,
                &file,
                ScanOptions::new()
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_filter(drop_all.clone()),
            ),
            Vec::<i64>::new()
        );
        // Unfiltered row groups (`apply_filters = false`) bypass constant FALSE/UNKNOWN.
        let rows = Rows::builder().row_group_unfiltered(0, ..).build();
        assert_eq!(
            read_ids(
                &bytes,
                &file,
                ScanOptions::new().with_rows(rows).with_filter(drop_all),
            ),
            vec![1, 2, 3, 4, 5]
        );
    }

    // UNKNOWN inside OR / AND with a real column follows Kleene algebra.
    let unk_or_id = FilterExpr::unknown().or(col("id").eq(3_i64));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(unk_or_id)),
        vec![3]
    );
    let not_false_and_unk = !(col("id").eq(3_i64).and(FilterExpr::unknown()));
    // At id != 3: FALSE AND UNKNOWN = FALSE -> NOT(FALSE) = TRUE.
    // At id == 3: TRUE AND UNKNOWN = UNKNOWN -> NOT(UNKNOWN) = UNKNOWN -> dropped.
    assert_eq!(
        read_ids(
            &bytes,
            &file,
            ScanOptions::new().with_filter(not_false_and_unk),
        ),
        vec![1, 2, 4, 5]
    );
}

#[test]
fn propagates_predicate_semantics_into_compound_or_and_not_expressions() {
    let (bytes, file) = make_sample_fixture();

    // Scan-level ASCII case-insensitive string + NanGreatest float semantics apply inside OR/NOT.
    let expr = ColumnSelector::path(["request", "city"])
        .eq("TOKYO")
        .or(col("metric").gt(9.0_f64));
    // Default (Binary + IEEE): "tokyo" != "TOKYO", NaN > 9.0 is false -> only row 4 (10.0, id=5).
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(expr.clone())),
        vec![5]
    );
    // With scan-level AsciiCaseInsensitive + NanGreatest: row 1 (NaN > 9.0), row 3 ("tokyo"), row 4 (10.0).
    let semantics = PredicateSemantics::new()
        .with_collation(Collation::AsciiCaseInsensitive)
        .with_float_comparison(FloatComparison::NanGreatest);
    assert_eq!(
        read_ids(
            &bytes,
            &file,
            ScanOptions::new()
                .with_predicate_semantics(semantics)
                .with_filter(expr.clone()),
        ),
        vec![2, 4, 5]
    );

    // `with_default_*` fills unspecified leaf rules while preserving explicit leaf overrides.
    let with_defaults = col("metric")
        .gt(9.0_f64)
        .with_float_comparison(FloatComparison::Ieee)
        .or(ColumnSelector::path(["request", "city"]).eq("TOKYO"))
        .with_default_collation(Collation::AsciiCaseInsensitive)
        .with_default_float_comparison(FloatComparison::NanGreatest);
    // Leaf kept Ieee (so NaN does not match), while city inherited AsciiCaseInsensitive (matches "tokyo").
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(with_defaults)),
        vec![4, 5]
    );

    // `with_*` overrides leaf rules symmetrically with `ColumnPredicate`.
    let overridden = col("metric")
        .gt(9.0_f64)
        .with_float_comparison(FloatComparison::Ieee)
        .or(ColumnSelector::path(["request", "city"]).eq("TOKYO"))
        .with_collation(Collation::AsciiCaseInsensitive)
        .with_float_comparison(FloatComparison::NanGreatest);
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(overridden)),
        vec![2, 4, 5]
    );
}

#[test]
fn filter_value_type_resolves_primitives_virtuals_and_rejects_groups() {
    let (_bytes, file) = make_sample_fixture();
    let line_vc = VirtualColumn::row_number_with_offset("line", 10);
    let vcs = std::slice::from_ref(&line_vc);

    assert_eq!(
        file.filter_value_type(&col("score"), vcs).unwrap(),
        IrType::Int32
    );
    assert_eq!(
        file.filter_value_type(&ColumnSelector::FieldId(101), vcs)
            .unwrap(),
        IrType::Utf8
    );
    assert_eq!(
        file.filter_value_type(&row_number(), vcs).unwrap(),
        IrType::Int64
    );
    assert_eq!(
        file.filter_value_type(&col("line"), vcs).unwrap(),
        IrType::Int64
    );

    // Group columns and repeated leaves fail under value-type lookup.
    assert!(file.filter_value_type(&col("request"), vcs).is_err());
    assert!(file.filter_value_type(&col("tags"), vcs).is_err());
    assert!(
        file.filter_value_type(&ColumnSelector::FieldId(301), vcs)
            .is_err()
    );
    assert_eq!(
        ColumnUse::for_predicate(&ValuePredicate::IsNull),
        ColumnUse::NullCheck
    );
    assert_eq!(
        ColumnUse::for_predicate(&ValuePredicate::Eq(ScalarValue::Int64(1))),
        ColumnUse::Value
    );
    assert!(
        FilterBinder::from_file(&file, vcs)
            .bind(&col("request"), ColumnUse::NullCheck)
            .is_ok()
    );
}

#[test]
fn single_condition_and_compound_expr_bind_identically() {
    let (bytes, file) = make_sample_fixture();

    // Group null checks must behave identically as standalone ColumnPredicate and inside compound FilterExpr.
    for (cond, expected) in [
        (col("request").is_null(), vec![3]),
        (col("request").is_not_null(), vec![1, 2, 4, 5]),
        (ColumnSelector::path(["request"]).is_null(), vec![3]),
        (ColumnSelector::FieldId(100).is_null(), vec![3]),
        (col("tags").is_null(), vec![2, 5]),
    ] {
        let standalone = ScanFilter::from(cond.clone());
        let compound = ScanFilter::from(cond.clone().and(true));

        let plan_single = compile_plan(&file, std::slice::from_ref(&standalone)).unwrap();
        let plan_compound = compile_plan(&file, std::slice::from_ref(&compound)).unwrap();
        assert_eq!(plan_single.filters().len(), 1);
        assert_eq!(plan_compound.filters().len(), 1);
        assert!(matches!(
            plan_single.filters()[0],
            CompiledFilter::Expr { .. }
        ));
        assert!(matches!(
            plan_compound.filters()[0],
            CompiledFilter::Expr { .. }
        ));

        assert_eq!(
            read_ids(&bytes, &file, ScanOptions::new().with_filter(standalone)),
            expected
        );
        assert_eq!(
            read_ids(&bytes, &file, ScanOptions::new().with_filter(compound)),
            expected
        );
    }

    // Parent struct and child leaf sharing the same Parquet field_id:
    // IsNull/IsNotNull are ambiguous on both standalone ColumnPredicate and compound FilterExpr,
    // while value predicates resolve unambiguously to the child leaf on both.
    let child = Arc::new(field_with_id("val", DataType::Int32, true, 77));
    let grp_fields = Fields::from(vec![Arc::clone(&child)]);
    let dup_schema = Arc::new(Schema::new(vec![
        field_with_id("id", DataType::Int64, false, 1),
        field_with_id("wrap", DataType::Struct(grp_fields.clone()), true, 77),
    ]));
    let dup_ids: ArrayRef = Arc::new(Int64Array::from(vec![1_i64, 2, 3]));
    let dup_vals: ArrayRef = Arc::new(Int32Array::from(vec![Some(10), None, Some(20)]));
    let dup_wrap: ArrayRef = Arc::new(StructArray::new(
        grp_fields,
        vec![dup_vals],
        Some(NullBuffer::from(vec![true, true, false])),
    ));
    let dup_batch = RecordBatch::try_new(dup_schema, vec![dup_ids, dup_wrap]).unwrap();
    let (dup_bytes, dup_file) = write_arrow_fixture(&dup_batch);

    for bad_filter in [
        ScanFilter::from(ColumnSelector::FieldId(77).is_null()),
        ScanFilter::from(ColumnSelector::FieldId(77).is_null().and(true)),
        ScanFilter::from(ColumnSelector::FieldId(77).is_not_null()),
        ScanFilter::from(ColumnSelector::FieldId(77).is_not_null().and(true)),
    ] {
        let err = dup_file
            .scan(ScanOptions::new().with_filter(bad_filter))
            .unwrap_err();
        assert!(
            matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::InvalidInput(msg) if msg.contains("ambiguous")
            ),
            "expected ambiguous InvalidInput, got {err:?}"
        );
    }

    for good_filter in [
        ScanFilter::from(ColumnSelector::FieldId(77).eq(10_i32)),
        ScanFilter::from(ColumnSelector::FieldId(77).eq(10_i32).and(true)),
    ] {
        assert_eq!(
            read_ids(
                &dup_bytes,
                &dup_file,
                ScanOptions::new().with_filter(good_filter),
            ),
            vec![1]
        );
    }

    // Offset-aware physical/virtual ambiguity diagnostics match across standalone ColumnPredicate and compound FilterExpr.
    let shifted_vc = VirtualColumn::row_number_with_offset("id", 100);
    for amb in [
        ScanFilter::from(col("id").eq(100_i64)),
        ScanFilter::from(col("id").eq(100_i64).and(true)),
    ] {
        let err = file
            .scan(
                ScanOptions::new()
                    .with_virtual_column(shifted_vc.clone())
                    .with_filter(amb),
            )
            .unwrap_err();
        assert!(
            matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::InvalidInput(msg)
                    if msg.contains("offset 100") && msg.contains("distinct name")
            ),
            "expected offset-aware InvalidInput, got {err:?}"
        );
    }

    // Coexisting top-level Struct and primitive sharing the same name:
    // Value predicates bind the unique primitive leaf (matching Path and FieldId),
    // while IsNull/IsNotNull reject as ambiguous on both standalone ColumnPredicate and compound FilterExpr.
    let mix_city = Arc::new(Field::new("city", DataType::Utf8, true));
    let mix_req_fields = Fields::from(vec![Arc::clone(&mix_city)]);
    let mix_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("request", DataType::Struct(mix_req_fields.clone()), true),
        Field::new("request", DataType::Utf8, true),
    ]));
    let mix_ids: ArrayRef = Arc::new(Int64Array::from(vec![1_i64, 2]));
    let mix_struct: ArrayRef = Arc::new(StructArray::new(
        mix_req_fields,
        vec![Arc::new(StringArray::from(vec![Some("Busan"), None])) as ArrayRef],
        None,
    ));
    let mix_prim: ArrayRef = Arc::new(StringArray::from(vec![Some("Seoul"), Some("Tokyo")]));
    let mix_batch = RecordBatch::try_new(mix_schema, vec![mix_ids, mix_struct, mix_prim]).unwrap();
    let (mix_bytes, mix_file) = write_arrow_fixture(&mix_batch);

    assert_eq!(
        mix_file.filter_value_type(&col("request"), &[]).unwrap(),
        IrType::Utf8
    );
    for value_filter in [
        ScanFilter::from(col("request").eq("Seoul")),
        ScanFilter::from(col("request").eq("Seoul").and(true)),
        ScanFilter::from(ColumnSelector::path(["request"]).eq("Seoul")),
    ] {
        assert_eq!(
            read_ids(
                &mix_bytes,
                &mix_file,
                ScanOptions::new().with_filter(value_filter),
            ),
            vec![1]
        );
    }
    for null_filter in [
        ScanFilter::from(col("request").is_null()),
        ScanFilter::from(col("request").is_null().and(true)),
        ScanFilter::from(ColumnSelector::path(["request"]).is_null()),
    ] {
        let err = mix_file
            .scan(ScanOptions::new().with_filter(null_filter))
            .unwrap_err();
        assert!(
            matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::InvalidInput(msg) if msg.contains("ambiguous")
            ),
            "expected ambiguous InvalidInput, got {err:?}"
        );
    }
}

#[test]
fn constant_folding_is_independent_of_operand_order_and_reads_zero_bytes() {
    let (bytes, file) = make_sample_fixture();

    let count_and_bytes = |expr: FilterExpr| -> (usize, u64) {
        let opts = ScanOptions::new()
            .with_columns(Columns::None)
            .with_filter(expr);
        let mut reader: ParquetReader<Bytes> = file.scan(opts).unwrap().into_reader(bytes.clone());
        let mut rows = 0usize;
        for batch in &mut reader {
            rows += batch.unwrap().num_rows();
        }
        (rows, reader.metrics().compressed_bytes_consumed)
    };

    // Dominating TRUE in OR and dominating FALSE in AND fold in either operand order with 0 bytes read.
    for expr in [
        FilterExpr::from(true).or(col("score").ge(80_i32)),
        col("score").ge(80_i32).or(true),
        !(FilterExpr::from(false).and(col("score").ge(80_i32))),
        !(col("score").ge(80_i32).and(false)),
    ] {
        assert_eq!(count_and_bytes(expr), (5, 0));
    }

    for expr in [
        FilterExpr::from(false).and(col("score").ge(80_i32)),
        col("score").ge(80_i32).and(false),
        !(FilterExpr::from(true).or(col("score").ge(80_i32))),
        !(col("score").ge(80_i32).or(true)),
    ] {
        assert_eq!(count_and_bytes(expr), (0, 0));
    }

    // Unreachable invalid branches are still validated regardless of operand order.
    for bad in [
        col("missing").eq(1_i32).or(true),
        !(col("missing").eq(1_i32).and(false)),
        col("missing").eq(1_i32).and(false),
    ] {
        assert!(file.scan(ScanOptions::new().with_filter(bad)).is_err());
    }

    // SQL UNKNOWN does not fold a dynamic sibling to a constant (needed for NOT).
    for expr in [
        !(col("id").eq(3_i64).and(FilterExpr::unknown())),
        !(FilterExpr::unknown().and(col("id").eq(3_i64))),
    ] {
        assert_eq!(
            read_ids(&bytes, &file, ScanOptions::new().with_filter(expr)),
            vec![1, 2, 4, 5]
        );
    }
    for expr in [
        col("id").eq(3_i64).or(FilterExpr::unknown()),
        FilterExpr::unknown().or(col("id").eq(3_i64)),
    ] {
        assert_eq!(
            read_ids(&bytes, &file, ScanOptions::new().with_filter(expr)),
            vec![3]
        );
    }
}
#[test]
fn same_column_or_and_invertible_not_push_down_to_native_predicates() {
    let (bytes, file) = make_sample_fixture();

    // Same-column equality OR merges into a single native `In` predicate.
    let eq_or = col("score").eq(50_i32).or(col("score").eq(95_i32));
    let plan = compile_plan(&file, &[eq_or.clone().into()]).unwrap();
    assert_eq!(plan.filters().len(), 1);
    assert!(matches!(
        plan.filters()[0],
        CompiledFilter::Predicate { .. }
    ));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(eq_or)),
        vec![1, 3]
    );

    // Same-column `x == 50 OR x IS NULL` merges into a single `Eq(..., null_allowed = true)`.
    let eq_or_null = col("score").eq(50_i32).or(col("score").is_null());
    let plan_null = compile_plan(&file, &[eq_or_null.clone().into()]).unwrap();
    assert_eq!(plan_null.filters().len(), 1);
    assert!(matches!(
        plan_null.filters()[0],
        CompiledFilter::Predicate { .. }
    ));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(eq_or_null)),
        vec![2, 3, 5]
    );

    // Discrete adjacent ranges merge to `IsNotNull`, preserving 3VL UNKNOWN under NOT.
    let adjacent = col("score").le(10_i32).or(col("score").ge(11_i32));
    let plan_adj = compile_plan(&file, &[adjacent.clone().into()]).unwrap();
    assert_eq!(plan_adj.filters().len(), 1);
    assert!(matches!(
        plan_adj.filters()[0],
        CompiledFilter::Predicate { .. }
    ));
    assert_eq!(
        read_ids(
            &bytes,
            &file,
            ScanOptions::new().with_filter(adjacent.clone())
        ),
        vec![1, 3, 4]
    );
    // `NOT(score <= 10 OR score >= 11)`: non-null rows are FALSE, NULL rows remain UNKNOWN.
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(!adjacent)),
        Vec::<i64>::new()
    );
    // `NOT(score == 50 OR score IS NULL)`: NULL rows are TRUE -> NOT(TRUE) = FALSE; 80 and 95 pass.
    assert_eq!(
        read_ids(
            &bytes,
            &file,
            ScanOptions::new().with_filter(!(col("score").eq(50_i32).or(col("score").is_null()))),
        ),
        vec![1, 4]
    );

    // Invertible integer NOT pushes down directly to a native `Pred`.
    let not_int = !col("score").ge(80_i32);
    let plan_not_int = compile_plan(&file, &[not_int.clone().into()]).unwrap();
    assert_eq!(plan_not_int.filters().len(), 1);
    assert!(matches!(
        plan_not_int.filters()[0],
        CompiledFilter::Predicate { .. }
    ));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(not_int)),
        vec![3]
    );

    // IEEE float NOT(Range) must NOT invert into `<` because NaN fails `>= 5.0`
    // (making NOT(NaN >= 5.0) = TRUE) whereas NaN also fails `< 5.0`.
    let not_ieee = !col("metric").ge(5.0_f64);
    let plan_ieee = compile_plan(&file, &[not_ieee.clone().into()]).unwrap();
    assert_eq!(plan_ieee.filters().len(), 1);
    assert!(matches!(
        plan_ieee.filters()[0],
        CompiledFilter::Expr { .. }
    ));
    // Rows: 0 (1.0), 1 (NaN -> TRUE!), 2 (5.0 -> FALSE), 3 (NULL -> UNKNOWN), 4 (10.0 -> FALSE).
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(not_ieee)),
        vec![1, 2]
    );

    // Under NanGreatest (total order), NOT(Range) pushes down cleanly to native `Pred`,
    // and NaN >= 5.0 is TRUE so NOT(NaN >= 5.0) is FALSE (only 1.0 survives).
    let not_nan_greatest = !col("metric")
        .ge(5.0_f64)
        .with_float_comparison(FloatComparison::NanGreatest);
    let plan_ng = compile_plan(&file, &[not_nan_greatest.clone().into()]).unwrap();
    assert_eq!(plan_ng.filters().len(), 1);
    assert!(matches!(
        plan_ng.filters()[0],
        CompiledFilter::Predicate { .. }
    ));
    assert_eq!(
        read_ids(
            &bytes,
            &file,
            ScanOptions::new().with_filter(not_nan_greatest),
        ),
        vec![1]
    );

    // Same-target virtual OR pushes down to a single native `VirtualPredicate`.
    let virt_or = crate::filter::row_group_index()
        .eq(0_i64)
        .or(crate::filter::row_group_index().eq(2_i64));
    let plan_virt = compile_plan(&file, &[virt_or.into()]).unwrap();
    assert_eq!(plan_virt.filters().len(), 1);
    assert!(matches!(
        plan_virt.filters()[0],
        CompiledFilter::VirtualPredicate { .. }
    ));
}

#[test]
fn large_or_disjunctions_and_in_range_merge_without_quadratic_blowup() {
    let (_bytes, file) = make_sample_fixture();
    let ctl = CompileContext {
        parquet_schema: file.parquet_schema(),
        mapping: file.leaf_mapping().mapping(),
        virtual_columns: &[],
        utf8_replace: false,
        semantics: PredicateSemantics::new(),
    };

    // 4,096 Eq OR disjuncts collapse into a single CompiledFilter::Predicate(In(..)).
    let eq_or = FilterExpr::any((0_i64..4_096).map(|v| col("id").eq(v)));
    let plan_eq = ScanFilterPlan::compile(&ctl, &[eq_or.into()], FilterOrder::Adaptive).unwrap();
    assert_eq!(plan_eq.filters().len(), 1);
    assert!(matches!(
        plan_eq.filters()[0],
        CompiledFilter::Predicate { .. }
    ));

    // 4,096 disjoint Range OR disjuncts compile quickly without merging.
    let disjoint_ranges =
        FilterExpr::any((0_i64..4_096).map(|v| col("id").between(v * 3, v * 3 + 1)));
    let plan_ranges =
        ScanFilterPlan::compile(&ctl, &[disjoint_ranges.into()], FilterOrder::Adaptive).unwrap();
    assert_eq!(plan_ranges.filters().len(), 1);

    // Adjacent ranges bridged by a single point (`id <= 5 OR id = 6 OR id >= 7`) fold to IsNotNull.
    let bridged = col("id")
        .le(5_i64)
        .or(col("id").eq(6_i64))
        .or(col("id").ge(7_i64));
    let plan_bridged =
        ScanFilterPlan::compile(&ctl, &[bridged.into()], FilterOrder::Adaptive).unwrap();
    assert_eq!(plan_bridged.filters().len(), 1);
    assert!(matches!(
        &plan_bridged.filters()[0],
        CompiledFilter::Predicate { pred, .. } if matches!(pred.kind, crate::filter::predicate::PhysicalPredicateKind::IsNotNull)
    ));

    // `id IN (0..4096) OR id >= 4096` collapses into a single half-open Range `id >= 0`.
    let in_range_expr = col("id").is_in(0_i64..4_096).or(col("id").ge(4_096_i64));
    let plan_in_range =
        ScanFilterPlan::compile(&ctl, &[in_range_expr.into()], FilterOrder::Adaptive).unwrap();
    assert_eq!(plan_in_range.filters().len(), 1);
    assert!(matches!(
        &plan_in_range.filters()[0],
        CompiledFilter::Predicate { pred, .. } if matches!(
            pred.kind,
            crate::filter::predicate::PhysicalPredicateKind::Value {
                pred: crate::filter::predicate::TypedPredicate::Int64(
                    crate::filter::predicate::OrdPredicate::Range { lower: Some(0), upper: None }
                ),
                ..
            }
        )
    ));
}
#[test]
fn simplify_and_merges_ranges_before_or_and_preserves_three_valued_not() {
    use arrow_array::{Decimal128Array, Int8Array};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("price", DataType::Decimal128(7, 2), true),
        Field::new("tiny", DataType::Int8, true),
        Field::new("tag", DataType::Utf8, true),
        Field::new("f", DataType::Float64, true),
    ]));
    // Rows:
    // 0: id=1, price=Some(49.99),  tiny=Some(-128), tag=Some("abc"), f=Some(1.0)
    // 1: id=2, price=Some(50.00),  tiny=Some(0),    tag=Some("ab"),  f=Some(f64::NAN)
    // 2: id=3, price=Some(125.00), tiny=Some(127),  tag=Some("a"),   f=Some(5.0)
    // 3: id=4, price=Some(200.00), tiny=None,       tag=Some("b"),   f=None
    // 4: id=5, price=Some(200.01), tiny=Some(10),   tag=None,        f=Some(10.0)
    // 5: id=6, price=None,         tiny=Some(11),   tag=Some("az"),  f=Some(15.0)
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1_i64, 2, 3, 4, 5, 6])),
            Arc::new(
                Decimal128Array::from(vec![
                    Some(4_999),
                    Some(5_000),
                    Some(12_500),
                    Some(20_000),
                    Some(20_001),
                    None,
                ])
                .with_precision_and_scale(7, 2)
                .unwrap(),
            ),
            Arc::new(Int8Array::from(vec![
                Some(-128),
                Some(0),
                Some(127),
                None,
                Some(10),
                Some(11),
            ])),
            Arc::new(StringArray::from(vec![
                Some("abc"),
                Some("ab"),
                Some("a"),
                Some("b"),
                None,
                Some("az"),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(1.0),
                Some(f64::NAN),
                Some(5.0),
                None,
                Some(10.0),
                Some(15.0),
            ])),
        ],
    )
    .unwrap();
    let (bytes, file) = write_arrow_fixture(&batch);

    // 1. Overlapping/adjacent AND range branches under OR collapse to a single native Range Pred:
    //    (price >= 100.00 AND price <= 150.00) OR (price >= 50.00 AND price <= 100.00)
    //    OR (price >= 150.00 AND price <= 200.00) => price BETWEEN 50.00 AND 200.00.
    let q13_like = (col("price")
        .ge(10_000_i128)
        .and(col("price").le(15_000_i128)))
    .or(col("price")
        .ge(5_000_i128)
        .and(col("price").le(10_000_i128)))
    .or(col("price")
        .ge(15_000_i128)
        .and(col("price").le(20_000_i128)));
    let plan = compile_plan(&file, &[ScanFilter::Expr(q13_like.clone())]).unwrap();
    assert_eq!(plan.filters().len(), 1);
    assert!(
        matches!(plan.filters()[0], CompiledFilter::Predicate { .. }),
        "expected single native Pred, got {:?}",
        plan.filters()[0]
    );
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(q13_like)),
        vec![2, 3, 4]
    );

    // 2. Virtual `row_number()` AND-under-OR collapses to a single `VirtualPredicate`.
    let virt_or = (row_number().ge(2_i64).and(row_number().le(3_i64)))
        .or(row_number().ge(0_i64).and(row_number().le(1_i64)));
    let vplan = compile_plan(&file, &[ScanFilter::Expr(virt_or.clone())]).unwrap();
    assert_eq!(vplan.filters().len(), 1);
    assert!(matches!(
        vplan.filters()[0],
        CompiledFilter::VirtualPredicate { .. }
    ));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(virt_or)),
        vec![1, 2, 3, 4]
    );

    // 3. Exact 3VL under NOT for same-column empty intersection:
    //    `NOT(tiny < 0 AND tiny > 1)`: non-null -> NOT(FALSE) = TRUE, NULL -> NOT(UNKNOWN) = UNKNOWN!
    let not_contra = !(col("tiny").lt(0_i32).and(col("tiny").gt(1_i32)));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(not_contra)),
        vec![1, 2, 3, 5, 6]
    );

    // 4. Exact 3VL under NOT for full discrete domain intersection:
    //    `NOT(tiny >= -128 AND tiny <= 127)`: non-null -> NOT(TRUE) = FALSE, NULL -> NOT(UNKNOWN) = UNKNOWN!
    let not_full = !(col("tiny").ge(-128_i32).and(col("tiny").le(127_i32)));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(not_full)),
        Vec::<i64>::new()
    );

    // 5. `NOT(tiny IS NOT NULL AND tiny > 10)`:
    //    tiny=NULL -> NOT(FALSE AND UNKNOWN) = NOT(FALSE) = TRUE (row 4 passes!);
    //    tiny=127,11 -> NOT(TRUE AND TRUE) = FALSE; others -> NOT(TRUE AND FALSE) = TRUE.
    let not_not_null_and = !(col("tiny").is_not_null().and(col("tiny").gt(10_i32)));
    assert_eq!(
        read_ids(
            &bytes,
            &file,
            ScanOptions::new().with_filter(not_not_null_and)
        ),
        vec![1, 2, 4, 5]
    );

    // 6. `NOT(tiny IS NULL AND tiny > 10)`:
    //    tiny=NULL -> NOT(TRUE AND UNKNOWN) = NOT(UNKNOWN) = UNKNOWN (row 4 rejected!);
    //    non-null -> NOT(FALSE AND ...) = TRUE.
    let not_null_and = !(col("tiny").is_null().and(col("tiny").gt(10_i32)));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(not_null_and)),
        vec![1, 2, 3, 5, 6]
    );

    // 7. `NOT((tiny < 0 AND tiny > 1) AND id == 4)`:
    //    row 4 has tiny=NULL, id=4 -> NOT(UNKNOWN AND TRUE) = UNKNOWN (rejected!);
    //    all other rows -> FALSE on one side -> NOT(FALSE) = TRUE.
    let not_mixed = !((col("tiny").lt(0_i32).and(col("tiny").gt(1_i32))).and(col("id").eq(4_i64)));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(not_mixed)),
        vec![1, 2, 3, 5, 6]
    );

    // 8. De Morgan `NOT(id = 1 OR id = 3)` collapses to a single native `NotIn` Pred.
    let not_or = !(col("id").eq(1_i64).or(col("id").eq(3_i64)));
    let not_or_plan = compile_plan(&file, &[ScanFilter::Expr(not_or.clone())]).unwrap();
    assert_eq!(not_or_plan.filters().len(), 1);
    assert!(matches!(
        not_or_plan.filters()[0],
        CompiledFilter::Predicate { .. }
    ));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(not_or)),
        vec![2, 4, 5, 6]
    );

    // 9. Discrete endpoint trimming (`tiny >= 10 AND tiny != 10` -> `tiny >= 11`) and `StartsWith`.
    let trimmed = col("tiny").ge(10_i32).and(col("tiny").ne(10_i32));
    let trim_plan = compile_plan(&file, &[ScanFilter::Expr(trimmed.clone())]).unwrap();
    assert_eq!(trim_plan.filters().len(), 1);
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(trimmed)),
        vec![3, 6]
    );

    let prefix_and = col("tag")
        .starts_with("a")
        .and(col("tag").starts_with("ab"));
    let prefix_plan = compile_plan(&file, &[ScanFilter::Expr(prefix_and.clone())]).unwrap();
    assert_eq!(prefix_plan.filters().len(), 1);
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(prefix_and)),
        vec![1, 2]
    );

    let prefix_disjoint = col("tag").starts_with("a").and(col("tag").starts_with("b"));
    let disjoint_plan = compile_plan(&file, &[ScanFilter::Expr(prefix_disjoint.clone())]).unwrap();
    assert!(disjoint_plan.is_statically_false());
    assert_eq!(
        read_ids(
            &bytes,
            &file,
            ScanOptions::new().with_filter(prefix_disjoint)
        ),
        Vec::<i64>::new()
    );

    // 10. IEEE float range intersection preserves NaN rejection while TotalOrder orders NaN.
    let f_range = (col("f").ge(5.0_f64).and(col("f").le(10.0_f64)))
        .or(col("f").ge(1.0_f64).and(col("f").le(5.0_f64)));
    let f_plan = compile_plan(&file, &[ScanFilter::Expr(f_range.clone())]).unwrap();
    assert_eq!(f_plan.filters().len(), 1);
    assert!(matches!(
        f_plan.filters()[0],
        CompiledFilter::Predicate { .. }
    ));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(f_range)),
        vec![1, 3, 5]
    );

    // 11. Wide same-column AND (2,000 ranges + NotEqs) merges in O(n log n) without blowup.
    let wide_and = FilterExpr::all((0..1_000_i64).flat_map(|i| {
        [
            FilterExpr::from(col("id").ge(1_i64)),
            FilterExpr::from(col("id").le(10_000_i64 - i)),
            FilterExpr::from(col("id").ne(100_i64 + i)),
        ]
    }));
    let wide_plan = compile_plan(&file, &[ScanFilter::Expr(wide_and)]).unwrap();
    assert_eq!(wide_plan.filters().len(), 2);
}
#[test]
fn compound_expr_respects_narrow_int_domain_guard_on_out_of_range_physical_stats() {
    use parquet::basic::{LogicalType as PqLogicalType, Repetition as PqRep, Type as PqType};
    use parquet::column::writer::ColumnWriter;
    use parquet::file::properties::{EnabledStatistics, WriterProperties};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::types::Type as PqSchemaType;

    // Write a Parquet file whose logical Int8 column stores physical INT32 values
    // [256, 257] (wrapping to Int8 [0, 1]) alongside `other = [10, 20]`.
    let id_col = Arc::new(
        PqSchemaType::primitive_type_builder("id", PqType::INT64)
            .with_repetition(PqRep::REQUIRED)
            .build()
            .unwrap(),
    );
    let n_col = Arc::new(
        PqSchemaType::primitive_type_builder("n", PqType::INT32)
            .with_repetition(PqRep::REQUIRED)
            .with_logical_type(Some(PqLogicalType::Integer(parquet::basic::IntType {
                bit_width: 8,
                is_signed: true,
            })))
            .build()
            .unwrap(),
    );
    let other_col = Arc::new(
        PqSchemaType::primitive_type_builder("other", PqType::INT32)
            .with_repetition(PqRep::REQUIRED)
            .build()
            .unwrap(),
    );
    let schema = Arc::new(
        PqSchemaType::group_type_builder("schema")
            .with_fields(vec![id_col, n_col, other_col])
            .build()
            .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Page)
            .build(),
    );
    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut cw = rg.next_column().unwrap().unwrap();
        let ColumnWriter::Int64ColumnWriter(w) = cw.untyped() else {
            unreachable!()
        };
        w.write_batch(&[1_i64, 2], None, None).unwrap();
        cw.close().unwrap();
    }
    {
        let mut cw = rg.next_column().unwrap().unwrap();
        let ColumnWriter::Int32ColumnWriter(w) = cw.untyped() else {
            unreachable!()
        };
        w.write_batch(&[256_i32, 257], None, None).unwrap();
        cw.close().unwrap();
    }
    {
        let mut cw = rg.next_column().unwrap().unwrap();
        let ColumnWriter::Int32ColumnWriter(w) = cw.untyped() else {
            unreachable!()
        };
        w.write_batch(&[10_i32, 20], None, None).unwrap();
        cw.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();

    let bytes = Bytes::from(buf);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    // Physical stats for `n` are [256, 257] (outside i8::MIN..=i8::MAX), so
    // `domain_guard` MUST prevent pruning `(n == 0 OR other == 999)`!
    let expr = col("n").eq(0_i32).or(col("other").eq(999_i32));
    assert_eq!(
        read_ids(&bytes, &file, ScanOptions::new().with_filter(expr)),
        vec![1]
    );
}

#[test]
fn group_struct_null_pruning_ignores_repeated_child_null_count_and_prefers_non_repeated_anchor() {
    use arrow_array::{ArrayRef, Int32Array, Int64Array, ListArray, StructArray};
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::{DataType, Field, Fields, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    // Struct with ONLY a repeated child (`items: List<Int32>`): even if the
    // repeated leaf reports null_count = 0 or low values, a NULL parent struct
    // must NEVER be pruned away by `s IS NULL` or assumed non-null!
    let list_field = Arc::new(Field::new(
        "items",
        DataType::List(Arc::new(Field::new("item", DataType::Int32, false))),
        false,
    ));
    let s_only_list_fields = Fields::from(vec![Arc::clone(&list_field)]);
    // Struct with a nested repeated struct FIRST and a non-repeated nested struct SECOND:
    // `pick_group_anchor_leaf` must choose the non-repeated leaf in the second child.
    let nested_list_struct = Arc::new(Field::new(
        "nested_list",
        DataType::Struct(Fields::from(vec![Arc::clone(&list_field)])),
        true,
    ));
    let nested_prim_struct = Arc::new(Field::new(
        "nested_prim",
        DataType::Struct(Fields::from(vec![Arc::new(Field::new(
            "v",
            DataType::Int32,
            false,
        ))])),
        true,
    ));
    let s_mixed_fields = Fields::from(vec![nested_list_struct, nested_prim_struct]);

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("s_list", DataType::Struct(s_only_list_fields.clone()), true),
        Field::new("s_mixed", DataType::Struct(s_mixed_fields.clone()), true),
    ]));

    let make_list = |vals: Vec<i32>, offsets: Vec<i32>| -> ArrayRef {
        Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::Int32, false)),
            OffsetBuffer::new(offsets.into()),
            Arc::new(Int32Array::from(vals)),
            None,
        ))
    };

    // 2 rows: row 0 has `s_list = NULL`, row 1 has `s_list = { items: [10, 20] }`.
    let s_list = StructArray::new(
        s_only_list_fields,
        vec![make_list(vec![10, 20], vec![0, 0, 2])],
        Some(arrow_buffer::NullBuffer::from(vec![false, true])),
    );
    let nested_list = StructArray::new(
        Fields::from(vec![list_field]),
        vec![make_list(vec![1, 2], vec![0, 1, 2])],
        None,
    );
    let nested_prim = StructArray::new(
        Fields::from(vec![Arc::new(Field::new("v", DataType::Int32, false))]),
        vec![Arc::new(Int32Array::from(vec![7, 8])) as ArrayRef],
        None,
    );
    let s_mixed = StructArray::new(
        s_mixed_fields,
        vec![
            Arc::new(nested_list) as ArrayRef,
            Arc::new(nested_prim) as ArrayRef,
        ],
        None,
    );
    let batch = arrow_array::RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(s_list),
            Arc::new(s_mixed),
        ],
    )
    .unwrap();

    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .build();
    let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let bytes = Bytes::from(buf);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // `s_list IS NULL` must find row 1 (even though `s_list.items.item` has no NULLs
    // or non-zero max_rep_level).
    assert_eq!(
        read_ids(
            &bytes,
            &file,
            ScanOptions::new().with_filter(col("s_list").is_null())
        ),
        vec![1]
    );
    assert_eq!(
        read_ids(
            &bytes,
            &file,
            ScanOptions::new().with_filter(col("s_list").is_not_null())
        ),
        vec![2]
    );

    // `s_mixed` has a non-repeated leaf inside its second child struct: verify the
    // binder selects that non-repeated leaf (max_rep_level == 0) as anchor.
    let ctl = CompileContext {
        parquet_schema: file.parquet_schema(),
        mapping: file.leaf_mapping().mapping(),
        virtual_columns: &[],
        utf8_replace: false,
        semantics: PredicateSemantics::new(),
    };
    let binder = FilterBinder::from_ctl(&ctl);
    let target = binder.bind(&col("s_mixed"), ColumnUse::NullCheck).unwrap();
    let BoundTarget::Group { anchor_leaf, .. } = target else {
        panic!("expected Group target");
    };
    assert_eq!(file.parquet_schema().column(anchor_leaf).max_rep_level(), 0);
}
#[test]
fn three_valued_pruning_skips_row_groups_and_eliminates_dead_columns() {
    use crate::{FetchPolicy, ScanPoll, SkipReason};
    use parquet::arrow::ArrowWriter;
    use parquet::basic::Compression;
    use parquet::file::properties::{EnabledStatistics, WriterProperties};
    use parquet::schema::types::ColumnPath;

    let schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int64, false),
        Field::new("country", DataType::Utf8, true),
        Field::new("amount", DataType::Int64, true),
        Field::new("cancelled", DataType::Boolean, true),
    ]));

    type OrderRow<'a> = (i64, Option<&'a str>, Option<i64>, Option<bool>);
    let make_batch = |rows: &[OrderRow<'_>]| -> RecordBatch {
        let ids: ArrayRef = Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0)));
        let countries: ArrayRef = Arc::new(StringArray::from_iter(rows.iter().map(|r| r.1)));
        let amounts: ArrayRef = Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.2)));
        let cancelled: ArrayRef = Arc::new(arrow_array::BooleanArray::from_iter(
            rows.iter().map(|r| r.3),
        ));
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![ids, countries, amounts, cancelled],
        )
        .unwrap()
    };

    // Build 6 row groups exercising every case of:
    //   ((country == "KR" AND amount >= 100) OR (country == "JP" AND amount >= 200))
    //   AND NOT(cancelled == true)
    //
    // RG 0: all "US" -> excluded via country IN ("JP", "KR")
    // RG 1: KR & JP with max(amount) == 99 -> excluded via amount >= 100
    // RG 2: all "KR" (null_count = 0), amount 50..150, cancelled all false ->
    //       JP branch dropped AND `country` read eliminated AND `cancelled` matched!
    //       Only `order_id` and `amount` are read; surviving order_id = [202, 203].
    // RG 3: all "JP", max(amount) == 150 -> excluded via 3VL truth evaluation
    //       (KR branch FALSE, JP amount >= 200 FALSE) even though country IN ("JP","KR")
    //       and amount >= 100 both pass individually!
    // RG 4: all cancelled NULL -> excluded via NOT(UNKNOWN) = UNKNOWN
    // RG 5: mixed KR/JP/US with NULLs -> surviving order_id = [501, 504].
    let props = WriterProperties::builder()
        .set_compression(Compression::UNCOMPRESSED)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_dictionary_enabled(false)
        .build();
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, Arc::clone(&schema), Some(props)).unwrap();
    let rg_data: Vec<Vec<OrderRow<'_>>> = vec![
        // RG 0: all US
        vec![
            (1, Some("US"), Some(500), Some(false)),
            (2, Some("US"), Some(900), Some(false)),
        ],
        // RG 1: max(amount) = 99
        vec![
            (101, Some("KR"), Some(50), Some(false)),
            (102, Some("JP"), Some(99), Some(false)),
        ],
        // RG 2: all KR (non-null), large strings to make `country` chunk clearly measurable
        vec![
            (201, Some("KR"), Some(50), Some(false)),
            (202, Some("KR"), Some(100), Some(false)),
            (203, Some("KR"), Some(150), Some(false)),
        ],
        // RG 3: all JP with max(amount) = 150 (individually passes implied preds,
        // excluded only by joint 3VL evaluation!)
        vec![
            (301, Some("JP"), Some(120), Some(false)),
            (302, Some("JP"), Some(150), Some(false)),
        ],
        // RG 4: cancelled all NULL -> NOT(cancelled == true) is UNKNOWN for all rows
        vec![
            (401, Some("KR"), Some(500), None),
            (402, Some("JP"), Some(500), None),
        ],
        // RG 5: mixed countries, amounts, NULLs
        vec![
            (501, Some("KR"), Some(120), Some(false)),
            (502, Some("KR"), Some(120), None),
            (503, Some("JP"), Some(150), Some(false)),
            (504, Some("JP"), Some(250), Some(false)),
            (505, Some("KR"), Some(300), Some(true)),
            (506, None, Some(300), Some(false)),
        ],
    ];
    for rg in &rg_data {
        writer.write(&make_batch(rg)).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    let bytes = Bytes::from(buf);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    let expr = (col("country").eq("KR").and(col("amount").ge(100_i64)))
        .or(col("country").eq("JP").and(col("amount").ge(200_i64)))
        .and(!col("cancelled").eq(true));

    // Verify `planned_row_range()` excludes RG 0 (rows 0..2) and RG 1 (rows 2..4),
    // starting at RG 2 (row 4) and spanning through RG 5 (row 17).
    let scan_check = file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["order_id"]))
                .with_filter(expr.clone()),
        )
        .unwrap();
    assert_eq!(scan_check.planned_row_range().unwrap(), Some(4..17));

    // Drive `ParquetScan` directly to inspect every `RowGroupSkipped` reason and
    // verify exact byte ranges read (RG 2 must NEVER read `country` or `cancelled`).
    let footer = file.footer_view();
    let rg2_country_range = {
        let c = footer.row_group(2).try_column(1).unwrap();
        let start = c
            .dictionary_page_offset()
            .unwrap_or_else(|| c.data_page_offset()) as u64;
        start..start + c.total_compressed_size() as u64
    };
    let rg2_cancelled_range = {
        let c = footer.row_group(2).try_column(3).unwrap();
        let start = c
            .dictionary_page_offset()
            .unwrap_or_else(|| c.data_page_offset()) as u64;
        start..start + c.total_compressed_size() as u64
    };

    for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
        let mut scan = file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["order_id"]))
                    .with_fetch_policy(policy)
                    .with_filter(expr.clone()),
            )
            .unwrap();
        let mut skipped = Vec::new();
        let mut ids = Vec::new();
        let mut fetched_ranges = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(batch) => {
                    ids.extend_from_slice(
                        batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap(),
                    );
                }
                ScanPoll::RowGroupSkipped { row_group, reason } => {
                    skipped.push((row_group, reason));
                }
                ScanPoll::NeedIo => {
                    let mut reqs = Vec::new();
                    scan.drain_requests(&mut reqs);
                    for req in reqs {
                        fetched_ranges.push(req.range.clone());
                        let slice = bytes.slice(req.range.start as usize..req.range.end as usize);
                        scan.complete(req.id, slice).unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        assert_eq!(ids, vec![202, 203, 501, 504], "policy={policy:?}");
        assert_eq!(
            skipped,
            vec![
                (0, SkipReason::StatsPruned),
                (1, SkipReason::StatsPruned),
                (3, SkipReason::StatsPruned),
                (4, SkipReason::StatsPruned),
            ],
            "policy={policy:?}"
        );
        // RG 2's `country` and `cancelled` byte ranges must never be fetched!
        for r in &fetched_ranges {
            let overlaps = |a: &std::ops::Range<u64>, b: &std::ops::Range<u64>| {
                a.start < b.end && b.start < a.end
            };
            assert!(
                !overlaps(r, &rg2_country_range),
                "RG 2 dead `country` column was fetched ({r:?} overlaps {rg2_country_range:?}) under {policy:?}"
            );
            assert!(
                !overlaps(r, &rg2_cancelled_range),
                "RG 2 AllMatched `cancelled` column was fetched ({r:?} overlaps {rg2_cancelled_range:?}) under {policy:?}"
            );
        }
    }

    // Separate file: country stats disabled + Bloom filter enabled on `country` +
    // amount stats enabled with max(amount) == 150 on an all-JP row group:
    // 1. Stats drop the JP branch (`amount >= 200` is FALSE), specializing the RG
    //    expression to `country == "KR" AND amount >= 100`.
    // 2. Bloom then probes only `"KR"` against `country`'s Bloom filter -> misses ->
    //    excludes the entire row group with `SkipReason::BloomPruned`!
    let bloom_props = WriterProperties::builder()
        .set_compression(Compression::UNCOMPRESSED)
        .set_column_statistics_enabled(ColumnPath::from("country"), EnabledStatistics::None)
        .set_column_bloom_filter_enabled(ColumnPath::from("country"), true)
        .set_column_bloom_filter_fpp(ColumnPath::from("country"), 0.001)
        .set_column_bloom_filter_max_ndv(ColumnPath::from("country"), 16)
        .build();
    let mut bloom_buf = Vec::new();
    let mut bw =
        ArrowWriter::try_new(&mut bloom_buf, Arc::clone(&schema), Some(bloom_props)).unwrap();
    // RG 0: all JP, max(amount) = 150 -> stats drops JP branch -> Bloom misses "KR" -> BloomPruned!
    bw.write(&make_batch(&[
        (1, Some("JP"), Some(120), Some(false)),
        (2, Some("JP"), Some(150), Some(false)),
    ]))
    .unwrap();
    bw.flush().unwrap();
    // RG 1: all US, amount = 500 -> implied country IN ("JP", "KR") misses Bloom -> BloomPruned!
    bw.write(&make_batch(&[
        (3, Some("US"), Some(500), Some(false)),
        (4, Some("US"), Some(600), Some(false)),
    ]))
    .unwrap();
    bw.flush().unwrap();
    // RG 2: KR, amount = 150 -> survives!
    bw.write(&make_batch(&[(5, Some("KR"), Some(150), Some(false))]))
        .unwrap();
    bw.flush().unwrap();
    bw.close().unwrap();
    let bloom_bytes = Bytes::from(bloom_buf);
    let bloom_file = ParquetFile::open(&bloom_bytes, OpenOptions::default()).unwrap();

    let mut bloom_scan = bloom_file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["order_id"]))
                .with_filter(expr),
        )
        .unwrap();
    let mut bloom_skipped = Vec::new();
    let mut bloom_ids = Vec::new();
    loop {
        match bloom_scan.poll_batch().unwrap() {
            ScanPoll::Ready(batch) => {
                bloom_ids
                    .extend_from_slice(batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            }
            ScanPoll::RowGroupSkipped { row_group, reason } => {
                bloom_skipped.push((row_group, reason));
            }
            ScanPoll::NeedIo => {
                let mut reqs = Vec::new();
                bloom_scan.drain_requests(&mut reqs);
                for req in reqs {
                    let slice = bloom_bytes.slice(req.range.start as usize..req.range.end as usize);
                    bloom_scan.complete(req.id, slice).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(bloom_ids, vec![5]);
    assert_eq!(
        bloom_skipped,
        vec![(0, SkipReason::BloomPruned), (1, SkipReason::BloomPruned),]
    );
}

#[test]
fn bloom_respects_row_group_stats_disabled_and_reranks_adaptive_specialization() {
    use crate::{FetchPolicy, ScanPoll, SkipReason};
    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::basic::Compression;
    use parquet::file::properties::{EnabledStatistics, WriterProperties};
    use parquet::schema::types::ColumnPath;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("tag", DataType::Utf8, true),
        Field::new("big", DataType::Utf8, false),
    ]));
    let props = WriterProperties::builder()
        .set_compression(Compression::UNCOMPRESSED)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_column_bloom_filter_enabled(ColumnPath::from("tag"), true)
        .set_column_bloom_filter_fpp(ColumnPath::from("tag"), 0.001)
        .set_column_bloom_filter_max_ndv(ColumnPath::from("tag"), 32)
        .build();
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, Arc::clone(&schema), Some(props)).unwrap();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            // All non-null values (chunk stats say null_count = 0), but nullable column.
            Arc::new(StringArray::from(vec![
                Some("a"),
                Some("b"),
                Some("c"),
                Some("d"),
            ])),
            Arc::new(StringArray::from(vec![
                "x".repeat(256),
                "y".repeat(256),
                "z".repeat(256),
                "w".repeat(256),
            ])),
        ],
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let bytes = Bytes::from(buf);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // 1. With `row_group_stats: false, bloom_filters: true`, a nullable column's
    //    `or_null()` predicate must NOT read `null_count = 0` from chunk stats to
    //    exclude the RG via Bloom!
    let pruning = crate::PruningOptions {
        row_group_stats: false,
        bloom_filters: true,
        page_index: false,
        dictionary_pages: false,
    };
    let mut scan = file
        .scan(
            ScanOptions::new()
                .with_pruning(pruning)
                .with_filter(col("tag").eq("missing").or_null()),
        )
        .unwrap();
    let mut skipped = Vec::new();
    let mut ids = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            }
            ScanPoll::RowGroupSkipped { row_group, reason } => skipped.push((row_group, reason)),
            ScanPoll::NeedIo => {
                let mut reqs = Vec::new();
                scan.drain_requests(&mut reqs);
                for req in reqs {
                    scan.complete(
                        req.id,
                        bytes.slice(req.range.start as usize..req.range.end as usize),
                    )
                    .unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert!(ids.is_empty());
    // Must be FilteredOut (decoded), NOT BloomPruned (since row_group_stats = false).
    assert_eq!(skipped, vec![(0, SkipReason::FilteredOut)]);

    // 2. Bloom specialization shrinking `(tag == "missing" AND big == "x") OR row_number() < 2`
    //    to pure-virtual `row_number() < 2` under `FilterOrder::Adaptive` + `FetchPolicy::Eager`:
    //    `big` must never be read when only `id` is projected.
    let expr = (col("tag").eq("missing").and(col("big").eq("nope")))
        .or(crate::filter::row_number().lt(2_i64));
    let big_range = {
        let c = file.footer_view().row_group(0).try_column(2).unwrap();
        let start = c
            .dictionary_page_offset()
            .unwrap_or_else(|| c.data_page_offset()) as u64;
        start..start + c.total_compressed_size() as u64
    };
    let mut scan2 = file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_fetch_policy(FetchPolicy::Eager)
                .with_filter(expr),
        )
        .unwrap();
    let mut ids2 = Vec::new();
    let mut fetched = Vec::new();
    loop {
        match scan2.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                ids2.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::NeedIo => {
                let mut reqs = Vec::new();
                scan2.drain_requests(&mut reqs);
                for req in reqs {
                    fetched.push(req.range.clone());
                    scan2
                        .complete(
                            req.id,
                            bytes.slice(req.range.start as usize..req.range.end as usize),
                        )
                        .unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(ids2, vec![1, 2]);
    assert!(
        fetched
            .iter()
            .all(|r| !(r.start < big_range.end && big_range.start < r.end)),
        "dead `big` column was fetched after Bloom specialization: {fetched:?} vs {big_range:?}"
    );
}
