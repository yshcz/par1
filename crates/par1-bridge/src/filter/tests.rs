use par1_ir::BitBuilder;
use par1_reader::col;

use super::lower::{flatten_and, validate_depth};
use super::mask::TruthMask;
use super::{FilterExpr, MAX_FILTER_DEPTH};

#[test]
fn enforces_max_depth_and_drops_deep_trees_without_stack_overflow() {
    let mut expr = FilterExpr::from(col("id").eq(1i64));
    for _ in 0..MAX_FILTER_DEPTH {
        expr = FilterExpr::negate(expr);
    }
    assert!(validate_depth(&expr).is_err());

    // Deeply nested tree far beyond default thread stack frames drops iteratively.
    let mut deep = FilterExpr::from(col("id").eq(1i64));
    for _ in 0..20_000 {
        deep = FilterExpr::negate(deep);
    }
    drop(deep);
}

#[test]
fn flattens_nested_and_singleton_or_and_double_negation() {
    let a = FilterExpr::from(col("a").eq(1i64));
    let b = FilterExpr::from(col("b").eq(2i64));
    let wrapped = FilterExpr::negate(FilterExpr::negate(FilterExpr::or([FilterExpr::and([
        a.clone(),
        b.clone(),
    ])])));
    let mut out = Vec::new();
    flatten_and(&wrapped, &mut out);
    assert_eq!(out, vec![&a, &b]);
}

#[test]
fn truth_mask_satisfies_sql_three_valued_kleene_algebra() {
    // 0 = FALSE, 1 = TRUE, 2 = UNKNOWN (NULL).
    // Test across 75 rows (> 64-bit word boundary) covering all 9 pairs and mixed known/unknown masks.
    let states_a: Vec<u8> = (0..75u8).map(|i| i % 3).collect();
    let states_b: Vec<u8> = (0..75u8).map(|i| (i / 3) % 3).collect();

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

    // NOT(TRUE)=FALSE, NOT(FALSE)=TRUE, NOT(UNKNOWN)=UNKNOWN -> selection keeps only FALSE rows.
    let not_a = build(&states_a).not().into_selection();
    for (i, &a) in states_a.iter().enumerate() {
        assert_eq!(not_a.mask().is_valid(i), a == 0, "NOT mismatch at {i}");
    }

    // AND and NOT(AND): Kleene FALSE AND UNKNOWN = FALSE, so NOT(FALSE AND UNKNOWN) = TRUE.
    let and_ab = mask_a.and(&mask_b);
    let not_and_ab = mask_a.and(&mask_b).not().into_selection();
    let and_sel = and_ab.into_selection();
    for (i, (&a, &b)) in states_a.iter().zip(&states_b).enumerate() {
        let expected = match (a, b) {
            (1, 1) => 1u8,
            (0, _) | (_, 0) => 0u8,
            _ => 2u8,
        };
        assert_eq!(
            and_sel.mask().is_valid(i),
            expected == 1,
            "AND mismatch at {i}"
        );
        assert_eq!(
            not_and_ab.mask().is_valid(i),
            expected == 0,
            "NOT(AND) mismatch at {i}"
        );
    }

    // OR and NOT(OR): Kleene TRUE OR UNKNOWN = TRUE, so NOT(TRUE OR UNKNOWN) = FALSE.
    let or_ab = mask_a.or(&mask_b);
    let not_or_ab = mask_a.or(&mask_b).not().into_selection();
    let or_sel = or_ab.into_selection();
    for (i, (&a, &b)) in states_a.iter().zip(&states_b).enumerate() {
        let expected = match (a, b) {
            (1, _) | (_, 1) => 1u8,
            (0, 0) => 0u8,
            _ => 2u8,
        };
        assert_eq!(
            or_sel.mask().is_valid(i),
            expected == 1,
            "OR mismatch at {i}"
        );
        assert_eq!(
            not_or_ab.mask().is_valid(i),
            expected == 0,
            "NOT(OR) mismatch at {i}"
        );
    }

    // Two-valued (`known = None`) combined with three-valued preserves Kleene absorption.
    let two_val = TruthMask::constant(75, false);
    let absorbed_and = mask_a.and(&two_val).not().into_selection();
    let absorbed_and_rev = two_val.and(&mask_a).not().into_selection();
    for i in 0..75 {
        assert!(absorbed_and.mask().is_valid(i));
        assert!(absorbed_and_rev.mask().is_valid(i));
    }

    let two_true = TruthMask::constant(75, true);
    let absorbed_or = mask_a.or(&two_true).not().into_selection();
    let absorbed_or_rev = two_true.or(&mask_a).not().into_selection();
    for i in 0..75 {
        assert!(!absorbed_or.mask().is_valid(i));
        assert!(!absorbed_or_rev.mask().is_valid(i));
    }
}

#[cfg(feature = "writer")]
mod integration {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use bytes::Bytes;
    use par1_ir::buffer::{IrBuf, RawBuf};
    use par1_ir::offset::Offsets;
    use par1_ir::schema::{DictKey, IrField, IrSchema, IrType, PARQUET_FIELD_ID_META_KEY};
    use par1_ir::values::Utf8Values;
    use par1_ir::{BitBuilder, IrBatch, IrColumn};
    use par1_reader::{
        ColumnSelector, ColumnStep, Columns, FieldMatching, OpenOptions, ParquetFile,
        ParquetReader, ScanFilter, ScanOptions, SchemaOptions, ValuePredicate, VirtualColumn, col,
        row_number,
    };
    use par1_writer::ParquetWriter;

    use super::super::{ColumnUse, FilterExpr, FilterSchema, lower_filter_expr};

    fn with_id(field: IrField, id: i32) -> IrField {
        let mut meta = BTreeMap::new();
        meta.insert(PARQUET_FIELD_ID_META_KEY.to_owned(), id.to_string());
        field.with_metadata(meta)
    }

    fn make_utf8(items: &[Option<&str>]) -> IrColumn {
        let mut offsets = vec![0i32];
        let mut bytes = Vec::new();
        let mut valid = BitBuilder::new(items.len());
        for item in items {
            valid.append(item.is_some());
            bytes.extend_from_slice(item.unwrap_or_default().as_bytes());
            offsets.push(bytes.len() as i32);
        }
        let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, items.len()).unwrap();
        let vals = Utf8Values::try_new(offsets, RawBuf::from_vec(bytes)).unwrap();
        IrColumn::from_utf8(vals, valid.finish_validity()).unwrap()
    }

    fn make_sample_file() -> (Bytes, ParquetFile) {
        let req_ty = IrType::Struct(Box::new([with_id(
            IrField::new("city", IrType::Utf8, true),
            101,
        )]));
        let schema = Arc::new(IrSchema::new(vec![
            with_id(IrField::new("id", IrType::Int64, false), 1),
            with_id(IrField::new("score", IrType::Int32, true), 2),
            with_id(IrField::new("request", req_ty, true), 100),
        ]));

        // Rows:
        // 0: id=1, score=Some(95), request=Some({ city: Some("Seoul") })
        // 1: id=2, score=None,     request=Some({ city: Some("Busan") })
        // 2: id=3, score=Some(50), request=None (struct itself is NULL)
        // 3: id=4, score=Some(80), request=Some({ city: Some("Tokyo") })
        // 4: id=5, score=None,     request=Some({ city: None })
        let ids = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(vec![1i64, 2, 3, 4, 5]),
            0,
            5,
            None,
        )
        .unwrap();
        let mut score_v = BitBuilder::new(5);
        for v in [true, false, true, true, false] {
            score_v.append(v);
        }
        let scores = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec(vec![95i32, 0, 50, 80, 0]),
            0,
            5,
            score_v.finish_validity(),
        )
        .unwrap();
        let city = make_utf8(&[
            Some("Seoul"),
            Some("Busan"),
            Some("Seoul"), // masked out by parent struct NULL at row 2
            Some("Tokyo"),
            None,
        ]);
        let mut req_v = BitBuilder::new(5);
        for v in [true, true, false, true, true] {
            req_v.append(v);
        }
        let request = IrColumn::from_struct(vec![city], 0, 5, req_v.finish_validity()).unwrap();

        let batch = IrBatch::try_new(Arc::clone(&schema), vec![ids, scores, request], 5).unwrap();
        let mut writer = ParquetWriter::try_new(Vec::new(), schema).unwrap();
        writer.write(&batch).unwrap();
        let (_meta, bytes) = writer.finish_into_inner().unwrap();
        let bytes = Bytes::from(bytes);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        (bytes, file)
    }

    fn run_query_with_virtuals(
        bytes: &Bytes,
        file: &ParquetFile,
        expr: &FilterExpr,
        virtuals: &[VirtualColumn],
    ) -> Vec<i64> {
        let filters = lower_filter_expr(expr, file, virtuals).unwrap();
        let mut options = ScanOptions::new()
            .with_columns(Columns::roots([0]))
            .with_filters(filters);
        for vc in virtuals {
            options = options.with_virtual_column(vc.clone());
        }
        let reader: ParquetReader<Bytes> = file.scan(options).unwrap().into_reader(bytes.clone());
        let mut ids = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            ids.extend_from_slice(batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
        }
        ids
    }

    fn run_query(bytes: &Bytes, file: &ParquetFile, expr: &FilterExpr) -> Vec<i64> {
        run_query_with_virtuals(bytes, file, expr, &[])
    }

    #[test]
    fn binds_primitive_group_and_virtual_columns_with_usage_checks() {
        let (_bytes, file) = make_sample_file();
        let line_vc = VirtualColumn::row_number_with_offset("line", 10);
        let schema = FilterSchema::new(&file, std::slice::from_ref(&line_vc));

        let score = schema
            .bind(&ColumnSelector::name("score"), ColumnUse::Value)
            .unwrap();
        assert_eq!(score.data_type(), &IrType::Int32);
        assert_eq!(score.value_type(), &IrType::Int32);
        assert!(!score.is_group());
        assert!(!score.is_virtual());
        assert!(score.supports_pushdown());
        let dbg = format!("{score:?}");
        assert!(dbg.contains("BoundColumn"));
        assert!(!dbg.contains("FieldPath"));
        assert_eq!(
            ColumnUse::for_predicate(&ValuePredicate::IsNull),
            ColumnUse::NullCheck
        );
        assert_eq!(
            ColumnUse::for_predicate(&ValuePredicate::Eq(par1_reader::ScalarValue::Int64(1))),
            ColumnUse::Value
        );

        let city = schema
            .bind(&ColumnSelector::FieldId(101), ColumnUse::Value)
            .unwrap();
        assert_eq!(city.data_type(), &IrType::Utf8);
        assert!(city.supports_pushdown());

        // Group columns fail under Value but bind cleanly under NullCheck.
        for sel in [
            ColumnSelector::name("request"),
            ColumnSelector::path(["request"]),
            ColumnSelector::FieldId(100),
        ] {
            assert!(schema.bind(&sel, ColumnUse::Value).is_err());
            let group = schema.bind(&sel, ColumnUse::NullCheck).unwrap();
            assert!(group.is_group());
            assert!(!group.is_virtual());
            assert!(!group.supports_pushdown());
        }

        // Built-in and registered virtual columns report Int64 and support pushdown.
        for sel in [
            ColumnSelector::RowNumber,
            ColumnSelector::RowGroupIndex,
            ColumnSelector::name("line"),
        ] {
            let virt = schema.bind(&sel, ColumnUse::Value).unwrap();
            assert_eq!(virt.data_type(), &IrType::Int64);
            assert!(virt.is_virtual());
            assert!(!virt.is_group());
            assert!(virt.supports_pushdown());
        }
    }

    #[test]
    fn binds_selected_column_when_unselected_physical_column_shares_field_id() {
        // Test both physical column orderings so binding cannot depend on which
        // duplicate field_id appears first in the Parquet file.
        for dt_first in [false, true] {
            let dt_field = with_id(IrField::new("dt", IrType::Float64, false), 7);
            let unselected_field = with_id(IrField::new("unselected", IrType::Int64, false), 7);
            let fields = if dt_first {
                vec![dt_field.clone(), unselected_field]
            } else {
                vec![unselected_field, dt_field.clone()]
            };
            let full_schema = Arc::new(IrSchema::new(fields));
            let dt_col = IrColumn::from_typed(
                &IrType::Float64,
                IrBuf::from_vec(vec![1.0f64, 1.5]),
                0,
                2,
                None,
            )
            .unwrap();
            let unsel_col =
                IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![2i64, 3]), 0, 2, None)
                    .unwrap();
            let cols = if dt_first {
                vec![dt_col, unsel_col]
            } else {
                vec![unsel_col, dt_col]
            };
            let batch = IrBatch::try_new(Arc::clone(&full_schema), cols, 2).unwrap();
            let mut writer = ParquetWriter::try_new(Vec::new(), full_schema).unwrap();
            writer.write(&batch).unwrap();
            let (_meta, raw) = writer.finish_into_inner().unwrap();
            let bytes = Bytes::from(raw);

            let requested = IrSchema::new(vec![dt_field]);
            let file = ParquetFile::open(
                &bytes,
                OpenOptions::default()
                    .with_schema(SchemaOptions::new().with_field_matching(FieldMatching::Name)),
            )
            .unwrap()
            .with_requested_schema(&requested)
            .unwrap();

            let filter_schema = FilterSchema::new(&file, &[]);
            let bound = filter_schema
                .bind(&ColumnSelector::FieldId(7), ColumnUse::Value)
                .unwrap();
            assert_eq!(bound.data_type(), &IrType::Float64);

            let bound_null = filter_schema
                .bind(&ColumnSelector::FieldId(7), ColumnUse::NullCheck)
                .unwrap();
            assert_eq!(bound_null.data_type(), &IrType::Float64);

            let expr = FilterExpr::from(ColumnSelector::FieldId(7).eq(1.0f64));
            let filters = filter_schema.lower(&expr).unwrap();
            let reader: ParquetReader<Bytes> = file
                .scan(ScanOptions::new().with_filters(filters))
                .unwrap()
                .into_reader(bytes.clone());
            let mut vals = Vec::new();
            for b in reader {
                let b = b.unwrap();
                vals.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<f64>().unwrap());
            }
            assert_eq!(vals, vec![1.0]);
        }
    }

    #[test]
    fn distinguishes_value_vs_null_check_when_group_and_child_share_field_id() {
        let req_ty = IrType::Struct(Box::new([with_id(
            IrField::new("city", IrType::Utf8, true),
            42,
        )]));
        let schema = Arc::new(IrSchema::new(vec![with_id(
            IrField::new("request", req_ty, true),
            42,
        )]));
        let city = make_utf8(&[Some("Seoul"), None]);
        let request = IrColumn::from_struct(vec![city], 0, 2, None).unwrap();
        let batch = IrBatch::try_new(Arc::clone(&schema), vec![request], 2).unwrap();
        let mut writer = ParquetWriter::try_new(Vec::new(), schema).unwrap();
        writer.write(&batch).unwrap();
        let (_meta, bytes) = writer.finish_into_inner().unwrap();
        let file = ParquetFile::open(&Bytes::from(bytes), OpenOptions::default()).unwrap();

        let filter_schema = FilterSchema::new(&file, &[]);
        // Under Value, only the primitive leaf is eligible -> binds `city` unambiguously.
        let bound_val = filter_schema
            .bind(&ColumnSelector::FieldId(42), ColumnUse::Value)
            .unwrap();
        assert_eq!(bound_val.data_type(), &IrType::Utf8);
        assert!(bound_val.supports_pushdown());

        // Under NullCheck, both the enclosing group and child leaf match field_id 42 -> ambiguous.
        assert!(
            filter_schema
                .bind(&ColumnSelector::FieldId(42), ColumnUse::NullCheck)
                .is_err()
        );
    }

    #[test]
    fn lowers_top_level_and_to_native_predicates_and_group_nullability_to_batch() {
        let (bytes, file) = make_sample_file();
        let leaf_expr = FilterExpr::and([
            col("score").ge(80i32).into(),
            FilterExpr::negate(ColumnSelector::path(["request", "city"]).is_null().into()),
        ]);
        let lowered = lower_filter_expr(&leaf_expr, &file, &[]).unwrap();
        assert_eq!(lowered.len(), 2);
        assert!(matches!(lowered[0], ScanFilter::Expr(_)));
        assert!(matches!(lowered[1], ScanFilter::Expr(_)));
        assert_eq!(run_query(&bytes, &file, &leaf_expr), vec![1, 4]);

        // Double negation / singleton Or still unwrap for native ScanFilter::Expr pushdown.
        let unwrapped = !!FilterExpr::or([FilterExpr::and([
            col("score").ge(80i32).into(),
            col("id").le(3i64).into(),
        ])]);
        let lowered_unwrapped = lower_filter_expr(&unwrapped, &file, &[]).unwrap();
        assert_eq!(lowered_unwrapped.len(), 2);
        assert!(
            lowered_unwrapped
                .iter()
                .all(|f| matches!(f, ScanFilter::Expr(_)))
        );
        assert_eq!(run_query(&bytes, &file, &unwrapped), vec![1]);

        // Group-column IsNull / NOT(IsNull) via Name, Path, and FieldId routes to ScanFilter::Batch.
        for group_expr in [
            !FilterExpr::from(col("request").is_null()),
            !FilterExpr::from(ColumnSelector::path(["request"]).is_null()),
            !FilterExpr::from(ColumnSelector::FieldId(100).is_null()),
        ] {
            let lowered_group = lower_filter_expr(&group_expr, &file, &[]).unwrap();
            assert_eq!(lowered_group.len(), 1);
            assert!(matches!(lowered_group[0], ScanFilter::Batch { .. }));
            assert_eq!(run_query(&bytes, &file, &group_expr), vec![1, 2, 4, 5]);
        }

        // Empty OR, NOT(AND([])), and NOT(IsNotNull.or_null()) fold to plan-time pruning Pred.
        for always_false in [
            FilterExpr::or([]),
            FilterExpr::negate(FilterExpr::and([])),
            FilterExpr::negate(col("score").is_not_null().or_null().into()),
        ] {
            let lowered_false = lower_filter_expr(&always_false, &file, &[]).unwrap();
            assert_eq!(lowered_false.len(), 1);
            assert!(matches!(lowered_false[0], ScanFilter::Expr(_)));
            assert_eq!(run_query(&bytes, &file, &always_false), Vec::<i64>::new());
        }

        // NOT(OR([])) folds to AlwaysTrue (zero filters emitted).
        let always_true = FilterExpr::negate(FilterExpr::or([]));
        assert!(
            lower_filter_expr(&always_true, &file, &[])
                .unwrap()
                .is_empty()
        );
        assert_eq!(run_query(&bytes, &file, &always_true), vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn handles_or_null_negation_nested_group_nulls_and_list_dict_columns() {
        let (bytes, file) = make_sample_file();
        // Two-valued `.or_null()` maps NULL -> TRUE before NOT, so NOT(score >= 80 OR NULL)
        // keeps ONLY FALSE rows (id=3) AND drops NULL rows (ids=2, 5) as FALSE!
        let not_or_null = FilterExpr::negate(col("score").ge(80i32).or_null().into());
        assert_eq!(run_query(&bytes, &file, &not_or_null), vec![3]);
        // Contrast with OR: `NOT(score >= 80) OR id = 5` keeps id=3 and id=5,
        // while `NOT(NOT(score >= 80 OR NULL))` keeps rows 1, 2, 4, 5 (including NULLs).
        let double_or_null = FilterExpr::or([
            FilterExpr::negate(col("score").ge(80i32).or_null().into()),
            col("id").eq(2i64).into(),
        ]);
        assert_eq!(run_query(&bytes, &file, &double_or_null), vec![2, 3]);

        // Nested Struct-in-Struct, List, and Dict columns.
        let inner_ty = IrType::Struct(Box::new([with_id(
            IrField::new("code", IrType::Int32, true),
            202,
        )]));
        let outer_ty = IrType::Struct(Box::new([with_id(
            IrField::new("inner", inner_ty, true),
            201,
        )]));
        let list_ty = IrType::List(Box::new(with_id(
            IrField::new("item", IrType::Int32, false),
            301,
        )));
        let dict_ty = IrType::Dict {
            key: DictKey::I32,
            value: Box::new(IrType::Utf8),
            ordered: false,
        };
        let nested_schema = Arc::new(IrSchema::new(vec![
            with_id(IrField::new("id", IrType::Int64, false), 1),
            with_id(IrField::new("outer", outer_ty, true), 200),
            with_id(IrField::new("tags", list_ty, true), 300),
            with_id(IrField::new("tag_dict", dict_ty.clone(), true), 400),
        ]));

        // Rows:
        // 0: outer=Some({ inner: Some({ code: 10 }) }), tags=Some([1, 2]), tag_dict="a"
        // 1: outer=Some({ inner: None }),               tags=None,         tag_dict="b"
        // 2: outer=None (masks non-null inner!),        tags=Some([3]),    tag_dict=None
        let ids = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(vec![1i64, 2, 3]),
            0,
            3,
            None,
        )
        .unwrap();
        let codes = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec(vec![10i32, 20, 30]),
            0,
            3,
            None,
        )
        .unwrap();
        let mut inner_v = BitBuilder::new(3);
        for v in [true, false, true] {
            inner_v.append(v);
        }
        let inner = IrColumn::from_struct(vec![codes], 0, 3, inner_v.finish_validity()).unwrap();
        let mut outer_v = BitBuilder::new(3);
        for v in [true, true, false] {
            outer_v.append(v);
        }
        let outer = IrColumn::from_struct(vec![inner], 0, 3, outer_v.finish_validity()).unwrap();
        let tag_items = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec(vec![1i32, 2, 3]),
            0,
            3,
            None,
        )
        .unwrap();
        let mut tags_v = BitBuilder::new(3);
        for v in [true, false, true] {
            tags_v.append(v);
        }
        let tag_offsets = Offsets::try_new(IrBuf::from_vec(vec![0i32, 2, 2, 3]), 0, 3).unwrap();
        let tags = IrColumn::from_list(tag_offsets, tag_items, tags_v.finish_validity()).unwrap();
        let dict_vals = make_utf8(&[Some("a"), Some("b"), None]);
        let write_schema = Arc::new(IrSchema::new(vec![
            with_id(IrField::new("id", IrType::Int64, false), 1),
            with_id(nested_schema.fields()[1].clone(), 200),
            with_id(nested_schema.fields()[2].clone(), 300),
            with_id(IrField::new("tag_dict", IrType::Utf8, true), 400),
        ]));
        let batch = IrBatch::try_new(
            Arc::clone(&write_schema),
            vec![ids, outer, tags, dict_vals],
            3,
        )
        .unwrap();
        let mut writer = ParquetWriter::try_new(Vec::new(), write_schema).unwrap();
        writer.write(&batch).unwrap();
        let (_m, raw) = writer.finish_into_inner().unwrap();
        let nested_bytes = Bytes::from(raw);
        let nested_file = ParquetFile::open(&nested_bytes, OpenOptions::default())
            .unwrap()
            .with_requested_schema(&nested_schema)
            .unwrap();

        let filter_schema = FilterSchema::new(&nested_file, &[]);
        // Dict column exposes `IrType::Dict` on `data_type()` and peeled `IrType::Utf8` on `value_type()`.
        let dict_col = filter_schema
            .bind(&ColumnSelector::name("tag_dict"), ColumnUse::Value)
            .unwrap();
        assert_eq!(dict_col.data_type(), &dict_ty);
        assert_eq!(dict_col.value_type(), &IrType::Utf8);

        // Nested Struct-in-Struct `outer.inner IS NULL`: row 1 (inner=None) AND row 2 (outer=None).
        for sel in [
            ColumnSelector::path(["outer", "inner"]),
            ColumnSelector::FieldId(201),
        ] {
            assert!(filter_schema.bind(&sel, ColumnUse::Value).is_err());
            assert_eq!(
                run_query(&nested_bytes, &nested_file, &sel.is_null().into()),
                vec![2, 3]
            );
        }

        // List group `tags IS NULL` works via Name, Path, and FieldId, while repeated element leaf fails.
        for sel in [
            ColumnSelector::name("tags"),
            ColumnSelector::path(["tags"]),
            ColumnSelector::FieldId(300),
        ] {
            assert!(filter_schema.bind(&sel, ColumnUse::Value).is_err());
            assert_eq!(
                run_query(&nested_bytes, &nested_file, &sel.is_null().into()),
                vec![2]
            );
        }
        assert!(
            filter_schema
                .bind(&ColumnSelector::FieldId(301), ColumnUse::Value)
                .is_err()
        );
        assert!(
            filter_schema
                .bind(&ColumnSelector::FieldId(301), ColumnUse::NullCheck)
                .is_err()
        );
    }

    #[test]
    fn evaluates_or_not_and_nested_struct_nulls_with_sql_three_valued_logic() {
        let (bytes, file) = make_sample_file();

        // OR across nullable score, nested struct city (row 2 has NULL struct), and row_number.
        let or_expr = FilterExpr::or([
            col("score").ge(90i32).into(),
            ColumnSelector::path(["request", "city"]).eq("Busan").into(),
            row_number().eq(3i64).into(),
        ]);
        assert_eq!(run_query(&bytes, &file, &or_expr), vec![1, 2, 4]);

        // NOT(score >= 80): SQL 3-valued logic keeps FALSE (row 2: score=50),
        // drops TRUE (rows 0, 3) AND drops NULL (rows 1, 4).
        let not_expr = FilterExpr::negate(col("score").ge(80i32).into());
        assert_eq!(run_query(&bytes, &file, &not_expr), vec![3]);

        // NOT(request.city = "Seoul"): row 2 has NULL struct -> NULL -> dropped!
        // Row 4 has city=None -> dropped! Only Busan (id=2) and Tokyo (id=4) survive.
        let not_nested =
            FilterExpr::negate(ColumnSelector::path(["request", "city"]).eq("Seoul").into());
        assert_eq!(run_query(&bytes, &file, &not_nested), vec![2, 4]);

        // Kleene FALSE AND NULL = FALSE -> NOT(FALSE) = TRUE (id=2).
        let kleene = FilterExpr::negate(FilterExpr::and([
            col("score").ge(80i32).into(),
            ColumnSelector::path(["request", "city"]).eq("Tokyo").into(),
        ]));
        assert_eq!(run_query(&bytes, &file, &kleene), vec![1, 2, 3]);

        // Named virtual column, Leaf, and FieldId selectors inside OR.
        let line_vc = VirtualColumn::row_number_with_offset("line", 10);
        let mixed = FilterExpr::or([
            col("line").eq(11i64).into(),
            ColumnSelector::Leaf(1).eq(50i32).into(),
            ColumnSelector::FieldId(101).eq("Tokyo").into(),
        ]);
        assert_eq!(
            run_query_with_virtuals(&bytes, &file, &mixed, &[line_vc]),
            vec![2, 3, 4]
        );

        // Empty AND -> AlwaysTrue.
        assert_eq!(
            run_query(&bytes, &file, &FilterExpr::and([])),
            vec![1, 2, 3, 4, 5]
        );
    }

    #[test]
    fn handles_duplicate_struct_child_names_and_renamed_schemas() {
        // Struct with two identically named children distinguished by field_id / leaf index.
        let dup_struct = IrType::Struct(Box::new([
            with_id(IrField::new("x", IrType::Int32, false), 10),
            with_id(IrField::new("x", IrType::Int32, false), 20),
        ]));
        let schema = Arc::new(IrSchema::new(vec![
            with_id(IrField::new("id", IrType::Int64, false), 1),
            with_id(IrField::new("s", dup_struct, true), 2),
        ]));
        let ids = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(vec![1i64, 2, 3]),
            0,
            3,
            None,
        )
        .unwrap();
        let x0 = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec(vec![100i32, 200, 300]),
            0,
            3,
            None,
        )
        .unwrap();
        let x1 = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec(vec![7i32, 8, 9]),
            0,
            3,
            None,
        )
        .unwrap();
        let s = IrColumn::from_struct(vec![x0, x1], 0, 3, None).unwrap();
        let batch = IrBatch::try_new(Arc::clone(&schema), vec![ids, s], 3).unwrap();
        let mut writer = ParquetWriter::try_new(Vec::new(), schema).unwrap();
        writer.write(&batch).unwrap();
        let (_meta, bytes) = writer.finish_into_inner().unwrap();
        let bytes = Bytes::from(bytes);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

        // Both duplicate-named children selected in the same ScanFilter::Batch.
        let steps_second =
            ColumnSelector::steps([ColumnStep::name("s"), ColumnStep::field_id("x", 20)]);
        let expr = FilterExpr::or([
            ColumnSelector::Leaf(1).eq(100i32).into(),
            steps_second.eq(9i32).into(),
        ]);
        assert_eq!(run_query(&bytes, &file, &expr), vec![1, 3]);

        // Only the second "x" selected inside NOT.
        let only_second = FilterExpr::negate(ColumnSelector::FieldId(20).eq(8i32).into());
        assert_eq!(run_query(&bytes, &file, &only_second), vec![1, 3]);

        // Renamed schema swapping column names (`score` <-> `request`) via FieldMatching::Position:
        // ColumnSelector::Path uses Parquet paths; ColumnSelector::Name uses IR output names.
        let (sample_bytes, _) = make_sample_file();
        let pos_file = ParquetFile::open(
            &sample_bytes,
            OpenOptions::default()
                .with_schema(SchemaOptions::new().with_field_matching(FieldMatching::Position)),
        )
        .unwrap();
        let renamed_schema = IrSchema::new(vec![
            IrField::new("id_out", IrType::Int64, false),
            IrField::new("request", IrType::Int32, true),
            IrField::new(
                "score",
                IrType::Struct(Box::new([IrField::new("town", IrType::Utf8, true)])),
                true,
            ),
        ]);
        let renamed_file = pos_file.with_requested_schema(&renamed_schema).unwrap();

        // Parquet path ["request", "city"] still targets the struct leaf even though
        // the output schema renamed `score` <-> `request` and `city` -> `town`.
        let renamed_expr = FilterExpr::or([
            ColumnSelector::path(["request", "city"]).eq("Seoul").into(),
            col("request").eq(50i32).into(),
        ]);
        assert_eq!(
            run_query(&sample_bytes, &renamed_file, &renamed_expr),
            vec![1, 3]
        );
    }

    #[test]
    fn rejects_invalid_and_ambiguous_filter_exprs_upfront() {
        let (_bytes, file) = make_sample_file();
        // Unknown column inside OR fails during lower_filter_expr.
        let bad_col = FilterExpr::or([col("missing").eq(1i64).into(), col("id").eq(1i64).into()]);
        assert!(lower_filter_expr(&bad_col, &file, &[]).is_err());

        // Incompatible predicate scalar fails upfront BOTH inside NOT and at top-level Pred.
        assert!(
            lower_filter_expr(
                &FilterExpr::negate(col("id").starts_with("abc").into()),
                &file,
                &[]
            )
            .is_err()
        );
        assert!(lower_filter_expr(&col("id").starts_with("abc").into(), &file, &[]).is_err());

        // NOT(missing.is_not_null().or_null()) still validates the missing column.
        assert!(
            lower_filter_expr(
                &FilterExpr::negate(col("missing").is_not_null().or_null().into()),
                &file,
                &[]
            )
            .is_err()
        );

        // Duplicate field_id across two leaves is rejected as ambiguous.
        let dup_id_schema = Arc::new(IrSchema::new(vec![
            with_id(IrField::new("a", IrType::Int32, false), 7),
            with_id(IrField::new("b", IrType::Int32, false), 7),
        ]));
        let c0 =
            IrColumn::from_typed(&IrType::Int32, IrBuf::from_vec(vec![1i32]), 0, 1, None).unwrap();
        let c1 =
            IrColumn::from_typed(&IrType::Int32, IrBuf::from_vec(vec![2i32]), 0, 1, None).unwrap();
        let batch = IrBatch::try_new(Arc::clone(&dup_id_schema), vec![c0, c1], 1).unwrap();
        let mut writer = ParquetWriter::try_new(Vec::new(), dup_id_schema).unwrap();
        writer.write(&batch).unwrap();
        let (_m, dup_bytes) = writer.finish_into_inner().unwrap();
        let dup_file = ParquetFile::open(&Bytes::from(dup_bytes), OpenOptions::default()).unwrap();

        assert!(
            lower_filter_expr(&ColumnSelector::FieldId(7).eq(1i32).into(), &dup_file, &[]).is_err()
        );
        assert!(
            lower_filter_expr(
                &FilterExpr::negate(ColumnSelector::FieldId(7).eq(1i32).into()),
                &dup_file,
                &[]
            )
            .is_err()
        );
    }

    #[test]
    fn geospatial_columns_bind_and_lower_null_and_binary_filters() {
        use par1_format::types::EdgeInterpolationAlgorithm;
        use par1_ir::values::BinaryValues;

        // Little-endian WKB Point(1.0, 2.0) and Point(3.0, 4.0).
        let mut pt_a = Vec::with_capacity(21);
        pt_a.push(1u8);
        pt_a.extend_from_slice(&1u32.to_le_bytes());
        pt_a.extend_from_slice(&1.0f64.to_le_bytes());
        pt_a.extend_from_slice(&2.0f64.to_le_bytes());

        let mut pt_b = Vec::with_capacity(21);
        pt_b.push(1u8);
        pt_b.extend_from_slice(&1u32.to_le_bytes());
        pt_b.extend_from_slice(&3.0f64.to_le_bytes());
        pt_b.extend_from_slice(&4.0f64.to_le_bytes());

        let schema = Arc::new(IrSchema::new(vec![
            IrField::new("id", IrType::Int32, false),
            IrField::new("geom", IrType::geometry(Some("OGC:CRS84".to_owned())), true),
            IrField::new(
                "geog",
                IrType::geography(None, Some(EdgeInterpolationAlgorithm::SPHERICAL)),
                true,
            ),
        ]));

        let mut data = Vec::new();
        data.extend_from_slice(&pt_a);
        let mid = data.len() as i32;
        data.extend_from_slice(&pt_b);
        let end = data.len() as i32;

        let make_geo_col = || {
            let offsets =
                Offsets::try_new(IrBuf::from_vec(vec![0i32, mid, mid, end]), 0, 3).unwrap();
            let vals = BinaryValues::try_new(offsets, RawBuf::from_vec(data.clone())).unwrap();
            let mut valid = BitBuilder::new(3);
            valid.append(true);
            valid.append(false);
            valid.append(true);
            IrColumn::from_binary(vals, valid.finish_validity()).unwrap()
        };

        let ids = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec(vec![10i32, 20, 30]),
            0,
            3,
            None,
        )
        .unwrap();
        let batch = IrBatch::try_new(
            Arc::clone(&schema),
            vec![ids, make_geo_col(), make_geo_col()],
            3,
        )
        .unwrap();
        let mut writer = ParquetWriter::try_new(Vec::new(), schema).unwrap();
        writer.write(&batch).unwrap();
        let (_meta, bytes) = writer.finish_into_inner().unwrap();
        let bytes = Bytes::from(bytes);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

        let fs = FilterSchema::new(&file, &[]);
        let bound_geom = fs.bind(&col("geom"), ColumnUse::Value).unwrap();
        assert_eq!(
            bound_geom.value_type(),
            &IrType::geometry(Some("OGC:CRS84".to_owned()))
        );
        let bound_geog = fs.bind(&col("geog"), ColumnUse::Value).unwrap();
        assert_eq!(
            bound_geog.value_type(),
            &IrType::geography(None, Some(EdgeInterpolationAlgorithm::SPHERICAL))
        );

        // Pushdown IsNull on Geometry and residual NOT(Eq(WKB)) on Geography.
        let is_null_filters = fs.lower(&col("geom").is_null().into()).unwrap();
        assert!(matches!(is_null_filters.as_slice(), [ScanFilter::Expr(_)]));
        let mut null_ids = Vec::new();
        let mut opts = ScanOptions::new().with_columns(Columns::names(["id"]));
        for f in is_null_filters {
            opts = opts.with_filter(f);
        }
        for b in ParquetReader::open_with(&bytes, opts).unwrap() {
            let b = b.unwrap();
            null_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i32>().unwrap());
        }
        assert_eq!(null_ids, vec![20]);

        let not_a_expr = FilterExpr::negate(col("geog").eq(Bytes::from(pt_a)).into());
        let not_a_filters = fs.lower(&not_a_expr).unwrap();
        let mut opts2 = ScanOptions::new().with_columns(Columns::names(["id"]));
        for f in not_a_filters {
            opts2 = opts2.with_filter(f);
        }
        let mut not_a_ids = Vec::new();
        for b in ParquetReader::open_with(&bytes, opts2).unwrap() {
            let b = b.unwrap();
            not_a_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i32>().unwrap());
        }
        // Row 1 is NULL -> NOT(UNKNOWN) = UNKNOWN -> excluded; only row 2 (id=30) matches.
        assert_eq!(not_a_ids, vec![30]);

        // BboxIntersects pushdown (`ScanFilter::Pred`) and residual `NOT(BboxIntersects)` (`ScanFilter::Batch`).
        let box_a = par1_format::geospatial::BoundingBox::new(0.0, 2.0, 0.0, 3.0);
        let bbox_filters = fs
            .lower(&col("geom").bbox_intersects(box_a).into())
            .unwrap();
        assert!(matches!(bbox_filters.as_slice(), [ScanFilter::Expr(_)]));
        let mut opts_bbox = ScanOptions::new().with_columns(Columns::names(["id"]));
        for f in bbox_filters {
            opts_bbox = opts_bbox.with_filter(f);
        }
        let mut bbox_ids = Vec::new();
        for b in ParquetReader::open_with(&bytes, opts_bbox).unwrap() {
            let b = b.unwrap();
            bbox_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i32>().unwrap());
        }
        assert_eq!(bbox_ids, vec![10]);

        let not_bbox_filters = fs
            .lower(&FilterExpr::negate(
                col("geom").bbox_intersects(box_a).into(),
            ))
            .unwrap();
        assert!(matches!(
            not_bbox_filters.as_slice(),
            [ScanFilter::Batch { .. }]
        ));
        let mut opts_not_bbox = ScanOptions::new().with_columns(Columns::names(["id"]));
        for f in not_bbox_filters {
            opts_not_bbox = opts_not_bbox.with_filter(f);
        }
        let mut not_bbox_ids = Vec::new();
        for b in ParquetReader::open_with(&bytes, opts_not_bbox).unwrap() {
            let b = b.unwrap();
            not_bbox_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i32>().unwrap());
        }
        // Row 1 (id=20) is NULL -> NOT(UNKNOWN) = UNKNOWN -> excluded; only row 2 (id=30) matches.
        assert_eq!(not_bbox_ids, vec![30]);
    }

    #[test]
    fn geospatial_bbox_filters_preserve_parquet_logical_type_when_requested_as_plain_binary() {
        use par1_format::geospatial::BoundingBox;
        use par1_format::types::EdgeInterpolationAlgorithm;
        use par1_ir::values::BinaryValues;

        let wkb_point = |x: f64, y: f64| -> Vec<u8> {
            let mut v = Vec::with_capacity(21);
            v.push(1u8);
            v.extend_from_slice(&1u32.to_le_bytes());
            v.extend_from_slice(&x.to_le_bytes());
            v.extend_from_slice(&y.to_le_bytes());
            v
        };
        let wkb_line = |pts: &[(f64, f64)]| -> Vec<u8> {
            let mut v = Vec::with_capacity(9 + pts.len() * 16);
            v.push(1u8);
            v.extend_from_slice(&2u32.to_le_bytes());
            v.extend_from_slice(&(pts.len() as u32).to_le_bytes());
            for &(x, y) in pts {
                v.extend_from_slice(&x.to_le_bytes());
                v.extend_from_slice(&y.to_le_bytes());
            }
            v
        };

        let make_bin_col = |items: &[Option<&[u8]>]| -> IrColumn {
            let mut offs = Vec::with_capacity(items.len() + 1);
            let mut data = Vec::new();
            let mut valid = BitBuilder::new(items.len());
            offs.push(0i32);
            for item in items {
                if let Some(b) = item {
                    data.extend_from_slice(b);
                    valid.append(true);
                } else {
                    valid.append(false);
                }
                offs.push(data.len() as i32);
            }
            let offsets = Offsets::try_new(IrBuf::from_vec(offs), 0, items.len()).unwrap();
            let vals = BinaryValues::try_new(offsets, RawBuf::from_vec(data)).unwrap();
            IrColumn::from_binary(vals, valid.finish_validity()).unwrap()
        };

        let pt_a = wkb_point(1.0, 2.0);
        let pt_b = wkb_point(20.0, 20.0);
        let line_far = wkb_line(&[(-60.0, 45.0), (60.0, 45.0)]);

        let write_schema = Arc::new(IrSchema::new(vec![
            IrField::new("id", IrType::Int32, false),
            IrField::new("geom", IrType::geometry(None), true),
            IrField::new(
                "geog",
                IrType::geography(None, Some(EdgeInterpolationAlgorithm::SPHERICAL)),
                true,
            ),
            IrField::new("plain_bin", IrType::Binary, true),
        ]));
        let ids = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec(vec![1i32, 2, 3]),
            0,
            3,
            None,
        )
        .unwrap();
        let geom_col = make_bin_col(&[Some(&pt_a), None, Some(&pt_b)]);
        // Row 3 is a LineString outside `north_box` in planar space, which GEOGRAPHY fails closed.
        let geog_col = make_bin_col(&[Some(&pt_a), None, Some(&line_far)]);
        let plain_col = make_bin_col(&[Some(&pt_a), None, Some(&pt_b)]);

        let batch = IrBatch::try_new(
            Arc::clone(&write_schema),
            vec![ids, geom_col, geog_col, plain_col],
            3,
        )
        .unwrap();
        let mut writer = ParquetWriter::try_new(Vec::new(), write_schema).unwrap();
        writer.write(&batch).unwrap();
        let (_meta, raw) = writer.finish_into_inner().unwrap();
        let bytes = Bytes::from(raw);

        let box_a = BoundingBox::new(0.0, 5.0, 0.0, 5.0);
        let north_box = BoundingBox::new(-10.0, 10.0, 55.0, 65.0);

        let req_variants = [
            IrType::Binary,
            IrType::LargeBinary,
            IrType::BinaryView,
            IrType::Dict {
                key: DictKey::I32,
                value: Box::new(IrType::Binary),
                ordered: false,
            },
        ];

        for req_ty in req_variants {
            let req = IrSchema::new(vec![
                IrField::new("id", IrType::Int32, false),
                IrField::new("geom", req_ty.clone(), true),
                IrField::new("geog", req_ty.clone(), true),
                IrField::new("plain_bin", req_ty.clone(), true),
            ]);
            let file = ParquetFile::open(&bytes, OpenOptions::default())
                .unwrap()
                .with_requested_schema(&req)
                .unwrap();
            let fs = FilterSchema::new(&file, &[]);

            // 1. Standalone pushdown on GEOMETRY requested as plain binary/dict-binary.
            let geom_filters = fs
                .lower(&col("geom").bbox_intersects(box_a).into())
                .unwrap();
            assert!(matches!(geom_filters.as_slice(), [ScanFilter::Expr(_)]));
            let opts = ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filters(geom_filters);
            let mut out_ids = Vec::new();
            for b in file.scan(opts).unwrap().into_reader(bytes.clone()) {
                let b = b.unwrap();
                out_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i32>().unwrap());
            }
            assert_eq!(out_ids, vec![1], "pushdown geom for {req_ty:?}");

            // 2. Residual NOT(BboxIntersects) on GEOMETRY requested as plain binary/dict-binary.
            let not_geom = fs
                .lower(&FilterExpr::negate(
                    col("geom").bbox_intersects(box_a).into(),
                ))
                .unwrap();
            assert!(matches!(not_geom.as_slice(), [ScanFilter::Batch { .. }]));
            let opts_not = ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filters(not_geom);
            let mut not_ids = Vec::new();
            for b in file.scan(opts_not).unwrap().into_reader(bytes.clone()) {
                let b = b.unwrap();
                not_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i32>().unwrap());
            }
            assert_eq!(not_ids, vec![3], "residual NOT geom for {req_ty:?}");

            // 3. Residual OR on GEOGRAPHY requested as plain binary keeps GEOGRAPHY fail-closed
            // semantics (row 3 LineString matches `north_box`, row 1 Point matches `box_a`).
            let or_geog = fs
                .lower(&FilterExpr::or([
                    col("geog").bbox_intersects(box_a).into(),
                    col("geog").bbox_intersects(north_box).into(),
                ]))
                .unwrap();
            assert!(matches!(or_geog.as_slice(), [ScanFilter::Batch { .. }]));
            let opts_geog = ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filters(or_geog);
            let mut geog_ids = Vec::new();
            for b in file.scan(opts_geog).unwrap().into_reader(bytes.clone()) {
                let b = b.unwrap();
                geog_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i32>().unwrap());
            }
            assert_eq!(geog_ids, vec![1, 3], "residual OR geog for {req_ty:?}");

            // 4. Plain unannotated BYTE_ARRAY without geospatial logical type is still rejected.
            assert!(
                fs.lower(&col("plain_bin").bbox_intersects(box_a).into())
                    .is_err()
            );
            assert!(
                fs.lower(&FilterExpr::negate(
                    col("plain_bin").bbox_intersects(box_a).into()
                ))
                .is_err()
            );
        }
    }
}
