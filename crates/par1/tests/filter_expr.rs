//! End-to-end integration tests for compound [`FilterExpr`] across native IR,
//! geospatial columns, schema evolution, and typed `par1-row` handles.

#![cfg(all(feature = "reader", feature = "writer"))]

use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use par1::format::geospatial::BoundingBox;
use par1::format::types::EdgeInterpolationAlgorithm;
use par1::ir::buffer::{IrBuf, RawBuf};
use par1::ir::offset::Offsets;
use par1::ir::schema::{DictKey, IrField, IrSchema, IrType, PARQUET_FIELD_ID_META_KEY};
use par1::ir::values::{BinaryValues, Utf8Values};
use par1::ir::{BitBuilder, IrBatch, IrColumn};
use par1::{
    Collation, ColumnSelector, ColumnStep, Columns, FieldMatching, FilterExpr, FloatComparison,
    OpenOptions, ParquetFile, ParquetReader, ParquetWriter, ScanOptions, SchemaOptions, col,
};

fn with_id(field: IrField, id: i32) -> IrField {
    let mut meta = BTreeMap::new();
    meta.insert(PARQUET_FIELD_ID_META_KEY.to_owned(), id.to_string());
    field.with_metadata(meta)
}

fn make_utf8(items: &[Option<&str>]) -> IrColumn {
    let mut offsets = vec![0_i32];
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

fn run_ids(bytes: &Bytes, file: &ParquetFile, expr: FilterExpr) -> Vec<i64> {
    let opts = ScanOptions::new()
        .with_columns(Columns::roots([0]))
        .with_filter(expr);
    let reader: ParquetReader<Bytes> = file.scan(opts).unwrap().into_reader(bytes.clone());
    let mut ids = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        ids.extend_from_slice(batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    }
    ids
}

#[test]
fn binds_selected_column_when_unselected_physical_column_shares_field_id() {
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
            IrBuf::from_vec(vec![1.0_f64, 1.5]),
            0,
            2,
            None,
        )
        .unwrap();
        let unsel_col =
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![2_i64, 3]), 0, 2, None)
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

        assert_eq!(
            file.filter_value_type(&ColumnSelector::FieldId(7), &[])
                .unwrap(),
            IrType::Float64
        );

        let expr = FilterExpr::from(ColumnSelector::FieldId(7).eq(1.0_f64));
        let reader: ParquetReader<Bytes> = file
            .scan(ScanOptions::new().with_filter(expr))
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
    let (_meta, raw) = writer.finish_into_inner().unwrap();
    let bytes = Bytes::from(raw);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // Under Value, only the primitive leaf is eligible -> binds `city` unambiguously.
    assert_eq!(
        file.filter_value_type(&ColumnSelector::FieldId(42), &[])
            .unwrap(),
        IrType::Utf8
    );
    assert!(
        file.scan(
            ScanOptions::new()
                .with_filter(FilterExpr::from(ColumnSelector::FieldId(42).eq("Seoul"),))
        )
        .is_ok()
    );

    // Under NullCheck, both the enclosing group and child leaf match field_id 42 -> ambiguous.
    assert!(
        file.scan(
            ScanOptions::new()
                .with_filter(FilterExpr::from(ColumnSelector::FieldId(42).is_null(),))
        )
        .is_err()
    );
}

#[test]
fn handles_nested_struct_in_struct_dict_and_duplicate_child_names() {
    let inner_ty = IrType::Struct(Box::new([with_id(
        IrField::new("code", IrType::Int32, true),
        202,
    )]));
    let outer_ty = IrType::Struct(Box::new([with_id(
        IrField::new("inner", inner_ty, true),
        201,
    )]));
    let dup_struct = IrType::Struct(Box::new([
        with_id(IrField::new("x", IrType::Int32, false), 10),
        with_id(IrField::new("x", IrType::Int32, false), 20),
    ]));
    let dict_ty = IrType::Dict {
        key: DictKey::I32,
        value: Box::new(IrType::Utf8),
        ordered: false,
    };

    let write_schema = Arc::new(IrSchema::new(vec![
        with_id(IrField::new("id", IrType::Int64, false), 1),
        with_id(IrField::new("outer", outer_ty.clone(), true), 200),
        with_id(IrField::new("dup", dup_struct.clone(), true), 2),
        with_id(IrField::new("tag_dict", IrType::Utf8, true), 400),
    ]));
    let req_schema = IrSchema::new(vec![
        with_id(IrField::new("id", IrType::Int64, false), 1),
        with_id(IrField::new("outer", outer_ty, true), 200),
        with_id(IrField::new("dup", dup_struct, true), 2),
        with_id(IrField::new("tag_dict", dict_ty, true), 400),
    ]);

    let ids = IrColumn::from_typed(
        &IrType::Int64,
        IrBuf::from_vec(vec![1_i64, 2, 3]),
        0,
        3,
        None,
    )
    .unwrap();
    let codes = IrColumn::from_typed(
        &IrType::Int32,
        IrBuf::from_vec(vec![10_i32, 20, 30]),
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
    let x0 = IrColumn::from_typed(
        &IrType::Int32,
        IrBuf::from_vec(vec![100_i32, 200, 300]),
        0,
        3,
        None,
    )
    .unwrap();
    let x1 = IrColumn::from_typed(
        &IrType::Int32,
        IrBuf::from_vec(vec![7_i32, 8, 9]),
        0,
        3,
        None,
    )
    .unwrap();
    let dup = IrColumn::from_struct(vec![x0, x1], 0, 3, None).unwrap();
    let dict_vals = make_utf8(&[Some("a"), Some("b"), None]);

    let batch = IrBatch::try_new(
        Arc::clone(&write_schema),
        vec![ids, outer, dup, dict_vals],
        3,
    )
    .unwrap();
    let mut writer = ParquetWriter::try_new(Vec::new(), write_schema).unwrap();
    writer.write(&batch).unwrap();
    let (_meta, raw) = writer.finish_into_inner().unwrap();
    let bytes = Bytes::from(raw);
    let file = ParquetFile::open(
        &bytes,
        OpenOptions::default()
            .with_schema(SchemaOptions::new().with_field_matching(FieldMatching::FieldId)),
    )
    .unwrap()
    .with_requested_schema(&req_schema)
    .unwrap();

    // Dict column peels to element value type.
    assert_eq!(
        file.filter_value_type(&col("tag_dict"), &[]).unwrap(),
        IrType::Utf8
    );

    // Nested Struct-in-Struct `outer.inner IS NULL`: row 1 (inner=None) AND row 2 (outer=None).
    for sel in [
        ColumnSelector::path(["outer", "inner"]),
        ColumnSelector::FieldId(201),
    ] {
        assert!(file.filter_value_type(&sel, &[]).is_err());
        assert_eq!(
            run_ids(&bytes, &file, FilterExpr::from(sel.is_null())),
            vec![2, 3]
        );
    }

    // Both duplicate-named struct children selected inside one OR expression.
    let steps_second =
        ColumnSelector::steps([ColumnStep::name("dup"), ColumnStep::field_id("x", 20)]);
    let expr = ColumnSelector::FieldId(10)
        .eq(100_i32)
        .or(steps_second.eq(9_i32));
    assert_eq!(run_ids(&bytes, &file, expr), vec![1, 3]);

    let only_second = !ColumnSelector::FieldId(20).eq(8_i32);
    assert_eq!(run_ids(&bytes, &file, only_second), vec![1, 3]);
}

#[test]
fn renamed_position_schema_resolves_parquet_paths_and_output_names() {
    let req_ty = IrType::Struct(Box::new([IrField::new("city", IrType::Utf8, true)]));
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("score", IrType::Int32, true),
        IrField::new("request", req_ty, true),
    ]));
    let ids = IrColumn::from_typed(
        &IrType::Int64,
        IrBuf::from_vec(vec![1_i64, 2, 3]),
        0,
        3,
        None,
    )
    .unwrap();
    let scores = IrColumn::from_typed(
        &IrType::Int32,
        IrBuf::from_vec(vec![95_i32, 80, 50]),
        0,
        3,
        None,
    )
    .unwrap();
    let city = make_utf8(&[Some("Seoul"), Some("Busan"), None]);
    let request = IrColumn::from_struct(vec![city], 0, 3, None).unwrap();
    let batch = IrBatch::try_new(Arc::clone(&schema), vec![ids, scores, request], 3).unwrap();
    let mut writer = ParquetWriter::try_new(Vec::new(), schema).unwrap();
    writer.write(&batch).unwrap();
    let (_meta, raw) = writer.finish_into_inner().unwrap();
    let bytes = Bytes::from(raw);

    let pos_file = ParquetFile::open(
        &bytes,
        OpenOptions::default()
            .with_schema(SchemaOptions::new().with_field_matching(FieldMatching::Position)),
    )
    .unwrap();
    let renamed = IrSchema::new(vec![
        IrField::new("id_out", IrType::Int64, false),
        IrField::new("request", IrType::Int32, true),
        IrField::new(
            "score",
            IrType::Struct(Box::new([IrField::new("town", IrType::Utf8, true)])),
            true,
        ),
    ]);
    let renamed_file = pos_file.with_requested_schema(&renamed).unwrap();

    let expr = ColumnSelector::path(["request", "city"])
        .eq("Seoul")
        .or(col("request").eq(50_i32));
    assert_eq!(run_ids(&bytes, &renamed_file, expr), vec![1, 3]);
}

#[test]
fn geospatial_filter_expr_preserves_parquet_logical_type_across_plain_binary_requests() {
    let wkb_point = |x: f64, y: f64| -> Vec<u8> {
        let mut v = Vec::with_capacity(21);
        v.push(1_u8);
        v.extend_from_slice(&1_u32.to_le_bytes());
        v.extend_from_slice(&x.to_le_bytes());
        v.extend_from_slice(&y.to_le_bytes());
        v
    };
    let wkb_line = |pts: &[(f64, f64)]| -> Vec<u8> {
        let mut v = Vec::with_capacity(9 + pts.len() * 16);
        v.push(1_u8);
        v.extend_from_slice(&2_u32.to_le_bytes());
        v.extend_from_slice(&(pts.len() as u32).to_le_bytes());
        for &(x, y) in pts {
            v.extend_from_slice(&x.to_le_bytes());
            v.extend_from_slice(&y.to_le_bytes());
        }
        v
    };
    let make_bin_col = |items: &[Option<&[u8]>]| -> IrColumn {
        let mut offs = vec![0_i32];
        let mut data = Vec::new();
        let mut valid = BitBuilder::new(items.len());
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
        IrField::new("id", IrType::Int64, false),
        IrField::new("geom", IrType::geometry(Some("OGC:CRS84".to_owned())), true),
        IrField::new(
            "geog",
            IrType::geography(None, Some(EdgeInterpolationAlgorithm::SPHERICAL)),
            true,
        ),
        IrField::new("plain_bin", IrType::Binary, true),
    ]));
    let ids = IrColumn::from_typed(
        &IrType::Int64,
        IrBuf::from_vec(vec![1_i64, 2, 3]),
        0,
        3,
        None,
    )
    .unwrap();
    let batch = IrBatch::try_new(
        Arc::clone(&write_schema),
        vec![
            ids,
            make_bin_col(&[Some(&pt_a), None, Some(&pt_b)]),
            make_bin_col(&[Some(&pt_a), None, Some(&line_far)]),
            make_bin_col(&[Some(&pt_a), None, Some(&pt_b)]),
        ],
        3,
    )
    .unwrap();
    let mut writer = ParquetWriter::try_new(Vec::new(), write_schema).unwrap();
    writer.write(&batch).unwrap();
    let (_meta, raw) = writer.finish_into_inner().unwrap();
    let bytes = Bytes::from(raw);

    let box_a = BoundingBox::new(0.0, 5.0, 0.0, 5.0);
    let north_box = BoundingBox::new(-10.0, 10.0, 55.0, 65.0);

    let default_file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    assert_eq!(
        default_file.filter_value_type(&col("geom"), &[]).unwrap(),
        IrType::geometry(Some("OGC:CRS84".to_owned()))
    );
    assert_eq!(
        default_file.filter_value_type(&col("geog"), &[]).unwrap(),
        IrType::geography(None, Some(EdgeInterpolationAlgorithm::SPHERICAL))
    );

    for req_ty in [
        IrType::Binary,
        IrType::LargeBinary,
        IrType::BinaryView,
        IrType::Dict {
            key: DictKey::I32,
            value: Box::new(IrType::Binary),
            ordered: false,
        },
    ] {
        let req = IrSchema::new(vec![
            IrField::new("id", IrType::Int64, false),
            IrField::new("geom", req_ty.clone(), true),
            IrField::new("geog", req_ty.clone(), true),
            IrField::new("plain_bin", req_ty.clone(), true),
        ]);
        let file = ParquetFile::open(&bytes, OpenOptions::default())
            .unwrap()
            .with_requested_schema(&req)
            .unwrap();

        assert_eq!(
            run_ids(
                &bytes,
                &file,
                FilterExpr::from(col("geom").bbox_intersects(box_a))
            ),
            vec![1]
        );
        assert_eq!(
            run_ids(&bytes, &file, !col("geom").bbox_intersects(box_a)),
            vec![3]
        );
        assert_eq!(
            run_ids(
                &bytes,
                &file,
                col("geog")
                    .bbox_intersects(box_a)
                    .or(col("geog").bbox_intersects(north_box)),
            ),
            vec![1, 3]
        );
        assert!(
            file.scan(
                ScanOptions::new()
                    .with_filter(FilterExpr::from(col("plain_bin").bbox_intersects(box_a),))
            )
            .is_err()
        );
        assert!(
            file.scan(ScanOptions::new().with_filter(!col("plain_bin").bbox_intersects(box_a)))
                .is_err()
        );
    }
}

#[cfg(all(feature = "row", feature = "derive"))]
#[test]
fn typed_parquet_row_cols_compose_into_filter_expr() {
    use par1::{ParquetRow, RowReader, write_to_bytes};

    #[derive(Debug, PartialEq, ParquetRow)]
    struct Order {
        order_id: i64,
        country: String,
        amount: i64,
        cancelled: Option<bool>,
        score: Option<f64>,
    }

    let rows = vec![
        Order {
            order_id: 1,
            country: "kr".into(),
            amount: 120,
            cancelled: Some(false),
            score: Some(1.0),
        },
        Order {
            order_id: 2,
            country: "KR".into(),
            amount: 150,
            cancelled: None,
            score: Some(f64::NAN),
        },
        Order {
            order_id: 3,
            country: "JP".into(),
            amount: 150,
            cancelled: Some(false),
            score: Some(2.0),
        },
        Order {
            order_id: 4,
            country: "JP".into(),
            amount: 250,
            cancelled: Some(false),
            score: Some(3.0),
        },
        Order {
            order_id: 5,
            country: "KR".into(),
            amount: 300,
            cancelled: Some(true),
            score: Some(4.0),
        },
    ];

    let bytes = write_to_bytes(&rows).unwrap();
    let c = Order::cols();
    let kr = c
        .country
        .eq("KR")
        .with_collation(Collation::AsciiCaseInsensitive)
        .and(c.amount.ge(100_i64));
    let jp = c.country.eq("JP").and(c.amount.ge(200_i64));
    let expr = kr.or(jp).and(!c.cancelled.eq(true));

    let matched: Vec<Order> =
        RowReader::<Order, _>::open_with(bytes.clone(), ScanOptions::new().with_filter(expr))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    // Row 2 has cancelled=None -> NOT(UNKNOWN) = UNKNOWN -> excluded.
    // Row 3 has JP with amount=150 -> excluded.
    // Row 5 has cancelled=true -> excluded.
    // Row 1 ("kr" via ASCII case folding) and row 4 (JP, 250) survive.
    assert_eq!(
        matched.iter().map(|r| r.order_id).collect::<Vec<_>>(),
        vec![1, 4]
    );

    // FloatComparison inside typed FilterExpr OR.
    let nan_expr = c
        .score
        .gt(3.5_f64)
        .with_float_comparison(FloatComparison::NanGreatest)
        .or(c.order_id.eq(3_i64));
    let nan_matched: Vec<Order> =
        RowReader::<Order, _>::open_with(bytes, ScanOptions::new().with_filter(nan_expr))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    assert_eq!(
        nan_matched.iter().map(|r| r.order_id).collect::<Vec<_>>(),
        vec![2, 3, 5]
    );
}

#[test]
fn compound_expr_prunes_bloom_cross_column_page_index_virtual_and_respects_unfiltered() {
    use par1::format::schema::ColumnPath;
    use par1::writer::{BloomFilterOptions, ColumnOptions, StatisticsLevel, WriteOptions};
    use par1::{PruningOptions, Rows, ScanPoll, SkipReason, row_group_index};

    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("user_id", IrType::Int64, false),
        IrField::new("order_id", IrType::Int64, false),
        IrField::new("amount", IrType::Int64, true),
    ]));

    let make_batch = |rows: &[(i64, i64, i64, Option<i64>)]| -> IrBatch {
        let ids = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(rows.iter().map(|r| r.0).collect()),
            0,
            rows.len(),
            None,
        )
        .unwrap();
        let users = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(rows.iter().map(|r| r.1).collect()),
            0,
            rows.len(),
            None,
        )
        .unwrap();
        let orders = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(rows.iter().map(|r| r.2).collect()),
            0,
            rows.len(),
            None,
        )
        .unwrap();
        let mut amt_vals = Vec::with_capacity(rows.len());
        let mut amt_valid = BitBuilder::new(rows.len());
        for r in rows {
            amt_valid.append(r.3.is_some());
            amt_vals.push(r.3.unwrap_or(0));
        }
        let amounts = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(amt_vals),
            0,
            rows.len(),
            amt_valid.finish_validity(),
        )
        .unwrap();
        IrBatch::try_new(
            Arc::clone(&schema),
            vec![ids, users, orders, amounts],
            rows.len(),
        )
        .unwrap()
    };

    // 1. Cross-column OR Bloom pruning: `user_id == 42 OR order_id == 99` with
    //    statistics disabled on `user_id` and `order_id` but Bloom filters enabled.
    //    Also enable page-level statistics on `amount` with 4 rows per page so
    //    implied predicates prune pages within a surviving row group!
    let opts = WriteOptions::new()
        .with_data_page_rows(4)
        .with_statistics(StatisticsLevel::Page)
        .with_column(
            ColumnPath::from(vec!["user_id".to_owned()]),
            ColumnOptions::new()
                .with_statistics(StatisticsLevel::None)
                .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.001).with_ndv(16))),
        )
        .with_column(
            ColumnPath::from(vec!["order_id".to_owned()]),
            ColumnOptions::new()
                .with_statistics(StatisticsLevel::None)
                .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.001).with_ndv(16))),
        );
    let mut writer = ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();
    // RG 0: neither user_id=42 nor order_id=99 -> BloomPruned!
    writer
        .write(&make_batch(&[
            (1, 10, 100, Some(500)),
            (2, 11, 101, Some(500)),
            (3, 12, 102, Some(500)),
            (4, 13, 103, Some(500)),
        ]))
        .unwrap();
    writer.flush_row_group().unwrap();
    // RG 1: 3 pages of 4 rows on `amount`:
    //   page 0: amount 10..40 (pruned by implied `amount >= 100`!)
    //   page 1: amount 110..140 (kept; row id=6 has user_id=42)
    //   page 2: amount 210..240 (kept; row id=11 has order_id=99)
    writer
        .write(&make_batch(&[
            (5, 42, 1, Some(10)),
            (6, 1, 99, Some(20)),
            (7, 2, 2, Some(30)),
            (8, 3, 3, Some(40)),
            (9, 4, 4, Some(110)),
            (10, 42, 5, Some(120)),
            (11, 5, 99, Some(130)),
            (12, 6, 6, Some(140)),
            (13, 7, 7, Some(210)),
            (14, 8, 8, Some(220)),
            (15, 9, 99, Some(230)),
            (16, 10, 10, Some(240)),
        ]))
        .unwrap();
    writer.flush_row_group().unwrap();
    let (_meta, raw) = writer.finish_into_inner().unwrap();
    let bytes = Bytes::from(raw);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // Cross-column OR Bloom pruning: RG 0 excluded by Bloom!
    let cross_bloom_expr = col("user_id").eq(42_i64).or(col("order_id").eq(99_i64));
    let mut scan = file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(cross_bloom_expr),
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
                    let slice = bytes.slice(req.range.start as usize..req.range.end as usize);
                    scan.complete(req.id, slice).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(skipped, vec![(0, SkipReason::BloomPruned)]);
    assert_eq!(ids, vec![5, 6, 10, 11, 15]);

    // Compound OR with implied `amount >= 100` prunes page 0 of RG 1 via ColumnIndex!
    let page_expr = (col("user_id").eq(42_i64).and(col("amount").ge(100_i64)))
        .or(col("order_id").eq(99_i64).and(col("amount").ge(200_i64)));
    let mut pi_reader: ParquetReader<Bytes> = file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(page_expr.clone()),
        )
        .unwrap()
        .into_reader(bytes.clone());
    let mut pi_ids = Vec::new();
    for b in &mut pi_reader {
        let b = b.unwrap();
        pi_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    }
    assert_eq!(pi_ids, vec![10, 15]);
    assert!(
        pi_reader.metrics().page_index_pages_pruned >= 1,
        "expected implied `amount >= 100` to prune page 0, metrics={:?}",
        pi_reader.metrics()
    );

    // Virtual + physical OR: `row_group_index() == 0 OR amount >= 1000`.
    // RG 0 is AllMatched with 0 bytes read for `amount`; RG 1 is StatsPruned (max amount 240)!
    let virt_phys = row_group_index().eq(0_i64).or(col("amount").ge(1000_i64));
    let mut vp_reader: ParquetReader<Bytes> = file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_filter(virt_phys.clone()),
        )
        .unwrap()
        .into_reader(bytes.clone());
    let mut vp_rows = 0usize;
    for b in &mut vp_reader {
        vp_rows += b.unwrap().num_rows();
    }
    assert_eq!(vp_rows, 4);
    assert_eq!(vp_reader.metrics().compressed_bytes_consumed, 0);
    assert_eq!(vp_reader.metrics().row_groups_pruned, 1);

    // `apply_filters = false` on RG 1 bypasses compound expression pruning on RG 1.
    let rows_unfiltered = Rows::builder()
        .row_group(0, ..)
        .row_group_unfiltered(1, ..)
        .build();
    assert_eq!(
        run_ids_with_opts(
            &bytes,
            &file,
            ScanOptions::new()
                .with_rows(rows_unfiltered)
                .with_filter(virt_phys),
        ),
        (1..=16).collect::<Vec<_>>()
    );

    // `DECODE_ONLY` matches full pruning on compound expressions.
    assert_eq!(
        run_ids_with_opts(
            &bytes,
            &file,
            ScanOptions::new()
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(page_expr),
        ),
        vec![10, 15]
    );
}

fn run_ids_with_opts(bytes: &Bytes, file: &ParquetFile, opts: ScanOptions) -> Vec<i64> {
    let opts = opts.with_columns(Columns::roots([0]));
    let reader: ParquetReader<Bytes> = file.scan(opts).unwrap().into_reader(bytes.clone());
    let mut ids = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        ids.extend_from_slice(batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    }
    ids
}

#[test]
fn randomized_three_valued_pruning_matches_row_by_row_reference() {
    use par1::format::schema::ColumnPath;
    use par1::writer::{BloomFilterOptions, ColumnOptions, StatisticsLevel, WriteOptions};
    use par1::{PruningOptions, row_group_index, row_number};

    // Deterministic xorshift64 PRNG so test is reproducible with zero extra dev-deps.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn usize(&mut self, bound: usize) -> usize {
            (self.next() as usize) % bound
        }
    }

    #[derive(Clone)]
    struct Row {
        id: i64,
        rg: i64,
        rn: i64,
        i32_col: Option<i32>,
        tag: Option<&'static str>,
        flt: Option<f64>,
        flag: Option<bool>,
        struct_present: bool,
        struct_val: Option<i32>,
    }

    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("i32_col", IrType::Int32, true),
        IrField::new("tag", IrType::Utf8, true),
        IrField::new("flt", IrType::Float64, true),
        IrField::new("flag", IrType::Boolean, true),
        IrField::new(
            "nested",
            IrType::Struct(Box::new([IrField::new("v", IrType::Int32, true)])),
            true,
        ),
    ]));

    // 6 diverse row groups:
    // - RG 0: constant tag="KR" (no nulls), finite floats including -0.0/+0.0, non-null struct
    // - RG 1: all NULLs across nullable columns (tests all-null 3VL)
    // - RG 2: all NaN floats, negative ints, NULL structs
    // - RG 3: mixed values, NULLs, NaNs, ±inf, ±0.0
    // - RG 4: tag all "JP", moderate i32_col, flag all false
    // - RG 5: wide mix with duplicates and NULLs
    type RgRowSpec = (
        Option<i32>,
        Option<&'static str>,
        Option<f64>,
        Option<bool>,
        bool,
        Option<i32>,
    );
    let rg_specs: Vec<Vec<RgRowSpec>> = vec![
        vec![
            (Some(10), Some("KR"), Some(-0.0), Some(false), true, Some(1)),
            (Some(20), Some("KR"), Some(0.0), Some(false), true, Some(2)),
            (Some(30), Some("KR"), Some(5.0), Some(false), true, Some(3)),
            (Some(40), Some("KR"), Some(10.0), Some(false), true, Some(4)),
        ],
        vec![
            (None, None, None, None, false, None),
            (None, None, None, None, false, None),
            (None, None, None, None, false, None),
            (None, None, None, None, false, None),
        ],
        vec![
            (
                Some(-50),
                Some("US"),
                Some(f64::NAN),
                Some(true),
                false,
                None,
            ),
            (
                Some(-10),
                Some("US"),
                Some(f64::NAN),
                Some(true),
                true,
                None,
            ),
            (
                Some(-5),
                Some("US"),
                Some(-f64::NAN),
                Some(true),
                false,
                None,
            ),
            (
                Some(-1),
                Some("US"),
                Some(f64::NAN),
                Some(true),
                true,
                Some(-1),
            ),
        ],
        vec![
            (
                Some(0),
                Some("KR"),
                Some(f64::NEG_INFINITY),
                Some(false),
                true,
                Some(0),
            ),
            (None, Some("JP"), Some(f64::NAN), None, true, None),
            (
                Some(100),
                None,
                Some(f64::INFINITY),
                Some(true),
                false,
                None,
            ),
            (
                Some(200),
                Some("jp"),
                Some(-0.0),
                Some(false),
                true,
                Some(200),
            ),
        ],
        vec![
            (
                Some(100),
                Some("JP"),
                Some(1.0),
                Some(false),
                true,
                Some(10),
            ),
            (
                Some(120),
                Some("JP"),
                Some(2.0),
                Some(false),
                true,
                Some(20),
            ),
            (
                Some(150),
                Some("JP"),
                Some(3.0),
                Some(false),
                true,
                Some(30),
            ),
            (
                Some(150),
                Some("JP"),
                Some(4.0),
                Some(false),
                true,
                Some(40),
            ),
        ],
        vec![
            (Some(50), Some("KR"), Some(1.5), Some(false), true, Some(5)),
            (
                Some(250),
                Some("JP"),
                Some(f64::NAN),
                Some(false),
                true,
                None,
            ),
            (None, Some("US"), Some(0.0), None, false, None),
            (Some(10), Some("KR"), Some(-5.0), Some(true), true, Some(1)),
        ],
    ];

    let mut all_rows = Vec::new();
    let mut next_id = 1_i64;
    let mut rn = 0_i64;
    for (rg_idx, spec) in rg_specs.iter().enumerate() {
        for &(iv, tv, fv, bv, sp, sv) in spec {
            all_rows.push(Row {
                id: next_id,
                rg: rg_idx as i64,
                rn,
                i32_col: iv,
                tag: tv,
                flt: fv,
                flag: bv,
                struct_present: sp,
                struct_val: if sp { sv } else { None },
            });
            next_id += 1;
            rn += 1;
        }
    }

    // Write two files: one with full stats + Bloom filters + 2-row pages, and one
    // with `tag` stats stripped (so Bloom + mixed missing stats are both exercised).
    let build_file = |strip_tag_stats: bool| -> (Bytes, ParquetFile) {
        let mut opts = WriteOptions::new()
            .with_data_page_rows(2)
            .with_statistics(StatisticsLevel::Page)
            .with_column(
                ColumnPath::from(vec!["tag".to_owned()]),
                ColumnOptions::new()
                    .with_statistics(if strip_tag_stats {
                        StatisticsLevel::None
                    } else {
                        StatisticsLevel::Page
                    })
                    .with_bloom_filter(Some(
                        BloomFilterOptions::new().with_fpp(0.001).with_ndv(16),
                    )),
            )
            .with_column(
                ColumnPath::from(vec!["i32_col".to_owned()]),
                ColumnOptions::new().with_bloom_filter(Some(
                    BloomFilterOptions::new().with_fpp(0.001).with_ndv(16),
                )),
            );
        opts = opts.with_max_row_group_rows(Some(1024));
        let mut writer =
            ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();

        let mut row_cursor = 0usize;
        for spec in &rg_specs {
            let n = spec.len();
            let mut ids = Vec::with_capacity(n);
            let mut i32s = Vec::with_capacity(n);
            let mut i32_v = BitBuilder::new(n);
            let mut tags = Vec::with_capacity(n);
            let mut flts = Vec::with_capacity(n);
            let mut flt_v = BitBuilder::new(n);
            let mut flags = BitBuilder::new(n);
            let mut flag_v = BitBuilder::new(n);
            let mut s_v = BitBuilder::new(n);
            let mut svs = Vec::with_capacity(n);
            let mut sv_v = BitBuilder::new(n);

            for &(iv, tv, fv, bv, sp, sv) in spec {
                ids.push(all_rows[row_cursor].id);
                row_cursor += 1;
                i32_v.append(iv.is_some());
                i32s.push(iv.unwrap_or(0));
                tags.push(tv);
                flt_v.append(fv.is_some());
                flts.push(fv.unwrap_or(0.0));
                flag_v.append(bv.is_some());
                flags.append(bv.unwrap_or(false));
                s_v.append(sp);
                sv_v.append(sv.is_some());
                svs.push(sv.unwrap_or(0));
            }
            let id_col =
                IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(ids), 0, n, None).unwrap();
            let i32_col = IrColumn::from_typed(
                &IrType::Int32,
                IrBuf::from_vec(i32s),
                0,
                n,
                i32_v.finish_validity(),
            )
            .unwrap();
            let tag_col = make_utf8(&tags);
            let flt_col = IrColumn::from_typed(
                &IrType::Float64,
                IrBuf::from_vec(flts),
                0,
                n,
                flt_v.finish_validity(),
            )
            .unwrap();
            let flag_bits = RawBuf::from_vec(flags.finish_bit_buf().mask().bytes().to_vec());
            let flag_col = IrColumn::from_bool(flag_bits, 0, n, flag_v.finish_validity()).unwrap();
            let sv_col = IrColumn::from_typed(
                &IrType::Int32,
                IrBuf::from_vec(svs),
                0,
                n,
                sv_v.finish_validity(),
            )
            .unwrap();
            let struct_col =
                IrColumn::from_struct(vec![sv_col], 0, n, s_v.finish_validity()).unwrap();
            let batch = IrBatch::try_new(
                Arc::clone(&schema),
                vec![id_col, i32_col, tag_col, flt_col, flag_col, struct_col],
                n,
            )
            .unwrap();
            writer.write(&batch).unwrap();
            writer.flush_row_group().unwrap();
        }
        let (_meta, raw) = writer.finish_into_inner().unwrap();
        let bytes = Bytes::from(raw);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        (bytes, file)
    };

    let (bytes_full, file_full) = build_file(false);
    let (bytes_stripped, file_stripped) = build_file(true);

    #[derive(Clone)]
    enum RefExpr {
        Lit(Option<bool>),
        Not(Box<RefExpr>),
        And(Vec<RefExpr>),
        Or(Vec<RefExpr>),
        I32Eq(i32, bool),
        I32Ge(i32, bool),
        I32Le(i32, bool),
        I32IsNull,
        TagEq(&'static str, bool, bool), // (val, ascii_ci, or_null)
        TagIsNull,
        FltGe(f64, FloatComparison),
        FltEq(f64, FloatComparison),
        FlagEq(bool),
        StructIsNull,
        StructValEq(i32),
        RgEq(i64),
        RnGe(i64),
    }

    fn cmp_f64_mode(a: f64, b: f64, mode: FloatComparison) -> std::cmp::Ordering {
        fn total_key(v: f64) -> i64 {
            let mut b = v.to_bits();
            if b == 0x8000_0000_0000_0000 {
                b = 0;
            }
            let s = b as i64;
            s ^ (((s >> 63) as u64) >> 1) as i64
        }
        fn ng_key(v: f64) -> i64 {
            if v.is_nan() { i64::MAX } else { total_key(v) }
        }
        match mode {
            FloatComparison::TotalOrder => total_key(a).cmp(&total_key(b)),
            FloatComparison::NanGreatest => ng_key(a).cmp(&ng_key(b)),
            _ => unreachable!(),
        }
    }

    fn eval_ref(e: &RefExpr, r: &Row) -> Option<bool> {
        match e {
            RefExpr::Lit(v) => *v,
            RefExpr::Not(inner) => eval_ref(inner, r).map(|b| !b),
            RefExpr::And(cs) => {
                let mut has_unk = false;
                for c in cs {
                    match eval_ref(c, r) {
                        Some(false) => return Some(false),
                        None => has_unk = true,
                        Some(true) => {}
                    }
                }
                if has_unk { None } else { Some(true) }
            }
            RefExpr::Or(cs) => {
                let mut has_unk = false;
                for c in cs {
                    match eval_ref(c, r) {
                        Some(true) => return Some(true),
                        None => has_unk = true,
                        Some(false) => {}
                    }
                }
                if has_unk { None } else { Some(false) }
            }
            RefExpr::I32Eq(v, or_null) => match r.i32_col {
                Some(x) => Some(x == *v),
                None => (*or_null).then_some(true),
            },
            RefExpr::I32Ge(v, or_null) => match r.i32_col {
                Some(x) => Some(x >= *v),
                None => (*or_null).then_some(true),
            },
            RefExpr::I32Le(v, or_null) => match r.i32_col {
                Some(x) => Some(x <= *v),
                None => (*or_null).then_some(true),
            },
            RefExpr::I32IsNull => Some(r.i32_col.is_none()),
            RefExpr::TagEq(v, ci, or_null) => match r.tag {
                Some(x) => Some(if *ci {
                    x.eq_ignore_ascii_case(v)
                } else {
                    x == *v
                }),
                None => (*or_null).then_some(true),
            },
            RefExpr::TagIsNull => Some(r.tag.is_none()),
            RefExpr::FltGe(v, mode) => r.flt.map(|x| match mode {
                FloatComparison::Ieee => x >= *v,
                _ => cmp_f64_mode(x, *v, *mode).is_ge(),
            }),
            RefExpr::FltEq(v, mode) => r.flt.map(|x| match mode {
                FloatComparison::Ieee => x == *v,
                _ => cmp_f64_mode(x, *v, *mode).is_eq(),
            }),
            RefExpr::FlagEq(v) => r.flag.map(|x| x == *v),
            RefExpr::StructIsNull => Some(!r.struct_present),
            RefExpr::StructValEq(v) => r.struct_val.map(|x| x == *v),
            RefExpr::RgEq(v) => Some(r.rg == *v),
            RefExpr::RnGe(v) => Some(r.rn >= *v),
        }
    }

    fn to_filter_expr(e: &RefExpr) -> FilterExpr {
        match e {
            RefExpr::Lit(Some(b)) => FilterExpr::from(*b),
            RefExpr::Lit(None) => FilterExpr::unknown(),
            RefExpr::Not(inner) => !to_filter_expr(inner),
            RefExpr::And(cs) => FilterExpr::all(cs.iter().map(to_filter_expr)),
            RefExpr::Or(cs) => FilterExpr::any(cs.iter().map(to_filter_expr)),
            RefExpr::I32Eq(v, or_null) => {
                let c = col("i32_col").eq(*v);
                FilterExpr::from(if *or_null { c.or_null() } else { c })
            }
            RefExpr::I32Ge(v, or_null) => {
                let c = col("i32_col").ge(*v);
                FilterExpr::from(if *or_null { c.or_null() } else { c })
            }
            RefExpr::I32Le(v, or_null) => {
                let c = col("i32_col").le(*v);
                FilterExpr::from(if *or_null { c.or_null() } else { c })
            }
            RefExpr::I32IsNull => FilterExpr::from(col("i32_col").is_null()),
            RefExpr::TagEq(v, ci, or_null) => {
                let mut c = col("tag").eq(*v);
                if *ci {
                    c = c.with_collation(Collation::AsciiCaseInsensitive);
                }
                if *or_null {
                    c = c.or_null();
                }
                FilterExpr::from(c)
            }
            RefExpr::TagIsNull => FilterExpr::from(col("tag").is_null()),
            RefExpr::FltGe(v, mode) => {
                FilterExpr::from(col("flt").ge(*v).with_float_comparison(*mode))
            }
            RefExpr::FltEq(v, mode) => {
                FilterExpr::from(col("flt").eq(*v).with_float_comparison(*mode))
            }
            RefExpr::FlagEq(v) => FilterExpr::from(col("flag").eq(*v)),
            RefExpr::StructIsNull => FilterExpr::from(col("nested").is_null()),
            RefExpr::StructValEq(v) => {
                FilterExpr::from(ColumnSelector::path(["nested", "v"]).eq(*v))
            }
            RefExpr::RgEq(v) => FilterExpr::from(row_group_index().eq(*v)),
            RefExpr::RnGe(v) => FilterExpr::from(row_number().ge(*v)),
        }
    }

    fn gen_leaf(rng: &mut Rng) -> RefExpr {
        let i32_pool = [-50, -1, 0, 10, 50, 100, 150, 200, 250];
        let tag_pool = ["KR", "JP", "US", "jp", "ZZ"];
        let flt_pool = [f64::NEG_INFINITY, -5.0, -0.0, 0.0, 2.5, 10.0, f64::NAN];
        let modes = [
            FloatComparison::Ieee,
            FloatComparison::NanGreatest,
            FloatComparison::TotalOrder,
        ];
        match rng.usize(15) {
            0 => RefExpr::Lit(match rng.usize(3) {
                0 => Some(true),
                1 => Some(false),
                _ => None,
            }),
            1 => RefExpr::I32Eq(i32_pool[rng.usize(i32_pool.len())], rng.usize(4) == 0),
            2 => RefExpr::I32Ge(i32_pool[rng.usize(i32_pool.len())], rng.usize(4) == 0),
            3 => RefExpr::I32Le(i32_pool[rng.usize(i32_pool.len())], rng.usize(4) == 0),
            4 => RefExpr::I32IsNull,
            5 => RefExpr::TagEq(
                tag_pool[rng.usize(tag_pool.len())],
                rng.usize(3) == 0,
                rng.usize(4) == 0,
            ),
            6 => RefExpr::TagIsNull,
            7 => RefExpr::FltGe(
                flt_pool[rng.usize(flt_pool.len())],
                modes[rng.usize(modes.len())],
            ),
            8 => RefExpr::FltEq(
                flt_pool[rng.usize(flt_pool.len())],
                modes[rng.usize(modes.len())],
            ),
            9 => RefExpr::FlagEq(rng.usize(2) == 0),
            10 => RefExpr::StructIsNull,
            11 => RefExpr::StructValEq(i32_pool[rng.usize(i32_pool.len())]),
            12 => RefExpr::RgEq(rng.usize(7) as i64),
            13 => RefExpr::RnGe(rng.usize(25) as i64),
            _ => RefExpr::Not(Box::new(RefExpr::FlagEq(rng.usize(2) == 0))),
        }
    }

    fn gen_expr(rng: &mut Rng, depth: usize) -> RefExpr {
        if depth == 0 {
            return gen_leaf(rng);
        }
        match rng.usize(5) {
            0 => gen_leaf(rng),
            1 => RefExpr::Not(Box::new(gen_expr(rng, depth - 1))),
            2 | 3 => {
                let n = 2 + rng.usize(3);
                RefExpr::Or((0..n).map(|_| gen_expr(rng, depth - 1)).collect())
            }
            _ => {
                let n = 2 + rng.usize(3);
                RefExpr::And((0..n).map(|_| gen_expr(rng, depth - 1)).collect())
            }
        }
    }

    let mut rng = Rng(0x5EED_CAFE_BEEF_1234);
    for case in 0..160 {
        let ref_expr = gen_expr(&mut rng, 3);
        let filter_expr = to_filter_expr(&ref_expr);
        let expected: Vec<i64> = all_rows
            .iter()
            .filter(|r| eval_ref(&ref_expr, r) == Some(true))
            .map(|r| r.id)
            .collect();

        let got_full = run_ids_with_opts(
            &bytes_full,
            &file_full,
            ScanOptions::new()
                .with_pruning(PruningOptions::ALL)
                .with_filter(filter_expr.clone()),
        );
        assert_eq!(got_full, expected, "full-pruning mismatch on case {case}");

        let got_stripped = run_ids_with_opts(
            &bytes_stripped,
            &file_stripped,
            ScanOptions::new()
                .with_pruning(PruningOptions::ALL)
                .with_filter(filter_expr.clone()),
        );
        assert_eq!(
            got_stripped, expected,
            "stripped-stats+bloom mismatch on case {case}"
        );

        let got_decode_only = run_ids_with_opts(
            &bytes_full,
            &file_full,
            ScanOptions::new()
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(filter_expr),
        );
        assert_eq!(
            got_decode_only, expected,
            "decode-only mismatch on case {case}"
        );
    }
}

#[test]
fn compound_expr_edge_cases_narrow_int_geo_hull_uninverted_not_and_shared_output_filter_col() {
    use par1::format::schema::ColumnPath;
    use par1::writer::{BloomFilterOptions, ColumnOptions, StatisticsLevel, WriteOptions};
    use par1::{FetchPolicy, ScanPoll, SkipReason};

    // 1. Decimal128 compound OR pruning across two row groups.
    let dec_ty = IrType::Decimal128(10, 2);
    let dec_schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("price", dec_ty.clone(), true),
        IrField::new("other", IrType::Int32, true),
    ]));
    let mut dw = ParquetWriter::try_new(Vec::new(), Arc::clone(&dec_schema)).unwrap();
    // RG 0: prices 1.00, 2.00; other 10, 20 -> pruned by (price >= 10.00 OR other >= 100)
    dw.write(
        &IrBatch::try_new(
            Arc::clone(&dec_schema),
            vec![
                IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1_i64, 2]), 0, 2, None)
                    .unwrap(),
                IrColumn::from_typed(
                    &dec_ty,
                    IrBuf::from_vec(vec![100_i128, 200_i128]),
                    0,
                    2,
                    None,
                )
                .unwrap(),
                IrColumn::from_typed(
                    &IrType::Int32,
                    IrBuf::from_vec(vec![10_i32, 20]),
                    0,
                    2,
                    None,
                )
                .unwrap(),
            ],
            2,
        )
        .unwrap(),
    )
    .unwrap();
    dw.flush_row_group().unwrap();
    // RG 1: prices 5.00, 15.00; other 10, 200 -> rows 3 (other=10, price=5.00 -> F) & 4 (price=15.00 -> T)
    dw.write(
        &IrBatch::try_new(
            Arc::clone(&dec_schema),
            vec![
                IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![3_i64, 4]), 0, 2, None)
                    .unwrap(),
                IrColumn::from_typed(
                    &dec_ty,
                    IrBuf::from_vec(vec![500_i128, 1500_i128]),
                    0,
                    2,
                    None,
                )
                .unwrap(),
                IrColumn::from_typed(
                    &IrType::Int32,
                    IrBuf::from_vec(vec![10_i32, 200]),
                    0,
                    2,
                    None,
                )
                .unwrap(),
            ],
            2,
        )
        .unwrap(),
    )
    .unwrap();
    dw.flush_row_group().unwrap();
    let (_meta, raw) = dw.finish_into_inner().unwrap();
    let bytes = Bytes::from(raw);
    let dec_file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    let dec_expr = col("price")
        .ge(par1::ScalarValue::Int128(1000))
        .or(col("other").ge(100_i32));
    let mut dec_reader: ParquetReader<Bytes> = dec_file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(dec_expr),
        )
        .unwrap()
        .into_reader(bytes);
    let mut dec_ids = Vec::new();
    for b in &mut dec_reader {
        let b = b.unwrap();
        dec_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    }
    assert_eq!(dec_ids, vec![4]);
    assert_eq!(dec_reader.metrics().row_groups_pruned, 1);

    // 2. Un-inverted `NOT(a == true OR b == true)` on an all-NULL row group prunes via 3VL
    //    `NOT(UNKNOWN OR UNKNOWN) = UNKNOWN -> Excluded`.
    //    Also test `SELECT id, tag` (tag in BOTH output and filter) when tag is eliminated
    //    from the filter on RG 0 (all "KR", null_count=0) under both RowGroup and FilterFirst,
    //    plus Bloom AllMatched via `NOT(tag == "KR" AND amount >= 100)` when "KR" misses Bloom!
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("tag", IrType::Utf8, false),
        IrField::new("amount", IrType::Int64, true),
        IrField::new("a", IrType::Boolean, true),
        IrField::new("b", IrType::Boolean, true),
    ]));
    type UninvRow<'a> = (i64, &'a str, Option<i64>, Option<bool>, Option<bool>);
    let make_b = |rows: &[UninvRow<'_>]| -> IrBatch {
        let n = rows.len();
        let ids = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(rows.iter().map(|r| r.0).collect()),
            0,
            n,
            None,
        )
        .unwrap();
        let tags = make_utf8(&rows.iter().map(|r| Some(r.1)).collect::<Vec<_>>());
        let mut amts = Vec::with_capacity(n);
        let mut amt_v = BitBuilder::new(n);
        let mut a_bits = BitBuilder::new(n);
        let mut a_v = BitBuilder::new(n);
        let mut b_bits = BitBuilder::new(n);
        let mut b_v = BitBuilder::new(n);
        for r in rows {
            amt_v.append(r.2.is_some());
            amts.push(r.2.unwrap_or(0));
            a_v.append(r.3.is_some());
            a_bits.append(r.3.unwrap_or(false));
            b_v.append(r.4.is_some());
            b_bits.append(r.4.unwrap_or(false));
        }
        let amount_col = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(amts),
            0,
            n,
            amt_v.finish_validity(),
        )
        .unwrap();
        let a_col = IrColumn::from_bool(
            RawBuf::from_vec(a_bits.finish_bit_buf().mask().bytes().to_vec()),
            0,
            n,
            a_v.finish_validity(),
        )
        .unwrap();
        let b_col = IrColumn::from_bool(
            RawBuf::from_vec(b_bits.finish_bit_buf().mask().bytes().to_vec()),
            0,
            n,
            b_v.finish_validity(),
        )
        .unwrap();
        IrBatch::try_new(
            Arc::clone(&schema),
            vec![ids, tags, amount_col, a_col, b_col],
            n,
        )
        .unwrap()
    };

    let opts = WriteOptions::new()
        .with_statistics(StatisticsLevel::Page)
        .with_column(
            ColumnPath::from(vec!["tag".to_owned()]),
            ColumnOptions::new()
                .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.001).with_ndv(16))),
        );
    let mut w = ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();
    // RG 0: tag all "KR" (non-null), a & b all NULL
    w.write(&make_b(&[
        (1, "KR", Some(50), None, None),
        (2, "KR", Some(150), None, None),
    ]))
    .unwrap();
    w.flush_row_group().unwrap();
    // RG 1: tag all "US", a & b false
    w.write(&make_b(&[
        (3, "US", Some(200), Some(false), Some(false)),
        (4, "US", Some(50), Some(true), Some(false)),
    ]))
    .unwrap();
    w.flush_row_group().unwrap();
    let (_meta, raw2) = w.finish_into_inner().unwrap();
    let bytes2 = Bytes::from(raw2);
    let file2 = ParquetFile::open(&bytes2, OpenOptions::default()).unwrap();

    // Un-inverted NOT(a == true OR b == true): RG 0 is all NULL -> StatsPruned!
    let uninv = !(col("a").eq(true).or(col("b").eq(true)));
    let mut scan = file2
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(uninv),
        )
        .unwrap();
    let mut skipped = Vec::new();
    let mut out_ids = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                out_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            }
            ScanPoll::RowGroupSkipped { row_group, reason } => skipped.push((row_group, reason)),
            ScanPoll::NeedIo => {
                let mut reqs = Vec::new();
                scan.drain_requests(&mut reqs);
                for req in reqs {
                    scan.complete(
                        req.id,
                        bytes2.slice(req.range.start as usize..req.range.end as usize),
                    )
                    .unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(skipped, vec![(0, SkipReason::StatsPruned)]);
    assert_eq!(out_ids, vec![3]);

    // `SELECT id, tag` with compound OR where `tag` is eliminated from the filter on RG 0:
    // exercises `active_filter_column_mask` clearing `FILTER` from an `OUTPUT` column
    // and `decode/join.rs` `actively_filtered_output_columns` across both fetch policies.
    let shared_expr = (col("tag").eq("KR").and(col("amount").ge(100_i64)))
        .or(col("tag").eq("JP").and(col("amount").ge(200_i64)));
    for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
        let reader: ParquetReader<Bytes> = file2
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id", "tag"]))
                    .with_fetch_policy(policy)
                    .with_filter(shared_expr.clone()),
            )
            .unwrap()
            .into_reader(bytes2.clone());
        let mut got = Vec::new();
        for b in reader {
            let b = b.unwrap();
            let ids = b.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
            let par1::ir::IrData::Utf8(tags) = b.column(1).unwrap().data() else {
                panic!("expected Utf8 column");
            };
            for (i, &id) in ids.iter().enumerate().take(b.num_rows()) {
                got.push((id, tags.value(i).to_owned()));
            }
        }
        assert_eq!(got, vec![(2, "KR".to_owned())], "policy={policy:?}");
    }

    // 3. Geospatial planar Geometry bbox OR extracts a bounding-box hull and prunes
    //    a row group outside both boxes via `GeospatialStatistics.bbox`.
    let wkb_point = |x: f64, y: f64| -> Vec<u8> {
        let mut v = Vec::with_capacity(21);
        v.push(1_u8);
        v.extend_from_slice(&1_u32.to_le_bytes());
        v.extend_from_slice(&x.to_le_bytes());
        v.extend_from_slice(&y.to_le_bytes());
        v
    };
    let make_bin = |items: &[&[u8]]| -> IrColumn {
        let mut offs = vec![0_i32];
        let mut data = Vec::new();
        for b in items {
            data.extend_from_slice(b);
            offs.push(data.len() as i32);
        }
        let offsets = Offsets::try_new(IrBuf::from_vec(offs), 0, items.len()).unwrap();
        let vals = BinaryValues::try_new(offsets, RawBuf::from_vec(data)).unwrap();
        IrColumn::from_binary(vals, None).unwrap()
    };
    let geo_schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("g", IrType::geometry(Some("OGC:CRS84".to_owned())), false),
    ]));
    let mut gw = ParquetWriter::try_new(Vec::new(), Arc::clone(&geo_schema)).unwrap();
    let p_far = wkb_point(100.0, 100.0);
    let p_near_a = wkb_point(2.0, 2.0);
    let p_near_b = wkb_point(22.0, 22.0);
    // RG 0: far away -> excluded by hull bbox [0..25, 0..25]!
    gw.write(
        &IrBatch::try_new(
            Arc::clone(&geo_schema),
            vec![
                IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1_i64]), 0, 1, None)
                    .unwrap(),
                make_bin(&[&p_far]),
            ],
            1,
        )
        .unwrap(),
    )
    .unwrap();
    gw.flush_row_group().unwrap();
    // RG 1: points inside box A and box B -> survives!
    gw.write(
        &IrBatch::try_new(
            Arc::clone(&geo_schema),
            vec![
                IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![2_i64, 3]), 0, 2, None)
                    .unwrap(),
                make_bin(&[&p_near_a, &p_near_b]),
            ],
            2,
        )
        .unwrap(),
    )
    .unwrap();
    gw.flush_row_group().unwrap();
    let (_meta, geo_raw) = gw.finish_into_inner().unwrap();
    let geo_bytes = Bytes::from(geo_raw);
    let geo_file = ParquetFile::open(&geo_bytes, OpenOptions::default()).unwrap();

    let geo_expr = col("g")
        .bbox_intersects(BoundingBox::new(0.0, 5.0, 0.0, 5.0))
        .or(col("g").bbox_intersects(BoundingBox::new(20.0, 25.0, 20.0, 25.0)));
    let mut geo_reader: ParquetReader<Bytes> = geo_file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(geo_expr),
        )
        .unwrap()
        .into_reader(geo_bytes);
    let mut geo_ids = Vec::new();
    for b in &mut geo_reader {
        let b = b.unwrap();
        geo_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    }
    assert_eq!(geo_ids, vec![2, 3]);
    assert_eq!(geo_reader.metrics().row_groups_pruned, 1);
}

#[test]
fn bloom_prunes_negated_non_null_branch_and_rejects_corrupt_float_null_count() {
    use par1::format::schema::ColumnPath;
    use par1::writer::{BloomFilterOptions, ColumnOptions, StatisticsLevel, WriteOptions};
    use par1::{PruningOptions, ScanPoll};

    // 1. Negated Bloom pruning: `NOT(x = 101 AND y >= 500)` on non-null `x`
    //    containing only even integers with a Bloom filter proves `AllMatched`
    //    and reads 0 data bytes with `Columns::None`.
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("x", IrType::Int64, false),
        IrField::new("y", IrType::Int64, false),
        IrField::new("x_opt", IrType::Int64, true),
    ]));
    let n = 1024usize;
    let ids = IrColumn::from_typed(
        &IrType::Int64,
        IrBuf::from_vec((0..n as i64).collect()),
        0,
        n,
        None,
    )
    .unwrap();
    let xs = IrColumn::from_typed(
        &IrType::Int64,
        IrBuf::from_vec((0..n as i64).map(|i| i * 2).collect()),
        0,
        n,
        None,
    )
    .unwrap();
    let ys = IrColumn::from_typed(
        &IrType::Int64,
        IrBuf::from_vec((0..n as i64).collect()),
        0,
        n,
        None,
    )
    .unwrap();
    let mut xopt_vals = Vec::with_capacity(n);
    let mut xopt_valid = BitBuilder::new(n);
    for i in 0..n as i64 {
        let valid = i % 2 == 0;
        xopt_valid.append(valid);
        xopt_vals.push(if valid { i * 2 } else { 0 });
    }
    let xopt = IrColumn::from_typed(
        &IrType::Int64,
        IrBuf::from_vec(xopt_vals),
        0,
        n,
        xopt_valid.finish_validity(),
    )
    .unwrap();
    let batch = IrBatch::try_new(Arc::clone(&schema), vec![ids, xs, ys, xopt], n).unwrap();

    let wopts = WriteOptions::new()
        .with_column(
            ColumnPath::from("x"),
            ColumnOptions::new()
                .with_statistics(StatisticsLevel::None)
                .with_bloom_filter(Some(
                    BloomFilterOptions::new().with_fpp(0.001).with_ndv(1024),
                )),
        )
        .with_column(
            ColumnPath::from("x_opt"),
            ColumnOptions::new()
                .with_statistics(StatisticsLevel::Chunk)
                .with_bloom_filter(Some(
                    BloomFilterOptions::new().with_fpp(0.001).with_ndv(1024),
                )),
        );
    let mut w = ParquetWriter::try_new_with(Vec::new(), schema, wopts).unwrap();
    w.write(&batch).unwrap();
    let (_meta, raw) = w.finish_into_inner().unwrap();
    let bytes = Bytes::from(raw);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    let not_expr = !(col("x").eq(101_i64).and(col("y").ge(500_i64)));
    let mut reader: ParquetReader<Bytes> = file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_filter(not_expr),
        )
        .unwrap()
        .into_reader(bytes.clone());
    let mut count = 0usize;
    for b in &mut reader {
        count += b.unwrap().num_rows();
    }
    assert_eq!(count, n);
    assert_eq!(
        reader.metrics().compressed_bytes_consumed,
        0,
        "NOT(x = 101 AND y >= 500) must prove AllMatched via Bloom and decode 0 data bytes"
    );

    // Nullable `x_opt` has NULLs on odd rows (`y >= 500` on rows 500..1024):
    // when `x_opt` is NULL and `y >= 500`, `x_opt = 101 AND y >= 500` is UNKNOWN,
    // so `NOT(UNKNOWN) = UNKNOWN` must EXCLUDE those odd rows!
    let not_opt_expr = !(col("x_opt").eq(101_i64).and(col("y").ge(500_i64)));
    let mut reader_opt: ParquetReader<Bytes> = file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(not_opt_expr),
        )
        .unwrap()
        .into_reader(bytes);
    let mut opt_ids = Vec::new();
    for b in &mut reader_opt {
        opt_ids.extend_from_slice(
            b.unwrap()
                .column(0)
                .unwrap()
                .as_scalar_slice::<i64>()
                .unwrap(),
        );
    }
    let expected_opt_ids: Vec<i64> = (0..n as i64)
        .filter(|&i| !(i % 2 == 1 && i >= 500))
        .collect();
    assert_eq!(opt_ids, expected_opt_ids);

    // 2. Corrupt float statistics (`null_count = 0`, `nan_count > num_values`)
    //    must be rejected by Bloom pruning just like `resolve_row_group_stats`:
    //    neither dropping NULLs on `.or_null()` nor emitting NULLs on `NOT(...)`.
    let fschema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("x", IrType::Float64, true),
    ]));
    let fids = IrColumn::from_typed(
        &IrType::Int64,
        IrBuf::from_vec(vec![10_i64, 11, 12]),
        0,
        3,
        None,
    )
    .unwrap();
    let mut fvalid = BitBuilder::new(3);
    fvalid.append(false);
    fvalid.append(true);
    fvalid.append(true);
    let fxs = IrColumn::from_typed(
        &IrType::Float64,
        IrBuf::from_vec(vec![0.0_f64, 1.0, 3.0]),
        0,
        3,
        fvalid.finish_validity(),
    )
    .unwrap();
    let fbatch = IrBatch::try_new(Arc::clone(&fschema), vec![fids, fxs], 3).unwrap();
    let fwopts = WriteOptions::new().with_column(
        ColumnPath::from("x"),
        ColumnOptions::new()
            .with_statistics(StatisticsLevel::Chunk)
            .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.001).with_ndv(8))),
    );
    let mut fw = ParquetWriter::try_new_with(Vec::new(), fschema, fwopts).unwrap();
    fw.write(&fbatch).unwrap();
    let (_meta, raw_f) = fw.finish_into_inner().unwrap();

    // Rewrite footer metadata so `x`'s column chunk claims contradictory stats:
    // `null_count = 0` and `nan_count = 4` (> num_values = 3).
    let foot_len =
        u32::from_le_bytes(raw_f[raw_f.len() - 8..raw_f.len() - 4].try_into().unwrap()) as usize;
    let foot_start = raw_f.len() - 8 - foot_len;
    let decoded = par1::format::metadata::decode_footer(
        &raw_f,
        &par1::format::metadata::MetadataOptions::default(),
    )
    .unwrap();
    let mut rgs = decoded.row_groups().to_vec();
    let bad_stats = rgs[0]
        .column(1)
        .statistics()
        .unwrap()
        .clone()
        .with_null_count(Some(0))
        .with_nan_count(Some(4));
    rgs[0].column_mut(1).set_statistics(Some(bad_stats));
    let mut corrupt = raw_f[..foot_start].to_vec();
    par1::format::metadata::encode_footer(
        &mut corrupt,
        decoded.properties(),
        decoded.schema(),
        &rgs,
        false,
    )
    .unwrap();
    let corrupt_bytes = Bytes::from(corrupt);
    let corrupt_file = ParquetFile::open(&corrupt_bytes, OpenOptions::default()).unwrap();

    let run_corrupt = |expr: FilterExpr, bloom_on: bool| -> Vec<i64> {
        let mut pruning = PruningOptions::ALL;
        pruning.bloom_filters = bloom_on;
        let mut scan = corrupt_file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_pruning(pruning)
                    .with_filter(expr),
            )
            .unwrap();
        let mut out = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    out.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                }
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::NeedIo => {
                    let mut reqs = Vec::new();
                    scan.drain_requests(&mut reqs);
                    for req in reqs {
                        scan.complete(
                            req.id,
                            corrupt_bytes.slice(req.range.start as usize..req.range.end as usize),
                        )
                        .unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        out
    };

    // Single-column `.or_null()` predicate: must keep NULL row 10!
    assert_eq!(
        run_corrupt(FilterExpr::from(col("x").eq(2.0_f64).or_null()), true),
        vec![10]
    );
    // Compound `.or_null() OR id == 12`: must return [10, 12] both with Bloom OFF and ON!
    let or_expr = col("x").eq(2.0_f64).or_null().or(col("id").eq(12_i64));
    assert_eq!(run_corrupt(or_expr.clone(), false), vec![10, 12]);
    assert_eq!(run_corrupt(or_expr, true), vec![10, 12]);
    // Negated compound `NOT(x == 2.0 AND id == 10)`: NULL row 10 gives UNKNOWN -> must NOT emit 10!
    let not_corrupt = !(col("x").eq(2.0_f64).and(col("id").eq(10_i64)));
    assert_eq!(run_corrupt(not_corrupt.clone(), false), vec![11, 12]);
    assert_eq!(run_corrupt(not_corrupt, true), vec![11, 12]);
}

#[test]
fn rg_specialization_native_offload_and_implied_prefilters_skip_pages() {
    use par1::reader::{FetchPolicy, PruningOptions, ScanMetrics, ScanPoll, row_number};
    use par1::writer::{ColumnOptions, Compression, StatisticsLevel, WriteOptions};

    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("country", IrType::Utf8, false),
        IrField::new("tier", IrType::Utf8, false),
        IrField::new("amount", IrType::Int64, false),
    ]));

    let write_file = |countries: &[&str], tiers: &[&str], amounts: &[i64]| -> Bytes {
        let n = countries.len();
        let ids: Vec<i64> = (0..n as i64).collect();
        let batch = IrBatch::try_new(
            Arc::clone(&schema),
            vec![
                IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(ids), 0, n, None).unwrap(),
                make_utf8(&countries.iter().map(|&s| Some(s)).collect::<Vec<_>>()),
                make_utf8(&tiers.iter().map(|&s| Some(s)).collect::<Vec<_>>()),
                IrColumn::from_typed(
                    &IrType::Int64,
                    IrBuf::from_vec(amounts.to_vec()),
                    0,
                    n,
                    None,
                )
                .unwrap(),
            ],
            n,
        )
        .unwrap();
        let opts = WriteOptions::new()
            .with_compression(Compression::SNAPPY)
            .with_statistics(StatisticsLevel::Chunk)
            .with_data_page_bytes(256)
            .with_max_row_group_rows(Some(n))
            .with_column("country", ColumnOptions::new().with_dictionary(true))
            .with_column("tier", ColumnOptions::new().with_dictionary(true))
            .with_column("amount", ColumnOptions::new().with_dictionary(false));
        let mut buf = Vec::new();
        let mut w = ParquetWriter::try_new_with(&mut buf, Arc::clone(&schema), opts).unwrap();
        w.write(&batch).unwrap();
        w.finish().unwrap();
        Bytes::from(buf)
    };

    let run_scan = |bytes: &Bytes,
                    expr: FilterExpr,
                    batch_size: usize,
                    fetch_policy: FetchPolicy|
     -> (Vec<i64>, ScanMetrics) {
        let file = ParquetFile::open(bytes, OpenOptions::default()).unwrap();
        let mut pruning = PruningOptions::ALL;
        pruning.page_index = false;
        pruning.bloom_filters = false;
        let mut scan = file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_batch_size(batch_size)
                    .with_fetch_policy(fetch_policy)
                    .with_pruning(pruning)
                    .with_filter(expr),
            )
            .unwrap();
        let mut out = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    out.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                }
                ScanPoll::RowGroupSkipped { .. } => {}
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
        (out, scan.metrics())
    };

    // 1. RG specialization to native Predicate and Conjunction with dict offload:
    //    `country` is all "KR"; `tier` is dictionary-encoded ("bronze"/"silver", no "gold").
    let n1 = 2_000usize;
    let c1 = vec!["KR"; n1];
    let t1: Vec<&str> = (0..n1)
        .map(|i| if i % 2 == 0 { "bronze" } else { "silver" })
        .collect();
    let a1: Vec<i64> = (0..n1 as i64).collect();
    let bytes1 = write_file(&c1, &t1, &a1);

    // Specializes to single native `Predicate(tier = 'gold')`: dict page has no "gold",
    // so every data page of `tier` is skipped without decompressing!
    let expr_pred = (col("country").eq("KR").and(col("tier").eq("gold")))
        .or(col("country").eq("JP").and(col("tier").eq("silver")));
    let (ids, m_pred) = run_scan(&bytes1, expr_pred, 512, FetchPolicy::FilterFirst);
    assert!(ids.is_empty());
    assert!(
        m_pred.pages_skipped >= 3,
        "expected specialized native Predicate dict offload to skip data pages, got {m_pred:?}"
    );
    assert!(
        m_pred.pages_decompressed <= 2,
        "expected only dictionary page decompressed, got {m_pred:?}"
    );

    // Specializes to native `Conjunction([tier = 'gold', amount >= 100])` (dict-encoded
    // `tier` runs first and skips all data pages without touching `amount`).
    let expr_conj_empty = (col("country")
        .eq("KR")
        .and(col("tier").eq("gold"))
        .and(col("amount").ge(100_i64)))
    .or(col("country").eq("JP").and(col("amount").ge(500_i64)));
    let (ids, m_conj) = run_scan(&bytes1, expr_conj_empty, 512, FetchPolicy::FilterFirst);
    assert!(ids.is_empty());
    assert!(
        m_conj.pages_skipped >= 3,
        "expected specialized native Conjunction to skip pages via dict offload, got {m_conj:?}"
    );
    assert!(
        m_conj.pages_decompressed <= 2,
        "expected amount pages untouched when tier dict misses, got {m_conj:?}"
    );

    // Conjunction with matches + tiny batch_size to stress short-read splits across terms.
    let expr_conj_hit = (col("country")
        .eq("KR")
        .and(col("tier").eq("silver"))
        .and(col("amount").ge(1_990_i64)))
    .or(col("country").eq("JP").and(col("amount").ge(500_i64)));
    let (ids_hit, _) = run_scan(&bytes1, expr_conj_hit, 7, FetchPolicy::FilterFirst);
    let expected_hit: Vec<i64> = (1_990..2_000_i64).filter(|i| i % 2 == 1).collect();
    assert_eq!(ids_hit, expected_hit);

    // Specializes to tier-0 zero-I/O `VirtualPredicate(row_number() < 5)`.
    let expr_virt = (col("country").eq("KR").and(row_number().lt(5_i64)))
        .or(col("country").eq("JP").and(col("amount").ge(100_i64)));
    let (ids_virt, _) = run_scan(&bytes1, expr_virt, 128, FetchPolicy::FilterFirst);
    assert_eq!(ids_virt, vec![0, 1, 2, 3, 4]);

    // 2. Implied prefilter on mixed RG: first 4,000 rows are "US"/"FR", tail has "KR"/"JP".
    //    `country IN ('JP', 'KR')` runs as implied prefilter via dict offload and skips
    //    decoding `amount` for all-US/FR windows!
    let n2 = 5_000usize;
    let mut c2 = vec!["US"; n2];
    let mut t2 = vec!["bronze"; n2];
    let mut a2: Vec<i64> = (0..n2 as i64).map(|i| i % 300).collect();
    for (i, slot) in c2.iter_mut().enumerate().take(4_500) {
        if i % 2 == 1 {
            *slot = "FR";
        }
    }
    c2[4_990] = "KR";
    a2[4_990] = 150;
    c2[4_991] = "KR";
    a2[4_991] = 50; // fails amount >= 100
    c2[4_992] = "JP";
    a2[4_992] = 150; // fails amount >= 200 (even though implied amount >= 100 passes!)
    c2[4_993] = "JP";
    a2[4_993] = 250;
    t2[4_990] = "gold";
    let bytes2 = write_file(&c2, &t2, &a2);

    let mixed_expr = (col("country").eq("KR").and(col("amount").ge(100_i64)))
        .or(col("country").eq("JP").and(col("amount").ge(200_i64)));
    let (ids_mixed, m_mixed) = run_scan(&bytes2, mixed_expr.clone(), 256, FetchPolicy::FilterFirst);
    assert_eq!(ids_mixed, vec![4_990, 4_993]);
    assert!(
        m_mixed.pages_skipped > 0,
        "expected implied prefilter to skip dead amount/payload pages, got {m_mixed:?}"
    );

    // 3. Adaptive prefilter shutoff (> 90% pass ratio over > 4,096 rows):
    //    98% of rows pass `country IN ('JP', 'KR')`, must still match exact reference!
    let n3 = 6_000usize;
    let c3: Vec<&str> = (0..n3)
        .map(|i| match i % 50 {
            0 => "US",
            r if r % 2 == 0 => "KR",
            _ => "JP",
        })
        .collect();
    let t3 = vec!["bronze"; n3];
    let a3: Vec<i64> = (0..n3 as i64).map(|i| (i * 37) % 300).collect();
    let bytes3 = write_file(&c3, &t3, &a3);

    let (ids_high, _) = run_scan(&bytes3, mixed_expr, 257, FetchPolicy::FilterFirst);
    let expected_high: Vec<i64> = (0..n3)
        .filter(|&i| (c3[i] == "KR" && a3[i] >= 100) || (c3[i] == "JP" && a3[i] >= 200))
        .map(|i| i as i64)
        .collect();
    assert_eq!(ids_high, expected_high);
}

#[test]
fn page_index_truth_set_prunes_misaligned_or_not_virtual_and_all_matched() {
    use par1::reader::{FetchPolicy, PruningOptions, ScanMetrics, ScanPoll, row_number};
    use par1::writer::{ColumnOptions, Compression, StatisticsLevel, WriteOptions};

    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("a", IrType::Int64, false),
        IrField::new("b", IrType::Utf8, false),
        IrField::new("c", IrType::Float64, true),
    ]));

    // 2,000 rows in one RG with small page bytes so `a` (8 B/row) and `b`
    // (32+ B/row) split across misaligned page boundaries.
    let n = 2_000usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    // Rows 0..100: a == 10 (all-matched page(s)); rows 100..2000: a == row_idx (strictly > 10).
    let a_vals: Vec<i64> = (0..n)
        .map(|i| if i < 100 { 10 } else { i as i64 })
        .collect();
    // `b` has long strings; only rows 1850..1860 contain "hit_marker".
    let b_owned: Vec<String> = (0..n)
        .map(|i| {
            if (1_850..1_860).contains(&i) {
                format!("hit_marker_{i:024}")
            } else {
                format!("zzz_miss_{i:026}")
            }
        })
        .collect();
    let b_refs: Vec<Option<&str>> = b_owned.iter().map(|s| Some(s.as_str())).collect();
    // `c`: rows 0..500 -> 1.0, rows 500..600 -> NULL, rows 600..700 -> NaN, rows 700..2000 -> 10.0.
    let mut c_vals = Vec::with_capacity(n);
    let mut c_valid = BitBuilder::new(n);
    for i in 0..n {
        if (500..600).contains(&i) {
            c_vals.push(0.0_f64);
            c_valid.append(false);
        } else if (600..700).contains(&i) {
            c_vals.push(f64::NAN);
            c_valid.append(true);
        } else if i < 500 {
            c_vals.push(1.0_f64);
            c_valid.append(true);
        } else {
            c_vals.push(10.0_f64);
            c_valid.append(true);
        }
    }

    let batch = IrBatch::try_new(
        Arc::clone(&schema),
        vec![
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(ids), 0, n, None).unwrap(),
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(a_vals.clone()), 0, n, None)
                .unwrap(),
            make_utf8(&b_refs),
            IrColumn::from_typed(
                &IrType::Float64,
                IrBuf::from_vec(c_vals.clone()),
                0,
                n,
                c_valid.finish_validity(),
            )
            .unwrap(),
        ],
        n,
    )
    .unwrap();

    let opts = WriteOptions::new()
        .with_compression(Compression::SNAPPY)
        .with_statistics(StatisticsLevel::Page)
        .with_data_page_bytes(512)
        .with_max_row_group_rows(Some(n))
        .with_column("a", ColumnOptions::new().with_dictionary(false))
        .with_column("b", ColumnOptions::new().with_dictionary(false))
        .with_column("c", ColumnOptions::new().with_dictionary(false));
    let mut raw = Vec::new();
    let mut w = ParquetWriter::try_new_with(&mut raw, Arc::clone(&schema), opts).unwrap();
    w.write(&batch).unwrap();
    w.finish().unwrap();
    let bytes = Bytes::from(raw);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    let run = |expr: FilterExpr, page_index: bool| -> (Vec<i64>, ScanMetrics) {
        let mut pruning = PruningOptions::ALL;
        pruning.page_index = page_index;
        pruning.bloom_filters = false;
        let mut scan = file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_fetch_policy(FetchPolicy::FilterFirst)
                    .with_pruning(pruning)
                    .with_filter(expr),
            )
            .unwrap();
        let mut out = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    out.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                }
                ScanPoll::RowGroupSkipped { .. } => {}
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
        (out, scan.metrics())
    };

    // 1. Misaligned cross-column OR: `a == 10 OR b.starts_with("hit_marker_")`.
    let or_expr = col("a").eq(10_i64).or(col("b").starts_with("hit_marker_"));
    let (ids_pi, m_pi) = run(or_expr.clone(), true);
    let (ids_no, m_no) = run(or_expr, false);
    let expected_or: Vec<i64> = (0..100).chain(1_850..1_860).collect();
    assert_eq!(ids_pi, expected_or);
    assert_eq!(ids_no, expected_or);
    assert!(
        m_pi.page_index_pages_pruned > 0,
        "expected compound OR to prune pages, got {m_pi:?}"
    );
    assert!(
        m_pi.compressed_bytes_consumed < m_no.compressed_bytes_consumed,
        "expected page pruning to reduce bytes: with={:?} without={:?}",
        m_pi.compressed_bytes_consumed,
        m_no.compressed_bytes_consumed
    );

    // 2. Un-inverted IEEE float NOT: `!(c >= 5.0)` keeps 1.0 AND NaN, drops NULL and 10.0,
    //    and prunes pages where min >= 5.0 with nan_count == 0.
    let not_ieee = !col("c").ge(5.0_f64);
    let (ids_not_pi, m_not_pi) = run(not_ieee.clone(), true);
    let (ids_not_no, _) = run(not_ieee, false);
    let expected_not: Vec<i64> = (0..500).chain(600..700).collect();
    assert_eq!(ids_not_pi, expected_not);
    assert_eq!(ids_not_no, expected_not);
    assert!(
        m_not_pi.page_index_pages_pruned > 0,
        "expected IEEE NOT(c >= 5.0) to prune >= 5.0 pages, got {m_not_pi:?}"
    );

    // 3. Virtual + physical OR: `row_number() < 15 OR a == 1950`.
    let virt_or = row_number().lt(15_i64).or(col("a").eq(1_950_i64));
    let (ids_v_pi, m_v_pi) = run(virt_or.clone(), true);
    let (ids_v_no, _) = run(virt_or, false);
    let expected_v: Vec<i64> = (0..15).chain(std::iter::once(1_950)).collect();
    assert_eq!(ids_v_pi, expected_v);
    assert_eq!(ids_v_no, expected_v);
    assert!(
        m_v_pi.page_index_pages_pruned > 0,
        "expected virtual+physical OR to prune middle pages, got {m_v_pi:?}"
    );

    // 4. AllMatched partial_selection bypass: `a == 10 OR b == "never_matches"`.
    //    Rows 0..100 have `a == 10` (min=max=10, null_count=0 -> TRUE), while
    //    pages beyond 100 fail both branches -> partial_selection is empty so
    //    residual filter evaluation is skipped completely!
    let all_matched_or = col("a").eq(10_i64).or(col("b").eq("never_matches"));
    let (ids_am_pi, m_am_pi) = run(all_matched_or.clone(), true);
    let (ids_am_no, m_am_no) = run(all_matched_or, false);
    let expected_am: Vec<i64> = (0..100).collect();
    assert_eq!(ids_am_pi, expected_am);
    assert_eq!(ids_am_no, expected_am);
    assert!(m_am_pi.page_index_pages_pruned > 0);
    assert!(
        m_am_pi.compressed_bytes_consumed < m_am_no.compressed_bytes_consumed / 2,
        "expected AllMatched partial_selection bypass to skip filter columns: with={} without={}",
        m_am_pi.compressed_bytes_consumed,
        m_am_no.compressed_bytes_consumed
    );
}

#[test]
fn window_short_circuit_skips_expensive_columns_and_preserves_three_valued_not() {
    use par1::reader::{FetchPolicy, PruningOptions, ScanMetrics, ScanPoll};
    use par1::writer::{ColumnOptions, Compression, StatisticsLevel, WriteOptions};

    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("country", IrType::Utf8, true),
        IrField::new("description", IrType::Utf8, true),
    ]));

    // 4,096 rows:
    // - Rows 0..3_200: country = "KR" (100% short-circuit OR windows -> `description` undecoded!)
    // - Rows 3_200..4_096: 95% "KR", 4% "US" (some with "needle" in description), 1% NULL
    let n = 4_096usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let countries: Vec<Option<&str>> = (0..n)
        .map(|i| {
            if i < 3_200 {
                Some("KR")
            } else if i % 100 == 0 {
                None
            } else if i % 20 == 0 {
                Some("US")
            } else {
                Some("KR")
            }
        })
        .collect();
    let desc_owned: Vec<Option<String>> = (0..n)
        .map(|i| {
            if i >= 3_200 && i % 40 == 0 {
                Some(format!("row-{i:04}-contains-needle-{}", "x".repeat(48)))
            } else if i >= 3_200 && i % 97 == 0 {
                None
            } else {
                Some(format!("row-{i:04}-plain-payload-{}", "y".repeat(48)))
            }
        })
        .collect();
    let desc_refs: Vec<Option<&str>> = desc_owned.iter().map(|s| s.as_deref()).collect();

    let batch = IrBatch::try_new(
        Arc::clone(&schema),
        vec![
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(ids), 0, n, None).unwrap(),
            make_utf8(&countries),
            make_utf8(&desc_refs),
        ],
        n,
    )
    .unwrap();

    let opts = WriteOptions::new()
        .with_compression(Compression::SNAPPY)
        .with_statistics(StatisticsLevel::Chunk)
        .with_data_page_bytes(512)
        .with_max_row_group_rows(Some(n))
        .with_column("country", ColumnOptions::new().with_dictionary(true))
        .with_column("description", ColumnOptions::new().with_dictionary(false));
    let mut raw = Vec::new();
    let mut w = ParquetWriter::try_new_with(&mut raw, Arc::clone(&schema), opts).unwrap();
    w.write(&batch).unwrap();
    w.finish().unwrap();
    let bytes = Bytes::from(raw);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    let run = |expr: FilterExpr, cols: Columns, batch_size: usize| -> (Vec<i64>, ScanMetrics) {
        let mut pruning = PruningOptions::ALL;
        pruning.page_index = false;
        pruning.bloom_filters = false;
        let mut scan = file
            .scan(
                ScanOptions::new()
                    .with_columns(cols)
                    .with_batch_size(batch_size)
                    .with_fetch_policy(FetchPolicy::FilterFirst)
                    .with_pruning(pruning)
                    .with_filter(expr),
            )
            .unwrap();
        let mut out = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    out.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                }
                ScanPoll::RowGroupSkipped { .. } => {}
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
        (out, scan.metrics())
    };

    let expected_or: Vec<i64> = (0..n)
        .filter(|&i| {
            countries[i] == Some("KR") || desc_refs[i].is_some_and(|s| s.contains("needle"))
        })
        .map(|i| i as i64)
        .collect();

    // Test both operand orders: cost-based reordering puts dict `country == "KR"`
    // before `description LIKE "%needle%"` regardless of user order!
    let expr_fwd = col("country")
        .eq("KR")
        .or(col("description").like("%needle%"));
    let expr_rev = col("description")
        .like("%needle%")
        .or(col("country").eq("KR"));

    for (label, expr) in [("fwd", expr_fwd), ("rev", expr_rev)] {
        for batch_size in [64usize, 73, 512] {
            // Filter-only `description`: whole-window short-circuit skips pages in 0..3200
            // and sparse sub-mask decode reads only the ~5% non-KR rows in 3200..4096.
            let (got, m) = run(expr.clone(), Columns::names(["id"]), batch_size);
            assert_eq!(
                got, expected_or,
                "{label} filter-only batch_size={batch_size}"
            );
            assert!(
                m.pages_skipped > 10,
                "{label} batch_size={batch_size}: expected short-circuit to skip description pages, got {m:?}"
            );

            // Output-shared `description`: still matches exact reference with sparse compaction.
            let (got_shared, _) = run(
                expr.clone(),
                Columns::names(["id", "description"]),
                batch_size,
            );
            assert_eq!(
                got_shared, expected_or,
                "{label} output-shared batch_size={batch_size}"
            );
        }
    }

    // Three-valued NOT(country == "US" AND description LIKE "%needle%"):
    // When `country` is NULL (UNKNOWN) and `description` does NOT contain "needle" (FALSE),
    // `UNKNOWN AND FALSE = FALSE`, so `NOT(FALSE) = TRUE`!
    // Short-circuiting inside `!top_level_where` MUST NOT drop UNKNOWN rows from `AND`!
    let not_and = !(col("country")
        .eq("US")
        .and(col("description").like("%needle%")));
    let expected_not_and: Vec<i64> = (0..n)
        .filter(|&i| {
            let c = countries[i].map(|s| s == "US");
            let d = desc_refs[i].map(|s| s.contains("needle"));
            let and_val = match (c, d) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            };
            and_val.is_some_and(|v| !v)
        })
        .map(|i| i as i64)
        .collect();
    for batch_size in [64usize, 73, 512] {
        let (got, _) = run(not_and.clone(), Columns::names(["id"]), batch_size);
        assert_eq!(got, expected_not_and, "not_and batch_size={batch_size}");
    }
}

#[test]
fn interval_residual_misaligned_dead_leaf_skip_remote_io_and_shared_output() {
    use std::ops::Range;
    use std::sync::atomic::{AtomicU64, Ordering};

    use par1::reader::{FetchPolicy, FilterOrder, IoHints, PruningOptions, ReadAt, ScanMetrics};
    use par1::writer::{ColumnOptions, Compression, StatisticsLevel, WriteOptions};

    struct CountingRemote {
        data: Bytes,
        bytes_read: AtomicU64,
    }

    impl ReadAt for CountingRemote {
        fn size(&self) -> std::io::Result<u64> {
            Ok(self.data.len() as u64)
        }

        fn read_at(&self, range: Range<u64>) -> std::io::Result<Bytes> {
            self.bytes_read
                .fetch_add(range.end - range.start, Ordering::Relaxed);
            Ok(self.data.slice(range.start as usize..range.end as usize))
        }

        fn read_ranges(&self, ranges: &[Range<u64>]) -> std::io::Result<Vec<Bytes>> {
            let chunks = self.data.read_ranges(ranges)?;
            let total: u64 = chunks.iter().map(|b| b.len() as u64).sum();
            self.bytes_read.fetch_add(total, Ordering::Relaxed);
            Ok(chunks)
        }

        fn hints(&self) -> IoHints {
            IoHints::REMOTE
        }
    }

    // 16,384 rows in 1 RG with deliberately misaligned page boundaries:
    // `a` (~1 KiB pages -> ~128 rows/page) vs `b` (~2.5 KiB pages -> ~320 rows/page).
    // Regions:
    // - 0..3000:      a in [0, 50] (AllMatched for a <= 250), b in [10000, 20000] (dead)
    // - 3000..5000:   a in [0, 500] (partial), b in [10000, 20000] (dead)
    // - 5000..9000:   a in [10000, 20000] (dead), b in [10000, 20000] (dead -> excluded)
    // - 9000..10500:  a in [0, 500] (partial), b in [0, 500] (partial -> overlap Full)
    // - 10500..13500: a in [10000, 20000] (dead), b in [0, 500] (partial)
    // - 13500..16384: a in [10000, 20000] (dead), b in [0, 50] (AllMatched for b <= 250)
    let n = 16_384usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let mut a_vals = Vec::with_capacity(n);
    let mut b_vals = Vec::with_capacity(n);
    let mut payload_owned = Vec::with_capacity(n);
    for i in 0..n {
        let (va, vb) = match i {
            0..3_000 => ((i % 50) as i64, 15_000 + (i % 1_000) as i64),
            3_000..5_000 => (((i * 37) % 500) as i64, 15_000 + (i % 1_000) as i64),
            5_000..9_000 => (15_000 + (i % 1_000) as i64, 15_000 + (i % 1_000) as i64),
            9_000..10_500 => (((i * 37) % 500) as i64, ((i * 53) % 500) as i64),
            10_500..13_500 => (15_000 + (i % 1_000) as i64, ((i * 53) % 500) as i64),
            _ => (15_000 + (i % 1_000) as i64, (i % 50) as i64),
        };
        a_vals.push(va);
        b_vals.push(vb);
        payload_owned.push(format!("row_{i:06}_payload_padding_text_xyz"));
    }
    let payload_refs: Vec<Option<&str>> = payload_owned.iter().map(|s| Some(s.as_str())).collect();

    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("a", IrType::Int64, false),
        IrField::new("b", IrType::Int64, false),
        IrField::new("payload", IrType::Utf8, false),
    ]));
    let batch = IrBatch::try_new(
        Arc::clone(&schema),
        vec![
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(ids), 0, n, None).unwrap(),
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(a_vals.clone()), 0, n, None)
                .unwrap(),
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(b_vals.clone()), 0, n, None)
                .unwrap(),
            make_utf8(&payload_refs),
        ],
        n,
    )
    .unwrap();

    let opts = WriteOptions::new()
        .with_compression(Compression::SNAPPY)
        .with_statistics(StatisticsLevel::Page)
        .with_max_row_group_rows(Some(n))
        .with_dictionary(false)
        .with_column("id", ColumnOptions::new().with_data_page_rows(512))
        .with_column("a", ColumnOptions::new().with_data_page_rows(256))
        .with_column("b", ColumnOptions::new().with_data_page_rows(384))
        .with_column("payload", ColumnOptions::new().with_data_page_rows(512));
    let mut raw = Vec::new();
    let mut w = ParquetWriter::try_new_with(&mut raw, Arc::clone(&schema), opts).unwrap();
    w.write(&batch).unwrap();
    w.finish().unwrap();
    let bytes = Bytes::from(raw);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    let expr = col("a")
        .between(0_i64, 250_i64)
        .or(col("b").between(0_i64, 250_i64));
    let expected_rows: Vec<usize> = (0..n)
        .filter(|&i| (0..=250).contains(&a_vals[i]) || (0..=250).contains(&b_vals[i]))
        .collect();

    type OutputRow = (i64, Option<i64>, Option<i64>, String);
    let run_remote = |cols: Columns,
                      policy: FetchPolicy,
                      order: FilterOrder,
                      batch_size: usize,
                      page_index: bool|
     -> (Vec<OutputRow>, ScanMetrics, u64) {
        let mut pruning = PruningOptions::ALL;
        pruning.page_index = page_index;
        pruning.bloom_filters = false;
        let src = Arc::new(CountingRemote {
            data: bytes.clone(),
            bytes_read: AtomicU64::new(0),
        });
        let scan_opts = ScanOptions::new()
            .with_columns(cols)
            .with_fetch_policy(policy)
            .with_filter_order(order)
            .with_batch_size(batch_size)
            .with_pruning(pruning)
            .with_filter(expr.clone());
        let mut reader = file.scan(scan_opts).unwrap().into_reader(Arc::clone(&src));
        let mut out = Vec::new();
        for b in &mut reader {
            let b = b.unwrap();
            let id_col = b.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
            let ncols = b.num_columns();
            for r in 0..b.num_rows() {
                let (va, vb, vp) = match ncols {
                    2 => {
                        let par1::ir::IrData::Utf8(v) = b.column(1).unwrap().data() else {
                            panic!("expected utf8 payload");
                        };
                        (None, None, v.value(r).to_owned())
                    }
                    3 => {
                        let a_s = b.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
                        let par1::ir::IrData::Utf8(v) = b.column(2).unwrap().data() else {
                            panic!("expected utf8 payload");
                        };
                        (Some(a_s[r]), None, v.value(r).to_owned())
                    }
                    4 => {
                        let a_s = b.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
                        let b_s = b.column(2).unwrap().as_scalar_slice::<i64>().unwrap();
                        let par1::ir::IrData::Utf8(v) = b.column(3).unwrap().data() else {
                            panic!("expected utf8 payload");
                        };
                        (Some(a_s[r]), Some(b_s[r]), v.value(r).to_owned())
                    }
                    _ => unreachable!(),
                };
                out.push((id_col[r], va, vb, vp));
            }
        }
        (
            out,
            reader.metrics(),
            src.bytes_read.load(Ordering::Relaxed),
        )
    };

    // 1. Filter-only `a` and `b`: verify exact match across all fetch policies,
    //    filter orders, and batch sizes, AND verify substantial remote I/O and
    //    decompression savings on misaligned pages.
    let (_, m_no_pi, bytes_no_pi) = run_remote(
        Columns::names(["id", "payload"]),
        FetchPolicy::Eager,
        FilterOrder::Adaptive,
        512,
        false,
    );
    let expected_id_payload: Vec<_> = expected_rows
        .iter()
        .map(|&i| (i as i64, None, None, payload_owned[i].clone()))
        .collect();
    for policy in [
        FetchPolicy::Eager,
        FetchPolicy::FilterFirst,
        FetchPolicy::Adaptive,
    ] {
        for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
            for batch_size in [17usize, 256, 4_096] {
                let (got, m, io_bytes) = run_remote(
                    Columns::names(["id", "payload"]),
                    policy,
                    order,
                    batch_size,
                    true,
                );
                assert_eq!(
                    got, expected_id_payload,
                    "filter-only mismatch policy={policy:?} order={order:?} batch={batch_size}"
                );
                // `id` (32 pages) and `payload` (32 pages) are output columns
                // covering ~75% of the RG (~52 pages), while `a` (64 pages) and
                // `b` (43 pages) skip excluded, AllMatched, and dead-branch pages.
                assert!(
                    m.pages_decompressed < m_no_pi.pages_decompressed * 3 / 5,
                    "expected >40% total page decompression reduction for {policy:?}/{order:?}/{batch_size}: with={m:?} without={m_no_pi:?}"
                );
                assert!(
                    m.pages_skipped >= 85,
                    "expected >=85 skipped pages for {policy:?}/{order:?}/{batch_size}: with={m:?}"
                );
                assert!(
                    io_bytes < bytes_no_pi * 2 / 3,
                    "expected remote I/O byte savings for {policy:?}/{order:?}/{batch_size}: with={io_bytes} without={bytes_no_pi}"
                );
            }
        }
    }

    // 2. Shared filter+output columns (`SELECT id, a, payload` and `SELECT id, a, b, payload`):
    //    `a` is dead for filtering on [10500..16384) and AllMatched on [0..3000),
    //    yet MUST still be output accurately on every surviving row!
    let expected_with_a: Vec<_> = expected_rows
        .iter()
        .map(|&i| (i as i64, Some(a_vals[i]), None, payload_owned[i].clone()))
        .collect();
    let expected_with_ab: Vec<_> = expected_rows
        .iter()
        .map(|&i| {
            (
                i as i64,
                Some(a_vals[i]),
                Some(b_vals[i]),
                payload_owned[i].clone(),
            )
        })
        .collect();
    for policy in [
        FetchPolicy::Eager,
        FetchPolicy::FilterFirst,
        FetchPolicy::Adaptive,
    ] {
        for batch_size in [19usize, 512, 4_096] {
            let (got_a, m_a, _) = run_remote(
                Columns::names(["id", "a", "payload"]),
                policy,
                FilterOrder::Adaptive,
                batch_size,
                true,
            );
            assert_eq!(
                got_a, expected_with_a,
                "shared output `a` mismatch policy={policy:?} batch={batch_size}"
            );
            // `b` is still filter-only so it still skips dead pages in [0..9000) and [13500..16384).
            assert!(
                m_a.pages_skipped >= 30,
                "expected filter-only `b` to keep skipping dead pages: {m_a:?}"
            );

            let (got_ab, _, _) = run_remote(
                Columns::names(["id", "a", "b", "payload"]),
                policy,
                FilterOrder::Adaptive,
                batch_size,
                true,
            );
            assert_eq!(
                got_ab, expected_with_ab,
                "shared output `a, b` mismatch policy={policy:?} batch={batch_size}"
            );
        }
    }
}

#[test]
fn interval_residual_three_valued_not_dict_isolation_offset_limit_and_multi_filter() {
    use par1::reader::{FetchPolicy, FilterOrder, PruningOptions, ScanFilter};
    use par1::writer::{ColumnOptions, Compression, StatisticsLevel, WriteOptions};

    // 4,096 rows across 32 pages (128 rows/page):
    // - `a` (nullable Int64):
    //     pages 0..4:   non-null [100..200] ({F} for a==5)
    //     pages 4..8:   nullable [100..200] + NULLs ({F,U} for a==5 — MUST NOT fold under NOT!)
    //     pages 8..12:  all-NULL ({U} for a==5)
    //     pages 12..16: non-null constant 5 ({T} for a==5)
    //     pages 16..32: mixed 5, 20, NULL ({T,F,U})
    // - `b` (nullable Int64): mixed 10, 30, NULL across all pages
    // - `c` (non-null Int64): 1 only on pages 4..12 and 24..28, else 0
    // - `tag` (dictionary Utf8): "alpha", "beta", "gamma" across all pages
    // - `bucket` (non-null Int64): 1 on pages 0..16, 2 on pages 16..32
    let n = 4_096usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let mut a_vals = Vec::with_capacity(n);
    let mut a_valid = BitBuilder::new(n);
    let mut b_vals = Vec::with_capacity(n);
    let mut b_valid = BitBuilder::new(n);
    let mut c_vals = Vec::with_capacity(n);
    let mut tags = Vec::with_capacity(n);
    let mut buckets = Vec::with_capacity(n);
    let mut a_opt = Vec::with_capacity(n);
    let mut b_opt = Vec::with_capacity(n);

    for i in 0..n {
        let page = i / 128;
        let av = match page {
            0..4 => Some(100_i64 + (i % 100) as i64),
            4..8 => {
                if i % 5 == 0 {
                    None
                } else {
                    Some(100_i64 + (i % 100) as i64)
                }
            }
            8..12 => None,
            12..16 => Some(5_i64),
            _ => match i % 7 {
                0 => None,
                1 => Some(5_i64),
                _ => Some(20_i64),
            },
        };
        let bv = match i % 6 {
            0 => None,
            1 | 2 => Some(10_i64),
            _ => Some(30_i64),
        };
        a_opt.push(av);
        b_opt.push(bv);
        a_vals.push(av.unwrap_or(0_i64));
        a_valid.append(av.is_some());
        b_vals.push(bv.unwrap_or(0_i64));
        b_valid.append(bv.is_some());
        c_vals.push(i64::from(
            (4..12).contains(&page) || (24..28).contains(&page),
        ));
        tags.push(Some(match i % 3 {
            0 => "alpha",
            1 => "beta",
            _ => "gamma",
        }));
        buckets.push(if page < 16 { 1_i64 } else { 2_i64 });
    }

    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("a", IrType::Int64, true),
        IrField::new("b", IrType::Int64, true),
        IrField::new("c", IrType::Int64, false),
        IrField::new("tag", IrType::Utf8, false),
        IrField::new("bucket", IrType::Int64, false),
    ]));
    let batch = IrBatch::try_new(
        Arc::clone(&schema),
        vec![
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(ids), 0, n, None).unwrap(),
            IrColumn::from_typed(
                &IrType::Int64,
                IrBuf::from_vec(a_vals),
                0,
                n,
                a_valid.finish_validity(),
            )
            .unwrap(),
            IrColumn::from_typed(
                &IrType::Int64,
                IrBuf::from_vec(b_vals),
                0,
                n,
                b_valid.finish_validity(),
            )
            .unwrap(),
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(c_vals.clone()), 0, n, None)
                .unwrap(),
            make_utf8(&tags),
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(buckets.clone()), 0, n, None)
                .unwrap(),
        ],
        n,
    )
    .unwrap();

    let opts = WriteOptions::new()
        .with_compression(Compression::SNAPPY)
        .with_statistics(StatisticsLevel::Page)
        .with_max_row_group_rows(Some(n))
        .with_data_page_rows(128)
        .with_dictionary(false)
        .with_column("tag", ColumnOptions::new().with_dictionary(true));
    let mut raw = Vec::new();
    let mut w = ParquetWriter::try_new_with(&mut raw, Arc::clone(&schema), opts).unwrap();
    w.write(&batch).unwrap();
    w.finish().unwrap();
    let bytes = Bytes::from(raw);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    let run = |filters: Vec<ScanFilter>,
               policy: FetchPolicy,
               order: FilterOrder,
               batch_size: usize,
               offset: usize,
               limit: Option<usize>,
               page_index: bool|
     -> (Vec<i64>, par1::reader::ScanMetrics) {
        let mut pruning = PruningOptions::ALL;
        pruning.page_index = page_index;
        pruning.bloom_filters = false;
        let mut scan_opts = ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_fetch_policy(policy)
            .with_filter_order(order)
            .with_batch_size(batch_size)
            .with_pruning(pruning)
            .with_offset(offset)
            .with_filters(filters);
        if let Some(lim) = limit {
            scan_opts = scan_opts.with_limit(lim);
        }
        let mut reader = file.scan(scan_opts).unwrap().into_reader(bytes.clone());
        let mut out = Vec::new();
        for b in &mut reader {
            let b = b.unwrap();
            out.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
        }
        (out, reader.metrics())
    };

    // 1. 3VL `NOT(a == 5 AND b == 10)` across all 5 page truth regimes.
    let not_and = !(col("a").eq(5_i64).and(col("b").eq(10_i64)));
    let expected_not_and: Vec<i64> = (0..n)
        .filter(|&i| {
            let ea = a_opt[i].map(|v| v == 5);
            let eb = b_opt[i].map(|v| v == 10);
            let and = match (ea, eb) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            };
            and.is_some_and(|v| !v)
        })
        .map(|i| i as i64)
        .collect();
    for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
        for batch_size in [23usize, 512] {
            let (got, m_on) = run(
                vec![ScanFilter::Expr(not_and.clone())],
                policy,
                FilterOrder::Adaptive,
                batch_size,
                0,
                None,
                true,
            );
            let (got_off, m_off) = run(
                vec![ScanFilter::Expr(not_and.clone())],
                policy,
                FilterOrder::Adaptive,
                batch_size,
                0,
                None,
                false,
            );
            assert_eq!(
                got, expected_not_and,
                "3VL NOT mismatch {policy:?}/{batch_size}"
            );
            assert_eq!(got_off, expected_not_and);
            // Zero-null {F}, zero-null {T}, and all-null {U} pages of `a` skip decompressing `a`.
            assert!(
                m_on.pages_decompressed < m_off.pages_decompressed,
                "expected 3VL NOT interval specialization to skip dead `a` pages: on={m_on:?} off={m_off:?}"
            );
        }
    }

    // 2. Dictionary cache key isolation across distinct residual variants on the
    //    same column `tag` and same filter id:
    //    `(tag == "alpha" AND bucket == 1) OR (tag == "beta" AND bucket == 2)`.
    let dict_iso = (col("tag").eq("alpha").and(col("bucket").eq(1_i64)))
        .or(col("tag").eq("beta").and(col("bucket").eq(2_i64)));
    let expected_dict: Vec<i64> = (0..n)
        .filter(|&i| {
            (tags[i] == Some("alpha") && buckets[i] == 1)
                || (tags[i] == Some("beta") && buckets[i] == 2)
        })
        .map(|i| i as i64)
        .collect();
    for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
        let (got, m_on) = run(
            vec![ScanFilter::Expr(dict_iso.clone())],
            policy,
            FilterOrder::Fixed,
            256,
            0,
            None,
            true,
        );
        let (got_off, m_off) = run(
            vec![ScanFilter::Expr(dict_iso.clone())],
            policy,
            FilterOrder::Fixed,
            256,
            0,
            None,
            false,
        );
        assert_eq!(got, expected_dict, "dict isolation mismatch {policy:?}");
        assert_eq!(got_off, expected_dict);
        // `bucket` is dead on both halves (pages 0..16 -> tag=="alpha",
        // pages 16..32 -> tag=="beta"), so all 32 pages of `bucket` are
        // dropped completely from fetch & decode!
        assert!(
            m_on.pages_decompressed + 32 <= m_off.pages_decompressed,
            "expected all 32 dead `bucket` pages eliminated: on={m_on:?} off={m_off:?}"
        );
        assert!(
            m_on.compressed_bytes_consumed < m_off.compressed_bytes_consumed,
            "expected dead `bucket` bytes omitted: on={m_on:?} off={m_off:?}"
        );
    }

    // 3. OFFSET / LIMIT cutting across interval transitions (`dict_iso` transitions at row 2048).
    for (offset, limit) in [
        (0, Some(10)),
        (670, Some(30)),
        (682, Some(100)),
        (1360, Some(50)),
    ] {
        let want: Vec<i64> = expected_dict
            .iter()
            .copied()
            .skip(offset)
            .take(limit.unwrap())
            .collect();
        for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
            let (got, _) = run(
                vec![ScanFilter::Expr(dict_iso.clone())],
                policy,
                FilterOrder::Adaptive,
                64,
                offset,
                limit,
                true,
            );
            assert_eq!(
                got, want,
                "offset={offset} limit={limit:?} policy={policy:?}"
            );
        }
    }

    // 4. Multi-filter interaction: sibling `Pred(bucket >= 1)` sharing `bucket`
    //    with `dict_iso` AND two compound `Expr`s with distinct interval plans.
    let multi_filters = vec![
        ScanFilter::from(col("bucket").ge(1_i64)),
        ScanFilter::Expr(dict_iso.clone()),
        ScanFilter::Expr(not_and.or(col("c").eq(1_i64))),
    ];
    for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
        for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
            let (got_on, _) = run(multi_filters.clone(), policy, order, 111, 0, None, true);
            let (got_off, _) = run(multi_filters.clone(), policy, order, 111, 0, None, false);
            assert_eq!(
                got_on, got_off,
                "multi-filter mismatch policy={policy:?} order={order:?}"
            );
        }
    }

    // 5. Mid-scan `tighten_limit` across interval transitions under both
    //    `RowGroup` and `FilterFirst`.
    for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
        let mut scan = file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_fetch_policy(policy)
                    .with_batch_size(64)
                    .with_filter(dict_iso.clone()),
            )
            .unwrap();
        let mut out = Vec::new();
        let mut tightened = false;
        loop {
            match scan.poll_batch().unwrap() {
                par1::reader::ScanPoll::Ready(b) => {
                    out.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                    if !tightened && out.len() >= 100 {
                        // Tighten across the row-2048 variant boundary.
                        scan.tighten_limit(620);
                        tightened = true;
                    }
                }
                par1::reader::ScanPoll::RowGroupSkipped { .. } => {}
                par1::reader::ScanPoll::NeedIo => {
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
                par1::reader::ScanPoll::Finished => break,
            }
        }
        let target_len = out.len();
        assert!(target_len > 100 && target_len < expected_dict.len());
        assert_eq!(
            out,
            expected_dict[..target_len],
            "tighten_limit mismatch policy={policy:?}"
        );
    }

    // 6. Dictionary-encoded dead-branch leaf with deferred `dict_prefix`:
    //    `tag_a` (dict) hot on first half, `tag_b` (dict) hot on second half.
    //    Under `FilterFirst`, a `LIMIT` satisfied in the first half must never
    //    fetch `tag_b`'s dictionary prefix or pages, while a full scan must
    //    fetch `tag_b`'s dictionary prefix once it reaches the second half.
    {
        let m = 2_048usize;
        let ids2: Vec<i64> = (0..m as i64).collect();
        let ta: Vec<Option<&str>> = (0..m)
            .map(|i| {
                Some(if i < 1_024 {
                    if i % 4 == 0 { "hit_a" } else { "miss_a" }
                } else {
                    "zzz_a"
                })
            })
            .collect();
        let tb: Vec<Option<&str>> = (0..m)
            .map(|i| {
                Some(if i >= 1_024 {
                    if i % 4 == 0 { "hit_b" } else { "miss_b" }
                } else {
                    "zzz_b"
                })
            })
            .collect();
        let s2 = Arc::new(IrSchema::new(vec![
            IrField::new("id", IrType::Int64, false),
            IrField::new("tag_a", IrType::Utf8, false),
            IrField::new("tag_b", IrType::Utf8, false),
        ]));
        let b2 = IrBatch::try_new(
            Arc::clone(&s2),
            vec![
                IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(ids2), 0, m, None).unwrap(),
                make_utf8(&ta),
                make_utf8(&tb),
            ],
            m,
        )
        .unwrap();
        let o2 = WriteOptions::new()
            .with_compression(Compression::SNAPPY)
            .with_statistics(StatisticsLevel::Page)
            .with_max_row_group_rows(Some(m))
            .with_data_page_rows(128)
            .with_dictionary(true);
        let mut raw2 = Vec::new();
        let mut w2 = ParquetWriter::try_new_with(&mut raw2, Arc::clone(&s2), o2).unwrap();
        w2.write(&b2).unwrap();
        w2.finish().unwrap();
        let bytes2 = Bytes::from(raw2);
        let file2 = ParquetFile::open(&bytes2, OpenOptions::default()).unwrap();
        let expr2 = col("tag_a").eq("hit_a").or(col("tag_b").eq("hit_b"));
        let expected2: Vec<i64> = (0..m as i64).filter(|i| i % 4 == 0).collect();

        for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
            let mut reader = file2
                .scan(
                    ScanOptions::new()
                        .with_columns(Columns::names(["id"]))
                        .with_fetch_policy(policy)
                        .with_batch_size(128)
                        .with_filter(expr2.clone()),
                )
                .unwrap()
                .into_reader(bytes2.clone());
            let mut got = Vec::new();
            for b in &mut reader {
                let b = b.unwrap();
                got.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            }
            assert_eq!(got, expected2, "dict deferred prefix full scan {policy:?}");
        }

        // Under FilterFirst with LIMIT 10, zero requests may touch leaf 2 (`tag_b`).
        let mut scan_lim = file2
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_fetch_policy(FetchPolicy::FilterFirst)
                    .with_batch_size(128)
                    .with_limit(10)
                    .with_filter(expr2),
            )
            .unwrap();
        let mut got_lim = Vec::new();
        let mut tag_b_data_kinds = Vec::new();
        loop {
            match scan_lim.poll_batch().unwrap() {
                par1::reader::ScanPoll::Ready(b) => {
                    got_lim
                        .extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                }
                par1::reader::ScanPoll::RowGroupSkipped { .. } => {}
                par1::reader::ScanPoll::NeedIo => {
                    let mut reqs = Vec::new();
                    scan_lim.drain_requests(&mut reqs);
                    for req in reqs {
                        if req.column == Some(2)
                            && matches!(
                                req.kind,
                                par1::reader::RangeKind::DictionaryPage
                                    | par1::reader::RangeKind::DataPage
                                    | par1::reader::RangeKind::ColumnChunk
                            )
                        {
                            tag_b_data_kinds.push(req.kind);
                        }
                        scan_lim
                            .complete(
                                req.id,
                                bytes2.slice(req.range.start as usize..req.range.end as usize),
                            )
                            .unwrap();
                    }
                }
                par1::reader::ScanPoll::Finished => break,
            }
        }
        assert_eq!(got_lim, expected2[..10]);
        assert!(
            tag_b_data_kinds.is_empty(),
            "FilterFirst LIMIT satisfied in first half must not request dead leaf tag_b data/dict pages, saw: {tag_b_data_kinds:?}"
        );
    }

    // 7. End-to-end fragmented variant-cap fallback (>16 distinct residual
    //    signatures across 5 columns) still produces exact results.
    {
        let m = 1_024usize; // 32 pages x 32 rows
        let ids3: Vec<i64> = (0..m as i64).collect();
        let mut cols_data: Vec<Vec<i64>> = (0..5).map(|_| Vec::with_capacity(m)).collect();
        for i in 0..m {
            let mask = (i / 32) as u32;
            for (bit, col_vec) in cols_data.iter_mut().enumerate() {
                let hot = ((mask >> bit) & 1) != 0;
                col_vec.push(if hot { (i % 10) as i64 } else { 100 });
            }
        }
        let s3 = Arc::new(IrSchema::new(vec![
            IrField::new("id", IrType::Int64, false),
            IrField::new("c0", IrType::Int64, false),
            IrField::new("c1", IrType::Int64, false),
            IrField::new("c2", IrType::Int64, false),
            IrField::new("c3", IrType::Int64, false),
            IrField::new("c4", IrType::Int64, false),
        ]));
        let mut cols3 =
            vec![IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(ids3), 0, m, None).unwrap()];
        for v in &cols_data {
            cols3.push(
                IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(v.clone()), 0, m, None)
                    .unwrap(),
            );
        }
        let b3 = IrBatch::try_new(Arc::clone(&s3), cols3, m).unwrap();
        let o3 = WriteOptions::new()
            .with_compression(Compression::SNAPPY)
            .with_statistics(StatisticsLevel::Page)
            .with_max_row_group_rows(Some(m))
            .with_data_page_rows(32)
            .with_dictionary(false);
        let mut raw3 = Vec::new();
        let mut w3 = ParquetWriter::try_new_with(&mut raw3, Arc::clone(&s3), o3).unwrap();
        w3.write(&b3).unwrap();
        w3.finish().unwrap();
        let bytes3 = Bytes::from(raw3);
        let file3 = ParquetFile::open(&bytes3, OpenOptions::default()).unwrap();
        let expr3 = col("c0")
            .eq(5_i64)
            .or(col("c1").eq(5_i64))
            .or(col("c2").eq(5_i64))
            .or(col("c3").eq(5_i64))
            .or(col("c4").eq(5_i64));
        let expected3: Vec<i64> = (0..m)
            .filter(|&i| cols_data.iter().any(|c| c[i] == 5))
            .map(|i| i as i64)
            .collect();
        for page_index in [true, false] {
            let mut pruning = PruningOptions::ALL;
            pruning.page_index = page_index;
            let mut reader = file3
                .scan(
                    ScanOptions::new()
                        .with_columns(Columns::names(["id"]))
                        .with_pruning(pruning)
                        .with_filter(expr3.clone()),
                )
                .unwrap()
                .into_reader(bytes3.clone());
            let mut got = Vec::new();
            for b in &mut reader {
                let b = b.unwrap();
                got.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            }
            assert_eq!(
                got, expected3,
                "fragmented fallback page_index={page_index}"
            );
        }
    }
}
