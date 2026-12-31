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
