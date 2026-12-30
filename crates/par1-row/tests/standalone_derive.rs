//! Verifies that `par1-row --features derive` works standalone in a model crate
//! without depending on `par1`, `par1-reader`, `par1-writer`, `par1-kernel`, or
//! `par1-compress`.

#![cfg(feature = "derive")]

use par1_row::{
    ColumnPredicate, ColumnSelector, ColumnStep, ParquetRead, ParquetRow, ParquetSchema,
    ParquetWrite, ScalarValue, ValuePredicate, col, iter_batch,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ParquetRow)]
#[parquet(crate = "par1_row", rename_all = "snake_case")]
enum Status {
    Pending,
    InProgress,
    #[parquet(rename = "done")]
    Completed,
}

#[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
#[parquet(crate = "par1_row", transparent)]
struct UserId(i64);

#[derive(Debug, Clone, PartialEq, ParquetRow)]
#[parquet(crate = "par1_row", sort_by(id asc))]
struct Record {
    #[parquet(field_id = 1)]
    id: UserId,
    #[parquet(zstd = 3, bloom(fpp = 0.01, ndv = 1000))]
    name: String,
    status: Status,
    #[parquet(decimal(9, 2))]
    amount: Option<i32>,
    #[parquet(default)]
    note: String,
}

#[derive(Debug, PartialEq, ParquetRead)]
#[parquet(crate = "par1_row")]
struct RecordView<'a> {
    #[parquet(field_id = 1)]
    id: UserId,
    name: &'a str,
    status: Status,
}

#[derive(Debug, ParquetWrite)]
#[parquet(crate = "par1_row")]
struct RecordInsert<'a> {
    #[parquet(field_id = 1)]
    id: UserId,
    name: &'a str,
    status: Status,
}

#[derive(Debug, ParquetSchema)]
#[parquet(crate = "par1_row")]
#[expect(
    dead_code,
    reason = "schema-only test struct never instantiates fields"
)]
struct SchemaOnly {
    key: String,
    value: i64,
}

#[test]
fn standalone_batch_roundtrip_and_cols() {
    let rows = vec![
        Record {
            id: UserId(1),
            name: "alpha".to_string(),
            status: Status::Pending,
            amount: Some(1250),
            note: "first".to_string(),
        },
        Record {
            id: UserId(2),
            name: "beta".to_string(),
            status: Status::Completed,
            amount: None,
            note: String::new(),
        },
    ];

    let batch = Record::to_batch(&rows).expect("encode batch");
    assert_eq!(batch.num_rows(), 2);

    let owned: Vec<Record> = iter_batch::<Record>(&batch)
        .expect("bind owned")
        .collect::<par1_row::Result<_>>()
        .expect("decode owned");
    assert_eq!(owned, rows);

    let borrowed: Vec<RecordView<'_>> = iter_batch::<RecordView<'_>>(&batch)
        .expect("bind borrowed")
        .collect::<par1_row::Result<_>>()
        .expect("decode borrowed");
    assert_eq!(
        borrowed,
        vec![
            RecordView {
                id: UserId(1),
                name: "alpha",
                status: Status::Pending,
            },
            RecordView {
                id: UserId(2),
                name: "beta",
                status: Status::Completed,
            },
        ]
    );

    let inserts = [RecordInsert {
        id: UserId(9),
        name: "gamma",
        status: Status::InProgress,
    }];
    let insert_batch = RecordInsert::to_batch(&inserts).expect("encode insert");
    assert_eq!(insert_batch.num_rows(), 1);

    assert_eq!(SchemaOnly::schema().fields().len(), 2);
    assert_eq!(Record::fields().len(), 5);
    assert_eq!(Record::column_settings().len(), 1);
    assert_eq!(Record::sort_columns().len(), 1);

    let cols = Record::cols();
    let expected_id_selector = ColumnSelector::steps([ColumnStep::field_id("id", 1)]);
    assert_eq!(cols.id.field_id(), Some(1));
    assert_eq!(cols.id.steps(), Some(&[ColumnStep::field_id("id", 1)][..]));
    assert_eq!(cols.id.selector(), expected_id_selector);
    assert_eq!(ColumnSelector::from(&cols.id), expected_id_selector);
    assert_eq!(ColumnSelector::from(cols.name.clone()), col("name"));
    assert_eq!(
        cols.id.eq(42),
        ColumnPredicate::new(
            expected_id_selector,
            ValuePredicate::Eq(ScalarValue::Int64(42))
        )
    );
    assert_eq!(
        cols.status.eq(Status::Completed).or_null(),
        ColumnPredicate::new(
            ColumnSelector::Name("status".to_string()),
            ValuePredicate::Eq(ScalarValue::Bytes(bytes::Bytes::from_static(b"done"))),
        )
        .with_null_allowed(true)
    );
    assert_eq!(cols.name.path(), Some(&["name".to_string()][..]));
}

#[test]
fn standalone_geospatial_roundtrip_borrowed_and_cols() {
    use std::collections::{BTreeMap, HashMap};

    use bytes::Bytes;
    use par1_format::types::EdgeInterpolationAlgorithm;
    use par1_ir::IrData;
    use par1_ir::schema::IrType;
    use par1_row::{BoundingBox, Geography, Geometry, GeospatialCol};

    fn wkb_point(x: f64, y: f64) -> Vec<u8> {
        let mut out = Vec::with_capacity(21);
        out.push(1u8);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(&y.to_le_bytes());
        out
    }

    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    #[parquet(crate = "par1_row", transparent)]
    struct MetricGeom(#[parquet(geometry(crs = "EPSG:3857"))] Vec<u8>);

    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    #[parquet(crate = "par1_row")]
    struct WrapperSchema {
        g: Geometry,
        gg: Geography,
        opt_g: Option<Geometry>,
    }

    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    #[parquet(crate = "par1_row")]
    struct AttrSchema {
        #[parquet(geometry)]
        g: Vec<u8>,
        #[parquet(geography)]
        gg: Vec<u8>,
        #[parquet(geometry)]
        opt_g: Option<Vec<u8>>,
    }

    // Default wrapper and attribute forms generate identical IR schemas.
    assert_eq!(WrapperSchema::schema(), AttrSchema::schema());
    assert_eq!(
        WrapperSchema::schema().fields()[0].data_type(),
        &IrType::geometry(None)
    );
    assert_eq!(
        WrapperSchema::schema().fields()[1].data_type(),
        &IrType::geography(None, None)
    );

    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    #[parquet(crate = "par1_row")]
    struct GeoRecord {
        #[parquet(field_id = 10)]
        center: Geometry,
        #[parquet(geometry(crs = "EPSG:3857"), field_id = 11)]
        projected: Vec<u8>,
        #[parquet(geography(crs = "OGC:CRS84", algorithm = "karney"), field_id = 12)]
        boundary: Option<Bytes>,
        metric: MetricGeom,
        routes: Vec<Option<Geography>>,
        landmarks: HashMap<String, Geometry>,
        ordered_areas: BTreeMap<String, Geography>,
    }

    #[derive(Debug, PartialEq, Eq, ParquetRead)]
    #[parquet(crate = "par1_row")]
    struct GeoView<'a> {
        #[parquet(field_id = 10)]
        center: Geometry<&'a [u8]>,
        #[parquet(geometry(crs = "EPSG:3857"), field_id = 11)]
        projected: &'a [u8],
        #[parquet(geography(crs = "OGC:CRS84", algorithm = "karney"), field_id = 12)]
        boundary: Option<&'a [u8]>,
    }

    assert_eq!(
        GeoRecord::schema().fields()[1].data_type(),
        &IrType::geometry(Some("EPSG:3857".to_owned()))
    );
    assert_eq!(
        GeoRecord::schema().fields()[2].data_type(),
        &IrType::geography(
            Some("OGC:CRS84".to_owned()),
            Some(EdgeInterpolationAlgorithm::KARNEY),
        )
    );
    assert_eq!(
        GeoRecord::schema().fields()[3].data_type(),
        &IrType::geometry(Some("EPSG:3857".to_owned()))
    );

    let pt1 = wkb_point(127.0, 37.5);
    let pt2 = wkb_point(139.7, 35.6);
    let rows = vec![
        GeoRecord {
            center: Geometry::new(pt1.clone()),
            projected: pt2.clone(),
            boundary: Some(Bytes::from(pt1.clone())),
            metric: MetricGeom(pt2.clone()),
            routes: vec![Some(Geography::new(pt1.clone())), None],
            landmarks: HashMap::from([("seoul".to_owned(), Geometry::new(pt1.clone()))]),
            ordered_areas: BTreeMap::from([("k".to_owned(), Geography::new(pt2.clone()))]),
        },
        GeoRecord {
            center: Geometry::new(Vec::new()),
            projected: pt1.clone(),
            boundary: None,
            metric: MetricGeom(Vec::new()),
            routes: Vec::new(),
            landmarks: HashMap::new(),
            ordered_areas: BTreeMap::new(),
        },
    ];

    let batch = GeoRecord::to_batch(&rows).expect("encode geospatial batch");
    let decoded: Vec<GeoRecord> = iter_batch::<GeoRecord>(&batch)
        .expect("bind owned geospatial")
        .collect::<par1_row::Result<_>>()
        .expect("decode owned geospatial");
    assert_eq!(decoded, rows);

    // Borrowed zero-copy slices point directly into the batch's Binary buffers.
    let IrData::Binary(center_vals) = batch.columns()[0].data() else {
        panic!("expected Binary storage for center");
    };
    let center_buf = center_vals.values().as_bytes().as_ptr_range();
    let IrData::Binary(proj_vals) = batch.columns()[1].data() else {
        panic!("expected Binary storage for projected");
    };
    let proj_buf = proj_vals.values().as_bytes().as_ptr_range();

    let views: Vec<GeoView<'_>> = iter_batch::<GeoView<'_>>(&batch)
        .expect("bind borrowed geospatial")
        .collect::<par1_row::Result<_>>()
        .expect("decode borrowed geospatial");
    assert_eq!(views[0].center.as_bytes(), pt1.as_slice());
    assert_eq!(views[0].projected, pt2.as_slice());
    assert_eq!(views[0].boundary, Some(pt1.as_slice()));
    assert_eq!(views[1].center.as_bytes(), &[][..]);
    assert_eq!(views[1].boundary, None);
    assert!(center_buf.contains(&views[0].center.0.as_ptr()));
    assert!(proj_buf.contains(&views[0].projected.as_ptr()));

    // Typed GeospatialCol handles on wrapper, attribute, and transparent fields.
    let cols = GeoRecord::cols();
    let _: GeospatialCol = cols.center.clone();
    let _: GeospatialCol = cols.projected.clone();
    let _: GeospatialCol = cols.boundary.clone();
    let _: GeospatialCol = cols.metric.clone();
    let bbox = BoundingBox::new(126.0, 128.0, 37.0, 38.0);
    assert_eq!(
        cols.center.bbox_intersects(bbox),
        ColumnSelector::steps([ColumnStep::field_id("center", 10)]).bbox_intersects(bbox)
    );
    assert_eq!(
        cols.projected.bbox_intersects(bbox),
        ColumnSelector::steps([ColumnStep::field_id("projected", 11)]).bbox_intersects(bbox)
    );
    assert_eq!(
        cols.boundary.is_null(),
        ColumnPredicate::new(
            ColumnSelector::steps([ColumnStep::field_id("boundary", 12)]),
            ValuePredicate::IsNull,
        )
    );
    assert_eq!(
        cols.metric.bbox_intersects(bbox),
        col("metric").bbox_intersects(bbox)
    );
}
