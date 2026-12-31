//! Bidirectional parquet 60.2.0 wire interop and nested/legacy schema geospatial tests.

use std::sync::Arc;

use arrow_array::builder::{BinaryBuilder, ListBuilder};
use arrow_array::{Array, BinaryArray, Int64Array, RecordBatch, StructArray};
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use par1_arrow::reader::{
    BoundingBox, ColumnSelector, Columns, OpenOptions, ParquetFile, ParquetReader, ScanOptions,
    SkipReason, col, prune_row_groups_by_bbox,
};
use par1_arrow::schema::{
    ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, GEOARROW_WKB_EXTENSION_NAME,
};
use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
use par1_format::schema::SchemaDescriptor;
use par1_format::types::LogicalType;
use par1_ir::geospatial::WkbGeometryBounder;

use super::helpers::*;

#[test]
fn bidirectional_wire_interop_with_parquet_60() {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::basic::{
        EdgeInterpolationAlgorithm as PqEdge, LogicalType as PqLogical, Repetition as PqRep,
        Type as PqPhys,
    };
    use parquet::data_type::{ByteArray, ByteArrayType, Int64Type};
    use parquet::file::properties::{EnabledStatistics, WriterProperties};
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::geospatial::accumulator::{
        GeoStatsAccumulator as PqGeoAcc, GeoStatsAccumulatorFactory as PqGeoFactory,
        init_geo_stats_accumulator_factory,
    };
    use parquet::geospatial::bounding_box::BoundingBox as PqBbox;
    use parquet::geospatial::statistics::GeospatialStatistics as PqGeoStats;
    use parquet::schema::types::{ColumnDescPtr, Type as PqType};

    // --- Direction A: par1-arrow::writer -> parquet 60.2.0 ---
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("geom_4d", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("geog_karney", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"EPSG:4267","edges":"karney"}"#)),
    ]));
    let p0 = wkb_point_zm(true, -10.0, 20.0, 100.0, 1.5);
    let p1 = wkb_point_zm(false, 30.0, 40.0, 250.0, 9.5);
    let b0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![10, 20, 30])),
            Arc::new(BinaryArray::from_iter([
                Some(p0.as_slice()),
                None,
                Some(p1.as_slice()),
            ])),
            Arc::new(BinaryArray::from_iter([
                Some(p0.as_slice()),
                Some(p1.as_slice()),
                None,
            ])),
        ],
    )
    .unwrap();
    let b1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![40, 50])),
            Arc::new(BinaryArray::from_iter([None::<&[u8]>, None])),
            Arc::new(BinaryArray::from_iter([None::<&[u8]>, None])),
        ],
    )
    .unwrap();

    let mut par1_buf = Vec::new();
    let mut par1_writer = ParquetWriter::try_new_with(
        &mut par1_buf,
        Arc::clone(&schema),
        WriteOptions::new().with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    par1_writer.write(&b0).unwrap();
    par1_writer.flush_row_group().unwrap();
    par1_writer.write(&b1).unwrap();
    par1_writer.flush_row_group().unwrap();
    par1_writer.finish().unwrap();
    let par1_bytes = Bytes::from(par1_buf);

    let pq_reader = SerializedFileReader::new(par1_bytes.clone()).unwrap();
    let pq_meta = pq_reader.metadata();
    assert_eq!(pq_meta.num_row_groups(), 2);

    // Check RG 0 geospatial_statistics decoded by parquet 60.2.0.
    let rg0_geom = pq_meta.row_group(0).column(1);
    let gs0 = rg0_geom
        .geo_statistics()
        .expect("parquet 60 decodes field 17");
    assert_eq!(gs0.geospatial_types(), Some(&vec![3001]));
    assert_eq!(
        gs0.bounding_box(),
        Some(
            &PqBbox::new(-10.0, 30.0, 20.0, 40.0)
                .with_zrange(100.0, 250.0)
                .with_mrange(1.5, 9.5)
        )
    );
    let st0 = rg0_geom
        .statistics()
        .expect("Statistics preserves null_count");
    assert_eq!(st0.null_count_opt(), Some(1));
    assert!(st0.min_bytes_opt().is_none());
    assert!(st0.max_bytes_opt().is_none());
    assert!(!st0.min_is_exact());
    assert!(!st0.max_is_exact());
    assert!(rg0_geom.column_index_offset().is_none());

    // RG 1 all-null omits geospatial_statistics and ColumnIndex while keeping null_count = 2.
    let rg1_geom = pq_meta.row_group(1).column(1);
    assert!(rg1_geom.geo_statistics().is_none());
    assert_eq!(rg1_geom.statistics().unwrap().null_count_opt(), Some(2));
    assert!(rg1_geom.column_index_offset().is_none());

    // Geography column carries LogicalType::Geography("EPSG:4267", KARNEY) and omits geo_statistics by default.
    assert_eq!(
        pq_meta
            .row_group(0)
            .column(2)
            .column_descr()
            .logical_type_ref(),
        Some(&PqLogical::geography(
            Some("EPSG:4267".to_owned()),
            Some(PqEdge::KARNEY),
        ))
    );
    assert!(pq_meta.row_group(0).column(2).geo_statistics().is_none());

    // Arrow reader in parquet 60.2.0 reads back identical WKB payload bytes.
    let arrow_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(par1_bytes)
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(arrow_batches.len(), 1);
    let out_geom = arrow_batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<BinaryArray>()
        .unwrap();
    assert_eq!(out_geom.len(), 5);
    assert_eq!(out_geom.value(0), p0.as_slice());
    assert!(out_geom.is_null(1));
    assert_eq!(out_geom.value(2), p1.as_slice());
    assert!(out_geom.is_null(3));
    assert!(out_geom.is_null(4));

    // Also verify native `par1_writer::ParquetWriter` -> `parquet` 60.2.0 + `par1_arrow::reader` interop.
    {
        use par1_ir::{
            BinaryValues, IrBatch, IrBuf, IrColumn, IrField, IrSchema, IrType, Offsets, RawBuf,
        };

        let ir_schema = Arc::new(IrSchema::new(vec![
            IrField::new("id", IrType::Int64, false),
            IrField::new("g", IrType::geometry(Some("EPSG:3857".to_owned())), false),
        ]));
        let id_col =
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1i64, 2]), 0, 2, None)
                .unwrap();
        let mut raw_bytes = Vec::new();
        let mut offsets = vec![0i32];
        for pt in [&p0, &p1] {
            raw_bytes.extend_from_slice(pt);
            offsets.push(raw_bytes.len() as i32);
        }
        let g_col = IrColumn::from_binary(
            BinaryValues::try_new(
                Offsets::try_new(IrBuf::from_vec(offsets), 0, 2).unwrap(),
                RawBuf::from_vec(raw_bytes),
            )
            .unwrap(),
            None,
        )
        .unwrap();
        let ir_batch = IrBatch::try_new(Arc::clone(&ir_schema), vec![id_col, g_col], 2).unwrap();
        let mut native_buf = Vec::new();
        let mut native_writer =
            par1_writer::ParquetWriter::try_new(&mut native_buf, ir_schema).unwrap();
        native_writer.write(&ir_batch).unwrap();
        native_writer.finish().unwrap();
        let native_bytes = Bytes::from(native_buf);

        let pq_r = SerializedFileReader::new(native_bytes.clone()).unwrap();
        let gs = pq_r
            .metadata()
            .row_group(0)
            .column(1)
            .geo_statistics()
            .expect("native par1-writer emits field 17");
        assert_eq!(gs.geospatial_types(), Some(&vec![3001]));
        assert_eq!(
            gs.bounding_box(),
            Some(
                &PqBbox::new(-10.0, 30.0, 20.0, 40.0)
                    .with_zrange(100.0, 250.0)
                    .with_mrange(1.5, 9.5)
            )
        );
        let arrow_read = ParquetFile::open(&native_bytes, OpenOptions::default()).unwrap();
        assert_eq!(
            arrow_read
                .arrow_schema()
                .field(1)
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(r#"{"crs":"EPSG:3857"}"#)
        );
    }

    // --- Direction B: parquet 60.2.0 -> par1-reader & par1-arrow::reader ---
    // Install a bridge accumulator factory in parquet 60.2.0 so its own Thrift
    // encoder emits field-17 GeospatialStatistics without requiring the optional
    // `parquet/geospatial` feature.
    struct PqBridgeAcc(WkbGeometryBounder);
    impl PqGeoAcc for PqBridgeAcc {
        fn is_valid(&self) -> bool {
            true
        }
        fn update_wkb(&mut self, wkb: &[u8]) {
            self.0.update_wkb(wkb);
        }
        fn finish(&mut self) -> Option<Box<PqGeoStats>> {
            let s = self.0.finish()?;
            let bbox = s.bbox().map(|b| {
                let mut pb = PqBbox::new(b.xmin(), b.xmax(), b.ymin(), b.ymax());
                if let (Some(zmin), Some(zmax)) = (b.zmin(), b.zmax()) {
                    pb = pb.with_zrange(zmin, zmax);
                }
                if let (Some(mmin), Some(mmax)) = (b.mmin(), b.mmax()) {
                    pb = pb.with_mrange(mmin, mmax);
                }
                pb
            });
            let types = s.geospatial_types().map(<[i32]>::to_vec);
            Some(Box::new(PqGeoStats::new(bbox, types)))
        }
    }
    struct PqBridgeFactory;
    impl PqGeoFactory for PqBridgeFactory {
        fn new_accumulator(&self, _descr: &ColumnDescPtr) -> Box<dyn PqGeoAcc> {
            Box::new(PqBridgeAcc(WkbGeometryBounder::new()))
        }
    }
    let _ = init_geo_stats_accumulator_factory(Arc::new(PqBridgeFactory));

    let pq_schema = Arc::new(
        PqType::group_type_builder("root")
            .with_fields(vec![
                Arc::new(
                    PqType::primitive_type_builder("id", PqPhys::INT64)
                        .with_repetition(PqRep::REQUIRED)
                        .build()
                        .unwrap(),
                ),
                Arc::new(
                    PqType::primitive_type_builder("geom", PqPhys::BYTE_ARRAY)
                        .with_repetition(PqRep::OPTIONAL)
                        .with_logical_type(Some(PqLogical::geometry(Some("EPSG:3857".to_owned()))))
                        .build()
                        .unwrap(),
                ),
                Arc::new(
                    PqType::primitive_type_builder("geog", PqPhys::BYTE_ARRAY)
                        .with_repetition(PqRep::OPTIONAL)
                        .with_logical_type(Some(PqLogical::geography(None, Some(PqEdge::VINCENTY))))
                        .build()
                        .unwrap(),
                ),
            ])
            .build()
            .unwrap(),
    );

    let props = Arc::new(
        WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build(),
    );
    let mut pq_buf = Vec::new();
    let mut pq_writer = SerializedFileWriter::new(&mut pq_buf, pq_schema, props).unwrap();

    let rg_data = [
        (
            [100i64, 101],
            [wkb_point_2d(true, 1.0, 2.0), wkb_point_2d(true, 3.0, 4.0)],
            [1i16, 1],
        ),
        (
            [200i64, 201],
            [
                wkb_point_2d(true, 80.0, 40.0),
                wkb_point_2d(true, 82.0, 42.0),
            ],
            [1i16, 1],
        ),
    ];

    for (ids, wkbs, defs) in &rg_data {
        let mut rg = pq_writer.next_row_group().unwrap();
        {
            let mut col = rg.next_column().unwrap().unwrap();
            col.typed::<Int64Type>()
                .write_batch(ids, None, None)
                .unwrap();
            col.close().unwrap();
        }
        for _ in 0..2 {
            let mut col = rg.next_column().unwrap().unwrap();
            let vals: Vec<ByteArray> = wkbs.iter().map(|b| ByteArray::from(b.clone())).collect();
            col.typed::<ByteArrayType>()
                .write_batch(&vals, Some(defs), None)
                .unwrap();
            col.close().unwrap();
        }
        rg.close().unwrap();
    }
    pq_writer.close().unwrap();
    let pq_bytes = Bytes::from(pq_buf);

    // par1-arrow reads the parquet 60.2.0 file (no embedded ARROW:schema), synthesizes
    // geoarrow.wkb metadata, decodes field-17 GeospatialStatistics, and prunes RG 0.
    let par1_file = ParquetFile::open(&pq_bytes, OpenOptions::default()).unwrap();
    assert_eq!(
        par1_file
            .arrow_schema()
            .field(1)
            .metadata()
            .get(ARROW_EXTENSION_NAME_KEY)
            .map(String::as_str),
        Some(GEOARROW_WKB_EXTENSION_NAME)
    );
    assert_eq!(
        par1_file
            .arrow_schema()
            .field(1)
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(r#"{"crs":"EPSG:3857"}"#)
    );
    assert_eq!(
        par1_file
            .arrow_schema()
            .field(2)
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(r#"{"crs":"OGC:CRS84","edges":"vincenty"}"#)
    );

    let q_rg1 = BoundingBox::new(79.0, 81.0, 39.0, 41.0);
    assert_eq!(
        prune_row_groups_by_bbox(&par1_file, "geom", &q_rg1, false).unwrap(),
        vec![false, true]
    );
    assert_eq!(
        prune_row_groups_by_bbox(&par1_file, "geog", &q_rg1, false).unwrap(),
        vec![false, true]
    );

    let counting = CountingSource::new(pq_bytes.clone());
    let (got_batches, got_skips) = run_arrow_scan(
        par1_file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("geom").bbox_intersects(q_rg1)),
            )
            .unwrap(),
        &counting,
    );
    assert_eq!(collect_ids(&got_batches), vec![200]);
    assert_eq!(got_skips, vec![(0, SkipReason::StatsPruned)]);

    // Point-only Geography column written by parquet 60.2.0 also prunes RG 0 via ScanFilter::Expr!
    let (got_geog_batches, got_geog_skips) = run_arrow_scan(
        par1_file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("geog").bbox_intersects(q_rg1)),
            )
            .unwrap(),
        &counting,
    );
    assert_eq!(collect_ids(&got_geog_batches), vec![200]);
    assert_eq!(got_geog_skips, vec![(0, SkipReason::StatsPruned)]);

    // Also verify ParquetReader directly reads all rows with exact WKB bytes.
    let all_batches: Vec<_> = ParquetReader::open(pq_bytes)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let total_rows: usize = all_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 4);
}

// =========================================================================
// Test 5: End-to-end CRS preservation (EPSG:4326, "{}"), REE inner values,
//         embedded ARROW:schema conflict reconciliation, and projjson:<key>
// =========================================================================

#[test]
fn nested_legacy_schemas_repeated_filter_rejection_and_variant_child() {
    use arrow_array::builder::{Int32Builder, MapBuilder};
    use arrow_array::{ArrayRef, ListArray, MapArray};
    use par1_format::errors::ParquetErrorKind;
    use par1_format::schema::{GroupType, PrimitiveType};
    use par1_format::types::{ConvertedType, PhysicalType, Repetition, VariantType};

    let p0 = wkb_point_2d(true, 0.0, 0.0);
    let p1 = wkb_point_2d(true, 1.0, 1.0);
    let p2 = wkb_point_2d(true, 50.0, 50.0);

    // 1. Bare REPEATED BYTE_ARRAY (GEOMETRY) and legacy 2-level OPTIONAL LIST -> REPEATED leaf.
    let list_item_req = Arc::new(
        Field::new("item", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    );
    let bare_root = GroupType::builder("arrow_schema")
        .with_fields(vec![
            PrimitiveType::builder("geoms", PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::REPEATED)
                .with_logical_type(LogicalType::geometry(None))
                .build()
                .unwrap()
                .into(),
        ])
        .build()
        .unwrap();
    let two_level_root = GroupType::builder("arrow_schema")
        .with_fields(vec![
            GroupType::builder("geoms")
                .with_repetition(Repetition::OPTIONAL)
                .with_converted_type(ConvertedType::LIST)
                .with_logical_type(LogicalType::List)
                .with_fields(vec![
                    PrimitiveType::builder("element", PhysicalType::BYTE_ARRAY)
                        .with_repetition(Repetition::REPEATED)
                        .with_logical_type(LogicalType::geometry(None))
                        .build()
                        .unwrap()
                        .into(),
                ])
                .build()
                .unwrap()
                .into(),
        ])
        .build()
        .unwrap();

    for (tag, pq_root, nullable) in [
        ("bare_repeated", bare_root, false),
        ("two_level_list", two_level_root, true),
    ] {
        let arrow_schema = Arc::new(Schema::new(vec![Field::new(
            "geoms",
            DataType::List(Arc::clone(&list_item_req)),
            nullable,
        )]));
        let mut lb = ListBuilder::new(BinaryBuilder::new()).with_field(Arc::clone(&list_item_req));
        lb.values().append_value(&p0);
        lb.values().append_value(&p1);
        lb.append(true);
        lb.values().append_value(&p2);
        lb.append(true);
        let batch =
            RecordBatch::try_new(Arc::clone(&arrow_schema), vec![Arc::new(lb.finish())]).unwrap();
        let mut buf = Vec::new();
        let mut w = ParquetWriter::try_new_with(
            &mut buf,
            arrow_schema,
            WriteOptions::new()
                .with_embed_arrow_schema(false)
                .with_parquet_schema(SchemaDescriptor::new(pq_root)),
        )
        .unwrap();
        w.write(&batch).unwrap();
        w.finish().unwrap();
        let bytes = Bytes::from(buf);

        let f = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        if let DataType::List(inner) = f.arrow_schema().field(0).data_type() {
            assert_eq!(inner.data_type(), &DataType::Binary);
            assert_eq!(
                inner
                    .metadata()
                    .get(ARROW_EXTENSION_NAME_KEY)
                    .map(String::as_str),
                Some(GEOARROW_WKB_EXTENSION_NAME),
                "{tag}"
            );
        } else {
            panic!("{tag}: expected DataType::List");
        }
        let batches: Vec<RecordBatch> = f
            .scan(ScanOptions::new())
            .unwrap()
            .into_reader(bytes)
            .collect::<Result<_, _>>()
            .unwrap();
        let la = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        let lens: Vec<usize> = (0..la.len()).map(|i| la.value(i).len()).collect();
        assert_eq!(lens, vec![2, 1], "{tag}");
        let row0 = la.value(0);
        let row0_bins = row0.as_any().downcast_ref::<BinaryArray>().unwrap();
        assert_eq!(row0_bins.value(0), p0.as_slice());
        assert_eq!(row0_bins.value(1), p1.as_slice());
        let row1 = la.value(1);
        let row1_bins = row1.as_any().downcast_ref::<BinaryArray>().unwrap();
        assert_eq!(row1_bins.value(0), p2.as_slice());
    }

    // 2. Deep nested Struct{g: GEOMETRY, inner: Struct{arr: List<GEOGRAPHY>}}, List<GEOMETRY>,
    //    Map<Int32, GEOMETRY>: full decode, s.g pruning, and InvalidInput on repeated leaves.
    let geog_item = Arc::new(
        Field::new("item", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
    );
    let geom_item = Arc::new(
        Field::new("item", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    );
    let inner_fields = Fields::from(vec![Field::new(
        "arr",
        DataType::List(Arc::clone(&geog_item)),
        true,
    )]);
    let s_fields = Fields::from(vec![
        Field::new("g", DataType::Binary, true).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("inner", DataType::Struct(inner_fields.clone()), true),
    ]);
    let map_val_field = Field::new("values", DataType::Binary, true)
        .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#));
    let mk_deep_batch = |id: i64, pt: &[u8]| {
        let mut inner_lb =
            ListBuilder::new(BinaryBuilder::new()).with_field(Arc::clone(&geog_item));
        inner_lb.values().append_value(pt);
        inner_lb.append(true);
        let inner_struct = StructArray::new(
            inner_fields.clone(),
            vec![Arc::new(inner_lb.finish()) as ArrayRef],
            None,
        );
        let s_arr = StructArray::new(
            s_fields.clone(),
            vec![
                Arc::new(BinaryArray::from_iter_values([pt])) as ArrayRef,
                Arc::new(inner_struct) as ArrayRef,
            ],
            None,
        );
        let mut arr_lb = ListBuilder::new(BinaryBuilder::new()).with_field(Arc::clone(&geom_item));
        arr_lb.values().append_value(pt);
        arr_lb.append(true);
        let mut mb = MapBuilder::new(None, Int32Builder::new(), BinaryBuilder::new())
            .with_values_field(map_val_field.clone());
        mb.keys().append_value(id as i32);
        mb.values().append_value(pt);
        mb.append(true).unwrap();
        let m_arr = mb.finish();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("s", DataType::Struct(s_fields.clone()), true),
            Field::new("arr", DataType::List(Arc::clone(&geom_item)), true),
            Field::new("m", m_arr.data_type().clone(), true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![id])),
                Arc::new(s_arr),
                Arc::new(arr_lb.finish()),
                Arc::new(m_arr),
            ],
        )
        .unwrap()
    };
    let b_deep0 = mk_deep_batch(1, &p1);
    let b_deep1 = mk_deep_batch(2, &p2);
    let mut deep_buf = Vec::new();
    let mut deep_w = ParquetWriter::try_new_with(
        &mut deep_buf,
        b_deep0.schema(),
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    deep_w.write(&b_deep0).unwrap();
    deep_w.flush_row_group().unwrap();
    deep_w.write(&b_deep1).unwrap();
    deep_w.flush_row_group().unwrap();
    deep_w.finish().unwrap();
    let deep_bytes = Bytes::from(deep_buf);
    let f_deep = ParquetFile::open(&deep_bytes, OpenOptions::default()).unwrap();

    // Full decode preserves nested rows & map values.
    let all_deep: Vec<RecordBatch> = f_deep
        .scan(ScanOptions::new())
        .unwrap()
        .into_reader(deep_bytes.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(all_deep.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
    let m0 = all_deep[0]
        .column(3)
        .as_any()
        .downcast_ref::<MapArray>()
        .unwrap();
    assert_eq!(
        m0.values()
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap()
            .value(0),
        p1.as_slice()
    );

    // Non-repeated nested struct leaf `s.g` prunes RG 1 via StatsPruned.
    let q_low = BoundingBox::new(-1.0, 5.0, -1.0, 5.0);
    let (sg_batches, sg_skips) = run_arrow_scan(
        f_deep
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(ColumnSelector::path(["s", "g"]).bbox_intersects(q_low)),
            )
            .unwrap(),
        &deep_bytes,
    );
    assert_eq!(collect_ids(&sg_batches), vec![1]);
    assert_eq!(sg_skips, vec![(1, SkipReason::StatsPruned)]);

    // Repeated leaves inside List, Map, and Struct{Struct{List}} reject bbox_intersects with InvalidInput.
    for repeated_path in [
        vec!["arr", "list", "item"],
        vec!["m", "key_value", "values"],
        vec!["s", "inner", "arr", "list", "item"],
    ] {
        let err =
            f_deep
                .scan(ScanOptions::new().with_filter(
                    ColumnSelector::path(repeated_path.clone()).bbox_intersects(q_low),
                ))
                .unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput for repeated path {repeated_path:?}, got {err}"
        );
    }

    // 3. LogicalType::Variant group whose `metadata` child carries LogicalType::Geometry.
    let variant_pq = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
            .with_fields(vec![
                GroupType::builder("var")
                    .with_repetition(Repetition::OPTIONAL)
                    .with_logical_type(LogicalType::Variant(VariantType {
                        specification_version: Some(1),
                    }))
                    .with_fields(vec![
                        PrimitiveType::builder("metadata", PhysicalType::BYTE_ARRAY)
                            .with_repetition(Repetition::REQUIRED)
                            .with_logical_type(LogicalType::geometry(None))
                            .build()
                            .unwrap()
                            .into(),
                        PrimitiveType::builder("value", PhysicalType::BYTE_ARRAY)
                            .with_repetition(Repetition::REQUIRED)
                            .build()
                            .unwrap()
                            .into(),
                    ])
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let var_fields = Fields::from(vec![
        Field::new("metadata", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("value", DataType::Binary, false),
    ]);
    let var_arrow = Arc::new(Schema::new(vec![Field::new(
        "var",
        DataType::Struct(var_fields.clone()),
        true,
    )]));
    let var_batch = RecordBatch::try_new(
        Arc::clone(&var_arrow),
        vec![Arc::new(StructArray::new(
            var_fields,
            vec![
                Arc::new(BinaryArray::from_iter_values([&p0])) as ArrayRef,
                Arc::new(BinaryArray::from_iter_values([&[0x01u8, 0x02][..]])) as ArrayRef,
            ],
            None,
        ))],
    )
    .unwrap();
    let mut var_buf = Vec::new();
    let mut var_w = ParquetWriter::try_new_with(
        &mut var_buf,
        var_arrow,
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_parquet_schema(variant_pq),
    )
    .unwrap();
    var_w.write(&var_batch).unwrap();
    var_w.finish().unwrap();
    let var_bytes = Bytes::from(var_buf);

    let f_var = ParquetFile::open(&var_bytes, OpenOptions::default()).unwrap();
    if let DataType::Struct(children) = f_var.arrow_schema().field(0).data_type() {
        assert_eq!(children[0].name(), "metadata");
        assert_eq!(children[0].data_type(), &DataType::Binary);
        assert_eq!(
            children[0]
                .metadata()
                .get(ARROW_EXTENSION_NAME_KEY)
                .map(String::as_str),
            Some(GEOARROW_WKB_EXTENSION_NAME)
        );
        assert_eq!(children[1].name(), "value");
        assert_eq!(children[1].data_type(), &DataType::Binary);
    } else {
        panic!("expected Struct for Variant column");
    }
    let var_rows: usize = f_var
        .scan(ScanOptions::new())
        .unwrap()
        .into_reader(var_bytes)
        .map(|b| b.unwrap().num_rows())
        .sum();
    assert_eq!(var_rows, 1);
}
