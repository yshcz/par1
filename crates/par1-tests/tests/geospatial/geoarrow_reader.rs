//! GeoArrow CRS, REE hoisting, embedded schema reconciliation, and force_view_types reader tests.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::types::Int32Type;
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, DictionaryArray, Int32Array, Int64Array, LargeBinaryArray,
    RecordBatch,
};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use par1_arrow::reader::{
    BoundingBox, Columns, OpenOptions, ParquetFile, ParquetReader, PruningOptions, ScanFilter,
    ScanOptions, StatisticsConverter, col,
};
use par1_arrow::schema::{
    ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, GEOARROW_WKB_EXTENSION_NAME,
};
use par1_arrow::writer::{ParquetWriter, WriteOptions};
use par1_format::metadata::{MetadataOptions, RowGroupMetadata, decode_footer, encode_footer};
use par1_format::schema::SchemaDescriptor;
use par1_format::types::LogicalType;

use super::helpers::*;

#[test]
fn geoarrow_crs_ree_embedded_conflict_and_projjson_kv_end_to_end() {
    use arrow_array::RunArray;
    use par1_arrow::reader::SchemaOptions;
    use par1_format::errors::ParquetErrorKind;
    use par1_format::schema::{GroupType, PrimitiveType};
    use par1_format::types::{EdgeInterpolationAlgorithm, PhysicalType, Repetition};

    let pt = wkb_point_2d(true, 1.0, 2.0);

    // 1. EPSG:4326 string & PROJJSON preserved; lowercase "ogc:crs84" normalized to None.
    let projjson_4326 =
        r#"{"type":"GeographicCRS","name":"WGS 84","id":{"authority":"EPSG","code":4326}}"#;
    let schema_crs = Arc::new(Schema::new(vec![
        Field::new("g_epsg", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"EPSG:4326"}"#)),
        Field::new("g_proj", DataType::Binary, false)
            .with_metadata(geo_meta(&format!(r#"{{"crs":{projjson_4326}}}"#))),
        Field::new("g_lower84", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"ogc:crs84"}"#)),
    ]));
    let batch_crs = RecordBatch::try_new(
        Arc::clone(&schema_crs),
        vec![
            Arc::new(BinaryArray::from_iter_values([&pt])),
            Arc::new(BinaryArray::from_iter_values([&pt])),
            Arc::new(BinaryArray::from_iter_values([&pt])),
        ],
    )
    .unwrap();
    let mut buf_crs = Vec::new();
    let mut w_crs = ParquetWriter::try_new_with(
        &mut buf_crs,
        schema_crs,
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    w_crs.write(&batch_crs).unwrap();
    w_crs.finish().unwrap();
    let bytes_crs = Bytes::from(buf_crs);
    let footer_crs = decode_footer(&bytes_crs, &MetadataOptions::new()).unwrap();
    assert_eq!(
        footer_crs.schema().column(0).logical_type(),
        Some(&LogicalType::geometry(Some("EPSG:4326".to_owned())))
    );
    assert_eq!(
        footer_crs.schema().column(1).logical_type(),
        Some(&LogicalType::geometry(Some(projjson_4326.to_owned())))
    );
    assert_eq!(
        footer_crs.schema().column(2).logical_type(),
        Some(&LogicalType::geometry(None))
    );

    // 2. RunEndEncoded inner `values` carrying `geoarrow.wkb` emits GEOMETRY + GeospatialStatistics.
    let run_ends_field = Arc::new(Field::new("run_ends", DataType::Int32, false));
    let values_field = Arc::new(
        Field::new("values", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"EPSG:4326"}"#)),
    );
    let ree_schema = Arc::new(Schema::new(vec![Field::new(
        "g_ree",
        DataType::RunEndEncoded(Arc::clone(&run_ends_field), Arc::clone(&values_field)),
        false,
    )]));
    let run_ends = Int32Array::from(vec![2i32]);
    let values = BinaryArray::from_iter_values([&pt]);
    let ree_data = RunArray::<Int32Type>::try_new(&run_ends, &values)
        .unwrap()
        .into_data()
        .into_builder()
        .data_type(DataType::RunEndEncoded(run_ends_field, values_field))
        .build()
        .unwrap();
    let ree_batch = RecordBatch::try_new(
        Arc::clone(&ree_schema),
        vec![Arc::new(RunArray::<Int32Type>::from(ree_data))],
    )
    .unwrap();
    let mut buf_ree = Vec::new();
    let mut w_ree = ParquetWriter::try_new_with(
        &mut buf_ree,
        ree_schema,
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    w_ree.write(&ree_batch).unwrap();
    w_ree.finish().unwrap();
    let bytes_ree = Bytes::from(buf_ree);
    let footer_ree = decode_footer(&bytes_ree, &MetadataOptions::new()).unwrap();
    assert_eq!(
        footer_ree.schema().column(0).logical_type(),
        Some(&LogicalType::geometry(Some("EPSG:4326".to_owned())))
    );
    let gs_ree = footer_ree
        .row_group(0)
        .column(0)
        .geospatial_statistics()
        .expect("REE geoarrow.wkb column emits GeospatialStatistics");
    assert_eq!(gs_ree.bbox(), Some(&BoundingBox::new(1.0, 1.0, 2.0, 2.0)));

    // 3. Explicit Parquet `crs = Some("{}")` round-trips through par1 read -> write without mutating to "srid:0".
    let pq_empty_braces = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
            .with_fields(vec![
                PrimitiveType::builder("g_obj", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(LogicalType::geometry(Some("{}".to_owned())))
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let single_geom_schema = Arc::new(Schema::new(vec![Field::new(
        "g_obj",
        DataType::Binary,
        false,
    )]));
    let single_batch = RecordBatch::try_new(
        Arc::clone(&single_geom_schema),
        vec![Arc::new(BinaryArray::from_iter_values([&pt]))],
    )
    .unwrap();
    let mut buf_braces = Vec::new();
    let mut w_braces = ParquetWriter::try_new_with(
        &mut buf_braces,
        single_geom_schema,
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_parquet_schema(pq_empty_braces),
    )
    .unwrap();
    w_braces.write(&single_batch).unwrap();
    w_braces.finish().unwrap();
    let read_batches: Vec<RecordBatch> = ParquetReader::open(Bytes::from(buf_braces))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(
        read_batches[0]
            .schema()
            .field(0)
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(r#"{"crs":"{}"}"#)
    );
    let mut buf_braces_rt = Vec::new();
    let mut w_braces_rt = ParquetWriter::try_new_with(
        &mut buf_braces_rt,
        read_batches[0].schema(),
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    w_braces_rt.write(&read_batches[0]).unwrap();
    w_braces_rt.finish().unwrap();
    let footer_braces_rt = decode_footer(&buf_braces_rt, &MetadataOptions::new()).unwrap();
    assert_eq!(
        footer_braces_rt.schema().column(0).logical_type(),
        Some(&LogicalType::geometry(Some("{}".to_owned())))
    );

    // 4. "projjson:<key>" file KV resolution through ParquetFile, unprojected & projected scans,
    //    AND conflicting embedded ARROW:schema reconciliation + requested schema rejection.
    let projjson_3857 = r#"{"type":"ProjectedCRS","name":"WGS 84 / Pseudo-Mercator","id":{"authority":"EPSG","code":3857}}"#;
    let pq_projjson = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
            .with_fields(vec![
                PrimitiveType::builder("id", PhysicalType::INT64)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(LogicalType::geography(
                        Some("projjson:epsg_3857".to_owned()),
                        Some(EdgeInterpolationAlgorithm::KARNEY),
                    ))
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    // Embed a conflicting planar Arrow schema alongside the authoritative Parquet GEOGRAPHY +
    // projjson:<key> by writing with plain BYTE_ARRAY and rewriting the Parquet footer schema
    // (simulating an external writer that emitted mismatched ARROW:schema metadata).
    let pq_projjson_plain = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
            .with_fields(vec![
                PrimitiveType::builder("id", PhysicalType::INT64)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let arrow_conflict = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g", DataType::BinaryView, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    ]));
    let batch_proj = RecordBatch::try_new(
        Arc::clone(&arrow_conflict),
        vec![
            Arc::new(Int64Array::from(vec![7i64])),
            Arc::new(BinaryViewArray::from_iter_values([&pt])),
        ],
    )
    .unwrap();
    let mut buf_proj = Vec::new();
    let mut w_proj = ParquetWriter::try_new_with(
        &mut buf_proj,
        arrow_conflict,
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(pq_projjson_plain)
            .with_metadata("epsg_3857", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    w_proj.write(&batch_proj).unwrap();
    w_proj.finish().unwrap();
    let bytes_proj = rewrite_footer(&Bytes::from(buf_proj), |_, schema, _| {
        *schema = Arc::new(pq_projjson);
    });

    let expected_meta = format!(r#"{{"crs":{projjson_3857},"edges":"karney"}}"#);
    for use_embed in [true, false] {
        let file = ParquetFile::open(
            &bytes_proj,
            OpenOptions::new()
                .with_schema(SchemaOptions::new().with_use_embedded_arrow_schema(use_embed)),
        )
        .unwrap();
        let expected_dt = if use_embed {
            DataType::BinaryView
        } else {
            DataType::Binary
        };
        assert_eq!(file.arrow_schema().field(1).data_type(), &expected_dt);
        assert_eq!(
            file.arrow_schema()
                .field(1)
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(expected_meta.as_str()),
            "use_embed={use_embed}"
        );
        assert_eq!(
            file.leaf_mapping()
                .arrow_field_for_leaf(1)
                .unwrap()
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(expected_meta.as_str()),
            "leaf_mapping use_embed={use_embed}"
        );

        // Unprojected scan (exercises ArrowBatchConverter::with_schemas_with_kv debug_assert).
        let unproj_batches: Vec<RecordBatch> = file
            .scan(ScanOptions::new())
            .unwrap()
            .into_reader(bytes_proj.clone())
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            unproj_batches[0]
                .schema()
                .field(1)
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(expected_meta.as_str())
        );

        // Projected scan (exercises ArrowBatchConverter::try_new_with_kv).
        let proj_batches: Vec<RecordBatch> = file
            .scan(ScanOptions::new().with_columns(Columns::names(["g"])))
            .unwrap()
            .into_reader(bytes_proj.clone())
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            proj_batches[0]
                .schema()
                .field(0)
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(expected_meta.as_str())
        );

        // ParquetFile::with_requested_schema rejects conflicting planar geoarrow.wkb.
        let bad_req = Arc::new(Schema::new(vec![
            Field::new("g", DataType::Binary, false)
                .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        ]));
        let err = file.with_requested_schema(bad_req).unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{err}"
        );

        // ScanFilter::Batch callback receives the resolved PROJJSON CRS metadata.
        let seen_meta = Arc::new(std::sync::Mutex::new(None::<String>));
        let seen_meta_cb = Arc::clone(&seen_meta);
        let batch_filter = ScanFilter::Batch {
            columns: Columns::names(["g"]),
            filter: Arc::new(move |batch: &RecordBatch| {
                *seen_meta_cb.lock().unwrap() = batch
                    .schema()
                    .field(0)
                    .metadata()
                    .get(ARROW_EXTENSION_METADATA_KEY)
                    .cloned();
                Ok(arrow_array::BooleanArray::from(vec![
                    true;
                    batch.num_rows()
                ]))
            }),
        };
        let filtered: Vec<RecordBatch> = file
            .scan(ScanOptions::new().with_filter(batch_filter))
            .unwrap()
            .into_reader(bytes_proj.clone())
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(
            seen_meta.lock().unwrap().as_deref(),
            Some(expected_meta.as_str()),
            "ScanFilter::Batch must see resolved projjson:<key> (use_embed={use_embed})"
        );
    }

    // 5. Same-kind embedded ARROW:schema with conflicting CRS (e.g. GEOMETRY OGC:CRS84 vs
    //    Parquet GEOMETRY EPSG:3857 / projjson:<key>) must reconcile to Parquet CRS, while
    //    compatible rich metadata (crs_type) is preserved verbatim.
    let pq_crs_conflict = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
            .with_fields(vec![
                PrimitiveType::builder("g_epsg", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(LogicalType::geometry(Some("EPSG:3857".to_owned())))
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g_proj", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(LogicalType::geometry(Some("projjson:epsg_3857".to_owned())))
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g_compat", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(LogicalType::geometry(Some("EPSG:4326".to_owned())))
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let arrow_crs_conflict = Arc::new(Schema::new(vec![
        Field::new("g_epsg", DataType::LargeBinary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("g_proj", DataType::BinaryView, false)
            .with_metadata(geo_meta(r#"{"crs":"projjson:epsg_3857"}"#)),
        Field::new("g_compat", DataType::LargeBinary, false).with_metadata(geo_meta(
            r#"{"crs":"EPSG:4326","crs_type":"authority_code"}"#,
        )),
    ]));
    let batch_crs_conflict = RecordBatch::try_new(
        Arc::clone(&arrow_crs_conflict),
        vec![
            Arc::new(LargeBinaryArray::from_iter_values([&pt])),
            Arc::new(BinaryViewArray::from_iter_values([&pt])),
            Arc::new(LargeBinaryArray::from_iter_values([&pt])),
        ],
    )
    .unwrap();
    let pq_crs_conflict_plain = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
            .with_fields(vec![
                PrimitiveType::builder("g_epsg", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g_proj", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g_compat", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let mut buf_conflict = Vec::new();
    let mut w_conflict = ParquetWriter::try_new_with(
        &mut buf_conflict,
        arrow_crs_conflict,
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(pq_crs_conflict_plain)
            .with_metadata("epsg_3857", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    w_conflict.write(&batch_crs_conflict).unwrap();
    w_conflict.finish().unwrap();
    let bytes_conflict = rewrite_footer(&Bytes::from(buf_conflict), |_, schema, _| {
        *schema = Arc::new(pq_crs_conflict);
    });
    let f_conflict = ParquetFile::open(
        &bytes_conflict,
        OpenOptions::new().with_schema(SchemaOptions::new().with_use_embedded_arrow_schema(true)),
    )
    .unwrap();
    assert_eq!(
        f_conflict.arrow_schema().field(0).data_type(),
        &DataType::LargeBinary
    );
    assert_eq!(
        f_conflict
            .arrow_schema()
            .field(0)
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(r#"{"crs":"EPSG:3857"}"#)
    );
    assert_eq!(
        f_conflict.arrow_schema().field(1).data_type(),
        &DataType::BinaryView
    );
    assert_eq!(
        f_conflict
            .arrow_schema()
            .field(1)
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(format!(r#"{{"crs":{projjson_3857}}}"#).as_str())
    );
    assert_eq!(
        f_conflict
            .arrow_schema()
            .field(2)
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(r#"{"crs":"EPSG:4326","crs_type":"authority_code"}"#)
    );

    // 6. RunEndEncoded inner `values` carrying rich `geoarrow.wkb` metadata on `LargeBinary`
    //    preserves both storage type and rich extension metadata under default embed_arrow_schema=true.
    let ree_rich_run_ends = Arc::new(Field::new("run_ends", DataType::Int32, false));
    let ree_rich_values = Arc::new(
        Field::new("values", DataType::LargeBinary, true).with_metadata(geo_meta(
            r#"{"crs":"EPSG:4326","crs_type":"authority_code"}"#,
        )),
    );
    let ree_rich_schema = Arc::new(Schema::new(vec![Field::new(
        "g_ree_rich",
        DataType::RunEndEncoded(Arc::clone(&ree_rich_run_ends), Arc::clone(&ree_rich_values)),
        false,
    )]));
    let ree_rich_data = RunArray::<Int32Type>::try_new(
        &Int32Array::from(vec![2i32]),
        &LargeBinaryArray::from_iter_values([&pt]),
    )
    .unwrap()
    .into_data()
    .into_builder()
    .data_type(DataType::RunEndEncoded(ree_rich_run_ends, ree_rich_values))
    .build()
    .unwrap();
    let ree_rich_batch = RecordBatch::try_new(
        Arc::clone(&ree_rich_schema),
        vec![Arc::new(RunArray::<Int32Type>::from(ree_rich_data))],
    )
    .unwrap();
    let mut buf_ree_rich = Vec::new();
    let mut w_ree_rich = ParquetWriter::try_new(&mut buf_ree_rich, ree_rich_schema).unwrap();
    w_ree_rich.write(&ree_rich_batch).unwrap();
    w_ree_rich.finish().unwrap();
    let f_ree_rich = ParquetFile::open(&Bytes::from(buf_ree_rich), OpenOptions::default()).unwrap();
    assert_eq!(
        f_ree_rich.arrow_schema().field(0).data_type(),
        &DataType::LargeBinary
    );
    assert_eq!(
        f_ree_rich
            .arrow_schema()
            .field(0)
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(r#"{"crs":"EPSG:4326","crs_type":"authority_code"}"#)
    );

    // 7. StatisticsConverter::row_group_null_counts and page_null_counts always report 0 on
    //    REQUIRED columns even when footer Statistics or ColumnIndex corruptly claim NULLs.
    use par1_arrow::reader::PageIndexPolicy;
    use par1_format::metadata::{ColumnIndexBuilder, encode_column_index, locate_footer};
    use par1_format::statistics::Statistics;
    use par1_format::types::BoundaryOrder;

    let req_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Binary, false).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    ]));
    let req_batch = RecordBatch::try_new(
        Arc::clone(&req_schema),
        vec![Arc::new(BinaryArray::from_iter_values([&pt, &pt]))],
    )
    .unwrap();
    let mut req_buf = Vec::new();
    let mut req_writer = ParquetWriter::try_new_with(
        &mut req_buf,
        req_schema,
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    req_writer.write(&req_batch).unwrap();
    req_writer.finish().unwrap();
    let req_bytes = Bytes::from(req_buf);
    let loc = locate_footer(&req_bytes, req_bytes.len() as u64).unwrap();
    let footer_req = decode_footer(&req_bytes, &MetadataOptions::new()).unwrap();
    let mut rgs_req: Vec<RowGroupMetadata> = footer_req.row_groups().to_vec();
    let corrupt_stats = Statistics::new(None, None).with_null_count(Some(2));
    rgs_req[0].column_mut(0).set_statistics(Some(corrupt_stats));
    let mut ci_builder = ColumnIndexBuilder::new(PhysicalType::BYTE_ARRAY);
    ci_builder.append(true, &[], &[], Some(2), None);
    ci_builder.set_boundary_order(BoundaryOrder::UNORDERED);
    let ci = ci_builder.build().unwrap();
    let mut ci_bytes = Vec::new();
    encode_column_index(&mut ci_bytes, &ci).unwrap();
    let ci_offset = loc.metadata_offset() as i64;
    let ci_len = ci_bytes.len() as i32;
    rgs_req[0]
        .column_mut(0)
        .set_column_index_offset(Some(ci_offset));
    rgs_req[0]
        .column_mut(0)
        .set_column_index_length(Some(ci_len));
    let mut patched_req = req_bytes[..loc.metadata_offset() as usize].to_vec();
    patched_req.extend_from_slice(&ci_bytes);
    encode_footer(
        &mut patched_req,
        footer_req.properties(),
        footer_req.schema(),
        &rgs_req,
        true,
    )
    .unwrap();
    let patched_req = Bytes::from(patched_req);
    let f_req = ParquetFile::open(
        &patched_req,
        OpenOptions::new().with_page_index(PageIndexPolicy::Optional),
    )
    .unwrap();
    let conv_req = StatisticsConverter::try_new(&f_req, 0).unwrap();
    let rg_nc = conv_req.row_group_null_counts(&[0]).unwrap();
    assert_eq!(rg_nc.len(), 1);
    assert!(!rg_nc.is_null(0));
    assert_eq!(rg_nc.value(0), 0);
    // Corrupt ColumnIndex on REQUIRED column is rejected by validate_column_index (or reports 0).
    if let Some(page_nc) = conv_req.page_null_counts(0).unwrap() {
        assert_eq!(page_nc.len(), 1);
        assert_eq!(page_nc.value(0), 0);
    }
}

#[test]
fn embedded_spherical_geoarrow_and_requested_schema_crs_validation() {
    use par1_arrow::reader::SchemaOptions;
    use par1_format::errors::ParquetErrorKind;
    use par1_format::schema::{GroupType, PrimitiveType};
    use par1_format::types::{PhysicalType, Repetition};

    let great_circle_line = wkb_linestring_2d(true, &[(-60.0, 45.0), (60.0, 45.0)]);
    let pt = wkb_point_2d(true, 1.0, 2.0);
    let apex_q = BoundingBox::new(-10.0, 10.0, 55.0, 65.0);

    // 1. Plain unannotated Parquet BYTE_ARRAY columns with embedded ARROW:schema carrying
    //    spherical `geoarrow.wkb` (both plain Binary and Dictionary(Int32, Binary)).
    let pq_plain = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
            .with_fields(vec![
                PrimitiveType::builder("id", PhysicalType::INT64)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::OPTIONAL)
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g_dict", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::OPTIONAL)
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let spherical_meta = geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#);
    let arrow_spherical = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g", DataType::Binary, true).with_metadata(spherical_meta.clone()),
        Field::new(
            "g_dict",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Binary)),
            true,
        )
        .with_metadata(spherical_meta),
    ]));
    let dict_arr = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![Some(0)]),
        Arc::new(BinaryArray::from_iter_values([&great_circle_line])),
    )
    .unwrap();
    let batch_sph = RecordBatch::try_new(
        Arc::clone(&arrow_spherical),
        vec![
            Arc::new(Int64Array::from(vec![1i64])),
            Arc::new(BinaryArray::from_iter_values([&great_circle_line])),
            Arc::new(dict_arr),
        ],
    )
    .unwrap();
    let mut buf_sph = Vec::new();
    let mut w_sph = ParquetWriter::try_new_with(
        &mut buf_sph,
        arrow_spherical,
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(pq_plain),
    )
    .unwrap();
    w_sph.write(&batch_sph).unwrap();
    w_sph.finish().unwrap();
    let bytes_sph = Bytes::from(buf_sph);

    // Default open (use_embedded_arrow_schema=true) and binary_as_string=true both honor
    // embedded spherical `geoarrow.wkb` and fail closed on the great-circle apex (pruning ON & OFF).
    for binary_as_string in [false, true] {
        let file = ParquetFile::open(
            &bytes_sph,
            OpenOptions::new()
                .with_schema(SchemaOptions::new().with_binary_as_string(binary_as_string)),
        )
        .unwrap();
        assert_eq!(file.arrow_schema().field(1).data_type(), &DataType::Binary);
        assert_eq!(
            file.arrow_schema()
                .field(1)
                .metadata()
                .get(ARROW_EXTENSION_NAME_KEY)
                .map(String::as_str),
            Some(GEOARROW_WKB_EXTENSION_NAME)
        );
        for col_name in ["g", "g_dict"] {
            for pruning in [PruningOptions::ALL, no_pruning()] {
                let ids = read_ids_reader(
                    &file,
                    &bytes_sph,
                    ScanOptions::new()
                        .with_columns(Columns::names(["id"]))
                        .with_filter(col(col_name).bbox_intersects(apex_q))
                        .with_pruning(pruning),
                );
                assert_eq!(
                    ids,
                    vec![1],
                    "binary_as_string={binary_as_string}, col={col_name}, pruning={pruning:?}"
                );
            }
        }
    }

    // Without embedded ARROW:schema, the unannotated plain BYTE_ARRAY rejects bbox_intersects.
    let file_no_emb = ParquetFile::open(
        &bytes_sph,
        OpenOptions::new().with_schema(SchemaOptions::new().with_use_embedded_arrow_schema(false)),
    )
    .unwrap();
    let err = file_no_emb
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("g").bbox_intersects(apex_q)),
        )
        .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{err}"
    );

    // 2. ParquetFile::with_requested_schema enforces CRS compatibility while allowing
    //    round-trip of file.arrow_schema() (including projjson:<key>) and plain Binary reads.
    let projjson_3857 = r#"{"type":"ProjectedCRS","name":"WGS 84 / Pseudo-Mercator","id":{"authority":"EPSG","code":3857}}"#;
    let pq_crs = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
            .with_fields(vec![
                PrimitiveType::builder("id", PhysicalType::INT64)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g_3857", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::OPTIONAL)
                    .with_logical_type(LogicalType::geometry(Some("EPSG:3857".to_owned())))
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g_proj", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::OPTIONAL)
                    .with_logical_type(LogicalType::geometry(Some("projjson:epsg_3857".to_owned())))
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let arrow_crs = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g_3857", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
        Field::new("g_proj", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"projjson:epsg_3857"}"#)),
    ]));
    let batch_crs = RecordBatch::try_new(
        Arc::clone(&arrow_crs),
        vec![
            Arc::new(Int64Array::from(vec![10i64])),
            Arc::new(BinaryArray::from_iter_values([&pt])),
            Arc::new(BinaryArray::from_iter_values([&pt])),
        ],
    )
    .unwrap();
    let mut buf_crs = Vec::new();
    let mut w_crs = ParquetWriter::try_new_with(
        &mut buf_crs,
        arrow_crs,
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_parquet_schema(pq_crs)
            .with_metadata("epsg_3857", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    w_crs.write(&batch_crs).unwrap();
    w_crs.finish().unwrap();
    let bytes_crs = Bytes::from(buf_crs);

    let f_crs = ParquetFile::open(&bytes_crs, OpenOptions::default()).unwrap();
    // Round-tripping file.arrow_schema() succeeds (including KV-resolved projjson:<key>).
    let f_rt = f_crs
        .with_requested_schema(Arc::clone(f_crs.arrow_schema()))
        .unwrap();
    assert_eq!(f_rt.arrow_schema(), f_crs.arrow_schema());

    // Requesting conflicting explicit CRS (EPSG:4326, OGC:CRS84, or unknown {}) fails.
    for bad_meta in [r#"{"crs":"EPSG:4326"}"#, r#"{"crs":"OGC:CRS84"}"#, "{}"] {
        let bad = Arc::new(Schema::new(vec![
            Field::new("g_3857", DataType::Binary, true).with_metadata(geo_meta(bad_meta)),
        ]));
        let err = f_crs.with_requested_schema(bad).unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput for {bad_meta}, got {err}"
        );
    }

    // Requesting plain Binary (no geoarrow.wkb) succeeds and still evaluates native GEOMETRY bbox filters.
    let plain_req = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g_3857", DataType::LargeBinary, true),
    ]));
    let f_plain = f_crs.with_requested_schema(plain_req).unwrap();
    assert!(
        !f_plain
            .arrow_schema()
            .field(1)
            .metadata()
            .contains_key(ARROW_EXTENSION_NAME_KEY)
    );
    let ids = read_ids_reader(
        &f_plain,
        &bytes_crs,
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_filter(col("g_3857").bbox_intersects(BoundingBox::new(0.0, 5.0, 0.0, 5.0))),
    );
    assert_eq!(ids, vec![10]);

    // 3. Virtual column selectors reject bbox_intersects with InvalidInput.
    use par1_arrow::reader::{row_group_index, row_number};
    for vcol in [row_number(), row_group_index()] {
        let err = f_crs
            .scan(ScanOptions::new().with_filter(vcol.bbox_intersects(apex_q)))
            .unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "virtual column must reject bbox_intersects: {err}"
        );
    }

    // 4. Layered with_schema_hint over embedded spherical geoarrow.wkb follows atomic
    //    extension metadata replacement: same-storage plain hint keeps spherical geoarrow.wkb,
    //    while storage-type changes or a distinct extension clear it cleanly.
    let f_sph = ParquetFile::open(&bytes_sph, OpenOptions::default()).unwrap();
    let f_same_type = f_sph
        .with_schema_hint(Arc::new(Schema::new(vec![
            Field::new("g", DataType::Binary, true)
                .with_metadata(HashMap::from([("doc".to_owned(), "kept".to_owned())])),
        ])))
        .unwrap();
    assert_eq!(
        read_ids_reader(
            &f_same_type,
            &bytes_sph,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("g").bbox_intersects(apex_q)),
        ),
        vec![1]
    );

    let f_changed_type = f_sph
        .with_schema_hint(Arc::new(Schema::new(vec![Field::new(
            "g",
            DataType::LargeBinary,
            true,
        )])))
        .unwrap();
    assert!(
        !f_changed_type
            .arrow_schema()
            .field(1)
            .metadata()
            .contains_key(ARROW_EXTENSION_NAME_KEY)
    );
    assert!(matches!(
        f_changed_type
            .scan(ScanOptions::new().with_filter(col("g").bbox_intersects(apex_q)))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    let f_other_ext = f_sph
        .with_schema_hint(Arc::new(Schema::new(vec![
            Field::new("g", DataType::Binary, true).with_metadata(HashMap::from([
                (ARROW_EXTENSION_NAME_KEY.to_owned(), "custom.ext".to_owned()),
                (ARROW_EXTENSION_METADATA_KEY.to_owned(), "{}".to_owned()),
            ])),
        ])))
        .unwrap();
    assert_eq!(
        f_other_ext
            .arrow_schema()
            .field(1)
            .metadata()
            .get(ARROW_EXTENSION_NAME_KEY)
            .map(String::as_str),
        Some("custom.ext")
    );
    assert!(matches!(
        f_other_ext
            .scan(ScanOptions::new().with_filter(col("g").bbox_intersects(apex_q)))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
}

#[test]
fn reader_embedded_force_view_types_and_raw_vs_geospatial_requested_schema() {
    use par1_arrow::reader::SchemaOptions;
    use par1_format::schema::{GroupType, PrimitiveType};
    use par1_format::types::{PhysicalType, Repetition};

    let great_circle = wkb_linestring_2d(true, &[(-60.0, 45.0), (60.0, 45.0)]);
    let apex_q = BoundingBox::new(-10.0, 10.0, 55.0, 65.0);

    let pq_plain = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
            .with_fields(vec![
                PrimitiveType::builder("id", PhysicalType::INT64)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::OPTIONAL)
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let arrow_sph = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&arrow_sph),
        vec![
            Arc::new(Int64Array::from(vec![42i64])),
            Arc::new(BinaryArray::from_iter_values([&great_circle])),
        ],
    )
    .unwrap();
    let mut buf = Vec::new();
    let mut w = ParquetWriter::try_new_with(
        &mut buf,
        arrow_sph,
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(pq_plain),
    )
    .unwrap();
    w.write(&batch).unwrap();
    w.finish().unwrap();
    let bytes = Bytes::from(buf);

    // Embedded spherical `geoarrow.wkb` + `force_view_types = true` upgrades layout to
    // `BinaryView` while preserving spherical geography semantics and `geoarrow.wkb` metadata.
    let f_view = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true)),
    )
    .unwrap();
    assert_eq!(
        f_view.arrow_schema().field(1).data_type(),
        &DataType::BinaryView
    );
    assert_eq!(
        f_view
            .arrow_schema()
            .field(1)
            .metadata()
            .get(ARROW_EXTENSION_NAME_KEY)
            .map(String::as_str),
        Some(GEOARROW_WKB_EXTENSION_NAME)
    );
    for pruning in [PruningOptions::ALL, no_pruning()] {
        let ids = read_ids_reader(
            &f_view,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("g").bbox_intersects(apex_q))
                .with_pruning(pruning),
        );
        assert_eq!(ids, vec![42]);
    }

    // Requesting plain BinaryView drops `geoarrow.wkb` metadata on unannotated BYTE_ARRAY,
    // whereas requesting spherical `geoarrow.wkb` BinaryView enables geodesic bbox filtering.
    let req_raw = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g", DataType::BinaryView, true),
    ]));
    let f_raw = f_view.with_requested_schema(req_raw).unwrap();
    assert!(
        !f_raw
            .arrow_schema()
            .field(1)
            .metadata()
            .contains_key(ARROW_EXTENSION_NAME_KEY)
    );
    assert!(
        f_raw
            .scan(ScanOptions::new().with_filter(col("g").bbox_intersects(apex_q)))
            .is_err()
    );

    let req_geo = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g", DataType::BinaryView, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
    ]));
    let f_geo = f_view.with_requested_schema(req_geo).unwrap();
    assert_eq!(
        f_geo
            .arrow_schema()
            .field(1)
            .metadata()
            .get(ARROW_EXTENSION_NAME_KEY)
            .map(String::as_str),
        Some(GEOARROW_WKB_EXTENSION_NAME)
    );
    for pruning in [PruningOptions::ALL, no_pruning()] {
        let ids = read_ids_reader(
            &f_geo,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("g").bbox_intersects(apex_q))
                .with_pruning(pruning),
        );
        assert_eq!(ids, vec![42]);
    }
}
