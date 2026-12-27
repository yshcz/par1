//! Native, async, and column-parallel geospatial schema, CRS, and `WriteLeaf` validation tests.

use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use bytes::Bytes;
use par1_format::types::{EdgeInterpolationAlgorithm, LogicalType};
use par1_ir::IrBatch;
use par1_ir::buffer::IrBuf;
use par1_ir::column::IrColumn;
use par1_ir::geospatial::GeospatialType;
use par1_ir::schema::{IrField, IrSchema, IrType};
use par1_writer::{AsyncParquetWriter, IrColumnInput, ParquetWriter, WriteOptions, shred_column};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field as PqField;

use super::helpers::*;

#[test]
fn native_and_parallel_writers_enforce_geospatial_compatibility_and_projjson_kv() {
    use par1_format::errors::ParquetErrorKind;
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};

    let pt = wkb_point_2d(true, 1.0, 2.0);
    let projjson_3857 = r#"{"type":"ProjectedCRS","name":"WGS 84 / Pseudo-Mercator","id":{"authority":"EPSG","code":3857}}"#;
    let projjson_3857_reordered = r#"{"id":{"code":3857,"authority":"EPSG"},"name":"WGS 84 / Pseudo-Mercator","type":"ProjectedCRS"}"#;
    let projjson_4326 =
        r#"{"type":"GeographicCRS","name":"WGS 84","id":{"authority":"EPSG","code":4326}}"#;

    // 1. Native ParquetWriter::write rejects Geography or different-CRS IrBatch on a Geometry
    //    writer, rejects nested Struct mismatches, and accepts plain Binary, EPSG:4326,
    //    and frozen WriteOptions projjson:<key> metadata.
    let writer_schema = Arc::new(IrSchema::new(vec![
        IrField::new("g", IrType::geometry(None), false),
        IrField::new(
            "g_kv",
            IrType::geometry(Some("projjson:local".to_owned())),
            false,
        ),
        IrField::new(
            "s",
            IrType::Struct(vec![IrField::new("child", IrType::geometry(None), false)].into()),
            false,
        ),
    ]));
    let mut writer = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&writer_schema),
        WriteOptions::new().with_metadata("local", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    // Unrelated append_metadata continues to work on geospatial writers.
    writer.append_metadata("note", Some("ok".to_owned()));

    let mk_batch = |g_geo: Option<GeospatialType>,
                    kv_geo: Option<GeospatialType>,
                    child_geo: Option<GeospatialType>| {
        let mk_field = |name: &str, geo: Option<GeospatialType>| {
            let ty = match geo {
                Some(geo) => IrType::Binary.with_geospatial(geo).unwrap(),
                None => IrType::Binary,
            };
            IrField::new(name, ty, false)
        };
        let f_g = mk_field("g", g_geo);
        let f_kv = mk_field("g_kv", kv_geo);
        let f_child = mk_field("child", child_geo);
        let s_field = IrField::new("s", IrType::Struct(vec![f_child].into()), false);
        let schema = Arc::new(IrSchema::new(vec![f_g, f_kv, s_field]));
        let c0 = binary_col(&[Some(&pt)]);
        let c1 = binary_col(&[Some(&pt)]);
        let c_struct = IrColumn::from_struct(vec![binary_col(&[Some(&pt)])], 0, 1, None).unwrap();
        IrBatch::try_new(schema, vec![c0, c1, c_struct], 1).unwrap()
    };

    // Compatible: EPSG:4326 on OGC:CRS84, key-reordered PROJJSON resolved against frozen
    // WriteOptions KV (`local`), and plain unannotated Binary.
    let ok_batch = mk_batch(
        Some(GeospatialType::geometry(Some("EPSG:4326".to_owned()))),
        Some(GeospatialType::geometry(Some(
            projjson_3857_reordered.to_owned(),
        ))),
        None,
    );
    writer.write(&ok_batch).unwrap();

    // Incompatible: Geography into Geometry, EPSG:3857 into CRS84, wrong CRS against projjson:local,
    // and nested Struct child mismatch (Geography into Geometry).
    let bad_batches = [
        mk_batch(Some(GeospatialType::geography(None, None)), None, None),
        mk_batch(
            Some(GeospatialType::geometry(Some("EPSG:3857".to_owned()))),
            None,
            None,
        ),
        mk_batch(
            None,
            Some(GeospatialType::geometry(Some("EPSG:4326".to_owned()))),
            None,
        ),
        mk_batch(None, None, Some(GeospatialType::geography(None, None))),
    ];
    for bad in &bad_batches {
        let err = writer.write(bad).unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput on Native ParquetWriter::write mismatch, got {err}"
        );
    }

    // 2. Column-parallel ColumnEncoder::write and write_leaves enforce WriteLeaf geospatial
    //    compatibility against the frozen WriteOptions projjson:<key> contract.
    let mut encoders = writer.column_encoders().unwrap();
    let bad_geog_field = IrField::new("g", IrType::geography(None, None), false);
    let c_pt = binary_col(&[Some(&pt)]);
    let bad_leaf = &shred_column(
        &bad_geog_field,
        IrColumnInput::new(&c_pt, bad_geog_field.data_type()),
    )
    .unwrap()[0];
    assert_eq!(
        bad_leaf.data_type().geospatial(),
        Some(GeospatialType::geography(None, None))
    );
    let enc_err = encoders[0].write(bad_leaf).unwrap_err();
    assert!(
        matches!(enc_err.kind(), ParquetErrorKind::InvalidInput(_)),
        "expected InvalidInput on parallel ColumnEncoder::write mismatch, got {enc_err}"
    );

    let ok_leaf_0 = &shred_column(
        &writer_schema.fields()[0],
        IrColumnInput::new(&c_pt, writer_schema.fields()[0].data_type()),
    )
    .unwrap()[0];
    let reordered_field = IrField::new(
        "g_kv",
        IrType::geometry(Some(projjson_3857_reordered.to_owned())),
        false,
    );
    let ok_leaf_kv = &shred_column(
        &reordered_field,
        IrColumnInput::new(&c_pt, reordered_field.data_type()),
    )
    .unwrap()[0];
    let ok_leaf_s = &shred_column(
        &writer_schema.fields()[2],
        IrColumnInput::new(
            &IrColumn::from_struct(vec![binary_col(&[Some(&pt)])], 0, 1, None).unwrap(),
            writer_schema.fields()[2].data_type(),
        ),
    )
    .unwrap()[0];
    let wl_err = writer
        .write_leaves(
            1,
            &[bad_leaf.clone(), ok_leaf_kv.clone(), ok_leaf_s.clone()],
        )
        .unwrap_err();
    assert!(
        matches!(wl_err.kind(), ParquetErrorKind::InvalidInput(_)),
        "expected InvalidInput on write_leaves mismatch, got {wl_err}"
    );
    encoders[0].write(ok_leaf_0).unwrap();
    encoders[1].write(ok_leaf_kv).unwrap();
    encoders[2].write(ok_leaf_s).unwrap();
    writer
        .write_leaves(
            1,
            &[ok_leaf_0.clone(), ok_leaf_kv.clone(), ok_leaf_s.clone()],
        )
        .unwrap();
    let meta = writer.finish().unwrap();
    assert!(
        meta.footer()
            .properties()
            .key_value_metadata()
            .unwrap()
            .iter()
            .any(|kv| kv.key() == "note" && kv.value() == Some("ok"))
    );

    // 3. Explicit with_parquet_schema(GEOMETRY) on a plain Binary IrSchema rejects incoming
    //    Geography batches/leaves, while conflicting explicit IrField::geospatial vs
    //    with_parquet_schema is rejected eagerly at writer construction before writing bytes.
    let plain_ir = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::Binary,
        false,
    )]));
    let pq_geom = SchemaDescriptor::new(
        GroupType::builder("schema")
            .with_fields(vec![
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(LogicalType::geometry(None))
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let geog_ir = Arc::new(IrSchema::new(vec![bad_geog_field.clone()]));
    let mut conflict_sink = Vec::new();
    assert!(matches!(
        ParquetWriter::try_new_with(
            &mut conflict_sink,
            Arc::clone(&geog_ir),
            WriteOptions::new().with_parquet_schema(pq_geom.clone()),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(conflict_sink.is_empty());
    assert!(matches!(
        AsyncParquetWriter::try_new_with(
            VecSink::default(),
            Arc::clone(&geog_ir),
            WriteOptions::new().with_parquet_schema(pq_geom.clone()),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        par1_writer::ColumnEncoder::try_new(
            &bad_geog_field,
            Arc::clone(pq_geom.column(0)),
            &WriteOptions::new(),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    let mut override_writer = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&plain_ir),
        WriteOptions::new().with_parquet_schema(pq_geom),
    )
    .unwrap();
    let plain_batch =
        IrBatch::try_new(Arc::clone(&plain_ir), vec![binary_col(&[Some(&pt)])], 1).unwrap();
    override_writer.write(&plain_batch).unwrap();

    let geog_batch = IrBatch::try_new(geog_ir, vec![binary_col(&[Some(&pt)])], 1).unwrap();
    assert!(matches!(
        override_writer.write(&geog_batch).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let mut ov_encoders = override_writer.column_encoders().unwrap();
    assert!(matches!(
        ov_encoders[0].write(bad_leaf).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    override_writer.finish().unwrap();

    // 4. Frozen projjson:<key> contract: duplicate initial keys fail at try_new_with,
    //    append_metadata cannot redefine or late-define a referenced projjson:<key>,
    //    and chunks from another writer with a different resolved CRS are rejected.
    let single_kv_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geometry(Some("projjson:local".to_owned())),
        false,
    )]));
    let batch_3857 = IrBatch::try_new(
        Arc::new(IrSchema::new(vec![IrField::new(
            "g",
            IrType::geometry(Some(projjson_3857.to_owned())),
            false,
        )])),
        vec![binary_col(&[Some(&pt)])],
        1,
    )
    .unwrap();
    let batch_4326 = IrBatch::try_new(
        Arc::new(IrSchema::new(vec![IrField::new(
            "g",
            IrType::geometry(Some(projjson_4326.to_owned())),
            false,
        )])),
        vec![binary_col(&[Some(&pt)])],
        1,
    )
    .unwrap();

    // 4a. Duplicate referenced projjson:<key> in WriteOptions / FramerOptions is rejected before writing bytes.
    let mut dup_sink = Vec::new();
    let dup_opts = WriteOptions::new()
        .with_metadata("local", Some(projjson_3857.to_owned()))
        .with_metadata("local", Some(projjson_4326.to_owned()));
    assert!(matches!(
        ParquetWriter::try_new_with(
            &mut dup_sink,
            Arc::clone(&single_kv_schema),
            dup_opts.clone()
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(dup_sink.is_empty());
    assert!(matches!(
        AsyncParquetWriter::try_new_with(
            VecSink::default(),
            Arc::clone(&single_kv_schema),
            dup_opts,
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    {
        use par1_format::metadata::KeyValue;
        use par1_writer::file::{BloomFilterPosition, FileFramer, FramerOptions};

        let pq_kv = Arc::new(SchemaDescriptor::new(
            GroupType::builder("schema")
                .with_fields(vec![
                    PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                        .with_repetition(Repetition::REQUIRED)
                        .with_logical_type(LogicalType::geometry(Some("projjson:local".to_owned())))
                        .build()
                        .unwrap()
                        .into(),
                ])
                .build()
                .unwrap(),
        ));
        let mut framer_sink = Vec::new();
        let framer_opts = FramerOptions {
            writer_version: 1,
            created_by: "par1".to_owned(),
            key_value_metadata: Some(vec![
                KeyValue::new("local".to_owned(), None),
                KeyValue::new("local".to_owned(), Some(projjson_3857.to_owned())),
            ]),
            sorting_columns: None,
            bloom_filter_position: BloomFilterPosition::AfterRowGroup,
            offset_index_disabled: false,
            write_path_in_schema: true,
        };
        assert!(matches!(
            FileFramer::try_new(&mut framer_sink, pq_kv, framer_opts)
                .unwrap_err()
                .kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
        assert!(framer_sink.is_empty());
    }

    // 4b. append_metadata cannot mutate a referenced projjson:<key> mid-file (sync & async,
    //     both with a subsequent write and when calling finish directly).
    let mut mut_direct = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&single_kv_schema),
        WriteOptions::new().with_metadata("local", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    mut_direct.write(&batch_3857).unwrap();
    mut_direct.append_metadata("local", Some(projjson_4326.to_owned()));
    assert!(matches!(
        mut_direct.finish().unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    let mut mut_w = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&single_kv_schema),
        WriteOptions::new().with_metadata("local", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    mut_w.write(&batch_3857).unwrap();
    mut_w.append_metadata("local", Some(projjson_4326.to_owned()));
    assert!(matches!(
        mut_w.write(&batch_4326).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        mut_w.finish().unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    let mut async_mut_w = AsyncParquetWriter::try_new_with(
        VecSink::default(),
        Arc::clone(&single_kv_schema),
        WriteOptions::new().with_metadata("local", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    block_ready(async_mut_w.write(&batch_3857)).unwrap();
    async_mut_w.append_metadata("local", Some(projjson_4326.to_owned()));
    assert!(matches!(
        block_ready(async_mut_w.write(&batch_4326))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        block_ready(async_mut_w.finish()).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    // Late append_metadata for an initially missing projjson:<key> also fails finish.
    let mut late_w = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&single_kv_schema),
        WriteOptions::new(),
    )
    .unwrap();
    late_w.append_metadata("local", Some(projjson_3857.to_owned()));
    assert!(matches!(
        late_w.write(&batch_3857).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        late_w.finish().unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    // 4c. Cross-writer chunk splicing rejects different resolved projjson:<key> CRSs while
    //     accepting canonically equivalent CRSs (e.g. reordered PROJJSON keys).
    let writer_a = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&single_kv_schema),
        WriteOptions::new().with_metadata("local", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    let mut writer_b = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&single_kv_schema),
        WriteOptions::new().with_metadata("local", Some(projjson_4326.to_owned())),
    )
    .unwrap();
    let mut writer_c = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&single_kv_schema),
        WriteOptions::new().with_metadata("local", Some(projjson_3857_reordered.to_owned())),
    )
    .unwrap();
    let mut writer_d = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&single_kv_schema),
        WriteOptions::new(),
    )
    .unwrap();
    let mut async_b = AsyncParquetWriter::try_new_with(
        VecSink::default(),
        Arc::clone(&single_kv_schema),
        WriteOptions::new().with_metadata("local", Some(projjson_4326.to_owned())),
    )
    .unwrap();

    let mut enc_a = writer_a.column_encoders().unwrap();
    let leaf_3857 = &shred_column(
        &batch_3857.schema().fields()[0],
        IrColumnInput::new(&c_pt, batch_3857.schema().fields()[0].data_type()),
    )
    .unwrap()[0];
    enc_a[0].write(leaf_3857).unwrap();
    let mut chunks = vec![enc_a[0].finish_chunk().unwrap()];

    // Writer B (local = 4326) and Writer D (local missing) reject chunk from Writer A (local = 3857),
    // leaving both writers open and the chunk unconsumed.
    assert!(matches!(
        writer_b.write_row_group(&mut chunks).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        writer_d.write_row_group(&mut chunks).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        block_ready(async_b.write_row_group(&mut chunks))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    // Writer C (local = reordered 3857) accepts the unconsumed chunk cleanly.
    writer_c.write_row_group(&mut chunks).unwrap();
    let meta_c = writer_c.finish().unwrap();
    assert_eq!(meta_c.num_rows(), 1);
    writer_b.finish().unwrap();
    writer_d.finish().unwrap();
    block_ready(async_b.finish()).unwrap();

    // 4d. Non-geospatial writers still allow duplicate and appended metadata keys untouched.
    let non_geo_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "b",
        IrType::Binary,
        false,
    )]));
    let non_geo_batch = IrBatch::try_new(
        Arc::clone(&non_geo_schema),
        vec![binary_col(&[Some(&pt)])],
        1,
    )
    .unwrap();
    let mut non_geo_w = ParquetWriter::try_new_with(
        Vec::new(),
        non_geo_schema,
        WriteOptions::new()
            .with_metadata("local", Some("first".to_owned()))
            .with_metadata("local", Some("second".to_owned())),
    )
    .unwrap();
    non_geo_w.write(&non_geo_batch).unwrap();
    non_geo_w.append_metadata("local", Some("third".to_owned()));
    let non_geo_meta = non_geo_w.finish().unwrap();
    let kvs = non_geo_meta
        .footer()
        .properties()
        .key_value_metadata()
        .unwrap();
    assert_eq!(kvs.iter().filter(|kv| kv.key() == "local").count(), 3);
}

#[test]
fn geospatial_schema_covers_ir_only_chunks_projjson_multi_col_recovery_and_unknown_algorithm() {
    use par1_format::errors::ParquetErrorKind;
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};
    use par1_writer::ColumnEncoder;
    use par1_writer::file::{FileFramer, FramerOptions};

    let pt = wkb_point_2d(true, 1.0, 2.0);
    let projjson_3857 = r#"{"type":"ProjectedCRS","name":"WGS 84 / Pseudo-Mercator","id":{"authority":"EPSG","code":3857}}"#;
    let projjson_4326 =
        r#"{"type":"GeographicCRS","name":"WGS 84","id":{"authority":"EPSG","code":4326}}"#;

    let plain_pq = SchemaDescriptor::new(
        GroupType::builder("root")
            .with_fields(vec![
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );

    // 1. Plain BYTE_ARRAY Parquet schema with IR-only geospatial annotations:
    //    chunks encoded by a GEOGRAPHY writer are rejected by a GEOMETRY writer
    //    even though both share identical plain BYTE_ARRAY ColumnDescriptors.
    let ir_geog_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geography(None, None),
        false,
    )]));
    let ir_geom_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geometry(None),
        false,
    )]));
    let writer_geog = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&ir_geog_schema),
        WriteOptions::new().with_parquet_schema(plain_pq.clone()),
    )
    .unwrap();
    let mut writer_geom = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&ir_geom_schema),
        WriteOptions::new().with_parquet_schema(plain_pq.clone()),
    )
    .unwrap();
    let mut async_geom = AsyncParquetWriter::try_new_with(
        VecSink::default(),
        Arc::clone(&ir_geom_schema),
        WriteOptions::new().with_parquet_schema(plain_pq.clone()),
    )
    .unwrap();
    let mut writer_geog_2 = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&ir_geog_schema),
        WriteOptions::new().with_parquet_schema(plain_pq.clone()),
    )
    .unwrap();

    let c_pt = binary_col(&[Some(&pt)]);
    let leaf_geog = shred_column(
        &ir_geog_schema.fields()[0],
        IrColumnInput::new(&c_pt, ir_geog_schema.fields()[0].data_type()),
    )
    .unwrap();
    let mut enc_geog = writer_geog.column_encoders().unwrap();
    enc_geog[0].write(&leaf_geog[0]).unwrap();
    let mut geog_chunks = vec![enc_geog[0].finish_chunk().unwrap()];

    assert!(matches!(
        writer_geom
            .write_row_group(&mut geog_chunks)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(geog_chunks[0].close_result().is_some());
    assert!(matches!(
        block_ready(async_geom.write_row_group(&mut geog_chunks))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(geog_chunks[0].close_result().is_some());
    writer_geog_2.write_row_group(&mut geog_chunks).unwrap();
    assert_eq!(writer_geog_2.finish().unwrap().num_rows(), 1);
    writer_geom.finish().unwrap();
    block_ready(async_geom.finish()).unwrap();

    // 2. Plain BYTE_ARRAY Parquet schema with IR-only projjson:local CRS rejects
    //    duplicate initial metadata keys and post-creation append_metadata mutation.
    let ir_kv_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geometry(Some("projjson:local".to_owned())),
        false,
    )]));
    assert!(matches!(
        ParquetWriter::try_new_with(
            Vec::new(),
            Arc::clone(&ir_kv_schema),
            WriteOptions::new()
                .with_parquet_schema(plain_pq.clone())
                .with_metadata("local", Some(projjson_3857.to_owned()))
                .with_metadata("local", Some(projjson_4326.to_owned())),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let mut ir_kv_w = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&ir_kv_schema),
        WriteOptions::new()
            .with_parquet_schema(plain_pq)
            .with_metadata("local", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    let ir_kv_batch = IrBatch::try_new(Arc::clone(&ir_kv_schema), vec![c_pt.clone()], 1).unwrap();
    ir_kv_w.write(&ir_kv_batch).unwrap();
    ir_kv_w.append_metadata("local", Some(projjson_4326.to_owned()));
    assert!(matches!(
        ir_kv_w.finish().unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    // 3. Multi-column write_row_group failing on the 2nd column's CRS mismatch
    //    leaves both chunks unconsumed and keeps both sync and async writers open.
    let two_col_schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new(
            "g",
            IrType::geometry(Some("projjson:local".to_owned())),
            false,
        ),
    ]));
    let w_src = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&two_col_schema),
        WriteOptions::new().with_metadata("local", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    let mut w_dst_sync = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&two_col_schema),
        WriteOptions::new().with_metadata("local", Some(projjson_4326.to_owned())),
    )
    .unwrap();
    let mut w_dst_async = AsyncParquetWriter::try_new_with(
        VecSink::default(),
        Arc::clone(&two_col_schema),
        WriteOptions::new().with_metadata("local", Some(projjson_4326.to_owned())),
    )
    .unwrap();

    let c_id =
        IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1i64]), 0, 1, None).unwrap();
    let mut enc_src = w_src.column_encoders().unwrap();
    let leaf_id = shred_column(
        &two_col_schema.fields()[0],
        IrColumnInput::new(&c_id, &IrType::Int64),
    )
    .unwrap();
    let leaf_g = shred_column(
        &two_col_schema.fields()[1],
        IrColumnInput::new(&c_pt, two_col_schema.fields()[1].data_type()),
    )
    .unwrap();
    enc_src[0].write(&leaf_id[0]).unwrap();
    enc_src[1].write(&leaf_g[0]).unwrap();
    let mut bad_pair = vec![
        enc_src[0].finish_chunk().unwrap(),
        enc_src[1].finish_chunk().unwrap(),
    ];

    assert!(matches!(
        w_dst_sync
            .write_row_group(&mut bad_pair)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(bad_pair[0].close_result().is_some());
    assert!(bad_pair[1].close_result().is_some());
    assert_eq!(w_dst_sync.row_groups().len(), 0);

    assert!(matches!(
        block_ready(w_dst_async.write_row_group(&mut bad_pair))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(bad_pair[0].close_result().is_some());
    assert!(bad_pair[1].close_result().is_some());
    assert_eq!(w_dst_async.row_groups().len(), 0);

    // Both destination writers remain open and accept valid chunks through finish().
    let mut enc_dst = w_dst_sync.column_encoders().unwrap();
    enc_dst[0].write(&leaf_id[0]).unwrap();
    enc_dst[1].write(&leaf_g[0]).unwrap();
    let mut good_sync = vec![
        enc_dst[0].finish_chunk().unwrap(),
        enc_dst[1].finish_chunk().unwrap(),
    ];
    w_dst_sync.write_row_group(&mut good_sync).unwrap();
    assert_eq!(w_dst_sync.finish().unwrap().num_rows(), 1);

    let mut enc_dst_a = w_dst_async.column_encoders().unwrap();
    enc_dst_a[0].write(&leaf_id[0]).unwrap();
    enc_dst_a[1].write(&leaf_g[0]).unwrap();
    let mut good_async = vec![
        enc_dst_a[0].finish_chunk().unwrap(),
        enc_dst_a[1].finish_chunk().unwrap(),
    ];
    block_ready(w_dst_async.write_row_group(&mut good_async)).unwrap();
    assert_eq!(block_ready(w_dst_async.finish()).unwrap().num_rows(), 1);

    // 4. Unknown EdgeInterpolationAlgorithm::_Unknown(99) is rejected eagerly at
    //    writer, encoder, and framer creation (with zero bytes emitted to sink).
    let pq_unknown = SchemaDescriptor::new(
        GroupType::builder("root")
            .with_fields(vec![
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(LogicalType::geography(
                        None,
                        Some(EdgeInterpolationAlgorithm::_Unknown(99)),
                    ))
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let plain_ir_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::Binary,
        false,
    )]));
    let mut unknown_sink = Vec::new();
    assert!(matches!(
        ParquetWriter::try_new_with(
            &mut unknown_sink,
            Arc::clone(&plain_ir_schema),
            WriteOptions::new().with_parquet_schema(pq_unknown.clone()),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(unknown_sink.is_empty());

    assert!(matches!(
        AsyncParquetWriter::try_new_with(
            VecSink::default(),
            Arc::clone(&plain_ir_schema),
            WriteOptions::new().with_parquet_schema(pq_unknown.clone()),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    assert!(matches!(
        ColumnEncoder::try_new(
            &plain_ir_schema.fields()[0],
            Arc::clone(pq_unknown.column(0)),
            &WriteOptions::new(),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    assert!(matches!(
        FileFramer::try_new(
            Vec::new(),
            Arc::new(pq_unknown),
            FramerOptions {
                writer_version: 1,
                created_by: "test".to_owned(),
                key_value_metadata: None,
                sorting_columns: None,
                bloom_filter_position: par1_writer::BloomFilterPosition::AfterRowGroup,
                offset_index_disabled: false,
                write_path_in_schema: true,
            },
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    // 5. Plain Binary ColumnEncoder tracks observed geospatial annotations on
    //    incoming leaves per chunk so spatial semantics cannot be laundered
    //    into a conflicting embedded/IR geospatial writer, rejects mixed-kind
    //    leaves within one chunk, and resets across chunks.
    let plain_pq_again = SchemaDescriptor::new(
        GroupType::builder("root")
            .with_fields(vec![
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let mut plain_enc = ColumnEncoder::try_new(
        &plain_ir_schema.fields()[0],
        Arc::clone(plain_pq_again.column(0)),
        &WriteOptions::new(),
    )
    .unwrap();
    let leaf_geom = shred_column(
        &ir_geom_schema.fields()[0],
        IrColumnInput::new(&c_pt, ir_geom_schema.fields()[0].data_type()),
    )
    .unwrap();
    let unknown_alg_field = IrField::new(
        "g",
        IrType::geography(None, Some(EdgeInterpolationAlgorithm::_Unknown(99))),
        false,
    );
    let leaf_unknown = shred_column(
        &unknown_alg_field,
        IrColumnInput::new(&c_pt, unknown_alg_field.data_type()),
    )
    .unwrap();

    // Unknown algorithm rejected on plain Binary encoder without poisoning it.
    assert!(matches!(
        plain_enc.write(&leaf_unknown[0]).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    // Feed a GEOGRAPHY leaf, then verify mixing GEOMETRY into the same chunk fails.
    plain_enc.write(&leaf_geog[0]).unwrap();
    assert!(matches!(
        plain_enc.write(&leaf_geom[0]).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let mut observed_geog_chunks = vec![plain_enc.finish_chunk().unwrap()];

    // Embedded/IR planar writer rejects the chunk encoded through the plain Binary encoder.
    let mut planar_dst = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&ir_geom_schema),
        WriteOptions::new().with_parquet_schema(plain_pq_again.clone()),
    )
    .unwrap();
    assert!(matches!(
        planar_dst
            .write_row_group(&mut observed_geog_chunks)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(observed_geog_chunks[0].close_result().is_some());
    planar_dst.finish().unwrap();

    // Plain non-geospatial writer still accepts raw chunks from the plain Binary encoder.
    let mut plain_dst = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&plain_ir_schema),
        WriteOptions::new().with_parquet_schema(plain_pq_again.clone()),
    )
    .unwrap();
    plain_dst
        .write_row_group(&mut observed_geog_chunks)
        .unwrap();
    assert_eq!(plain_dst.finish().unwrap().num_rows(), 1);

    // After finish_chunk(), observed geospatial state resets so the next chunk can encode GEOMETRY.
    plain_enc.write(&leaf_geom[0]).unwrap();
    let mut observed_geom_chunks = vec![plain_enc.finish_chunk().unwrap()];
    let mut planar_dst_ok = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&ir_geom_schema),
        WriteOptions::new().with_parquet_schema(plain_pq_again.clone()),
    )
    .unwrap();
    planar_dst_ok
        .write_row_group(&mut observed_geom_chunks)
        .unwrap();
    assert_eq!(planar_dst_ok.finish().unwrap().num_rows(), 1);

    // 6. Plain Binary ColumnEncoder resolves projjson:<key> against its own initial
    //    WriteOptions metadata, rejects duplicate CRS keys, and ignores empty (0-row)
    //    geospatial leaves when determining a chunk's observed geospatial type.
    let leaf_local_kv = shred_column(
        &ir_kv_schema.fields()[0],
        IrColumnInput::new(&c_pt, ir_kv_schema.fields()[0].data_type()),
    )
    .unwrap();
    let mut kv_plain_enc = ColumnEncoder::try_new(
        &plain_ir_schema.fields()[0],
        Arc::clone(plain_pq_again.column(0)),
        &WriteOptions::new().with_metadata("local", Some(projjson_4326.to_owned())),
    )
    .unwrap();
    // Same chunk accepts projjson:local (= EPSG:4326) followed by equivalent OGC:CRS84.
    kv_plain_enc.write(&leaf_local_kv[0]).unwrap();
    kv_plain_enc.write(&leaf_geom[0]).unwrap();
    let mut kv_plain_chunks = vec![kv_plain_enc.finish_chunk().unwrap()];

    // Writer with projjson:local and NO binding rejects the resolved EPSG:4326 chunk.
    let mut unbound_local_dst = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&ir_kv_schema),
        WriteOptions::new().with_parquet_schema(plain_pq_again.clone()),
    )
    .unwrap();
    assert!(matches!(
        unbound_local_dst
            .write_row_group(&mut kv_plain_chunks)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(kv_plain_chunks[0].close_result().is_some());
    unbound_local_dst.finish().unwrap();

    // Writer with matching projjson:local = EPSG:4326 accepts the chunk.
    let mut matching_local_dst = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&ir_kv_schema),
        WriteOptions::new()
            .with_parquet_schema(plain_pq_again.clone())
            .with_metadata("local", Some(projjson_4326.to_owned())),
    )
    .unwrap();
    matching_local_dst
        .write_row_group(&mut kv_plain_chunks)
        .unwrap();
    assert_eq!(matching_local_dst.finish().unwrap().num_rows(), 2);

    // Duplicate initial CRS key on plain Binary encoder is rejected when a projjson:<key> leaf arrives.
    let mut dup_plain_enc = ColumnEncoder::try_new(
        &plain_ir_schema.fields()[0],
        Arc::clone(plain_pq_again.column(0)),
        &WriteOptions::new()
            .with_metadata("local", Some(projjson_3857.to_owned()))
            .with_metadata("local", Some(projjson_4326.to_owned())),
    )
    .unwrap();
    assert!(matches!(
        dup_plain_enc.write(&leaf_local_kv[0]).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    // Empty (0-row) geospatial leaves must not pin a plain Binary encoder chunk's type.
    let c_empty = binary_col(&[]);
    let empty_geog_leaf = shred_column(
        &ir_geog_schema.fields()[0],
        IrColumnInput::new(&c_empty, ir_geog_schema.fields()[0].data_type()),
    )
    .unwrap();
    let empty_geom_leaf = shred_column(
        &ir_geom_schema.fields()[0],
        IrColumnInput::new(&c_empty, ir_geom_schema.fields()[0].data_type()),
    )
    .unwrap();
    let plain_leaf = shred_column(
        &plain_ir_schema.fields()[0],
        IrColumnInput::new(&c_pt, &IrType::Binary),
    )
    .unwrap();

    // 0-row Geography + 1-row Geometry succeeds and produces a Geometry chunk.
    plain_enc.write(&empty_geog_leaf[0]).unwrap();
    plain_enc.write(&leaf_geom[0]).unwrap();
    let mut after_empty_geom = vec![plain_enc.finish_chunk().unwrap()];
    let mut geom_after_empty = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&ir_geom_schema),
        WriteOptions::new().with_parquet_schema(plain_pq_again.clone()),
    )
    .unwrap();
    geom_after_empty
        .write_row_group(&mut after_empty_geom)
        .unwrap();
    assert_eq!(geom_after_empty.finish().unwrap().num_rows(), 1);

    // 0-row Geography + 1-row plain Binary leaves chunk unannotated so Geometry writer accepts it.
    plain_enc.write(&empty_geog_leaf[0]).unwrap();
    plain_enc.write(&plain_leaf[0]).unwrap();
    let mut after_empty_plain = vec![plain_enc.finish_chunk().unwrap()];
    let mut geom_accepts_plain = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&ir_geom_schema),
        WriteOptions::new().with_parquet_schema(plain_pq_again),
    )
    .unwrap();
    geom_accepts_plain
        .write_row_group(&mut after_empty_plain)
        .unwrap();
    assert_eq!(geom_accepts_plain.finish().unwrap().num_rows(), 1);

    // Once a non-empty Geography leaf pins the chunk, a conflicting 0-row Geometry leaf is rejected.
    plain_enc.write(&leaf_geog[0]).unwrap();
    assert!(matches!(
        plain_enc.write(&empty_geom_leaf[0]).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    // 7. Duplicate unreferenced projjson:<key> entries are rejected consistently across
    //    direct ParquetWriter::write, geospatial ColumnEncoder, and plain Binary
    //    ColumnEncoder regardless of metadata ordering or unrelated JSON metadata.
    let plain_pq_dup = SchemaDescriptor::new(
        GroupType::builder("root")
            .with_fields(vec![
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let local_kv_batch =
        IrBatch::try_new(Arc::clone(&ir_kv_schema), vec![c_pt.clone()], 1).unwrap();
    for (first, second) in [
        (projjson_3857, projjson_4326),
        (projjson_4326, projjson_3857),
    ] {
        let dup_opts = WriteOptions::new()
            .with_metadata("local", Some(first.to_owned()))
            .with_metadata("local", Some(second.to_owned()));

        // Direct ParquetWriter::write on OGC:CRS84 writer.
        let mut geo_w =
            ParquetWriter::try_new_with(Vec::new(), Arc::clone(&ir_geom_schema), dup_opts.clone())
                .unwrap();
        assert!(matches!(
            geo_w.write(&local_kv_batch).unwrap_err().kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
        // Geospatial ColumnEncoder on OGC:CRS84 writer.
        let mut geo_enc = geo_w.column_encoders().unwrap();
        assert!(matches!(
            geo_enc[0].write(&leaf_local_kv[0]).unwrap_err().kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
        geo_w.finish().unwrap();

        // Plain Binary ColumnEncoder with the same duplicate metadata.
        let mut plain_dup_enc = ColumnEncoder::try_new(
            &plain_ir_schema.fields()[0],
            Arc::clone(plain_pq_dup.column(0)),
            &dup_opts,
        )
        .unwrap();
        assert!(matches!(
            plain_dup_enc.write(&leaf_local_kv[0]).unwrap_err().kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
    }

    // Duplicate non-JSON values for `local` are rejected consistently whether or not
    // an unrelated JSON metadata entry is present.
    for with_unrelated_json in [false, true] {
        let mut opts = WriteOptions::new()
            .with_metadata("local", Some("not-json-1".to_owned()))
            .with_metadata("local", Some("not-json-2".to_owned()));
        if with_unrelated_json {
            opts = opts.with_metadata("other", Some(r#"{"a":1}"#.to_owned()));
        }
        let mut enc = ColumnEncoder::try_new(
            &plain_ir_schema.fields()[0],
            Arc::clone(plain_pq_dup.column(0)),
            &opts,
        )
        .unwrap();
        assert!(matches!(
            enc.write(&leaf_local_kv[0]).unwrap_err().kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
    }

    // 8. Multi-row-group write_leaves() on a plain Binary writer reuses pre-resolved
    //    CRS across row-group splits (both streamed and buffered) and preserves
    //    observed geospatial tracking in the final partial row group.
    let five_pts = binary_col(&[Some(&pt), Some(&pt), Some(&pt), Some(&pt), Some(&pt)]);
    let five_local_leaves = shred_column(
        &ir_kv_schema.fields()[0],
        IrColumnInput::new(&five_pts, ir_kv_schema.fields()[0].data_type()),
    )
    .unwrap();
    let one_geog_leaves = shred_column(
        &ir_geog_schema.fields()[0],
        IrColumnInput::new(&c_pt, ir_geog_schema.fields()[0].data_type()),
    )
    .unwrap();

    let rg_opts = WriteOptions::new()
        .with_max_row_group_rows(Some(2))
        .with_metadata("local", Some(projjson_4326.to_owned()));
    let mut sync_split =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&plain_ir_schema), rg_opts.clone())
            .unwrap();
    sync_split.write_leaves(5, &five_local_leaves).unwrap();
    // 2 + 2 streamed/flushed, 1 row buffered in RG 3 with observed Geometry(EPSG:4326).
    assert_eq!(sync_split.metrics().row_groups_written, 2);
    assert_eq!(sync_split.metrics().buffered_rows, 1);
    assert!(matches!(
        sync_split
            .write_leaves(1, &one_geog_leaves)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let sync_meta = sync_split.finish().unwrap();
    assert_eq!(sync_meta.num_row_groups(), 3);
    assert_eq!(sync_meta.num_rows(), 5);

    let mut async_split =
        AsyncParquetWriter::try_new_with(Vec::new(), Arc::clone(&plain_ir_schema), rg_opts)
            .unwrap();
    block_ready(async_split.write_leaves(5, &five_local_leaves)).unwrap();
    assert_eq!(async_split.metrics().row_groups_written, 2);
    assert_eq!(async_split.metrics().buffered_rows, 1);
    assert!(matches!(
        block_ready(async_split.write_leaves(1, &one_geog_leaves))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let async_meta = block_ready(async_split.finish()).unwrap();
    assert_eq!(async_meta.num_row_groups(), 3);
    assert_eq!(async_meta.num_rows(), 5);

    // 9. Explicit Parquet schema overrides enforce geospatial storage compatibility:
    //    - Geospatial IR fields cannot write to STRING/JSON/BSON/DECIMAL/ConvertedType::UTF8
    //      or non-BYTE_ARRAY columns.
    //    - Non-binary IR fields (Utf8, Int32, Dict<_, Utf8>) cannot be paired with Parquet
    //      GEOMETRY/GEOGRAPHY or carry geospatial annotations.
    //    - Plain Binary encoders targeting STRING/JSON/... reject incoming geospatial leaves
    //      while still accepting plain non-geospatial bytes.
    let single_pq = |phys: PhysicalType,
                     logical: Option<LogicalType>,
                     converted: Option<par1_format::types::ConvertedType>| {
        let mut b = PrimitiveType::builder("g", phys).with_repetition(Repetition::REQUIRED);
        if let Some(lt) = logical {
            b = b.with_logical_type(lt);
        }
        if let Some(ct) = converted {
            b = b.with_converted_type(ct);
        }
        SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![b.build().unwrap().into()])
                .build()
                .unwrap(),
        )
    };

    let pq_string = single_pq(PhysicalType::BYTE_ARRAY, Some(LogicalType::String), None);
    let pq_json = single_pq(PhysicalType::BYTE_ARRAY, Some(LogicalType::Json), None);
    let pq_bson = single_pq(PhysicalType::BYTE_ARRAY, Some(LogicalType::Bson), None);
    let pq_decimal = SchemaDescriptor::new(
        GroupType::builder("root")
            .with_fields(vec![
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(LogicalType::decimal(2, 10))
                    .with_precision(10)
                    .with_scale(2)
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let pq_legacy_utf8 = single_pq(
        PhysicalType::BYTE_ARRAY,
        None,
        Some(par1_format::types::ConvertedType::UTF8),
    );
    let pq_geom = single_pq(
        PhysicalType::BYTE_ARRAY,
        Some(LogicalType::geometry(None)),
        None,
    );
    let pq_geog = single_pq(
        PhysicalType::BYTE_ARRAY,
        Some(LogicalType::geography(None, None)),
        None,
    );

    // Binary + GEOMETRY IR field targeting non-geospatial annotated BYTE_ARRAY must fail.
    for bad_pq in [&pq_string, &pq_json, &pq_bson, &pq_decimal, &pq_legacy_utf8] {
        assert!(matches!(
            ParquetWriter::try_new_with(
                Vec::new(),
                Arc::clone(&ir_geom_schema),
                WriteOptions::new().with_parquet_schema(bad_pq.clone()),
            )
            .unwrap_err()
            .kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
        assert!(matches!(
            ColumnEncoder::try_new(
                &ir_geom_schema.fields()[0],
                Arc::clone(bad_pq.column(0)),
                &WriteOptions::new(),
            )
            .unwrap_err()
            .kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
    }

    // Non-binary IR fields (Utf8, LargeUtf8, Utf8View, Dict<I32, Utf8>) paired with Parquet
    // GEOMETRY or GEOGRAPHY must fail eagerly.
    for bad_ty in [
        IrType::Utf8,
        IrType::LargeUtf8,
        IrType::Utf8View,
        IrType::Dict {
            key: par1_ir::schema::DictKey::I32,
            value: Box::new(IrType::Utf8),
            ordered: false,
        },
    ] {
        let bad_schema = Arc::new(IrSchema::new(vec![IrField::new("g", bad_ty, false)]));
        for geo_pq in [&pq_geom, &pq_geog] {
            assert!(matches!(
                ParquetWriter::try_new_with(
                    Vec::new(),
                    Arc::clone(&bad_schema),
                    WriteOptions::new().with_parquet_schema(geo_pq.clone()),
                )
                .unwrap_err()
                .kind(),
                ParquetErrorKind::InvalidInput(_)
            ));
            assert!(matches!(
                ColumnEncoder::try_new(
                    &bad_schema.fields()[0],
                    Arc::clone(geo_pq.column(0)),
                    &WriteOptions::new(),
                )
                .unwrap_err()
                .kind(),
                ParquetErrorKind::InvalidInput(_)
            ));
        }
    }

    // Non-binary and nested container types cannot carry geospatial annotations in IR at all.
    for bad_ty in [
        IrType::Int32,
        IrType::Struct(vec![IrField::new("id", IrType::Int32, false)].into()),
        IrType::List(Box::new(IrField::new("item", IrType::Binary, true))),
    ] {
        assert!(matches!(
            bad_ty
                .with_geospatial(GeospatialType::geometry(None))
                .unwrap_err()
                .kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
    }

    // Plain Binary encoder targeting STRING rejects incoming geospatial leaves on both
    // ColumnEncoder::write and ParquetWriter::write_leaves, while still allowing plain bytes.
    let mut bin_to_str_enc = ColumnEncoder::try_new(
        &plain_ir_schema.fields()[0],
        Arc::clone(pq_string.column(0)),
        &WriteOptions::new(),
    )
    .unwrap();
    assert!(matches!(
        bin_to_str_enc.write(&leaf_geom[0]).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let mut bin_to_str_w = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&plain_ir_schema),
        WriteOptions::new().with_parquet_schema(pq_string),
    )
    .unwrap();
    let geom_batch = IrBatch::try_new(Arc::clone(&ir_geom_schema), vec![c_pt.clone()], 1).unwrap();
    assert!(matches!(
        bin_to_str_w.write(&geom_batch).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        bin_to_str_w.write_leaves(1, &leaf_geom).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let utf8_bytes = binary_col(&[Some(b"hello")]);
    let plain_utf8_leaves = shred_column(
        &plain_ir_schema.fields()[0],
        IrColumnInput::new(&utf8_bytes, &IrType::Binary),
    )
    .unwrap();
    bin_to_str_w.write_leaves(1, &plain_utf8_leaves).unwrap();
    assert_eq!(bin_to_str_w.finish().unwrap().num_rows(), 1);

    // 10. Plain Binary writer rejects an incoming batch with an unknown edge algorithm.
    let unknown_alg_schema = Arc::new(IrSchema::new(vec![unknown_alg_field]));
    let unknown_alg_batch = IrBatch::try_new(unknown_alg_schema, vec![c_pt], 1).unwrap();
    let mut plain_bin_w = ParquetWriter::try_new(Vec::new(), Arc::clone(&plain_ir_schema)).unwrap();
    assert!(matches!(
        plain_bin_w.write(&unknown_alg_batch).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    plain_bin_w.finish().unwrap();
}

fn block_on_fut<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

/// Verifies that a plain Binary writer rejects `Geometry -> Geography` within
/// the same chunk across all four `(write, write_leaves)` orderings in both
/// sync and async writers, preserving row 1 and leaving the writer usable.
#[test]
fn plain_binary_geometry_then_geography_all_four_write_orderings_sync_and_async() {
    use par1_format::errors::ParquetErrorKind;

    let plain_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::Binary,
        false,
    )]));
    let geom_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geometry(None),
        false,
    )]));
    let geog_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geography(None, None),
        false,
    )]));

    let pt1 = wkb_point_2d(true, 1.0, 2.0);
    let pt2 = wkb_point_2d(true, 3.0, 4.0);
    let c1 = binary_col(&[Some(&pt1)]);
    let c2 = binary_col(&[Some(&pt2)]);

    let geom_batch = IrBatch::try_new(Arc::clone(&geom_schema), vec![c1.clone()], 1).unwrap();
    let geog_batch = IrBatch::try_new(Arc::clone(&geog_schema), vec![c2.clone()], 1).unwrap();
    let geom_leaves = shred_column(
        &plain_schema.fields()[0],
        IrColumnInput::new(&c1, geom_schema.fields()[0].data_type()),
    )
    .unwrap();
    let geog_leaves = shred_column(
        &plain_schema.fields()[0],
        IrColumnInput::new(&c2, geog_schema.fields()[0].data_type()),
    )
    .unwrap();

    for first_via_leaves in [false, true] {
        for second_via_leaves in [false, true] {
            // Sync writer.
            let mut w = ParquetWriter::try_new(Vec::new(), Arc::clone(&plain_schema)).unwrap();
            if first_via_leaves {
                w.write_leaves(1, &geom_leaves).unwrap();
            } else {
                w.write(&geom_batch).unwrap();
            }
            let err = if second_via_leaves {
                w.write_leaves(1, &geog_leaves).unwrap_err()
            } else {
                w.write(&geog_batch).unwrap_err()
            };
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "sync ({first_via_leaves}, {second_via_leaves}) got {err:?}"
            );
            // Row 1 is preserved and writer remains usable to finish.
            let (meta, buf) = w.finish_into_inner().unwrap();
            assert_eq!(meta.num_rows(), 1);
            let reader = SerializedFileReader::new(Bytes::from(buf)).unwrap();
            let rows: Vec<_> = reader
                .get_row_iter(None)
                .unwrap()
                .map(Result::unwrap)
                .collect();
            assert_eq!(rows.len(), 1);
            assert_eq!(
                rows[0].get_column_iter().next().unwrap().1,
                &PqField::Bytes(pt1.as_slice().into())
            );

            // Async writer.
            let mut aw =
                AsyncParquetWriter::try_new(Vec::new(), Arc::clone(&plain_schema)).unwrap();
            if first_via_leaves {
                block_on_fut(aw.write_leaves(1, &geom_leaves)).unwrap();
            } else {
                block_on_fut(aw.write(&geom_batch)).unwrap();
            }
            let aerr = if second_via_leaves {
                block_on_fut(aw.write_leaves(1, &geog_leaves)).unwrap_err()
            } else {
                block_on_fut(aw.write(&geog_batch)).unwrap_err()
            };
            assert!(
                matches!(aerr.kind(), ParquetErrorKind::InvalidInput(_)),
                "async ({first_via_leaves}, {second_via_leaves}) got {aerr:?}"
            );
            let (ameta, abuf) = block_on_fut(aw.finish_into_inner()).unwrap();
            assert_eq!(ameta.num_rows(), 1);
            let areader = SerializedFileReader::new(Bytes::from(abuf)).unwrap();
            let arows: Vec<_> = areader
                .get_row_iter(None)
                .unwrap()
                .map(Result::unwrap)
                .collect();
            assert_eq!(arows.len(), 1);
            assert_eq!(
                arows[0].get_column_iter().next().unwrap().1,
                &PqField::Bytes(pt1.as_slice().into())
            );
        }
    }
}

/// Verifies CRS aliases, key-reordered PROJJSON, and duplicate `projjson:<key>`
/// metadata produce identical accept/reject decisions across `write()`,
/// `write_leaves()`, and standalone `ColumnEncoder::write()`.
#[test]
fn crs_aliases_reordered_projjson_and_duplicate_keys_consistent_across_write_paths() {
    use par1_format::errors::ParquetErrorKind;

    let proj_3857_a = r#"{"type":"ProjectedCRS","name":"WGS 84 / Pseudo-Mercator","id":{"authority":"EPSG","code":3857}}"#;
    let proj_3857_b = r#"{"id":{"code":3857,"authority":"EPSG"},"name":"WGS 84 / Pseudo-Mercator","type":"ProjectedCRS"}"#;
    let proj_4326 = r#"{"type":"GeographicCRS","id":{"authority":"EPSG","code":4326}}"#;

    let plain_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::Binary,
        false,
    )]));
    let declared_4326_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geometry(Some("EPSG:4326".to_owned())),
        false,
    )]));
    let crs84_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geometry(Some("OGC:CRS84".to_owned())),
        false,
    )]));
    let local_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geometry(Some("projjson:local".to_owned())),
        false,
    )]));
    let inline_b_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geometry(Some(proj_3857_b.to_owned())),
        false,
    )]));

    let pt = binary_col(&[Some(&wkb_point_2d(true, 1.0, 2.0))]);
    let batch_crs84 = IrBatch::try_new(Arc::clone(&crs84_schema), vec![pt.clone()], 1).unwrap();
    let batch_local = IrBatch::try_new(Arc::clone(&local_schema), vec![pt.clone()], 1).unwrap();
    let batch_inline_b =
        IrBatch::try_new(Arc::clone(&inline_b_schema), vec![pt.clone()], 1).unwrap();

    let leaves_crs84 = shred_column(
        &plain_schema.fields()[0],
        IrColumnInput::new(&pt, crs84_schema.fields()[0].data_type()),
    )
    .unwrap();
    let leaves_local = shred_column(
        &plain_schema.fields()[0],
        IrColumnInput::new(&pt, local_schema.fields()[0].data_type()),
    )
    .unwrap();
    let leaves_inline_b = shred_column(
        &plain_schema.fields()[0],
        IrColumnInput::new(&pt, inline_b_schema.fields()[0].data_type()),
    )
    .unwrap();

    // 1. Compatible aliases (EPSG:4326 <-> OGC:CRS84) and projjson:local <-> reordered PROJJSON
    //    succeed across write(), write_leaves(), and ColumnEncoder::write().
    let opts_3857 = WriteOptions::new().with_metadata("local", Some(proj_3857_a.to_owned()));
    let mut w =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&plain_schema), opts_3857.clone())
            .unwrap();
    w.write(&batch_local).unwrap();
    w.write(&batch_inline_b).unwrap();
    w.write_leaves(1, &leaves_local).unwrap();
    w.write_leaves(1, &leaves_inline_b).unwrap();
    assert_eq!(w.finish().unwrap().num_rows(), 4);

    let mut enc = ParquetWriter::try_new_with(Vec::new(), Arc::clone(&plain_schema), opts_3857)
        .unwrap()
        .column_encoders()
        .unwrap();
    enc[0].write(&leaves_local[0]).unwrap();
    enc[0].write(&leaves_inline_b[0]).unwrap();
    assert_eq!(
        enc[0]
            .finish_chunk()
            .unwrap()
            .close_result()
            .unwrap()
            .rows_written,
        2
    );

    let mut w_alias =
        ParquetWriter::try_new(Vec::new(), Arc::clone(&declared_4326_schema)).unwrap();
    w_alias.write(&batch_crs84).unwrap();
    w_alias.write_leaves(1, &leaves_crs84).unwrap();
    assert_eq!(w_alias.finish().unwrap().num_rows(), 2);

    // 2. Duplicate projjson:<key> metadata is rejected uniformly on write(), write_leaves(),
    //    and ColumnEncoder::write() regardless of value ordering.
    for (first_val, second_val) in [(proj_3857_a, proj_4326), (proj_4326, proj_3857_a)] {
        let dup_opts = WriteOptions::new()
            .with_metadata("local", Some(first_val.to_owned()))
            .with_metadata("local", Some(second_val.to_owned()));

        for schema in [&plain_schema, &declared_4326_schema] {
            let mut ws =
                ParquetWriter::try_new_with(Vec::new(), Arc::clone(schema), dup_opts.clone())
                    .unwrap();
            assert!(matches!(
                ws.write(&batch_local).unwrap_err().kind(),
                ParquetErrorKind::InvalidInput(_)
            ));
            assert!(matches!(
                ws.write_leaves(1, &leaves_local).unwrap_err().kind(),
                ParquetErrorKind::InvalidInput(_)
            ));
            ws.finish().unwrap();

            let mut wa =
                AsyncParquetWriter::try_new_with(Vec::new(), Arc::clone(schema), dup_opts.clone())
                    .unwrap();
            assert!(matches!(
                block_on_fut(wa.write(&batch_local)).unwrap_err().kind(),
                ParquetErrorKind::InvalidInput(_)
            ));
            assert!(matches!(
                block_on_fut(wa.write_leaves(1, &leaves_local))
                    .unwrap_err()
                    .kind(),
                ParquetErrorKind::InvalidInput(_)
            ));
            block_on_fut(wa.finish()).unwrap();

            let mut ces =
                ParquetWriter::try_new_with(Vec::new(), Arc::clone(schema), dup_opts.clone())
                    .unwrap()
                    .column_encoders()
                    .unwrap();
            assert!(matches!(
                ces[0].write(&leaves_local[0]).unwrap_err().kind(),
                ParquetErrorKind::InvalidInput(_)
            ));
        }
    }
}

/// Verifies empty (0-row) geospatial inputs never lock observed chunk state,
/// row-group splits keep observed state on the trailing partial chunk, and
/// flushing resets observed state for subsequent chunks.
#[test]
fn plain_binary_empty_input_row_group_split_and_encoder_reuse() {
    use par1_format::errors::ParquetErrorKind;

    let plain_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::Binary,
        false,
    )]));
    let geom_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geometry(None),
        false,
    )]));
    let geog_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geography(None, None),
        false,
    )]));

    let pt = wkb_point_2d(true, 1.0, 2.0);
    let empty_col = binary_col(&[]);
    let one_col = binary_col(&[Some(&pt)]);
    let three_col = binary_col(&[Some(&pt), Some(&pt), Some(&pt)]);

    let empty_geog =
        IrBatch::try_new(Arc::clone(&geog_schema), vec![empty_col.clone()], 0).unwrap();
    let empty_geom = IrBatch::try_new(Arc::clone(&geom_schema), vec![empty_col], 0).unwrap();
    let three_geom = IrBatch::try_new(Arc::clone(&geom_schema), vec![three_col], 3).unwrap();
    let one_geog = IrBatch::try_new(Arc::clone(&geog_schema), vec![one_col], 1).unwrap();

    // Sync: empty Geography does not lock the chunk; 3 Geometry rows split (2 + 1) keep
    // Geometry on the trailing 1-row chunk so Geography is rejected; flush resets state.
    let opts = WriteOptions::new().with_max_row_group_rows(Some(2));
    let mut w =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&plain_schema), opts.clone()).unwrap();
    w.write(&empty_geog).unwrap();
    w.write(&three_geom).unwrap();
    // Empty conflicting input against active observed Geometry is still rejected.
    assert!(matches!(
        w.write(&empty_geog).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        w.write(&one_geog).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    w.flush_row_group().unwrap();
    // After flush_row_group(), observed state resets so Geography succeeds in the new chunk.
    w.write(&empty_geom).unwrap();
    w.write(&one_geog).unwrap();
    let meta = w.finish().unwrap();
    assert_eq!(meta.num_rows(), 4);
    assert_eq!(meta.row_groups().len(), 3);

    // Async parity.
    let mut aw =
        AsyncParquetWriter::try_new_with(Vec::new(), Arc::clone(&plain_schema), opts).unwrap();
    block_on_fut(aw.write(&empty_geog)).unwrap();
    block_on_fut(aw.write(&three_geom)).unwrap();
    assert!(matches!(
        block_on_fut(aw.write(&one_geog)).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    block_on_fut(aw.flush_row_group()).unwrap();
    block_on_fut(aw.write(&one_geog)).unwrap();
    let ameta = block_on_fut(aw.finish()).unwrap();
    assert_eq!(ameta.num_rows(), 4);
    assert_eq!(ameta.row_groups().len(), 3);
}

#[test]
fn write_leaf_try_from_input_preserves_input_type_and_defers_crs_validation_to_encoder() {
    use par1_format::errors::ParquetErrorKind;
    use par1_writer::WriteLeaf;
    use par1_writer::levels::Levels;

    let projjson_3857 = r#"{"type":"ProjectedCRS","id":{"authority":"EPSG","code":3857}}"#;
    let reordered_3857 = r#"{"id":{"code":3857,"authority":"EPSG"},"type":"ProjectedCRS"}"#;
    let projjson_4326 = r#"{"type":"GeographicCRS","id":{"authority":"EPSG","code":4326}}"#;

    let writer_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geometry(Some("projjson:local".to_owned())),
        false,
    )]));
    let opts = WriteOptions::new().with_metadata("local", Some(projjson_3857.to_owned()));

    let pt = wkb_point_2d(true, 10.0, 20.0);
    let col = binary_col(&[Some(&pt)]);
    let inline_3857_ty = IrType::geometry(Some(reordered_3857.to_owned()));
    let inline_4326_ty = IrType::geometry(Some(projjson_4326.to_owned()));
    let geog_ty = IrType::geography(None, None);

    // 1. `WriteLeaf::try_from_input` takes only `(input, levels)` and preserves `input.leaf_type()`.
    let leaf_3857 =
        WriteLeaf::try_from_input(IrColumnInput::new(&col, &inline_3857_ty), None).unwrap();
    assert_eq!(leaf_3857.data_type(), &inline_3857_ty);

    let leaf_4326 =
        WriteLeaf::try_from_input(IrColumnInput::new(&col, &inline_4326_ty), None).unwrap();
    assert_eq!(leaf_4326.data_type(), &inline_4326_ty);

    let leaf_geog = WriteLeaf::try_from_input(IrColumnInput::new(&col, &geog_ty), None).unwrap();
    assert_eq!(leaf_geog.data_type(), &geog_ty);

    // 2. Encoder-side CRS resolution accepts the matching reordered inline PROJJSON leaf across
    //    sync `write_leaves`, async `write_leaves`, and standalone `ColumnEncoder::write`, while
    //    rejecting conflicting CRS and Geometry/Geography mismatches.
    let mut sw =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&writer_schema), opts.clone()).unwrap();
    sw.write_leaves(1, std::slice::from_ref(&leaf_3857))
        .unwrap();
    assert!(matches!(
        sw.write_leaves(1, std::slice::from_ref(&leaf_4326))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        sw.write_leaves(1, std::slice::from_ref(&leaf_geog))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let (smeta, _) = sw.finish_into_inner().unwrap();
    assert_eq!(smeta.num_rows(), 1);

    let mut aw =
        AsyncParquetWriter::try_new_with(Vec::new(), Arc::clone(&writer_schema), opts.clone())
            .unwrap();
    block_on_fut(aw.write_leaves(1, std::slice::from_ref(&leaf_3857))).unwrap();
    assert!(matches!(
        block_on_fut(aw.write_leaves(1, std::slice::from_ref(&leaf_4326)))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let (ameta, _) = block_on_fut(aw.finish_into_inner()).unwrap();
    assert_eq!(ameta.num_rows(), 1);

    let mut encs = ParquetWriter::try_new_with(Vec::new(), Arc::clone(&writer_schema), opts)
        .unwrap()
        .column_encoders()
        .unwrap();
    encs[0].write(&leaf_3857).unwrap();
    assert!(matches!(
        encs[0].write(&leaf_4326).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        encs[0].write(&leaf_geog).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let chunk = encs[0].finish_chunk().unwrap();
    assert_eq!(chunk.close_result().unwrap().metadata.num_values(), 1);

    // 3. Structural checks remain enforced in `WriteLeaf::try_from_input`:
    //    - nested types are rejected;
    //    - inconsistent `Levels` are rejected;
    //    - valid compact `Levels` and non-spatial primitive leaves succeed.
    let i64_col =
        IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![42i64]), 0, 1, None).unwrap();
    let i64_leaf =
        WriteLeaf::try_from_input(IrColumnInput::new(&i64_col, &IrType::Int64), None).unwrap();
    assert_eq!(i64_leaf.data_type(), &IrType::Int64);
    assert_eq!(i64_leaf.value_len(), 1);

    let struct_ty = IrType::Struct(vec![IrField::new("a", IrType::Int64, false)].into());
    let struct_col = IrColumn::from_struct(vec![i64_col], 0, 1, None).unwrap();
    assert!(WriteLeaf::try_from_input(IrColumnInput::new(&struct_col, &struct_ty), None).is_err());

    let valid_levels = Arc::new(Levels::try_new(vec![1], None, 1, 0, 1, vec![], 0).unwrap());
    let leveled_leaf = WriteLeaf::try_from_input(
        IrColumnInput::new(&col, &inline_3857_ty),
        Some(valid_levels),
    )
    .unwrap();
    assert!(leveled_leaf.levels().is_some());

    let bad_levels = Arc::new(Levels::try_new(vec![1, 1], None, 1, 0, 2, vec![], 0).unwrap());
    assert!(matches!(
        WriteLeaf::try_from_input(IrColumnInput::new(&col, &inline_3857_ty), Some(bad_levels))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
}
