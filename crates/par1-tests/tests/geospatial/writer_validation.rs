//! Arrow writer geospatial batch, CRS metadata, embedded ARROW:schema, and hint validation tests.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::builder::{BinaryBuilder, ListBuilder};
use arrow_array::types::Int32Type;
use arrow_array::{Array, BinaryArray, Int32Array, Int64Array, RecordBatch, StructArray};
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use par1_arrow::reader::{BoundingBox, OpenOptions, ParquetFile, ScanOptions, col};
use par1_arrow::schema::{
    ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, GEOARROW_WKB_EXTENSION_NAME,
};
use par1_arrow::writer::{ParquetWriter, WriteOptions};
use par1_format::schema::SchemaDescriptor;
use par1_format::types::LogicalType;

use super::helpers::*;

#[test]
fn writer_batch_geospatial_validation_crs_interop_and_invalid_hints() {
    use arrow_array::builder::{Int32Builder, MapBuilder};
    use arrow_array::{ArrayRef, RunArray};
    use par1_arrow::reader::SchemaOptions;
    use par1_format::errors::ParquetErrorKind;
    use par1_format::schema::{GroupType, PrimitiveType};
    use par1_format::types::{PhysicalType, Repetition};

    let pt = wkb_point_2d(true, 1.0, 2.0);
    let line = wkb_linestring_2d(true, &[(-60.0, 45.0), (60.0, 45.0)]);

    // 1. ParquetWriter::write rejects batches whose geoarrow.wkb metadata conflicts with the
    //    writer schema (planar vs spherical, algorithm mismatch, CRS mismatch, nested containers,
    //    REE-hoisted inner values, and malformed metadata), while allowing plain Binary batches,
    //    EPSG:4326 <-> OGC:CRS84, and key-reordered PROJJSON.
    let writer_schema = Arc::new(Schema::new(vec![
        Field::new("g_planar", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("g_geog", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
        Field::new("g_proj", DataType::Binary, false).with_metadata(geo_meta(
            r#"{"crs":{"type":"ProjectedCRS","id":{"authority":"EPSG","code":3857}}}"#,
        )),
    ]));
    let mut w_buf = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut w_buf,
        Arc::clone(&writer_schema),
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();

    // Compatible different-Arc batch: EPSG:4326 on OGC:CRS84, plain Binary on GEOGRAPHY,
    // and key-reordered PROJJSON on g_proj all succeed.
    let compat_schema = Arc::new(Schema::new(vec![
        Field::new("g_planar", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"EPSG:4326"}"#)),
        Field::new("g_geog", DataType::Binary, false),
        Field::new("g_proj", DataType::Binary, false).with_metadata(geo_meta(
            r#"{"crs":{"id":{"code":3857,"authority":"EPSG"},"type":"ProjectedCRS"}}"#,
        )),
    ]));
    let compat_batch = RecordBatch::try_new(
        compat_schema,
        vec![
            Arc::new(BinaryArray::from_iter_values([&pt])),
            Arc::new(BinaryArray::from_iter_values([&line])),
            Arc::new(BinaryArray::from_iter_values([&pt])),
        ],
    )
    .unwrap();
    writer.write(&compat_batch).unwrap();

    // Incompatible top-level batches must all fail with InvalidInput.
    let bad_schemas = [
        // Spherical batch written into planar GEOMETRY column.
        Schema::new(vec![
            Field::new("g_planar", DataType::Binary, false)
                .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
            Field::new("g_geog", DataType::Binary, false),
            Field::new("g_proj", DataType::Binary, false),
        ]),
        // Karney batch written into spherical GEOGRAPHY column.
        Schema::new(vec![
            Field::new("g_planar", DataType::Binary, false),
            Field::new("g_geog", DataType::Binary, false)
                .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"karney"}"#)),
            Field::new("g_proj", DataType::Binary, false),
        ]),
        // EPSG:3857 batch written into OGC:CRS84 column.
        Schema::new(vec![
            Field::new("g_planar", DataType::Binary, false)
                .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
            Field::new("g_geog", DataType::Binary, false),
            Field::new("g_proj", DataType::Binary, false),
        ]),
        // Unset CRS `{}` (`srid:0`) batch written into explicit PROJJSON 3857 column.
        Schema::new(vec![
            Field::new("g_planar", DataType::Binary, false),
            Field::new("g_geog", DataType::Binary, false),
            Field::new("g_proj", DataType::Binary, false).with_metadata(geo_meta("{}")),
        ]),
        // Malformed geoarrow.wkb metadata in batch.
        Schema::new(vec![
            Field::new("g_planar", DataType::Binary, false)
                .with_metadata(geo_meta(r#"{"edges":"bogus"}"#)),
            Field::new("g_geog", DataType::Binary, false),
            Field::new("g_proj", DataType::Binary, false),
        ]),
    ];
    for bad_schema in bad_schemas {
        let bad_batch = RecordBatch::try_new(
            Arc::new(bad_schema),
            vec![
                Arc::new(BinaryArray::from_iter_values([&pt])),
                Arc::new(BinaryArray::from_iter_values([&line])),
                Arc::new(BinaryArray::from_iter_values([&pt])),
            ],
        )
        .unwrap();
        let err = writer.write(&bad_batch).unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput for incompatible batch geospatial metadata, got {err}"
        );
    }
    writer.finish().unwrap();

    // Nested Struct / List / Map and REE-hoisted inner value mismatches are also rejected.
    let nested_exp_struct = Fields::from(vec![
        Field::new("g", DataType::Binary, false).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    ]);
    let nested_exp_list_item = Arc::new(
        Field::new("item", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    );
    let mut nested_mb_exp = MapBuilder::new(None, Int32Builder::new(), BinaryBuilder::new())
        .with_values_field(
            Field::new("values", DataType::Binary, false)
                .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
        );
    nested_mb_exp.keys().append_value(1);
    nested_mb_exp.values().append_value(&pt);
    nested_mb_exp.append(true).unwrap();
    let nested_map_exp = nested_mb_exp.finish();

    let nested_exp_schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::Struct(nested_exp_struct), false),
        Field::new("l", DataType::List(nested_exp_list_item), false),
        Field::new("m", nested_map_exp.data_type().clone(), false),
        Field::new("r", DataType::Binary, false).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    ]));
    let mut nested_buf = Vec::new();
    let mut nested_w = ParquetWriter::try_new_with(
        &mut nested_buf,
        Arc::clone(&nested_exp_schema),
        WriteOptions::new(),
    )
    .unwrap();

    // Build a batch where the REE column carries spherical geoarrow.wkb on its inner values field.
    let ree_vals_field = Arc::new(
        Field::new("values", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
    );
    let ree_ends_field = Arc::new(Field::new("run_ends", DataType::Int32, false));
    let ree_dt = DataType::RunEndEncoded(Arc::clone(&ree_ends_field), Arc::clone(&ree_vals_field));
    let ree_arr = RunArray::<Int32Type>::from(
        arrow_data::ArrayData::builder(ree_dt.clone())
            .len(1)
            .add_child_data(Int32Array::from(vec![1]).into_data())
            .add_child_data(BinaryArray::from_iter_values([&pt]).into_data())
            .build()
            .unwrap(),
    );
    let nested_bad_struct_fields = Fields::from(vec![
        Field::new("g", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
    ]);
    let mut lb_ok = ListBuilder::new(BinaryBuilder::new()).with_field(Arc::new(
        Field::new("item", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    ));
    lb_ok.values().append_value(&pt);
    lb_ok.append(true);
    let list_ok = lb_ok.finish();
    let mut mb_bad = MapBuilder::new(None, Int32Builder::new(), BinaryBuilder::new())
        .with_values_field(
            Field::new("values", DataType::Binary, false)
                .with_metadata(geo_meta(r#"{"crs":"EPSG:4326"}"#)),
        );
    mb_bad.keys().append_value(1);
    mb_bad.values().append_value(&pt);
    mb_bad.append(true).unwrap();
    let map_bad = mb_bad.finish();

    let bad_nested_cases = [
        // Struct child mismatch (planar vs spherical).
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(
                    "s",
                    DataType::Struct(nested_bad_struct_fields.clone()),
                    false,
                ),
                Field::new("l", list_ok.data_type().clone(), false),
                Field::new("m", nested_map_exp.data_type().clone(), false),
                Field::new("r", DataType::Binary, false),
            ])),
            vec![
                Arc::new(StructArray::new(
                    nested_bad_struct_fields,
                    vec![Arc::new(BinaryArray::from_iter_values([&pt])) as ArrayRef],
                    None,
                )),
                Arc::new(list_ok.clone()),
                Arc::new(nested_map_exp.clone()),
                Arc::new(BinaryArray::from_iter_values([&pt])),
            ],
        )
        .unwrap(),
        // Map value CRS mismatch (EPSG:3857 vs EPSG:4326).
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(
                    "s",
                    DataType::Struct(Fields::from(vec![Field::new("g", DataType::Binary, false)])),
                    false,
                ),
                Field::new("l", list_ok.data_type().clone(), false),
                Field::new("m", map_bad.data_type().clone(), false),
                Field::new("r", DataType::Binary, false),
            ])),
            vec![
                Arc::new(StructArray::new(
                    Fields::from(vec![Field::new("g", DataType::Binary, false)]),
                    vec![Arc::new(BinaryArray::from_iter_values([&pt])) as ArrayRef],
                    None,
                )),
                Arc::new(list_ok.clone()),
                Arc::new(map_bad),
                Arc::new(BinaryArray::from_iter_values([&pt])),
            ],
        )
        .unwrap(),
        // REE inner values mismatch (planar vs spherical).
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(
                    "s",
                    DataType::Struct(Fields::from(vec![Field::new("g", DataType::Binary, false)])),
                    false,
                ),
                Field::new("l", list_ok.data_type().clone(), false),
                Field::new("m", nested_map_exp.data_type().clone(), false),
                Field::new(
                    "r",
                    DataType::RunEndEncoded(ree_ends_field, ree_vals_field),
                    false,
                ),
            ])),
            vec![
                Arc::new(StructArray::new(
                    Fields::from(vec![Field::new("g", DataType::Binary, false)]),
                    vec![Arc::new(BinaryArray::from_iter_values([&pt])) as ArrayRef],
                    None,
                )),
                Arc::new(list_ok),
                Arc::new(nested_map_exp),
                Arc::new(ree_arr),
            ],
        )
        .unwrap(),
    ];
    for bad in bad_nested_cases {
        let err = nested_w.write(&bad).unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput on nested/REE geospatial mismatch, got {err}"
        );
    }

    // 2. Arrow interop: Parquet file with omitted CRS (`None`, as emitted by arrow-rs/Arrow C++
    //    for EPSG:4326) accepts EPSG:4326 in both embedded ARROW:schema and with_requested_schema,
    //    and PROJJSON CRS matches regardless of object key order.
    let pq_interop = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
            .with_fields(vec![
                PrimitiveType::builder("g_geom", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::OPTIONAL)
                    .with_logical_type(LogicalType::geometry(None))
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g_geog", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::OPTIONAL)
                    .with_logical_type(LogicalType::geography(None, None))
                    .build()
                    .unwrap()
                    .into(),
                PrimitiveType::builder("g_proj", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::OPTIONAL)
                    .with_logical_type(LogicalType::geometry(Some(
                        r#"{"type":"ProjectedCRS","id":{"authority":"EPSG","code":3857}}"#
                            .to_owned(),
                    )))
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let arrow_4326 = Arc::new(Schema::new(vec![
        Field::new("g_geom", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"EPSG:4326"}"#)),
        Field::new("g_geog", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"EPSG:4326","edges":"spherical"}"#)),
        Field::new("g_proj", DataType::Binary, true).with_metadata(geo_meta(
            r#"{"crs":{"id":{"code":3857,"authority":"EPSG"},"type":"ProjectedCRS"}}"#,
        )),
    ]));
    let batch_4326 = RecordBatch::try_new(
        Arc::clone(&arrow_4326),
        vec![
            Arc::new(BinaryArray::from_iter_values([&pt])),
            Arc::new(BinaryArray::from_iter_values([&pt])),
            Arc::new(BinaryArray::from_iter_values([&pt])),
        ],
    )
    .unwrap();
    let mut interop_buf = Vec::new();
    let mut interop_w = ParquetWriter::try_new_with(
        &mut interop_buf,
        Arc::clone(&arrow_4326),
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(pq_interop),
    )
    .unwrap();
    interop_w.write(&batch_4326).unwrap();
    interop_w.finish().unwrap();
    let interop_bytes = Bytes::from(interop_buf);

    // Embedded ARROW:schema preserves EPSG:4326 & key-reordered PROJJSON verbatim.
    let f_emb = ParquetFile::open(&interop_bytes, OpenOptions::default()).unwrap();
    assert_eq!(
        f_emb
            .arrow_schema()
            .field(0)
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(r#"{"crs":"EPSG:4326"}"#)
    );
    assert_eq!(
        f_emb
            .arrow_schema()
            .field(1)
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(r#"{"crs":"EPSG:4326","edges":"spherical"}"#)
    );
    assert_eq!(
        f_emb
            .arrow_schema()
            .field(2)
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(r#"{"crs":{"id":{"code":3857,"authority":"EPSG"},"type":"ProjectedCRS"}}"#)
    );

    // Without embedded schema (pure Parquet), with_requested_schema accepts EPSG:4326 &
    // key-reordered PROJJSON.
    let f_no_emb = ParquetFile::open(
        &interop_bytes,
        OpenOptions::new().with_schema(SchemaOptions::new().with_use_embedded_arrow_schema(false)),
    )
    .unwrap();
    let f_req = f_no_emb.with_requested_schema(arrow_4326).unwrap();
    assert_eq!(
        f_req
            .arrow_schema()
            .field(0)
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(r#"{"crs":"EPSG:4326"}"#)
    );

    // 3. Explicit schema hint with invalid geoarrow.wkb (`edges: "bogus"`) strips both Arrow
    //    extension metadata and IR geospatial consistently so re-writing succeeds cleanly.
    let plain_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("b", DataType::Binary, true),
    ]));
    let plain_batch = RecordBatch::try_new(
        Arc::clone(&plain_schema),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(BinaryArray::from_iter_values([&pt])),
        ],
    )
    .unwrap();
    let mut plain_buf = Vec::new();
    let mut plain_w = ParquetWriter::try_new_with(
        &mut plain_buf,
        plain_schema,
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    plain_w.write(&plain_batch).unwrap();
    plain_w.finish().unwrap();
    let plain_bytes = Bytes::from(plain_buf);

    let f_plain = ParquetFile::open(&plain_bytes, OpenOptions::default()).unwrap();
    let bad_hint = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("b", DataType::Binary, true).with_metadata(geo_meta(r#"{"edges":"bogus"}"#)),
    ]));
    let f_hinted = f_plain.with_schema_hint(bad_hint).unwrap();
    for idx in [0, 1] {
        assert!(
            !f_hinted
                .arrow_schema()
                .field(idx)
                .metadata()
                .contains_key(ARROW_EXTENSION_NAME_KEY),
            "field {idx} must strip invalid/non-binary geoarrow.wkb extension name"
        );
        assert!(
            !f_hinted
                .arrow_schema()
                .field(idx)
                .metadata()
                .contains_key(ARROW_EXTENSION_METADATA_KEY),
            "field {idx} must strip invalid/non-binary geoarrow.wkb extension metadata"
        );
    }
    // Re-writing with the inferred schema succeeds because broken geoarrow.wkb was stripped.
    let mut rewrite_buf = Vec::new();
    let mut rewriter =
        ParquetWriter::try_new(&mut rewrite_buf, Arc::clone(f_hinted.arrow_schema())).unwrap();
    let read_back: Vec<RecordBatch> = f_hinted
        .scan(ScanOptions::new())
        .unwrap()
        .into_reader(plain_bytes)
        .collect::<Result<_, _>>()
        .unwrap();
    for b in &read_back {
        rewriter.write(b).unwrap();
    }
    rewriter.finish().unwrap();

    // 4. Arrow column-parallel (LeafColumn::compute -> ColumnEncoder::write), explicit
    //    with_parquet_schema(GEOMETRY) over plain Binary Arrow schema, and projjson:<key>
    //    KV resolution (WriteOptions + append_metadata) on sync & async Arrow writers.
    use par1_arrow::writer::{AsyncParquetWriter, LeafColumn};
    use par1_writer::io::{AsyncWriteSink, WriteFuture};
    use std::future::{Future, ready};
    use std::task::{Context, Poll, Waker};

    struct VecSink(Vec<u8>);
    impl AsyncWriteSink for VecSink {
        fn write(&mut self, buf: Bytes) -> WriteFuture<'_> {
            self.0.extend_from_slice(&buf);
            Box::pin(ready(Ok(())))
        }
        fn flush(&mut self) -> WriteFuture<'_> {
            Box::pin(ready(Ok(())))
        }
        fn complete(&mut self) -> WriteFuture<'_> {
            Box::pin(ready(Ok(())))
        }
    }
    fn block_on<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("unexpected Pending on VecSink"),
        }
    }

    let projjson_3857 = r#"{"type":"ProjectedCRS","name":"WGS 84 / Pseudo-Mercator","id":{"authority":"EPSG","code":3857}}"#;
    let projjson_3857_reordered = r#"{"id":{"code":3857,"authority":"EPSG"},"name":"WGS 84 / Pseudo-Mercator","type":"ProjectedCRS"}"#;

    // 4a. Plain Binary Arrow schema + explicit with_parquet_schema(GEOMETRY) rejects spherical
    //     batches/leaves, while conflicting Arrow GEOGRAPHY + with_parquet_schema(GEOMETRY) is
    //     rejected at try_new_with regardless of Arc sharing.
    let plain_bin_schema = Arc::new(Schema::new(vec![Field::new("g", DataType::Binary, false)]));
    let pq_geom_only = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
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
    let sph_field = Field::new("g", DataType::Binary, false)
        .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#));
    let sph_schema = Arc::new(Schema::new(vec![sph_field.clone()]));
    let mut conflict_arrow_buf = Vec::new();
    assert!(matches!(
        ParquetWriter::try_new_with(
            &mut conflict_arrow_buf,
            Arc::clone(&sph_schema),
            WriteOptions::new()
                .with_embed_arrow_schema(false)
                .with_parquet_schema(pq_geom_only.clone()),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(conflict_arrow_buf.is_empty());
    assert!(matches!(
        AsyncParquetWriter::try_new_with(
            VecSink(Vec::new()),
            Arc::clone(&sph_schema),
            WriteOptions::new()
                .with_embed_arrow_schema(false)
                .with_parquet_schema(pq_geom_only.clone()),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    let mut ov_buf = Vec::new();
    let mut ov_w = ParquetWriter::try_new_with(
        &mut ov_buf,
        Arc::clone(&plain_bin_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_parquet_schema(pq_geom_only),
    )
    .unwrap();
    let plain_bin_batch = RecordBatch::try_new(
        Arc::clone(&plain_bin_schema),
        vec![Arc::new(BinaryArray::from_iter_values([&pt]))],
    )
    .unwrap();
    ov_w.write(&plain_bin_batch).unwrap();

    let sph_batch = RecordBatch::try_new(
        sph_schema,
        vec![Arc::new(BinaryArray::from_iter_values([&line]))],
    )
    .unwrap();
    assert!(matches!(
        ov_w.write(&sph_batch).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    // Parallel path (LeafColumn::compute -> ColumnEncoder::write) also rejects spherical input!
    let mut ov_encoders = ov_w.column_encoders().unwrap();
    let sph_arr: ArrayRef = Arc::new(BinaryArray::from_iter_values([&line]));
    let sph_leaves = LeafColumn::compute(&sph_field, &sph_arr).unwrap();
    assert!(matches!(
        ov_encoders[0].write(&sph_leaves[0]).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    ov_w.finish().unwrap();

    // 4b. Writer with projjson:local + frozen WriteOptions::with_metadata accepts key-reordered
    //     PROJJSON batches (sync, async, and parallel LeafColumn), rejects mismatched CRS,
    //     forbids mid-stream append_metadata CRS mutation, and blocks cross-writer chunk splicing.
    let projjson_4326 =
        r#"{"type":"GeographicCRS","name":"WGS 84","id":{"authority":"EPSG","code":4326}}"#;
    let kv_writer_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"projjson:local"}"#)),
    ]));
    let reordered_field = Field::new("g", DataType::Binary, false)
        .with_metadata(geo_meta(&format!(r#"{{"crs":{projjson_3857_reordered}}}"#)));
    let reordered_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![reordered_field.clone()])),
        vec![Arc::new(BinaryArray::from_iter_values([&pt]))],
    )
    .unwrap();
    let batch_4326_kv = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("g", DataType::Binary, false)
                .with_metadata(geo_meta(&format!(r#"{{"crs":{projjson_4326}}}"#))),
        ])),
        vec![Arc::new(BinaryArray::from_iter_values([&pt]))],
    )
    .unwrap();
    let wrong_crs_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("g", DataType::Binary, false)
                .with_metadata(geo_meta(r#"{"crs":"EPSG:4267"}"#)),
        ])),
        vec![Arc::new(BinaryArray::from_iter_values([&pt]))],
    )
    .unwrap();

    let mut kv_buf = Vec::new();
    let mut kv_w = ParquetWriter::try_new_with(
        &mut kv_buf,
        Arc::clone(&kv_writer_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_metadata("local", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    kv_w.write(&reordered_batch).unwrap();
    assert!(matches!(
        kv_w.write(&wrong_crs_batch).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    kv_w.flush_row_group().unwrap();
    let mut kv_encoders = kv_w.column_encoders().unwrap();
    let pt_arr: ArrayRef = Arc::new(BinaryArray::from_iter_values([&pt]));
    let ok_leaves = LeafColumn::compute(&reordered_field, &pt_arr).unwrap();
    kv_encoders[0].write(&ok_leaves[0]).unwrap();
    let mut chunks = vec![kv_encoders[0].finish_chunk().unwrap()];

    // Cross-writer chunk from kv_w (local = 3857) is rejected by an Arrow writer with local = 4326.
    let mut other_crs_w = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&kv_writer_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_metadata("local", Some(projjson_4326.to_owned())),
    )
    .unwrap();
    assert!(matches!(
        other_crs_w.write_row_group(&mut chunks).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    other_crs_w.finish().unwrap();

    // Unconsumed chunk still appends cleanly to its own compatible writer.
    kv_w.write_row_group(&mut chunks).unwrap();
    kv_w.finish().unwrap();

    // AsyncParquetWriter with frozen WriteOptions::with_metadata("local", ...) resolves
    // projjson:local, rejects spherical batches, and blocks mid-stream append_metadata("local", ...).
    let mut async_w = AsyncParquetWriter::try_new_with(
        VecSink(Vec::new()),
        Arc::clone(&kv_writer_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_metadata("local", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    block_on(async_w.write(&reordered_batch)).unwrap();
    assert!(matches!(
        block_on(async_w.write(&sph_batch)).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    async_w.append_metadata("local", Some(projjson_4326.to_owned()));
    assert!(matches!(
        block_on(async_w.write(&batch_4326_kv)).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        block_on(async_w.finish()).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    // 4c. Embedded Arrow-only geospatial schema (plain BYTE_ARRAY Parquet schema +
    //     ARROW:schema geoarrow.wkb metadata) enforces cross-writer chunk compatibility,
    //     projjson:<key> immutability, multi-column write_row_group recoverability, and
    //     eager rejection of unknown edge interpolation algorithms.
    let plain_pq_single = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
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
    let emb_sph_schema = Arc::new(Schema::new(vec![sph_field.clone()]));
    let emb_planar_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Binary, false).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    ]));
    let writer_sph = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&emb_sph_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(plain_pq_single.clone()),
    )
    .unwrap();
    let mut writer_planar = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&emb_planar_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(plain_pq_single.clone()),
    )
    .unwrap();
    let mut enc_sph = writer_sph.column_encoders().unwrap();
    let line_arr: ArrayRef = Arc::new(BinaryArray::from_iter_values([&line]));
    let sph_leaf = LeafColumn::compute(&sph_field, &line_arr).unwrap();
    enc_sph[0].write(&sph_leaf[0]).unwrap();
    let mut sph_chunks = vec![enc_sph[0].finish_chunk().unwrap()];
    assert!(matches!(
        writer_planar
            .write_row_group(&mut sph_chunks)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(sph_chunks[0].close_result().is_some());
    writer_planar.finish().unwrap();

    // Embedded Arrow-only projjson:local rejects duplicate initial keys & mid-stream mutation.
    assert!(matches!(
        ParquetWriter::try_new_with(
            Vec::new(),
            Arc::clone(&kv_writer_schema),
            WriteOptions::new()
                .with_embed_arrow_schema(true)
                .with_parquet_schema(plain_pq_single.clone())
                .with_metadata("local", Some(projjson_3857.to_owned()))
                .with_metadata("local", Some(projjson_4326.to_owned())),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let mut emb_kv_w = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&kv_writer_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(plain_pq_single),
    )
    .unwrap();
    emb_kv_w.append_metadata("local", Some(projjson_4326.to_owned()));
    assert!(matches!(
        emb_kv_w.finish().unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    // Multi-column Arrow write_row_group failure on column 2 leaves both chunks unconsumed
    // and keeps sync and async Arrow writers open.
    let two_col_arrow = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"projjson:local"}"#)),
    ]));
    let src_two = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&two_col_arrow),
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_metadata("local", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    let mut dst_two_sync = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&two_col_arrow),
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_metadata("local", Some(projjson_4326.to_owned())),
    )
    .unwrap();
    let mut dst_two_async = AsyncParquetWriter::try_new_with(
        VecSink(Vec::new()),
        Arc::clone(&two_col_arrow),
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_metadata("local", Some(projjson_4326.to_owned())),
    )
    .unwrap();
    let mut src_two_enc = src_two.column_encoders().unwrap();
    let id_arr: ArrayRef = Arc::new(Int64Array::from(vec![1]));
    let id_leaves = LeafColumn::compute(two_col_arrow.field(0), &id_arr).unwrap();
    let g_leaves = LeafColumn::compute(two_col_arrow.field(1), &pt_arr).unwrap();
    src_two_enc[0].write(&id_leaves[0]).unwrap();
    src_two_enc[1].write(&g_leaves[0]).unwrap();
    let mut two_chunks = vec![
        src_two_enc[0].finish_chunk().unwrap(),
        src_two_enc[1].finish_chunk().unwrap(),
    ];
    assert!(matches!(
        dst_two_sync
            .write_row_group(&mut two_chunks)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(two_chunks[0].close_result().is_some());
    assert!(two_chunks[1].close_result().is_some());
    assert!(matches!(
        block_on(dst_two_async.write_row_group(&mut two_chunks))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(two_chunks[0].close_result().is_some());
    assert!(two_chunks[1].close_result().is_some());
    dst_two_sync.finish().unwrap();
    block_on(dst_two_async.finish()).unwrap();

    // Unknown EdgeInterpolationAlgorithm::_Unknown(99) rejected eagerly on Arrow writers.
    let pq_unknown = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
            .with_fields(vec![
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(LogicalType::geography(
                        None,
                        Some(par1_format::types::EdgeInterpolationAlgorithm::_Unknown(99)),
                    ))
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let mut unknown_arrow_buf = Vec::new();
    assert!(matches!(
        ParquetWriter::try_new_with(
            &mut unknown_arrow_buf,
            Arc::clone(&plain_bin_schema),
            WriteOptions::new()
                .with_embed_arrow_schema(false)
                .with_parquet_schema(pq_unknown.clone()),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(unknown_arrow_buf.is_empty());
    assert!(matches!(
        AsyncParquetWriter::try_new_with(
            VecSink(Vec::new()),
            Arc::clone(&plain_bin_schema),
            WriteOptions::new()
                .with_embed_arrow_schema(false)
                .with_parquet_schema(pq_unknown),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    // 4d. Routing a GeoArrow spherical LeafColumn through a plain Binary ColumnEncoder
    //     preserves observed geospatial metadata on the chunk so an embedded planar
    //     Arrow writer rejects it, and append_metadata("ARROW:schema", ...) cannot
    //     overwrite an Arrow schema embedded by the writer (sync or async).
    let plain_pq_end = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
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
    let plain_arrow_w = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&plain_bin_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_parquet_schema(plain_pq_end.clone()),
    )
    .unwrap();
    let mut plain_arrow_enc = plain_arrow_w.column_encoders().unwrap();
    plain_arrow_enc[0].write(&sph_leaf[0]).unwrap();
    let mut laundered_chunks = vec![plain_arrow_enc[0].finish_chunk().unwrap()];

    let mut emb_planar_dst = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&emb_planar_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(plain_pq_end.clone()),
    )
    .unwrap();
    assert!(matches!(
        emb_planar_dst
            .write_row_group(&mut laundered_chunks)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(laundered_chunks[0].close_result().is_some());
    emb_planar_dst.finish().unwrap();

    let mut emb_sph_dst = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&emb_sph_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(plain_pq_end.clone()),
    )
    .unwrap();
    emb_sph_dst.write_row_group(&mut laundered_chunks).unwrap();
    let (_, sph_bytes) = emb_sph_dst.finish_into_inner().unwrap();
    let sph_file =
        ParquetFile::open(&Bytes::from(sph_bytes.clone()), OpenOptions::default()).unwrap();
    let apex_q = BoundingBox::new(-10.0, 10.0, 55.0, 65.0);
    let apex_rows: usize = sph_file
        .scan(ScanOptions::new().with_filter(col("g").bbox_intersects(apex_q)))
        .unwrap()
        .into_reader(Bytes::from(sph_bytes))
        .map(|b| b.unwrap().num_rows())
        .sum();
    assert_eq!(apex_rows, 1);

    // Protecting embedded ARROW:schema against append_metadata overwrite (sync & async).
    let mut encoded_planar_kv = None;
    par1_arrow::schema::embed_arrow_schema(&emb_planar_schema, &mut encoded_planar_kv);
    let planar_b64 = encoded_planar_kv
        .unwrap()
        .into_iter()
        .find(|kv| kv.key() == par1_arrow::schema::ARROW_SCHEMA_META_KEY)
        .unwrap()
        .value()
        .unwrap()
        .to_owned();

    let mut emb_mut_sync = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&emb_sph_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(plain_pq_end.clone()),
    )
    .unwrap();
    emb_mut_sync.write(&sph_batch).unwrap();
    emb_mut_sync.append_metadata(
        par1_arrow::schema::ARROW_SCHEMA_META_KEY,
        Some(planar_b64.clone()),
    );
    assert!(matches!(
        emb_mut_sync.finish().unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    let mut emb_mut_sync_inner = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&emb_sph_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(plain_pq_end.clone()),
    )
    .unwrap();
    emb_mut_sync_inner.write(&sph_batch).unwrap();
    emb_mut_sync_inner.append_metadata(
        par1_arrow::schema::ARROW_SCHEMA_META_KEY,
        Some(planar_b64.clone()),
    );
    assert!(matches!(
        emb_mut_sync_inner.finish_into_inner().unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    struct AbortTrackingSink {
        bytes: Vec<u8>,
        aborted: bool,
    }
    impl AsyncWriteSink for AbortTrackingSink {
        fn write(&mut self, buf: Bytes) -> WriteFuture<'_> {
            self.bytes.extend_from_slice(&buf);
            Box::pin(ready(Ok(())))
        }
        fn flush(&mut self) -> WriteFuture<'_> {
            Box::pin(ready(Ok(())))
        }
        fn complete(&mut self) -> WriteFuture<'_> {
            Box::pin(ready(Ok(())))
        }
        fn abort(&mut self) -> WriteFuture<'_> {
            self.aborted = true;
            Box::pin(ready(Ok(())))
        }
    }
    let mut async_sink = AbortTrackingSink {
        bytes: Vec::new(),
        aborted: false,
    };
    {
        let mut emb_mut_async = AsyncParquetWriter::try_new_with(
            &mut async_sink,
            Arc::clone(&emb_sph_schema),
            WriteOptions::new()
                .with_embed_arrow_schema(true)
                .with_parquet_schema(plain_pq_end.clone()),
        )
        .unwrap();
        block_on(emb_mut_async.write(&sph_batch)).unwrap();
        emb_mut_async.append_metadata(
            par1_arrow::schema::ARROW_SCHEMA_META_KEY,
            Some(planar_b64.clone()),
        );
        assert!(matches!(
            block_on(emb_mut_async.finish()).unwrap_err().kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
    }
    assert!(async_sink.aborted);

    // When embed_arrow_schema is explicitly disabled, caller-supplied ARROW:schema remains allowed.
    let mut manual_arrow_w = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&plain_bin_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_parquet_schema(plain_pq_end.clone()),
    )
    .unwrap();
    manual_arrow_w.write(&plain_bin_batch).unwrap();
    manual_arrow_w.append_metadata(
        par1_arrow::schema::ARROW_SCHEMA_META_KEY,
        Some(planar_b64.clone()),
    );
    manual_arrow_w.finish().unwrap();

    // Duplicate pre-existing ARROW:schema entries in WriteOptions are all stripped when
    // embed_arrow_schema(true) embeds the authoritative schema so only one entry exists.
    let mut dedup_w = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&emb_sph_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(plain_pq_end)
            .with_metadata(
                par1_arrow::schema::ARROW_SCHEMA_META_KEY,
                Some(planar_b64.clone()),
            )
            .with_metadata(par1_arrow::schema::ARROW_SCHEMA_META_KEY, Some(planar_b64)),
    )
    .unwrap();
    dedup_w.write(&sph_batch).unwrap();
    let (dedup_meta, dedup_bytes) = dedup_w.finish_into_inner().unwrap();
    let arrow_schema_entries: Vec<_> = dedup_meta
        .footer()
        .properties()
        .key_value_metadata()
        .unwrap()
        .iter()
        .filter(|kv| kv.key() == par1_arrow::schema::ARROW_SCHEMA_META_KEY)
        .collect();
    assert_eq!(
        arrow_schema_entries.len(),
        1,
        "footer must contain exactly one authoritative ARROW:schema entry"
    );
    let dedup_file =
        ParquetFile::open(&Bytes::from(dedup_bytes.clone()), OpenOptions::default()).unwrap();
    let dedup_rows: usize = dedup_file
        .scan(ScanOptions::new().with_filter(col("g").bbox_intersects(apex_q)))
        .unwrap()
        .into_reader(Bytes::from(dedup_bytes))
        .map(|b| b.unwrap().num_rows())
        .sum();
    assert_eq!(dedup_rows, 1);

    // Explicit Parquet schema overrides via Arrow writer must enforce geospatial storage
    // compatibility:
    // - Arrow Binary + geoarrow.wkb targeting Parquet STRING is rejected eagerly.
    // - Arrow Utf8 targeting Parquet GEOMETRY is rejected eagerly.
    // - Plain Arrow Binary encoder targeting Parquet STRING rejects geoarrow.wkb LeafColumn.
    let pq_string = SchemaDescriptor::new(
        GroupType::builder("root")
            .with_fields(vec![
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(LogicalType::String)
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let pq_geom_override = SchemaDescriptor::new(
        GroupType::builder("root")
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
    assert!(matches!(
        ParquetWriter::try_new_with(
            Vec::new(),
            Arc::clone(&emb_sph_schema),
            WriteOptions::new().with_parquet_schema(pq_string.clone()),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let arrow_utf8_schema = Arc::new(Schema::new(vec![Field::new("g", DataType::Utf8, false)]));
    assert!(matches!(
        ParquetWriter::try_new_with(
            Vec::new(),
            arrow_utf8_schema,
            WriteOptions::new().with_parquet_schema(pq_geom_override),
        )
        .unwrap_err()
        .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let mut plain_str_writer = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&plain_bin_schema),
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_parquet_schema(pq_string),
    )
    .unwrap();
    assert!(matches!(
        plain_str_writer.write(&sph_batch).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let mut plain_str_encs = plain_str_writer.column_encoders().unwrap();
    let sph_leaf_cols = LeafColumn::compute(emb_sph_schema.field(0), sph_batch.column(0)).unwrap();
    assert!(matches!(
        plain_str_encs[0]
            .write(&sph_leaf_cols[0])
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    plain_str_writer.finish().unwrap();

    // Non-geospatial Arrow writers must reject batches whose non-binary or nested fields
    // carry `geoarrow.wkb` metadata, regardless of whether any other geospatial column exists.
    let plain_i32_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let bad_i32_geo_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([
            (
                ARROW_EXTENSION_NAME_KEY.to_owned(),
                GEOARROW_WKB_EXTENSION_NAME.to_owned(),
            ),
            (ARROW_EXTENSION_METADATA_KEY.to_owned(), "{}".to_owned()),
        ])),
    ]));
    let bad_i32_geo_batch = RecordBatch::try_new(
        bad_i32_geo_schema,
        vec![Arc::new(Int32Array::from(vec![1])) as ArrayRef],
    )
    .unwrap();
    let mut plain_i32_w =
        ParquetWriter::try_new(Vec::new(), Arc::clone(&plain_i32_schema)).unwrap();
    assert!(matches!(
        plain_i32_w.write(&bad_i32_geo_batch).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    plain_i32_w.finish().unwrap();

    let mut plain_i32_aw = AsyncParquetWriter::try_new(Vec::new(), plain_i32_schema).unwrap();
    assert!(matches!(
        block_on(plain_i32_aw.write(&bad_i32_geo_batch))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    block_on(plain_i32_aw.finish()).unwrap();

    // Nested Arrow Struct carrying `geoarrow.wkb` on the Struct container itself is rejected.
    let child_fields: arrow_schema::Fields = vec![Field::new("id", DataType::Int32, false)].into();
    let plain_struct_arrow = Arc::new(Schema::new(vec![Field::new(
        "s",
        DataType::Struct(child_fields.clone()),
        false,
    )]));
    let bad_struct_arrow = Arc::new(Schema::new(vec![
        Field::new("s", DataType::Struct(child_fields.clone()), false).with_metadata(
            HashMap::from([
                (
                    ARROW_EXTENSION_NAME_KEY.to_owned(),
                    GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                ),
                (ARROW_EXTENSION_METADATA_KEY.to_owned(), "{}".to_owned()),
            ]),
        ),
    ]));
    let bad_struct_batch = RecordBatch::try_new(
        bad_struct_arrow,
        vec![Arc::new(StructArray::new(
            child_fields,
            vec![Arc::new(Int32Array::from(vec![1])) as ArrayRef],
            None,
        )) as ArrayRef],
    )
    .unwrap();
    let mut plain_struct_aw = ParquetWriter::try_new(Vec::new(), plain_struct_arrow).unwrap();
    assert!(matches!(
        plain_struct_aw.write(&bad_struct_batch).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    plain_struct_aw.finish().unwrap();

    // Plain Arrow Binary writer rejects a batch carrying malformed `geoarrow.wkb` metadata.
    let bad_meta_geo_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Binary, false).with_metadata(HashMap::from([
            (
                ARROW_EXTENSION_NAME_KEY.to_owned(),
                GEOARROW_WKB_EXTENSION_NAME.to_owned(),
            ),
            (
                ARROW_EXTENSION_METADATA_KEY.to_owned(),
                r#"{"edges":"bogus"}"#.to_owned(),
            ),
        ])),
    ]));
    let bad_meta_geo_batch = RecordBatch::try_new(
        bad_meta_geo_schema,
        vec![Arc::new(BinaryArray::from_iter_values([&wkb_point_2d(
            true, 0.0, 0.0,
        )])) as ArrayRef],
    )
    .unwrap();
    let mut plain_bin_w = ParquetWriter::try_new(Vec::new(), plain_bin_schema).unwrap();
    assert!(matches!(
        plain_bin_w.write(&bad_meta_geo_batch).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    plain_bin_w.finish().unwrap();
}
