//! Arrow writer geospatial input preservation matrix, nested Dict+REE, and ArrayInput tests.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::types::Int32Type;
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, DictionaryArray, Int32Array, LargeBinaryArray,
    RecordBatch, StructArray,
};
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use par1_arrow::reader::{OpenOptions, ParquetFile, ScanOptions};
use par1_arrow::writer::ParquetWriter;
use par1_format::metadata::{MetadataOptions, decode_footer};
use par1_format::types::LogicalType;

use super::helpers::*;

/// Verifies Arrow input type preservation through `write()` (sync and async),
/// `LeafColumn::compute()`, and nested `Struct`/`List`/`Map`, plus consistent
/// rejection of invalid `geoarrow.wkb` annotations regardless of sibling
/// spatial columns.
#[test]
fn arrow_geospatial_input_preservation_matrix_sync_async_and_invalid_extensions() {
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use arrow_array::{
        ArrayRef, BinaryViewArray, Int32Array, LargeBinaryArray, ListArray, MapArray, RunArray,
        StringArray, StructArray,
    };
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::Fields;
    use par1_arrow::writer::{AsyncParquetWriter, LeafColumn};
    use par1_format::errors::ParquetErrorKind;
    use par1_format::types::{EdgeInterpolationAlgorithm, LogicalType};

    fn block_on<F: Future>(fut: F) -> F::Output {
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut fut = pin!(fut);
        loop {
            match fut.as_mut().poll(&mut cx) {
                Poll::Ready(out) => return out,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    let pt1 = wkb_point_2d(true, 1.0, 2.0);
    let pt2 = wkb_point_2d(true, 3.0, 4.0);

    // 1. Plain Arrow Binary writer preserves input geospatial types on write() (sync & async)
    //    and rejects Geometry -> Geography within the same chunk while preserving row 1.
    let plain_bin_schema = Arc::new(Schema::new(vec![Field::new("g", DataType::Binary, false)]));
    let geom_arrow_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Binary, false).with_metadata(geo_meta("{}")),
    ]));
    let geog_arrow_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"edges":"spherical"}"#)),
    ]));
    let geom_batch = RecordBatch::try_new(
        Arc::clone(&geom_arrow_schema),
        vec![Arc::new(BinaryArray::from_iter_values([&pt1])) as ArrayRef],
    )
    .unwrap();
    let geog_batch = RecordBatch::try_new(
        Arc::clone(&geog_arrow_schema),
        vec![Arc::new(BinaryArray::from_iter_values([&pt2])) as ArrayRef],
    )
    .unwrap();

    // Sync write()
    let mut sw = ParquetWriter::try_new(Vec::new(), Arc::clone(&plain_bin_schema)).unwrap();
    sw.write(&geom_batch).unwrap();
    assert!(matches!(
        sw.write(&geog_batch).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let (smeta, sbuf) = sw.finish_into_inner().unwrap();
    assert_eq!(smeta.num_rows(), 1);
    let sbytes = Bytes::from(sbuf);
    let sf = ParquetFile::open(&sbytes, OpenOptions::default()).unwrap();
    let sbatches: Vec<RecordBatch> = sf
        .scan(ScanOptions::default())
        .unwrap()
        .into_reader(sbytes)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(sbatches.len(), 1);
    assert_eq!(
        sbatches[0]
            .column(0)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap()
            .value(0),
        pt1.as_slice()
    );

    // Async write()
    let mut aw = AsyncParquetWriter::try_new(Vec::new(), Arc::clone(&plain_bin_schema)).unwrap();
    block_on(aw.write(&geom_batch)).unwrap();
    assert!(matches!(
        block_on(aw.write(&geog_batch)).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert_eq!(block_on(aw.finish()).unwrap().num_rows(), 1);

    // LeafColumn::compute() + ColumnEncoder::write() parity.
    let leaf_geom = LeafColumn::compute(geom_arrow_schema.field(0), geom_batch.column(0)).unwrap();
    let leaf_geog = LeafColumn::compute(geog_arrow_schema.field(0), geog_batch.column(0)).unwrap();
    let mut encs = ParquetWriter::try_new(Vec::new(), Arc::clone(&plain_bin_schema))
        .unwrap()
        .column_encoders()
        .unwrap();
    encs[0].write(&leaf_geom[0]).unwrap();
    assert!(matches!(
        encs[0].write(&leaf_geog[0]).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert_eq!(
        encs[0]
            .finish_chunk()
            .unwrap()
            .close_result()
            .unwrap()
            .rows_written,
        1
    );

    // 2. Invalid `geoarrow.wkb` on Int32, Struct, List, Map, and Map entries is rejected
    //    both with and without a valid sibling geospatial column.
    let valid_geo_field = Field::new("ok_g", DataType::Binary, false).with_metadata(geo_meta("{}"));
    let valid_geo_col = Arc::new(BinaryArray::from_iter_values([&pt1])) as ArrayRef;

    let int_bad_field = Field::new("bad", DataType::Int32, false).with_metadata(geo_meta("{}"));
    let int_plain_field = Field::new("bad", DataType::Int32, false);
    let int_col = Arc::new(Int32Array::from(vec![1])) as ArrayRef;

    let s_child: Fields = vec![Field::new("x", DataType::Int32, false)].into();
    let struct_bad_field =
        Field::new("bad", DataType::Struct(s_child.clone()), false).with_metadata(geo_meta("{}"));
    let struct_plain_field = Field::new("bad", DataType::Struct(s_child.clone()), false);
    let struct_col =
        Arc::new(StructArray::new(s_child, vec![Arc::clone(&int_col)], None)) as ArrayRef;

    let list_item = Arc::new(Field::new("item", DataType::Binary, false));
    let list_bad_field = Field::new("bad", DataType::List(Arc::clone(&list_item)), false)
        .with_metadata(geo_meta("{}"));
    let list_plain_field = Field::new("bad", DataType::List(Arc::clone(&list_item)), false);
    let list_col = Arc::new(ListArray::new(
        list_item,
        OffsetBuffer::new(vec![0i32, 1].into()),
        Arc::new(BinaryArray::from_iter_values([&pt1])),
        None,
    )) as ArrayRef;

    let map_kv_fields: Fields = vec![
        Field::new("key", DataType::Utf8, false),
        Field::new("value", DataType::Binary, false),
    ]
    .into();
    let map_entries_plain = Arc::new(Field::new(
        "entries",
        DataType::Struct(map_kv_fields.clone()),
        false,
    ));
    let map_entries_bad = Arc::new(
        Field::new("entries", DataType::Struct(map_kv_fields.clone()), false)
            .with_metadata(geo_meta("{}")),
    );
    let map_bad_field = Field::new(
        "bad",
        DataType::Map(Arc::clone(&map_entries_plain), false),
        false,
    )
    .with_metadata(geo_meta("{}"));
    let map_bad_entries_field = Field::new(
        "bad",
        DataType::Map(Arc::clone(&map_entries_bad), false),
        false,
    );
    let map_plain_field = Field::new(
        "bad",
        DataType::Map(Arc::clone(&map_entries_plain), false),
        false,
    );
    let map_struct = StructArray::new(
        map_kv_fields,
        vec![
            Arc::new(StringArray::from(vec!["k"])) as ArrayRef,
            Arc::new(BinaryArray::from_iter_values([&pt1])) as ArrayRef,
        ],
        None,
    );
    let map_col_plain_entries = Arc::new(MapArray::new(
        map_entries_plain,
        OffsetBuffer::new(vec![0i32, 1].into()),
        map_struct.clone(),
        None,
        false,
    )) as ArrayRef;
    let map_col_bad_entries = Arc::new(MapArray::new(
        map_entries_bad,
        OffsetBuffer::new(vec![0i32, 1].into()),
        map_struct,
        None,
        false,
    )) as ArrayRef;

    let invalid_cases = [
        ("int32", int_plain_field, int_bad_field, int_col),
        ("struct", struct_plain_field, struct_bad_field, struct_col),
        ("list", list_plain_field, list_bad_field, list_col),
        (
            "map",
            map_plain_field.clone(),
            map_bad_field,
            map_col_plain_entries,
        ),
        (
            "map_entries",
            map_plain_field,
            map_bad_entries_field,
            map_col_bad_entries,
        ),
    ];
    for (label, plain_f, bad_f, col_arr) in invalid_cases {
        for with_sibling in [false, true] {
            let mut w_fields = vec![plain_f.clone()];
            let mut b_fields = vec![bad_f.clone()];
            let mut cols = vec![Arc::clone(&col_arr)];
            if with_sibling {
                w_fields.push(valid_geo_field.clone());
                b_fields.push(valid_geo_field.clone());
                cols.push(Arc::clone(&valid_geo_col));
            }
            let w_schema = Arc::new(Schema::new(w_fields));
            let b_schema = Arc::new(Schema::new(b_fields));
            let bad_batch = RecordBatch::try_new(b_schema, cols).unwrap();

            let mut w = ParquetWriter::try_new(Vec::new(), Arc::clone(&w_schema)).unwrap();
            assert!(
                matches!(
                    w.write(&bad_batch).unwrap_err().kind(),
                    ParquetErrorKind::InvalidInput(_)
                ),
                "sync {label} (with_sibling={with_sibling}) must reject invalid geoarrow.wkb"
            );
            w.finish().unwrap();

            let mut aw = AsyncParquetWriter::try_new(Vec::new(), w_schema).unwrap();
            assert!(
                matches!(
                    block_on(aw.write(&bad_batch)).unwrap_err().kind(),
                    ParquetErrorKind::InvalidInput(_)
                ),
                "async {label} (with_sibling={with_sibling}) must reject invalid geoarrow.wkb"
            );
            block_on(aw.finish()).unwrap();
        }
    }

    // 3. Valid spatial children inside Struct, List, and Map succeed and preserve Parquet types.
    let nested_valid_schema = Arc::new(Schema::new(vec![
        Field::new(
            "s",
            DataType::Struct(
                vec![
                    Field::new("g", DataType::Binary, false)
                        .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
                ]
                .into(),
            ),
            false,
        ),
        Field::new(
            "l",
            DataType::List(Arc::new(
                Field::new("item", DataType::LargeBinary, false)
                    .with_metadata(geo_meta(r#"{"edges":"karney"}"#)),
            )),
            false,
        ),
        Field::new(
            "m",
            DataType::Map(
                Arc::new(Field::new(
                    "entries",
                    DataType::Struct(
                        vec![
                            Field::new("key", DataType::Utf8, false),
                            Field::new("value", DataType::BinaryView, false)
                                .with_metadata(geo_meta("{}")),
                        ]
                        .into(),
                    ),
                    false,
                )),
                false,
            ),
            false,
        ),
    ]));
    let s_valid = Arc::new(StructArray::new(
        vec![
            Field::new("g", DataType::Binary, false)
                .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
        ]
        .into(),
        vec![Arc::new(BinaryArray::from_iter_values([&pt1])) as ArrayRef],
        None,
    )) as ArrayRef;
    let l_valid = Arc::new(ListArray::new(
        Arc::new(
            Field::new("item", DataType::LargeBinary, false)
                .with_metadata(geo_meta(r#"{"edges":"karney"}"#)),
        ),
        OffsetBuffer::new(vec![0i32, 1].into()),
        Arc::new(LargeBinaryArray::from_iter_values([&pt1])),
        None,
    )) as ArrayRef;
    let m_entries_valid = Arc::new(Field::new(
        "entries",
        DataType::Struct(
            vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::BinaryView, false).with_metadata(geo_meta("{}")),
            ]
            .into(),
        ),
        false,
    ));
    let m_valid = Arc::new(MapArray::new(
        m_entries_valid,
        OffsetBuffer::new(vec![0i32, 1].into()),
        StructArray::new(
            vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::BinaryView, false).with_metadata(geo_meta("{}")),
            ]
            .into(),
            vec![
                Arc::new(StringArray::from(vec!["k"])) as ArrayRef,
                Arc::new(BinaryViewArray::from_iter_values([&pt1])) as ArrayRef,
            ],
            None,
        ),
        None,
        false,
    )) as ArrayRef;
    let nested_batch = RecordBatch::try_new(
        Arc::clone(&nested_valid_schema),
        vec![s_valid, l_valid, m_valid],
    )
    .unwrap();
    let mut nw = ParquetWriter::try_new(Vec::new(), nested_valid_schema).unwrap();
    nw.write(&nested_batch).unwrap();
    let (_, nbuf) = nw.finish_into_inner().unwrap();
    let nf = ParquetFile::open(&Bytes::from(nbuf), OpenOptions::default()).unwrap();
    assert_eq!(
        nf.parquet_schema().column(0).logical_type(),
        Some(&LogicalType::geometry(Some("EPSG:3857".to_owned())))
    );
    assert_eq!(
        nf.parquet_schema().column(1).logical_type(),
        Some(&LogicalType::geography(
            Some("srid:0".to_owned()),
            Some(EdgeInterpolationAlgorithm::KARNEY),
        ))
    );
    assert_eq!(
        nf.parquet_schema().column(3).logical_type(),
        Some(&LogicalType::geometry(Some("srid:0".to_owned())))
    );

    // 4. Binary, LargeBinary, BinaryView, Dictionary, and RunEndEncoded round-trip
    //    preserving WKB bytes, kind, CRS, and algorithm.
    let layouts_schema = Arc::new(Schema::new(vec![
        Field::new("bin", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
        Field::new("lbin", DataType::LargeBinary, false)
            .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
        Field::new("view", DataType::BinaryView, false)
            .with_metadata(geo_meta(r#"{"edges":"karney"}"#)),
        Field::new(
            "dict",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Binary)),
            false,
        )
        .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
        Field::new(
            "ree",
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", DataType::Binary, true)),
            ),
            false,
        )
        .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
    ]));
    let dict_arr = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![0i32]),
        Arc::new(BinaryArray::from_iter_values([&pt1])),
    )
    .unwrap();
    let ree_arr = RunArray::<Int32Type>::try_new(
        &Int32Array::from(vec![1i32]),
        &BinaryArray::from_iter_values([&pt1]),
    )
    .unwrap();
    let layouts_batch = RecordBatch::try_new(
        Arc::clone(&layouts_schema),
        vec![
            Arc::new(BinaryArray::from_iter_values([&pt1])) as ArrayRef,
            Arc::new(LargeBinaryArray::from_iter_values([&pt1])) as ArrayRef,
            Arc::new(BinaryViewArray::from_iter_values([&pt1])) as ArrayRef,
            Arc::new(dict_arr) as ArrayRef,
            Arc::new(ree_arr) as ArrayRef,
        ],
    )
    .unwrap();
    let mut lw = ParquetWriter::try_new(Vec::new(), layouts_schema).unwrap();
    lw.write(&layouts_batch).unwrap();
    let (_, lbuf) = lw.finish_into_inner().unwrap();
    let lbytes = Bytes::from(lbuf);
    let lf = ParquetFile::open(&lbytes, OpenOptions::default()).unwrap();
    assert_eq!(
        lf.parquet_schema().column(0).logical_type(),
        Some(&LogicalType::geometry(Some("EPSG:3857".to_owned())))
    );
    assert_eq!(
        lf.parquet_schema().column(1).logical_type(),
        Some(&LogicalType::geometry(Some("EPSG:3857".to_owned())))
    );
    assert_eq!(
        lf.parquet_schema().column(2).logical_type(),
        Some(&LogicalType::geography(
            Some("srid:0".to_owned()),
            Some(EdgeInterpolationAlgorithm::KARNEY),
        ))
    );
    assert_eq!(
        lf.parquet_schema().column(3).logical_type(),
        Some(&LogicalType::geometry(Some("EPSG:3857".to_owned())))
    );
    assert_eq!(
        lf.parquet_schema().column(4).logical_type(),
        Some(&LogicalType::geometry(Some("EPSG:3857".to_owned())))
    );
    let read_batches: Vec<RecordBatch> = lf
        .scan(ScanOptions::default())
        .unwrap()
        .into_reader(lbytes)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(read_batches.len(), 1);
    assert_eq!(
        read_batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap()
            .value(0),
        pt1.as_slice()
    );
    assert_eq!(
        read_batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .unwrap()
            .value(0),
        pt1.as_slice()
    );
    assert_eq!(
        read_batches[0]
            .column(2)
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .unwrap()
            .value(0),
        pt1.as_slice()
    );
    assert_eq!(
        read_batches[0]
            .column(4)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap()
            .value(0),
        pt1.as_slice()
    );
}

/// Verifies `force_view_types = true` preserves embedded `geoarrow.wkb`
/// geospatial semantics as `BinaryView` (including geodesic great-circle apex
/// filtering with pruning ON and OFF) and distinguishes raw-bytes vs geospatial
/// requested schemas.

#[test]
fn arrow_nested_dict_ree_geospatial_extension_validation_sync_and_async() {
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use arrow_array::RunArray;
    use par1_arrow::writer::AsyncParquetWriter;
    use par1_format::errors::ParquetErrorKind;
    use par1_format::types::{EdgeInterpolationAlgorithm, GeographyType, GeometryType};

    fn block_on<F: Future>(fut: F) -> F::Output {
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut fut = pin!(fut);
        loop {
            match fut.as_mut().poll(&mut cx) {
                Poll::Ready(out) => return out,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    let p1 = wkb_point_2d(true, 10.0, 20.0);
    let p2 = wkb_point_2d(true, 30.0, 40.0);
    let expected_wkb = [p1.as_slice(), p2.as_slice(), p2.as_slice()];
    let ree_ends = Int32Array::from(vec![1i32, 3]);
    let dict_keys = Int32Array::from(vec![0i32, 1, 2]);
    let outer_meta = geo_meta(r#"{"crs":"EPSG:3857"}"#);
    let karney_meta = geo_meta(r#"{"crs":"OGC:CRS84","edges":"karney"}"#);

    let build_dict_ree_batch = |storage: &DataType,
                                meta_on_inner: bool,
                                ext_meta: &HashMap<String, String>|
     -> (Arc<Schema>, RecordBatch) {
        let run_ends_field = Arc::new(Field::new("run_ends", DataType::Int32, false));
        let mut values_field = Field::new("values", storage.clone(), true);
        if meta_on_inner {
            values_field = values_field.with_metadata(ext_meta.clone());
        }
        let values_field = Arc::new(values_field);

        let values_arr: Arc<dyn Array> = match storage {
            DataType::Binary => Arc::new(BinaryArray::from_iter_values([&p1, &p2])),
            DataType::LargeBinary => Arc::new(LargeBinaryArray::from_iter_values([&p1, &p2])),
            DataType::BinaryView => Arc::new(BinaryViewArray::from_iter_values([&p1, &p2])),
            DataType::Int32 => Arc::new(Int32Array::from(vec![10i32, 20])),
            other => panic!("unexpected test storage {other}"),
        };
        let ree_data = RunArray::<Int32Type>::try_new(&ree_ends, values_arr.as_ref())
            .unwrap()
            .into_data()
            .into_builder()
            .data_type(DataType::RunEndEncoded(
                Arc::clone(&run_ends_field),
                Arc::clone(&values_field),
            ))
            .build()
            .unwrap();
        let ree_arr: Arc<dyn Array> = Arc::new(RunArray::<Int32Type>::from(ree_data));
        let dict_arr = DictionaryArray::<Int32Type>::try_new(dict_keys.clone(), ree_arr).unwrap();
        let dict_ty = dict_arr.data_type().clone();

        let mut col_field = Field::new("g", dict_ty, false);
        if !meta_on_inner {
            col_field = col_field.with_metadata(ext_meta.clone());
        }
        let schema = Arc::new(Schema::new(vec![col_field]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(dict_arr)]).unwrap();
        (schema, batch)
    };

    // 1. Dictionary<Int32, RunEndEncoded<Int32, Binary | LargeBinary | BinaryView>> with
    //    geoarrow.wkb on either the outer Dictionary field or the inner REE values field must
    //    succeed identically for both shared and cloned schemas on sync and async writers.
    for storage in [
        DataType::Binary,
        DataType::LargeBinary,
        DataType::BinaryView,
    ] {
        for meta_on_inner in [false, true] {
            let ext_meta = if meta_on_inner {
                &karney_meta
            } else {
                &outer_meta
            };
            let expected_lt = if meta_on_inner {
                LogicalType::Geography(GeographyType {
                    crs: None,
                    algorithm: Some(EdgeInterpolationAlgorithm::KARNEY),
                })
            } else {
                LogicalType::Geometry(GeometryType {
                    crs: Some("EPSG:3857".to_owned()),
                })
            };
            let (writer_schema, shared_batch) =
                build_dict_ree_batch(&storage, meta_on_inner, ext_meta);
            let cloned_schema = Arc::new((*writer_schema).clone());
            let cloned_batch =
                RecordBatch::try_new(cloned_schema, shared_batch.columns().to_vec()).unwrap();

            for (label, batch) in [("shared", &shared_batch), ("cloned", &cloned_batch)] {
                let mut sync_buf = Vec::new();
                let mut sw =
                    ParquetWriter::try_new(&mut sync_buf, Arc::clone(&writer_schema)).unwrap();
                sw.write(batch).unwrap();
                sw.finish().unwrap();

                let mut aw =
                    AsyncParquetWriter::try_new(Vec::new(), Arc::clone(&writer_schema)).unwrap();
                block_on(aw.write(batch)).unwrap();
                let (_, async_buf) = block_on(aw.finish_into_inner()).unwrap();

                for (mode, bytes) in [
                    ("sync", Bytes::from(sync_buf)),
                    ("async", Bytes::from(async_buf)),
                ] {
                    let footer = decode_footer(&bytes, &MetadataOptions::new()).unwrap();
                    assert_eq!(
                        footer.schema().column(0).logical_type(),
                        Some(&expected_lt),
                        "storage={storage} inner={meta_on_inner} {label} {mode}"
                    );
                    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
                    let out: Vec<RecordBatch> = file
                        .scan(ScanOptions::new())
                        .unwrap()
                        .into_reader(bytes.clone())
                        .collect::<Result<_, _>>()
                        .unwrap();
                    assert_eq!(out.len(), 1);
                    let col_arr = out[0].column(0);
                    let got: Vec<&[u8]> = match col_arr.data_type() {
                        DataType::Binary => {
                            let a = col_arr.as_any().downcast_ref::<BinaryArray>().unwrap();
                            (0..a.len()).map(|i| a.value(i)).collect()
                        }
                        DataType::LargeBinary => {
                            let a = col_arr.as_any().downcast_ref::<LargeBinaryArray>().unwrap();
                            (0..a.len()).map(|i| a.value(i)).collect()
                        }
                        DataType::BinaryView => {
                            let a = col_arr.as_any().downcast_ref::<BinaryViewArray>().unwrap();
                            (0..a.len()).map(|i| a.value(i)).collect()
                        }
                        DataType::Dictionary(_, val_ty) => {
                            let d = col_arr
                                .as_any()
                                .downcast_ref::<DictionaryArray<Int32Type>>()
                                .unwrap();
                            match val_ty.as_ref() {
                                DataType::Binary => {
                                    let v =
                                        d.values().as_any().downcast_ref::<BinaryArray>().unwrap();
                                    (0..d.len())
                                        .map(|i| v.value(d.keys().value(i) as usize))
                                        .collect()
                                }
                                DataType::LargeBinary => {
                                    let v = d
                                        .values()
                                        .as_any()
                                        .downcast_ref::<LargeBinaryArray>()
                                        .unwrap();
                                    (0..d.len())
                                        .map(|i| v.value(d.keys().value(i) as usize))
                                        .collect()
                                }
                                DataType::BinaryView => {
                                    let v = d
                                        .values()
                                        .as_any()
                                        .downcast_ref::<BinaryViewArray>()
                                        .unwrap();
                                    (0..d.len())
                                        .map(|i| v.value(d.keys().value(i) as usize))
                                        .collect()
                                }
                                other => panic!("unexpected dict value type {other}"),
                            }
                        }
                        other => panic!("unexpected decoded type {other}"),
                    };
                    assert_eq!(got, expected_wkb);
                }
            }

            // Semantic mismatch inside Dictionary<Int32, RunEndEncoded<...>> is still rejected.
            let conflicting_meta = if meta_on_inner {
                &outer_meta
            } else {
                &karney_meta
            };
            let (_, conflicting_batch) =
                build_dict_ree_batch(&storage, meta_on_inner, conflicting_meta);
            let mut sw = ParquetWriter::try_new(Vec::new(), Arc::clone(&writer_schema)).unwrap();
            assert!(matches!(
                sw.write(&conflicting_batch).unwrap_err().kind(),
                ParquetErrorKind::InvalidInput(_)
            ));
            let mut aw =
                AsyncParquetWriter::try_new(Vec::new(), Arc::clone(&writer_schema)).unwrap();
            assert!(matches!(
                block_on(aw.write(&conflicting_batch)).unwrap_err().kind(),
                ParquetErrorKind::InvalidInput(_)
            ));
        }
    }

    // 2. RunEndEncoded<Int32, Dictionary<Int32, Binary>> carrying geoarrow.wkb succeeds for both
    //    shared and cloned schemas on sync and async writers.
    {
        let dict_vals = Arc::new(BinaryArray::from_iter_values([&p1, &p2]));
        let dict_inner =
            DictionaryArray::<Int32Type>::try_new(Int32Array::from(vec![0i32, 1]), dict_vals)
                .unwrap();
        let ree_dict_ends = Arc::new(Field::new("run_ends", DataType::Int32, false));
        let ree_dict_vals = Arc::new(
            Field::new("values", dict_inner.data_type().clone(), true)
                .with_metadata(outer_meta.clone()),
        );
        let ree_data = RunArray::<Int32Type>::try_new(&ree_ends, &dict_inner)
            .unwrap()
            .into_data()
            .into_builder()
            .data_type(DataType::RunEndEncoded(ree_dict_ends, ree_dict_vals))
            .build()
            .unwrap();
        let ree_arr = RunArray::<Int32Type>::from(ree_data);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "g",
            ree_arr.data_type().clone(),
            false,
        )]));
        let shared = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ree_arr)]).unwrap();
        let cloned =
            RecordBatch::try_new(Arc::new((*schema).clone()), shared.columns().to_vec()).unwrap();
        for batch in [&shared, &cloned] {
            let mut sw = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
            sw.write(batch).unwrap();
            let (_, sync_buf) = sw.finish_into_inner().unwrap();
            assert_eq!(
                decode_footer(&Bytes::from(sync_buf), &MetadataOptions::new())
                    .unwrap()
                    .schema()
                    .column(0)
                    .logical_type(),
                Some(&LogicalType::Geometry(GeometryType {
                    crs: Some("EPSG:3857".to_owned()),
                }))
            );

            let mut aw = AsyncParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
            block_on(aw.write(batch)).unwrap();
            let (_, async_buf) = block_on(aw.finish_into_inner()).unwrap();
            assert_eq!(
                decode_footer(&Bytes::from(async_buf), &MetadataOptions::new())
                    .unwrap()
                    .schema()
                    .column(0)
                    .logical_type(),
                Some(&LogicalType::Geometry(GeometryType {
                    crs: Some("EPSG:3857".to_owned()),
                }))
            );
        }
    }

    // 3. Invalid non-binary storage inside Dictionary<Int32, RunEndEncoded<Int32, Int32>> carrying
    //    geoarrow.wkb (on outer or inner values field) is rejected at writer creation AND when sent
    //    as an incoming batch to a plain Dictionary<Int32, RunEndEncoded<Int32, Int32>> writer.
    let plain_i32_dict_ree = {
        let run_ends = Arc::new(Field::new("run_ends", DataType::Int32, false));
        let values = Arc::new(Field::new("values", DataType::Int32, true));
        Arc::new(Schema::new(vec![Field::new(
            "g",
            DataType::Dictionary(
                Box::new(DataType::Int32),
                Box::new(DataType::RunEndEncoded(run_ends, values)),
            ),
            false,
        )]))
    };
    for meta_on_inner in [false, true] {
        let (bad_schema, bad_batch) =
            build_dict_ree_batch(&DataType::Int32, meta_on_inner, &outer_meta);
        assert!(matches!(
            ParquetWriter::try_new(Vec::new(), Arc::clone(&bad_schema))
                .unwrap_err()
                .kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
        assert!(matches!(
            AsyncParquetWriter::try_new(Vec::new(), Arc::clone(&bad_schema))
                .unwrap_err()
                .kind(),
            ParquetErrorKind::InvalidInput(_)
        ));

        let mut sw = ParquetWriter::try_new(Vec::new(), Arc::clone(&plain_i32_dict_ree)).unwrap();
        assert!(matches!(
            sw.write(&bad_batch).unwrap_err().kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
        let mut aw =
            AsyncParquetWriter::try_new(Vec::new(), Arc::clone(&plain_i32_dict_ree)).unwrap();
        assert!(matches!(
            block_on(aw.write(&bad_batch)).unwrap_err().kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
    }
}

#[test]
fn arrow_array_input_with_field_preserves_geospatial_across_low_level_paths() {
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use arrow_array::{ListArray, RunArray};
    use arrow_buffer::OffsetBuffer;
    use par1_arrow::writer::ArrayInput;
    use par1_format::errors::ParquetErrorKind;
    use par1_format::types::EdgeInterpolationAlgorithm;
    use par1_ir::schema::{BinaryLayout, IrField, IrSchema, IrType};
    use par1_writer::{
        AsyncParquetWriter as NativeAsyncWriter, ParquetWriter as NativeWriter, WriteLeaf,
        WriteOptions as NativeWriteOptions, shred_column,
    };

    fn block_on<F: Future>(fut: F) -> F::Output {
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut fut = pin!(fut);
        loop {
            match fut.as_mut().poll(&mut cx) {
                Poll::Ready(out) => return out,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    let p1 = wkb_point_2d(true, 10.0, 20.0);
    let p2 = wkb_point_2d(true, 30.0, 40.0);
    let geog_meta = geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#);
    let karney_meta = geo_meta(r#"{"crs":"OGC:CRS84","edges":"karney"}"#);
    let geom_meta = geo_meta(r#"{"crs":"OGC:CRS84"}"#);

    let geom_ir_field = IrField::new("g", IrType::geometry(None), false);
    let geom_schema = Arc::new(IrSchema::new(vec![geom_ir_field.clone()]));
    let geog_ir_field = IrField::new("g", IrType::geography(None, None), false);
    let geog_schema = Arc::new(IrSchema::new(vec![geog_ir_field.clone()]));
    let karney_ir_field = IrField::new(
        "g",
        IrType::geography(None, Some(EdgeInterpolationAlgorithm::KARNEY)),
        false,
    );
    let karney_schema = Arc::new(IrSchema::new(vec![karney_ir_field.clone()]));

    // 1. RunEndEncoded<Int32, Binary> with Geography on inner `values` field, plus
    //    Dictionary<Int32, RunEndEncoded<Int32, Binary>> and plain Binary/LargeBinary/BinaryView.
    let ree_ends = Int32Array::from(vec![1i32, 2]);
    let ree_run_ends_field = Arc::new(Field::new("run_ends", DataType::Int32, false));
    let ree_geog_values_field =
        Arc::new(Field::new("values", DataType::Binary, true).with_metadata(geog_meta.clone()));
    let ree_geog_data =
        RunArray::<Int32Type>::try_new(&ree_ends, &BinaryArray::from_iter_values([&p1, &p2]))
            .unwrap()
            .into_data()
            .into_builder()
            .data_type(DataType::RunEndEncoded(
                Arc::clone(&ree_run_ends_field),
                Arc::clone(&ree_geog_values_field),
            ))
            .build()
            .unwrap();
    let ree_geog_field = Field::new("g", ree_geog_data.data_type().clone(), false);

    let dict_ree_arr = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![0i32, 1]),
        Arc::new(RunArray::<Int32Type>::from(ree_geog_data.clone())),
    )
    .unwrap();
    let dict_ree_data = dict_ree_arr.to_data();
    let dict_ree_field = Field::new("g", dict_ree_data.data_type().clone(), false);

    let bin_data = BinaryArray::from_iter_values([&p1, &p2]).to_data();
    let bin_geog_field = Field::new("g", DataType::Binary, false).with_metadata(geog_meta.clone());
    let large_data = LargeBinaryArray::from_iter_values([&p1, &p2]).to_data();
    let large_karney_field =
        Field::new("g", DataType::LargeBinary, false).with_metadata(karney_meta.clone());
    let view_data = BinaryViewArray::from_iter_values([&p1, &p2]).to_data();
    let view_geog_field =
        Field::new("g", DataType::BinaryView, false).with_metadata(geog_meta.clone());

    for (label, data, field, expected_schema, expected_ir_field) in [
        (
            "ree_inner_geog",
            &ree_geog_data,
            &ree_geog_field,
            &geog_schema,
            &geog_ir_field,
        ),
        (
            "dict_ree_inner_geog",
            &dict_ree_data,
            &dict_ree_field,
            &geog_schema,
            &geog_ir_field,
        ),
        (
            "binary_geog",
            &bin_data,
            &bin_geog_field,
            &geog_schema,
            &geog_ir_field,
        ),
        (
            "large_binary_karney",
            &large_data,
            &large_karney_field,
            &karney_schema,
            &karney_ir_field,
        ),
        (
            "binary_view_geog",
            &view_data,
            &view_geog_field,
            &geog_schema,
            &geog_ir_field,
        ),
    ] {
        let input = ArrayInput::try_new_with_field(data, field).unwrap();

        // Both WriteLeaf::try_from_input and shred_column preserve Geography and reject on Geometry writers.
        let direct_leaf = WriteLeaf::try_from_input(input, None).unwrap();
        assert!(
            direct_leaf.data_type().is_geospatial(),
            "{label}: direct leaf must keep geospatial IrType"
        );
        let shredded_against_geom = shred_column(&geom_ir_field, input).unwrap();
        let shredded_against_match = shred_column(expected_ir_field, input).unwrap();
        assert!(shredded_against_geom[0].data_type().is_geospatial());

        for (path, leaf) in [
            ("try_from_input", &direct_leaf),
            ("shred_column", &shredded_against_geom[0]),
        ] {
            let mut gw = NativeWriter::try_new(Vec::new(), Arc::clone(&geom_schema)).unwrap();
            assert!(
                matches!(
                    gw.write_leaves(2, std::slice::from_ref(leaf))
                        .unwrap_err()
                        .kind(),
                    ParquetErrorKind::InvalidInput(_)
                ),
                "{label}/{path}: sync Geometry writer must reject Geography leaf"
            );

            let mut agw = NativeAsyncWriter::try_new(Vec::new(), Arc::clone(&geom_schema)).unwrap();
            assert!(
                matches!(
                    block_on(agw.write_leaves(2, std::slice::from_ref(leaf)))
                        .unwrap_err()
                        .kind(),
                    ParquetErrorKind::InvalidInput(_)
                ),
                "{label}/{path}: async Geometry writer must reject Geography leaf"
            );

            let mut g_encs = NativeWriter::try_new(Vec::new(), Arc::clone(&geom_schema))
                .unwrap()
                .column_encoders()
                .unwrap();
            assert!(
                matches!(
                    g_encs[0].write(leaf).unwrap_err().kind(),
                    ParquetErrorKind::InvalidInput(_)
                ),
                "{label}/{path}: Geometry ColumnEncoder must reject Geography leaf"
            );
        }

        // Matching Geography writer and encoder accept both leaves.
        let mut mw = NativeWriter::try_new(Vec::new(), Arc::clone(expected_schema)).unwrap();
        mw.write_leaves(2, std::slice::from_ref(&direct_leaf))
            .unwrap();
        mw.write_leaves(2, &shredded_against_match).unwrap();
        assert_eq!(mw.finish().unwrap().num_rows(), 4);
    }

    // Raw `ArrayInput::new` intentionally carries DataOnly (plain binary) without Field metadata.
    let raw_leaf = WriteLeaf::try_from_input(ArrayInput::new(&ree_geog_data), None).unwrap();
    assert_eq!(raw_leaf.data_type(), &IrType::Binary);

    // 2. Nested List<Binary + Geography> and Struct { g: Binary + Geography } preserve Geography
    //    through `ArrayInput::try_new_with_field` + `shred_column`.
    let list_item_geog =
        Arc::new(Field::new("item", DataType::Binary, false).with_metadata(geog_meta.clone()));
    let list_arr = ListArray::new(
        Arc::clone(&list_item_geog),
        OffsetBuffer::new(vec![0i32, 1, 2].into()),
        Arc::new(BinaryArray::from_iter_values([&p1, &p2])),
        None,
    );
    let list_data = list_arr.to_data();
    let list_field = Field::new("g_list", list_arr.data_type().clone(), false);
    let list_geom_ir = IrField::new(
        "g_list",
        IrType::List(Box::new(IrField::new(
            "item",
            IrType::geometry(None),
            false,
        ))),
        false,
    );
    let list_geog_ir = IrField::new(
        "g_list",
        IrType::List(Box::new(IrField::new(
            "item",
            IrType::geography(None, None),
            false,
        ))),
        false,
    );
    let list_input = ArrayInput::try_new_with_field(&list_data, &list_field).unwrap();
    let list_leaves = shred_column(&list_geom_ir, list_input).unwrap();
    let mut list_geom_w =
        NativeWriter::try_new(Vec::new(), Arc::new(IrSchema::new(vec![list_geom_ir]))).unwrap();
    assert!(matches!(
        list_geom_w
            .write_leaves(2, &list_leaves)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let mut list_geog_w =
        NativeWriter::try_new(Vec::new(), Arc::new(IrSchema::new(vec![list_geog_ir]))).unwrap();
    list_geog_w.write_leaves(2, &list_leaves).unwrap();
    assert_eq!(list_geog_w.finish().unwrap().num_rows(), 2);

    let struct_child_geog =
        Arc::new(Field::new("g", DataType::Binary, false).with_metadata(geog_meta));
    let struct_arr = StructArray::try_new(
        Fields::from(vec![Arc::clone(&struct_child_geog)]),
        vec![Arc::new(BinaryArray::from_iter_values([&p1, &p2]))],
        None,
    )
    .unwrap();
    let struct_data = struct_arr.to_data();
    let struct_field = Field::new("s", struct_arr.data_type().clone(), false);
    let struct_geom_ir = IrField::new(
        "s",
        IrType::Struct(vec![IrField::new("g", IrType::geometry(None), false)].into()),
        false,
    );
    let struct_geog_ir = IrField::new(
        "s",
        IrType::Struct(vec![IrField::new("g", IrType::geography(None, None), false)].into()),
        false,
    );
    let struct_input = ArrayInput::try_new_with_field(&struct_data, &struct_field).unwrap();
    let struct_leaves = shred_column(&struct_geom_ir, struct_input).unwrap();
    let mut struct_geom_w =
        NativeWriter::try_new(Vec::new(), Arc::new(IrSchema::new(vec![struct_geom_ir]))).unwrap();
    assert!(matches!(
        struct_geom_w
            .write_leaves(2, &struct_leaves)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let mut struct_geog_w =
        NativeWriter::try_new(Vec::new(), Arc::new(IrSchema::new(vec![struct_geog_ir]))).unwrap();
    struct_geog_w.write_leaves(2, &struct_leaves).unwrap();
    assert_eq!(struct_geog_w.finish().unwrap().num_rows(), 2);

    // 3. `projjson:<key>` CRS on Arrow Field resolves cleanly via writer metadata when constructed
    //    with `ArrayInput::try_new_with_field` + `WriteLeaf::try_from_input`.
    let projjson_3857 = r#"{"type":"ProjectedCRS","id":{"authority":"EPSG","code":3857}}"#;
    let reordered_3857 = r#"{"id":{"code":3857,"authority":"EPSG"},"type":"ProjectedCRS"}"#;
    let inline_field = Field::new("g", DataType::Binary, false)
        .with_metadata(geo_meta(&format!(r#"{{"crs":{reordered_3857}}}"#)));
    let inline_leaf = WriteLeaf::try_from_input(
        ArrayInput::try_new_with_field(&bin_data, &inline_field).unwrap(),
        None,
    )
    .unwrap();
    assert_eq!(
        inline_leaf.data_type(),
        &IrType::geometry_with_layout(BinaryLayout::Binary, Some(reordered_3857.to_owned()))
    );
    let proj_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geometry(Some("projjson:local".to_owned())),
        false,
    )]));
    let mut proj_w = NativeWriter::try_new_with(
        Vec::new(),
        proj_schema,
        NativeWriteOptions::new().with_metadata("local", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    proj_w.write_leaves(2, &[inline_leaf]).unwrap();
    assert_eq!(proj_w.finish().unwrap().num_rows(), 2);

    // 4. `ArrayInput::try_new_with_field` rejects incompatible storage, non-binary or container
    //    `geoarrow.wkb` declarations, and encoded nested containers up front.
    let i32_data = Int32Array::from(vec![1i32, 2]).to_data();
    let i32_field = Field::new("x", DataType::Int32, false);
    assert!(matches!(
        ArrayInput::try_new_with_field(&bin_data, &i32_field)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        ArrayInput::try_new_with_field(&i32_data, &bin_geog_field)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    let bad_i32_geo = Field::new("x", DataType::Int32, false).with_metadata(geom_meta.clone());
    assert!(matches!(
        ArrayInput::try_new_with_field(&i32_data, &bad_i32_geo)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    let bad_struct_geo =
        Field::new("s", struct_arr.data_type().clone(), false).with_metadata(geom_meta.clone());
    assert!(matches!(
        ArrayInput::try_new_with_field(&struct_data, &bad_struct_geo)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    let bad_list_geo =
        Field::new("l", list_arr.data_type().clone(), false).with_metadata(geom_meta);
    assert!(matches!(
        ArrayInput::try_new_with_field(&list_data, &bad_list_geo)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    let ree_struct_data = RunArray::<Int32Type>::try_new(&ree_ends, &struct_arr)
        .unwrap()
        .to_data();
    let ree_struct_field = Field::new("rs", ree_struct_data.data_type().clone(), false);
    assert!(matches!(
        ArrayInput::try_new_with_field(&ree_struct_data, &ree_struct_field)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::NYI(_)
    ));
}
