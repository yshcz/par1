use std::sync::Arc;

use crate::writer::ParquetWriter;
use arrow_array::types::Int8Type;
use arrow_array::{Array, DictionaryArray, Int8Array, RecordBatch, StringArray};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{DataType, Field, Schema, UnionFields, UnionMode};
use bytes::Bytes;

use super::*;

#[test]
fn adapters_retain_dictionary_hints_and_sliced_selections() {
    let values = Arc::new(StringArray::from(vec!["one", "two"]));
    let array =
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0, 1, 0, 1]), values).unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "word",
        array.data_type().clone(),
        false,
    )]));
    let input = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(array)]).unwrap();
    let mut file = Vec::new();
    let mut writer = ParquetWriter::try_new(&mut file, schema).unwrap();
    writer.write(&input).unwrap();
    writer.finish().unwrap();
    let file = Bytes::from(file);

    let via_open = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let mut loader =
        MetadataLoader::from_suffix(file.len() as u64, file.clone(), OpenOptions::default())
            .unwrap();
    let metadata = loader.poll_metadata().unwrap().unwrap();
    assert_eq!(via_open.arrow_schema(), metadata.arrow_schema());
    assert_eq!(
        metadata.arrow_schema().field(0).data_type(),
        input.column(0).data_type()
    );

    let fields = UnionFields::try_new([0], [Field::new("value", DataType::Utf8, false)]).unwrap();
    let requested = Arc::new(Schema::new(vec![Field::new(
        "word",
        DataType::Union(fields, UnionMode::Dense),
        false,
    )]));
    let error = metadata.with_requested_schema(requested).unwrap_err();
    assert!(
        matches!(error.kind(), par1_format::errors::ParquetErrorKind::InvalidInput(message) if message.contains("cannot be read from Parquet"))
    );

    let stats = StatisticsConverter::for_name(&metadata, "word").unwrap();
    assert_eq!(
        stats.row_group_mins(&[0]).unwrap().data_type(),
        &DataType::Utf8
    );
    assert!(
        metadata
            .bloom_filter_loader(&[])
            .unwrap()
            .poll_filters()
            .unwrap()
            .unwrap()
            .is_empty()
    );

    let selected = BooleanBuffer::from(vec![false, false, true, false, true]).slice(1, 4);
    let mut reader = metadata
        .scan(ScanOptions::new().with_rows(Rows::builder().row_group(0, selected.clone()).build()))
        .unwrap()
        .into_reader(file.clone());
    let output = reader.next().unwrap().unwrap();
    assert!(Arc::ptr_eq(output.schema_ref(), reader.schema()));
    let dictionary = output
        .column(0)
        .as_any()
        .downcast_ref::<DictionaryArray<Int8Type>>()
        .unwrap();
    assert_eq!(dictionary.keys().len(), 2);
    let values = dictionary
        .values()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for key in dictionary.keys().values() {
        assert_eq!(values.value(usize::try_from(*key).unwrap()), "two");
    }
    assert!(reader.next().is_none());

    // Async mirror preserves embedded Arrow dictionary schema hints and yields
    // identical batches.
    #[derive(Clone)]
    struct ReadyAsync(Bytes);
    impl AsyncReadAt for ReadyAsync {
        fn size(&self) -> IoFuture<u64> {
            Box::pin(std::future::ready(ReadAt::size(&self.0)))
        }
        fn read_at(&self, range: std::ops::Range<u64>) -> IoFuture<Bytes> {
            Box::pin(std::future::ready(ReadAt::read_at(&self.0, range)))
        }
        fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
            let size = self.0.len() as u64;
            let tail = ReadAt::read_at(&self.0, size.saturating_sub(len)..size);
            Some(Box::pin(std::future::ready(tail.map(|t| (size, t)))))
        }
    }
    fn block_ready<F: std::future::Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(out) => out,
            std::task::Poll::Pending => panic!("unexpected Pending"),
        }
    }
    let async_src = ReadyAsync(file);
    let async_dyn: &dyn AsyncReadAt = &async_src;
    let async_meta =
        block_ready(ParquetFile::open_async(async_dyn, OpenOptions::default())).unwrap();
    assert_eq!(async_meta.arrow_schema(), metadata.arrow_schema());
    let mut async_reader = block_ready(AsyncParquetReader::open_with(
        async_src,
        ScanOptions::new().with_rows(Rows::builder().row_group(0, selected).build()),
    ))
    .unwrap();
    let async_output = block_ready(async_reader.next_batch()).unwrap().unwrap();
    assert_eq!(async_output, output);
    assert!(block_ready(async_reader.next_batch()).unwrap().is_none());
}

#[test]
fn geospatial_arrow_roundtrip_bbox_pruning_and_custom_factory() {
    use std::collections::HashMap;

    use arrow_array::{
        BinaryArray, BinaryViewArray, Int32Array, Int64Array, LargeBinaryArray, types::Int32Type,
    };
    use par1_format::types::{EdgeInterpolationAlgorithm, LogicalType};
    use par1_ir::geospatial::WkbGeometryBounder;

    use crate::schema::{
        ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, GEOARROW_WKB_EXTENSION_NAME,
    };
    use crate::writer::{AsyncParquetWriter, ColumnDescriptor, GeoStatsAccumulator, WriteOptions};

    fn wkb_point(x: f64, y: f64) -> Vec<u8> {
        let mut buf = Vec::with_capacity(21);
        buf.push(1);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&x.to_le_bytes());
        buf.extend_from_slice(&y.to_le_bytes());
        buf
    }

    fn geo_meta(meta: &str) -> HashMap<String, String> {
        HashMap::from([
            (
                ARROW_EXTENSION_NAME_KEY.to_owned(),
                GEOARROW_WKB_EXTENSION_NAME.to_owned(),
            ),
            (ARROW_EXTENSION_METADATA_KEY.to_owned(), meta.to_owned()),
        ])
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("geom_bin", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("geom_large", DataType::LargeBinary, true).with_metadata(geo_meta(
            r#"{"crs":"EPSG:3857","crs_type":"authority_code"}"#,
        )),
        Field::new("geom_view", DataType::BinaryView, true).with_metadata(geo_meta(
            r#"{"crs":{"id":{"authority":"EPSG","code":3857}}}"#,
        )),
        Field::new(
            "geom_dict",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::BinaryView)),
            true,
        )
        .with_metadata(geo_meta("{}")),
        Field::new("geog", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"karney"}"#)),
    ]));

    let make_batch = |ids: [i64; 2], pts: [Option<(f64, f64)>; 2]| {
        let bin = BinaryArray::from_iter(pts.map(|p| p.map(|(x, y)| wkb_point(x, y))));
        let lbin = LargeBinaryArray::from_iter(pts.map(|p| p.map(|(x, y)| wkb_point(x, y))));
        let bview = BinaryViewArray::from_iter(pts.map(|p| p.map(|(x, y)| wkb_point(x, y))));
        let dict_vals = Arc::new(BinaryViewArray::from_iter(
            pts.map(|p| p.map(|(x, y)| wkb_point(x, y))),
        ));
        let dict_keys = Int32Array::from(vec![pts[0].map(|_| 0), pts[1].map(|_| 1)]);
        let dict = DictionaryArray::<Int32Type>::try_new(dict_keys, dict_vals).unwrap();
        let geog = BinaryArray::from_iter(pts.map(|p| p.map(|(x, y)| wkb_point(x, y))));
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids.to_vec())),
                Arc::new(bin),
                Arc::new(lbin),
                Arc::new(bview),
                Arc::new(dict),
                Arc::new(geog),
            ],
        )
        .unwrap()
    };

    // 4 row groups: RG 0 near (1, 1), RG 1 near (50, 50) + NULL, RG 2 all-NULL, RG 3 near (100, 70).
    let batches = [
        make_batch([0, 1], [Some((0.0, 0.0)), Some((2.0, 2.0))]),
        make_batch([2, 3], [Some((50.0, 50.0)), None]),
        make_batch([4, 5], [None, None]),
        make_batch([6, 7], [Some((100.0, 70.0)), Some((102.0, 72.0))]),
    ];

    for embed in [true, false] {
        let opts = WriteOptions::new()
            .with_max_row_group_rows(Some(2))
            .with_embed_arrow_schema(embed);
        let mut bytes = Vec::new();
        let mut writer =
            ParquetWriter::try_new_with(&mut bytes, Arc::clone(&schema), opts.clone()).unwrap();
        for batch in &batches {
            writer.write(batch).unwrap();
        }
        writer.finish().unwrap();

        // Async writer produces identical output bytes.
        let mut async_bytes = Vec::new();
        let mut async_writer =
            AsyncParquetWriter::try_new_with(&mut async_bytes, Arc::clone(&schema), opts).unwrap();
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        for batch in &batches {
            let mut fut = std::pin::pin!(async_writer.write(batch));
            match fut.as_mut().poll(&mut cx) {
                std::task::Poll::Ready(r) => r.unwrap(),
                std::task::Poll::Pending => panic!("unexpected Pending"),
            }
        }
        {
            let mut fut = std::pin::pin!(async_writer.finish());
            match fut.as_mut().poll(&mut cx) {
                std::task::Poll::Ready(r) => {
                    r.unwrap();
                }
                std::task::Poll::Pending => panic!("unexpected Pending"),
            }
        }
        assert_eq!(bytes, async_bytes);

        let data = Bytes::from(bytes);
        let file = ParquetFile::open(&data, OpenOptions::default()).unwrap();
        assert_eq!(file.num_row_groups(), 4);

        // Verify Parquet logical types and geospatial statistics invariants.
        assert_eq!(
            file.parquet_schema().column(1).logical_type(),
            Some(&LogicalType::geometry(None))
        );
        assert_eq!(
            file.parquet_schema().column(2).logical_type(),
            Some(&LogicalType::geometry(Some("EPSG:3857".to_owned())))
        );
        assert_eq!(
            file.parquet_schema().column(5).logical_type(),
            Some(&LogicalType::geography(
                None,
                Some(EdgeInterpolationAlgorithm::KARNEY)
            ))
        );

        // Arrow schema preservation vs synthesis.
        if embed {
            assert_eq!(file.arrow_schema().as_ref(), schema.as_ref());
        } else {
            assert_eq!(file.arrow_schema().field(2).data_type(), &DataType::Binary);
            assert_eq!(
                file.arrow_schema()
                    .field(2)
                    .metadata()
                    .get(ARROW_EXTENSION_METADATA_KEY)
                    .map(String::as_str),
                Some(r#"{"crs":"EPSG:3857"}"#)
            );
            assert_eq!(
                file.arrow_schema()
                    .field(5)
                    .metadata()
                    .get(ARROW_EXTENSION_METADATA_KEY)
                    .map(String::as_str),
                Some(r#"{"crs":"OGC:CRS84","edges":"karney"}"#)
            );
        }

        // StatisticsConverter geospatial APIs + min/max untrusted on GEOMETRY.
        let conv = StatisticsConverter::for_name(&file, "geom_bin").unwrap();
        assert!(!conv.min_max_trusted());
        assert_eq!(conv.row_group_mins(&[0, 1, 2, 3]).unwrap().null_count(), 4);
        assert_eq!(conv.row_group_maxes(&[0, 1, 2, 3]).unwrap().null_count(), 4);
        let geo_stats = conv.row_group_geospatial_statistics(&[0, 1, 2, 3]).unwrap();
        assert_eq!(
            geo_stats[0].as_ref().and_then(|s| s.bbox()),
            Some(&BoundingBox::new(0.0, 2.0, 0.0, 2.0))
        );
        assert_eq!(
            geo_stats[1].as_ref().and_then(|s| s.bbox()),
            Some(&BoundingBox::new(50.0, 50.0, 50.0, 50.0))
        );
        assert!(
            geo_stats[2].is_none(),
            "all-null RG omits geospatial_statistics"
        );
        assert_eq!(
            geo_stats[3].as_ref().and_then(|s| s.bbox()),
            Some(&BoundingBox::new(100.0, 102.0, 70.0, 72.0))
        );

        // Bbox pruning helpers: query around (1, 1) matches only RG 0; with null_allowed
        // it keeps RG 0 (bbox hit), RG 1 (mixed nulls), and RG 2 (all nulls), pruning RG 3 (null-free disjoint).
        let query = BoundingBox::new(0.5, 1.5, 0.5, 1.5);
        assert_eq!(
            prune_row_groups_by_bbox(&file, "geom_bin", &query, false).unwrap(),
            vec![true, false, false, false]
        );
        assert_eq!(
            prune_row_groups_by_bbox(&file, "geom_bin", &query, true).unwrap(),
            vec![true, true, true, false]
        );
        assert_eq!(
            conv.row_group_bbox_may_intersect(&[0, 1, 2, 3], &query, false)
                .unwrap(),
            vec![true, false, false, false]
        );
        let rg3 = file.row_group(3).unwrap();
        let chunk3 = rg3.column("geom_bin").unwrap();
        assert!(
            !row_group_may_match_bbox(&chunk3, file.parquet_schema().column(1), &query, false)
                .unwrap()
        );

        // Geography has no geospatial_statistics by default -> fails closed (all true except all-null when !null_allowed).
        let geog_conv = StatisticsConverter::for_name(&file, "geog").unwrap();
        assert!(
            geog_conv
                .row_group_geospatial_statistics(&[0, 1, 2, 3])
                .unwrap()
                .iter()
                .all(Option::is_none)
        );
        assert_eq!(
            prune_row_groups_by_bbox(&file, "geog", &query, false).unwrap(),
            vec![true, true, false, true]
        );

        // End-to-end ParquetScan & ParquetReader with bbox_intersects filter verifies actual RG skipping.
        let query_rg3 = BoundingBox::new(99.0, 101.0, 69.0, 71.0);
        let scan_opts = ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_filter(col("geom_view").bbox_intersects(query_rg3));
        let mut scan = file.scan(scan_opts.clone()).unwrap();
        let mut reqs = Vec::new();
        let mut skipped = Vec::new();
        let mut ids = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(batch) => {
                    let col = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    ids.extend(col.values().iter().copied());
                }
                ScanPoll::RowGroupSkipped {
                    row_group, reason, ..
                } => {
                    skipped.push((row_group, reason));
                }
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in &reqs {
                        let slice = data.slice(
                            usize::try_from(req.range.start).unwrap()
                                ..usize::try_from(req.range.end).unwrap(),
                        );
                        scan.complete(req.id, slice).unwrap();
                    }
                    reqs.clear();
                }
                ScanPoll::Finished => break,
            }
        }
        assert_eq!(ids, vec![6]);
        assert_eq!(
            skipped,
            vec![
                (0, SkipReason::StatsPruned),
                (1, SkipReason::StatsPruned),
                (2, SkipReason::StatsPruned),
            ]
        );

        // With or_null(), RG 0 is still pruned (null-free disjoint), while RG 1/2/3 return NULLs + row 6.
        let or_null_opts = ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_filter(col("geom_bin").bbox_intersects(query_rg3).or_null());
        let mut or_null_ids = Vec::new();
        for batch in file.scan(or_null_opts).unwrap().into_reader(data.clone()) {
            let batch = batch.unwrap();
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            or_null_ids.extend(col.values().iter().copied());
        }
        assert_eq!(or_null_ids, vec![3, 4, 5, 6]);
    }

    // Custom geospatial statistics constructor forwarded via par1_arrow::writer::WriteOptions
    // enables GEOGRAPHY bounding-box statistics and pruning across row groups.
    let custom_opts = WriteOptions::new()
        .with_max_row_group_rows(Some(2))
        .with_geo_stats(|descr: &ColumnDescriptor| match descr.logical_type() {
            Some(LogicalType::Geometry(_) | LogicalType::Geography(_)) => {
                Some(Box::new(WkbGeometryBounder::new()) as Box<dyn GeoStatsAccumulator>)
            }
            _ => None,
        });
    assert!(custom_opts.has_custom_geo_stats());

    let mut custom_bytes = Vec::new();
    let mut custom_writer =
        ParquetWriter::try_new_with(&mut custom_bytes, Arc::clone(&schema), custom_opts).unwrap();
    for batch in &batches {
        custom_writer.write(batch).unwrap();
    }
    custom_writer.finish().unwrap();

    let custom_file =
        ParquetFile::open(&Bytes::from(custom_bytes), OpenOptions::default()).unwrap();
    let geog_conv = StatisticsConverter::for_name(&custom_file, "geog").unwrap();
    let geog_stats = geog_conv
        .row_group_geospatial_statistics(&[0, 1, 2, 3])
        .unwrap();
    assert_eq!(
        geog_stats[0].as_ref().and_then(|s| s.bbox()),
        Some(&BoundingBox::new(0.0, 2.0, 0.0, 2.0))
    );
    assert_eq!(
        geog_stats[1].as_ref().and_then(|s| s.bbox()),
        Some(&BoundingBox::new(50.0, 50.0, 50.0, 50.0))
    );
    assert!(geog_stats[2].is_none());
    assert_eq!(
        geog_stats[3].as_ref().and_then(|s| s.bbox()),
        Some(&BoundingBox::new(100.0, 102.0, 70.0, 72.0))
    );
    let geog_query = BoundingBox::new(49.0, 51.0, 49.0, 51.0);
    assert_eq!(
        prune_row_groups_by_bbox(&custom_file, "geog", &geog_query, false).unwrap(),
        vec![false, true, false, false]
    );
    assert_eq!(
        geog_conv
            .row_group_bbox_may_intersect(&[0, 1, 2, 3], &geog_query, false)
            .unwrap(),
        vec![false, true, false, false]
    );
}
