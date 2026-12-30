//! Adversarial bbox bounds, wraparound, DynamicPredicateSource, and hostile metadata fail-closed tests.

use std::sync::Arc;

use arrow_array::{BinaryArray, Int64Array, RecordBatch, StructArray};
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use par1_arrow::reader::{
    BoundingBox, Columns, DynamicPredicateSource, GeospatialStatistics, OpenOptions, ParquetFile,
    PruningOptions, ScanFilter, ScanOptions, SkipReason, StatisticsConverter, ValuePredicate, col,
    prune_row_groups_by_bbox,
};
use par1_arrow::schema::{
    ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, GEOARROW_WKB_EXTENSION_NAME,
};
use par1_arrow::writer::{
    ColumnDescriptor, GeoStatsAccumulator, ParquetWriter, StatisticsLevel, WriteOptions,
};
use par1_format::metadata::{MetadataOptions, decode_footer, encode_footer};
use par1_format::schema::SchemaDescriptor;
use par1_format::types::LogicalType;
use par1_ir::geospatial::WkbGeometryBounder;

use super::helpers::*;

#[test]
fn adversarial_inf_wraparound_dynamic_filter_and_geography_soundness() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("geom", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("geog", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
    ]));

    let inf_line = wkb_linestring_2d(true, &[(0.0, 0.0), (f64::INFINITY, 0.0)]);
    let wrap_mp = wkb_collection(
        true,
        4,
        &[
            wkb_point_2d(true, 175.0, 0.0),
            wkb_point_2d(true, -175.0, 0.0),
        ],
    );
    let geog_line = wkb_linestring_2d(true, &[(-10.0, 60.0), (10.0, 60.0)]);
    let geog_gc = wkb_collection(true, 7, &[wkb_point_2d(true, 5.0, 5.0)]);

    let make_batch = |ids: [i64; 2], geoms: [Option<Vec<u8>>; 2], geogs: [Option<Vec<u8>>; 2]| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids.to_vec())),
                Arc::new(BinaryArray::from_iter(geoms.iter().map(|v| v.as_deref()))),
                Arc::new(BinaryArray::from_iter(geogs.iter().map(|v| v.as_deref()))),
            ],
        )
        .unwrap()
    };

    let batches = [
        // RG 0: Inf linestring in geom (omits bbox -> fail closed); points in geog ([1])
        make_batch(
            [0, 1],
            [Some(inf_line.clone()), Some(wkb_point_2d(true, 1.0, 1.0))],
            [
                Some(wkb_point_2d(true, 1.0, 1.0)),
                Some(wkb_point_2d(true, 2.0, 2.0)),
            ],
        ),
        // RG 1: wraparound multipoint in geom; linestring in geog ([2])
        make_batch(
            [2, 3],
            [Some(wrap_mp.clone()), Some(wkb_point_2d(true, 176.0, 0.0))],
            [Some(geog_line.clone()), Some(wkb_point_2d(true, 0.0, 60.0))],
        ),
        // RG 2: distant points in geom; GeometryCollection in geog ([7])
        make_batch(
            [4, 5],
            [
                Some(wkb_point_2d(true, 50.0, 50.0)),
                Some(wkb_point_2d(true, 51.0, 51.0)),
            ],
            [Some(geog_gc.clone()), Some(wkb_point_2d(true, 6.0, 6.0))],
        ),
    ];

    // Custom Geography accumulator computing vertex bounds for tests so we can
    // exercise point-only vs line/GC/unknown Geography pruning behavior.
    let opts = WriteOptions::new()
        .with_max_row_group_rows(Some(2))
        .with_geo_stats(|descr: &ColumnDescriptor| match descr.logical_type() {
            Some(LogicalType::Geometry(_) | LogicalType::Geography(_)) => {
                Some(Box::new(WkbGeometryBounder::new()) as Box<dyn GeoStatsAccumulator>)
            }
            _ => None,
        });
    let mut buf = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut buf, Arc::clone(&schema), opts).unwrap();
    for b in &batches {
        writer.write(b).unwrap();
    }
    writer.finish().unwrap();
    let bytes = Bytes::from(buf);

    // 1. Verify ±Inf linestring omitted bbox in RG 0 and fails closed on read.
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    let geom_conv = StatisticsConverter::for_name(&file, "geom").unwrap();
    let geom_stats = geom_conv
        .row_group_geospatial_statistics(&[0, 1, 2])
        .unwrap();
    assert!(
        geom_stats[0].as_ref().and_then(|s| s.bbox()).is_none(),
        "+Inf ordinate must omit chunk bbox"
    );
    let far_q = BoundingBox::new(100.0, 110.0, -5.0, 5.0);
    // Row 0 (+Inf linestring) fails closed -> matches far_q; RG 1 & 2 are pruned.
    let got_inf = read_ids_reader(
        &file,
        &bytes,
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_filter(col("geom").bbox_intersects(far_q)),
    );
    assert_eq!(got_inf, vec![0]);

    // 2. Rewrite RG 1's geom bbox to a wraparound X box [170, -170] x [-1, 1] and test
    //    both non-wraparound and wraparound queries (disjoint interior gap, touch, hit).
    let wrapped_bytes = rewrite_footer(&bytes, |_, _, rgs| {
        rgs[1]
            .column_mut(1)
            .set_geospatial_statistics(Some(GeospatialStatistics::new(
                Some(BoundingBox::new(170.0, -170.0, -1.0, 1.0)),
                Some(vec![1, 4]),
            )));
    });
    let wrapped_file = ParquetFile::open(&wrapped_bytes, OpenOptions::default()).unwrap();

    // Disjoint interior gap (-160..160): RG 1 MUST be pruned!
    let gap_q = BoundingBox::new(-160.0, 160.0, -1.0, 1.0);
    assert_eq!(
        prune_row_groups_by_bbox(&wrapped_file, "geom", &gap_q, false).unwrap(),
        vec![true, false, false]
    );
    // Exact boundary touch at x = 170.0 and x = -170.0: RG 1 MUST be kept.
    assert_eq!(
        prune_row_groups_by_bbox(
            &wrapped_file,
            "geom",
            &BoundingBox::new(165.0, 170.0, -1.0, 1.0),
            false
        )
        .unwrap(),
        vec![true, true, false]
    );
    assert_eq!(
        prune_row_groups_by_bbox(
            &wrapped_file,
            "geom",
            &BoundingBox::new(-170.0, -165.0, -1.0, 1.0),
            false
        )
        .unwrap(),
        vec![true, true, false]
    );
    // Both chunk and query wraparound: [174, -174] matches wrap_mp + (176, 0).
    let both_wrap_q = BoundingBox::new(174.0, -174.0, -1.0, 1.0);
    assert_eq!(
        prune_row_groups_by_bbox(&wrapped_file, "geom", &both_wrap_q, false).unwrap(),
        vec![true, true, false]
    );
    let got_wrap = read_ids_reader(
        &wrapped_file,
        &wrapped_bytes,
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_filter(col("geom").bbox_intersects(both_wrap_q)),
    );
    assert_eq!(got_wrap, vec![0, 2, 3]);

    // 3. DynamicPredicateSource pushing BboxIntersects triggers SkipReason::DynamicFilterPruned.
    #[derive(Debug)]
    struct DynBbox {
        pred: ValuePredicate,
    }
    impl DynamicPredicateSource for DynBbox {
        fn snapshot(&self) -> par1_arrow::reader::PredicateSnapshot {
            par1_arrow::reader::PredicateSnapshot::new(1, Some(self.pred.clone()))
        }
    }
    let dyn_source = Arc::new(DynBbox {
        pred: ValuePredicate::BboxIntersects(BoundingBox::new(49.0, 52.0, 49.0, 52.0)),
    });
    let counting = CountingSource::new(bytes.clone());
    let (dyn_batches, dyn_skips) = run_arrow_scan(
        file.scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(ScanFilter::dynamic(col("geom"), dyn_source)),
        )
        .unwrap(),
        &counting,
    );
    assert_eq!(collect_ids(&dyn_batches), vec![0, 4, 5]);
    assert_eq!(dyn_skips, vec![(1, SkipReason::DynamicFilterPruned)]);

    // 4. Geography soundness parity:
    //    - Both prune_row_groups_by_bbox and ScanFilter::Pred prune ONLY RG 0 (point-only [1]),
    //      while failing closed on RG 1 (contains linestring [2]) and RG 2 (contains
    //      GeometryCollection [7]), preserving exact equality with unpruned evaluation!
    let geog_q = BoundingBox::new(80.0, 90.0, 10.0, 20.0);
    assert_eq!(
        prune_row_groups_by_bbox(&file, "geog", &geog_q, false).unwrap(),
        vec![false, true, true]
    );
    let counting = CountingSource::new(bytes.clone());
    let (geog_batches, geog_skips) = run_arrow_scan(
        file.scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geog").bbox_intersects(geog_q)),
        )
        .unwrap(),
        &counting,
    );
    let geog_unpruned = read_ids_reader(
        &file,
        &bytes,
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_pruning(no_pruning())
            .with_filter(col("geog").bbox_intersects(geog_q)),
    );
    assert_eq!(
        geog_skips,
        vec![(0, SkipReason::StatsPruned), (2, SkipReason::FilteredOut)],
        "only point-only Geography RG 0 should be StatsPruned; RG 2 decodes and filters out"
    );
    assert_eq!(collect_ids(&geog_batches), geog_unpruned);
    // Row 2 is a Geography linestring (fails closed -> matched); row 4 is a GC containing a point at (5,5) (does not match).
    assert_eq!(geog_unpruned, vec![2]);

    // Unknown geospatial_types (`None`) on Geography fails closed in ScanFilter::Pred too.
    let unknown_types_bytes = rewrite_footer(&bytes, |_, _, rgs| {
        rgs[0]
            .column_mut(2)
            .set_geospatial_statistics(Some(GeospatialStatistics::new(
                Some(BoundingBox::new(1.0, 2.0, 1.0, 2.0)),
                None,
            )));
    });
    let unknown_types_file =
        ParquetFile::open(&unknown_types_bytes, OpenOptions::default()).unwrap();
    let counting = CountingSource::new(unknown_types_bytes.clone());
    let (_, ut_skips) = run_arrow_scan(
        unknown_types_file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("geog").bbox_intersects(geog_q)),
            )
            .unwrap(),
        &counting,
    );
    assert!(
        !ut_skips
            .iter()
            .any(|(_, reason)| *reason == SkipReason::StatsPruned),
        "Geography with unknown geospatial_types must not be StatsPruned by ScanFilter::Pred, got {ut_skips:?}"
    );
}

// =========================================================================
// Test 3: rewrite_footer fail-closed matrix + non-compliant indexes +
//         omitted legacy Statistics with or_null()
// =========================================================================

#[test]
fn rewrite_footer_fail_closed_noncompliant_indexes_and_omitted_legacy_stats() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("geom", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("geog", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
    ]));

    let b0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![0, 1, 2])),
            Arc::new(BinaryArray::from_iter([
                Some(wkb_point_z(true, 0.0, 0.0, 10.0)),
                Some(wkb_point_z(true, 1.0, 1.0, 20.0)),
                None,
            ])),
            Arc::new(BinaryArray::from_iter([
                Some(wkb_point_2d(true, 0.0, 0.0)),
                Some(wkb_point_2d(true, 1.0, 1.0)),
                None,
            ])),
        ],
    )
    .unwrap();
    let b1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![3, 4, 5])),
            Arc::new(BinaryArray::from_iter([
                Some(wkb_point_z(true, 10.0, 10.0, 100.0)),
                Some(wkb_point_z(true, 11.0, 11.0, 110.0)),
                None,
            ])),
            Arc::new(BinaryArray::from_iter([
                Some(wkb_point_2d(true, 10.0, 10.0)),
                Some(wkb_point_2d(true, 11.0, 11.0)),
                None,
            ])),
        ],
    )
    .unwrap();

    let mut buf = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut buf,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_statistics(StatisticsLevel::Page)
            .with_bloom_filter(Some(par1_arrow::writer::BloomFilterOptions::new())),
    )
    .unwrap();
    writer.write(&b0).unwrap();
    writer.flush_row_group().unwrap();
    writer.write(&b1).unwrap();
    writer.flush_row_group().unwrap();
    writer.finish().unwrap();
    let base = Bytes::from(buf);

    let q_rg0 = BoundingBox::new(-1.0, 2.0, -1.0, 2.0);
    let q_rg0_z = BoundingBox::new(-1.0, 2.0, -1.0, 2.0).with_z_range(50.0, 60.0);

    // 1. Corrupt/missing/NaN/Inf/inverted-Y bboxes on RG 1 fail closed (RG 1 kept, never dropped).
    let hostile_geom_stats: Vec<(&str, Option<GeospatialStatistics>)> = vec![
        ("missing_geo_stats", None),
        (
            "bbox_none_only_types",
            Some(GeospatialStatistics::new(None, Some(vec![1001]))),
        ),
        (
            "nan_xmin",
            Some(GeospatialStatistics::new(
                Some(BoundingBox::new(f64::NAN, 11.0, 10.0, 11.0)),
                Some(vec![1001]),
            )),
        ),
        (
            "nan_ymax",
            Some(GeospatialStatistics::new(
                Some(BoundingBox::new(10.0, 11.0, 10.0, f64::NAN)),
                Some(vec![1001]),
            )),
        ),
        (
            "inf_xmin",
            Some(GeospatialStatistics::new(
                Some(BoundingBox::new(f64::NEG_INFINITY, 11.0, 10.0, 11.0)),
                Some(vec![1001]),
            )),
        ),
        (
            "inf_ymin",
            Some(GeospatialStatistics::new(
                Some(BoundingBox::new(10.0, 11.0, f64::INFINITY, 11.0)),
                Some(vec![1001]),
            )),
        ),
        (
            "inverted_y",
            Some(GeospatialStatistics::new(
                Some(BoundingBox::new(10.0, 11.0, 12.0, 10.0)),
                Some(vec![1001]),
            )),
        ),
    ];

    for (label, stats) in hostile_geom_stats {
        let mutated = rewrite_footer(&base, |_, _, rgs| {
            rgs[1].column_mut(1).set_geospatial_statistics(stats);
        });
        let file = ParquetFile::open(&mutated, OpenOptions::default()).unwrap();
        assert_eq!(
            prune_row_groups_by_bbox(&file, "geom", &q_rg0, false).unwrap(),
            vec![true, true],
            "{label}: hostile RG 1 must fail closed"
        );
        // End-to-end scan still yields exact row-level results [0, 1].
        let got = read_ids_reader(
            &file,
            &mutated,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(q_rg0)),
        );
        assert_eq!(got, vec![0, 1], "{label}");
    }

    // 2. Corrupt Z range (inverted zmin > zmax and NaN zmin): 3D query fails closed on Z
    //    for RG 0 (overlapping XY), while disjoint XY on RG 1 still prunes RG 1!
    for (zmin, zmax) in [(30.0, 10.0), (f64::NAN, 20.0)] {
        let mutated = rewrite_footer(&base, |_, _, rgs| {
            rgs[0]
                .column_mut(1)
                .set_geospatial_statistics(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(0.0, 1.0, 0.0, 1.0).with_z_range(zmin, zmax)),
                    Some(vec![1001]),
                )));
        });
        let file = ParquetFile::open(&mutated, OpenOptions::default()).unwrap();
        assert_eq!(
            prune_row_groups_by_bbox(&file, "geom", &q_rg0_z, false).unwrap(),
            vec![true, false]
        );
    }

    // 3. Out-of-range Geography bbox (y < -90 or x > 180) fails closed.
    for bad_geog_bbox in [
        BoundingBox::new(10.0, 11.0, -91.0, 11.0),
        BoundingBox::new(10.0, 181.0, 10.0, 11.0),
    ] {
        let mutated = rewrite_footer(&base, |_, _, rgs| {
            rgs[1]
                .column_mut(2)
                .set_geospatial_statistics(Some(GeospatialStatistics::new(
                    Some(bad_geog_bbox),
                    Some(vec![1]),
                )));
        });
        let file = ParquetFile::open(&mutated, OpenOptions::default()).unwrap();
        assert_eq!(
            prune_row_groups_by_bbox(&file, "geog", &q_rg0, false).unwrap(),
            vec![true, true]
        );
    }

    // 4. Non-compliant ColumnIndex + BloomFilter attached to a GEOMETRY column must never
    //    panic or falsely prune rows when page indexes & Bloom filters are enabled.
    let noncompliant = rewrite_footer(&base, |_, _, rgs| {
        // Point geom's column_index_offset/length to id's valid column index bytes (nonsense for WKB).
        let id_ci_off = rgs[0].column(0).column_index_offset();
        let id_ci_len = rgs[0].column(0).column_index_length();
        assert!(
            id_ci_off.is_some() && id_ci_len.is_some(),
            "id column must emit ColumnIndex for non-compliant injection test"
        );
        assert!(
            rgs[0].column(1).bloom_filter_offset().is_some(),
            "geom column must carry a Bloom filter for non-compliant Bloom test"
        );
        rgs[0].column_mut(1).set_column_index_offset(id_ci_off);
        rgs[0].column_mut(1).set_column_index_length(id_ci_len);
    });
    let nc_file = ParquetFile::open(
        &noncompliant,
        OpenOptions::new().with_page_index(par1_arrow::reader::PageIndexPolicy::Optional),
    )
    .unwrap();
    let got_nc = read_ids_reader(
        &nc_file,
        &noncompliant,
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_filter(col("geom").bbox_intersects(q_rg0)),
    );
    assert_eq!(got_nc, vec![0, 1]);

    // 5. Omitted legacy `Statistics` (arrow-cpp/pyarrow style) with `GeospatialStatistics` present:
    //    - `!or_null()` STILL prunes disjoint RG 1!
    //    - `or_null()` MUST NOT prune RG 1 because null_count is unknown (preserves row 5 NULL!).
    let no_legacy_stats = rewrite_footer(&base, |_, _, rgs| {
        for rg in rgs.iter_mut() {
            rg.column_mut(1).set_statistics(None);
        }
    });
    let nls_file = ParquetFile::open(&no_legacy_stats, OpenOptions::default()).unwrap();
    assert_eq!(
        prune_row_groups_by_bbox(&nls_file, "geom", &q_rg0, false).unwrap(),
        vec![true, false]
    );
    assert_eq!(
        prune_row_groups_by_bbox(&nls_file, "geom", &q_rg0, true).unwrap(),
        vec![true, true],
        "unknown null_count must keep disjoint RG under or_null()"
    );
    let counting = CountingSource::new(no_legacy_stats.clone());
    let (batches_no_null, skips_no_null) = run_arrow_scan(
        nls_file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("geom").bbox_intersects(q_rg0)),
            )
            .unwrap(),
        &counting,
    );
    assert_eq!(collect_ids(&batches_no_null), vec![0, 1]);
    assert_eq!(skips_no_null, vec![(1, SkipReason::StatsPruned)]);

    let got_or_null = read_ids_reader(
        &nls_file,
        &no_legacy_stats,
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_filter(col("geom").bbox_intersects(q_rg0).or_null()),
    );
    assert_eq!(got_or_null, vec![0, 1, 2, 5]);
}

// =========================================================================
// Test 4: Bidirectional wire interop with `parquet` 60.2.0
// =========================================================================

#[test]
fn zero_row_group_kv_metadata_crs_escaping_noncompliant_indexes_and_hostile_metadata() {
    use arrow_array::ArrayRef;
    use par1_arrow::reader::{PageIndexPolicy, SchemaOptions};
    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnIndexBuilder, PARQUET_MAGIC, encode_column_index, locate_footer,
    };
    use par1_format::schema::{GroupType, PrimitiveType};
    use par1_format::statistics::{MinMaxEncoding, StatValue, Statistics};
    use par1_format::thrift::{Decoder, ElementType, FieldType};
    use par1_format::types::{BoundaryOrder, EdgeInterpolationAlgorithm, PhysicalType, Repetition};

    let pt = wkb_point_2d(true, 1.5, 2.5);

    // 1. 0-row-group geospatial file preserves geoarrow.wkb, prunes to [], and scans 0 rows.
    let empty_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Binary, true).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("gg", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
    ]));
    let mut empty_buf = Vec::new();
    let empty_w = ParquetWriter::try_new_with(
        &mut empty_buf,
        empty_schema,
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    empty_w.finish().unwrap();
    let empty_bytes = Bytes::from(empty_buf);
    let f_empty = ParquetFile::open(&empty_bytes, OpenOptions::default()).unwrap();
    assert_eq!(f_empty.num_row_groups(), 0);
    for idx in [0, 1] {
        assert_eq!(
            f_empty
                .arrow_schema()
                .field(idx)
                .metadata()
                .get(ARROW_EXTENSION_NAME_KEY)
                .map(String::as_str),
            Some(GEOARROW_WKB_EXTENSION_NAME)
        );
    }
    let q_any = BoundingBox::new(0.0, 10.0, 0.0, 10.0);
    assert_eq!(
        prune_row_groups_by_bbox(&f_empty, "g", &q_any, false).unwrap(),
        Vec::<bool>::new()
    );
    assert_eq!(
        prune_row_groups_by_bbox(&f_empty, "gg", &q_any, false).unwrap(),
        Vec::<bool>::new()
    );
    let empty_rows: usize = f_empty
        .scan(ScanOptions::new().with_filter(col("g").bbox_intersects(q_any)))
        .unwrap()
        .into_reader(empty_bytes)
        .map(|b| b.unwrap().num_rows())
        .sum();
    assert_eq!(empty_rows, 0);

    // 2. GeoParquet `"geo"` file KV metadata is ignored on unannotated BYTE_ARRAY and does not
    //    collide with top-level non-WKB Binary sharing a name with nested `s.g` (GEOMETRY).
    let s_fields = Fields::from(vec![
        Field::new("g", DataType::Binary, false).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    ]);
    let collide_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Binary, false),
        Field::new("s", DataType::Struct(s_fields.clone()), false),
    ]));
    let non_wkb = [0xDEu8, 0xAD, 0xBE, 0xEF];
    let collide_batch = RecordBatch::try_new(
        Arc::clone(&collide_schema),
        vec![
            Arc::new(BinaryArray::from_iter_values([&non_wkb[..]])),
            Arc::new(StructArray::new(
                s_fields,
                vec![Arc::new(BinaryArray::from_iter_values([&pt])) as ArrayRef],
                None,
            )),
        ],
    )
    .unwrap();
    let geo_kv = r#"{"version":"1.1.0","primary_column":"g","columns":{"g":{"encoding":"WKB","geometry_types":[],"edges":"spherical"}}}"#;
    let mut collide_buf = Vec::new();
    let mut collide_w = ParquetWriter::try_new_with(
        &mut collide_buf,
        collide_schema,
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_metadata("geo", Some(geo_kv.to_owned())),
    )
    .unwrap();
    collide_w.write(&collide_batch).unwrap();
    collide_w.finish().unwrap();
    let collide_bytes = Bytes::from(collide_buf);
    let f_col = ParquetFile::open(&collide_bytes, OpenOptions::default()).unwrap();
    assert!(
        !f_col
            .arrow_schema()
            .field(0)
            .metadata()
            .contains_key(ARROW_EXTENSION_NAME_KEY)
    );
    assert!(matches!(
        f_col
            .scan(ScanOptions::new().with_filter(col("g").bbox_intersects(q_any)))
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let collide_batches: Vec<RecordBatch> = f_col
        .scan(ScanOptions::new())
        .unwrap()
        .into_reader(collide_bytes)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(
        collide_batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap()
            .value(0),
        &non_wkb
    );

    // 3. Opaque / WKT2 / embedded-quote CRS strings round-trip verbatim through Parquet footer
    //    and JSON-escaped geoarrow.wkb metadata, and binary_as_string=true keeps native WKB binary.
    let wkt2 = r#"GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563]],CS[ellipsoidal,2],AXIS["lon",east],AXIS["lat",north]]"#;
    let wkt2_json = format!(r#"{{"crs":"{}"}}"#, wkt2.replace('"', r#"\""#));
    for (crs_str, meta_json) in [
        (r#"custom"crs"#, r#"{"crs":"custom\"crs"}"#.to_owned()),
        (
            r#"GEOGCRS["unterminated"#,
            r#"{"crs":"GEOGCRS[\"unterminated"}"#.to_owned(),
        ),
        (wkt2, wkt2_json),
    ] {
        let s = Arc::new(Schema::new(vec![
            Field::new("g", DataType::Binary, false).with_metadata(geo_meta(&meta_json)),
        ]));
        let b = RecordBatch::try_new(
            Arc::clone(&s),
            vec![Arc::new(BinaryArray::from_iter_values([&pt]))],
        )
        .unwrap();
        let mut buf = Vec::new();
        let mut w = ParquetWriter::try_new_with(
            &mut buf,
            s,
            WriteOptions::new().with_embed_arrow_schema(false),
        )
        .unwrap();
        w.write(&b).unwrap();
        w.finish().unwrap();
        let bytes = Bytes::from(buf);
        let dec = decode_footer(&bytes, &MetadataOptions::new()).unwrap();
        assert_eq!(
            dec.schema().column(0).logical_type(),
            Some(&LogicalType::geometry(Some(crs_str.to_owned())))
        );
        let f = ParquetFile::open(
            &bytes,
            OpenOptions::new().with_schema(SchemaOptions::new().with_binary_as_string(true)),
        )
        .unwrap();
        assert_eq!(f.arrow_schema().field(0).data_type(), &DataType::Binary);
        assert_eq!(
            f.arrow_schema()
                .field(0)
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(meta_json.as_str())
        );
        let batches: Vec<RecordBatch> = f
            .scan(ScanOptions::new())
            .unwrap()
            .into_reader(bytes)
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<BinaryArray>()
                .unwrap()
                .value(0),
            pt.as_slice()
        );
    }

    // 4. Raw Thrift-patched GeographyType.algorithm = 99 (_Unknown(99)) decodes in par1-format
    //    and errors in ParquetFile::open for both use_embedded_arrow_schema = true and false.
    let pq_alg = SchemaDescriptor::new(
        GroupType::builder("arrow_schema")
            .with_fields(vec![
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(LogicalType::geography(
                        None,
                        Some(EdgeInterpolationAlgorithm::KARNEY),
                    ))
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let alg_arrow = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"karney"}"#)),
    ]));
    let alg_batch = RecordBatch::try_new(
        Arc::clone(&alg_arrow),
        vec![Arc::new(BinaryArray::from_iter_values([&pt]))],
    )
    .unwrap();
    let mut alg_buf = Vec::new();
    let mut alg_w = ParquetWriter::try_new_with(
        &mut alg_buf,
        alg_arrow,
        WriteOptions::new()
            .with_embed_arrow_schema(true)
            .with_parquet_schema(pq_alg),
    )
    .unwrap();
    alg_w.write(&alg_batch).unwrap();
    alg_w.finish().unwrap();

    let loc_alg = locate_footer(&alg_buf, alg_buf.len() as u64).unwrap();
    let body_alg = loc_alg.metadata_in(&alg_buf).unwrap();
    let (alg_start, alg_end) = {
        let mut r = Decoder::new(body_alg);
        let mut last_fm = 0i16;
        let mut found = None;
        while let Some(f) = r.next_field(&mut last_fm).unwrap() {
            if f.id == 2 && f.ty == FieldType::List {
                let n = r
                    .list_header()
                    .unwrap()
                    .expect(ElementType::Struct)
                    .unwrap();
                for _ in 0..n {
                    let mut name = String::new();
                    let mut span = None;
                    let mut last_se = 0i16;
                    while let Some(sf) = r.next_field(&mut last_se).unwrap() {
                        match (sf.id, sf.ty) {
                            (4, FieldType::Binary) => r.string().unwrap().clone_into(&mut name),
                            (10, FieldType::Struct) => {
                                let mut last_lt = 0i16;
                                while let Some(lf) = r.next_field(&mut last_lt).unwrap() {
                                    if lf.id == 18 && lf.ty == FieldType::Struct {
                                        let mut last_g = 0i16;
                                        while let Some(gf) = r.next_field(&mut last_g).unwrap() {
                                            if gf.id == 2 && gf.ty == FieldType::I32 {
                                                let s = body_alg.len() - r.remaining();
                                                let _ = r.i32().unwrap();
                                                let e = body_alg.len() - r.remaining();
                                                span = Some((s, e));
                                            } else {
                                                r.skip(gf.ty).unwrap();
                                            }
                                        }
                                    } else {
                                        r.skip(lf.ty).unwrap();
                                    }
                                }
                            }
                            _ => r.skip(sf.ty).unwrap(),
                        }
                    }
                    if name == "g" {
                        found = span;
                        break;
                    }
                }
                break;
            }
            r.skip(f.ty).unwrap();
        }
        found.expect("geography algorithm field span")
    };
    assert_eq!(&body_alg[alg_start..alg_end], &[8u8]); // KARNEY = 4 -> zigzag 8
    let mut patched_body = Vec::with_capacity(body_alg.len() + 1);
    patched_body.extend_from_slice(&body_alg[..alg_start]);
    patched_body.extend_from_slice(&[0xC6, 0x01]); // 99 -> zigzag 198
    patched_body.extend_from_slice(&body_alg[alg_end..]);
    let prefix_len = loc_alg.metadata_offset() as usize;
    let mut patched_alg = Vec::with_capacity(prefix_len + patched_body.len() + 8);
    patched_alg.extend_from_slice(&alg_buf[..prefix_len]);
    patched_alg.extend_from_slice(&patched_body);
    patched_alg.extend_from_slice(&(patched_body.len() as u32).to_le_bytes());
    patched_alg.extend_from_slice(PARQUET_MAGIC);
    let patched_alg = Bytes::from(patched_alg);

    let dec_alg = decode_footer(&patched_alg, &MetadataOptions::new()).unwrap();
    assert_eq!(
        dec_alg.schema().column(0).logical_type(),
        Some(&LogicalType::geography(
            None,
            Some(EdgeInterpolationAlgorithm::_Unknown(99))
        ))
    );
    for use_emb in [true, false] {
        let err = ParquetFile::open(
            &patched_alg,
            OpenOptions::new()
                .with_schema(SchemaOptions::new().with_use_embedded_arrow_schema(use_emb)),
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("Unknown edge interpolation algorithm: 99"),
            "use_emb={use_emb}: unexpected error on _Unknown(99): {err}"
        );
    }

    // 5. Non-compliant CurrentAndDeprecated min/max on GEOMETRY & GEOGRAPHY, PageIndexPolicy::Required
    //    with patched ColumnIndex + page_mins(0), all-NULL GEOGRAPHY is_not_null pruning, and
    //    omitted ColumnMetaData.statistics on REQUIRED GEOGRAPHY.
    let base_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g", DataType::Binary, false).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("gg", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
        Field::new("gg_opt", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
    ]));
    let pt_far = wkb_point_2d(true, 50.0, 50.0);
    let mut base_buf = Vec::new();
    let mut base_w = ParquetWriter::try_new_with(
        &mut base_buf,
        Arc::clone(&base_schema),
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    base_w
        .write(
            &RecordBatch::try_new(
                Arc::clone(&base_schema),
                vec![
                    Arc::new(Int64Array::from(vec![1i64])),
                    Arc::new(BinaryArray::from_iter_values([&pt])),
                    Arc::new(BinaryArray::from_iter_values([&pt])),
                    Arc::new(BinaryArray::from_iter([None::<&[u8]>])),
                ],
            )
            .unwrap(),
        )
        .unwrap();
    base_w.flush_row_group().unwrap();
    base_w
        .write(
            &RecordBatch::try_new(
                Arc::clone(&base_schema),
                vec![
                    Arc::new(Int64Array::from(vec![2i64])),
                    Arc::new(BinaryArray::from_iter_values([&pt_far])),
                    Arc::new(BinaryArray::from_iter_values([&pt_far])),
                    Arc::new(BinaryArray::from_iter([Some(pt_far.as_slice())])),
                ],
            )
            .unwrap(),
        )
        .unwrap();
    base_w.flush_row_group().unwrap();
    base_w.finish().unwrap();
    let base_bytes = Bytes::from(base_buf);

    // Patch modern CurrentAndDeprecated min_value/max_value on g & gg and non-null ColumnIndex on g.
    let loc_base = locate_footer(&base_bytes, base_bytes.len() as u64).unwrap();
    let ci_prefix_len = loc_base.metadata_offset() as usize;
    let mut ci_b = ColumnIndexBuilder::new(PhysicalType::BYTE_ARRAY);
    ci_b.append(false, &pt, &pt, Some(0), None);
    ci_b.set_boundary_order(BoundaryOrder::UNORDERED);
    let mut ci_bytes = Vec::new();
    encode_column_index(&mut ci_bytes, &ci_b.build().unwrap()).unwrap();

    let dec_base = decode_footer(&base_bytes, &MetadataOptions::new()).unwrap();
    let mut ci_rgs = dec_base.row_groups().to_vec();
    let fake_stats = Statistics::new(Some(StatValue::new(&pt)), Some(StatValue::new(&pt)))
        .with_null_count(Some(0))
        .with_min_max_encoding(MinMaxEncoding::CurrentAndDeprecated);
    ci_rgs[0]
        .column_mut(1)
        .set_statistics(Some(fake_stats.clone()));
    ci_rgs[0].column_mut(2).set_statistics(Some(fake_stats));
    ci_rgs[0]
        .column_mut(1)
        .set_column_index_offset(Some(ci_prefix_len as i64));
    ci_rgs[0]
        .column_mut(1)
        .set_column_index_length(Some(i32::try_from(ci_bytes.len()).unwrap()));
    let mut with_ci = Vec::with_capacity(ci_prefix_len + ci_bytes.len() + 512);
    with_ci.extend_from_slice(&base_bytes[..ci_prefix_len]);
    with_ci.extend_from_slice(&ci_bytes);
    encode_footer(
        &mut with_ci,
        dec_base.properties(),
        dec_base.schema(),
        &ci_rgs,
        true,
    )
    .unwrap();
    let with_ci = Bytes::from(with_ci);

    let f_ci = ParquetFile::open(
        &with_ci,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    for name in ["g", "gg"] {
        let conv = StatisticsConverter::for_name(&f_ci, name).unwrap();
        assert!(!conv.min_max_trusted(), "{name} must not trust min/max");
        assert!(conv.row_group_mins(&[0]).unwrap().is_null(0));
    }
    let page_mins = StatisticsConverter::for_name(&f_ci, "g")
        .unwrap()
        .page_mins(0)
        .unwrap()
        .expect("ColumnIndex was attached and loaded under Required");
    assert_eq!(page_mins.len(), 1);
    assert!(page_mins.is_null(0));

    // All-NULL optional GEOGRAPHY skips RG 0 under is_not_null() with StatsPruned.
    let (nn_batches, nn_skips) = run_arrow_scan(
        f_ci.scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("gg_opt").is_not_null()),
        )
        .unwrap(),
        &with_ci,
    );
    assert_eq!(collect_ids(&nn_batches), vec![2]);
    assert_eq!(nn_skips, vec![(0, SkipReason::StatsPruned)]);

    // Omitted ColumnMetaData.statistics on REQUIRED GEOGRAPHY with custom bbox still prunes RG 0.
    let no_stats_geog = rewrite_footer(&base_bytes, |_, _, rgs| {
        rgs[0].column_mut(2).set_statistics(None);
        rgs[0]
            .column_mut(2)
            .set_geospatial_statistics(Some(GeospatialStatistics::new(
                Some(BoundingBox::new(1.5, 1.5, 2.5, 2.5)),
                Some(vec![1]),
            )));
        rgs[1].column_mut(2).set_statistics(None);
        rgs[1]
            .column_mut(2)
            .set_geospatial_statistics(Some(GeospatialStatistics::new(
                Some(BoundingBox::new(50.0, 50.0, 50.0, 50.0)),
                Some(vec![1]),
            )));
    });
    let f_nsg = ParquetFile::open(&no_stats_geog, OpenOptions::default()).unwrap();
    let q_far = BoundingBox::new(45.0, 55.0, 45.0, 55.0);
    assert_eq!(
        prune_row_groups_by_bbox(&f_nsg, "gg", &q_far, false).unwrap(),
        vec![false, true]
    );
    let (nsg_batches, nsg_skips) = run_arrow_scan(
        f_nsg
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("gg").bbox_intersects(q_far)),
            )
            .unwrap(),
        &no_stats_geog,
    );
    assert_eq!(collect_ids(&nsg_batches), vec![2]);
    assert_eq!(nsg_skips, vec![(0, SkipReason::StatsPruned)]);

    // 6. Unknown/negative/duplicate geospatial_types decode verbatim and fail closed on wrapped/geography
    //    pruning, and duplicate [1, 1] with bbox=None over empty collections scans cleanly.
    for codes in [
        vec![0],
        vec![-1001],
        vec![8],
        vec![4001],
        vec![9999],
        vec![1, 1, 2],
    ] {
        let patched = rewrite_footer(&base_bytes, |_, _, rgs| {
            // Set wrapped X on GEOMETRY and normal bbox on GEOGRAPHY with unknown/non-point codes.
            rgs[0]
                .column_mut(1)
                .set_geospatial_statistics(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(170.0, -170.0, 0.0, 10.0)),
                    Some(codes.clone()),
                )));
            rgs[0]
                .column_mut(2)
                .set_geospatial_statistics(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(1.5, 1.5, 2.5, 2.5)),
                    Some(codes.clone()),
                )));
        });
        let dec = decode_footer(&patched, &MetadataOptions::new()).unwrap();
        assert_eq!(
            dec.row_group(0)
                .column(1)
                .geospatial_statistics()
                .unwrap()
                .geospatial_types(),
            Some(codes.as_slice())
        );
        let f = ParquetFile::open(&patched, OpenOptions::default()).unwrap();
        // Wrapped GEOMETRY with unknown/non-point types fails closed on gap query [0, 5]^2 -> finds row 1.
        let ids_g = read_ids_reader(
            &f,
            &patched,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("g").bbox_intersects(BoundingBox::new(0.0, 5.0, 0.0, 5.0))),
        );
        assert_eq!(ids_g, vec![1], "codes={codes:?}");
        // GEOGRAPHY with unknown/non-point types does not StatsPrune RG 0 even on disjoint query.
        let (_, skips_gg) = run_arrow_scan(
            f.scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("gg").bbox_intersects(q_far)),
            )
            .unwrap(),
            &patched,
        );
        assert!(
            !skips_gg.contains(&(0, SkipReason::StatsPruned)),
            "unknown/non-point GEOGRAPHY codes={codes:?} must not StatsPrune RG 0"
        );
    }

    // Duplicate geospatial_types = [1, 1] + bbox = None over empty collections.
    let empty_gc = wkb_collection(true, 7, &[]);
    let empty_gc_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g", DataType::Binary, false).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    ]));
    let mut egc_buf = Vec::new();
    let mut egc_w = ParquetWriter::try_new_with(
        &mut egc_buf,
        Arc::clone(&empty_gc_schema),
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    egc_w
        .write(
            &RecordBatch::try_new(
                empty_gc_schema,
                vec![
                    Arc::new(Int64Array::from(vec![1i64])),
                    Arc::new(BinaryArray::from_iter_values([&empty_gc])),
                ],
            )
            .unwrap(),
        )
        .unwrap();
    egc_w.finish().unwrap();
    let egc_bytes = rewrite_footer(&Bytes::from(egc_buf), |_, _, rgs| {
        rgs[0]
            .column_mut(1)
            .set_geospatial_statistics(Some(GeospatialStatistics::new(None, Some(vec![1, 1]))));
    });
    let f_egc = ParquetFile::open(&egc_bytes, OpenOptions::default()).unwrap();
    assert_eq!(
        decode_footer(&egc_bytes, &MetadataOptions::new())
            .unwrap()
            .row_group(0)
            .column(1)
            .geospatial_statistics()
            .unwrap()
            .geospatial_types(),
        Some(&[1, 1][..])
    );
    assert!(
        read_ids_reader(
            &f_egc,
            &egc_bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("g").bbox_intersects(q_any)),
        )
        .is_empty()
    );

    // 7. End-to-end GEOGRAPHY scan with actual out-of-range WKB points fails closed and keeps all rows.
    let oor_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("gg", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
    ]));
    let oor_batch = RecordBatch::try_new(
        Arc::clone(&oor_schema),
        vec![
            Arc::new(Int64Array::from(vec![1i64, 2, 3])),
            Arc::new(BinaryArray::from_iter_values([
                wkb_point_2d(true, 517.25, 2.0),
                wkb_point_2d(true, 200.0, 0.0),
                wkb_point_2d(true, 0.0, 95.0),
            ])),
        ],
    )
    .unwrap();
    let mut oor_buf = Vec::new();
    let mut oor_w = ParquetWriter::try_new_with(
        &mut oor_buf,
        oor_schema,
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    oor_w.write(&oor_batch).unwrap();
    oor_w.finish().unwrap();
    let oor_bytes = rewrite_footer(&Bytes::from(oor_buf), |_, _, rgs| {
        rgs[0]
            .column_mut(1)
            .set_geospatial_statistics(Some(GeospatialStatistics::new(
                Some(BoundingBox::new(0.0, 517.25, 0.0, 95.0)),
                Some(vec![1]),
            )));
    });
    let f_oor = ParquetFile::open(&oor_bytes, OpenOptions::default()).unwrap();
    let q_oor = BoundingBox::new(0.0, 180.0, 0.0, 10.0);
    assert_eq!(
        prune_row_groups_by_bbox(&f_oor, "gg", &q_oor, false).unwrap(),
        vec![true]
    );
    assert_eq!(
        read_ids_reader(
            &f_oor,
            &oor_bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("gg").bbox_intersects(q_oor))
                .with_pruning(PruningOptions::ALL),
        ),
        vec![1, 2, 3]
    );
    assert_eq!(
        read_ids_reader(
            &f_oor,
            &oor_bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("gg").bbox_intersects(q_oor))
                .with_pruning(no_pruning()),
        ),
        vec![1, 2, 3]
    );
}
