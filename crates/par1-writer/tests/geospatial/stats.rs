//! `GeospatialStatistics` encoding, edge-case, nested, and custom accumulator tests.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use par1_format::metadata::{MetadataOptions, decode_footer};
use par1_format::types::{
    ColumnOrder, EdgeInterpolationAlgorithm, Encoding, LogicalType, PageType, SortOrder,
};
use par1_ir::buffer::IrBuf;
use par1_ir::column::IrColumn;
use par1_ir::schema::{BinaryLayout, DictKey, IrField, IrMap, IrSchema, IrType};
use par1_ir::{IrBatch, Offsets};
use par1_writer::geospatial::{
    BoundingBox, GeoStatsAccumulator, GeospatialStatistics, WkbGeometryBounder,
};
use par1_writer::{
    AsyncParquetWriter, ColumnDescriptor, ColumnOptions, DataPageVersion, IrColumnInput,
    ParquetWriter, StatisticsLevel, WriteOptions, shred_column,
};
use parquet::basic::{
    EdgeInterpolationAlgorithm as PqAlg, GeographyType as PqGeographyType,
    GeometryType as PqGeometryType, LogicalType as PqLogicalType,
};
use parquet::file::reader::{FileReader, SerializedFileReader};

use super::helpers::*;

#[test]
fn all_byte_array_encodings_and_page_versions_produce_identical_geospatial_stats() {
    let schema = Arc::new(IrSchema::new(vec![IrField::new(
        "geom",
        IrType::geometry(Some("EPSG:3857".to_string())),
        true,
    )]));

    // Build rows designed to exercise:
    // - first 40 rows: low cardinality (2 distinct points) so dictionary fits and flushes page(s)
    // - remaining rows: unique geometries (XY, XYZ, XYM, XYZM, BE/LE, empty, NaN, GeometryCollection)
    //   forcing dictionary fallback mid-chunk when dictionary_page_bytes is small.
    let mut owned: Vec<Option<Vec<u8>>> = Vec::new();
    let p_a = wkb_point_2d(true, -10.5, 4.25);
    let p_b = wkb_point_2d(false, 12.0, -3.5);
    for i in 0..40 {
        if i % 5 == 0 {
            owned.push(None);
        } else if i % 2 == 0 {
            owned.push(Some(p_a.clone()));
        } else {
            owned.push(Some(p_b.clone()));
        }
    }
    owned.push(Some(wkb_point_z(true, 0.0, 1.0, -50.0)));
    owned.push(Some(wkb_point_m(false, 2.0, 3.0, 100.0)));
    owned.push(Some(wkb_point_zm(true, 5.0, -20.0, 75.5, -2.25)));
    owned.push(Some(wkb_linestring_2d(true, &[]))); // empty linestring: code 2, no coords
    owned.push(Some(wkb_point_2d(true, f64::NAN, f64::NAN))); // empty point: code 1, no coords
    owned.push(Some(wkb_geometry_collection(
        true,
        &[
            wkb_point_2d(false, -100.0, 80.0),
            wkb_polygon_2d(
                true,
                &[&[(0.0, 0.0), (200.0, 0.0), (200.0, 1.0), (0.0, 0.0)]],
            ),
        ],
    )));
    for i in 0..80 {
        let x = i as f64 * 0.5;
        let y = -(i as f64) * 0.25;
        owned.push(if i % 7 == 0 {
            None
        } else {
            Some(wkb_point_2d(i % 2 == 0, x, y))
        });
    }

    let refs: Vec<Option<&[u8]>> = owned.iter().map(|v| v.as_deref()).collect();
    let expected_nulls = refs.iter().filter(|v| v.is_none()).count() as u64;
    let batch = IrBatch::try_new(Arc::clone(&schema), vec![binary_col(&refs)], refs.len()).unwrap();

    // Expected bounds:
    // X: min -100.0 (in collection), max 200.0 (polygon in collection)
    // Y: min -20.0 (point_zm), max 80.0 (in collection)
    // Z: min -50.0 (point_z), max 75.5 (point_zm)
    // M: min -2.25 (point_zm), max 100.0 (point_m)
    // Top-level ISO types: 1, 2, 7, 1001, 2001, 3001 (child polygon code 3 is NOT top-level!)
    let expected_geo = GeospatialStatistics::new(
        Some(
            BoundingBox::new(-100.0, 200.0, -20.0, 80.0)
                .with_z_range(-50.0, 75.5)
                .with_m_range(-2.25, 100.0),
        ),
        Some(vec![1, 2, 7, 1001, 2001, 3001]),
    );

    enum Mode {
        DictKept,
        DictFallback(Encoding),
        Direct(Encoding),
    }

    let modes = [
        Mode::DictKept,
        Mode::DictFallback(Encoding::PLAIN),
        Mode::DictFallback(Encoding::DELTA_LENGTH_BYTE_ARRAY),
        Mode::DictFallback(Encoding::DELTA_BYTE_ARRAY),
        Mode::Direct(Encoding::PLAIN),
        Mode::Direct(Encoding::DELTA_LENGTH_BYTE_ARRAY),
        Mode::Direct(Encoding::DELTA_BYTE_ARRAY),
    ];

    for version in [DataPageVersion::V1, DataPageVersion::V2] {
        for mode in &modes {
            let mut opts = WriteOptions::new()
                .with_data_page_version(version)
                .with_page_header_statistics(true)
                .with_row_group_distinct_counts(true);

            opts = match *mode {
                Mode::DictKept => opts
                    .with_dictionary(true)
                    .with_dictionary_page_bytes(1 << 20)
                    .with_data_page_rows(16),
                Mode::DictFallback(fb) => opts
                    .with_dictionary(true)
                    .with_dictionary_page_bytes(256)
                    .with_data_page_rows(10)
                    .with_encoding(fb),
                Mode::Direct(fb) => opts
                    .with_dictionary(false)
                    .with_data_page_rows(16)
                    .with_encoding(fb),
            };

            let mut writer =
                ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();
            writer.write(&batch).unwrap();
            let (meta, bytes) = writer.finish_into_inner().unwrap();

            let expected_page_type = match version {
                DataPageVersion::V1 => PageType::DATA_PAGE,
                DataPageVersion::V2 => PageType::DATA_PAGE_V2,
            };
            let rg = &meta.footer().row_groups()[0];
            let col = rg.column(0);
            let enc_stats = col.encoding_stats().unwrap();

            // Verify the intended encoding path actually fired.
            match *mode {
                Mode::DictKept => {
                    assert!(col.dictionary_page_offset().is_some());
                    assert!(enc_stats.iter().any(|s| s.page_type() == expected_page_type
                        && s.encoding() == Encoding::RLE_DICTIONARY));
                    assert!(
                        enc_stats
                            .iter()
                            .all(|s| s.page_type() == PageType::DICTIONARY_PAGE
                                || s.encoding() == Encoding::RLE_DICTIONARY)
                    );
                }
                Mode::Direct(fb) => {
                    assert!(col.dictionary_page_offset().is_none());
                    assert!(
                        enc_stats
                            .iter()
                            .any(|s| s.page_type() == expected_page_type && s.encoding() == fb)
                    );
                }
                Mode::DictFallback(fb) => {
                    assert!(col.dictionary_page_offset().is_some());
                    assert!(
                        enc_stats.iter().any(|s| s.page_type() == expected_page_type
                            && s.encoding() == Encoding::RLE_DICTIONARY),
                        "expected RLE_DICTIONARY page before fallback: {enc_stats:?}"
                    );
                    assert!(
                        enc_stats
                            .iter()
                            .any(|s| s.page_type() == expected_page_type && s.encoding() == fb),
                        "expected fallback {fb:?} page after dictionary limit: {enc_stats:?}"
                    );
                }
            }

            // Check in-memory and re-decoded footer metadata.
            assert_eq!(col.geospatial_statistics(), Some(&expected_geo));
            let stats = col.statistics().expect("null-only statistics must exist");
            assert_eq!(stats.min_bytes(), None);
            assert_eq!(stats.max_bytes(), None);
            assert_eq!(stats.raw_min_is_exact(), None);
            assert_eq!(stats.raw_max_is_exact(), None);
            assert_eq!(stats.null_count(), Some(expected_nulls));
            assert!(stats.distinct_count().is_some());
            assert_eq!(col.column_index_offset(), None);
            assert!(col.offset_index_offset().is_some());
            assert!(meta.page_indexes().column_index(0, 0).is_none());
            assert!(meta.page_indexes().offset_index(0, 0).is_some());
            assert_eq!(
                meta.footer().properties().column_order(0),
                Some(ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNDEFINED))
            );

            // Re-decode footer from raw bytes and verify wire-level exactness flags are absent.
            let decoded = decode_footer(&bytes, &MetadataOptions::new()).unwrap();
            let decoded_col = decoded.row_groups()[0].column(0);
            assert_eq!(decoded_col.geospatial_statistics(), Some(&expected_geo));
            let decoded_stats = decoded_col.statistics().unwrap();
            assert_eq!(decoded_stats.min_bytes(), None);
            assert_eq!(decoded_stats.max_bytes(), None);
            assert_eq!(decoded_stats.raw_min_is_exact(), None);
            assert_eq!(decoded_stats.raw_max_is_exact(), None);
            assert_eq!(decoded_stats.null_count(), Some(expected_nulls));

            // Verify NO page-header statistics were emitted even with page_header_statistics(true).
            let start = col.start_offset() as usize;
            let len = col.total_compressed_size() as usize;
            assert_no_page_header_statistics(&bytes, start, len);

            // Verify parquet 60.2.0 read-back parity (schema, stats, geo_stats, values).
            assert_parquet_geo_parity(
                &bytes,
                0,
                0,
                Some(&expected_geo),
                Some(expected_nulls),
                true,
            );
            let pq_reader = SerializedFileReader::new(Bytes::copy_from_slice(&bytes)).unwrap();
            assert_eq!(
                pq_reader
                    .metadata()
                    .file_metadata()
                    .schema_descr()
                    .column(0)
                    .logical_type_ref(),
                Some(&PqLogicalType::Geometry(PqGeometryType {
                    crs: Some("EPSG:3857".to_string()),
                }))
            );
            assert_eq!(read_binary_column_via_parquet(&bytes), owned);
        }
    }
}

#[test]
fn edge_chunks_all_null_empty_nonfinite_poisoned_and_zero_row() {
    let schema = Arc::new(IrSchema::new(vec![IrField::new(
        "g",
        IrType::geometry(None),
        true,
    )]));
    let opts = WriteOptions::new()
        .with_data_page_rows(2)
        .with_page_header_statistics(true);

    let mut writer =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts.clone()).unwrap();

    // RG 0: all-null across multiple pages -> NO geo stats, NO ColumnIndex, null_count preserved.
    let rg0 = IrBatch::try_new(
        Arc::clone(&schema),
        vec![binary_col(&[None, None, None, None, None])],
        5,
    )
    .unwrap();
    writer.write(&rg0).unwrap();
    writer.flush_row_group().unwrap();

    // RG 1: empty geometries only -> bbox: None, geospatial_types: Some([1, 2]).
    let empty_pt = wkb_point_2d(true, f64::NAN, f64::NAN);
    let empty_ls = wkb_linestring_2d(true, &[]);
    let rg1 = IrBatch::try_new(
        Arc::clone(&schema),
        vec![binary_col(&[Some(&empty_pt), None, Some(&empty_ls)])],
        3,
    )
    .unwrap();
    writer.write(&rg1).unwrap();
    writer.flush_row_group().unwrap();

    // RG 2: ±Inf in X omits entire bbox while preserving geospatial_types.
    let inf_x = wkb_point_2d(true, f64::INFINITY, 5.0);
    let ok_pt = wkb_point_2d(true, 1.0, 2.0);
    let rg2 = IrBatch::try_new(
        Arc::clone(&schema),
        vec![binary_col(&[Some(&ok_pt), Some(&inf_x)])],
        2,
    )
    .unwrap();
    writer.write(&rg2).unwrap();
    writer.flush_row_group().unwrap();

    // RG 3: ±Inf in Z omits Z only, keeping XY bbox.
    let inf_z = wkb_point_z(true, 1.0, 2.0, f64::NEG_INFINITY);
    let ok_z = wkb_point_z(true, 3.0, 4.0, 10.0);
    let rg3 = IrBatch::try_new(
        Arc::clone(&schema),
        vec![binary_col(&[Some(&inf_z), Some(&ok_z)])],
        2,
    )
    .unwrap();
    writer.write(&rg3).unwrap();
    writer.flush_row_group().unwrap();

    // RG 4: corrupt WKB poisons the entire chunk -> geospatial_statistics omitted.
    let corrupt: &[u8] = &[0x02, 0x01, 0x00, 0x00, 0x00];
    let rg4 = IrBatch::try_new(
        Arc::clone(&schema),
        vec![binary_col(&[Some(&ok_pt), Some(corrupt), Some(&ok_pt)])],
        3,
    )
    .unwrap();
    writer.write(&rg4).unwrap();
    writer.flush_row_group().unwrap();

    // RG 5: next row group recovers cleanly from RG 4's poison.
    let pt_5 = wkb_point_2d(true, -7.0, 9.0);
    let rg5 = IrBatch::try_new(
        Arc::clone(&schema),
        vec![binary_col(&[Some(&pt_5), None])],
        2,
    )
    .unwrap();
    writer.write(&rg5).unwrap();

    let (meta, bytes) = writer.finish_into_inner().unwrap();
    assert_eq!(meta.footer().num_row_groups(), 6);

    let expected_rg1 = GeospatialStatistics::new(None, Some(vec![1, 2]));
    let expected_rg2 = GeospatialStatistics::new(None, Some(vec![1]));
    let expected_rg3 =
        GeospatialStatistics::new(Some(BoundingBox::new(1.0, 3.0, 2.0, 4.0)), Some(vec![1001]));
    let expected_rg5 =
        GeospatialStatistics::new(Some(BoundingBox::new(-7.0, -7.0, 9.0, 9.0)), Some(vec![1]));

    let expectations: [(Option<&GeospatialStatistics>, u64); 6] = [
        (None, 5),
        (Some(&expected_rg1), 1),
        (Some(&expected_rg2), 0),
        (Some(&expected_rg3), 0),
        (None, 0),
        (Some(&expected_rg5), 1),
    ];

    for (rg_idx, (exp_geo, exp_nulls)) in expectations.into_iter().enumerate() {
        let col = meta.footer().row_groups()[rg_idx].column(0);
        assert_eq!(col.geospatial_statistics(), exp_geo, "rg {rg_idx}");
        assert_eq!(col.column_index_offset(), None, "rg {rg_idx}");
        assert!(col.offset_index_offset().is_some(), "rg {rg_idx}");
        let st = col.statistics().unwrap();
        assert_eq!(st.min_bytes(), None, "rg {rg_idx}");
        assert_eq!(st.max_bytes(), None, "rg {rg_idx}");
        assert_eq!(st.raw_min_is_exact(), None, "rg {rg_idx}");
        assert_eq!(st.raw_max_is_exact(), None, "rg {rg_idx}");
        assert_eq!(st.null_count(), Some(exp_nulls), "rg {rg_idx}");
        assert_parquet_geo_parity(&bytes, rg_idx, 0, exp_geo, Some(exp_nulls), true);
    }

    // 0-row chunk via ColumnEncoder::finish_chunk() directly.
    let writer_for_enc =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();
    let mut enc = writer_for_enc.column_encoders().unwrap().remove(0);
    let empty_chunk = enc.finish_chunk().unwrap();
    let close = empty_chunk.close_result().unwrap();
    assert_eq!(close.metadata.geospatial_statistics(), None);
    assert!(close.column_index.is_none());
    let empty_stats = close.metadata.statistics().unwrap();
    assert_eq!(empty_stats.min_bytes(), None);
    assert_eq!(empty_stats.max_bytes(), None);
    assert_eq!(empty_stats.null_count(), Some(0));
}

#[test]
fn statistics_level_none_chunk_and_page_interactions() {
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("g_none", IrType::geometry(None), true),
        IrField::new("g_chunk", IrType::geometry(None), true),
        IrField::new("g_page", IrType::geometry(None), true),
    ]));
    let p = wkb_point_2d(true, 3.0, 4.0);
    let col_data = || binary_col(&[Some(&p), None]);
    let batch = IrBatch::try_new(
        Arc::clone(&schema),
        vec![col_data(), col_data(), col_data()],
        2,
    )
    .unwrap();

    // Per-column overrides under file-wide Page.
    let opts = WriteOptions::new()
        .with_statistics(StatisticsLevel::Page)
        .with_column(
            "g_none",
            ColumnOptions::new().with_statistics(StatisticsLevel::None),
        )
        .with_column(
            "g_chunk",
            ColumnOptions::new().with_statistics(StatisticsLevel::Chunk),
        )
        .with_column(
            "g_page",
            ColumnOptions::new().with_statistics(StatisticsLevel::Page),
        );

    let mut writer = ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();
    writer.write(&batch).unwrap();
    let (meta, bytes) = writer.finish_into_inner().unwrap();

    let expected =
        GeospatialStatistics::new(Some(BoundingBox::new(3.0, 3.0, 4.0, 4.0)), Some(vec![1]));
    let rg = &meta.footer().row_groups()[0];

    // g_none: neither Statistics nor GeospatialStatistics.
    assert!(rg.column(0).statistics().is_none());
    assert!(rg.column(0).geospatial_statistics().is_none());
    assert_parquet_geo_parity(&bytes, 0, 0, None, None, true);

    // g_chunk and g_page: both emit GeospatialStatistics + null-only Statistics, no ColumnIndex.
    for col_idx in [1, 2] {
        assert_eq!(rg.column(col_idx).geospatial_statistics(), Some(&expected));
        assert_parquet_geo_parity(&bytes, 0, col_idx, Some(&expected), Some(1), true);
    }

    // File-wide StatisticsLevel::None suppresses every column.
    let mut writer_none = ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&schema),
        WriteOptions::new().with_statistics(StatisticsLevel::None),
    )
    .unwrap();
    writer_none.write(&batch).unwrap();
    let (_, bytes_none) = writer_none.finish_into_inner().unwrap();
    for col_idx in 0..3 {
        assert_parquet_geo_parity(&bytes_none, 0, col_idx, None, None, true);
    }
}

#[derive(Debug)]
struct TrackingGeoFactory {
    created_paths: Arc<Mutex<Vec<String>>>,
    updates: Arc<AtomicUsize>,
    resets: Arc<AtomicUsize>,
    finishes: Arc<AtomicUsize>,
    /// Wraparound bbox emitted for Geography chunks that observed at least one valid WKB
    /// and no poison byte (`0xff`).
    wrap_bbox: BoundingBox,
}

#[derive(Debug)]
struct CustomGeographyAccumulator {
    updates: Arc<AtomicUsize>,
    resets: Arc<AtomicUsize>,
    finishes: Arc<AtomicUsize>,
    wrap_bbox: BoundingBox,
    seen: usize,
    poisoned: bool,
}

impl GeoStatsAccumulator for CustomGeographyAccumulator {
    fn update_wkb(&mut self, wkb: &[u8]) {
        self.updates.fetch_add(1, Ordering::Relaxed);
        if wkb.first() == Some(&0xff) {
            self.poisoned = true;
        } else {
            self.seen += 1;
        }
    }

    fn reset(&mut self) {
        self.resets.fetch_add(1, Ordering::Relaxed);
        self.seen = 0;
        self.poisoned = false;
    }

    fn finish(&mut self) -> Option<GeospatialStatistics> {
        self.finishes.fetch_add(1, Ordering::Relaxed);
        let seen = std::mem::replace(&mut self.seen, 0);
        let poisoned = std::mem::replace(&mut self.poisoned, false);
        if poisoned || seen == 0 {
            None
        } else {
            Some(GeospatialStatistics::new(
                Some(self.wrap_bbox),
                Some(vec![1]),
            ))
        }
    }
}

impl TrackingGeoFactory {
    fn create(&self, descr: &ColumnDescriptor) -> Option<Box<dyn GeoStatsAccumulator>> {
        self.created_paths
            .lock()
            .unwrap()
            .push(descr.path().to_string());
        match descr.logical_type() {
            Some(LogicalType::Geometry(_)) => Some(Box::new(WkbGeometryBounder::new())),
            Some(LogicalType::Geography(_)) => Some(Box::new(CustomGeographyAccumulator {
                updates: Arc::clone(&self.updates),
                resets: Arc::clone(&self.resets),
                finishes: Arc::clone(&self.finishes),
                wrap_bbox: self.wrap_bbox,
                seen: 0,
                poisoned: false,
            })),
            _ => None,
        }
    }
}

#[test]
fn geography_default_noop_and_custom_factory_across_row_groups_and_restarts() {
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("geom", IrType::geometry(None), true),
        IrField::new(
            "geog_spherical",
            IrType::geography(
                Some("OGC:CRS84".to_string()),
                Some(EdgeInterpolationAlgorithm::SPHERICAL),
            ),
            true,
        ),
        IrField::new(
            "geog_karney",
            IrType::geography(None, Some(EdgeInterpolationAlgorithm::KARNEY)),
            true,
        ),
        IrField::new("plain_bin", IrType::Binary, true),
        IrField::new("label", IrType::Utf8, true),
    ]));

    let p1 = wkb_point_2d(true, 175.0, -5.0);
    let p2 = wkb_point_2d(true, -175.0, 10.0);
    let rg0 = IrBatch::try_new(
        Arc::clone(&schema),
        vec![
            binary_col(&[Some(&p1), None, Some(&p2)]),
            binary_col(&[Some(&p1), Some(&p2), None]),
            binary_col(&[Some(&p1), None, None]),
            binary_col(&[Some(b"aaa"), Some(b"zzz"), None]),
            utf8_col(&[Some("alpha"), Some("omega"), None]),
        ],
        3,
    )
    .unwrap();

    // 1. Default WriteOptions: Geometry gets stats, Geography gets None, Binary/Utf8 keep min/max + ColumnIndex.
    let mut default_writer = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
    default_writer.write(&rg0).unwrap();
    let (default_meta, default_bytes) = default_writer.finish_into_inner().unwrap();

    let expected_geom = GeospatialStatistics::new(
        Some(BoundingBox::new(-175.0, 175.0, -5.0, 10.0)),
        Some(vec![1]),
    );
    assert_parquet_geo_parity(&default_bytes, 0, 0, Some(&expected_geom), Some(1), true);
    assert_parquet_geo_parity(&default_bytes, 0, 1, None, Some(1), true);
    assert_parquet_geo_parity(&default_bytes, 0, 2, None, Some(2), true);

    // Non-geospatial Binary & Utf8 still have normal min/max and ColumnIndex.
    let rg_default = &default_meta.footer().row_groups()[0];
    assert_eq!(
        rg_default.column(3).statistics().unwrap().min_bytes(),
        Some(&b"aaa"[..])
    );
    assert_eq!(
        rg_default.column(3).statistics().unwrap().max_bytes(),
        Some(&b"zzz"[..])
    );
    assert!(rg_default.column(3).column_index_offset().is_some());
    assert_eq!(
        rg_default.column(4).statistics().unwrap().min_bytes(),
        Some(&b"alpha"[..])
    );
    assert_eq!(
        rg_default.column(4).statistics().unwrap().max_bytes(),
        Some(&b"omega"[..])
    );
    assert!(rg_default.column(4).column_index_offset().is_some());

    // Verify parquet 60.2.0 reads back Geography logical type + algorithms.
    let pq_reader = SerializedFileReader::new(Bytes::copy_from_slice(&default_bytes)).unwrap();
    let pq_schema = pq_reader.metadata().file_metadata().schema_descr();
    assert_eq!(
        pq_schema.column(1).logical_type_ref(),
        Some(&PqLogicalType::Geography(PqGeographyType {
            crs: Some("OGC:CRS84".to_string()),
            algorithm: Some(PqAlg::SPHERICAL),
        }))
    );
    assert_eq!(
        pq_schema.column(2).logical_type_ref(),
        Some(&PqLogicalType::Geography(PqGeographyType {
            crs: None,
            algorithm: Some(PqAlg::KARNEY),
        }))
    );

    // 2. Custom geospatial statistics builder with antimeridian wraparound bbox,
    //    multi-row-group resets, custom invalidation, StatisticsLevel::None skip,
    //    and Decision::Restart dictionary discard!
    let wrap_bbox = BoundingBox::new(170.0, -170.0, -10.0, 20.0);
    let created_paths = Arc::new(Mutex::new(Vec::new()));
    let updates = Arc::new(AtomicUsize::new(0));
    let resets = Arc::new(AtomicUsize::new(0));
    let finishes = Arc::new(AtomicUsize::new(0));
    let tracker = TrackingGeoFactory {
        created_paths: Arc::clone(&created_paths),
        updates: Arc::clone(&updates),
        resets: Arc::clone(&resets),
        finishes: Arc::clone(&finishes),
        wrap_bbox,
    };

    let custom_opts = WriteOptions::new()
        .with_geo_stats(move |descr| tracker.create(descr))
        .with_dictionary(true)
        .with_dictionary_page_bytes(32) // triggers Decision::Restart on high-cardinality chunk
        .with_column(
            "geog_karney",
            ColumnOptions::new().with_statistics(StatisticsLevel::None),
        );

    let mut custom_writer =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), custom_opts).unwrap();

    // RG 0: valid points (and triggers Decision::Restart on geog_spherical via 32B dict limit).
    custom_writer.write(&rg0).unwrap();
    custom_writer.flush_row_group().unwrap();

    // RG 1: all-null -> custom Geography accumulator must reset cleanly and emit None.
    let rg1 = IrBatch::try_new(
        Arc::clone(&schema),
        vec![
            binary_col(&[None, None]),
            binary_col(&[None, None]),
            binary_col(&[None, None]),
            binary_col(&[None, None]),
            utf8_col(&[None, None]),
        ],
        2,
    )
    .unwrap();
    custom_writer.write(&rg1).unwrap();
    custom_writer.flush_row_group().unwrap();

    // RG 2: poisoned byte 0xff in geog_spherical -> custom accumulator returns None.
    let poison: &[u8] = &[0xff, 0x01];
    let rg2 = IrBatch::try_new(
        Arc::clone(&schema),
        vec![
            binary_col(&[Some(&p1), Some(&p2)]),
            binary_col(&[Some(&p1), Some(poison)]),
            binary_col(&[Some(&p1), Some(&p2)]),
            binary_col(&[Some(b"x"), Some(b"y")]),
            utf8_col(&[Some("x"), Some("y")]),
        ],
        2,
    )
    .unwrap();
    custom_writer.write(&rg2).unwrap();
    custom_writer.flush_row_group().unwrap();

    // RG 3: recovers cleanly after RG 2 poison and emits wraparound bbox again!
    custom_writer.write(&rg0).unwrap();
    let (_, custom_bytes) = custom_writer.finish_into_inner().unwrap();

    // Factory must ONLY have been called for `geom` and `geog_spherical`
    // (NOT `geog_karney` which has StatisticsLevel::None, and NOT `plain_bin` or `label`).
    assert_eq!(
        *created_paths.lock().unwrap(),
        vec!["geom".to_string(), "geog_spherical".to_string()]
    );
    assert_eq!(finishes.load(Ordering::Relaxed), 4);
    assert!(resets.load(Ordering::Relaxed) >= 4);
    assert!(updates.load(Ordering::Relaxed) > 0);

    let expected_wrap = GeospatialStatistics::new(Some(wrap_bbox), Some(vec![1]));
    // RG 0: geom + custom wraparound geog_spherical; geog_karney omitted (StatisticsLevel::None)
    assert_parquet_geo_parity(&custom_bytes, 0, 0, Some(&expected_geom), Some(1), true);
    assert_parquet_geo_parity(&custom_bytes, 0, 1, Some(&expected_wrap), Some(1), true);
    assert_parquet_geo_parity(&custom_bytes, 0, 2, None, None, true);
    // RG 1: all-null -> None
    assert_parquet_geo_parity(&custom_bytes, 1, 0, None, Some(2), true);
    assert_parquet_geo_parity(&custom_bytes, 1, 1, None, Some(2), true);
    // RG 2: geog_spherical poisoned -> None; geom still valid
    assert_parquet_geo_parity(&custom_bytes, 2, 0, Some(&expected_geom), Some(0), true);
    assert_parquet_geo_parity(&custom_bytes, 2, 1, None, Some(0), true);
    // RG 3: recovered cleanly -> custom wraparound bbox emitted again
    assert_parquet_geo_parity(&custom_bytes, 3, 0, Some(&expected_geom), Some(1), true);
    assert_parquet_geo_parity(&custom_bytes, 3, 1, Some(&expected_wrap), Some(1), true);
}

#[test]
fn binary_storage_variants_sliced_arrays_and_nested_geospatial_columns() {
    let outlier = wkb_point_2d(true, 9999.0, -9999.0);
    let inline_empty_ls = wkb_linestring_2d(true, &[]); // 9 bytes -> inline in BinaryView!
    let p_a = wkb_point_2d(true, -5.0, 2.0); // 21 bytes -> out-of-line in BinaryView!
    let p_b = wkb_point_2d(false, 8.0, 11.0);

    // Sliced flat columns: slice off index 0 and index 5 (both `outlier`).
    let flat_vals: Vec<Option<&[u8]>> = vec![
        Some(&outlier),
        Some(&p_a),
        None,
        Some(&inline_empty_ls),
        Some(&p_b),
        Some(&outlier),
    ];
    let expected_flat = GeospatialStatistics::new(
        Some(BoundingBox::new(-5.0, 8.0, 2.0, 11.0)),
        Some(vec![1, 2]),
    );

    let flat_schema = Arc::new(IrSchema::new(vec![
        IrField::new("bin", IrType::geometry(None), true),
        IrField::new(
            "large",
            IrType::geometry_with_layout(BinaryLayout::LargeBinary, None),
            true,
        ),
        IrField::new(
            "view",
            IrType::geometry_with_layout(BinaryLayout::BinaryView, None),
            true,
        ),
        IrField::new(
            "dict",
            IrType::Dict {
                key: DictKey::I32,
                value: Box::new(IrType::geometry(None)),
                ordered: false,
            },
            true,
        ),
        IrField::new("req_geom", IrType::geometry(None), false),
    ]));

    // Dict entries include an UNUSED outlier entry at index 0 to prove unused entries
    // do not pollute GeospatialStatistics.
    let dict_entries: Vec<&[u8]> = vec![&outlier, &p_a, &inline_empty_ls, &p_b];
    let dict_keys = [Some(0), Some(1), None, Some(2), Some(3), Some(0)];
    let req_vals: Vec<Option<&[u8]>> = vec![
        Some(&outlier),
        Some(&p_a),
        Some(&inline_empty_ls),
        Some(&p_b),
        Some(&p_a),
        Some(&outlier),
    ];
    let flat_batch = IrBatch::try_new(
        Arc::clone(&flat_schema),
        vec![
            binary_col(&flat_vals).slice(1, 4).unwrap(),
            large_binary_col(&flat_vals).slice(1, 4).unwrap(),
            binary_view_col(&flat_vals).slice(1, 4).unwrap(),
            dict_binary_col(&dict_entries, &dict_keys)
                .slice(1, 4)
                .unwrap(),
            binary_col(&req_vals).slice(1, 4).unwrap(),
        ],
        4,
    )
    .unwrap();

    for (dict, fb) in [
        (true, Encoding::PLAIN),
        (false, Encoding::PLAIN),
        (false, Encoding::DELTA_LENGTH_BYTE_ARRAY),
        (false, Encoding::DELTA_BYTE_ARRAY),
    ] {
        let opts = WriteOptions::new()
            .with_dictionary(dict)
            .with_encoding(fb)
            .with_data_page_rows(2);
        let mut writer =
            ParquetWriter::try_new_with(Vec::new(), Arc::clone(&flat_schema), opts).unwrap();
        writer.write(&flat_batch).unwrap();
        let (_, bytes) = writer.finish_into_inner().unwrap();
        for col_idx in 0..4 {
            assert_parquet_geo_parity(&bytes, 0, col_idx, Some(&expected_flat), Some(1), true);
        }
        assert_parquet_geo_parity(&bytes, 0, 4, Some(&expected_flat), Some(0), true);
    }

    // Explicit `with_parquet_schema` overrides plain Binary IrField with Parquet GEOMETRY.
    {
        use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
        use par1_format::types::{PhysicalType, Repetition};

        let plain_ir = Arc::new(IrSchema::new(vec![IrField::new(
            "g",
            IrType::Binary,
            false,
        )]));
        let pq_root = GroupType::builder("root")
            .with_fields(vec![
                PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(LogicalType::geometry(None))
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap();
        let pq_schema = SchemaDescriptor::new(pq_root);
        let batch = IrBatch::try_new(
            Arc::clone(&plain_ir),
            vec![binary_col(&req_vals).slice(1, 4).unwrap()],
            4,
        )
        .unwrap();
        let mut writer = ParquetWriter::try_new_with(
            Vec::new(),
            plain_ir,
            WriteOptions::new().with_parquet_schema(pq_schema),
        )
        .unwrap();
        writer.write(&batch).unwrap();
        let (_, bytes) = writer.finish_into_inner().unwrap();
        assert_parquet_geo_parity(&bytes, 0, 0, Some(&expected_flat), Some(0), true);
    }

    // Nested schemas: List<Geometry>, Struct { id: Int32, geom: Geometry }, Map<Utf8, Geometry>.
    let list_item = IrField::new("item", IrType::geometry(None), true);
    let struct_fields = vec![
        IrField::new("id", IrType::Int32, false),
        IrField::new("geom", IrType::geometry(None), true),
    ];
    let map_type = IrType::Map(Box::new(IrMap::new(
        "entries",
        IrField::new("key", IrType::Utf8, false),
        IrField::new("value", IrType::geometry(None), true),
        false,
    )));
    let nested_schema = Arc::new(IrSchema::new(vec![
        IrField::new("list_geom", IrType::List(Box::new(list_item)), true),
        IrField::new(
            "struct_geom",
            IrType::Struct(struct_fields.into_boxed_slice()),
            true,
        ),
        IrField::new("map_geom", map_type, true),
    ]));

    // 4 rows:
    // Row 0: list=[p_a, None], struct={1, p_a}, map={"k1": p_a}
    // Row 1: list=None,        struct=None,     map=None
    // Row 2: list=[],          struct={3, None},map={}
    // Row 3: list=[p_b],       struct={4, p_b}, map={"k2": None, "k3": p_b}
    let list_col = IrColumn::from_list(
        Offsets::try_new(IrBuf::from_vec(vec![0i32, 2, 2, 2, 3]), 0, 4).unwrap(),
        binary_col(&[Some(&p_a), None, Some(&p_b)]),
        build_validity(&[true, false, true, true]),
    )
    .unwrap();

    // Note: struct child at index 1 has an `outlier` value inside a NULL struct row!
    // Shredding masks out null struct rows so `outlier` MUST NOT appear in stats!
    let struct_col = IrColumn::from_struct(
        vec![
            IrColumn::from_typed(
                &IrType::Int32,
                IrBuf::from_vec(vec![1i32, 2, 3, 4]),
                0,
                4,
                None,
            )
            .unwrap(),
            binary_col(&[Some(&p_a), Some(&outlier), None, Some(&p_b)]),
        ],
        0,
        4,
        build_validity(&[true, false, true, true]),
    )
    .unwrap();

    let map_entries_col = IrColumn::from_struct(
        vec![
            utf8_col(&[Some("k1"), Some("k2"), Some("k3")]),
            binary_col(&[Some(&p_a), None, Some(&p_b)]),
        ],
        0,
        3,
        None,
    )
    .unwrap();
    let map_col = IrColumn::from_list(
        Offsets::try_new(IrBuf::from_vec(vec![0i32, 1, 1, 1, 3]), 0, 4).unwrap(),
        map_entries_col,
        build_validity(&[true, false, true, true]),
    )
    .unwrap();

    let nested_batch = IrBatch::try_new(
        Arc::clone(&nested_schema),
        vec![list_col, struct_col, map_col],
        4,
    )
    .unwrap();
    let expected_nested =
        GeospatialStatistics::new(Some(BoundingBox::new(-5.0, 8.0, 2.0, 11.0)), Some(vec![1]));

    for dict in [true, false] {
        let mut writer = ParquetWriter::try_new_with(
            Vec::new(),
            Arc::clone(&nested_schema),
            WriteOptions::new()
                .with_dictionary(dict)
                .with_data_page_rows(2),
        )
        .unwrap();
        writer.write(&nested_batch).unwrap();
        let (_, bytes) = writer.finish_into_inner().unwrap();

        // Leaf 0: list_geom.list.item (3 nulls: None item + null list + empty list)
        assert_parquet_geo_parity(&bytes, 0, 0, Some(&expected_nested), Some(3), true);
        // Leaf 1: struct_geom.id (regular Int32, not checked here)
        // Leaf 2: struct_geom.geom (2 nulls: null struct + null field; outlier excluded!)
        assert_parquet_geo_parity(&bytes, 0, 2, Some(&expected_nested), Some(2), true);
        // Leaf 3: map_geom.key_value.key (regular Utf8)
        // Leaf 4: map_geom.key_value.value (3 nulls: null map + empty map + null value)
        assert_parquet_geo_parity(&bytes, 0, 4, Some(&expected_nested), Some(3), true);
    }
}

#[test]
fn sync_async_and_column_parallel_are_byte_identical_across_row_groups() {
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("geom", IrType::geometry(None), true),
        IrField::new("geog", IrType::geography(None, None), true),
    ]));

    let p0 = wkb_point_2d(true, 1.0, 2.0);
    let p1 = wkb_point_2d(true, 3.0, 4.0);
    let p2 = wkb_point_2d(false, -10.0, 20.0);
    let corrupt: &[u8] = &[0x02, 0x00];

    let mk_batch = |ids: Vec<i64>, geoms: &[Option<&[u8]>], geogs: &[Option<&[u8]>]| {
        let len = ids.len();
        IrBatch::try_new(
            Arc::clone(&schema),
            vec![
                IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(ids), 0, len, None).unwrap(),
                binary_col(geoms),
                binary_col(geogs),
            ],
            len,
        )
        .unwrap()
    };

    let batches = [
        mk_batch(
            vec![1, 2, 3],
            &[Some(&p0), None, Some(&p1)],
            &[Some(&p0), Some(&p1), None],
        ),
        mk_batch(
            vec![4, 5],
            &[Some(&p0), Some(corrupt)], // poisoned RG 1
            &[None, None],               // all-null RG 1
        ),
        mk_batch(
            vec![6, 7],
            &[Some(&p2), None], // clean recovery RG 2
            &[Some(&p2), Some(&p0)],
        ),
    ];

    let tracker = TrackingGeoFactory {
        created_paths: Arc::new(Mutex::new(Vec::new())),
        updates: Arc::new(AtomicUsize::new(0)),
        resets: Arc::new(AtomicUsize::new(0)),
        finishes: Arc::new(AtomicUsize::new(0)),
        wrap_bbox: BoundingBox::new(160.0, -160.0, -5.0, 5.0),
    };

    let options = WriteOptions::new()
        .with_geo_stats(move |descr| tracker.create(descr))
        .with_data_page_rows(2)
        .with_data_page_version(DataPageVersion::V2);

    // 1. Sequential sync writer.
    let mut sync_w =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options.clone()).unwrap();
    for batch in &batches {
        sync_w.write(batch).unwrap();
        sync_w.flush_row_group().unwrap();
    }
    let (_, sync_bytes) = sync_w.finish_into_inner().unwrap();

    // 2. Sequential async writer.
    let mut async_w =
        AsyncParquetWriter::try_new_with(VecSink::default(), Arc::clone(&schema), options.clone())
            .unwrap();
    for batch in &batches {
        block_ready(async_w.write(batch)).unwrap();
        block_ready(async_w.flush_row_group()).unwrap();
    }
    let (_, sink) = block_ready(async_w.finish_into_inner()).unwrap();
    assert!(sink.completed);
    assert_eq!(sink.bytes, sync_bytes);

    // 3. Parallel ColumnEncoder with recycle() across all 3 row groups.
    let mut par_recycle =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options.clone()).unwrap();
    let mut encoders = par_recycle.column_encoders().unwrap();
    for batch in &batches {
        let mut leaves = Vec::new();
        for (field, col) in schema.fields().iter().zip(batch.columns()) {
            leaves.extend(shred_column(field, IrColumnInput::new(col, field.data_type())).unwrap());
        }
        let mut chunks = std::thread::scope(|scope| {
            let handles: Vec<_> = encoders
                .iter_mut()
                .zip(&leaves)
                .map(|(enc, leaf)| {
                    scope.spawn(move || {
                        enc.write(leaf).unwrap();
                        enc.finish_chunk().unwrap()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        par_recycle.write_row_group(&mut chunks).unwrap();
        for (enc, chunk) in encoders.iter_mut().zip(chunks) {
            enc.recycle(chunk);
        }
    }
    let (_, recycle_bytes) = par_recycle.finish_into_inner().unwrap();
    assert_eq!(recycle_bytes, sync_bytes);

    // 4. Parallel ColumnEncoder dropping chunks without recycle and using fresh encoders.
    let mut par_fresh =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options).unwrap();
    for batch in &batches {
        let mut fresh_encoders = par_fresh.column_encoders().unwrap();
        let mut leaves = Vec::new();
        for (field, col) in schema.fields().iter().zip(batch.columns()) {
            leaves.extend(shred_column(field, IrColumnInput::new(col, field.data_type())).unwrap());
        }
        let mut chunks: Vec<_> = fresh_encoders
            .iter_mut()
            .zip(&leaves)
            .map(|(enc, leaf)| {
                enc.write(leaf).unwrap();
                enc.finish_chunk().unwrap()
            })
            .collect();
        par_fresh.write_row_group(&mut chunks).unwrap();
        drop(chunks);
    }
    let (_, fresh_bytes) = par_fresh.finish_into_inner().unwrap();
    assert_eq!(fresh_bytes, sync_bytes);

    // Sanity check metadata across the 3 row groups.
    let expected_rg0_geom =
        GeospatialStatistics::new(Some(BoundingBox::new(1.0, 3.0, 2.0, 4.0)), Some(vec![1]));
    let expected_rg2_geom = GeospatialStatistics::new(
        Some(BoundingBox::new(-10.0, -10.0, 20.0, 20.0)),
        Some(vec![1]),
    );
    let expected_geog = GeospatialStatistics::new(
        Some(BoundingBox::new(160.0, -160.0, -5.0, 5.0)),
        Some(vec![1]),
    );
    assert_parquet_geo_parity(&sync_bytes, 0, 1, Some(&expected_rg0_geom), Some(1), true);
    assert_parquet_geo_parity(&sync_bytes, 0, 2, Some(&expected_geog), Some(1), true);
    assert_parquet_geo_parity(&sync_bytes, 1, 1, None, Some(0), true);
    assert_parquet_geo_parity(&sync_bytes, 1, 2, None, Some(2), true);
    assert_parquet_geo_parity(&sync_bytes, 2, 1, Some(&expected_rg2_geom), Some(1), true);
    assert_parquet_geo_parity(&sync_bytes, 2, 2, Some(&expected_geog), Some(0), true);
}

#[test]
fn dictionary_early_restart_discards_and_produces_exact_geospatial_stats() {
    // 5,000 unique points within a single open page trigger the 4,096-row early
    // abandonment check (`Decision::Restart`) when the dictionary page limit is
    // large enough not to trigger byte-limit fallback first, discarding the
    // speculative dictionary and replaying rows in the fallback encoding.
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("geom", IrType::geometry(None), true),
        IrField::new("geog", IrType::geography(None, None), true),
    ]));

    let n = 5_000usize;
    let owned: Vec<Option<Vec<u8>>> = (0..n)
        .map(|i| {
            if i % 50 == 0 {
                None
            } else {
                Some(wkb_point_2d(
                    i % 2 == 0,
                    i as f64 - 2_500.0,
                    (i as f64) * 0.5,
                ))
            }
        })
        .collect();
    let refs: Vec<Option<&[u8]>> = owned.iter().map(|v| v.as_deref()).collect();
    let expected_nulls = refs.iter().filter(|v| v.is_none()).count() as u64;
    let batch = IrBatch::try_new(
        Arc::clone(&schema),
        vec![binary_col(&refs), binary_col(&refs)],
        n,
    )
    .unwrap();

    // Index 0 is null, index 1 has x = -2499.0, y = 0.5; index 4999 has x = 2499.0, y = 2499.5.
    let expected_geom = GeospatialStatistics::new(
        Some(BoundingBox::new(-2499.0, 2499.0, 0.5, 2499.5)),
        Some(vec![1]),
    );
    let wrap_bbox = BoundingBox::new(175.0, -175.0, -1.0, 1.0);
    let expected_geog = GeospatialStatistics::new(Some(wrap_bbox), Some(vec![1]));

    for fb in [
        Encoding::PLAIN,
        Encoding::DELTA_LENGTH_BYTE_ARRAY,
        Encoding::DELTA_BYTE_ARRAY,
    ] {
        let updates = Arc::new(AtomicUsize::new(0));
        let resets = Arc::new(AtomicUsize::new(0));
        let finishes = Arc::new(AtomicUsize::new(0));
        let tracker = TrackingGeoFactory {
            created_paths: Arc::new(Mutex::new(Vec::new())),
            updates: Arc::clone(&updates),
            resets: Arc::clone(&resets),
            finishes: Arc::clone(&finishes),
            wrap_bbox,
        };

        let opts = WriteOptions::new()
            .with_dictionary(true)
            .with_dictionary_page_bytes(256 * 1024)
            .with_data_page_bytes(1 << 20)
            .with_data_page_rows(20_000)
            .with_encoding(fb)
            .with_geo_stats(move |descr| tracker.create(descr));

        let mut writer =
            ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();
        writer.write(&batch).unwrap();
        let (meta, bytes) = writer.finish_into_inner().unwrap();

        for col_idx in [0, 1] {
            let col = meta.footer().row_groups()[0].column(col_idx);
            assert_eq!(
                col.dictionary_page_offset(),
                None,
                "expected Decision::Restart (no dictionary page) for {fb:?} col {col_idx}"
            );
            let enc_stats = col.encoding_stats().unwrap();
            assert!(
                enc_stats
                    .iter()
                    .all(|s| s.encoding() == fb && s.page_type() == PageType::DATA_PAGE),
                "expected only {fb:?} data pages after Decision::Restart: {enc_stats:?}"
            );
        }

        // Custom Geography accumulator must see reset() twice: once on
        // `on_discard_dictionary()` and once on `on_reset()` after closing the chunk,
        // and each valid row fed once during fallback replay (never during `step_dict`).
        assert_eq!(resets.load(Ordering::Relaxed), 2, "fallback {fb:?}");
        assert_eq!(
            updates.load(Ordering::Relaxed),
            n - expected_nulls as usize,
            "fallback {fb:?}"
        );
        assert_eq!(finishes.load(Ordering::Relaxed), 1, "fallback {fb:?}");

        assert_parquet_geo_parity(
            &bytes,
            0,
            0,
            Some(&expected_geom),
            Some(expected_nulls),
            true,
        );
        assert_parquet_geo_parity(
            &bytes,
            0,
            1,
            Some(&expected_geog),
            Some(expected_nulls),
            true,
        );
    }
}
