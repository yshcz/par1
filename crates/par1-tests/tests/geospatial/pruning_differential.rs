//! Differential bbox pruning, projected filter-first codecs, and multipart partial-NaN tests.

use std::sync::Arc;

use arrow_array::builder::{BinaryBuilder, ListBuilder};
use arrow_array::types::Int32Type;
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, DictionaryArray, Int32Array, Int64Array, LargeBinaryArray,
    RecordBatch, StructArray,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use par1_arrow::reader::{
    BoundingBox, ColumnSelector, Columns, GeospatialStatistics, OpenOptions, ParquetFile,
    PruningOptions, Rows, ScanFilter, ScanOptions, SkipReason, StatisticsConverter, col,
    prune_row_groups_by_bbox, row_group_may_match_bbox,
};
use par1_arrow::writer::{
    ColumnOptions, DataPageVersion, Encoding, ParquetWriter, StatisticsLevel, WriteOptions,
};
use par1_format::metadata::{MetadataOptions, decode_footer};

use super::helpers::*;

#[test]
fn differential_bbox_pruning_across_encodings_page_versions_storage_and_io_reduction() {
    #[derive(Clone)]
    struct Row {
        id: i64,
        tag: i64,
        wkb: Option<Vec<u8>>,
        struct_present: bool,
    }

    let square_10 = wkb_polygon_2d(
        true,
        &[&[
            (10.0, 10.0),
            (15.0, 10.0),
            (15.0, 15.0),
            (10.0, 15.0),
            (10.0, 10.0),
        ]],
    );
    let mixed_gc = wkb_collection(
        false, // BE outer
        1007,
        &[
            wkb_point_z(true, -50.0, -20.0, 100.0), // LE inner
            wkb_linestring_z(false, &[(-45.0, -18.0, 110.0), (-40.0, -15.0, 120.0)]),
        ],
    );
    let empty_line = wkb_linestring_2d(true, &[]);
    let empty_pt = wkb_point_2d(true, f64::NAN, f64::NAN);
    let empty_gc = wkb_collection(true, 7, &[]);
    let nan_skip_line =
        wkb_linestring_2d(true, &[(30.0, 30.0), (f64::NAN, f64::NAN), (32.0, 32.0)]);

    // 6 distinct row groups spanning different spatial regions, dimensions, empties, and nulls.
    let rg_rows: Vec<Vec<Row>> = vec![
        // RG 0: 2D LE/BE points near (0..2, 0..2)
        vec![
            Row {
                id: 0,
                tag: 1,
                wkb: Some(wkb_point_2d(true, 0.0, 0.0)),
                struct_present: true,
            },
            Row {
                id: 1,
                tag: 2,
                wkb: Some(wkb_point_2d(false, 2.0, 2.0)),
                struct_present: true,
            },
            Row {
                id: 2,
                tag: 1,
                wkb: Some(wkb_point_2d(true, 1.0, 1.0)),
                struct_present: false,
            },
        ],
        // RG 1: polygon + NaN-skipping linestring in (10..32, 10..32) + NULL
        vec![
            Row {
                id: 3,
                tag: 2,
                wkb: Some(square_10.clone()),
                struct_present: true,
            },
            Row {
                id: 4,
                tag: 1,
                wkb: None,
                struct_present: true,
            },
            Row {
                id: 5,
                tag: 2,
                wkb: Some(nan_skip_line),
                struct_present: true,
            },
        ],
        // RG 2: all-NULL
        vec![
            Row {
                id: 6,
                tag: 1,
                wkb: None,
                struct_present: true,
            },
            Row {
                id: 7,
                tag: 2,
                wkb: None,
                struct_present: false,
            },
        ],
        // RG 3: 3D/XYM/4D points + BE/LE GeometryCollection in (-50..-40, -20..-15)
        vec![
            Row {
                id: 8,
                tag: 1,
                wkb: Some(mixed_gc),
                struct_present: true,
            },
            Row {
                id: 9,
                tag: 2,
                wkb: Some(wkb_point_m(true, -48.0, -19.0, 500.0)),
                struct_present: true,
            },
            Row {
                id: 10,
                tag: 1,
                wkb: Some(wkb_point_zm(false, -42.0, -16.0, 200.0, 750.0)),
                struct_present: true,
            },
        ],
        // RG 4: only empty geometries (bbox is None, geospatial_types present)
        vec![
            Row {
                id: 11,
                tag: 1,
                wkb: Some(empty_pt),
                struct_present: true,
            },
            Row {
                id: 12,
                tag: 2,
                wkb: Some(empty_line),
                struct_present: true,
            },
            Row {
                id: 13,
                tag: 1,
                wkb: Some(empty_gc),
                struct_present: true,
            },
        ],
        // RG 5: antimeridian-adjacent points (175, 5) and (-175, 5) + repeated dict value
        vec![
            Row {
                id: 14,
                tag: 2,
                wkb: Some(wkb_point_2d(true, 175.0, 5.0)),
                struct_present: true,
            },
            Row {
                id: 15,
                tag: 1,
                wkb: Some(wkb_point_2d(false, -175.0, 5.0)),
                struct_present: true,
            },
            Row {
                id: 16,
                tag: 2,
                wkb: Some(wkb_point_2d(true, 175.0, 5.0)),
                struct_present: true,
            },
        ],
    ];

    let all_rows: Vec<&Row> = rg_rows.iter().flatten().collect();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("tag", DataType::Int64, false),
        Field::new("g_bin", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("g_large", DataType::LargeBinary, true)
            .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
        Field::new("g_view", DataType::BinaryView, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new(
            "g_dict",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::BinaryView)),
            true,
        )
        .with_metadata(geo_meta("{}")),
        Field::new(
            "s",
            DataType::Struct(Fields::from(vec![
                Field::new("inner_g", DataType::Binary, false)
                    .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
            ])),
            true,
        ),
        Field::new(
            "list_g",
            DataType::List(Arc::new(
                Field::new("item", DataType::Binary, true)
                    .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
            )),
            true,
        ),
    ]));

    let build_batch = |rows: &[Row]| -> RecordBatch {
        let ids: Vec<i64> = rows.iter().map(|r| r.id).collect();
        let tags: Vec<i64> = rows.iter().map(|r| r.tag).collect();
        let bin = BinaryArray::from_iter(rows.iter().map(|r| r.wkb.as_deref()));
        let lbin = LargeBinaryArray::from_iter(rows.iter().map(|r| r.wkb.as_deref()));
        let bview = BinaryViewArray::from_iter(rows.iter().map(|r| r.wkb.as_deref()));

        let mut dict_vals_vec: Vec<Vec<u8>> = Vec::new();
        let mut dict_keys: Vec<Option<i32>> = Vec::with_capacity(rows.len());
        for r in rows {
            match &r.wkb {
                None => dict_keys.push(None),
                Some(wkb) => {
                    let idx = if let Some(pos) = dict_vals_vec.iter().position(|v| v == wkb) {
                        pos
                    } else {
                        dict_vals_vec.push(wkb.clone());
                        dict_vals_vec.len() - 1
                    };
                    dict_keys.push(Some(idx as i32));
                }
            }
        }
        let dict_vals = Arc::new(BinaryViewArray::from_iter_values(
            dict_vals_vec.iter().map(Vec::as_slice),
        ));
        let dict =
            DictionaryArray::<Int32Type>::try_new(Int32Array::from(dict_keys), dict_vals).unwrap();

        // Required child inside optional struct (exercises struct-ancestor NULL synthesis).
        let fallback_pt = wkb_point_2d(true, 1.0, 1.0);
        let inner_g = Arc::new(BinaryArray::from_iter_values(
            rows.iter()
                .map(|r| r.wkb.as_deref().unwrap_or(fallback_pt.as_slice())),
        ));
        let s_nulls = NullBuffer::from_iter(rows.iter().map(|r| r.struct_present));
        let struct_arr = StructArray::try_new(
            Fields::from(vec![
                Field::new("inner_g", DataType::Binary, false)
                    .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
            ]),
            vec![inner_g],
            Some(s_nulls),
        )
        .unwrap();

        let mut list_b = ListBuilder::new(BinaryBuilder::new()).with_field(Arc::new(
            Field::new("item", DataType::Binary, true)
                .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        ));
        for r in rows {
            match &r.wkb {
                None => list_b.append_null(),
                Some(wkb) => {
                    list_b.values().append_value(wkb);
                    list_b.append(true);
                }
            }
        }
        let list_arr = list_b.finish();

        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(tags)),
                Arc::new(bin),
                Arc::new(lbin),
                Arc::new(bview),
                Arc::new(dict),
                Arc::new(struct_arr),
                Arc::new(list_arr),
            ],
        )
        .unwrap()
    };

    let write_variants = [
        ("dict_v1", true, Encoding::PLAIN, DataPageVersion::V1),
        ("plain_v2", false, Encoding::PLAIN, DataPageVersion::V2),
        (
            "delta_len_v1",
            false,
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            DataPageVersion::V1,
        ),
        (
            "delta_ba_v2",
            false,
            Encoding::DELTA_BYTE_ARRAY,
            DataPageVersion::V2,
        ),
    ];

    let queries = [
        ("near_origin", BoundingBox::new(-1.0, 1.5, -1.0, 1.5)),
        ("exact_touch", BoundingBox::new(2.0, 5.0, 2.0, 5.0)),
        ("polygon_overlap", BoundingBox::new(12.0, 18.0, 12.0, 18.0)),
        ("nan_line", BoundingBox::new(31.0, 33.0, 31.0, 33.0)),
        ("disjoint_miss", BoundingBox::new(80.0, 90.0, 80.0, 90.0)),
        ("wraparound_x", BoundingBox::new(170.0, -170.0, 0.0, 10.0)),
        (
            "z_3d",
            BoundingBox::new(-60.0, 10.0, -30.0, 10.0).with_z_range(150.0, 250.0),
        ),
        (
            "m_3d",
            BoundingBox::new(-60.0, 10.0, -30.0, 10.0).with_m_range(450.0, 550.0),
        ),
        (
            "zm_4d",
            BoundingBox::new(-60.0, 10.0, -30.0, 10.0)
                .with_z_range(150.0, 250.0)
                .with_m_range(700.0, 800.0),
        ),
    ];

    for (variant_name, dict, enc, version) in write_variants {
        let mut opts = WriteOptions::new()
            .with_data_page_version(version)
            .with_data_page_rows(2)
            .with_statistics(StatisticsLevel::Page);
        let geo_col_opts = ColumnOptions::new()
            .with_dictionary(dict)
            .with_encoding(enc);
        for path in [
            vec!["g_bin"],
            vec!["g_large"],
            vec!["g_view"],
            vec!["g_dict"],
            vec!["s", "inner_g"],
            vec!["list_g", "list", "item"],
        ] {
            let parts: Vec<String> = path.into_iter().map(str::to_owned).collect();
            opts = opts.with_column(parts, geo_col_opts.clone());
        }

        let mut buf = Vec::new();
        let mut writer = ParquetWriter::try_new_with(&mut buf, Arc::clone(&schema), opts).unwrap();
        for rows in &rg_rows {
            writer.write(&build_batch(rows)).unwrap();
            writer.flush_row_group().unwrap();
        }
        writer.finish().unwrap();
        let file_bytes = Bytes::from(buf);
        let arrow_file = ParquetFile::open(&file_bytes, OpenOptions::default()).unwrap();

        for (qname, query) in &queries {
            for null_allowed in [false, true] {
                let expected_ids: Vec<i64> = all_rows
                    .iter()
                    .filter(|r| match &r.wkb {
                        None => null_allowed,
                        Some(wkb) => ref_wkb_matches_bbox(wkb, query, false),
                    })
                    .map(|r| r.id)
                    .collect();

                // Verify low-level pruning helpers agree across all 4 binary storage representations.
                for col_name in ["g_bin", "g_large", "g_view", "g_dict"] {
                    let keep_top =
                        prune_row_groups_by_bbox(&arrow_file, col_name, query, null_allowed)
                            .unwrap();
                    let conv = StatisticsConverter::for_name(&arrow_file, col_name).unwrap();
                    let keep_conv = conv
                        .row_group_bbox_may_intersect(&[0, 1, 2, 3, 4, 5], query, null_allowed)
                        .unwrap();
                    assert_eq!(keep_top, keep_conv, "{variant_name}/{qname}/{col_name}");
                    let leaf_idx = arrow_file.leaf_mapping().leaf_for_name(col_name).unwrap();
                    let descr = arrow_file.parquet_schema().column(leaf_idx);
                    for (rg_idx, &expected_keep) in keep_top.iter().enumerate() {
                        let rg = arrow_file.row_group(rg_idx).unwrap();
                        let chunk = rg.column(col_name).unwrap();
                        assert_eq!(
                            row_group_may_match_bbox(&chunk, descr, query, null_allowed).unwrap(),
                            expected_keep,
                            "{variant_name}/{qname}/{col_name}/rg{rg_idx}"
                        );
                    }

                    // Run ParquetReader across batch sizes and compare against independent reference evaluator.
                    let cond = if null_allowed {
                        col(col_name).bbox_intersects(*query).or_null()
                    } else {
                        col(col_name).bbox_intersects(*query)
                    };
                    for batch_size in [1usize, 3, 17, 1024] {
                        let got_pruned = read_ids_reader(
                            &arrow_file,
                            &file_bytes,
                            ScanOptions::new()
                                .with_columns(Columns::names(["id"]))
                                .with_batch_size(batch_size)
                                .with_filter(cond.clone()),
                        );
                        assert_eq!(
                            got_pruned, expected_ids,
                            "pruned Arrow reader mismatch: {variant_name}/{qname}/{col_name}/null={null_allowed}/bs={batch_size}"
                        );
                    }
                    let got_unpruned = read_ids_reader(
                        &arrow_file,
                        &file_bytes,
                        ScanOptions::new()
                            .with_columns(Columns::names(["id"]))
                            .with_pruning(no_pruning())
                            .with_filter(cond.clone()),
                    );
                    assert_eq!(got_unpruned, expected_ids);
                }
            }
        }

        // Verify CountingSource I/O reduction & RowGroupSkipped on selective query via ParquetScan.
        let counting = CountingSource::new(file_bytes.clone());
        let selective = BoundingBox::new(12.0, 14.0, 12.0, 14.0); // matches only RG 1
        let (pruned_batches, skips) = run_arrow_scan(
            arrow_file
                .scan(
                    ScanOptions::new()
                        .with_columns(Columns::names(["id"]))
                        .with_filter(col("g_bin").bbox_intersects(selective)),
                )
                .unwrap(),
            &counting,
        );
        let pruned_bytes = counting.bytes_read();
        assert_eq!(collect_ids(&pruned_batches), vec![3]);
        assert_eq!(
            skips,
            vec![
                (0, SkipReason::StatsPruned),
                (2, SkipReason::StatsPruned),
                (3, SkipReason::StatsPruned),
                // RG 4 has only empty geometries (`bbox: None`), so it fails closed
                // during RG stats pruning and filters out all rows on decode.
                (4, SkipReason::FilteredOut),
                (5, SkipReason::StatsPruned),
            ],
            "{variant_name} expected 4 StatsPruned + 1 FilteredOut row groups"
        );

        counting.reset();
        let (unpruned_batches, _) = run_arrow_scan(
            arrow_file
                .scan(
                    ScanOptions::new()
                        .with_columns(Columns::names(["id"]))
                        .with_pruning(no_pruning())
                        .with_filter(col("g_bin").bbox_intersects(selective)),
                )
                .unwrap(),
            &counting,
        );
        let unpruned_bytes = counting.bytes_read();
        assert_eq!(collect_ids(&unpruned_batches), vec![3]);
        assert!(
            pruned_bytes < unpruned_bytes,
            "{variant_name}: pruned I/O ({pruned_bytes}) should be less than unpruned ({unpruned_bytes})"
        );

        // Compound AND filter + unprojected Columns::None + OFFSET/LIMIT + discontinuous Rows.
        let wide_q = BoundingBox::new(-60.0, 200.0, -30.0, 40.0);
        let expected_compound: Vec<i64> = all_rows
            .iter()
            .filter(|r| {
                r.tag == 2
                    && r.wkb
                        .as_deref()
                        .is_some_and(|w| ref_wkb_matches_bbox(w, &wide_q, false))
            })
            .map(|r| r.id)
            .collect();

        let compound_filters = vec![
            ScanFilter::from(col("tag").eq(2i64)),
            ScanFilter::from(col("g_view").bbox_intersects(wide_q)),
        ];
        let got_compound = read_ids_reader(
            &arrow_file,
            &file_bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filters(compound_filters.clone()),
        );
        assert_eq!(got_compound, expected_compound);

        // Columns::None counts matched rows without projecting any column.
        let none_count: usize = arrow_file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_filters(compound_filters.clone()),
            )
            .unwrap()
            .into_reader(file_bytes.clone())
            .map(|b| b.unwrap().num_rows())
            .sum();
        assert_eq!(none_count, expected_compound.len());

        // OFFSET / LIMIT on filtered scan.
        let got_window = read_ids_reader(
            &arrow_file,
            &file_bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_offset(1)
                .with_limit(2)
                .with_batch_size(1)
                .with_filters(compound_filters.clone()),
        );
        assert_eq!(got_window, expected_compound[1..3].to_vec());

        // Discontinuous Rows selection (RGs 5 then 0 then 3, skipping 1, 2, 4).
        let discont_rows = Rows::builder()
            .row_group(5, par1_arrow::reader::GroupRows::all())
            .row_group(0, par1_arrow::reader::GroupRows::all())
            .row_group(3, par1_arrow::reader::GroupRows::all())
            .build();
        let expected_discont: Vec<i64> = [5usize, 0, 3]
            .into_iter()
            .flat_map(|rg| rg_rows[rg].iter())
            .filter(|r| {
                r.tag == 2
                    && r.wkb
                        .as_deref()
                        .is_some_and(|w| ref_wkb_matches_bbox(w, &wide_q, false))
            })
            .map(|r| r.id)
            .collect();
        let got_discont = read_ids_reader(
            &arrow_file,
            &file_bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_rows(discont_rows)
                .with_filters(compound_filters),
        );
        assert_eq!(got_discont, expected_discont);

        // Nested struct-ancestor NULL synthesis with bbox filter on required inner leaf `s.inner_g`.
        let origin_q = BoundingBox::new(0.5, 1.5, 0.5, 1.5);
        let expected_struct_ids: Vec<i64> = all_rows
            .iter()
            .filter(|r| {
                if !r.struct_present {
                    return false;
                }
                let wkb = r.wkb.as_deref().unwrap_or(&[]);
                if wkb.is_empty() {
                    // Fallback point (1.0, 1.0) was written when r.wkb was None.
                    ref_wkb_matches_bbox(&wkb_point_2d(true, 1.0, 1.0), &origin_q, false)
                } else {
                    ref_wkb_matches_bbox(wkb, &origin_q, false)
                }
            })
            .map(|r| r.id)
            .collect();
        let got_struct_ids = read_ids_reader(
            &arrow_file,
            &file_bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(ColumnSelector::path(["s", "inner_g"]).bbox_intersects(origin_q)),
        );
        assert_eq!(got_struct_ids, expected_struct_ids);

        // Nested List<Binary(geoarrow.wkb)> decodes cleanly with geoarrow.wkb metadata preserved.
        let list_batches: Vec<_> = arrow_file
            .scan(ScanOptions::new().with_columns(Columns::names(["list_g"])))
            .unwrap()
            .into_reader(file_bytes.clone())
            .collect::<Result<_, _>>()
            .unwrap();
        let total_list_rows: usize = list_batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_list_rows, all_rows.len());
    }
}

// =========================================================================
// Test 2: Adversarial geometries (Inf, wraparound chunk + query, DynamicPredicateSource,
//         Geography point-only vs lines/GC/unknown + custom factory)
// =========================================================================

#[test]
fn projected_geospatial_filter_first_codecs_large_wkb_and_array_filters() {
    use arrow_array::{ArrayRef, BooleanArray};
    use par1_arrow::reader::{ColumnFilter, FetchPolicy, SchemaOptions};
    use par1_arrow::writer::Compression;
    use par1_ir::geospatial::{GeospatialKind, wkb_matches_bbox};

    struct OrBboxFilter {
        boxes: Vec<BoundingBox>,
    }

    impl ColumnFilter for OrBboxFilter {
        fn filter(&self, values: &dyn Array) -> par1_arrow::reader::Result<BooleanArray> {
            let bin = values
                .as_any()
                .downcast_ref::<BinaryArray>()
                .expect("BinaryArray");
            Ok(BooleanArray::from_iter((0..bin.len()).map(|i| {
                if bin.is_null(i) {
                    None
                } else {
                    let w = bin.value(i);
                    Some(
                        self.boxes
                            .iter()
                            .any(|q| wkb_matches_bbox(w, q, GeospatialKind::Geometry)),
                    )
                }
            })))
        }
    }

    struct NotBboxFilter {
        query: BoundingBox,
    }

    impl ColumnFilter for NotBboxFilter {
        fn filter(&self, values: &dyn Array) -> par1_arrow::reader::Result<BooleanArray> {
            let bin = values
                .as_any()
                .downcast_ref::<BinaryArray>()
                .expect("BinaryArray");
            Ok(BooleanArray::from_iter((0..bin.len()).map(|i| {
                if bin.is_null(i) {
                    None
                } else {
                    Some(!wkb_matches_bbox(
                        bin.value(i),
                        &self.query,
                        GeospatialKind::Geometry,
                    ))
                }
            })))
        }
    }

    let collect_projected_rows = |batches: &[RecordBatch]| -> Vec<(i64, Option<Vec<u8>>)> {
        let mut out = Vec::new();
        for b in batches {
            let ids = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let g_col = b.column(1);
            for i in 0..b.num_rows() {
                let wkb = if g_col.is_null(i) {
                    None
                } else if let Some(a) = g_col.as_any().downcast_ref::<BinaryArray>() {
                    Some(a.value(i).to_vec())
                } else if let Some(a) = g_col.as_any().downcast_ref::<BinaryViewArray>() {
                    Some(a.value(i).to_vec())
                } else if let Some(a) = g_col.as_any().downcast_ref::<LargeBinaryArray>() {
                    Some(a.value(i).to_vec())
                } else if let Some(d) = g_col.as_any().downcast_ref::<DictionaryArray<Int32Type>>()
                {
                    let vals = d.values().as_any().downcast_ref::<BinaryArray>().unwrap();
                    let k = d.keys().value(i) as usize;
                    Some(vals.value(k).to_vec())
                } else {
                    panic!(
                        "unexpected projected geometry array: {:?}",
                        g_col.data_type()
                    );
                };
                out.push((ids.value(i), wkb));
            }
        }
        out
    };

    // 1. Project the filtered geospatial column itself (`Columns::All`) across codecs,
    //    dict/plain encodings, and all 4 Arrow binary representations, plus FilterFirst I/O check.
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g", DataType::Binary, true).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    ]));
    let pt_empty = wkb_point_2d(true, f64::NAN, f64::NAN);
    let mp_empty_and_pt =
        wkb_collection(true, 4, &[pt_empty.clone(), wkb_point_2d(true, 1.0, 2.0)]);
    let pt_5 = wkb_point_2d(true, 5.0, 5.0);
    let pt_6 = wkb_point_2d(true, 6.0, 6.0);
    let pt_50 = wkb_point_2d(true, 50.0, 50.0);
    let pt_90 = wkb_point_2d(true, 90.0, 90.0);

    let rgs = [
        // RG 0: points inside [0,10]^2, NULL, POINT EMPTY, and MULTIPOINT(EMPTY, (1 2)).
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(BinaryArray::from_iter([
                    Some(pt_5.as_slice()),
                    None,
                    Some(pt_empty.as_slice()),
                    Some(pt_6.as_slice()),
                    Some(mp_empty_and_pt.as_slice()),
                ])),
            ],
        )
        .unwrap(),
        // RG 1: null-free RG with finite point + POINT EMPTY (guards against any all-matched skip).
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 11])),
                Arc::new(BinaryArray::from_iter([
                    Some(pt_50.as_slice()),
                    Some(pt_empty.as_slice()),
                ])),
            ],
        )
        .unwrap(),
        // RG 2: all-NULL.
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![20, 21])),
                Arc::new(BinaryArray::from_iter([None::<&[u8]>, None])),
            ],
        )
        .unwrap(),
        // RG 3: all-POINT EMPTY (bbox = None).
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![30])),
                Arc::new(BinaryArray::from_iter([Some(pt_empty.as_slice())])),
            ],
        )
        .unwrap(),
        // RG 4: disjoint far point + bulky payload column in another test below.
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![40])),
                Arc::new(BinaryArray::from_iter([Some(pt_90.as_slice())])),
            ],
        )
        .unwrap(),
    ];

    let codecs = [
        Compression::UNCOMPRESSED,
        #[cfg(feature = "snap")]
        Compression::SNAPPY,
        #[cfg(feature = "zstd")]
        Compression::ZSTD(Default::default()),
        #[cfg(feature = "lz4")]
        Compression::LZ4_RAW,
    ];

    let q_small = BoundingBox::new(0.0, 10.0, 0.0, 10.0);
    let q_huge = BoundingBox::new(-1e9, 1e9, -1e9, 1e9);

    for codec in codecs {
        for dict in [true, false] {
            let mut buf = Vec::new();
            let opts = WriteOptions::new()
                .with_embed_arrow_schema(false)
                .with_compression(codec)
                .with_column("g", ColumnOptions::new().with_dictionary(dict));
            let mut w = ParquetWriter::try_new_with(&mut buf, Arc::clone(&schema), opts).unwrap();
            for rg in &rgs {
                w.write(rg).unwrap();
                w.flush_row_group().unwrap();
            }
            w.finish().unwrap();
            let bytes = Bytes::from(buf);

            // Check projected `["id", "g"]` parity across Binary, BinaryView, LargeBinary, Dictionary.
            let targets = [
                ("binary", None, false),
                ("binary_view", None, true),
                ("large_binary", Some(DataType::LargeBinary), false),
                (
                    "dictionary",
                    Some(DataType::Dictionary(
                        Box::new(DataType::Int32),
                        Box::new(DataType::Binary),
                    )),
                    false,
                ),
            ];
            for (tag, req_ty, force_view) in targets {
                let mut file = ParquetFile::open(
                    &bytes,
                    OpenOptions::new()
                        .with_schema(SchemaOptions::new().with_force_view_types(force_view)),
                )
                .unwrap();
                if let Some(dt) = req_ty {
                    let req_schema = Arc::new(Schema::new(vec![
                        Field::new("id", DataType::Int64, false),
                        Field::new("g", dt, true).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
                    ]));
                    file = file.with_requested_schema(req_schema).unwrap();
                }

                let (pruned_batches, skips) = run_arrow_scan(
                    file.scan(
                        ScanOptions::new()
                            .with_columns(Columns::All)
                            .with_filter(col("g").bbox_intersects(q_small))
                            .with_pruning(PruningOptions::ALL),
                    )
                    .unwrap(),
                    &bytes,
                );
                let (unpruned_batches, _) = run_arrow_scan(
                    file.scan(
                        ScanOptions::new()
                            .with_columns(Columns::All)
                            .with_filter(col("g").bbox_intersects(q_small))
                            .with_pruning(no_pruning()),
                    )
                    .unwrap(),
                    &bytes,
                );
                let pruned_rows = collect_projected_rows(&pruned_batches);
                let unpruned_rows = collect_projected_rows(&unpruned_batches);
                assert_eq!(
                    pruned_rows, unpruned_rows,
                    "codec={codec:?} dict={dict} target={tag}"
                );
                assert_eq!(
                    pruned_rows,
                    vec![
                        (1, Some(pt_5.clone())),
                        (4, Some(pt_6.clone())),
                        (5, Some(mp_empty_and_pt.clone())),
                    ]
                );
                assert_eq!(
                    skips,
                    vec![
                        (1, SkipReason::StatsPruned),
                        (2, SkipReason::StatsPruned),
                        (3, SkipReason::FilteredOut),
                        (4, SkipReason::StatsPruned),
                    ]
                );
            }

            // Covering huge box must NOT leak POINT EMPTY or NULL even in null-free RG 1.
            let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
            let huge_pruned = read_ids_reader(
                &file,
                &bytes,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("g").bbox_intersects(q_huge))
                    .with_pruning(PruningOptions::ALL),
            );
            let huge_unpruned = read_ids_reader(
                &file,
                &bytes,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("g").bbox_intersects(q_huge))
                    .with_pruning(no_pruning()),
            );
            assert_eq!(huge_pruned, vec![1, 4, 5, 10, 40]);
            assert_eq!(huge_pruned, huge_unpruned);

            // ScanFilter::Column (ColumnFilter) OR and NOT connectives on plain & dict GEOMETRY.
            let or_filter = ScanFilter::Column {
                column: col("g"),
                filter: Arc::new(OrBboxFilter {
                    boxes: vec![
                        BoundingBox::new(0.0, 5.5, 0.0, 5.5),
                        BoundingBox::new(45.0, 55.0, 45.0, 55.0),
                    ],
                }),
            };
            let or_pruned = read_ids_reader(
                &file,
                &bytes,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(or_filter.clone())
                    .with_pruning(PruningOptions::ALL),
            );
            let or_unpruned = read_ids_reader(
                &file,
                &bytes,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(or_filter)
                    .with_pruning(no_pruning()),
            );
            assert_eq!(or_pruned, vec![1, 5, 10], "codec={codec:?} dict={dict}");
            assert_eq!(or_pruned, or_unpruned);

            // NOT excludes NULLs (2, 20, 21) and keeps POINT EMPTY (3, 11, 30) plus outside points (10, 40).
            let not_filter = ScanFilter::Column {
                column: col("g"),
                filter: Arc::new(NotBboxFilter { query: q_small }),
            };
            let not_pruned = read_ids_reader(
                &file,
                &bytes,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(not_filter.clone())
                    .with_pruning(PruningOptions::ALL),
            );
            let not_unpruned = read_ids_reader(
                &file,
                &bytes,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(not_filter)
                    .with_pruning(no_pruning()),
            );
            assert_eq!(
                not_pruned,
                vec![3, 10, 11, 30, 40],
                "codec={codec:?} dict={dict}"
            );
            assert_eq!(not_pruned, not_unpruned);
        }
    }

    // 2. FetchPolicy::FilterFirst with bbox_intersects + CountingSource I/O reduction.
    let ff_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g", DataType::Binary, false).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("payload", DataType::Binary, false),
    ]));
    let big_blob = vec![0xABu8; 32 * 1024];
    let mut ff_buf = Vec::new();
    let mut ff_w = ParquetWriter::try_new_with(
        &mut ff_buf,
        Arc::clone(&ff_schema),
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    for rg_i in 0..4i64 {
        let base = (rg_i as f64) * 100.0;
        let b = RecordBatch::try_new(
            Arc::clone(&ff_schema),
            vec![
                Arc::new(Int64Array::from(vec![rg_i * 10 + 1, rg_i * 10 + 2])),
                Arc::new(BinaryArray::from_iter_values([
                    wkb_point_2d(true, base + 1.0, base + 1.0),
                    wkb_point_2d(true, base + 50.0, base + 50.0),
                ])),
                Arc::new(BinaryArray::from_iter_values([&big_blob, &big_blob])),
            ],
        )
        .unwrap();
        ff_w.write(&b).unwrap();
        ff_w.flush_row_group().unwrap();
    }
    ff_w.finish().unwrap();
    let ff_bytes = Bytes::from(ff_buf);
    let ff_file = ParquetFile::open(&ff_bytes, OpenOptions::default()).unwrap();
    let counting = CountingSource::new(ff_bytes.clone());

    let q_ff = BoundingBox::new(100.0, 110.0, 100.0, 110.0);
    let (ff_pruned, ff_skips) = run_arrow_scan(
        ff_file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::All)
                    .with_fetch_policy(FetchPolicy::FilterFirst)
                    .with_filter(col("g").bbox_intersects(q_ff))
                    .with_pruning(PruningOptions::ALL),
            )
            .unwrap(),
        &counting,
    );
    let pruned_io = counting.bytes_read();
    counting.reset();
    let (ff_unpruned, _) = run_arrow_scan(
        ff_file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::All)
                    .with_fetch_policy(FetchPolicy::FilterFirst)
                    .with_filter(col("g").bbox_intersects(q_ff))
                    .with_pruning(no_pruning()),
            )
            .unwrap(),
        &counting,
    );
    let unpruned_io = counting.bytes_read();
    assert_eq!(collect_ids(&ff_pruned), vec![11]);
    assert_eq!(collect_ids(&ff_pruned), collect_ids(&ff_unpruned));
    assert_eq!(
        ff_skips,
        vec![
            (0, SkipReason::StatsPruned),
            (2, SkipReason::StatsPruned),
            (3, SkipReason::StatsPruned),
        ]
    );
    assert!(
        pruned_io < unpruned_io,
        "FilterFirst + bbox pruning must reduce I/O: pruned={pruned_io}, unpruned={unpruned_io}"
    );

    // 3. Large >100KB polygon WKB + all 28 ISO WKB codes end-to-end.
    let mut ring = Vec::with_capacity(6501);
    for i in 0..6500usize {
        let a = (i as f64) * std::f64::consts::TAU / 6500.0;
        ring.push((10.0 + 2.0 * a.cos(), 20.0 + 2.0 * a.sin()));
    }
    ring.push(ring[0]);
    let big_poly = wkb_polygon_2d(true, &[&ring]);
    assert!(big_poly.len() > 100 * 1024);

    let mut all_28: Vec<Vec<u8>> = Vec::with_capacity(29);
    for dim_off in [0u32, 1000, 2000, 3000] {
        let n_coords = match dim_off {
            0 => 2,
            1000 | 2000 => 3,
            _ => 4,
        };
        let push_pt = |buf: &mut Vec<u8>, base: f64| {
            for c in 0..n_coords {
                push_f64(buf, true, base + c as f64);
            }
        };
        let mk_pt = |base: f64| {
            let mut b = Vec::new();
            b.push(1);
            push_u32(&mut b, true, 1 + dim_off);
            push_pt(&mut b, base);
            b
        };
        let mk_ls = |base: f64| {
            let mut b = Vec::new();
            b.push(1);
            push_u32(&mut b, true, 2 + dim_off);
            push_u32(&mut b, true, 2);
            push_pt(&mut b, base);
            push_pt(&mut b, base + 1.0);
            b
        };
        let mk_poly = |base: f64| {
            let mut b = Vec::new();
            b.push(1);
            push_u32(&mut b, true, 3 + dim_off);
            push_u32(&mut b, true, 1);
            push_u32(&mut b, true, 4);
            push_pt(&mut b, base);
            push_pt(&mut b, base + 1.0);
            push_pt(&mut b, base + 2.0);
            push_pt(&mut b, base);
            b
        };
        let pt = mk_pt(100.0);
        let ls = mk_ls(100.0);
        let poly = mk_poly(100.0);
        all_28.push(pt.clone());
        all_28.push(ls.clone());
        all_28.push(poly.clone());
        all_28.push(wkb_collection(true, 4 + dim_off, std::slice::from_ref(&pt)));
        all_28.push(wkb_collection(true, 5 + dim_off, std::slice::from_ref(&ls)));
        all_28.push(wkb_collection(
            true,
            6 + dim_off,
            std::slice::from_ref(&poly),
        ));
        all_28.push(wkb_collection(true, 7 + dim_off, &[pt]));
    }
    all_28.push(big_poly.clone());

    let ids_28: Vec<i64> = (0..all_28.len() as i64).collect();
    let batch_28 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ids_28)) as ArrayRef,
            Arc::new(BinaryArray::from_iter_values(
                all_28.iter().map(Vec::as_slice),
            )) as ArrayRef,
        ],
    )
    .unwrap();
    #[cfg(feature = "zstd")]
    let big_codec = Compression::ZSTD(Default::default());
    #[cfg(not(feature = "zstd"))]
    let big_codec = Compression::UNCOMPRESSED;
    let mut buf_28 = Vec::new();
    let mut w_28 = ParquetWriter::try_new_with(
        &mut buf_28,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_compression(big_codec),
    )
    .unwrap();
    w_28.write(&batch_28).unwrap();
    w_28.finish().unwrap();
    let bytes_28 = Bytes::from(buf_28);
    let footer_28 = decode_footer(&bytes_28, &MetadataOptions::new()).unwrap();
    let gtypes_28 = footer_28
        .row_group(0)
        .column(1)
        .geospatial_statistics()
        .unwrap()
        .geospatial_types()
        .unwrap();
    assert_eq!(gtypes_28.len(), 28);

    let file_28 = ParquetFile::open(&bytes_28, OpenOptions::default()).unwrap();
    let (big_hit, _) = run_arrow_scan(
        file_28
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::All)
                    .with_filter(col("g").bbox_intersects(BoundingBox::new(8.0, 12.0, 18.0, 22.0))),
            )
            .unwrap(),
        &bytes_28,
    );
    let hit_rows = collect_projected_rows(&big_hit);
    assert_eq!(hit_rows, vec![(28, Some(big_poly))]);
    let big_miss = read_ids_reader(
        &file_28,
        &bytes_28,
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_filter(col("g").bbox_intersects(BoundingBox::new(-50.0, -40.0, -50.0, -40.0))),
    );
    assert!(big_miss.is_empty());
}

#[test]
fn multipart_partial_nan_and_component_wise_end_to_end() {
    use par1_ir::geospatial::wkb_matches_bbox;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g", DataType::Binary, false).with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
    ]));
    let mk_rg = |rows: &[(i64, Vec<u8>)]| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|(id, _)| *id))),
                Arc::new(BinaryArray::from_iter_values(
                    rows.iter().map(|(_, w)| w.as_slice()),
                )),
            ],
        )
        .unwrap()
    };

    let r0_inf_nan = wkb_point_2d(true, f64::INFINITY, f64::NAN);
    let r1_mp_partial_nan = wkb_collection(
        true,
        4,
        &[
            wkb_point_2d(true, 1.0, f64::NAN),
            wkb_point_2d(true, f64::NAN, 2.0),
        ],
    );
    let r2_ls_partial_nan = wkb_linestring_2d(true, &[(1.0, f64::NAN), (f64::NAN, 2.0)]);
    let r3_hetero_gc = wkb_collection(
        true,
        7,
        &[
            wkb_point_z(true, 5.0, 5.0, 10.0),
            wkb_point_m(true, 5.0, 5.0, 50.0),
        ],
    );
    let r4_mls_gap = wkb_collection(
        true,
        5,
        &[
            wkb_linestring_2d(true, &[(0.0, 0.0), (1.0, 1.0)]),
            wkb_linestring_2d(false, &[(9.0, 9.0), (10.0, 10.0)]),
        ],
    );
    let r5_mpoly_gap = wkb_collection(
        true,
        6,
        &[
            wkb_polygon_2d(
                true,
                &[&[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)]],
            ),
            wkb_polygon_2d(
                false,
                &[&[
                    (9.0, 9.0),
                    (10.0, 9.0),
                    (10.0, 10.0),
                    (9.0, 10.0),
                    (9.0, 9.0),
                ]],
            ),
        ],
    );
    let r6_gc_gap = wkb_collection(
        true,
        7,
        &[
            wkb_point_2d(true, 0.5, 0.5),
            wkb_linestring_2d(true, &[(9.0, 9.0), (10.0, 10.0)]),
        ],
    );

    let mut buf = Vec::new();
    let mut w = ParquetWriter::try_new_with(
        &mut buf,
        Arc::clone(&schema),
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    for rg in [
        mk_rg(&[(0, r0_inf_nan.clone())]),
        mk_rg(&[(1, r1_mp_partial_nan.clone())]),
        mk_rg(&[(2, r2_ls_partial_nan.clone())]),
        mk_rg(&[(3, r3_hetero_gc.clone())]),
        mk_rg(&[
            (4, r4_mls_gap.clone()),
            (5, r5_mpoly_gap.clone()),
            (6, r6_gc_gap.clone()),
        ]),
    ] {
        w.write(&rg).unwrap();
        w.flush_row_group().unwrap();
    }
    w.finish().unwrap();
    let bytes = Bytes::from(buf);

    let footer = decode_footer(&bytes, &MetadataOptions::new()).unwrap();
    assert_eq!(
        footer
            .row_group(0)
            .column(1)
            .geospatial_statistics()
            .unwrap()
            .bbox(),
        None
    );
    assert_eq!(
        footer
            .row_group(0)
            .column(1)
            .geospatial_statistics()
            .unwrap()
            .geospatial_types(),
        Some(&[1][..])
    );
    assert_eq!(
        footer
            .row_group(1)
            .column(1)
            .geospatial_statistics()
            .unwrap()
            .bbox(),
        Some(&BoundingBox::new(1.0, 1.0, 2.0, 2.0))
    );
    assert_eq!(
        footer
            .row_group(2)
            .column(1)
            .geospatial_statistics()
            .unwrap()
            .bbox(),
        Some(&BoundingBox::new(1.0, 1.0, 2.0, 2.0))
    );
    // Inconsistent Z/M children in 2D GeometryCollection poison chunk statistics to None.
    assert_eq!(footer.row_group(3).column(1).geospatial_statistics(), None);

    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    let scan_parity = |q: BoundingBox| -> Vec<i64> {
        let pruned = read_ids_reader(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("g").bbox_intersects(q))
                .with_pruning(PruningOptions::ALL),
        );
        let unpruned = read_ids_reader(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("g").bbox_intersects(q))
                .with_pruning(no_pruning()),
        );
        assert_eq!(pruned, unpruned, "pruning mismatch for {q:?}");
        pruned
    };

    // RG 0 (POINT(Inf, NaN)) and RG 3 (inconsistent GC) fail closed on [0, 1]^2;
    // RG 4 (gap-bracketing MultiLineString/MultiPolygon/GC) all match [0, 1]^2.
    let q0 = BoundingBox::new(0.0, 1.0, 0.0, 1.0);
    assert!(wkb_matches_bbox(
        &r0_inf_nan,
        &q0,
        par1_ir::geospatial::GeospatialKind::Geometry
    ));
    assert!(prune_row_groups_by_bbox(&file, "g", &q0, false).unwrap()[0]);
    assert_eq!(scan_parity(q0), vec![0, 3, 4, 5, 6]);

    // RG 1 (MULTIPOINT((1, NaN), (NaN, 2))) has chunk bbox [1,1,2,2] kept at RG level,
    // but component-wise row evaluation filters row 1 out, whereas RG 2 (LINESTRING((1, NaN), (NaN, 2))) matches!
    let q_exact_12 = BoundingBox::new(1.0, 1.0, 2.0, 2.0);
    assert!(!wkb_matches_bbox(
        &r1_mp_partial_nan,
        &q_exact_12,
        par1_ir::geospatial::GeospatialKind::Geometry
    ));
    assert!(wkb_matches_bbox(
        &r2_ls_partial_nan,
        &q_exact_12,
        par1_ir::geospatial::GeospatialKind::Geometry
    ));
    let mask_12 = prune_row_groups_by_bbox(&file, "g", &q_exact_12, false).unwrap();
    assert!(mask_12[1] && mask_12[2]);
    assert_eq!(scan_parity(q_exact_12), vec![0, 2, 3]);

    // Partial-NaN LINESTRING does NOT match [1, 1] x [0, 0] (disjoint Y).
    let q_disjoint_y = BoundingBox::new(1.0, 1.0, 0.0, 0.0);
    assert!(!wkb_matches_bbox(
        &r2_ls_partial_nan,
        &q_disjoint_y,
        par1_ir::geospatial::GeospatialKind::Geometry
    ));
    assert_eq!(scan_parity(q_disjoint_y), vec![0, 3, 4, 5]);

    // Gap query [4, 6]^2 rejects all three multi-part geometries (rows 4, 5, 6); only fail-closed rows 0 & 3 survive.
    let q_gap = BoundingBox::new(4.0, 6.0, 4.0, 6.0);
    assert_eq!(scan_parity(q_gap), vec![0, 3]);

    // 4D Z/M query on RG 3: inconsistent GC fails closed at both RG and row level.
    let q_4d = BoundingBox::new(0.0, 10.0, 0.0, 10.0)
        .with_z_range(5.0, 15.0)
        .with_m_range(40.0, 60.0);
    assert!(wkb_matches_bbox(
        &r3_hetero_gc,
        &q_4d,
        par1_ir::geospatial::GeospatialKind::Geometry
    ));
    assert!(prune_row_groups_by_bbox(&file, "g", &q_4d, false).unwrap()[3]);
    assert!(scan_parity(q_4d).contains(&3));

    // GEOGRAPHY MULTIPOINT((170, 0), (-170, 0)) with wrapped chunk bbox [170, -170, 0, 0]:
    // RG pruning keeps RG 0 for antimeridian gap [180, 180], row-level component check rejects it.
    let geog_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("g", DataType::Binary, false)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
    ]));
    let anti_mp = wkb_collection(
        true,
        4,
        &[
            wkb_point_2d(true, 170.0, 0.0),
            wkb_point_2d(true, -170.0, 0.0),
        ],
    );
    let batch_geog = RecordBatch::try_new(
        Arc::clone(&geog_schema),
        vec![
            Arc::new(Int64Array::from(vec![1i64])),
            Arc::new(BinaryArray::from_iter_values([&anti_mp])),
        ],
    )
    .unwrap();
    let mut buf_geog = Vec::new();
    let mut w_geog = ParquetWriter::try_new_with(
        &mut buf_geog,
        geog_schema,
        WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    w_geog.write(&batch_geog).unwrap();
    w_geog.finish().unwrap();
    let bytes_geog = rewrite_footer(&Bytes::from(buf_geog), |_, _, rgs| {
        rgs[0]
            .column_mut(1)
            .set_geospatial_statistics(Some(GeospatialStatistics::new(
                Some(BoundingBox::new(170.0, -170.0, 0.0, 0.0)),
                Some(vec![4]),
            )));
    });
    let f_geog = ParquetFile::open(&bytes_geog, OpenOptions::default()).unwrap();
    let q_seam = BoundingBox::new(180.0, 180.0, 0.0, 0.0);
    assert_eq!(
        prune_row_groups_by_bbox(&f_geog, "g", &q_seam, false).unwrap(),
        vec![true]
    );
    let (seam_pruned, seam_skips) = run_arrow_scan(
        f_geog
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("g").bbox_intersects(q_seam))
                    .with_pruning(PruningOptions::ALL),
            )
            .unwrap(),
        &bytes_geog,
    );
    let seam_unpruned = read_ids_reader(
        &f_geog,
        &bytes_geog,
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_filter(col("g").bbox_intersects(q_seam))
            .with_pruning(no_pruning()),
    );
    assert!(collect_ids(&seam_pruned).is_empty());
    assert!(seam_unpruned.is_empty());
    assert_eq!(seam_skips, vec![(0, SkipReason::FilteredOut)]);
}
