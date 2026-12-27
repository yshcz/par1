//! Writer invariant verification for `GEOMETRY` and `GEOGRAPHY` columns
//! across encodings, DataPage versions, statistics levels, storage types,
//! nested containers, and all-null / empty / malformed WKB chunks.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use par1_arrow::schema::{
    ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, GEOARROW_WKB_EXTENSION_NAME,
};
use par1_arrow::writer::{
    ColumnOptions, Compression, DataPageVersion, Encoding, ParquetWriter, StatisticsLevel,
    WriteOptions,
};

use crate::helpers::invariants;

fn wkb_point_2d(x: f64, y: f64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(21);
    buf.push(1);
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&x.to_le_bytes());
    buf.extend_from_slice(&y.to_le_bytes());
    buf
}

fn wkb_point_empty() -> Vec<u8> {
    wkb_point_2d(f64::NAN, f64::NAN)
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

#[test]
fn geospatial_writer_invariants_across_encodings_versions_and_stat_levels() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("geom", DataType::Binary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        Field::new("geom_view", DataType::BinaryView, true)
            .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
        Field::new("geog", DataType::LargeBinary, true)
            .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"karney"}"#)),
        Field::new(
            "nested",
            DataType::List(Arc::new(
                Field::new("item", DataType::Binary, true)
                    .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
            )),
            true,
        ),
    ]));

    let make_list = |rows: &[Option<&[Option<Vec<u8>>]>]| -> ArrayRef {
        let mut builder = ListBuilder::new(BinaryBuilder::new()).with_field(Arc::new(
            Field::new("item", DataType::Binary, true)
                .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        ));
        for row in rows {
            match row {
                None => builder.append_null(),
                Some(items) => {
                    for item in *items {
                        match item {
                            None => builder.values().append_null(),
                            Some(wkb) => builder.values().append_value(wkb),
                        }
                    }
                    builder.append(true);
                }
            }
        }
        Arc::new(builder.finish())
    };

    let p0 = wkb_point_2d(1.0, 2.0);
    let p1 = wkb_point_2d(-3.5, 4.25);
    let empty = wkb_point_empty();
    let bad = vec![0x01, 0xff, 0x00];

    // RG 0: valid points + NULL; RG 1: all-NULL (must still omit ColumnIndex);
    // RG 2: empty geometry + corrupt WKB (poisons GeospatialStatistics -> None).
    let batches = [
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2])),
                Arc::new(BinaryArray::from_iter([
                    Some(p0.as_slice()),
                    None,
                    Some(p1.as_slice()),
                ])),
                Arc::new(BinaryViewArray::from_iter([
                    Some(p0.as_slice()),
                    Some(p1.as_slice()),
                    None,
                ])),
                Arc::new(LargeBinaryArray::from_iter([
                    Some(p0.as_slice()),
                    None,
                    Some(p1.as_slice()),
                ])),
                make_list(&[
                    Some(&[Some(p0.clone()), None]),
                    None,
                    Some(&[Some(p1.clone())]),
                ]),
            ],
        )
        .unwrap(),
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![3, 4])),
                Arc::new(BinaryArray::from_iter([None::<&[u8]>, None])),
                Arc::new(BinaryViewArray::from_iter([None::<&[u8]>, None])),
                Arc::new(LargeBinaryArray::from_iter([None::<&[u8]>, None])),
                make_list(&[None, Some(&[None])]),
            ],
        )
        .unwrap(),
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![5, 6])),
                Arc::new(BinaryArray::from_iter([
                    Some(empty.as_slice()),
                    Some(bad.as_slice()),
                ])),
                Arc::new(BinaryViewArray::from_iter([Some(empty.as_slice()), None])),
                Arc::new(LargeBinaryArray::from_iter([
                    Some(p0.as_slice()),
                    Some(p1.as_slice()),
                ])),
                make_list(&[Some(&[Some(empty.clone())]), Some(&[Some(p0.clone())])]),
            ],
        )
        .unwrap(),
    ];

    let configs = [
        (
            true,
            Encoding::PLAIN,
            DataPageVersion::V1,
            StatisticsLevel::Page,
        ),
        (
            false,
            Encoding::PLAIN,
            DataPageVersion::V2,
            StatisticsLevel::Page,
        ),
        (
            false,
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            DataPageVersion::V1,
            StatisticsLevel::Chunk,
        ),
        (
            false,
            Encoding::DELTA_BYTE_ARRAY,
            DataPageVersion::V2,
            StatisticsLevel::Page,
        ),
        (
            true,
            Encoding::PLAIN,
            DataPageVersion::V1,
            StatisticsLevel::None,
        ),
    ];

    for (dict, enc, version, stat_level) in configs {
        let mut opts = WriteOptions::new()
            .with_data_page_version(version)
            .with_data_page_rows(1)
            .with_statistics(stat_level)
            .with_page_header_statistics(stat_level == StatisticsLevel::Page)
            .with_offset_index(true);
        let geo_col_opts = ColumnOptions::new()
            .with_dictionary(dict)
            .with_encoding(enc);
        for path in [
            vec!["geom"],
            vec!["geom_view"],
            vec!["geog"],
            vec!["nested", "list", "item"],
        ] {
            let parts: Vec<String> = path.into_iter().map(str::to_owned).collect();
            opts = opts.with_column(parts, geo_col_opts.clone());
        }

        let mut buf = Vec::new();
        let mut writer =
            ParquetWriter::try_new_with(&mut buf, Arc::clone(&schema), opts.clone()).unwrap();
        for batch in &batches {
            writer.write(batch).unwrap();
            writer.flush_row_group().unwrap();
        }
        writer.finish().unwrap();

        let bytes = Bytes::from(buf);
        let errs = invariants::failures(&bytes, Some(&opts));
        assert!(
            errs.is_empty(),
            "invariants failed for dict={dict} enc={enc:?} version={version:?} stats={stat_level:?}: {errs:#?}"
        );

        // Verify OffsetIndex is still written on geospatial columns even though ColumnIndex is omitted.
        let meta = invariants::read_metadata(&bytes);
        for rg_idx in 0..meta.num_row_groups() {
            let pi = meta.page_index_for_row_group(rg_idx);
            for geo_col in [1usize, 2, 3, 4] {
                assert!(
                    pi.column_index(geo_col).is_none(),
                    "rg {rg_idx} col {geo_col} must not have ColumnIndex"
                );
                assert!(
                    pi.offset_index(geo_col).is_some(),
                    "rg {rg_idx} col {geo_col} must retain OffsetIndex"
                );
            }
        }
    }
}

fn wkb_large_polygon(num_segments: usize, cx: f64, cy: f64, radius: f64) -> Vec<u8> {
    let mut ring = Vec::with_capacity(num_segments + 1);
    for i in 0..num_segments {
        let angle = (i as f64) * std::f64::consts::TAU / (num_segments as f64);
        ring.push((cx + radius * angle.cos(), cy + radius * angle.sin()));
    }
    ring.push(ring[0]);
    let mut buf = Vec::with_capacity(13 + ring.len() * 16);
    buf.push(1);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&(ring.len() as u32).to_le_bytes());
    for (x, y) in ring {
        buf.extend_from_slice(&x.to_le_bytes());
        buf.extend_from_slice(&y.to_le_bytes());
    }
    buf
}

#[test]
fn geospatial_nested_containers_large_wkb_and_compression_invariants() {
    use par1_arrow::reader::{OpenOptions, ParquetFile, ScanOptions};
    use par1_format::metadata::{MetadataOptions, decode_footer};
    use par1_format::page_header::{PageHeaderOptions, PageKind, decode_page_header};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    // 1. Nested containers: Struct, List, FixedSizeList, Map<Int32, GEOMETRY>, Map<GEOMETRY, Int32>
    //    under both coerce_types=false and coerce_types=true.
    let p_a = wkb_point_2d(1.0, 2.0);
    let p_b = wkb_point_2d(3.0, 4.0);
    let p_c = wkb_point_2d(5.0, 6.0);

    let geom_field = |name: &str, nullable: bool, meta: &str| {
        Field::new(name, DataType::Binary, nullable).with_metadata(geo_meta(meta))
    };

    let struct_fields = Fields::from(vec![
        geom_field("g", false, r#"{"crs":"OGC:CRS84"}"#),
        geom_field("gg", true, r#"{"crs":"OGC:CRS84","edges":"spherical"}"#),
    ]);
    let struct_arr = StructArray::new(
        struct_fields.clone(),
        vec![
            Arc::new(BinaryArray::from_iter_values([&p_a, &p_b])) as ArrayRef,
            Arc::new(BinaryArray::from_iter([Some(p_c.as_slice()), None])) as ArrayRef,
        ],
        None,
    );

    let list_item = Arc::new(geom_field("item", true, r#"{"crs":"OGC:CRS84"}"#));
    let mut lb = ListBuilder::new(BinaryBuilder::new()).with_field(Arc::clone(&list_item));
    lb.values().append_value(&p_a);
    lb.values().append_value(&p_b);
    lb.append(true);
    lb.values().append_value(&p_c);
    lb.append(true);
    let list_arr = lb.finish();

    let fsl_item = Arc::new(geom_field("item", false, r#"{"crs":"OGC:CRS84"}"#));
    let mut fslb =
        FixedSizeListBuilder::new(BinaryBuilder::new(), 2).with_field(Arc::clone(&fsl_item));
    fslb.values().append_value(&p_a);
    fslb.values().append_value(&p_b);
    fslb.append(true);
    fslb.values().append_value(&p_b);
    fslb.values().append_value(&p_c);
    fslb.append(true);
    let fsl_arr = fslb.finish();

    let mut mb_val = MapBuilder::new(None, Int32Builder::new(), BinaryBuilder::new())
        .with_values_field(geom_field("values", true, r#"{"crs":"OGC:CRS84"}"#));
    mb_val.keys().append_value(10);
    mb_val.values().append_value(&p_a);
    mb_val.append(true).unwrap();
    mb_val.keys().append_value(20);
    mb_val.values().append_value(&p_b);
    mb_val.append(true).unwrap();
    let map_val_arr = mb_val.finish();

    let mut mb_key = MapBuilder::new(None, BinaryBuilder::new(), Int32Builder::new())
        .with_keys_field(geom_field("keys", false, r#"{"crs":"OGC:CRS84"}"#));
    mb_key.keys().append_value(&p_a);
    mb_key.values().append_value(100);
    mb_key.append(true).unwrap();
    mb_key.keys().append_value(&p_c);
    mb_key.values().append_value(200);
    mb_key.append(true).unwrap();
    let map_key_arr = mb_key.finish();

    let schema_nested = Arc::new(Schema::new(vec![
        Field::new("s", DataType::Struct(struct_fields), false),
        Field::new("l", list_arr.data_type().clone(), false),
        Field::new("fl", fsl_arr.data_type().clone(), false),
        Field::new("m_val", map_val_arr.data_type().clone(), false),
        Field::new("m_key", map_key_arr.data_type().clone(), false),
    ]));
    let batch_nested = RecordBatch::try_new(
        Arc::clone(&schema_nested),
        vec![
            Arc::new(struct_arr),
            Arc::new(list_arr),
            Arc::new(fsl_arr),
            Arc::new(map_val_arr),
            Arc::new(map_key_arr),
        ],
    )
    .unwrap();

    for coerce in [false, true] {
        let opts = WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_coerce_types(coerce);
        let mut buf = Vec::new();
        let mut writer =
            ParquetWriter::try_new_with(&mut buf, Arc::clone(&schema_nested), opts.clone())
                .unwrap();
        writer.write(&batch_nested).unwrap();
        writer.finish().unwrap();

        let bytes = Bytes::from(buf);
        let errs = invariants::failures(&bytes, Some(&opts));
        assert!(
            errs.is_empty(),
            "nested geospatial invariants failed for coerce_types={coerce}: {errs:#?}"
        );

        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        let read_schema = file.arrow_schema();
        // Verify geoarrow.wkb extension metadata survives on every nested container leaf.
        let check_ext = |field: &Field, label: &str| {
            assert_eq!(
                field
                    .metadata()
                    .get(ARROW_EXTENSION_NAME_KEY)
                    .map(String::as_str),
                Some(GEOARROW_WKB_EXTENSION_NAME),
                "coerce_types={coerce}: missing geoarrow.wkb on {label}"
            );
        };
        if let DataType::Struct(sf) = read_schema.field(0).data_type() {
            check_ext(&sf[0], "s.g");
            check_ext(&sf[1], "s.gg");
        } else {
            panic!("expected Struct for s");
        }
        if let DataType::List(lf) = read_schema.field(1).data_type() {
            check_ext(lf, "l.item");
        } else {
            panic!("expected List for l");
        }
        if let DataType::List(flf) = read_schema.field(2).data_type() {
            check_ext(flf, "fl.item");
        } else {
            panic!("expected List for fl without embedded schema");
        }
        if let DataType::Map(entry, _) = read_schema.field(3).data_type()
            && let DataType::Struct(mf) = entry.data_type()
        {
            check_ext(&mf[1], "m_val.value");
        } else {
            panic!("expected Map for m_val");
        }
        if let DataType::Map(entry, _) = read_schema.field(4).data_type()
            && let DataType::Struct(mf) = entry.data_type()
        {
            check_ext(&mf[0], "m_key.key");
        } else {
            panic!("expected Map for m_key");
        }

        let batches: Vec<RecordBatch> = file
            .scan(ScanOptions::new())
            .unwrap()
            .into_reader(bytes)
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        let m_val_out = batches[0]
            .column(3)
            .as_any()
            .downcast_ref::<MapArray>()
            .unwrap();
        let m_val_bins = m_val_out
            .values()
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap();
        assert_eq!(m_val_bins.value(0), p_a.as_slice());
        assert_eq!(m_val_bins.value(1), p_b.as_slice());
        let m_key_out = batches[0]
            .column(4)
            .as_any()
            .downcast_ref::<MapArray>()
            .unwrap();
        let m_key_bins = m_key_out
            .keys()
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap();
        assert_eq!(m_key_bins.value(0), p_a.as_slice());
        assert_eq!(m_key_bins.value(1), p_c.as_slice());
    }

    // 2. Large WKB polygons (>4KB and >64KB) with small data_page_bytes across GEOMETRY & GEOGRAPHY.
    let poly_4k = wkb_large_polygon(300, 10.0, 20.0, 2.0);
    let poly_64k = wkb_large_polygon(5000, -30.0, 40.0, 5.0);
    assert!(poly_4k.len() > 4 * 1024);
    assert!(poly_64k.len() > 64 * 1024);
    let schema_big = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        geom_field("g_geom", false, r#"{"crs":"OGC:CRS84"}"#),
        geom_field(
            "g_geog",
            false,
            r#"{"crs":"OGC:CRS84","edges":"spherical"}"#,
        ),
    ]));
    let batch_big = RecordBatch::try_new(
        Arc::clone(&schema_big),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(BinaryArray::from_iter_values([&poly_4k, &poly_64k])),
            Arc::new(BinaryArray::from_iter_values([&poly_4k, &poly_64k])),
        ],
    )
    .unwrap();
    let opts_big = WriteOptions::new()
        .with_embed_arrow_schema(false)
        .with_data_page_bytes(1024)
        .with_compression(Compression::ZSTD(Default::default()));
    let mut buf_big = Vec::new();
    let mut w_big =
        ParquetWriter::try_new_with(&mut buf_big, Arc::clone(&schema_big), opts_big.clone())
            .unwrap();
    w_big.write(&batch_big).unwrap();
    w_big.finish().unwrap();
    let bytes_big = Bytes::from(buf_big);
    let errs_big = invariants::failures(&bytes_big, Some(&opts_big));
    assert!(
        errs_big.is_empty(),
        "large WKB invariants failed: {errs_big:#?}"
    );

    let f_big = ParquetFile::open(&bytes_big, OpenOptions::default()).unwrap();
    let big_batches: Vec<RecordBatch> = f_big
        .scan(ScanOptions::new())
        .unwrap()
        .into_reader(bytes_big)
        .collect::<Result<_, _>>()
        .unwrap();
    let out_geom = big_batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<BinaryArray>()
        .unwrap();
    let out_geog = big_batches[0]
        .column(2)
        .as_any()
        .downcast_ref::<BinaryArray>()
        .unwrap();
    assert_eq!(out_geom.value(0), poly_4k.as_slice());
    assert_eq!(out_geom.value(1), poly_64k.as_slice());
    assert_eq!(out_geog.value(0), poly_4k.as_slice());
    assert_eq!(out_geog.value(1), poly_64k.as_slice());

    // 3. Compressed DataPageV2 geospatial round-trip across codecs, including an incompressible
    //    high-entropy WKB page where the writer leaves DataPageV2.is_compressed = false.
    let mut rng = StdRng::seed_from_u64(0x9E37_79B9_7F4A_7C15);
    let mut random_line = Vec::with_capacity(9 + 64 * 16);
    random_line.push(1);
    random_line.extend_from_slice(&2u32.to_le_bytes()); // LineString 2D
    random_line.extend_from_slice(&64u32.to_le_bytes());
    for _ in 0..128 {
        // 61 high-entropy bits per f64 (always finite, non-NaN, non-Inf).
        let bits = (rng.random::<u64>() & 0x80FF_FFFF_FFFF_FFFF) | 0x3F00_0000_0000_0000;
        random_line.extend_from_slice(&f64::from_bits(bits).to_le_bytes());
    }
    let high_entropy_wkbs = [random_line];
    let schema_v2 = Arc::new(Schema::new(vec![geom_field(
        "g",
        false,
        r#"{"crs":"OGC:CRS84"}"#,
    )]));
    let batch_v2 = RecordBatch::try_new(
        Arc::clone(&schema_v2),
        vec![Arc::new(BinaryArray::from_iter_values(
            high_entropy_wkbs.iter().map(Vec::as_slice),
        ))],
    )
    .unwrap();
    for codec in [
        Compression::SNAPPY,
        Compression::ZSTD(Default::default()),
        Compression::LZ4_RAW,
    ] {
        let opts_v2 = WriteOptions::new()
            .with_embed_arrow_schema(false)
            .with_data_page_version(DataPageVersion::V2)
            .with_compression(codec)
            .with_column(
                "g",
                ColumnOptions::new()
                    .with_dictionary(false)
                    .with_encoding(Encoding::PLAIN),
            );
        let mut buf = Vec::new();
        let mut w =
            ParquetWriter::try_new_with(&mut buf, Arc::clone(&schema_v2), opts_v2.clone()).unwrap();
        w.write(&batch_v2).unwrap();
        w.finish().unwrap();
        let bytes = Bytes::from(buf);
        let errs = invariants::failures(&bytes, Some(&opts_v2));
        assert!(
            errs.is_empty(),
            "DataPageV2 codec {codec:?} invariants failed: {errs:#?}"
        );

        let footer = decode_footer(&bytes, &MetadataOptions::new()).unwrap();
        let chunk = footer.row_group(0).column(0);
        let start = chunk.data_page_offset() as usize;
        let (hdr, _) = decode_page_header(&bytes[start..], &PageHeaderOptions::new()).unwrap();
        match hdr.kind {
            PageKind::DataPageV2(v2) => {
                assert!(
                    !v2.is_compressed,
                    "expected incompressible DataPageV2 page under {codec:?}"
                );
            }
            other => panic!("expected DataPageV2, got {other:?}"),
        }

        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        let read_batches: Vec<RecordBatch> = file
            .scan(ScanOptions::new())
            .unwrap()
            .into_reader(bytes)
            .collect::<Result<_, _>>()
            .unwrap();
        let out = read_batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap();
        assert_eq!(out.len(), high_entropy_wkbs.len());
        for (i, expected) in high_entropy_wkbs.iter().enumerate() {
            assert_eq!(out.value(i), expected.as_slice());
        }
    }
}
