//! End-to-end integration tests for `par1::row` geospatial wrappers
//! (`Geometry`, `Geography`), `#[parquet(geometry/geography)]` derive
//! attributes, `projjson:<key>` file metadata propagation across sync and async
//! row readers, zero-copy borrowed WKB slices, and `GeospatialCol` bbox
//! pushdown parity.
#![cfg(all(feature = "reader", feature = "writer", feature = "derive"))]

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::io;
use std::ops::Range;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use bytes::Bytes;
use par1::format::errors::ParquetErrorKind;
use par1::format::types::{EdgeInterpolationAlgorithm, LogicalType};
use par1::io::{AsyncReadAt, IoFuture};
use par1::ir::schema::{BinaryLayout, IrField, IrSchema, IrType};
use par1::ir::{IrBatch, IrData};
use par1::reader::{
    Columns, OpenOptions, ParquetFile, PruningOptions, ScanOptions, SchemaOptions, col,
};
use par1::row::{
    AsyncRowWriter, Geography, Geometry, GeospatialCol, ParquetRowView, ParquetSchema,
    ParquetWrite, RowWriter, iter_batch, read_from_bytes, write_to_bytes,
};
use par1::writer::{ParquetWriter, WriteOptions};
use par1::{BoundingBox, ParquetRead as DeriveRead, ParquetRow, ParquetWrite as DeriveWrite};

#[derive(Clone)]
struct MemAsyncSource(Bytes);

impl AsyncReadAt for MemAsyncSource {
    fn size(&self) -> IoFuture<u64> {
        let len = self.0.len() as u64;
        Box::pin(std::future::ready(Ok(len)))
    }

    fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
        let start = range.start as usize;
        let end = range.end as usize;
        let res = if range.start > range.end || end > self.0.len() {
            Err(io::Error::new(io::ErrorKind::UnexpectedEof, "out of range"))
        } else {
            Ok(self.0.slice(start..end))
        };
        Box::pin(std::future::ready(res))
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn wkb_point(x: f64, y: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(21);
    out.push(1u8);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&x.to_le_bytes());
    out.extend_from_slice(&y.to_le_bytes());
    out
}

fn wkb_linestring(pts: &[(f64, f64)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + 16 * pts.len());
    out.push(1u8);
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(pts.len() as u32).to_le_bytes());
    for &(x, y) in pts {
        out.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(&y.to_le_bytes());
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
#[parquet(transparent)]
struct MetricGeom(#[parquet(geometry(crs = "EPSG:3857"))] Vec<u8>);

#[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
#[parquet(transparent)]
struct WrappedGeom(Geometry);

#[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
struct NestedSite {
    label: String,
    anchor: Geometry,
    #[parquet(geography(crs = "OGC:CRS84", algorithm = "karney"))]
    zone: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
struct FullGeoRow {
    id: i64,
    center: Geometry,
    #[parquet(geometry(crs = "EPSG:3857"))]
    location: Vec<u8>,
    #[parquet(geography(crs = "OGC:CRS84", algorithm = "karney"))]
    boundary: Option<Bytes>,
    #[parquet(geometry(crs = "EPSG:3857"))]
    typed_override: Geometry,
    metric: MetricGeom,
    wrapped: WrappedGeom,
    opt_empty_or_null: Option<Geometry>,
    routes: Vec<Option<Geography>>,
    landmarks: HashMap<String, Geometry>,
    areas: BTreeMap<String, Geography>,
    site: NestedSite,
}

#[derive(Debug, PartialEq, Eq, DeriveRead)]
struct BorrowedGeoView<'a> {
    id: i64,
    center: Geometry<&'a [u8]>,
    #[parquet(geometry(crs = "EPSG:3857"))]
    location: &'a [u8],
    #[parquet(geography(crs = "OGC:CRS84", algorithm = "karney"))]
    boundary: Option<&'a [u8]>,
    #[parquet(geometry(crs = "EPSG:3857"))]
    typed_override: Geometry<&'a [u8]>,
    opt_empty_or_null: Option<Geometry<&'a [u8]>>,
}

#[derive(Debug, PartialEq, Eq, DeriveWrite)]
struct BorrowedGeoWrite<'a> {
    id: i64,
    center: Geometry<&'a [u8]>,
    #[parquet(geometry(crs = "EPSG:3857"))]
    location: &'a [u8],
    #[parquet(geography(crs = "OGC:CRS84", algorithm = "karney"))]
    boundary: Option<&'a [u8]>,
}

#[derive(Debug, PartialEq, Eq, DeriveRead)]
struct RawBytesGeoView<'a> {
    id: i64,
    center: &'a [u8],
    location: Vec<u8>,
    boundary: Option<Bytes>,
}

#[test]
fn geospatial_wrappers_and_attrs_roundtrip_sync_async_and_zero_copy() {
    #[derive(ParquetRow)]
    struct DefaultWrappers {
        g: Geometry,
        gg: Geography,
        opt_g: Option<Geometry>,
        opt_gg: Option<Geography>,
    }

    #[derive(ParquetRow)]
    struct DefaultAttrs {
        #[parquet(geometry)]
        g: Vec<u8>,
        #[parquet(geography)]
        gg: Vec<u8>,
        #[parquet(geometry)]
        opt_g: Option<Vec<u8>>,
        #[parquet(geography)]
        opt_gg: Option<Bytes>,
    }

    assert_eq!(DefaultWrappers::schema(), DefaultAttrs::schema());

    let seoul = wkb_point(127.0, 37.5);
    let tokyo = wkb_point(139.7, 35.6);
    let web_merc = wkb_point(14_135_000.0, 4_510_000.0);
    let line = wkb_linestring(&[(0.0, 0.0), (10.0, 10.0)]);

    let rows = vec![
        FullGeoRow {
            id: 1,
            center: Geometry::new(seoul.clone()),
            location: web_merc.clone(),
            boundary: Some(Bytes::from(line.clone())),
            typed_override: Geometry::new(web_merc.clone()),
            metric: MetricGeom(web_merc.clone()),
            wrapped: WrappedGeom(Geometry::new(seoul.clone())),
            opt_empty_or_null: Some(Geometry::new(Vec::new())), // empty WKB, not NULL
            routes: vec![Some(Geography::new(line.clone())), None],
            landmarks: HashMap::from([("seoul".to_owned(), Geometry::new(seoul.clone()))]),
            areas: BTreeMap::from([("east".to_owned(), Geography::new(tokyo.clone()))]),
            site: NestedSite {
                label: "alpha".to_owned(),
                anchor: Geometry::new(seoul.clone()),
                zone: Some(line.clone()),
            },
        },
        FullGeoRow {
            id: 2,
            center: Geometry::new(tokyo.clone()),
            location: web_merc.clone(),
            boundary: None,
            typed_override: Geometry::new(web_merc.clone()),
            metric: MetricGeom(Vec::new()),
            wrapped: WrappedGeom(Geometry::new(tokyo.clone())),
            opt_empty_or_null: None, // SQL NULL, distinct from empty WKB
            routes: vec![],
            landmarks: HashMap::new(),
            areas: BTreeMap::new(),
            site: NestedSite {
                label: "beta".to_owned(),
                anchor: Geometry::new(tokyo.clone()),
                zone: None,
            },
        },
    ];

    // Write via sync RowWriter and inspect Parquet footer logical types + stats.
    let bytes = write_to_bytes(&rows).expect("write FullGeoRow");
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    let descr = file.parquet_schema();
    let col_by_name = |name: &str| {
        (0..descr.num_columns())
            .map(|i| descr.column(i))
            .find(|c| c.name() == name)
            .unwrap()
    };
    assert_eq!(
        col_by_name("center").logical_type(),
        Some(&LogicalType::geometry(None))
    );
    assert_eq!(
        col_by_name("location").logical_type(),
        Some(&LogicalType::geometry(Some("EPSG:3857".to_owned())))
    );
    assert_eq!(
        col_by_name("boundary").logical_type(),
        Some(&LogicalType::geography(
            Some("OGC:CRS84".to_owned()),
            Some(EdgeInterpolationAlgorithm::KARNEY),
        ))
    );
    assert_eq!(
        col_by_name("typed_override").logical_type(),
        Some(&LogicalType::geometry(Some("EPSG:3857".to_owned())))
    );
    assert_eq!(
        col_by_name("metric").logical_type(),
        Some(&LogicalType::geometry(Some("EPSG:3857".to_owned())))
    );
    assert_eq!(
        col_by_name("wrapped").logical_type(),
        Some(&LogicalType::geometry(None))
    );
    let rg0 = file.row_group(0).unwrap();
    let center_chunk = rg0.column("center").unwrap();
    let center_stats = center_chunk
        .geospatial_statistics()
        .expect("GEOMETRY writer emits GeospatialStatistics");
    let bbox = center_stats.bbox().unwrap();
    assert_eq!(bbox.xmin(), 127.0);
    assert_eq!(bbox.xmax(), 139.7);
    assert_eq!(bbox.ymin(), 35.6);
    assert_eq!(bbox.ymax(), 37.5);

    // Sync owned read round-trip preserves NULL vs empty WKB and all containers.
    let back: Vec<FullGeoRow> = read_from_bytes(bytes.clone()).unwrap();
    assert_eq!(back, rows);
    assert_eq!(back[0].opt_empty_or_null, Some(Geometry::new(Vec::new())));
    assert_eq!(back[1].opt_empty_or_null, None);

    // Async RowWriter + AsyncRowReader round-trip produces identical rows.
    let async_bytes = block_on(async {
        let mut writer = AsyncRowWriter::<FullGeoRow, Vec<u8>>::try_new(Vec::new()).unwrap();
        writer.write_slice(&rows).await.unwrap();
        let (_, buf) = writer.finish_into_inner().await.unwrap();
        Bytes::from(buf)
    });
    let async_back = block_on(async {
        let mut reader = FullGeoRow::async_reader(MemAsyncSource(async_bytes))
            .await
            .unwrap();
        let mut out = Vec::new();
        while let Some(row) = reader.next().await.unwrap() {
            out.push(row);
        }
        out
    });
    assert_eq!(async_back, rows);

    // Zero-copy borrowed view via RowReader::next_batch and AsyncRowReader::next_batch.
    let mut reader = BorrowedGeoView::reader(bytes.clone()).unwrap();
    let mut borrowed_count = 0usize;
    while let Some(batch_rows) = reader.next_batch().unwrap() {
        for row in batch_rows {
            let row = row.unwrap();
            if row.id == 1 {
                assert_eq!(row.center.as_bytes(), seoul.as_slice());
                assert_eq!(row.location, web_merc.as_slice());
                assert_eq!(row.boundary, Some(line.as_slice()));
                assert_eq!(row.typed_override.as_bytes(), web_merc.as_slice());
                assert_eq!(row.opt_empty_or_null, Some(Geometry::new(&[][..])));
            } else {
                assert_eq!(row.center.as_bytes(), tokyo.as_slice());
                assert_eq!(row.boundary, None);
                assert_eq!(row.opt_empty_or_null, None);
            }
            borrowed_count += 1;
        }
    }
    assert_eq!(borrowed_count, 2);

    // Verify borrowed slice pointers point directly into the IrBatch buffer.
    let native_reader = par1::reader::ParquetReader::open(bytes.clone()).unwrap();
    let native_batches: Vec<IrBatch> = native_reader.collect::<Result<_, _>>().unwrap();
    assert_eq!(native_batches.len(), 1);
    let batch = &native_batches[0];
    let IrData::Binary(center_buf) = batch.columns()[1].data() else {
        panic!("expected Binary storage for center");
    };
    let IrData::Binary(loc_buf) = batch.columns()[2].data() else {
        panic!("expected Binary storage for location");
    };
    let center_range = center_buf.values().as_bytes().as_ptr_range();
    let loc_range = loc_buf.values().as_bytes().as_ptr_range();
    let views: Vec<BorrowedGeoView<'_>> = iter_batch::<BorrowedGeoView<'_>>(batch)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(center_range.contains(&views[0].center.0.as_ptr()));
    assert!(loc_range.contains(&views[0].location.as_ptr()));

    // Unannotated Vec<u8> / &[u8] / Bytes continue reading raw WKB from GEOMETRY & GEOGRAPHY.
    let mut raw_reader = RawBytesGeoView::reader(bytes.clone()).unwrap();
    let mut raw_seen = Vec::new();
    while let Some(batch_rows) = raw_reader.next_batch().unwrap() {
        for row in batch_rows {
            let row = row.unwrap();
            raw_seen.push((row.id, row.center.to_vec(), row.location, row.boundary));
        }
    }
    assert_eq!(
        raw_seen,
        vec![
            (
                1,
                seoul.clone(),
                web_merc.clone(),
                Some(Bytes::from(line.clone()))
            ),
            (2, tokyo.clone(), web_merc.clone(), None),
        ]
    );

    // Borrowed write-only struct round-trips cleanly.
    let write_borrowed = [BorrowedGeoWrite {
        id: 7,
        center: Geometry::new(&seoul),
        location: &web_merc,
        boundary: Some(&line),
    }];
    let bw_bytes = write_to_bytes(&write_borrowed).unwrap();
    let bw_file = ParquetFile::open(&bw_bytes, OpenOptions::default()).unwrap();
    assert_eq!(
        bw_file.parquet_schema().column(1).logical_type(),
        Some(&LogicalType::geometry(None))
    );
    assert_eq!(
        bw_file.parquet_schema().column(2).logical_type(),
        Some(&LogicalType::geometry(Some("EPSG:3857".to_owned())))
    );
    assert_eq!(
        bw_file.parquet_schema().column(3).logical_type(),
        Some(&LogicalType::geography(
            Some("OGC:CRS84".to_owned()),
            Some(EdgeInterpolationAlgorithm::KARNEY),
        ))
    );
}

#[test]
fn geospatial_row_read_validates_crs_aliases_projjson_kv_algorithms_and_layouts() {
    const PROJJSON_3857_A: &str = r#"{"type":"ProjectedCRS","name":"WGS 84 / Pseudo-Mercator","id":{"authority":"EPSG","code":3857}}"#;
    const PROJJSON_3857_REORDERED: &str = r#"{"id":{"code":3857,"authority":"EPSG"},"name":"WGS 84 / Pseudo-Mercator","type":"ProjectedCRS"}"#;
    const PROJJSON_4326: &str = r#"{"type":"GeographicCRS","id":{"authority":"EPSG","code":4326}}"#;

    #[derive(Debug, PartialEq, Eq, ParquetRow)]
    struct ProjJsonWriteRow {
        id: i64,
        #[parquet(geometry(crs = "projjson:local_3857"))]
        g_proj: Vec<u8>,
        #[parquet(geometry(crs = "projjson:local_4326"))]
        g_alias: Vec<u8>,
        #[parquet(geography(crs = "EPSG:4326", algorithm = "spherical"))]
        gg_sph: Vec<u8>,
        #[parquet(geography(crs = "OGC:CRS84", algorithm = "karney"))]
        gg_karney: Vec<u8>,
        plain: Vec<u8>,
    }

    #[derive(Debug, PartialEq, Eq, DeriveRead)]
    struct ProjJsonResolvedRead {
        id: i64,
        #[parquet(geometry(
            crs = r#"{"id":{"code":3857,"authority":"EPSG"},"name":"WGS 84 / Pseudo-Mercator","type":"ProjectedCRS"}"#
        ))]
        g_proj: Geometry,
        // Default Geometry (OGC:CRS84) matches projjson:local_4326 (EPSG:4326).
        g_alias: Geometry,
        // Default Geography (OGC:CRS84, SPHERICAL) matches EPSG:4326 + SPHERICAL.
        gg_sph: Geography,
        #[parquet(geography(crs = "EPSG:4326", algorithm = "karney"))]
        gg_karney: Geography,
    }

    #[derive(Debug, PartialEq, Eq, DeriveRead)]
    struct NestedProjRead {
        g_list: Vec<Geometry>,
        g_map: BTreeMap<String, Geometry>,
    }

    #[derive(Debug, PartialEq, Eq, DeriveRead)]
    struct WrongAlgRead {
        // Expects default SPHERICAL on a KARNEY column -> must fail.
        gg_karney: Geography,
    }

    #[derive(Debug, PartialEq, Eq, DeriveRead)]
    struct WrongKindRead {
        g_alias: Geography,
    }

    #[derive(Debug, PartialEq, Eq, DeriveRead)]
    struct WrongCrsRead {
        #[parquet(geometry(crs = "EPSG:3857"))]
        g_alias: Geometry,
    }

    #[derive(Debug, PartialEq, Eq, DeriveRead)]
    struct PlainAsGeometryRead {
        plain: Geometry,
    }

    #[derive(Debug, PartialEq, Eq, DeriveRead)]
    struct PlainAsAttrGeographyRead {
        #[parquet(geography)]
        plain: Vec<u8>,
    }

    let pt = wkb_point(1.0, 2.0);
    let opts = WriteOptions::new()
        .with_metadata("local_3857", Some(PROJJSON_3857_A.to_owned()))
        .with_metadata("local_4326", Some(PROJJSON_4326.to_owned()));
    let mut writer = RowWriter::<ProjJsonWriteRow, Vec<u8>>::try_new_with(Vec::new(), opts)
        .expect("create RowWriter with projjson metadata");
    writer
        .write(&ProjJsonWriteRow {
            id: 1,
            g_proj: pt.clone(),
            g_alias: pt.clone(),
            gg_sph: pt.clone(),
            gg_karney: pt.clone(),
            plain: pt.clone(),
        })
        .unwrap();
    let (_, buf) = writer.finish_into_inner().unwrap();
    let bytes = Bytes::from(buf);

    // Sync RowReader resolves projjson:<key> from footer KV (both Iterator and next_batch).
    let sync_rows: Vec<ProjJsonResolvedRead> = read_from_bytes(bytes.clone()).unwrap();
    assert_eq!(sync_rows.len(), 1);
    assert_eq!(sync_rows[0].g_proj.as_bytes(), pt.as_slice());
    assert_eq!(sync_rows[0].g_alias.as_bytes(), pt.as_slice());
    assert_eq!(sync_rows[0].gg_sph.as_bytes(), pt.as_slice());
    assert_eq!(sync_rows[0].gg_karney.as_bytes(), pt.as_slice());

    let mut sync_batch_reader = ProjJsonResolvedRead::reader(bytes.clone()).unwrap();
    let mut sync_batch_count = 0usize;
    while let Some(b) = sync_batch_reader.next_batch().unwrap() {
        sync_batch_count += b.count();
    }
    assert_eq!(sync_batch_count, 1);

    // AsyncRowReader (both next() and next_batch()) resolves projjson:<key> identically.
    let async_rows = block_on(async {
        let mut r = ProjJsonResolvedRead::async_reader(MemAsyncSource(bytes.clone()))
            .await
            .unwrap();
        let mut out = Vec::new();
        while let Some(row) = r.next().await.unwrap() {
            out.push(row);
        }
        out
    });
    assert_eq!(async_rows, sync_rows);

    let async_batch_count = block_on(async {
        let mut r = ProjJsonResolvedRead::async_reader(MemAsyncSource(bytes.clone()))
            .await
            .unwrap();
        let mut n = 0usize;
        while let Some(b) = r.next_batch().await.unwrap() {
            n += b.count();
        }
        n
    });
    assert_eq!(async_batch_count, 1);

    // force_view_types = true (BinaryView layout) and Dict layouts bind identically.
    let view_file = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true)),
    )
    .unwrap();
    assert!(matches!(
        view_file.schema().fields()[1].data_type(),
        IrType::Geometry(BinaryLayout::BinaryView, _)
    ));
    let view_rows: Vec<ProjJsonResolvedRead> =
        ProjJsonResolvedRead::reader_from_file(view_file, bytes.clone(), ScanOptions::default())
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    assert_eq!(view_rows, sync_rows);

    // Bare iter_batch() without metadata rejects unresolved projjson:<key>,
    // whereas an IrBatch carrying the key in IrSchema metadata (such as from
    // ParquetReader) resolves it cleanly.
    let raw_batch = par1::reader::ParquetReader::open(bytes.clone())
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let bare_batch = IrBatch::try_new(
        Arc::new(IrSchema::new(raw_batch.schema().fields().to_vec())),
        raw_batch.columns().to_vec(),
        raw_batch.num_rows(),
    )
    .unwrap();
    assert!(matches!(
        iter_batch::<ProjJsonResolvedRead>(&bare_batch)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let schema_with_meta = Arc::new(IrSchema::new_with_metadata(
        raw_batch.schema().fields().to_vec(),
        BTreeMap::from([
            ("local_3857".to_owned(), PROJJSON_3857_REORDERED.to_owned()),
            ("local_4326".to_owned(), PROJJSON_4326.to_owned()),
        ]),
    ));
    let batch_with_meta = IrBatch::try_new(
        schema_with_meta,
        raw_batch.columns().to_vec(),
        raw_batch.num_rows(),
    )
    .unwrap();
    let meta_rows: Vec<ProjJsonResolvedRead> = iter_batch::<ProjJsonResolvedRead>(&batch_with_meta)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(meta_rows, sync_rows);

    // Conflict matrix: algorithm mismatch, kind mismatch, CRS mismatch, and plain Binary
    // are rejected uniformly in both sync and async RowReader.
    macro_rules! assert_sync_and_async_reject {
        ($ty:ty) => {
            let sync_err = read_from_bytes::<$ty>(bytes.clone()).unwrap_err();
            assert!(
                matches!(sync_err.kind(), ParquetErrorKind::InvalidInput(_)),
                "sync {} expected InvalidInput, got {sync_err:?}",
                stringify!($ty)
            );
            let async_err = block_on(async {
                let mut r = <$ty>::async_reader(MemAsyncSource(bytes.clone())).await?;
                r.next().await
            })
            .unwrap_err();
            assert!(
                matches!(async_err.kind(), ParquetErrorKind::InvalidInput(_)),
                "async {} expected InvalidInput, got {async_err:?}",
                stringify!($ty)
            );
        };
    }
    assert_sync_and_async_reject!(WrongAlgRead);
    assert_sync_and_async_reject!(WrongKindRead);
    assert_sync_and_async_reject!(WrongCrsRead);
    assert_sync_and_async_reject!(PlainAsGeometryRead);
    assert_sync_and_async_reject!(PlainAsAttrGeographyRead);

    // Nested Vec<Geometry> and BTreeMap<String, Geometry> also resolve projjson:<key> from footer KV.
    let nested_schema = Arc::new(IrSchema::new(vec![
        IrField::new(
            "g_list",
            IrType::List(Box::new(IrField::new(
                "item",
                IrType::geometry(Some("projjson:local_4326".to_owned())),
                false,
            ))),
            false,
        ),
        IrField::new(
            "g_map",
            IrType::Map(Box::new(par1::ir::schema::IrMap::new(
                "entries",
                IrField::new("key", IrType::Utf8, false),
                IrField::new(
                    "value",
                    IrType::geometry(Some("projjson:local_4326".to_owned())),
                    false,
                ),
                true,
            ))),
            false,
        ),
    ]));
    #[derive(ParquetWrite)]
    struct NestedWrite {
        g_list: Vec<Geometry>,
        g_map: BTreeMap<String, Geometry>,
    }
    let tmp_batch = NestedWrite::to_batch(&[NestedWrite {
        g_list: vec![Geometry::new(pt.clone())],
        g_map: BTreeMap::from([("k".to_owned(), Geometry::new(pt.clone()))]),
    }])
    .unwrap();
    let nested_batch =
        IrBatch::try_new(Arc::clone(&nested_schema), tmp_batch.columns().to_vec(), 1).unwrap();
    let mut nested_buf = Vec::new();
    let mut nw = ParquetWriter::try_new_with(
        &mut nested_buf,
        nested_schema,
        WriteOptions::new().with_metadata("local_4326", Some(PROJJSON_4326.to_owned())),
    )
    .unwrap();
    nw.write(&nested_batch).unwrap();
    nw.finish().unwrap();
    let nested_bytes = Bytes::from(nested_buf);
    let nested_back: Vec<NestedProjRead> = read_from_bytes(nested_bytes).unwrap();
    assert_eq!(nested_back.len(), 1);
    assert_eq!(nested_back[0].g_list, vec![Geometry::new(pt.clone())]);
    assert_eq!(
        nested_back[0].g_map,
        BTreeMap::from([("k".to_owned(), Geometry::new(pt))])
    );
}

#[test]
fn geospatial_col_filters_match_native_bbox_intersects_for_planar_and_spherical() {
    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    struct Place {
        id: i64,
        center: Geometry,
        #[parquet(geometry)]
        opt_geom: Option<Vec<u8>>,
        #[parquet(geography)]
        boundary: Option<Bytes>,
    }

    let cols = Place::cols();
    let _: GeospatialCol = cols.center.clone();
    let _: GeospatialCol = cols.opt_geom.clone();
    let _: GeospatialCol = cols.boundary.clone();

    let seoul = wkb_point(127.0, 37.5);
    let tokyo = wkb_point(139.7, 35.6);
    // Geodesic great-circle arc from (-60, 45) to (60, 45) reaches ~63.43 deg N at lon 0.
    let great_circle = wkb_linestring(&[(-60.0, 45.0), (60.0, 45.0)]);

    let rows = vec![
        Place {
            id: 1,
            center: Geometry::new(seoul.clone()),
            opt_geom: Some(seoul),
            boundary: Some(Bytes::from(great_circle)),
        },
        Place {
            id: 2,
            center: Geometry::new(tokyo),
            opt_geom: None,
            boundary: None,
        },
    ];

    // Write 1 row per row group so row-group bbox pruning is exercised.
    let mut writer = RowWriter::<Place, Vec<u8>>::try_new_with(
        Vec::new(),
        WriteOptions::new().with_max_row_group_rows(Some(1)),
    )
    .unwrap();
    writer.write_slice(&rows).unwrap();
    let (_, buf) = writer.finish_into_inner().unwrap();
    let bytes = Bytes::from(buf);

    let seoul_bbox = BoundingBox::new(126.0, 128.0, 37.0, 38.0);
    let apex_bbox = BoundingBox::new(-10.0, 10.0, 55.0, 65.0);

    let run_native_ids = |cond: par1::ColumnCondition, pruning: PruningOptions| -> Vec<i64> {
        let reader = par1::reader::ParquetReader::open_with(
            bytes.clone(),
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(cond)
                .with_pruning(pruning),
        )
        .unwrap();
        let mut ids = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            ids.extend_from_slice(batch.columns()[0].as_scalar_slice::<i64>().unwrap());
        }
        ids
    };

    let mut no_pruning = PruningOptions::ALL;
    no_pruning.row_group_stats = false;
    no_pruning.page_index = false;
    no_pruning.dictionary_pages = false;
    no_pruning.bloom_filters = false;

    for (row_cond, native_cond, expected) in [
        (
            cols.center.bbox_intersects(seoul_bbox),
            col("center").bbox_intersects(seoul_bbox),
            vec![1],
        ),
        (
            cols.opt_geom.bbox_intersects(seoul_bbox),
            col("opt_geom").bbox_intersects(seoul_bbox),
            vec![1],
        ),
        (
            cols.boundary.bbox_intersects(apex_bbox),
            col("boundary").bbox_intersects(apex_bbox),
            vec![1],
        ),
        (cols.opt_geom.is_null(), col("opt_geom").is_null(), vec![2]),
        (
            cols.boundary.is_not_null(),
            col("boundary").is_not_null(),
            vec![1],
        ),
    ] {
        for pruning in [PruningOptions::ALL, no_pruning] {
            let native_ids = run_native_ids(native_cond.clone(), pruning);
            let sync_ids: Vec<i64> = Place::reader_with(
                bytes.clone(),
                ScanOptions::new()
                    .with_filter(row_cond.clone())
                    .with_pruning(pruning),
            )
            .unwrap()
            .map(|r| r.unwrap().id)
            .collect();
            let async_ids: Vec<i64> = block_on(async {
                let mut r = Place::async_reader_with(
                    MemAsyncSource(bytes.clone()),
                    ScanOptions::new()
                        .with_filter(row_cond.clone())
                        .with_pruning(pruning),
                )
                .await
                .unwrap();
                let mut out = Vec::new();
                while let Some(row) = r.next().await.unwrap() {
                    out.push(row.id);
                }
                out
            });
            assert_eq!(sync_ids, expected);
            assert_eq!(async_ids, expected);
            assert_eq!(sync_ids, native_ids);
        }
    }
}

#[test]
fn row_reader_validates_logical_types_on_empty_files_and_pruned_scans_sync_and_async() {
    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    struct Inner {
        label: String,
    }

    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    struct TypedRecord {
        id: i64,
        geom: Geometry,
        #[parquet(decimal(9, 2))]
        amount: i32,
        #[parquet(timestamp_ms)]
        ts: i64,
        raw_id: [u8; 16],
        opt: Option<Vec<i32>>,
        tags: HashMap<String, i32>,
        inner: Inner,
    }

    #[derive(Debug, Clone, PartialEq, Eq, DeriveRead)]
    struct MatchingWithDefault {
        id: i64,
        geom: Geometry,
        #[parquet(decimal(9, 2))]
        amount: i32,
        #[parquet(timestamp_ms)]
        ts: i64,
        raw_id: [u8; 16],
        opt: Option<Vec<i32>>,
        tags: BTreeMap<String, i32>,
        inner: Inner,
        #[parquet(default)]
        added_later: String,
    }

    #[derive(Debug, DeriveRead)]
    struct WrongGeo {
        #[expect(dead_code)]
        id: i64,
        #[expect(dead_code)]
        geom: Geography,
    }

    #[derive(Debug, DeriveRead)]
    struct WrongDecimal {
        #[expect(dead_code)]
        #[parquet(decimal(9, 3))]
        amount: i32,
    }

    #[derive(Debug, DeriveRead)]
    struct WrongTimestamp {
        #[expect(dead_code)]
        #[parquet(timestamp_us, tz = "UTC")]
        ts: i64,
    }

    #[derive(Debug, DeriveRead)]
    struct WrongUuid {
        #[expect(dead_code)]
        #[parquet(uuid)]
        raw_id: [u8; 16],
    }

    #[derive(Debug, DeriveRead)]
    struct WrongPhysical {
        #[expect(dead_code)]
        id: String,
    }

    let empty_bytes = write_to_bytes::<TypedRecord>(&[]).unwrap();
    let one_row_bytes = write_to_bytes(&[TypedRecord {
        id: 1,
        geom: Geometry::new(wkb_point(10.0, 20.0)),
        amount: 1234,
        ts: 1_700_000_000_000,
        raw_id: [7u8; 16],
        opt: Some(vec![1, 2]),
        tags: HashMap::from([("k".to_owned(), 9)]),
        inner: Inner {
            label: "ok".to_owned(),
        },
    }])
    .unwrap();

    let far_bbox = BoundingBox::new(100.0, 110.0, 40.0, 50.0);
    let scenarios: Vec<(&str, Bytes, ScanOptions)> = vec![
        ("empty_file", empty_bytes, ScanOptions::new()),
        (
            "pruned_bbox",
            one_row_bytes.clone(),
            ScanOptions::new().with_filter(TypedRecord::cols().geom.bbox_intersects(far_bbox)),
        ),
        (
            "pruned_scalar",
            one_row_bytes,
            ScanOptions::new().with_filter(TypedRecord::cols().id.eq(999)),
        ),
    ];

    fn assert_all_paths_reject<T>(label: &str, bytes: &Bytes, opts: &ScanOptions)
    where
        T: for<'a> par1::row::ParquetRead<'a> + ParquetRowView + Send + fmt::Debug,
    {
        // 1. Sync Iterator::next + sticky termination
        let mut iter_reader = T::reader_with(bytes.clone(), opts.clone()).unwrap();
        let err = iter_reader
            .next()
            .expect("empty/pruned mismatch must surface an error")
            .unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{label}: sync next got {err}"
        );
        assert!(
            iter_reader.next().is_none(),
            "{label}: sync next must be sticky after error"
        );

        // 2. Sync RowReader::next_batch + sticky termination
        let mut batch_reader = T::reader_with(bytes.clone(), opts.clone()).unwrap();
        let err = batch_reader.next_batch().unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{label}: sync next_batch got {err}"
        );
        assert!(
            batch_reader.next_batch().unwrap().is_none(),
            "{label}: sync next_batch must be sticky after error"
        );

        // 3. Async AsyncRowReader::next + sticky termination
        block_on(async {
            let mut ar = T::async_reader_with(MemAsyncSource(bytes.clone()), opts.clone())
                .await
                .unwrap();
            let err = ar.next().await.unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "{label}: async next got {err}"
            );
            assert!(
                ar.next().await.unwrap().is_none(),
                "{label}: async next must be sticky after error"
            );
        });

        // 4. Async AsyncRowReader::next_batch + sticky termination
        block_on(async {
            let mut ar = T::async_reader_with(MemAsyncSource(bytes.clone()), opts.clone())
                .await
                .unwrap();
            let err = ar.next_batch().await.unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "{label}: async next_batch got {err}"
            );
            assert!(
                ar.next_batch().await.unwrap().is_none(),
                "{label}: async next_batch must be sticky after error"
            );
        });
    }

    use std::fmt;

    for (name, bytes, opts) in &scenarios {
        assert_all_paths_reject::<WrongGeo>(&format!("{name}/geo"), bytes, opts);
        assert_all_paths_reject::<WrongDecimal>(&format!("{name}/decimal"), bytes, opts);
        assert_all_paths_reject::<WrongTimestamp>(&format!("{name}/timestamp"), bytes, opts);
        assert_all_paths_reject::<WrongUuid>(&format!("{name}/uuid"), bytes, opts);
        assert_all_paths_reject::<WrongPhysical>(&format!("{name}/physical"), bytes, opts);

        // Matching schemas (including containers and defaulted columns) cleanly return empty.
        let sync_rows: Vec<MatchingWithDefault> =
            MatchingWithDefault::reader_with(bytes.clone(), opts.clone())
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
        assert!(sync_rows.is_empty(), "{name}: sync matching");

        let mut sync_batch = MatchingWithDefault::reader_with(bytes.clone(), opts.clone()).unwrap();
        assert!(sync_batch.next_batch().unwrap().is_none());

        block_on(async {
            let mut ar =
                MatchingWithDefault::async_reader_with(MemAsyncSource(bytes.clone()), opts.clone())
                    .await
                    .unwrap();
            assert!(ar.next().await.unwrap().is_none());

            let mut ab =
                MatchingWithDefault::async_reader_with(MemAsyncSource(bytes.clone()), opts.clone())
                    .await
                    .unwrap();
            assert!(ab.next_batch().await.unwrap().is_none());
        });
    }

    // Convenience helper `read_from_bytes` also rejects mismatched types on 0-row files.
    let err = read_from_bytes::<WrongGeo>(scenarios[0].1.clone()).unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));

    // Borrowed zero-copy view (`ParquetRowView` via `next_batch`) also validates on empty
    // files and fully pruned scans across sync and async readers.
    #[derive(Debug, DeriveRead)]
    struct WrongGeoView<'a> {
        #[expect(dead_code)]
        #[parquet(geography)]
        geom: &'a [u8],
    }

    for (name, bytes, opts) in &scenarios {
        let mut sr = WrongGeoView::reader_with(bytes.clone(), opts.clone()).unwrap();
        let err = sr.next_batch().unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{name}/view sync next_batch got {err}"
        );
        assert!(sr.next_batch().unwrap().is_none());

        block_on(async {
            let mut ar =
                WrongGeoView::async_reader_with(MemAsyncSource(bytes.clone()), opts.clone())
                    .await
                    .unwrap();
            let err = ar.next_batch().await.unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "{name}/view async next_batch got {err}"
            );
            assert!(ar.next_batch().await.unwrap().is_none());
        });
    }
}

#[test]
fn row_iter_batch_unresolved_and_resolved_projjson_crs_policy() {
    let projjson_3857 = r#"{"type":"ProjectedCRS","id":{"authority":"EPSG","code":3857}}"#;
    let reordered_3857 = r#"{"id":{"code":3857,"authority":"EPSG"},"type":"ProjectedCRS"}"#;

    #[derive(Debug, PartialEq, Eq, ParquetRow)]
    struct LocalRefRow {
        #[parquet(geometry(crs = "projjson:local"))]
        g: Vec<u8>,
    }

    #[derive(Debug, PartialEq, Eq, DeriveRead)]
    struct OtherRefRow {
        #[parquet(geometry(crs = "projjson:other"))]
        g: Vec<u8>,
    }

    #[derive(Debug, PartialEq, Eq, DeriveRead)]
    struct Inline3857Row {
        #[parquet(geometry(
            crs = r#"{"id":{"code":3857,"authority":"EPSG"},"type":"ProjectedCRS"}"#
        ))]
        g: Vec<u8>,
    }

    #[derive(Debug, PartialEq, Eq, DeriveRead)]
    struct DefaultCrsRow {
        g: Geometry,
    }

    let pt = wkb_point(5.0, 6.0);
    let make_batch = |crs: Option<&str>| -> IrBatch {
        let schema = Arc::new(IrSchema::new(vec![IrField::new(
            "g",
            IrType::geometry(crs.map(str::to_owned)),
            false,
        )]));
        let offsets = par1::ir::Offsets::try_new(
            par1::ir::buffer::IrBuf::from_vec(vec![0i32, pt.len() as i32]),
            0,
            1,
        )
        .unwrap();
        let vals = par1::ir::BinaryValues::<i32>::try_new(
            offsets,
            par1::ir::buffer::RawBuf::from_vec(pt.clone()),
        )
        .unwrap();
        let col = par1::ir::IrColumn::from_binary(vals, None).unwrap();
        IrBatch::try_new(schema, vec![col], 1).unwrap()
    };

    // 1. Bare `iter_batch()` without file metadata follows `CanonicalCrs::Opaque` fallback:
    //    identical unresolved `"projjson:local"` matches, while distinct unresolved keys,
    //    inline PROJJSON, and default CRS fail.
    let local_batch = make_batch(Some("projjson:local"));
    let rows: Vec<LocalRefRow> = iter_batch(&local_batch)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(rows, vec![LocalRefRow { g: pt.clone() }]);

    assert!(matches!(
        iter_batch::<OtherRefRow>(&local_batch).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        iter_batch::<Inline3857Row>(&local_batch)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        iter_batch::<DefaultCrsRow>(&local_batch)
            .unwrap_err()
            .kind(),
        ParquetErrorKind::InvalidInput(_)
    ));
    let inline_batch = make_batch(Some(reordered_3857));
    assert!(matches!(
        iter_batch::<LocalRefRow>(&inline_batch).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    // 2. Through RowReader / AsyncRowReader with matching footer metadata `"local" -> projjson_3857`,
    //    `"projjson:local"` resolves and matches reordered inline PROJJSON.
    let mut writer = RowWriter::<LocalRefRow, Vec<u8>>::try_new_with(
        Vec::new(),
        WriteOptions::new().with_metadata("local", Some(projjson_3857.to_owned())),
    )
    .unwrap();
    writer.write(&LocalRefRow { g: pt.clone() }).unwrap();
    let (_, buf) = writer.finish_into_inner().unwrap();
    let bytes = Bytes::from(buf);

    let sync_rows: Vec<Inline3857Row> = read_from_bytes(bytes.clone()).unwrap();
    assert_eq!(sync_rows, vec![Inline3857Row { g: pt.clone() }]);

    let async_rows: Vec<Inline3857Row> = block_on(async {
        let mut r = Inline3857Row::async_reader(MemAsyncSource(bytes))
            .await
            .unwrap();
        let mut out = Vec::new();
        while let Some(row) = r.next().await.unwrap() {
            out.push(row);
        }
        out
    });
    assert_eq!(async_rows, vec![Inline3857Row { g: pt }]);
}
