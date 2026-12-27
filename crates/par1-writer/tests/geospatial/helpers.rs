//! Shared ISO WKB constructors, IR column builders, and `parquet` parity helpers.

use std::future::{Future, ready};
use std::task::{Context, Poll, Waker};

use bytes::Bytes;
use par1_format::page_header::{PageHeaderOptions, PageKind, decode_page_header};
use par1_ir::bitmap::BitBuilder;
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::column::{DictKeys, IrColumn, SharedDict};
use par1_ir::{BinaryValues, BinaryViews, Offsets, Utf8Values, Validity};
use par1_writer::geospatial::GeospatialStatistics;
use par1_writer::io::{AsyncWriteSink, WriteFuture};
use parquet::basic::{ColumnOrder as PqColumnOrder, SortOrder as PqSortOrder};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field as PqField;

// ---------------------------------------------------------------------------
// Minimal ISO WKB builders (pure Rust)
// ---------------------------------------------------------------------------

pub(crate) fn push_u32(buf: &mut Vec<u8>, le: bool, v: u32) {
    buf.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
}

pub(crate) fn push_f64(buf: &mut Vec<u8>, le: bool, v: f64) {
    buf.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
}

pub(crate) fn wkb_point_2d(le: bool, x: f64, y: f64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(21);
    buf.push(u8::from(le));
    push_u32(&mut buf, le, 1);
    push_f64(&mut buf, le, x);
    push_f64(&mut buf, le, y);
    buf
}

pub(crate) fn wkb_point_z(le: bool, x: f64, y: f64, z: f64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(29);
    buf.push(u8::from(le));
    push_u32(&mut buf, le, 1001);
    push_f64(&mut buf, le, x);
    push_f64(&mut buf, le, y);
    push_f64(&mut buf, le, z);
    buf
}

pub(crate) fn wkb_point_m(le: bool, x: f64, y: f64, m: f64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(29);
    buf.push(u8::from(le));
    push_u32(&mut buf, le, 2001);
    push_f64(&mut buf, le, x);
    push_f64(&mut buf, le, y);
    push_f64(&mut buf, le, m);
    buf
}

pub(crate) fn wkb_point_zm(le: bool, x: f64, y: f64, z: f64, m: f64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(37);
    buf.push(u8::from(le));
    push_u32(&mut buf, le, 3001);
    push_f64(&mut buf, le, x);
    push_f64(&mut buf, le, y);
    push_f64(&mut buf, le, z);
    push_f64(&mut buf, le, m);
    buf
}

pub(crate) fn wkb_linestring_2d(le: bool, pts: &[(f64, f64)]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(9 + 16 * pts.len());
    buf.push(u8::from(le));
    push_u32(&mut buf, le, 2);
    push_u32(&mut buf, le, pts.len() as u32);
    for &(x, y) in pts {
        push_f64(&mut buf, le, x);
        push_f64(&mut buf, le, y);
    }
    buf
}

pub(crate) fn wkb_polygon_2d(le: bool, rings: &[&[(f64, f64)]]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.push(u8::from(le));
    push_u32(&mut buf, le, 3);
    push_u32(&mut buf, le, rings.len() as u32);
    for ring in rings {
        push_u32(&mut buf, le, ring.len() as u32);
        for &(x, y) in *ring {
            push_f64(&mut buf, le, x);
            push_f64(&mut buf, le, y);
        }
    }
    buf
}

pub(crate) fn wkb_geometry_collection(le: bool, children: &[Vec<u8>]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.push(u8::from(le));
    push_u32(&mut buf, le, 7);
    push_u32(&mut buf, le, children.len() as u32);
    for child in children {
        buf.extend_from_slice(child);
    }
    buf
}

// ---------------------------------------------------------------------------
// IR column builders
// ---------------------------------------------------------------------------

pub(crate) fn build_validity(present: &[bool]) -> Option<Validity> {
    if present.iter().all(|&p| p) {
        return None;
    }
    let mut bits = BitBuilder::new(present.len());
    for &p in present {
        bits.append(p);
    }
    bits.finish_validity()
}

pub(crate) fn binary_col(values: &[Option<&[u8]>]) -> IrColumn {
    let mut offsets = Vec::with_capacity(values.len() + 1);
    let mut data = Vec::new();
    let mut present = Vec::with_capacity(values.len());
    offsets.push(0i32);
    for v in values {
        if let Some(bytes) = v {
            data.extend_from_slice(bytes);
            present.push(true);
        } else {
            present.push(false);
        }
        offsets.push(data.len() as i32);
    }
    let validity = build_validity(&present);
    let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, values.len()).unwrap();
    let leaf = BinaryValues::<i32>::try_new(offsets, RawBuf::from_vec(data)).unwrap();
    IrColumn::from_binary(leaf, validity).unwrap()
}

pub(crate) fn large_binary_col(values: &[Option<&[u8]>]) -> IrColumn {
    let mut offsets = Vec::with_capacity(values.len() + 1);
    let mut data = Vec::new();
    let mut present = Vec::with_capacity(values.len());
    offsets.push(0i64);
    for v in values {
        if let Some(bytes) = v {
            data.extend_from_slice(bytes);
            present.push(true);
        } else {
            present.push(false);
        }
        offsets.push(data.len() as i64);
    }
    let validity = build_validity(&present);
    let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, values.len()).unwrap();
    let leaf = BinaryValues::<i64>::try_new(offsets, RawBuf::from_vec(data)).unwrap();
    IrColumn::from_large_binary(leaf, validity).unwrap()
}

pub(crate) fn binary_view_col(values: &[Option<&[u8]>]) -> IrColumn {
    let mut views = Vec::with_capacity(values.len());
    let mut out_of_line = Vec::new();
    let mut present = Vec::with_capacity(values.len());
    for v in values {
        match v {
            None => {
                views.push(0u128);
                present.push(false);
            }
            Some(bytes) => {
                present.push(true);
                let mut raw = [0u8; 16];
                raw[0..4].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
                if bytes.len() <= 12 {
                    raw[4..4 + bytes.len()].copy_from_slice(bytes);
                } else {
                    let offset = out_of_line.len() as u32;
                    out_of_line.extend_from_slice(bytes);
                    raw[4..8].copy_from_slice(&bytes[0..4]);
                    raw[8..12].copy_from_slice(&0u32.to_le_bytes());
                    raw[12..16].copy_from_slice(&offset.to_le_bytes());
                }
                views.push(u128::from_le_bytes(raw));
            }
        }
    }
    let buffers = if out_of_line.is_empty() {
        Vec::new()
    } else {
        vec![RawBuf::from_vec(out_of_line)]
    };
    let validity = build_validity(&present);
    let leaf = BinaryViews::try_new(
        IrBuf::from_vec(views),
        buffers.into_boxed_slice(),
        0,
        values.len(),
    )
    .unwrap();
    IrColumn::from_binary_view(leaf, validity).unwrap()
}

pub(crate) fn utf8_col(values: &[Option<&str>]) -> IrColumn {
    let mut offsets = Vec::with_capacity(values.len() + 1);
    let mut data = Vec::new();
    let mut present = Vec::with_capacity(values.len());
    offsets.push(0i32);
    for v in values {
        if let Some(s) = v {
            data.extend_from_slice(s.as_bytes());
            present.push(true);
        } else {
            present.push(false);
        }
        offsets.push(data.len() as i32);
    }
    let validity = build_validity(&present);
    let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, values.len()).unwrap();
    let leaf = Utf8Values::<i32>::try_new(offsets, RawBuf::from_vec(data)).unwrap();
    IrColumn::from_utf8(leaf, validity).unwrap()
}

pub(crate) fn dict_binary_col(dict_entries: &[&[u8]], keys: &[Option<i32>]) -> IrColumn {
    let dict_vals: Vec<Option<&[u8]>> = dict_entries.iter().copied().map(Some).collect();
    let values = SharedDict::new(binary_col(&dict_vals));
    let raw_keys: Vec<i32> = keys.iter().map(|k| k.unwrap_or(0)).collect();
    let present: Vec<bool> = keys.iter().map(Option::is_some).collect();
    let validity = build_validity(&present);
    IrColumn::try_new_dict(
        DictKeys::I32(IrBuf::from_vec(raw_keys)),
        values,
        0,
        keys.len(),
        validity,
    )
    .unwrap()
}

// ---------------------------------------------------------------------------
// Page-header & parquet 60.2.0 assertion helpers
// ---------------------------------------------------------------------------

pub(crate) fn assert_no_page_header_statistics(
    file_bytes: &[u8],
    col_start: usize,
    col_len: usize,
) {
    let chunk = &file_bytes[col_start..col_start + col_len];
    let mut pos = 0;
    let mut data_pages = 0usize;
    let opts = PageHeaderOptions::new().with_statistics(true);
    while pos < chunk.len() {
        let (header, consumed) = decode_page_header(&chunk[pos..], &opts).unwrap();
        match header.kind {
            PageKind::DataPage(fields) => {
                assert_eq!(
                    fields.statistics, None,
                    "DataPageV1 header must omit Statistics for SortOrder::UNDEFINED"
                );
                data_pages += 1;
            }
            PageKind::DataPageV2(fields) => {
                assert_eq!(
                    fields.statistics, None,
                    "DataPageV2 header must omit Statistics for SortOrder::UNDEFINED"
                );
                data_pages += 1;
            }
            PageKind::DictionaryPage(_) => {}
            other => panic!("unexpected page kind {other:?}"),
        }
        pos += consumed + header.compressed_size;
    }
    assert_eq!(pos, chunk.len());
    assert!(data_pages > 0, "expected at least one data page");
}

pub(crate) fn assert_parquet_geo_parity(
    file_bytes: &[u8],
    rg_idx: usize,
    col_idx: usize,
    expected_geo: Option<&GeospatialStatistics>,
    expected_nulls: Option<u64>,
    expect_offset_index: bool,
) {
    let reader = SerializedFileReader::new(Bytes::copy_from_slice(file_bytes)).unwrap();
    let meta = reader.metadata();
    let orders = meta
        .file_metadata()
        .column_orders()
        .expect("file should carry column_orders");
    assert_eq!(
        orders[col_idx],
        PqColumnOrder::TYPE_DEFINED_ORDER(PqSortOrder::UNDEFINED)
    );

    let col = meta.row_group(rg_idx).column(col_idx);
    assert_eq!(
        col.column_index_offset(),
        None,
        "ColumnIndex must not be written for SortOrder::UNDEFINED"
    );
    assert_eq!(
        col.offset_index_offset().is_some(),
        expect_offset_index,
        "OffsetIndex presence mismatch"
    );

    match expected_nulls {
        None => assert!(col.statistics().is_none()),
        Some(n) => {
            let stats = col.statistics().expect("expected null-only Statistics");
            assert_eq!(stats.min_bytes_opt(), None);
            assert_eq!(stats.max_bytes_opt(), None);
            assert_eq!(stats.null_count_opt(), Some(n));
        }
    }

    match (col.geo_statistics(), expected_geo) {
        (None, None) => {}
        (Some(actual), Some(expected)) => {
            assert_eq!(
                actual.geospatial_types().map(Vec::as_slice),
                expected.geospatial_types()
            );
            match (actual.bounding_box(), expected.bbox()) {
                (None, None) => {}
                (Some(a), Some(e)) => {
                    assert_eq!(a.get_xmin().to_bits(), e.xmin().to_bits());
                    assert_eq!(a.get_xmax().to_bits(), e.xmax().to_bits());
                    assert_eq!(a.get_ymin().to_bits(), e.ymin().to_bits());
                    assert_eq!(a.get_ymax().to_bits(), e.ymax().to_bits());
                    assert_eq!(a.get_zmin().map(f64::to_bits), e.zmin().map(f64::to_bits));
                    assert_eq!(a.get_zmax().map(f64::to_bits), e.zmax().map(f64::to_bits));
                    assert_eq!(a.get_mmin().map(f64::to_bits), e.mmin().map(f64::to_bits));
                    assert_eq!(a.get_mmax().map(f64::to_bits), e.mmax().map(f64::to_bits));
                }
                (a, e) => panic!("bbox mismatch: parquet={a:?} vs expected={e:?}"),
            }
        }
        (a, e) => panic!("geo_statistics mismatch: parquet={a:?} vs expected={e:?}"),
    }
}

pub(crate) fn read_binary_column_via_parquet(file_bytes: &[u8]) -> Vec<Option<Vec<u8>>> {
    let reader = SerializedFileReader::new(Bytes::copy_from_slice(file_bytes)).unwrap();
    let mut out = Vec::new();
    for row in reader.get_row_iter(None).unwrap() {
        let row = row.unwrap();
        let (_, field) = row.get_column_iter().next().unwrap();
        match field {
            PqField::Null => out.push(None),
            PqField::Bytes(b) => out.push(Some(b.data().to_vec())),
            other => panic!("unexpected parquet field: {other:?}"),
        }
    }
    out
}

pub(crate) fn block_ready<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("future unexpectedly returned Pending"),
    }
}

#[derive(Default)]
pub(crate) struct VecSink {
    pub(crate) bytes: Vec<u8>,
    pub(crate) completed: bool,
}

impl AsyncWriteSink for VecSink {
    fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()> {
        self.bytes.extend_from_slice(&buf);
        Box::pin(ready(Ok(())))
    }

    fn flush(&mut self) -> WriteFuture<'_, ()> {
        Box::pin(ready(Ok(())))
    }

    fn complete(&mut self) -> WriteFuture<'_, ()> {
        self.completed = true;
        Box::pin(ready(Ok(())))
    }

    fn abort(&mut self) -> WriteFuture<'_, ()> {
        Box::pin(ready(Ok(())))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
