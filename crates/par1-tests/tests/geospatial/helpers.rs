//! Shared ISO WKB builders, independent WKB bbox reference evaluator, and scan helpers.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_array::{Int64Array, RecordBatch};
use bytes::Bytes;
use par1_arrow::reader::{
    BoundingBox, ParquetFile, ParquetScan, PruningOptions, ReadAt, ScanOptions, ScanPoll,
    SkipReason,
};
use par1_arrow::schema::{
    ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, GEOARROW_WKB_EXTENSION_NAME,
};
use par1_format::metadata::{
    FileProperties, MetadataOptions, RowGroupMetadata, decode_footer, encode_footer,
};
use par1_format::schema::SchemaDescriptor;

// =========================================================================
// WKB constructors (LE / BE, 2D / Z / M / ZM, mixed endianness, empties)
// =========================================================================

pub(crate) fn push_u32(buf: &mut Vec<u8>, le: bool, v: u32) {
    buf.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
}

pub(crate) fn push_f64(buf: &mut Vec<u8>, le: bool, v: f64) {
    buf.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
}

pub(crate) fn wkb_point_2d(le: bool, x: f64, y: f64) -> Vec<u8> {
    let mut b = Vec::with_capacity(21);
    b.push(u8::from(le));
    push_u32(&mut b, le, 1);
    push_f64(&mut b, le, x);
    push_f64(&mut b, le, y);
    b
}

pub(crate) fn wkb_point_z(le: bool, x: f64, y: f64, z: f64) -> Vec<u8> {
    let mut b = Vec::with_capacity(29);
    b.push(u8::from(le));
    push_u32(&mut b, le, 1001);
    push_f64(&mut b, le, x);
    push_f64(&mut b, le, y);
    push_f64(&mut b, le, z);
    b
}

pub(crate) fn wkb_point_m(le: bool, x: f64, y: f64, m: f64) -> Vec<u8> {
    let mut b = Vec::with_capacity(29);
    b.push(u8::from(le));
    push_u32(&mut b, le, 2001);
    push_f64(&mut b, le, x);
    push_f64(&mut b, le, y);
    push_f64(&mut b, le, m);
    b
}

pub(crate) fn wkb_point_zm(le: bool, x: f64, y: f64, z: f64, m: f64) -> Vec<u8> {
    let mut b = Vec::with_capacity(37);
    b.push(u8::from(le));
    push_u32(&mut b, le, 3001);
    push_f64(&mut b, le, x);
    push_f64(&mut b, le, y);
    push_f64(&mut b, le, z);
    push_f64(&mut b, le, m);
    b
}

pub(crate) fn wkb_linestring_2d(le: bool, pts: &[(f64, f64)]) -> Vec<u8> {
    let mut b = Vec::with_capacity(9 + pts.len() * 16);
    b.push(u8::from(le));
    push_u32(&mut b, le, 2);
    push_u32(&mut b, le, pts.len() as u32);
    for &(x, y) in pts {
        push_f64(&mut b, le, x);
        push_f64(&mut b, le, y);
    }
    b
}

pub(crate) fn wkb_linestring_z(le: bool, pts: &[(f64, f64, f64)]) -> Vec<u8> {
    let mut b = Vec::with_capacity(9 + pts.len() * 24);
    b.push(u8::from(le));
    push_u32(&mut b, le, 1002);
    push_u32(&mut b, le, pts.len() as u32);
    for &(x, y, z) in pts {
        push_f64(&mut b, le, x);
        push_f64(&mut b, le, y);
        push_f64(&mut b, le, z);
    }
    b
}

pub(crate) fn wkb_polygon_2d(le: bool, rings: &[&[(f64, f64)]]) -> Vec<u8> {
    let mut b = Vec::new();
    b.push(u8::from(le));
    push_u32(&mut b, le, 3);
    push_u32(&mut b, le, rings.len() as u32);
    for ring in rings {
        push_u32(&mut b, le, ring.len() as u32);
        for &(x, y) in *ring {
            push_f64(&mut b, le, x);
            push_f64(&mut b, le, y);
        }
    }
    b
}

pub(crate) fn wkb_collection(le: bool, type_code: u32, members: &[Vec<u8>]) -> Vec<u8> {
    let mut b = Vec::new();
    b.push(u8::from(le));
    push_u32(&mut b, le, type_code);
    push_u32(&mut b, le, members.len() as u32);
    for m in members {
        b.extend_from_slice(m);
    }
    b
}

pub(crate) fn geo_meta(meta: &str) -> HashMap<String, String> {
    HashMap::from([
        (
            ARROW_EXTENSION_NAME_KEY.to_owned(),
            GEOARROW_WKB_EXTENSION_NAME.to_owned(),
        ),
        (ARROW_EXTENSION_METADATA_KEY.to_owned(), meta.to_owned()),
    ])
}

// =========================================================================
// Independent brute-force reference WKB bbox evaluator
// =========================================================================

#[derive(Clone, Copy, Debug)]
enum RefAxis {
    Empty,
    Finite(f64, f64),
    NonFinite,
}

impl RefAxis {
    fn observe(&mut self, v: f64) {
        if v.is_nan() {
            return;
        }
        if !v.is_finite() {
            *self = Self::NonFinite;
            return;
        }
        match *self {
            Self::Empty => *self = Self::Finite(v, v),
            Self::Finite(lo, hi) => *self = Self::Finite(lo.min(v), hi.max(v)),
            Self::NonFinite => {}
        }
    }

    fn matches_linear(self, qlo: f64, qhi: f64) -> bool {
        match self {
            Self::Empty => false,
            Self::NonFinite => true,
            Self::Finite(lo, hi) => lo <= qhi && hi >= qlo,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct RefBox {
    x: RefAxis,
    y: RefAxis,
    z: RefAxis,
    m: RefAxis,
}

impl RefBox {
    const fn empty() -> Self {
        Self {
            x: RefAxis::Empty,
            y: RefAxis::Empty,
            z: RefAxis::Empty,
            m: RefAxis::Empty,
        }
    }

    fn observe_coord(&mut self, x: f64, y: f64, z: Option<f64>, m: Option<f64>) {
        self.x.observe(x);
        self.y.observe(y);
        if let Some(z) = z {
            self.z.observe(z);
        }
        if let Some(m) = m {
            self.m.observe(m);
        }
    }

    fn has_any_xy(&self) -> bool {
        !matches!(self.x, RefAxis::Empty) && !matches!(self.y, RefAxis::Empty)
    }

    fn has_non_finite_xy(&self) -> bool {
        matches!(self.x, RefAxis::NonFinite) || matches!(self.y, RefAxis::NonFinite)
    }

    fn matches_query(&self, query: &BoundingBox, is_geography: bool) -> bool {
        if self.has_non_finite_xy() {
            return true;
        }
        let (x_lo, x_hi) = match self.x {
            RefAxis::Empty => return false,
            RefAxis::NonFinite => return true,
            RefAxis::Finite(lo, hi) => (lo, hi),
        };
        let (y_lo, y_hi) = match self.y {
            RefAxis::Empty => return false,
            RefAxis::NonFinite => return true,
            RefAxis::Finite(lo, hi) => (lo, hi),
        };
        if is_geography && (x_lo < -180.0 || x_hi > 180.0 || y_lo < -90.0 || y_hi > 90.0) {
            return true;
        }
        if y_lo > query.ymax() || y_hi < query.ymin() {
            return false;
        }
        let x_hits = |lo: f64, hi: f64| {
            if query.xmin() <= query.xmax() {
                lo <= query.xmax() && hi >= query.xmin()
            } else {
                hi >= query.xmin() || lo <= query.xmax()
            }
        };
        let x_ok = x_hits(x_lo, x_hi)
            || (is_geography && x_lo == -180.0 && x_hits(180.0, 180.0))
            || (is_geography && x_hi == 180.0 && x_hits(-180.0, -180.0));
        if !x_ok {
            return false;
        }
        if let (Some(qzmin), Some(qzmax)) = (query.zmin(), query.zmax())
            && !self.z.matches_linear(qzmin, qzmax)
        {
            return false;
        }
        if let (Some(qmmin), Some(qmmax)) = (query.mmin(), query.mmax())
            && !self.m.matches_linear(qmmin, qmmax)
        {
            return false;
        }
        true
    }
}

struct RefReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl RefReader<'_> {
    fn read_u8(&mut self) -> Option<u8> {
        let b = *self.buf.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn read_u32(&mut self, le: bool) -> Option<u32> {
        let s: [u8; 4] = self.buf.get(self.pos..self.pos + 4)?.try_into().ok()?;
        self.pos += 4;
        Some(if le {
            u32::from_le_bytes(s)
        } else {
            u32::from_be_bytes(s)
        })
    }

    fn read_f64(&mut self, le: bool) -> Option<f64> {
        let s: [u8; 8] = self.buf.get(self.pos..self.pos + 8)?.try_into().ok()?;
        self.pos += 8;
        Some(if le {
            f64::from_le_bytes(s)
        } else {
            f64::from_be_bytes(s)
        })
    }

    fn read_coords(&mut self, le: bool, dim: u32, count: u32, b: &mut RefBox) -> Option<()> {
        let has_z = dim == 1 || dim == 3;
        let has_m = dim == 2 || dim == 3;
        let stride = 2 + usize::from(has_z) + usize::from(has_m);
        let bytes_needed = u64::from(count).checked_mul((stride * 8) as u64)?;
        if bytes_needed > (self.buf.len() - self.pos) as u64 {
            return None;
        }
        for _ in 0..count {
            let x = self.read_f64(le)?;
            let y = self.read_f64(le)?;
            let z = if has_z {
                Some(self.read_f64(le)?)
            } else {
                None
            };
            let m = if has_m {
                Some(self.read_f64(le)?)
            } else {
                None
            };
            b.observe_coord(x, y, z, m);
        }
        Some(())
    }
}

fn ref_eval_node(
    r: &mut RefReader<'_>,
    query: &BoundingBox,
    is_geography: bool,
    depth: usize,
    expected_base: Option<u32>,
    expected_dim: Option<u32>,
) -> Option<bool> {
    if depth > 128 {
        return None;
    }
    let order = r.read_u8()?;
    let le = match order {
        0 => false,
        1 => true,
        _ => return None,
    };
    let code = r.read_u32(le)?;
    let dim = code / 1000;
    let base = code % 1000;
    if dim > 3 || !(1..=7).contains(&base) {
        return None;
    }
    if expected_base.is_some_and(|exp| exp != base) || expected_dim.is_some_and(|exp| exp != dim) {
        return None;
    }
    match base {
        1 => {
            let mut b = RefBox::empty();
            r.read_coords(le, dim, 1, &mut b)?;
            Some(b.matches_query(query, is_geography))
        }
        2 => {
            let n = r.read_u32(le)?;
            let mut b = RefBox::empty();
            r.read_coords(le, dim, n, &mut b)?;
            if b.has_non_finite_xy() {
                Some(true)
            } else if !b.has_any_xy() {
                Some(false)
            } else if is_geography {
                Some(true)
            } else {
                Some(b.matches_query(query, false))
            }
        }
        3 => {
            let rings = r.read_u32(le)?;
            let mut b = RefBox::empty();
            for _ in 0..rings {
                let n = r.read_u32(le)?;
                r.read_coords(le, dim, n, &mut b)?;
            }
            if b.has_non_finite_xy() {
                Some(true)
            } else if !b.has_any_xy() {
                Some(false)
            } else if is_geography {
                Some(true)
            } else {
                Some(b.matches_query(query, false))
            }
        }
        4..=7 => {
            let count = r.read_u32(le)?;
            let child_base = match base {
                4 => Some(1),
                5 => Some(2),
                6 => Some(3),
                _ => None,
            };
            let mut matched = false;
            for _ in 0..count {
                if ref_eval_node(r, query, is_geography, depth + 1, child_base, Some(dim))? {
                    matched = true;
                }
            }
            Some(matched)
        }
        _ => None,
    }
}

/// Independent reference evaluator matching the reader's fail-closed WKB
/// bounding-box contract.
pub(crate) fn ref_wkb_matches_bbox(wkb: &[u8], query: &BoundingBox, is_geography: bool) -> bool {
    let mut r = RefReader { buf: wkb, pos: 0 };
    match ref_eval_node(&mut r, query, is_geography, 0, None, None) {
        Some(matched) if r.pos == wkb.len() => matched,
        // Corrupt/unsupported WKB fails closed so rows are never falsely dropped.
        _ => true,
    }
}

// =========================================================================
// Test I/O, footer rewriter, and scan runner helpers
// =========================================================================

pub(crate) struct CountingSource {
    bytes: Bytes,
    bytes_read: AtomicU64,
}

impl CountingSource {
    pub(crate) fn new(bytes: Bytes) -> Self {
        Self {
            bytes,
            bytes_read: AtomicU64::new(0),
        }
    }

    pub(crate) fn reset(&self) {
        self.bytes_read.store(0, Ordering::SeqCst);
    }

    pub(crate) fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::SeqCst)
    }
}

impl ReadAt for CountingSource {
    fn size(&self) -> std::io::Result<u64> {
        Ok(self.bytes.len() as u64)
    }

    fn read_at(&self, range: std::ops::Range<u64>) -> std::io::Result<Bytes> {
        self.bytes_read
            .fetch_add(range.end - range.start, Ordering::SeqCst);
        Ok(self.bytes.slice(range.start as usize..range.end as usize))
    }
}

pub(crate) fn rewrite_footer(
    bytes: &Bytes,
    mutate: impl FnOnce(&mut FileProperties, &mut Arc<SchemaDescriptor>, &mut [RowGroupMetadata]),
) -> Bytes {
    let meta = decode_footer(bytes, &MetadataOptions::new()).unwrap();
    let mut properties = meta.properties().clone();
    let mut schema = Arc::clone(meta.schema_ptr());
    let mut row_groups = meta.row_groups().to_vec();
    mutate(&mut properties, &mut schema, &mut row_groups);
    let mut out = bytes.to_vec();
    encode_footer(&mut out, &properties, &schema, &row_groups, true).unwrap();
    Bytes::from(out)
}

pub(crate) fn no_pruning() -> PruningOptions {
    let mut p = PruningOptions::ALL;
    p.row_group_stats = false;
    p.page_index = false;
    p.dictionary_pages = false;
    p.bloom_filters = false;
    p
}

pub(crate) fn run_arrow_scan(
    mut scan: ParquetScan,
    source: &dyn ReadAt,
) -> (Vec<RecordBatch>, Vec<(usize, SkipReason)>) {
    let mut batches = Vec::new();
    let mut skips = Vec::new();
    let mut reqs = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(batch) => batches.push(batch),
            ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                for req in &reqs {
                    let data = source.read_at(req.range.clone()).unwrap();
                    scan.complete(req.id, data).unwrap();
                }
                reqs.clear();
            }
            ScanPoll::Finished => break,
        }
    }
    (batches, skips)
}

pub(crate) fn collect_ids(batches: &[RecordBatch]) -> Vec<i64> {
    let mut ids = Vec::new();
    for b in batches {
        let arr = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        ids.extend(arr.values().iter().copied());
    }
    ids
}

pub(crate) fn read_ids_reader(file: &ParquetFile, source: &Bytes, opts: ScanOptions) -> Vec<i64> {
    let batches: Vec<_> = file
        .scan(opts)
        .unwrap()
        .into_reader(source.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    collect_ids(&batches)
}

// =========================================================================
// Test 1: Differential bbox pruning across encodings, V1/V2, storage types,
//         nested structs/lists, batch sizes, OFFSET/LIMIT, and CountingSource
// =========================================================================
