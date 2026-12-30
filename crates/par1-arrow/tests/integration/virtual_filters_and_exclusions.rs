//! End-to-end, differential, and adversarial integration tests for virtual
//! column filtering, row exclusion selections, Iceberg V3 and DuckDB
//! late-materialization workflows, `parquet.virtual.*` Arrow extension-type
//! interoperability, and `AsyncParquetReader` parity.

use std::collections::HashMap;
use std::future::Future;
use std::io;
use std::ops::Range;
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use arrow_array::{
    Array, BooleanArray, Int64Array, RecordBatch, StringArray, StringViewArray, cast::AsArray,
};
use arrow_buffer::BooleanBuffer;
use arrow_schema::extension::{
    EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY, ExtensionType,
};
use arrow_schema::{DataType, Field, FieldRef, Schema};
use bytes::Bytes;
use par1_arrow::reader::{
    AsyncParquetReader, AsyncReadAt, BatchFilter, ColumnFilter, ColumnSelector, Columns,
    DynamicPredicateSource, FetchPolicy, FilterOrder, FooterMode, GroupRows, IoFuture, IoHints,
    OpenOptions, PageIndexPolicy, ParquetErrorKind, ParquetFile, ParquetReader, ParquetScan,
    PruningOptions, ReadAt, RowGroupIndex, RowNumber, Rows, ScalarValue, ScanFilter, ScanOptions,
    ScanPoll, SkipReason, ValuePredicate, VirtualColumn, col, is_virtual_column, row_group_index,
    row_number,
};
use parquet::arrow::arrow_writer::ArrowWriterOptions;
use parquet::arrow::{self as arrow_rs, ArrowWriter};
use parquet::data_type::{ByteArray, Int64Type};
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

// ============================================================================
// Shared I/O helpers and sync / pull / async drivers
// ============================================================================

struct RecordingSource {
    bytes: Bytes,
    hints: IoHints,
    ranges: Mutex<Vec<Range<u64>>>,
}

impl RecordingSource {
    fn new(bytes: Bytes, hints: IoHints) -> Self {
        Self {
            bytes,
            hints,
            ranges: Mutex::new(Vec::new()),
        }
    }

    fn read_count(&self) -> usize {
        self.ranges.lock().unwrap().len()
    }

    fn bytes_overlapping(&self, target: Range<u64>) -> u64 {
        self.ranges
            .lock()
            .unwrap()
            .iter()
            .map(|r| {
                let s = r.start.max(target.start);
                let e = r.end.min(target.end);
                e.saturating_sub(s)
            })
            .sum()
    }
}

impl ReadAt for RecordingSource {
    fn size(&self) -> io::Result<u64> {
        Ok(self.bytes.len() as u64)
    }

    fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
        self.ranges.lock().unwrap().push(range.clone());
        self.bytes.read_at(range)
    }

    fn hints(&self) -> IoHints {
        self.hints
    }
}

struct YieldOnceFuture<T> {
    remaining_pending: usize,
    value: Option<T>,
}

impl<T> Unpin for YieldOnceFuture<T> {}

impl<T> Future for YieldOnceFuture<T> {
    type Output = T;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.remaining_pending > 0 {
            self.remaining_pending -= 1;
            cx.waker().wake_by_ref();
            Poll::Pending
        } else {
            Poll::Ready(self.value.take().expect("future polled after completion"))
        }
    }
}

/// Async source that optionally yields `Poll::Pending` before resolving and
/// records all byte ranges read.
#[derive(Clone)]
struct YieldingAsyncSource {
    bytes: Bytes,
    hints: IoHints,
    pending_polls: usize,
    reads: Arc<AtomicUsize>,
}

impl YieldingAsyncSource {
    fn new(bytes: Bytes, hints: IoHints, pending_polls: usize) -> Self {
        Self {
            bytes,
            hints,
            pending_polls,
            reads: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn read_count(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }
}

impl AsyncReadAt for YieldingAsyncSource {
    fn size(&self) -> IoFuture<u64> {
        Box::pin(YieldOnceFuture {
            remaining_pending: self.pending_polls,
            value: Some(Ok(self.bytes.len() as u64)),
        })
    }

    fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        Box::pin(YieldOnceFuture {
            remaining_pending: self.pending_polls,
            value: Some(self.bytes.read_at(range)),
        })
    }

    fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        let size = self.bytes.len() as u64;
        let start = size.saturating_sub(len);
        Some(Box::pin(YieldOnceFuture {
            remaining_pending: self.pending_polls,
            value: Some(self.bytes.read_at(start..size).map(|tail| (size, tail))),
        }))
    }

    fn hints(&self) -> IoHints {
        self.hints
    }
}

fn block_on_yielding<F: Future>(fut: F) -> F::Output {
    let mut fut = pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..100_000 {
        if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return out;
        }
    }
    panic!("yielding future failed to resolve within poll budget");
}

fn drive_pull_scan(
    scan: &mut ParquetScan,
    source: &dyn ReadAt,
) -> (Vec<RecordBatch>, Vec<(usize, SkipReason)>) {
    let mut batches = Vec::new();
    let mut skips = Vec::new();
    let mut reqs = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => batches.push(b),
            ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                assert!(!reqs.is_empty(), "NeedIo returned with no pending requests");
                for req in std::mem::take(&mut reqs) {
                    let data = source.read_at(req.range).unwrap();
                    scan.complete(req.id, data).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    (batches, skips)
}

fn read_async_all(
    source: YieldingAsyncSource,
    file: &ParquetFile,
    options: ScanOptions,
) -> Vec<RecordBatch> {
    let mut reader = file.scan(options).unwrap().into_async_reader(source);
    let mut out = Vec::new();
    while let Some(batch) = block_on_yielding(reader.next_batch()).unwrap() {
        out.push(batch);
    }
    out
}

/// Builds a sliced `BooleanBuffer` with non-zero bit offset surrounded by
/// adversarial alternating sentinel bits to catch any bit-offset bugs.
fn make_sliced_bool_buf(bits: &[bool], bit_offset: usize) -> BooleanBuffer {
    let trailing = 19usize;
    let mut padded = Vec::with_capacity(bit_offset + bits.len() + trailing);
    for i in 0..bit_offset {
        padded.push(i % 2 == 0);
    }
    padded.extend_from_slice(bits);
    for i in 0..trailing {
        padded.push(i % 2 == 1);
    }
    let full = BooleanBuffer::from(padded);
    let sliced = full.slice(bit_offset, bits.len());
    assert_eq!(sliced.offset(), bit_offset);
    assert_eq!(sliced.len(), bits.len());
    sliced
}

fn assert_invalid_input(err: &par1_arrow::reader::ParquetError, context: &str) {
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{context}: expected InvalidInput, got {err:?}"
    );
}

// ============================================================================
// Multi-RG fixture (unequal RGs + empty RG + dict + PLAIN + nulls + indexes +
// Bloom filters) and simple brute-force reference evaluator
// ============================================================================

#[derive(Clone, Debug)]
struct FixtureRow {
    id: i64,
    grp: i64,
    score: Option<i64>,
    bloom_key: i64,
    dict_tag: Option<String>,
    plain_note: Option<String>,
    file_row: i64,
    rg_idx: usize,
}

struct FixtureFile {
    bytes: Bytes,
    rg_sizes: Vec<usize>,
    rg_offsets: Vec<usize>,
    rows: Vec<FixtureRow>,
}

/// Builds a multi-RG Parquet file with:
/// - Unequal RG sizes AND a genuine 0-row RG (`[27, 0, 35, 19, 31]`, 112 rows)
/// - `id`, `grp`, `bloom_key` (non-null PLAIN `Int64`)
/// - `score` (nullable PLAIN `Int64`)
/// - `dict_tag` (nullable dictionary-encoded `Utf8`)
/// - `plain_note` (nullable PLAIN `Utf8`, including empty strings & non-ASCII)
/// - Page-level statistics (`ColumnIndex` + `OffsetIndex`, <= 9 rows/page)
/// - Split Block Bloom filter on `bloom_key`
fn build_differential_fixture() -> FixtureFile {
    let rg_sizes = vec![27usize, 0, 35, 19, 31];
    let pq_schema = Arc::new(
        parse_message_type(
            "message root {
                REQUIRED INT64 id;
                REQUIRED INT64 grp;
                OPTIONAL INT64 score;
                REQUIRED INT64 bloom_key;
                OPTIONAL BYTE_ARRAY dict_tag (UTF8);
                OPTIONAL BYTE_ARRAY plain_note (UTF8);
            }",
        )
        .unwrap(),
    );

    let props = Arc::new(
        WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_data_page_row_count_limit(9)
            .set_write_batch_size(5)
            .set_column_dictionary_enabled("id".into(), false)
            .set_column_dictionary_enabled("grp".into(), false)
            .set_column_dictionary_enabled("score".into(), false)
            .set_column_dictionary_enabled("bloom_key".into(), false)
            .set_column_bloom_filter_enabled("bloom_key".into(), true)
            .set_column_dictionary_enabled("dict_tag".into(), true)
            .set_column_dictionary_enabled("plain_note".into(), false)
            .build(),
    );

    let mut out = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut out, pq_schema, props).unwrap();

    let mut rows = Vec::new();
    let mut rg_offsets = Vec::with_capacity(rg_sizes.len());
    let mut file_row = 0i64;

    for (rg_idx, &count) in rg_sizes.iter().enumerate() {
        rg_offsets.push(file_row as usize);
        let mut ids = Vec::with_capacity(count);
        let mut grps = Vec::with_capacity(count);
        let mut score_vals = Vec::new();
        let mut score_defs = Vec::with_capacity(count);
        let mut bloom_keys = Vec::with_capacity(count);
        let mut tag_vals = Vec::new();
        let mut tag_defs = Vec::with_capacity(count);
        let mut note_vals = Vec::new();
        let mut note_defs = Vec::with_capacity(count);

        for local in 0..count {
            let id = file_row * 10 + (local as i64 % 4);
            // Disjoint per-RG ranges so stats and page-index pruning fire.
            let grp = (rg_idx as i64) * 1000 + local as i64;
            let score = if (file_row + local as i64) % 5 == 0 {
                None
            } else {
                Some(((file_row * 7 + rg_idx as i64 * 13) % 41) - 20)
            };
            // Every non-empty RG spans 0..=1000 so min/max stats cannot prune
            // `bloom_key == 501`, while only RG 2 and RG 4 contain 501.
            let bloom_key = if local == 0 {
                0
            } else if local + 1 == count {
                1000
            } else if (rg_idx == 2 || rg_idx == 4) && local == count / 2 {
                501
            } else {
                (local as i64) * 2
            };
            let dict_tag = match (file_row + rg_idx as i64) % 5 {
                0 => Some("alpha".to_owned()),
                1 => Some("beta".to_owned()),
                2 if rg_idx != 0 => Some("gamma".to_owned()),
                2 => Some("alpha".to_owned()),
                3 => Some("delta".to_owned()),
                _ => None,
            };
            let plain_note = match local % 6 {
                0 => None,
                1 => Some(String::new()),
                2 => Some(format!("note-rg{rg_idx}-row{local}-cafe\u{00e9}")),
                3 => Some(format!("hit-{rg_idx}-{local:02}")),
                4 => Some(format!("item-{local:02}-{}", "x".repeat((local % 4) * 8))),
                _ => Some(format!("tail-{rg_idx}-{local}")),
            };

            ids.push(id);
            grps.push(grp);
            if let Some(s) = score {
                score_vals.push(s);
                score_defs.push(1i16);
            } else {
                score_defs.push(0i16);
            }
            bloom_keys.push(bloom_key);
            if let Some(ref t) = dict_tag {
                tag_vals.push(ByteArray::from(t.as_str()));
                tag_defs.push(1i16);
            } else {
                tag_defs.push(0i16);
            }
            if let Some(ref n) = plain_note {
                note_vals.push(ByteArray::from(n.as_str()));
                note_defs.push(1i16);
            } else {
                note_defs.push(0i16);
            }

            rows.push(FixtureRow {
                id,
                grp,
                score,
                bloom_key,
                dict_tag,
                plain_note,
                file_row,
                rg_idx,
            });
            file_row += 1;
        }

        let mut rg_writer = writer.next_row_group().unwrap();
        {
            let mut col_w = rg_writer.next_column().unwrap().unwrap();
            col_w
                .typed::<Int64Type>()
                .write_batch(&ids, None, None)
                .unwrap();
            col_w.close().unwrap();
        }
        {
            let mut col_w = rg_writer.next_column().unwrap().unwrap();
            col_w
                .typed::<Int64Type>()
                .write_batch(&grps, None, None)
                .unwrap();
            col_w.close().unwrap();
        }
        {
            let mut col_w = rg_writer.next_column().unwrap().unwrap();
            col_w
                .typed::<Int64Type>()
                .write_batch(&score_vals, Some(&score_defs), None)
                .unwrap();
            col_w.close().unwrap();
        }
        {
            let mut col_w = rg_writer.next_column().unwrap().unwrap();
            col_w
                .typed::<Int64Type>()
                .write_batch(&bloom_keys, None, None)
                .unwrap();
            col_w.close().unwrap();
        }
        {
            let mut col_w = rg_writer.next_column().unwrap().unwrap();
            col_w
                .typed::<parquet::data_type::ByteArrayType>()
                .write_batch(&tag_vals, Some(&tag_defs), None)
                .unwrap();
            col_w.close().unwrap();
        }
        {
            let mut col_w = rg_writer.next_column().unwrap().unwrap();
            col_w
                .typed::<parquet::data_type::ByteArrayType>()
                .write_batch(&note_vals, Some(&note_defs), None)
                .unwrap();
            col_w.close().unwrap();
        }
        rg_writer.close().unwrap();
    }
    writer.close().unwrap();

    let bytes = Bytes::from(out);
    // Sanity-check that the fixture genuinely carries an empty RG, page
    // indexes, and bloom filters.
    let pf = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    assert_eq!(pf.num_row_groups(), 5);
    assert_eq!(pf.row_group(1).unwrap().num_rows(), 0);
    assert_eq!(pf.num_rows() as usize, rows.len());
    let pi = pf.page_index().expect("required page index must be loaded");
    for &rg in &[0usize, 2, 3, 4] {
        assert!(
            pi.offset_index(rg, 0).unwrap().page_locations().len() >= 2,
            "RG {rg} should span multiple pages"
        );
        assert!(pi.column_index(rg, 0).is_some());
        assert!(
            pf.row_group(rg)
                .unwrap()
                .column("bloom_key")
                .unwrap()
                .bloom_filter_offset()
                .is_some(),
            "RG {rg} should carry a bloom filter on bloom_key"
        );
    }

    FixtureFile {
        bytes,
        rg_sizes,
        rg_offsets,
        rows,
    }
}

#[derive(Clone, Debug)]
enum RefGroupSel {
    All,
    None,
    Range(Range<usize>),
    Ranges(Vec<Range<usize>>),
    Indices(Vec<usize>),
    Mask { bits: Vec<bool>, bit_offset: usize },
    ExcludeRanges(Vec<Range<usize>>),
    ExcludeIndices(Vec<usize>),
    ExcludeMask { bits: Vec<bool>, bit_offset: usize },
}

impl RefGroupSel {
    fn to_group_rows(&self) -> GroupRows {
        match self {
            Self::All => GroupRows::all(),
            Self::None => GroupRows::none(),
            Self::Range(r) => GroupRows::range(r.clone()),
            Self::Ranges(rs) => GroupRows::ranges(rs.clone()),
            Self::Indices(is) => GroupRows::indices(is.clone()),
            Self::Mask { bits, bit_offset } => {
                GroupRows::mask(make_sliced_bool_buf(bits, *bit_offset))
            }
            Self::ExcludeRanges(rs) => GroupRows::exclude_ranges(rs.clone()),
            Self::ExcludeIndices(is) => GroupRows::exclude_indices(is.clone()),
            Self::ExcludeMask { bits, bit_offset } => {
                GroupRows::exclude_mask(make_sliced_bool_buf(bits, *bit_offset))
            }
        }
    }

    fn eval_mask(&self, rg_rows: usize) -> Vec<bool> {
        match self {
            Self::All => vec![true; rg_rows],
            Self::None => vec![false; rg_rows],
            Self::Range(r) => {
                let mut m = vec![false; rg_rows];
                let s = r.start;
                let e = r.end.min(rg_rows);
                if s < e {
                    m[s..e].fill(true);
                }
                m
            }
            Self::Ranges(rs) => {
                let mut m = vec![false; rg_rows];
                for r in rs {
                    let s = r.start;
                    let e = r.end.min(rg_rows);
                    if s < e {
                        m[s..e].fill(true);
                    }
                }
                m
            }
            Self::Indices(is) => {
                let mut m = vec![false; rg_rows];
                for &i in is {
                    m[i] = true;
                }
                m
            }
            Self::Mask { bits, .. } => bits.clone(),
            Self::ExcludeRanges(rs) => {
                let mut m = vec![true; rg_rows];
                for r in rs {
                    let s = r.start;
                    let e = r.end.min(rg_rows);
                    if s < e {
                        m[s..e].fill(false);
                    }
                }
                m
            }
            Self::ExcludeIndices(is) => {
                let mut m = vec![true; rg_rows];
                for &i in is {
                    m[i] = false;
                }
                m
            }
            Self::ExcludeMask { bits, .. } => bits.iter().map(|&b| !b).collect(),
        }
    }
}

#[derive(Clone, Debug)]
struct RefRgEntry {
    rg: usize,
    sel: RefGroupSel,
    apply_filters: bool,
}

#[derive(Clone, Debug)]
enum RefRowsSpec {
    All,
    Range(Range<u64>),
    Ranges(Vec<Range<u64>>),
    Indices(Vec<u64>),
    Mask { bits: Vec<bool>, bit_offset: usize },
    ExcludeRanges(Vec<Range<u64>>),
    ExcludeIndices(Vec<u64>),
    ExcludeMask { bits: Vec<bool>, bit_offset: usize },
    RowGroups(Vec<usize>),
    Entries(Vec<RefRgEntry>),
}

impl RefRowsSpec {
    fn to_rows(&self) -> Rows {
        match self {
            Self::All => Rows::all(),
            Self::Range(r) => Rows::range(r.clone()),
            Self::Ranges(rs) => Rows::ranges(rs.clone()),
            Self::Indices(is) => Rows::indices(is.clone()),
            Self::Mask { bits, bit_offset } => Rows::mask(make_sliced_bool_buf(bits, *bit_offset)),
            Self::ExcludeRanges(rs) => Rows::exclude_ranges(rs.clone()),
            Self::ExcludeIndices(is) => Rows::exclude_indices(is.clone()),
            Self::ExcludeMask { bits, bit_offset } => {
                Rows::exclude_mask(make_sliced_bool_buf(bits, *bit_offset))
            }
            Self::RowGroups(rgs) => Rows::row_groups(rgs.clone()),
            Self::Entries(entries) => {
                let mut b = Rows::builder();
                for e in entries {
                    let g = e.sel.to_group_rows();
                    if e.apply_filters {
                        b.push_row_group(e.rg, g);
                    } else {
                        b.push_row_group_unfiltered(e.rg, g);
                    }
                }
                b.build()
            }
        }
    }

    /// Expands this file-level or per-RG selection into `(rg_idx, rg_local_mask, apply_filters)`
    /// entries matching `par1`'s row-plan semantics.
    fn expand(&self, fixture: &FixtureFile) -> Vec<(usize, Vec<bool>, bool)> {
        let total = fixture.rows.len();
        let split_file_mask = |mask: &[bool]| -> Vec<(usize, Vec<bool>, bool)> {
            let mut entries = Vec::new();
            for (rg, &len) in fixture.rg_sizes.iter().enumerate() {
                let start = fixture.rg_offsets[rg];
                let slice = mask[start..start + len].to_vec();
                if slice.iter().any(|&b| b) {
                    entries.push((rg, slice, true));
                }
            }
            entries
        };
        match self {
            Self::All => fixture
                .rg_sizes
                .iter()
                .enumerate()
                .map(|(rg, &len)| (rg, vec![true; len], true))
                .collect(),
            Self::Range(r) => {
                let mut m = vec![false; total];
                let s = (r.start as usize).min(total);
                let e = (r.end as usize).min(total);
                if s < e {
                    m[s..e].fill(true);
                }
                split_file_mask(&m)
            }
            Self::Ranges(rs) => {
                let mut m = vec![false; total];
                for r in rs {
                    let s = (r.start as usize).min(total);
                    let e = (r.end as usize).min(total);
                    if s < e {
                        m[s..e].fill(true);
                    }
                }
                split_file_mask(&m)
            }
            Self::Indices(is) => {
                let mut m = vec![false; total];
                for &i in is {
                    m[i as usize] = true;
                }
                split_file_mask(&m)
            }
            Self::Mask { bits, .. } => split_file_mask(bits),
            Self::ExcludeRanges(rs) => {
                let mut m = vec![true; total];
                for r in rs {
                    let s = (r.start as usize).min(total);
                    let e = (r.end as usize).min(total);
                    if s < e {
                        m[s..e].fill(false);
                    }
                }
                split_file_mask(&m)
            }
            Self::ExcludeIndices(is) => {
                let mut m = vec![true; total];
                for &i in is {
                    m[i as usize] = false;
                }
                split_file_mask(&m)
            }
            Self::ExcludeMask { bits, .. } => {
                let m: Vec<bool> = bits.iter().map(|&b| !b).collect();
                split_file_mask(&m)
            }
            Self::RowGroups(rgs) => rgs
                .iter()
                .map(|&rg| (rg, vec![true; fixture.rg_sizes[rg]], true))
                .collect(),
            Self::Entries(entries) => entries
                .iter()
                .map(|e| {
                    (
                        e.rg,
                        e.sel.eval_mask(fixture.rg_sizes[e.rg]),
                        e.apply_filters,
                    )
                })
                .collect(),
        }
    }
}

#[derive(Clone, Debug)]
enum IntPredOp {
    Eq(i64),
    NotEq(i64),
    Between(i64, i64),
    Range {
        lower: Option<(i64, bool)>,
        upper: Option<(i64, bool)>,
    },
    IsIn(Vec<i64>),
    NotIn(Vec<i64>),
    IsNull,
    IsNotNull,
}

impl IntPredOp {
    fn to_predicate(&self) -> ValuePredicate {
        match self {
            Self::Eq(v) => ValuePredicate::Eq(ScalarValue::Int64(*v)),
            Self::NotEq(v) => ValuePredicate::NotEq(ScalarValue::Int64(*v)),
            Self::Between(lo, hi) => ValuePredicate::Range {
                lower: Some((ScalarValue::Int64(*lo), true)),
                upper: Some((ScalarValue::Int64(*hi), true)),
            },
            Self::Range { lower, upper } => ValuePredicate::Range {
                lower: lower.map(|(v, inc)| (ScalarValue::Int64(v), inc)),
                upper: upper.map(|(v, inc)| (ScalarValue::Int64(v), inc)),
            },
            Self::IsIn(vs) => {
                ValuePredicate::In(vs.iter().map(|&v| ScalarValue::Int64(v)).collect())
            }
            Self::NotIn(vs) => {
                ValuePredicate::NotIn(vs.iter().map(|&v| ScalarValue::Int64(v)).collect())
            }
            Self::IsNull => ValuePredicate::IsNull,
            Self::IsNotNull => ValuePredicate::IsNotNull,
        }
    }

    fn eval(&self, val: Option<i64>, null_allowed: bool) -> bool {
        match self {
            Self::IsNull => val.is_none(),
            Self::IsNotNull => val.is_some() || null_allowed,
            _ => match val {
                None => null_allowed,
                Some(v) => match self {
                    Self::Eq(rhs) => v == *rhs,
                    Self::NotEq(rhs) => v != *rhs,
                    Self::Between(lo, hi) => v >= *lo && v <= *hi,
                    Self::Range { lower, upper } => {
                        let lo_ok =
                            lower.is_none_or(|(lo, inc)| if inc { v >= lo } else { v > lo });
                        let hi_ok =
                            upper.is_none_or(|(hi, inc)| if inc { v <= hi } else { v < hi });
                        lo_ok && hi_ok
                    }
                    Self::IsIn(vs) => vs.contains(&v),
                    Self::NotIn(vs) => !vs.contains(&v),
                    Self::IsNull | Self::IsNotNull => unreachable!(),
                },
            },
        }
    }
}

#[derive(Clone, Debug)]
enum StrPredOp {
    Eq(&'static str),
    NotEq(&'static str),
    IsIn(Vec<&'static str>),
    NotIn(Vec<&'static str>),
    StartsWith(&'static str),
    Contains(&'static str),
    IsNull,
    IsNotNull,
}

impl StrPredOp {
    fn to_predicate(&self) -> ValuePredicate {
        match self {
            Self::Eq(s) => ValuePredicate::Eq(ScalarValue::from(*s)),
            Self::NotEq(s) => ValuePredicate::NotEq(ScalarValue::from(*s)),
            Self::IsIn(vs) => {
                ValuePredicate::In(vs.iter().map(|&s| ScalarValue::from(s)).collect())
            }
            Self::NotIn(vs) => {
                ValuePredicate::NotIn(vs.iter().map(|&s| ScalarValue::from(s)).collect())
            }
            Self::StartsWith(p) => ValuePredicate::StartsWith(Bytes::from_static(p.as_bytes())),
            Self::Contains(n) => ValuePredicate::Contains(Bytes::from_static(n.as_bytes())),
            Self::IsNull => ValuePredicate::IsNull,
            Self::IsNotNull => ValuePredicate::IsNotNull,
        }
    }

    fn eval(&self, val: Option<&str>, null_allowed: bool) -> bool {
        match self {
            Self::IsNull => val.is_none(),
            Self::IsNotNull => val.is_some() || null_allowed,
            _ => match val {
                None => null_allowed,
                Some(s) => match self {
                    Self::Eq(rhs) => s == *rhs,
                    Self::NotEq(rhs) => s != *rhs,
                    Self::IsIn(vs) => vs.contains(&s),
                    Self::NotIn(vs) => !vs.contains(&s),
                    Self::StartsWith(p) => s.starts_with(p),
                    Self::Contains(n) => s.contains(n),
                    Self::IsNull | Self::IsNotNull => unreachable!(),
                },
            },
        }
    }
}

#[derive(Clone, Debug)]
enum VirtTarget {
    ExplicitRowNumber,
    ExplicitRowGroupIndex,
    RegisteredRowNumber { name: &'static str, offset: i64 },
    RegisteredRowGroupIndex { name: &'static str },
}

impl VirtTarget {
    fn selector(&self) -> ColumnSelector {
        match self {
            Self::ExplicitRowNumber => row_number(),
            Self::ExplicitRowGroupIndex => row_group_index(),
            Self::RegisteredRowNumber { name, .. } | Self::RegisteredRowGroupIndex { name } => {
                col(*name)
            }
        }
    }

    fn eval_value(&self, row: &FixtureRow) -> i64 {
        match self {
            Self::ExplicitRowNumber => row.file_row,
            Self::ExplicitRowGroupIndex | Self::RegisteredRowGroupIndex { .. } => row.rg_idx as i64,
            Self::RegisteredRowNumber { offset, .. } => row.file_row + *offset,
        }
    }
}

struct ModArrayFilter {
    modulus: i64,
    remainder: i64,
    passes_null: bool,
}

impl ColumnFilter for ModArrayFilter {
    fn filter(&self, values: &dyn Array) -> par1_arrow::reader::Result<BooleanArray> {
        let arr = values.as_primitive::<arrow_array::types::Int64Type>();
        let mask: Vec<Option<bool>> = arr
            .iter()
            .map(|opt| match opt {
                Some(v) => Some(v.rem_euclid(self.modulus) == self.remainder),
                None => Some(self.passes_null),
            })
            .collect();
        Ok(BooleanArray::from(mask))
    }

    fn passes_null(&self) -> bool {
        self.passes_null
    }
}

#[derive(Clone, Debug)]
enum RefFilter {
    PhysInt {
        col_name: &'static str,
        op: IntPredOp,
        null_allowed: bool,
    },
    PhysStr {
        col_name: &'static str,
        op: StrPredOp,
        null_allowed: bool,
    },
    VirtPred {
        target: VirtTarget,
        op: IntPredOp,
        null_allowed: bool,
    },
    PhysColumnMod {
        col_name: &'static str,
        modulus: i64,
        remainder: i64,
        passes_null: bool,
    },
    VirtColumnMod {
        target: VirtTarget,
        modulus: i64,
        remainder: i64,
        passes_null: bool,
    },
    /// Pure-virtual `ScanFilter::Batch` over `[row_number(), row_group_index()]`.
    PureVirtBatchExplicit { rn_mod: i64, rg_allowed: Vec<i64> },
    /// Pure-virtual `ScanFilter::Batch` via `Columns::names` over registered virtual columns.
    PureVirtBatchNamed {
        rn_name: &'static str,
        rn_offset: i64,
        rg_name: &'static str,
        min_sum: i64,
    },
    /// Mixed physical + virtual `ScanFilter::Batch`: checks `score.unwrap_or(rn_val) >= threshold`
    /// and verifies `BooleanArray` NULL entries do not pass.
    MixedCoalesceBatch {
        rn_name: &'static str,
        rn_offset: i64,
        threshold: i64,
        emit_null_for_false: bool,
    },
    /// Mixed physical + virtual `ScanFilter::Batch` via `Columns::Selectors` combining
    /// `[col("id"), row_number(), col("plain_note")]` with duplicate `row_number()`
    /// to verify selector deduplication and physical-before-virtual ordering.
    MixedSelectorBatch { divisor: i64 },
}

impl RefFilter {
    fn to_filter(&self) -> ScanFilter {
        match self {
            Self::PhysInt {
                col_name,
                op,
                null_allowed,
            } => ScanFilter::from(
                par1_ir::ColumnPredicate::new(col(*col_name), op.to_predicate())
                    .with_null_allowed(*null_allowed),
            ),
            Self::PhysStr {
                col_name,
                op,
                null_allowed,
            } => ScanFilter::from(
                par1_ir::ColumnPredicate::new(col(*col_name), op.to_predicate())
                    .with_null_allowed(*null_allowed),
            ),
            Self::VirtPred {
                target,
                op,
                null_allowed,
            } => ScanFilter::from(
                par1_ir::ColumnPredicate::new(target.selector(), op.to_predicate())
                    .with_null_allowed(*null_allowed),
            ),
            Self::PhysColumnMod {
                col_name,
                modulus,
                remainder,
                passes_null,
            } => ScanFilter::Column {
                column: col(*col_name),
                filter: Arc::new(ModArrayFilter {
                    modulus: *modulus,
                    remainder: *remainder,
                    passes_null: *passes_null,
                }),
            },
            Self::VirtColumnMod {
                target,
                modulus,
                remainder,
                passes_null,
            } => ScanFilter::Column {
                column: target.selector(),
                filter: Arc::new(ModArrayFilter {
                    modulus: *modulus,
                    remainder: *remainder,
                    passes_null: *passes_null,
                }),
            },
            Self::PureVirtBatchExplicit { rn_mod, rg_allowed } => {
                let rn_mod = *rn_mod;
                let rg_allowed = rg_allowed.clone();
                ScanFilter::Batch {
                    columns: Columns::from([row_number(), row_group_index()]),
                    filter: Arc::new(move |batch: &RecordBatch| {
                        assert_eq!(batch.num_columns(), 2);
                        let rns = batch
                            .column(0)
                            .as_primitive::<arrow_array::types::Int64Type>();
                        let rgs = batch
                            .column(1)
                            .as_primitive::<arrow_array::types::Int64Type>();
                        assert_eq!(rns.null_count(), 0);
                        assert_eq!(rgs.null_count(), 0);
                        let mask: Vec<bool> = rns
                            .values()
                            .iter()
                            .zip(rgs.values())
                            .map(|(&rn, &rg)| {
                                rn.rem_euclid(rn_mod) != 0 && rg_allowed.contains(&rg)
                            })
                            .collect();
                        Ok(BooleanArray::from(mask))
                    }),
                }
            }
            Self::PureVirtBatchNamed {
                rn_name,
                rg_name,
                min_sum,
                ..
            } => {
                let rn_name = *rn_name;
                let rg_name = *rg_name;
                let min_sum = *min_sum;
                ScanFilter::Batch {
                    // Intentionally repeat `rn_name` to verify deduplication.
                    columns: Columns::names([rn_name, rg_name, rn_name]),
                    filter: Arc::new(move |batch: &RecordBatch| {
                        assert_eq!(batch.num_columns(), 2);
                        assert_eq!(batch.schema().field(0).name(), rn_name);
                        assert_eq!(batch.schema().field(1).name(), rg_name);
                        let rns = batch
                            .column(0)
                            .as_primitive::<arrow_array::types::Int64Type>();
                        let rgs = batch
                            .column(1)
                            .as_primitive::<arrow_array::types::Int64Type>();
                        let mask: Vec<bool> = rns
                            .values()
                            .iter()
                            .zip(rgs.values())
                            .map(|(&rn, &rg)| rn + rg >= min_sum)
                            .collect();
                        Ok(BooleanArray::from(mask))
                    }),
                }
            }
            Self::MixedCoalesceBatch {
                rn_name,
                threshold,
                emit_null_for_false,
                ..
            } => {
                let rn_name = *rn_name;
                let threshold = *threshold;
                let emit_null_for_false = *emit_null_for_false;
                // List virtual name BEFORE physical name to verify BatchFilter
                // receives physical columns first, then virtual columns.
                ScanFilter::Batch {
                    columns: Columns::names([rn_name, "score"]),
                    filter: Arc::new(move |batch: &RecordBatch| {
                        assert_eq!(batch.num_columns(), 2);
                        assert_eq!(batch.schema().field(0).name(), "score");
                        assert_eq!(batch.schema().field(1).name(), rn_name);
                        let scores = batch
                            .column(0)
                            .as_primitive::<arrow_array::types::Int64Type>();
                        let rns = batch
                            .column(1)
                            .as_primitive::<arrow_array::types::Int64Type>();
                        let mask: Vec<Option<bool>> = (0..batch.num_rows())
                            .map(|i| {
                                let eff = if scores.is_valid(i) {
                                    scores.value(i)
                                } else {
                                    rns.value(i)
                                };
                                if eff >= threshold {
                                    Some(true)
                                } else if emit_null_for_false && i % 2 == 0 {
                                    None
                                } else {
                                    Some(false)
                                }
                            })
                            .collect();
                        Ok(BooleanArray::from(mask))
                    }),
                }
            }
            Self::MixedSelectorBatch { divisor } => {
                let divisor = *divisor;
                ScanFilter::Batch {
                    // Mix selectors out of schema order and duplicate `row_number()`.
                    columns: Columns::from([
                        col("plain_note"),
                        row_number(),
                        col("id"),
                        row_number(),
                    ]),
                    filter: Arc::new(move |batch: &RecordBatch| {
                        assert_eq!(batch.num_columns(), 3);
                        assert_eq!(batch.schema().field(0).name(), "id");
                        assert_eq!(batch.schema().field(1).name(), "plain_note");
                        assert_eq!(batch.schema().field(2).name(), "row_number");
                        let ids = batch
                            .column(0)
                            .as_primitive::<arrow_array::types::Int64Type>();
                        let notes = batch.column(1).as_string::<i32>();
                        let rns = batch
                            .column(2)
                            .as_primitive::<arrow_array::types::Int64Type>();
                        let mask: Vec<bool> = (0..batch.num_rows())
                            .map(|i| {
                                let note_len = if notes.is_valid(i) {
                                    notes.value(i).len() as i64
                                } else {
                                    0
                                };
                                (ids.value(i) + rns.value(i) + note_len).rem_euclid(divisor) != 0
                            })
                            .collect();
                        Ok(BooleanArray::from(mask))
                    }),
                }
            }
        }
    }

    fn eval(&self, row: &FixtureRow) -> bool {
        match self {
            Self::PhysInt {
                col_name,
                op,
                null_allowed,
            } => {
                let v = match *col_name {
                    "id" => Some(row.id),
                    "grp" => Some(row.grp),
                    "score" => row.score,
                    "bloom_key" => Some(row.bloom_key),
                    other => panic!("unexpected int col {other}"),
                };
                op.eval(v, *null_allowed)
            }
            Self::PhysStr {
                col_name,
                op,
                null_allowed,
            } => {
                let v = match *col_name {
                    "dict_tag" => row.dict_tag.as_deref(),
                    "plain_note" => row.plain_note.as_deref(),
                    other => panic!("unexpected str col {other}"),
                };
                op.eval(v, *null_allowed)
            }
            Self::VirtPred {
                target,
                op,
                null_allowed,
            } => op.eval(Some(target.eval_value(row)), *null_allowed),
            Self::PhysColumnMod {
                col_name,
                modulus,
                remainder,
                passes_null,
            } => {
                let v = match *col_name {
                    "id" => Some(row.id),
                    "grp" => Some(row.grp),
                    "score" => row.score,
                    "bloom_key" => Some(row.bloom_key),
                    other => panic!("unexpected int col {other}"),
                };
                match v {
                    Some(x) => x.rem_euclid(*modulus) == *remainder,
                    None => *passes_null,
                }
            }
            Self::VirtColumnMod {
                target,
                modulus,
                remainder,
                ..
            } => target.eval_value(row).rem_euclid(*modulus) == *remainder,
            Self::PureVirtBatchExplicit { rn_mod, rg_allowed } => {
                row.file_row.rem_euclid(*rn_mod) != 0 && rg_allowed.contains(&(row.rg_idx as i64))
            }
            Self::PureVirtBatchNamed {
                rn_offset, min_sum, ..
            } => (row.file_row + *rn_offset) + (row.rg_idx as i64) >= *min_sum,
            Self::MixedCoalesceBatch {
                rn_offset,
                threshold,
                ..
            } => {
                let eff = row.score.unwrap_or(row.file_row + *rn_offset);
                eff >= *threshold
            }
            Self::MixedSelectorBatch { divisor } => {
                let note_len = row.plain_note.as_ref().map_or(0, |s| s.len() as i64);
                (row.id + row.file_row + note_len).rem_euclid(*divisor) != 0
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ProjVal<T> {
    Omitted,
    Null,
    Value(T),
}

impl<T> ProjVal<T> {
    fn from_opt(projected: bool, value: Option<T>) -> Self {
        if !projected {
            Self::Omitted
        } else if let Some(v) = value {
            Self::Value(v)
        } else {
            Self::Null
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ProjectedOutputRow {
    id: Option<i64>,
    score: ProjVal<i64>,
    dict_tag: ProjVal<String>,
    plain_note: ProjVal<String>,
    virtuals: Vec<i64>,
}

#[derive(Clone)]
struct DifferentialCase {
    label: String,
    phys_cols: Vec<&'static str>,
    vcols: Vec<VirtualColumn>,
    rows_spec: RefRowsSpec,
    filters: Vec<RefFilter>,
    offset: usize,
    limit: Option<usize>,
    batch_size: usize,
    window_bytes: usize,
}

impl DifferentialCase {
    fn to_scan_options(
        &self,
        pruning: PruningOptions,
        policy: FetchPolicy,
        order: FilterOrder,
    ) -> ScanOptions {
        let cols = if self.phys_cols.is_empty() {
            Columns::None
        } else {
            Columns::names(self.phys_cols.iter().copied())
        };
        let mut opts = ScanOptions::new()
            .with_columns(cols)
            .with_virtual_columns(self.vcols.clone())
            .with_rows(self.rows_spec.to_rows())
            .with_filters(self.filters.iter().map(RefFilter::to_filter))
            .with_pruning(pruning)
            .with_fetch_policy(policy)
            .with_filter_order(order)
            .with_io_hints(IoHints::REMOTE)
            .with_batch_size(self.batch_size)
            .with_window_bytes(self.window_bytes)
            .with_offset(self.offset);
        if let Some(lim) = self.limit {
            opts = opts.with_limit(lim);
        }
        opts
    }

    /// Brute-force row-by-row reference evaluator returning expected output rows
    /// AND the 0-based file-global row indices of every expected surviving row.
    fn reference_eval(&self, fixture: &FixtureFile) -> (Vec<ProjectedOutputRow>, Vec<u64>) {
        let mut offset_rem = self.offset;
        let mut limit_rem = self.limit;
        let mut out_rows = Vec::new();
        let mut file_indices = Vec::new();

        for (rg, mask, apply_filters) in self.rows_spec.expand(fixture) {
            if limit_rem == Some(0) {
                break;
            }
            let base = fixture.rg_offsets[rg];
            for (local, &selected) in mask.iter().enumerate() {
                if !selected {
                    continue;
                }
                let row = &fixture.rows[base + local];
                if apply_filters && !self.filters.iter().all(|f| f.eval(row)) {
                    continue;
                }
                if offset_rem > 0 {
                    offset_rem -= 1;
                    continue;
                }
                if let Some(rem) = &mut limit_rem {
                    if *rem == 0 {
                        break;
                    }
                    *rem -= 1;
                }
                let virtuals = self
                    .vcols
                    .iter()
                    .map(|vc| match vc {
                        VirtualColumn::RowNumber { offset, .. } => row.file_row + *offset,
                        VirtualColumn::RowGroupIndex { .. } => row.rg_idx as i64,
                        other => panic!("unexpected VirtualColumn variant: {other:?}"),
                    })
                    .collect();
                out_rows.push(ProjectedOutputRow {
                    id: self.phys_cols.contains(&"id").then_some(row.id),
                    score: ProjVal::from_opt(self.phys_cols.contains(&"score"), row.score),
                    dict_tag: ProjVal::from_opt(
                        self.phys_cols.contains(&"dict_tag"),
                        row.dict_tag.clone(),
                    ),
                    plain_note: ProjVal::from_opt(
                        self.phys_cols.contains(&"plain_note"),
                        row.plain_note.clone(),
                    ),
                    virtuals,
                });
                file_indices.push(row.file_row as u64);
            }
        }
        (out_rows, file_indices)
    }

    fn decode_batches(&self, batches: &[RecordBatch]) -> Vec<ProjectedOutputRow> {
        // Physical columns are always emitted in Parquet schema order.
        let ordered_phys: Vec<&'static str> = ["id", "score", "dict_tag", "plain_note"]
            .into_iter()
            .filter(|c| self.phys_cols.contains(c))
            .collect();
        let mut out = Vec::new();
        for batch in batches {
            assert_eq!(batch.num_columns(), ordered_phys.len() + self.vcols.len());
            for row_idx in 0..batch.num_rows() {
                let mut col_i = 0usize;
                let mut id = None;
                let mut score = ProjVal::Omitted;
                let mut dict_tag = ProjVal::Omitted;
                let mut plain_note = ProjVal::Omitted;
                for &name in &ordered_phys {
                    assert_eq!(batch.schema().field(col_i).name(), name);
                    match name {
                        "id" => {
                            let arr = batch
                                .column(col_i)
                                .as_primitive::<arrow_array::types::Int64Type>();
                            assert!(arr.is_valid(row_idx));
                            id = Some(arr.value(row_idx));
                        }
                        "score" => {
                            let arr = batch
                                .column(col_i)
                                .as_primitive::<arrow_array::types::Int64Type>();
                            score = ProjVal::from_opt(
                                true,
                                arr.is_valid(row_idx).then(|| arr.value(row_idx)),
                            );
                        }
                        "dict_tag" => {
                            let arr = batch.column(col_i).as_string::<i32>();
                            dict_tag = ProjVal::from_opt(
                                true,
                                arr.is_valid(row_idx).then(|| arr.value(row_idx).to_owned()),
                            );
                        }
                        "plain_note" => {
                            let arr = batch.column(col_i).as_string::<i32>();
                            plain_note = ProjVal::from_opt(
                                true,
                                arr.is_valid(row_idx).then(|| arr.value(row_idx).to_owned()),
                            );
                        }
                        other => panic!("unexpected col {other}"),
                    }
                    col_i += 1;
                }
                let mut virtuals = Vec::with_capacity(self.vcols.len());
                for vc in &self.vcols {
                    assert_eq!(batch.schema().field(col_i).name(), vc.field().name());
                    let arr = batch
                        .column(col_i)
                        .as_primitive::<arrow_array::types::Int64Type>();
                    assert_eq!(arr.null_count(), 0);
                    virtuals.push(arr.value(row_idx));
                    col_i += 1;
                }
                out.push(ProjectedOutputRow {
                    id,
                    score,
                    dict_tag,
                    plain_note,
                    virtuals,
                });
            }
        }
        out
    }
}

fn verify_case_across_matrix(
    fixture: &FixtureFile,
    pf: &ParquetFile,
    case: &DifferentialCase,
    check_async_and_pull: bool,
) {
    let (expected_rows, expected_file_indices) = case.reference_eval(fixture);

    let prunings = [PruningOptions::ALL, PruningOptions::DECODE_ONLY];
    let policies = [
        FetchPolicy::Eager,
        FetchPolicy::FilterFirst,
        FetchPolicy::Adaptive,
    ];
    let orders = [FilterOrder::Fixed, FilterOrder::Adaptive];

    for pruning in prunings {
        for policy in policies {
            for order in orders {
                let opts = case.to_scan_options(pruning, policy, order);
                // Sync ParquetReader
                let sync_batches: Vec<RecordBatch> = pf
                    .scan(opts.clone())
                    .unwrap()
                    .into_reader(fixture.bytes.clone())
                    .collect::<Result<_, _>>()
                    .unwrap();
                let sync_rows = case.decode_batches(&sync_batches);
                assert_eq!(
                    sync_rows, expected_rows,
                    "sync mismatch on case={} pruning={pruning:?} policy={policy:?} order={order:?}",
                    case.label
                );

                // Pull ParquetScan (plus planned_row_range() soundness check) and
                // AsyncParquetReader parity.
                if check_async_and_pull
                    || (pruning == PruningOptions::ALL && order == FilterOrder::Adaptive)
                {
                    let mut scan = pf.scan(opts.clone()).unwrap();
                    let planned = scan.planned_row_range().unwrap();
                    if !expected_file_indices.is_empty() {
                        let range = planned.expect("non-empty output must have Some planned range");
                        for &idx in &expected_file_indices {
                            assert!(
                                range.contains(&idx),
                                "planned_row_range {range:?} missed emitted file row {idx} \
                                 on case={} pruning={pruning:?}",
                                case.label
                            );
                        }
                    }
                    let (pull_batches, _) = drive_pull_scan(&mut scan, &fixture.bytes);
                    assert_eq!(
                        case.decode_batches(&pull_batches),
                        expected_rows,
                        "pull mismatch on case={} pruning={pruning:?} policy={policy:?} order={order:?}",
                        case.label
                    );

                    let async_src =
                        YieldingAsyncSource::new(fixture.bytes.clone(), IoHints::REMOTE, 1);
                    let async_batches = read_async_all(async_src, pf, opts);
                    assert_eq!(
                        case.decode_batches(&async_batches),
                        expected_rows,
                        "async mismatch on case={} pruning={pruning:?} policy={policy:?} order={order:?}",
                        case.label
                    );
                }
            }
        }
    }
}

// ============================================================================
// 1. Differential testing vs brute-force reference evaluator
// ============================================================================

#[test]
fn differential_virtual_filters_and_exclusions_full_matrix() {
    let fixture = build_differential_fixture();
    let pf = ParquetFile::open(
        &fixture.bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let total = fixture.rows.len();

    let std_vcols = || {
        vec![
            VirtualColumn::row_number("rn"),
            VirtualColumn::row_number_with_offset("rn_pos", 50_000),
            VirtualColumn::row_number_with_offset("rn_neg", -500),
            VirtualColumn::row_group_index("rg"),
        ]
    };

    let file_excl_bits: Vec<bool> = (0..total)
        .map(|i| i % 5 == 0 || i == 27 || i == 80)
        .collect();
    let rg2_excl_bits: Vec<bool> = (0..fixture.rg_sizes[2]).map(|i| i % 3 == 1).collect();
    let rg4_incl_bits: Vec<bool> = (0..fixture.rg_sizes[4]).map(|i| i % 2 == 0).collect();

    let cases = vec![
        // Chained physical (PLAIN + dict + Bloom + nullable or_null) + virtual
        // predicates across all comparison ops.
        DifferentialCase {
            label: "chained_phys_and_virtual_eq_ne_range_in_notin".into(),
            phys_cols: vec!["id", "score", "dict_tag", "plain_note"],
            vcols: std_vcols(),
            rows_spec: RefRowsSpec::All,
            filters: vec![
                RefFilter::VirtPred {
                    target: VirtTarget::ExplicitRowNumber,
                    op: IntPredOp::Between(10, 95),
                    null_allowed: false,
                },
                RefFilter::VirtPred {
                    target: VirtTarget::RegisteredRowNumber {
                        name: "rn_pos",
                        offset: 50_000,
                    },
                    op: IntPredOp::NotIn(vec![50_012, 50_027, 50_062, 50_081]),
                    null_allowed: true, // or_null has no effect on non-null virtual col
                },
                RefFilter::VirtPred {
                    target: VirtTarget::RegisteredRowNumber {
                        name: "rn_neg",
                        offset: -500,
                    },
                    op: IntPredOp::NotEq(-470),
                    null_allowed: false,
                },
                RefFilter::VirtPred {
                    target: VirtTarget::ExplicitRowGroupIndex,
                    op: IntPredOp::IsIn(vec![0, 2, 4]),
                    null_allowed: false,
                },
                RefFilter::PhysStr {
                    col_name: "dict_tag",
                    op: StrPredOp::IsIn(vec!["alpha", "gamma"]),
                    null_allowed: true,
                },
                RefFilter::PhysInt {
                    col_name: "score",
                    op: IntPredOp::Range {
                        lower: Some((-12, false)),
                        upper: Some((15, true)),
                    },
                    null_allowed: true,
                },
            ],
            offset: 3,
            limit: Some(19),
            batch_size: 6,
            window_bytes: 512,
        },
        // Bloom filter + virtual Eq/IsNotNull + Rows::exclude_indices (unsorted + dupes).
        DifferentialCase {
            label: "bloom_plus_virtual_and_exclude_indices".into(),
            phys_cols: vec!["id", "score"],
            vcols: std_vcols(),
            rows_spec: RefRowsSpec::ExcludeIndices(vec![80, 10, 10, 44, 0, 111, 27]),
            filters: vec![
                RefFilter::PhysInt {
                    col_name: "bloom_key",
                    op: IntPredOp::Eq(501),
                    null_allowed: false,
                },
                RefFilter::VirtPred {
                    target: VirtTarget::ExplicitRowNumber,
                    op: IntPredOp::IsNotNull,
                    null_allowed: false,
                },
                RefFilter::VirtPred {
                    target: VirtTarget::RegisteredRowGroupIndex { name: "rg" },
                    op: IntPredOp::NotEq(0),
                    null_allowed: false,
                },
            ],
            offset: 0,
            limit: None,
            batch_size: 4,
            window_bytes: 256,
        },
        // Virtual IsNull always yields zero rows (even with or_null=true).
        DifferentialCase {
            label: "virtual_is_null_empty".into(),
            phys_cols: vec!["id"],
            vcols: std_vcols(),
            rows_spec: RefRowsSpec::All,
            filters: vec![
                RefFilter::VirtPred {
                    target: VirtTarget::RegisteredRowNumber {
                        name: "rn_neg",
                        offset: -500,
                    },
                    op: IntPredOp::IsNull,
                    null_allowed: true,
                },
                RefFilter::PhysInt {
                    col_name: "score",
                    op: IntPredOp::IsNull,
                    null_allowed: false,
                },
            ],
            offset: 0,
            limit: Some(10),
            batch_size: 5,
            window_bytes: 256,
        },
        // Virtual + physical ScanFilter::Column (ColumnFilter) + Rows::exclude_ranges
        // (unsorted, overlapping, inverted, out-of-bounds clamped).
        DifferentialCase {
            label: "column_hooks_and_exclude_ranges".into(),
            phys_cols: vec!["id", "score", "dict_tag"],
            vcols: std_vcols(),
            rows_spec: RefRowsSpec::ExcludeRanges(vec![
                60..70,
                5..12,
                10..15,
                Range { start: 50, end: 40 }, // inverted (ignored)
                105..500,
            ]),
            filters: vec![
                RefFilter::VirtColumnMod {
                    target: VirtTarget::RegisteredRowNumber {
                        name: "rn_pos",
                        offset: 50_000,
                    },
                    modulus: 3,
                    remainder: 1,
                    passes_null: true, // virtual col has no NULLs
                },
                RefFilter::VirtColumnMod {
                    target: VirtTarget::ExplicitRowGroupIndex,
                    modulus: 2,
                    remainder: 0,
                    passes_null: false,
                },
                RefFilter::PhysColumnMod {
                    col_name: "score",
                    modulus: 2,
                    remainder: 0,
                    passes_null: true,
                },
            ],
            offset: 1,
            limit: Some(12),
            batch_size: 5,
            window_bytes: 384,
        },
        // Pure-virtual + mixed physical/virtual ScanFilter::Batch + Rows::exclude_mask
        // with sliced non-zero bit offset.
        DifferentialCase {
            label: "pure_and_mixed_batch_filters_with_sliced_exclude_mask".into(),
            phys_cols: vec!["id", "score", "plain_note"],
            vcols: std_vcols(),
            rows_spec: RefRowsSpec::ExcludeMask {
                bits: file_excl_bits,
                bit_offset: 13,
            },
            filters: vec![
                RefFilter::PureVirtBatchExplicit {
                    rn_mod: 4,
                    rg_allowed: vec![0, 2, 3, 4],
                },
                RefFilter::PureVirtBatchNamed {
                    rn_name: "rn_neg",
                    rn_offset: -500,
                    rg_name: "rg",
                    min_sum: -485,
                },
                RefFilter::MixedCoalesceBatch {
                    rn_name: "rn_pos",
                    rn_offset: 50_000,
                    threshold: 0,
                    emit_null_for_false: true,
                },
                RefFilter::MixedSelectorBatch { divisor: 3 },
            ],
            offset: 2,
            limit: Some(25),
            batch_size: 7,
            window_bytes: 512,
        },
        // Reordered & repeated Rows::builder with GroupRows::exclude_* (including
        // empty RG 1, sliced exclude_mask with non-zero bit offset, and
        // row_group_unfiltered bypassing filters!) + Columns::None virtual-only.
        DifferentialCase {
            label: "builder_group_exclusions_unfiltered_and_columns_none".into(),
            phys_cols: vec![],
            vcols: std_vcols(),
            rows_spec: RefRowsSpec::Entries(vec![
                RefRgEntry {
                    rg: 4,
                    sel: RefGroupSel::Mask {
                        bits: rg4_incl_bits,
                        bit_offset: 5,
                    },
                    apply_filters: true,
                },
                RefRgEntry {
                    rg: 1, // empty 0-row RG
                    sel: RefGroupSel::All,
                    apply_filters: true,
                },
                RefRgEntry {
                    rg: 2,
                    sel: RefGroupSel::ExcludeMask {
                        bits: rg2_excl_bits,
                        bit_offset: 9,
                    },
                    apply_filters: true,
                },
                RefRgEntry {
                    rg: 0,
                    sel: RefGroupSel::ExcludeRanges(vec![0..4, 10..20, 25..100]),
                    apply_filters: false, // unfiltered!
                },
                RefRgEntry {
                    rg: 3,
                    sel: RefGroupSel::ExcludeIndices(vec![18, 0, 5, 5, 11]),
                    apply_filters: true,
                },
                RefRgEntry {
                    rg: 2,
                    sel: RefGroupSel::Ranges(vec![0..3, 30..35]),
                    apply_filters: true,
                },
                RefRgEntry {
                    rg: 0,
                    sel: RefGroupSel::Indices(vec![26, 1, 13, 1]),
                    apply_filters: true,
                },
                RefRgEntry {
                    rg: 4,
                    sel: RefGroupSel::None,
                    apply_filters: true,
                },
            ]),
            filters: vec![
                RefFilter::VirtPred {
                    target: VirtTarget::ExplicitRowNumber,
                    op: IntPredOp::Range {
                        lower: Some((20, true)),
                        upper: Some((105, false)),
                    },
                    null_allowed: false,
                },
                RefFilter::PhysStr {
                    col_name: "plain_note",
                    op: StrPredOp::IsNotNull,
                    null_allowed: false,
                },
            ],
            offset: 4,
            limit: Some(30),
            batch_size: 5,
            window_bytes: 256,
        },
        // Reordered & repeated Rows::row_groups with string Eq / NotIn / IsNull
        // predicates and boundary i64::MIN row_number_with_offset filter.
        DifferentialCase {
            label: "reordered_row_groups_str_ops_and_i64_min_offset".into(),
            phys_cols: vec!["id", "dict_tag", "plain_note"],
            vcols: vec![
                VirtualColumn::row_number_with_offset("rn_min", i64::MIN),
                VirtualColumn::row_group_index("rg"),
            ],
            rows_spec: RefRowsSpec::RowGroups(vec![4, 1, 2, 0, 2]),
            filters: vec![
                RefFilter::VirtPred {
                    target: VirtTarget::RegisteredRowNumber {
                        name: "rn_min",
                        offset: i64::MIN,
                    },
                    op: IntPredOp::Range {
                        lower: Some((i64::MIN + 5, true)),
                        upper: Some((i64::MIN + 100, true)),
                    },
                    null_allowed: false,
                },
                RefFilter::PhysStr {
                    col_name: "dict_tag",
                    op: StrPredOp::NotIn(vec!["beta", "delta"]),
                    null_allowed: true,
                },
            ],
            offset: 2,
            limit: Some(24),
            batch_size: 6,
            window_bytes: 512,
        },
        // String Eq and IsNull on nullable PLAIN / dictionary columns + virtual NotIn.
        DifferentialCase {
            label: "str_eq_and_is_null_plus_virtual_not_in".into(),
            phys_cols: vec!["id", "dict_tag", "plain_note"],
            vcols: std_vcols(),
            rows_spec: RefRowsSpec::All,
            filters: vec![
                RefFilter::PhysStr {
                    col_name: "dict_tag",
                    op: StrPredOp::Eq("alpha"),
                    null_allowed: false,
                },
                RefFilter::PhysStr {
                    col_name: "plain_note",
                    op: StrPredOp::IsNull,
                    null_allowed: false,
                },
                RefFilter::VirtPred {
                    target: VirtTarget::ExplicitRowNumber,
                    op: IntPredOp::NotIn(vec![0, 5, 10]),
                    null_allowed: false,
                },
            ],
            offset: 0,
            limit: None,
            batch_size: 4,
            window_bytes: 256,
        },
    ];

    for case in &cases {
        verify_case_across_matrix(&fixture, &pf, case, true);
    }

    // Verify `ScanFilter::Batch { columns: Columns::All, .. }` stays physical-only
    // even when virtual columns are registered on the scan.
    let phys_col_count = pf.arrow_schema().fields().len();
    let seen_cols = Arc::new(AtomicUsize::new(0));
    let seen_cols_cb = Arc::clone(&seen_cols);
    let batches: Vec<RecordBatch> = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vec![
                    VirtualColumn::row_number("rn"),
                    VirtualColumn::row_group_index("rg"),
                ])
                .with_filter(ScanFilter::Batch {
                    columns: Columns::All,
                    filter: Arc::new(move |batch: &RecordBatch| {
                        assert_eq!(batch.num_columns(), phys_col_count);
                        seen_cols_cb.store(batch.num_columns(), Ordering::Relaxed);
                        Ok(BooleanArray::from(vec![true; batch.num_rows()]))
                    }),
                }),
        )
        .unwrap()
        .into_reader(fixture.bytes.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(seen_cols.load(Ordering::Relaxed), phys_col_count);
    let emitted: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(emitted, total);
}

#[test]
fn differential_seeded_random_virtual_filters_and_exclusions() {
    let fixture = build_differential_fixture();
    let pf = ParquetFile::open(
        &fixture.bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let total = fixture.rows.len();
    let mut rng = StdRng::seed_from_u64(0x51A7_E01D_2026_0001);

    let vcols = vec![
        VirtualColumn::row_number("rn"),
        VirtualColumn::row_number_with_offset("rn_pos", 10_000),
        VirtualColumn::row_number_with_offset("rn_neg", -250),
        VirtualColumn::row_group_index("rg"),
    ];

    for iter in 0..32usize {
        let phys_cols: Vec<&'static str> = match rng.random_range(0..5u8) {
            0 => vec![],
            1 => vec!["id"],
            2 => vec!["id", "score"],
            3 => vec!["id", "dict_tag", "plain_note"],
            _ => vec!["id", "score", "dict_tag", "plain_note"],
        };

        let rows_spec = match rng.random_range(0..9u8) {
            0 => RefRowsSpec::All,
            1 => {
                let a = rng.random_range(0..=total + 5) as u64;
                let b = rng.random_range(0..=total + 5) as u64;
                RefRowsSpec::Range(a..b)
            }
            2 => {
                let n = rng.random_range(1..=4);
                RefRowsSpec::Ranges(
                    (0..n)
                        .map(|_| {
                            let s = rng.random_range(0..=total + 3) as u64;
                            let e = rng.random_range(0..=total + 5) as u64;
                            s..e
                        })
                        .collect(),
                )
            }
            3 => {
                let n = rng.random_range(0..=25);
                RefRowsSpec::Indices((0..n).map(|_| rng.random_range(0..total) as u64).collect())
            }
            4 => RefRowsSpec::Mask {
                bits: (0..total).map(|_| rng.random_bool(0.55)).collect(),
                bit_offset: rng.random_range(0..17),
            },
            5 => {
                let n = rng.random_range(1..=4);
                RefRowsSpec::ExcludeRanges(
                    (0..n)
                        .map(|_| {
                            let s = rng.random_range(0..=total + 3) as u64;
                            let e = rng.random_range(0..=total + 5) as u64;
                            s..e
                        })
                        .collect(),
                )
            }
            6 => {
                let n = rng.random_range(0..=30);
                RefRowsSpec::ExcludeIndices(
                    (0..n).map(|_| rng.random_range(0..total) as u64).collect(),
                )
            }
            7 => RefRowsSpec::ExcludeMask {
                bits: (0..total).map(|_| rng.random_bool(0.45)).collect(),
                bit_offset: rng.random_range(0..17),
            },
            _ => {
                let n_entries = rng.random_range(1..=5);
                let mut entries = Vec::with_capacity(n_entries);
                for _ in 0..n_entries {
                    let rg = rng.random_range(0..fixture.rg_sizes.len());
                    let rg_len = fixture.rg_sizes[rg];
                    let sel = match rng.random_range(0..7u8) {
                        0 => RefGroupSel::All,
                        1 => RefGroupSel::None,
                        2 => RefGroupSel::Range(
                            rng.random_range(0..=rg_len + 2)..rng.random_range(0..=rg_len + 2),
                        ),
                        3 => {
                            let a = rng.random_range(0..=rg_len + 2);
                            let b = rng.random_range(0..=rg_len + 2);
                            RefGroupSel::ExcludeRanges(std::iter::once(a..b).collect())
                        }
                        4 if rg_len > 0 => {
                            let k = rng.random_range(0..=rg_len.min(8));
                            RefGroupSel::ExcludeIndices(
                                (0..k).map(|_| rng.random_range(0..rg_len)).collect(),
                            )
                        }
                        5 => RefGroupSel::ExcludeMask {
                            bits: (0..rg_len).map(|_| rng.random_bool(0.4)).collect(),
                            bit_offset: rng.random_range(0..13),
                        },
                        _ => RefGroupSel::Mask {
                            bits: (0..rg_len).map(|_| rng.random_bool(0.6)).collect(),
                            bit_offset: rng.random_range(0..13),
                        },
                    };
                    entries.push(RefRgEntry {
                        rg,
                        sel,
                        apply_filters: rng.random_bool(0.75),
                    });
                }
                RefRowsSpec::Entries(entries)
            }
        };

        let n_filters = rng.random_range(1..=4);
        let mut filters = Vec::with_capacity(n_filters);
        for _ in 0..n_filters {
            let f = match rng.random_range(0..9u8) {
                0 => {
                    let lo = rng.random_range(-5..total as i64);
                    let hi = rng.random_range(lo..total as i64 + 10);
                    let target = match rng.random_range(0..3u8) {
                        0 => VirtTarget::ExplicitRowNumber,
                        1 => VirtTarget::RegisteredRowNumber {
                            name: "rn_pos",
                            offset: 10_000,
                        },
                        _ => VirtTarget::RegisteredRowNumber {
                            name: "rn_neg",
                            offset: -250,
                        },
                    };
                    let shift = match target {
                        VirtTarget::RegisteredRowNumber { offset, .. } => offset,
                        _ => 0,
                    };
                    let op = match rng.random_range(0..4u8) {
                        0 => IntPredOp::Between(lo + shift, hi + shift),
                        1 => IntPredOp::Range {
                            lower: Some((lo + shift, rng.random_bool(0.5))),
                            upper: Some((hi + shift, rng.random_bool(0.5))),
                        },
                        2 => IntPredOp::NotIn(
                            (0..4)
                                .map(|_| rng.random_range(0..total as i64) + shift)
                                .collect(),
                        ),
                        _ => IntPredOp::IsIn(
                            (0..20)
                                .map(|_| rng.random_range(0..total as i64) + shift)
                                .collect(),
                        ),
                    };
                    RefFilter::VirtPred {
                        target,
                        op,
                        null_allowed: rng.random_bool(0.3),
                    }
                }
                1 => {
                    let target = if rng.random_bool(0.5) {
                        VirtTarget::ExplicitRowGroupIndex
                    } else {
                        VirtTarget::RegisteredRowGroupIndex { name: "rg" }
                    };
                    let op = match rng.random_range(0..3u8) {
                        0 => IntPredOp::IsIn((0..3).map(|_| rng.random_range(0..5i64)).collect()),
                        1 => IntPredOp::NotEq(rng.random_range(0..5i64)),
                        _ => IntPredOp::Between(
                            rng.random_range(0..=2i64),
                            rng.random_range(2..=4i64),
                        ),
                    };
                    RefFilter::VirtPred {
                        target,
                        op,
                        null_allowed: rng.random_bool(0.2),
                    }
                }
                2 => RefFilter::PhysInt {
                    col_name: "score",
                    op: match rng.random_range(0..4u8) {
                        0 => IntPredOp::Range {
                            lower: Some((rng.random_range(-18..5), rng.random_bool(0.5))),
                            upper: Some((rng.random_range(5..22), rng.random_bool(0.5))),
                        },
                        1 => IntPredOp::IsNull,
                        2 => IntPredOp::IsNotNull,
                        _ => IntPredOp::NotEq(rng.random_range(-10..10)),
                    },
                    null_allowed: rng.random_bool(0.4),
                },
                3 => RefFilter::PhysStr {
                    col_name: "dict_tag",
                    op: match rng.random_range(0..3u8) {
                        0 => StrPredOp::IsIn(vec!["alpha", "beta", "gamma"]),
                        1 => StrPredOp::NotEq("delta"),
                        _ => StrPredOp::IsNotNull,
                    },
                    null_allowed: rng.random_bool(0.4),
                },
                4 => RefFilter::PhysStr {
                    col_name: "plain_note",
                    op: if rng.random_bool(0.5) {
                        StrPredOp::StartsWith("note-")
                    } else {
                        StrPredOp::Contains("-")
                    },
                    null_allowed: rng.random_bool(0.5),
                },
                5 => RefFilter::VirtColumnMod {
                    target: if rng.random_bool(0.5) {
                        VirtTarget::ExplicitRowNumber
                    } else {
                        VirtTarget::RegisteredRowNumber {
                            name: "rn_neg",
                            offset: -250,
                        }
                    },
                    modulus: rng.random_range(2..=5),
                    remainder: rng.random_range(0..=1),
                    passes_null: rng.random_bool(0.5),
                },
                6 => RefFilter::PureVirtBatchExplicit {
                    rn_mod: rng.random_range(2..=5),
                    rg_allowed: vec![0, 2, 3, 4],
                },
                7 => RefFilter::MixedCoalesceBatch {
                    rn_name: "rn_pos",
                    rn_offset: 10_000,
                    threshold: rng.random_range(-10..15),
                    emit_null_for_false: rng.random_bool(0.5),
                },
                _ => RefFilter::MixedSelectorBatch {
                    divisor: rng.random_range(2..=5),
                },
            };
            filters.push(f);
        }

        let offset = match rng.random_range(0..4u8) {
            0 => 0,
            1 => rng.random_range(1..=5),
            2 => rng.random_range(6..=20),
            _ => total + 3,
        };
        let limit = match rng.random_range(0..4u8) {
            0 => None,
            1 => Some(0),
            2 => Some(rng.random_range(1..=15)),
            _ => Some(total + 10),
        };
        let batch_size = *[1usize, 3, 7, 16, 64].get(rng.random_range(0..5)).unwrap();
        let window_bytes = *[128usize, 512, 4096].get(rng.random_range(0..3)).unwrap();

        let case = DifferentialCase {
            label: format!("random_{iter}"),
            phys_cols,
            vcols: vcols.clone(),
            rows_spec,
            filters,
            offset,
            limit,
            batch_size,
            window_bytes,
        };
        verify_case_across_matrix(&fixture, &pf, &case, false);
    }
}

// ============================================================================
// 2. End-to-end Iceberg V3 realistic workflow + with_schema_hint
// ============================================================================

#[test]
fn iceberg_v3_end_to_end_workflow_and_schema_hint() {
    const PAGE_ROWS: usize = 32;
    const RG_SIZES: [usize; 4] = [128, 128, 128, 128]; // 4 pages/RG, 512 rows total
    const FIRST_ROW_ID: i64 = 1_000_000;
    const THRESHOLD: i64 = FIRST_ROW_ID + 200; // cuts cleanly inside RG 1

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("_row_id", DataType::Int64, true),
        Field::new("payload", DataType::Utf8, false),
    ]));

    let props = WriterProperties::builder()
        .set_compression(parquet::basic::Compression::UNCOMPRESSED)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(PAGE_ROWS)
        .set_write_batch_size(PAGE_ROWS)
        .set_dictionary_enabled(false)
        .build();

    let mut raw_buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut raw_buf, Arc::clone(&schema), Some(props)).unwrap();

    #[derive(Clone)]
    struct IcebergRow {
        id: i64,
        phys_row_id: Option<i64>,
        payload: String,
        file_row: i64,
    }

    let mut all_rows = Vec::new();
    let mut file_row = 0i64;
    for (rg_idx, &count) in RG_SIZES.iter().enumerate() {
        let mut ids = Vec::with_capacity(count);
        let mut row_ids = Vec::with_capacity(count);
        let mut payloads = Vec::with_capacity(count);

        for local in 0..count {
            let page_in_rg = local / PAGE_ROWS;
            // Craft `_row_id` so:
            // - RG 1 pages 0 & 1 (`file_row` 128..192) have NULL `_row_id` (synth < threshold)
            //   except one materialized high `_row_id` on page 0 row 5 (`>= threshold`), while
            //   page 1 has ALL rows below threshold -> payload page 1 MUST be skipped!
            // - RG 2 page 0 has materialized low `_row_id` (`< threshold`) on every row even
            //   though synth >= threshold -> payload page 0 of RG 2 MUST be skipped!
            // - RG 2 pages 1..3 have NULL `_row_id` (falling back to synth >= threshold).
            let phys_row_id = match (rg_idx, page_in_rg, local % PAGE_ROWS) {
                (1, 0, 5) => Some(THRESHOLD + 999),
                (1, 0 | 1, _) => None,
                (1, 2, r) if r % 4 == 0 => Some(FIRST_ROW_ID + 10), // below threshold
                (2, 0, _) => Some(FIRST_ROW_ID + 5),                // whole page below threshold
                (2, 2, r) if r % 2 == 0 => Some(THRESHOLD + 500 + r as i64),
                _ => None,
            };
            let id = file_row * 100 + rg_idx as i64;
            let payload = format!(
                "iceberg-rg{rg_idx}-p{page_in_rg}-r{local:03}-{}",
                "P".repeat(256)
            );
            ids.push(id);
            row_ids.push(phys_row_id);
            payloads.push(payload.clone());
            all_rows.push(IcebergRow {
                id,
                phys_row_id,
                payload,
                file_row,
            });
            file_row += 1;
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(row_ids)),
                Arc::new(StringArray::from(payloads)),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    let file_bytes = Bytes::from(raw_buf);

    // 1. Open under FooterMode::Lazy and split the file via row_groups_in_byte_range.
    let lazy_pf = ParquetFile::open(
        &file_bytes,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    let file_len = file_bytes.len() as u64;
    let split_1 = file_len / 3;
    let split_2 = (2 * file_len) / 3;
    let mut assigned = Vec::new();
    for split in [0..split_1, split_1..split_2, split_2..file_len] {
        let rgs = lazy_pf.footer().row_groups_in_byte_range(split).unwrap();
        // Fast path must decode ZERO column chunks in FooterMode::Lazy.
        assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));
        assigned.extend(rgs);
    }
    assigned.sort_unstable();
    assert_eq!(assigned, vec![0, 1, 2, 3]);

    // Inspect RowGroup::total_compressed_size() & RowGroup::row_index_offset() with 0 chunk decodes.
    let expected_offsets = [0i64, 128, 256, 384];
    for (rg_idx, &expected_offset) in expected_offsets.iter().enumerate() {
        let rg = lazy_pf.row_group(rg_idx).unwrap();
        assert!(
            rg.total_compressed_size()
                .expect("total_compressed_size present")
                > 0
        );
        assert_eq!(rg.row_index_offset().unwrap(), expected_offset);
    }
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    // 2. Sparse Puffin Deletion Vector via Rows::exclude_indices deleting all of RG 0
    //    (rows 0..128) plus sparse rows in RG 1, RG 2, and all of RG 3 (384..512).
    let mut dv_deleted: Vec<u64> = (0u64..128).collect();
    dv_deleted.extend([133, 200, 201, 260, 300, 350]);
    dv_deleted.extend(384u64..512);
    let dv_set: std::collections::HashSet<u64> = dv_deleted.iter().copied().collect();

    let coalesce_filter = || ScanFilter::Batch {
        columns: Columns::names(["_row_id", "_row_id_synth"]),
        filter: Arc::new(|batch: &RecordBatch| {
            assert_eq!(batch.num_columns(), 2);
            assert_eq!(batch.schema().field(0).name(), "_row_id");
            assert_eq!(batch.schema().field(1).name(), "_row_id_synth");
            let phys = batch
                .column(0)
                .as_primitive::<arrow_array::types::Int64Type>();
            let synth = batch
                .column(1)
                .as_primitive::<arrow_array::types::Int64Type>();
            let mask: Vec<bool> = (0..batch.num_rows())
                .map(|i| {
                    let eff = if phys.is_valid(i) {
                        phys.value(i)
                    } else {
                        synth.value(i)
                    };
                    eff >= THRESHOLD
                })
                .collect();
            Ok(BooleanArray::from(mask))
        }),
    };

    let make_iceberg_opts = || {
        ScanOptions::new()
            .with_columns(Columns::names(["id", "_row_id", "payload"]))
            .with_virtual_columns(vec![VirtualColumn::row_number_with_offset(
                "_row_id_synth",
                FIRST_ROW_ID,
            )])
            .with_rows(Rows::exclude_indices(dv_deleted.clone()))
            .with_filter(coalesce_filter())
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_io_hints(IoHints::REMOTE.with_coalesce_gap(0))
            .with_prefetch_bytes(0)
            .with_batch_size(PAGE_ROWS)
    };

    // Inspect planned_row_range() BEFORE reading: bounds surviving 0-based file
    // rows `[128, 384)` (unaffected by FIRST_ROW_ID) and decodes 0 chunks!
    let mut lazy_scan = lazy_pf.scan(make_iceberg_opts()).unwrap();
    assert_eq!(lazy_scan.planned_row_range().unwrap(), Some(128..384));
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    // Execute with RecordingSource and verify skipped payload pages!
    let hints = IoHints::REMOTE.with_coalesce_gap(0);
    let source = RecordingSource::new(file_bytes.clone(), hints);
    let (pull_batches, _) = drive_pull_scan(&mut lazy_scan, &source);

    // Verify exact surviving rows from brute-force COALESCE logic.
    let expected: Vec<(i64, Option<i64>, String, i64)> = all_rows
        .iter()
        .filter(|r| !dv_set.contains(&(r.file_row as u64)))
        .filter(|r| r.phys_row_id.unwrap_or(FIRST_ROW_ID + r.file_row) >= THRESHOLD)
        .map(|r| {
            (
                r.id,
                r.phys_row_id,
                r.payload.clone(),
                FIRST_ROW_ID + r.file_row,
            )
        })
        .collect();
    assert!(!expected.is_empty());

    let extract_iceberg = |batches: &[RecordBatch]| -> Vec<(i64, Option<i64>, String, i64)> {
        let mut out = Vec::new();
        for b in batches {
            let ids = b.column(0).as_primitive::<arrow_array::types::Int64Type>();
            let phys = b.column(1).as_primitive::<arrow_array::types::Int64Type>();
            let payloads = b.column(2).as_string::<i32>();
            let synths = b.column(3).as_primitive::<arrow_array::types::Int64Type>();
            for i in 0..b.num_rows() {
                out.push((
                    ids.value(i),
                    phys.is_valid(i).then(|| phys.value(i)),
                    payloads.value(i).to_owned(),
                    synths.value(i),
                ));
            }
        }
        out
    };
    assert_eq!(extract_iceberg(&pull_batches), expected);

    // Check payload skipping on dropped windows:
    // - RG 1 page 0 had ONLY row 5 (file_row 133) >= threshold, and row 133 was deleted
    //   by the DV! So RG 1 pages 0 AND 1 have ZERO surviving rows -> 0 bytes read from
    //   their `payload` pages!
    // - RG 2 page 0 has materialized `_row_id` below threshold on every row -> 0 bytes read
    //   from its `payload` page!
    let indexed_pf = ParquetFile::open(
        &file_bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let pi = indexed_pf.page_index().unwrap();
    let payload_leaf = indexed_pf.leaf_mapping().leaf_for_name("payload").unwrap();
    let check_page_unfetched = |rg: usize, page_ord: usize| {
        let oi = pi.offset_index(rg, payload_leaf).unwrap();
        let loc = &oi.page_locations()[page_ord];
        let start = loc.offset() as u64;
        let end = start + loc.compressed_page_size() as u64;
        assert_eq!(
            source.bytes_overlapping(start..end),
            0,
            "dropped window payload page (rg={rg}, page={page_ord}) should not be fetched"
        );
    };
    check_page_unfetched(1, 0);
    check_page_unfetched(1, 1);
    check_page_unfetched(2, 0);
    assert!(lazy_scan.metrics().pages_skipped >= 3);

    // Sync ParquetReader + AsyncParquetReader parity on the exact same Iceberg V3 scan.
    let sync_batches: Vec<RecordBatch> = lazy_pf
        .scan(make_iceberg_opts())
        .unwrap()
        .into_reader(file_bytes.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(extract_iceberg(&sync_batches), expected);

    let async_batches = read_async_all(
        YieldingAsyncSource::new(file_bytes.clone(), hints, 1),
        &lazy_pf,
        make_iceberg_opts(),
    );
    assert_eq!(extract_iceberg(&async_batches), expected);

    // 3. Per-RG GroupRows::exclude_* including sliced exclude_mask with non-zero bit offset.
    let rg1_del_bits: Vec<bool> = (0..RG_SIZES[1]).map(|i| i % 5 == 0).collect();
    let per_rg_rows = Rows::builder()
        .row_group(
            1,
            GroupRows::exclude_mask(make_sliced_bool_buf(&rg1_del_bits, 11)),
        )
        .row_group(2, GroupRows::exclude_ranges([0..32, 100..128]))
        .row_group(3, GroupRows::exclude_indices([0, 1, 2, 127]))
        .build();
    let per_rg_opts = ScanOptions::new()
        .with_columns(Columns::names(["id", "_row_id", "payload"]))
        .with_virtual_columns(vec![VirtualColumn::row_number_with_offset(
            "_row_id_synth",
            FIRST_ROW_ID,
        )])
        .with_rows(per_rg_rows)
        .with_filter(coalesce_filter())
        .with_fetch_policy(FetchPolicy::FilterFirst)
        .with_io_hints(hints)
        .with_batch_size(PAGE_ROWS);

    let per_rg_expected: Vec<(i64, Option<i64>, String, i64)> = all_rows
        .iter()
        .filter(|r| {
            let rg = (r.file_row / 128) as usize;
            let local = (r.file_row % 128) as usize;
            let kept_by_rows = match rg {
                1 => !rg1_del_bits[local],
                2 => (32..100).contains(&local),
                3 => ![0, 1, 2, 127].contains(&local),
                _ => false,
            };
            kept_by_rows && r.phys_row_id.unwrap_or(FIRST_ROW_ID + r.file_row) >= THRESHOLD
        })
        .map(|r| {
            (
                r.id,
                r.phys_row_id,
                r.payload.clone(),
                FIRST_ROW_ID + r.file_row,
            )
        })
        .collect();
    let per_rg_batches: Vec<RecordBatch> = lazy_pf
        .scan(per_rg_opts)
        .unwrap()
        .into_reader(file_bytes)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(extract_iceberg(&per_rg_batches), per_rg_expected);

    // 4. ParquetFile::with_schema_hint on a file lacking Thrift field_ids and
    //    embedded ARROW:schema alongside virtual columns.
    let no_ids_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let mut no_ids_buf = Vec::new();
    let mut no_ids_writer = ArrowWriter::try_new_with_options(
        &mut no_ids_buf,
        Arc::clone(&no_ids_schema),
        ArrowWriterOptions::new().with_skip_arrow_metadata(true),
    )
    .unwrap();
    let no_ids_batch = RecordBatch::try_new(
        Arc::clone(&no_ids_schema),
        vec![
            Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50])),
            Arc::new(StringArray::from(vec![
                Some("a"),
                None,
                Some("c"),
                Some("d"),
                Some("e"),
            ])),
        ],
    )
    .unwrap();
    no_ids_writer.write(&no_ids_batch).unwrap();
    no_ids_writer.close().unwrap();
    let no_ids_bytes = Bytes::from(no_ids_buf);

    let raw_pf = ParquetFile::open(
        &no_ids_bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    assert!(raw_pf.arrow_schema().field(0).metadata().is_empty());
    assert!(
        raw_pf
            .parquet_schema()
            .column(0)
            .primitive()
            .field_id()
            .is_none()
    );
    assert_eq!(raw_pf.footer().decoded_chunk_count(), Some(0));

    let hint = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
                "PARQUET:field_id".to_owned(),
                "101".to_owned(),
            )])),
            Field::new("name", DataType::Utf8View, true).with_metadata(HashMap::from([
                ("PARQUET:field_id".to_owned(), "102".to_owned()),
                ("iceberg.doc".to_owned(), "customer_name".to_owned()),
            ])),
        ],
        HashMap::from([("iceberg.table".to_owned(), "orders_v3".to_owned())]),
    ));
    let hinted_pf = raw_pf.with_schema_hint(hint).unwrap();
    assert_eq!(hinted_pf.footer().decoded_chunk_count(), Some(0));

    let hinted_batches: Vec<RecordBatch> = hinted_pf
        .scan(
            ScanOptions::new()
                .with_virtual_columns(vec![
                    VirtualColumn::row_number_with_offset("_row_id_synth", 500),
                    VirtualColumn::row_group_index("_rg"),
                ])
                .with_rows(Rows::exclude_indices([1]))
                .with_filter(col("_row_id_synth").ge(502i64)),
        )
        .unwrap()
        .into_reader(no_ids_bytes)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(hinted_batches.len(), 1);
    let out_schema = hinted_batches[0].schema();
    assert_eq!(
        out_schema
            .metadata()
            .get("iceberg.table")
            .map(String::as_str),
        Some("orders_v3")
    );
    assert_eq!(
        out_schema
            .field(0)
            .metadata()
            .get("PARQUET:field_id")
            .map(String::as_str),
        Some("101")
    );
    assert_eq!(out_schema.field(1).data_type(), &DataType::Utf8View);
    assert_eq!(
        out_schema
            .field(1)
            .metadata()
            .get("PARQUET:field_id")
            .map(String::as_str),
        Some("102")
    );
    assert_eq!(out_schema.field(2).name(), "_row_id_synth");
    assert_eq!(out_schema.field(3).name(), "_rg");

    let ids = hinted_batches[0]
        .column(0)
        .as_primitive::<arrow_array::types::Int64Type>();
    let names = hinted_batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let synths = hinted_batches[0]
        .column(2)
        .as_primitive::<arrow_array::types::Int64Type>();
    let rgs = hinted_batches[0]
        .column(3)
        .as_primitive::<arrow_array::types::Int64Type>();
    assert_eq!(ids.values(), &[30, 40, 50]);
    assert_eq!(
        (0..names.len()).map(|i| names.value(i)).collect::<Vec<_>>(),
        vec!["c", "d", "e"]
    );
    assert_eq!(synths.values(), &[502, 503, 504]);
    assert_eq!(rgs.values(), &[0, 0, 0]);
}

// ============================================================================
// 3. End-to-end arrow-rs parquet.virtual.* & DataFusion-style interop
// ============================================================================

#[test]
fn arrow_rs_virtual_extension_types_and_datafusion_interop() {
    let fixture = build_differential_fixture();
    let pf = ParquetFile::open(&fixture.bytes, OpenOptions::default()).unwrap();

    // Build virtual fields using BOTH par1_arrow::reader::{RowNumber, RowGroupIndex}
    // AND parquet::arrow::{RowNumber, RowGroupIndex}, with nullable=true and
    // PARQUET:field_id metadata.
    let par1_rn: FieldRef = Arc::new(
        Field::new("_pos_par1", DataType::Int64, true)
            .with_metadata(HashMap::from([(
                "PARQUET:field_id".to_owned(),
                "2147483540".to_owned(),
            )]))
            .with_extension_type(RowNumber),
    );
    let par1_rg: FieldRef = Arc::new(
        Field::new("_rg_par1", DataType::Int64, true)
            .with_metadata(HashMap::from([(
                "PARQUET:field_id".to_owned(),
                "2147483541".to_owned(),
            )]))
            .with_extension_type(RowGroupIndex),
    );
    let arrow_rs_rn: FieldRef = Arc::new(
        Field::new("_pos_arrow_rs", DataType::Int64, true)
            .with_metadata(HashMap::from([(
                "PARQUET:field_id".to_owned(),
                "2147483542".to_owned(),
            )]))
            .with_extension_type(arrow_rs::RowNumber),
    );
    let arrow_rs_rg: FieldRef = Arc::new(
        Field::new("_rg_arrow_rs", DataType::Int64, true)
            .with_metadata(HashMap::from([(
                "PARQUET:field_id".to_owned(),
                "2147483543".to_owned(),
            )]))
            .with_extension_type(arrow_rs::RowGroupIndex),
    );

    // Simulate DataFusion's projected table schema mixing physical + virtual fields.
    let requested_fields: Vec<FieldRef> = vec![
        Arc::new(Field::new("id", DataType::Int64, false)),
        Arc::clone(&par1_rn),
        Arc::clone(&arrow_rs_rn),
        Arc::new(Field::new("dict_tag", DataType::Utf8, true)),
        Arc::clone(&par1_rg),
        Arc::clone(&arrow_rs_rg),
    ];

    let mut phys_names = Vec::new();
    let mut vcols = Vec::new();
    for field in &requested_fields {
        assert_eq!(
            is_virtual_column(field.as_ref()),
            arrow_rs::is_virtual_column(field.as_ref())
        );
        if is_virtual_column(field.as_ref()) {
            vcols.push(VirtualColumn::try_from(field).unwrap());
        } else {
            phys_names.push(field.name().clone());
        }
    }
    assert_eq!(phys_names, vec!["id", "dict_tag"]);
    assert_eq!(vcols.len(), 4);

    let make_opts = || {
        ScanOptions::new()
            .with_columns(Columns::names(phys_names.clone()))
            .with_virtual_columns(vcols.clone())
            .with_filter(col("_pos_arrow_rs").between(20i64, 70i64))
            .with_filter(col("_rg_par1").is_in([0i64, 2i64]))
            .with_filter(ScanFilter::Batch {
                columns: Columns::names(["id", "_pos_par1"]),
                filter: Arc::new(|batch: &RecordBatch| {
                    // Extension metadata flows into BatchFilter schemas too.
                    assert_eq!(
                        batch
                            .schema()
                            .field(1)
                            .try_extension_type::<RowNumber>()
                            .unwrap(),
                        RowNumber
                    );
                    assert_eq!(
                        batch
                            .schema()
                            .field(1)
                            .try_extension_type::<arrow_rs::RowNumber>()
                            .unwrap(),
                        arrow_rs::RowNumber
                    );
                    let rns = batch
                        .column(1)
                        .as_primitive::<arrow_array::types::Int64Type>();
                    Ok(BooleanArray::from(
                        rns.values().iter().map(|&v| v % 2 == 0).collect::<Vec<_>>(),
                    ))
                }),
            })
            .with_batch_size(7)
    };

    let sync_batches: Vec<RecordBatch> = pf
        .scan(make_opts())
        .unwrap()
        .into_reader(fixture.bytes.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    let mut pull_scan = pf.scan(make_opts()).unwrap();
    let (pull_batches, _) = drive_pull_scan(&mut pull_scan, &fixture.bytes);
    let async_batches = read_async_all(
        YieldingAsyncSource::new(fixture.bytes.clone(), IoHints::REMOTE, 1),
        &pf,
        make_opts(),
    );

    let expected_rows: Vec<(i64, i64, i64)> = fixture
        .rows
        .iter()
        .filter(|r| {
            (20..=70).contains(&r.file_row)
                && (r.rg_idx == 0 || r.rg_idx == 2)
                && r.file_row % 2 == 0
        })
        .map(|r| (r.id, r.file_row, r.rg_idx as i64))
        .collect();
    assert!(!expected_rows.is_empty());

    for (label, batches) in [
        ("sync", &sync_batches),
        ("pull", &pull_batches),
        ("async", &async_batches),
    ] {
        assert!(!batches.is_empty(), "{label} must emit batches");
        let schema = batches[0].schema();
        assert_eq!(schema.fields().len(), 6);
        let expected_vfields = [
            (2usize, "_pos_par1", RowNumber::NAME, "2147483540", true),
            (3, "_pos_arrow_rs", RowNumber::NAME, "2147483542", true),
            (4, "_rg_par1", RowGroupIndex::NAME, "2147483541", false),
            (5, "_rg_arrow_rs", RowGroupIndex::NAME, "2147483543", false),
        ];
        for (idx, name, ext_name, field_id, is_rn) in expected_vfields {
            let f = schema.field(idx);
            assert_eq!(f.name(), name, "{label}");
            assert_eq!(f.data_type(), &DataType::Int64, "{label}");
            assert!(f.is_nullable(), "{label} must preserve nullable=true");
            assert_eq!(
                f.metadata()
                    .get(EXTENSION_TYPE_NAME_KEY)
                    .map(String::as_str),
                Some(ext_name),
                "{label}"
            );
            assert_eq!(
                f.metadata()
                    .get(EXTENSION_TYPE_METADATA_KEY)
                    .map(String::as_str),
                Some(""),
                "{label}"
            );
            assert_eq!(
                f.metadata().get("PARQUET:field_id").map(String::as_str),
                Some(field_id),
                "{label}"
            );
            assert!(is_virtual_column(f));
            assert!(arrow_rs::is_virtual_column(f));
            if is_rn {
                assert_eq!(f.try_extension_type::<RowNumber>().unwrap(), RowNumber);
                assert_eq!(
                    f.try_extension_type::<arrow_rs::RowNumber>().unwrap(),
                    arrow_rs::RowNumber
                );
            } else {
                assert_eq!(
                    f.try_extension_type::<RowGroupIndex>().unwrap(),
                    RowGroupIndex
                );
                assert_eq!(
                    f.try_extension_type::<arrow_rs::RowGroupIndex>().unwrap(),
                    arrow_rs::RowGroupIndex
                );
            }
        }

        let got: Vec<(i64, i64, i64)> = batches
            .iter()
            .flat_map(|b| {
                let ids = b.column(0).as_primitive::<arrow_array::types::Int64Type>();
                let rn1 = b.column(2).as_primitive::<arrow_array::types::Int64Type>();
                let rn2 = b.column(3).as_primitive::<arrow_array::types::Int64Type>();
                let rg1 = b.column(4).as_primitive::<arrow_array::types::Int64Type>();
                let rg2 = b.column(5).as_primitive::<arrow_array::types::Int64Type>();
                assert_eq!(rn1.values(), rn2.values());
                assert_eq!(rg1.values(), rg2.values());
                (0..b.num_rows())
                    .map(|i| (ids.value(i), rn1.value(i), rg1.value(i)))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(got, expected_rows, "{label}");
    }

    // Invalid FieldRefs MUST fail VirtualColumn::try_from with InvalidInput.
    let invalid_fields: Vec<(&str, FieldRef)> = vec![
        (
            "wrong_type_int32_rn",
            Arc::new(
                Field::new("rn", DataType::Int32, false).with_metadata(HashMap::from([
                    (
                        EXTENSION_TYPE_NAME_KEY.to_owned(),
                        RowNumber::NAME.to_owned(),
                    ),
                    (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
                ])),
            ),
        ),
        (
            "wrong_type_int32_rg",
            Arc::new(
                Field::new("rg", DataType::Int32, true).with_metadata(HashMap::from([
                    (
                        EXTENSION_TYPE_NAME_KEY.to_owned(),
                        RowGroupIndex::NAME.to_owned(),
                    ),
                    (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
                ])),
            ),
        ),
        (
            "wrong_type_uint64",
            Arc::new(
                Field::new("rn", DataType::UInt64, false).with_metadata(HashMap::from([
                    (
                        EXTENSION_TYPE_NAME_KEY.to_owned(),
                        RowNumber::NAME.to_owned(),
                    ),
                    (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
                ])),
            ),
        ),
        (
            "missing_extension_name",
            Arc::new(Field::new("rn", DataType::Int64, false)),
        ),
        (
            "missing_extension_metadata_rn",
            Arc::new(
                Field::new("rn", DataType::Int64, false).with_metadata(HashMap::from([(
                    EXTENSION_TYPE_NAME_KEY.to_owned(),
                    RowNumber::NAME.to_owned(),
                )])),
            ),
        ),
        (
            "missing_extension_metadata_rg",
            Arc::new(
                Field::new("rg", DataType::Int64, true).with_metadata(HashMap::from([(
                    EXTENSION_TYPE_NAME_KEY.to_owned(),
                    RowGroupIndex::NAME.to_owned(),
                )])),
            ),
        ),
        (
            "non_empty_extension_metadata_rn",
            Arc::new(
                Field::new("rn", DataType::Int64, false).with_metadata(HashMap::from([
                    (
                        EXTENSION_TYPE_NAME_KEY.to_owned(),
                        RowNumber::NAME.to_owned(),
                    ),
                    (EXTENSION_TYPE_METADATA_KEY.to_owned(), "{}".to_owned()),
                ])),
            ),
        ),
        (
            "non_empty_extension_metadata_rg",
            Arc::new(
                Field::new("rg", DataType::Int64, false).with_metadata(HashMap::from([
                    (
                        EXTENSION_TYPE_NAME_KEY.to_owned(),
                        RowGroupIndex::NAME.to_owned(),
                    ),
                    (EXTENSION_TYPE_METADATA_KEY.to_owned(), " ".to_owned()),
                ])),
            ),
        ),
        (
            "unknown_virtual_extension_name",
            Arc::new(
                Field::new("f", DataType::Int64, false).with_metadata(HashMap::from([
                    (
                        EXTENSION_TYPE_NAME_KEY.to_owned(),
                        "parquet.virtual.file_name".to_owned(),
                    ),
                    (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
                ])),
            ),
        ),
        (
            "wrong_case_extension_name",
            Arc::new(
                Field::new("rn", DataType::Int64, false).with_metadata(HashMap::from([
                    (
                        EXTENSION_TYPE_NAME_KEY.to_owned(),
                        "parquet.virtual.RowNumber".to_owned(),
                    ),
                    (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
                ])),
            ),
        ),
    ];
    for (name, field_ref) in invalid_fields {
        let err = VirtualColumn::try_from(&field_ref).unwrap_err();
        assert_invalid_input(&err, name);
    }
}

// ============================================================================
// 4. DuckDB-style 2-pass Late Materialization with ScanFilter::Dynamic on row_number
// ============================================================================

struct MutableDynamicPred {
    generation: AtomicU64,
    pred: Mutex<Option<ValuePredicate>>,
}

impl MutableDynamicPred {
    fn new(initial: Option<ValuePredicate>) -> Arc<Self> {
        Arc::new(Self {
            generation: AtomicU64::new(0),
            pred: Mutex::new(initial),
        })
    }

    fn tighten(&self, pred: ValuePredicate) {
        let mut slot = self.pred.lock().unwrap();
        *slot = Some(pred);
        self.generation.fetch_add(1, Ordering::Release);
    }
}

impl DynamicPredicateSource for MutableDynamicPred {
    fn snapshot(&self) -> par1_arrow::reader::PredicateSnapshot {
        let pred = self.pred.lock().unwrap();
        par1_arrow::reader::PredicateSnapshot::new(
            self.generation.load(Ordering::Acquire),
            pred.clone(),
        )
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
}

#[test]
fn duckdb_two_pass_late_materialization_dynamic_row_number() {
    const PAGE_ROWS: usize = 64;
    const RG_ROWS: usize = 4 * PAGE_ROWS; // 256 rows/RG, 4 pages/RG
    const NUM_RGS: usize = 6; // 1536 rows total

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("blob_a", DataType::Utf8, false),
        Field::new("blob_b", DataType::Utf8, false),
    ]));
    let props = WriterProperties::builder()
        .set_compression(parquet::basic::Compression::UNCOMPRESSED)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(PAGE_ROWS)
        .set_write_batch_size(PAGE_ROWS)
        .set_dictionary_enabled(false)
        .build();

    let mut raw_buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut raw_buf, Arc::clone(&schema), Some(props)).unwrap();
    let mut all_rows: Vec<(i64, String, String, i64)> = Vec::new();
    let mut rn = 0i64;
    for rg in 0..NUM_RGS {
        let mut ks = Vec::with_capacity(RG_ROWS);
        let mut a_vals = Vec::with_capacity(RG_ROWS);
        let mut b_vals = Vec::with_capacity(RG_ROWS);
        for local in 0..RG_ROWS {
            // Selective keys scattered across RGs 1, 2, 3, 4.
            let is_winner =
                (1..=4).contains(&rg) && (local % PAGE_ROWS == 3 || local % PAGE_ROWS == 17);
            let k = if is_winner { 777 } else { (rn % 50) + 1 };
            let a = format!("A-{rg}-{local:03}-{}", "a".repeat(256));
            let b = format!("B-{rg}-{local:03}-{}", "b".repeat(256));
            ks.push(k);
            a_vals.push(a.clone());
            b_vals.push(b.clone());
            all_rows.push((k, a, b, rn));
            rn += 1;
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ks)),
                Arc::new(StringArray::from(a_vals)),
                Arc::new(StringArray::from(b_vals)),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    let file_bytes = Bytes::from(raw_buf);

    let indexed_pf = ParquetFile::open(
        &file_bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let hints = IoHints::REMOTE.with_coalesce_gap(0);

    // ---- Pass 1: filtered scan selecting Columns::None + row_number("rn") ----
    let pass1_src = RecordingSource::new(file_bytes.clone(), hints);
    let pass1_batches: Vec<RecordBatch> = indexed_pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vec![VirtualColumn::row_number("rn")])
                .with_filter(col("k").eq(777i64))
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_io_hints(hints)
                .with_prefetch_bytes(0),
        )
        .unwrap()
        .into_reader(&pass1_src)
        .collect::<Result<_, _>>()
        .unwrap();

    // Verify 0 physical output I/O on wide payload columns `blob_a` and `blob_b`.
    for rg in 0..NUM_RGS {
        for col_name in ["blob_a", "blob_b"] {
            let chunk = indexed_pf.row_group(rg).unwrap().column(col_name).unwrap();
            let start = chunk.data_page_offset() as u64;
            let end = start + chunk.total_compressed_size() as u64;
            assert_eq!(
                pass1_src.bytes_overlapping(start..end),
                0,
                "Pass 1 must not read output column {col_name} in RG {rg}"
            );
        }
    }

    let winning_rns: Vec<i64> = pass1_batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_primitive::<arrow_array::types::Int64Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    let expected_pass1: Vec<i64> = all_rows
        .iter()
        .filter(|(k, _, _, _)| *k == 777)
        .map(|(_, _, _, r)| *r)
        .collect();
    assert_eq!(winning_rns, expected_pass1);

    // ---- Pass 2: wide-payload scan with ScanFilter::Dynamic on row_number() ----
    // Open a fresh FooterMode::Lazy handle so we can assert exact decoded_chunk_count.
    let lazy_pf = ParquetFile::open(
        &file_bytes,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    // Initial dynamic predicate accepts all Pass-1 winners (RGs 1..=4, excluding RG 0 & RG 5).
    let dyn_pred = MutableDynamicPred::new(Some(ValuePredicate::In(
        winning_rns
            .iter()
            .copied()
            .map(ScalarValue::Int64)
            .collect(),
    )));

    let pass2_src = RecordingSource::new(file_bytes.clone(), hints);
    let mut scan = lazy_pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["k", "blob_a", "blob_b"]))
                .with_virtual_columns(vec![VirtualColumn::row_number("rn")])
                .with_filter(ScanFilter::dynamic(
                    row_number(),
                    Arc::clone(&dyn_pred) as Arc<dyn DynamicPredicateSource>,
                ))
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_io_hints(hints)
                .with_prefetch_bytes(0)
                .with_batch_size(PAGE_ROWS),
        )
        .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    // Step 1: RG 0 must be pruned immediately with DynamicFilterPruned and 0 decoded chunks.
    let first_poll = scan.poll_batch().unwrap();
    assert!(
        matches!(
            first_poll,
            ScanPoll::RowGroupSkipped {
                row_group: 0,
                reason: SkipReason::DynamicFilterPruned
            }
        ),
        "expected RG 0 DynamicFilterPruned, got {first_poll:?}"
    );
    assert_eq!(
        lazy_pf.footer().decoded_chunk_count(),
        Some(0),
        "pruning RG 0 by dynamic row_number must decode 0 lazy chunks"
    );

    // Step 2: drive RG 1 until we receive its first batch (from page 0, rows 256..320),
    // then tighten mid-RG so:
    // - RG 1 pages 2 & 3 (rows 384..512) are dropped!
    // - RG 2 (rows 512..768) is completely pruned!
    // - RG 3 keeps ONLY page 1 winners (rows 832..896: specifically 835 and 849)!
    // - RG 4 and RG 5 are completely pruned!
    let mut tightened = false;
    let mut chunks_after_rg1: Option<usize> = None;
    let mut chunks_after_rg3: Option<usize> = None;
    let mut skips = vec![(0usize, SkipReason::DynamicFilterPruned)];
    let mut out_batches = Vec::new();
    let mut reqs = Vec::new();

    // Tightened winner subset (monotonic subset of `winning_rns`!):
    // - RG 1 page 0 winners (259, 273) + page 1 winner (323), dropping page 2 & 3!
    // - RG 3 page 1 winners (835, 849), dropping RG 2, RG 3 pages 0/2/3, RG 4, RG 5!
    let tightened_winners: Vec<i64> = vec![259, 273, 323, 835, 849];
    for &w in &tightened_winners {
        assert!(winning_rns.contains(&w), "tightened set must be a subset");
    }

    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                let rns = b
                    .column(3)
                    .as_primitive::<arrow_array::types::Int64Type>()
                    .values()
                    .to_vec();
                out_batches.push(b);
                if !tightened {
                    // First batch from RG 1 page 0 (`259, 273`): tighten mid-RG now!
                    assert_eq!(rns, vec![259, 273]);
                    dyn_pred.tighten(ValuePredicate::In(
                        tightened_winners
                            .iter()
                            .copied()
                            .map(ScalarValue::Int64)
                            .collect(),
                    ));
                    tightened = true;
                }
            }
            ScanPoll::RowGroupSkipped { row_group, reason } => {
                skips.push((row_group, reason));
                if row_group == 2 {
                    let count = lazy_pf.footer().decoded_chunk_count().unwrap();
                    assert_eq!(
                        chunks_after_rg1,
                        Some(count),
                        "RG 2 DynamicFilterPruned must decode 0 additional chunks"
                    );
                }
                if row_group == 4 || row_group == 5 {
                    let count = lazy_pf.footer().decoded_chunk_count().unwrap();
                    assert_eq!(
                        chunks_after_rg3,
                        Some(count),
                        "RG {row_group} DynamicFilterPruned must decode 0 additional chunks"
                    );
                }
            }
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    if req.row_group == Some(1) {
                        chunks_after_rg1 = lazy_pf.footer().decoded_chunk_count();
                    }
                    if req.row_group == Some(3) {
                        chunks_after_rg3 = lazy_pf.footer().decoded_chunk_count();
                    }
                    let data = pass2_src.read_at(req.range).unwrap();
                    scan.complete(req.id, data).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert!(tightened);
    assert_eq!(
        skips,
        vec![
            (0, SkipReason::DynamicFilterPruned),
            (2, SkipReason::DynamicFilterPruned),
            (4, SkipReason::DynamicFilterPruned),
            (5, SkipReason::DynamicFilterPruned),
        ]
    );

    // Verify exact surviving rows match `tightened_winners`.
    let got_rns: Vec<i64> = out_batches
        .iter()
        .flat_map(|b| {
            let ks = b.column(0).as_primitive::<arrow_array::types::Int64Type>();
            let a_col = b.column(1).as_string::<i32>();
            let b_col = b.column(2).as_string::<i32>();
            let rns = b.column(3).as_primitive::<arrow_array::types::Int64Type>();
            (0..b.num_rows())
                .map(|i| {
                    let r = rns.value(i);
                    let row_ref = &all_rows[r as usize];
                    assert_eq!(ks.value(i), row_ref.0);
                    assert_eq!(a_col.value(i), row_ref.1);
                    assert_eq!(b_col.value(i), row_ref.2);
                    r
                })
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(got_rns, tightened_winners);

    // Verify FilterFirst skipped wide payload pages for dropped windows mid-RG
    // (RG 1 pages 2 & 3, RG 3 pages 0, 2, 3)!
    let pi = indexed_pf.page_index().unwrap();
    for leaf_name in ["blob_a", "blob_b"] {
        let leaf = indexed_pf.leaf_mapping().leaf_for_name(leaf_name).unwrap();
        for (rg, dropped_pages) in [(1usize, &[2usize, 3][..]), (3, &[0, 2, 3])] {
            let oi = pi.offset_index(rg, leaf).unwrap();
            for &page_ord in dropped_pages {
                let loc = &oi.page_locations()[page_ord];
                let start = loc.offset() as u64;
                let end = start + loc.compressed_page_size() as u64;
                assert_eq!(
                    pass2_src.bytes_overlapping(start..end),
                    0,
                    "dropped window page (col={leaf_name}, rg={rg}, page={page_ord}) must not be read"
                );
            }
        }
    }

    // Companion check: Dynamic filter on shifted registered virtual column
    // across sync ParquetReader and AsyncParquetReader.
    let shifted_dyn = MutableDynamicPred::new(Some(ValuePredicate::In(
        tightened_winners
            .iter()
            .map(|&r| ScalarValue::Int64(r + 10_000))
            .collect(),
    )));
    let make_shifted_opts = || {
        ScanOptions::new()
            .with_columns(Columns::names(["k"]))
            .with_virtual_columns(vec![VirtualColumn::row_number_with_offset("rn_s", 10_000)])
            .with_filter(ScanFilter::dynamic(
                col("rn_s"),
                Arc::clone(&shifted_dyn) as Arc<dyn DynamicPredicateSource>,
            ))
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_io_hints(hints)
    };
    let sync_shifted: Vec<i64> = lazy_pf
        .scan(make_shifted_opts())
        .unwrap()
        .into_reader(file_bytes.clone())
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
        .iter()
        .flat_map(|b| {
            b.column(1)
                .as_primitive::<arrow_array::types::Int64Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    let async_shifted: Vec<i64> = read_async_all(
        YieldingAsyncSource::new(file_bytes.clone(), hints, 1),
        &lazy_pf,
        make_shifted_opts(),
    )
    .iter()
    .flat_map(|b| {
        b.column(1)
            .as_primitive::<arrow_array::types::Int64Type>()
            .values()
            .iter()
            .copied()
    })
    .collect();
    let want_shifted: Vec<i64> = tightened_winners.iter().map(|&r| r + 10_000).collect();
    assert_eq!(sync_shifted, want_shifted);
    assert_eq!(async_shifted, want_shifted);

    // Companion check: `DynamicPredicateSource` on `row_number()` starting as `None`
    // (passes all) and tightening mid-RG 0 to an empty set (`AlwaysFalse`)
    // immediately stops fetching RG 0's remaining payload pages and skips RGs 1..5
    // with `DynamicFilterPruned` and 0 additional lazy chunk decodes.
    let fresh_lazy = ParquetFile::open(
        &file_bytes,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    let none_to_empty = MutableDynamicPred::new(None);
    let stop_src = RecordingSource::new(file_bytes.clone(), hints);
    let mut stop_scan = fresh_lazy
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["blob_a"]))
                .with_virtual_columns(vec![VirtualColumn::row_number("rn")])
                .with_filter(ScanFilter::dynamic(
                    row_number(),
                    Arc::clone(&none_to_empty) as Arc<dyn DynamicPredicateSource>,
                ))
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_io_hints(hints)
                .with_prefetch_bytes(0)
                .with_batch_size(PAGE_ROWS),
        )
        .unwrap();
    let mut emitted_before_stop = 0usize;
    let mut stop_skips = Vec::new();
    let mut stop_reqs = Vec::new();
    let mut chunks_after_rg0 = None;
    loop {
        match stop_scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                emitted_before_stop += b.num_rows();
                if chunks_after_rg0.is_none() {
                    chunks_after_rg0 = fresh_lazy.footer().decoded_chunk_count();
                    none_to_empty.tighten(ValuePredicate::In(Arc::from([])));
                }
            }
            ScanPoll::RowGroupSkipped { row_group, reason } => {
                stop_skips.push((row_group, reason));
                assert_eq!(
                    fresh_lazy.footer().decoded_chunk_count(),
                    chunks_after_rg0,
                    "pruned RG {row_group} must decode 0 additional chunks"
                );
            }
            ScanPoll::NeedIo => {
                stop_scan.drain_requests(&mut stop_reqs);
                for req in std::mem::take(&mut stop_reqs) {
                    let data = stop_src.read_at(req.range).unwrap();
                    stop_scan.complete(req.id, data).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(emitted_before_stop, PAGE_ROWS);
    assert_eq!(
        stop_skips,
        vec![
            (1, SkipReason::DynamicFilterPruned),
            (2, SkipReason::DynamicFilterPruned),
            (3, SkipReason::DynamicFilterPruned),
            (4, SkipReason::DynamicFilterPruned),
            (5, SkipReason::DynamicFilterPruned),
        ]
    );
    let blob_a_leaf = indexed_pf.leaf_mapping().leaf_for_name("blob_a").unwrap();
    let rg0_oi = pi.offset_index(0, blob_a_leaf).unwrap();
    for page_ord in 1..4 {
        let loc = &rg0_oi.page_locations()[page_ord];
        let start = loc.offset() as u64;
        let end = start + loc.compressed_page_size() as u64;
        assert_eq!(
            stop_src.bytes_overlapping(start..end),
            0,
            "RG 0 payload page {page_ord} must not be fetched after mid-RG tighten to empty"
        );
    }
}

// ============================================================================
// 5. Adversarial & boundary edge cases
// ============================================================================

#[test]
fn adversarial_empty_files_all_empty_rgs_and_full_exclusions() {
    // 1. Empty file (0 RGs).
    let empty_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let mut empty_buf = Vec::new();
    let writer = ArrowWriter::try_new(&mut empty_buf, Arc::clone(&empty_schema), None).unwrap();
    writer.close().unwrap();
    let empty_bytes = Bytes::from(empty_buf);
    let empty_pf = ParquetFile::open(
        &empty_bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    assert_eq!(empty_pf.num_row_groups(), 0);
    assert_eq!(empty_pf.footer().decoded_chunk_count(), Some(0));
    assert!(
        empty_pf
            .footer()
            .row_groups_in_byte_range(0..empty_bytes.len() as u64)
            .unwrap()
            .is_empty()
    );
    assert_eq!(empty_pf.footer().decoded_chunk_count(), Some(0));

    for rows in [
        Rows::all(),
        Rows::exclude_ranges(std::iter::once(0..10)),
        Rows::exclude_indices([]),
        Rows::exclude_mask(BooleanBuffer::new_unset(0)),
    ] {
        let make_opts = || {
            ScanOptions::new()
                .with_virtual_columns(vec![
                    VirtualColumn::row_number("rn"),
                    VirtualColumn::row_group_index("rg"),
                ])
                .with_rows(rows.clone())
                .with_filter(row_number().ge(0i64))
        };
        let mut scan = empty_pf.scan(make_opts()).unwrap();
        assert_eq!(scan.planned_row_range().unwrap(), None);
        assert_eq!(empty_pf.footer().decoded_chunk_count(), Some(0));
        let (pull_b, skips) = drive_pull_scan(&mut scan, &empty_bytes);
        assert!(pull_b.is_empty());
        assert!(skips.is_empty());
        let sync_b: Vec<RecordBatch> = empty_pf
            .scan(make_opts())
            .unwrap()
            .into_reader(empty_bytes.clone())
            .collect::<Result<_, _>>()
            .unwrap();
        assert!(sync_b.is_empty());
        let async_b = read_async_all(
            YieldingAsyncSource::new(empty_bytes.clone(), IoHints::REMOTE, 1),
            &empty_pf,
            make_opts(),
        );
        assert!(async_b.is_empty());
        assert_eq!(empty_pf.footer().decoded_chunk_count(), Some(0));
    }

    // Excluding index 0 on a 0-row file fails with InvalidInput.
    let err = empty_pf
        .scan(ScanOptions::new().with_rows(Rows::exclude_indices([0])))
        .unwrap_err();
    assert_invalid_input(&err, "exclude_indices([0]) on empty file");

    // 2. All-empty RGs (3 RGs, each 0 rows).
    let pq_schema = Arc::new(parse_message_type("message root { REQUIRED INT64 id; }").unwrap());
    let mut all_empty_buf = Vec::new();
    let mut s_writer = SerializedFileWriter::new(
        &mut all_empty_buf,
        pq_schema,
        Arc::new(WriterProperties::builder().build()),
    )
    .unwrap();
    for _ in 0..3 {
        let mut rg = s_writer.next_row_group().unwrap();
        let mut col_w = rg.next_column().unwrap().unwrap();
        col_w
            .typed::<Int64Type>()
            .write_batch(&[], None, None)
            .unwrap();
        col_w.close().unwrap();
        rg.close().unwrap();
    }
    s_writer.close().unwrap();
    let all_empty_bytes = Bytes::from(all_empty_buf);
    let all_empty_pf = ParquetFile::open(
        &all_empty_bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    assert_eq!(all_empty_pf.num_row_groups(), 3);
    assert_eq!(all_empty_pf.num_rows(), 0);

    let mut scan = all_empty_pf
        .scan(
            ScanOptions::new()
                .with_virtual_columns(vec![
                    VirtualColumn::row_number("rn"),
                    VirtualColumn::row_group_index("rg"),
                ])
                .with_rows(Rows::all()),
        )
        .unwrap();
    assert_eq!(scan.planned_row_range().unwrap(), None);
    assert_eq!(all_empty_pf.footer().decoded_chunk_count(), Some(0));
    let (batches, skips) = drive_pull_scan(&mut scan, &all_empty_bytes);
    assert!(batches.is_empty());
    assert_eq!(
        skips,
        vec![
            (0, SkipReason::Empty),
            (1, SkipReason::Empty),
            (2, SkipReason::Empty),
        ]
    );
    assert_eq!(all_empty_pf.footer().decoded_chunk_count(), Some(0));

    let async_empty = read_async_all(
        YieldingAsyncSource::new(all_empty_bytes.clone(), IoHints::REMOTE, 1),
        &all_empty_pf,
        ScanOptions::new()
            .with_rows(Rows::exclude_ranges(std::iter::once(0..5)))
            .with_virtual_columns(vec![VirtualColumn::row_number("rn")]),
    );
    assert!(async_empty.is_empty());
    assert_eq!(all_empty_pf.footer().decoded_chunk_count(), Some(0));

    // 3. Non-empty multi-RG file with exclusions covering the ENTIRE file.
    let fixture = build_differential_fixture();
    let total = fixture.rows.len();
    let lazy_pf = ParquetFile::open(
        &fixture.bytes,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    let all_true_sliced = make_sliced_bool_buf(&vec![true; total], 7);
    for full_excl in [
        Rows::exclude_ranges(std::iter::once(0..total as u64)),
        Rows::exclude_ranges([0..50, 40..total as u64 + 100]),
        Rows::exclude_indices(0..total as u64),
        Rows::exclude_mask(all_true_sliced),
    ] {
        let src = RecordingSource::new(fixture.bytes.clone(), IoHints::REMOTE);
        let mut scan = lazy_pf
            .scan(
                ScanOptions::new()
                    .with_rows(full_excl)
                    .with_virtual_columns(vec![VirtualColumn::row_number("rn")]),
            )
            .unwrap();
        assert_eq!(scan.planned_row_range().unwrap(), None);
        assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));
        let (batches, skips) = drive_pull_scan(&mut scan, &src);
        assert!(batches.is_empty());
        assert!(skips.is_empty());
        assert_eq!(src.read_count(), 0);
        assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));
    }

    // Explicit RowsBuilder with all rows excluded via GroupRows::exclude_* ->
    // planned_row_range == None, SkipReason::Empty, 0 lazy chunk decodes.
    let mut builder_excl_scan = lazy_pf
        .scan(
            ScanOptions::new().with_rows(
                Rows::builder()
                    .row_group(
                        0,
                        GroupRows::exclude_ranges(std::iter::once(0..fixture.rg_sizes[0])),
                    )
                    .row_group(2, GroupRows::exclude_indices(0..fixture.rg_sizes[2]))
                    .row_group(
                        3,
                        GroupRows::exclude_mask(make_sliced_bool_buf(
                            &vec![true; fixture.rg_sizes[3]],
                            5,
                        )),
                    )
                    .build(),
            ),
        )
        .unwrap();
    assert_eq!(builder_excl_scan.planned_row_range().unwrap(), None);
    let (batches, skips) = drive_pull_scan(&mut builder_excl_scan, &fixture.bytes);
    assert!(batches.is_empty());
    assert_eq!(
        skips,
        vec![
            (0, SkipReason::Empty),
            (2, SkipReason::Empty),
            (3, SkipReason::Empty),
        ]
    );
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));
}

#[test]
fn adversarial_planned_row_range_mutations_and_failed_scan() {
    let fixture = build_differential_fixture();
    // Fixture RG sizes: [27, 0, 35, 19, 31], offsets: [0, 27, 27, 62, 81], total 112.
    let pf = ParquetFile::open(
        &fixture.bytes,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();

    // 1. LoadingStatic + tighten_limit (with non-zero offset, partial cut, and zero cut).
    {
        let mut scan = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_virtual_columns(vec![VirtualColumn::row_number("rn")])
                    .with_fetch_policy(FetchPolicy::Eager)
                    .with_offset(5),
            )
            .unwrap();
        assert_eq!(scan.planned_row_range().unwrap(), Some(0..112));

        // Poll once to enter FetchPhase::LoadingStatic for RG 0 (`offset_taken = 5`,
        // `limit_taken = 22`, `pending_selection = 5..27`).
        assert!(matches!(scan.poll_batch().unwrap(), ScanPoll::NeedIo));
        assert_eq!(scan.planned_row_range().unwrap(), Some(5..112));

        // Tighten limit to 30: RG 0 keeps 22 rows (5..27), remaining budget = 8 ->
        // still reaches into later RGs.
        scan.tighten_limit(30);
        assert_eq!(scan.planned_row_range().unwrap(), Some(5..112));

        // Tighten limit to 10: RG 0 shrinks to 5..15, remaining budget = 0 ->
        // planned_row_range tightens immediately to Some(5..15)!
        scan.tighten_limit(10);
        assert_eq!(scan.planned_row_range().unwrap(), Some(5..15));

        let (batches, skips) = drive_pull_scan(&mut scan, &fixture.bytes);
        let got_rns: Vec<i64> = batches
            .iter()
            .flat_map(|b| {
                b.column(1)
                    .as_primitive::<arrow_array::types::Int64Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(got_rns, (5..15).collect::<Vec<i64>>());
        assert!(skips.iter().any(|&(_, r)| r == SkipReason::LimitReached));
    }

    // LoadingStatic + tighten_limit(0) -> planned_row_range == Ok(None) & 0 emitted rows.
    {
        let mut scan = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_fetch_policy(FetchPolicy::Eager),
            )
            .unwrap();
        assert!(matches!(scan.poll_batch().unwrap(), ScanPoll::NeedIo));
        scan.tighten_limit(0);
        assert_eq!(scan.planned_row_range().unwrap(), None);
        let (batches, skips) = drive_pull_scan(&mut scan, &fixture.bytes);
        assert!(batches.is_empty());
        assert!(!skips.is_empty());
    }

    // 2. skip_row_group on reordered & duplicated RGs.
    {
        let mut scan = pf
            .scan(ScanOptions::new().with_rows(Rows::row_groups([4, 0, 3, 4])))
            .unwrap();
        assert_eq!(scan.planned_row_range().unwrap(), Some(0..112));
        assert!(scan.skip_row_group(4)); // skips BOTH occurrences of RG 4
        assert_eq!(scan.planned_row_range().unwrap(), Some(0..81));
        assert!(scan.skip_row_group(0));
        assert_eq!(scan.planned_row_range().unwrap(), Some(62..81));
        assert!(scan.skip_row_group(3));
        assert_eq!(scan.planned_row_range().unwrap(), None);
    }

    // 3. set_row_group_filter_enabled(rg, false): verify virtual filter bypass
    //    NEVER drops unfiltered `Rows` — BOTH before polling AND after `prune_rg_filters`
    //    has already computed `virtual_selection` on RG 0 (while awaiting I/O)!
    {
        let rows_plan = Rows::builder()
            .row_group(0, 2..20) // file rows 2..20
            .row_group(2, 4..15) // file rows 31..42
            .row_group(3, 1..10) // file rows 63..72
            .build();
        let mut scan = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_virtual_columns(vec![VirtualColumn::row_number("rn")])
                    .with_rows(rows_plan)
                    // Virtual filter narrows RG 0 to 8..13 and completely excludes RG 2 & RG 3!
                    .with_filter(row_number().between(8i64, 12i64))
                    .with_filter(col("score").ge(-5i64))
                    .with_fetch_policy(FetchPolicy::Eager),
            )
            .unwrap();
        assert_eq!(scan.planned_row_range().unwrap(), Some(8..13));

        // Poll once -> RG 0 runs `prune_rg_filters` (intersecting `virtual_selection`
        // for 8..13), then pauses in `NeedIo` (PageIndex / LoadingFiltered) BEFORE
        // emitting any batch.
        assert!(matches!(scan.poll_batch().unwrap(), ScanPoll::NeedIo));

        // Now disable filters on RG 0 AND RG 3! RG 0's saved `front.selection`
        // MUST still be the full unfiltered `2..20` (not `8..13`!), and RG 3's
        // unfiltered selection `63..72` MUST come back!
        assert!(scan.set_row_group_filter_enabled(0, false));
        assert!(scan.set_row_group_filter_enabled(3, false));
        assert_eq!(scan.planned_row_range().unwrap(), Some(2..72));

        let (batches, skips) = drive_pull_scan(&mut scan, &fixture.bytes);
        // RG 2 still had filters enabled and is outside 8..12 -> StatsPruned.
        assert_eq!(skips, vec![(2, SkipReason::StatsPruned)]);
        let got_rns: Vec<i64> = batches
            .iter()
            .flat_map(|b| {
                b.column(1)
                    .as_primitive::<arrow_array::types::Int64Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        let expected_rns: Vec<i64> = (2..20).chain(63..72).collect();
        assert_eq!(got_rns, expected_rns);
    }

    // 4. ScanPhase::Failed -> planned_row_range() returns Err (both fail() and decline(required)).
    {
        let mut scan = pf
            .scan(ScanOptions::new().with_columns(Columns::names(["id"])))
            .unwrap();
        assert!(matches!(scan.poll_batch().unwrap(), ScanPoll::NeedIo));
        let mut reqs = Vec::new();
        scan.drain_requests(&mut reqs);
        assert!(!reqs.is_empty());
        scan.fail(reqs[0].id, io::Error::other("simulated storage failure"));
        let err = scan.planned_row_range().unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::General(_)));
        assert!(scan.poll_batch().is_err());
    }
    {
        let mut scan = pf
            .scan(ScanOptions::new().with_columns(Columns::names(["id"])))
            .unwrap();
        assert!(matches!(scan.poll_batch().unwrap(), ScanPoll::NeedIo));
        let mut reqs = Vec::new();
        scan.drain_requests(&mut reqs);
        let req_err = scan.decline(reqs[0].id).unwrap_err();
        assert_invalid_input(&req_err, "declining required request");
        let err = scan.planned_row_range().unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::General(_)));
    }
}

#[test]
fn adversarial_contradictory_cross_offset_collisions_and_invalid_inputs() {
    let fixture = build_differential_fixture();
    let lazy_pf = ParquetFile::open(
        &fixture.bytes,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    // 1. Contradictory cross-offset RowNumber filters -> 0 rows, planned_row_range == None,
    //    0 physical chunk decodes in FooterMode::Lazy, 0 I/O reads.
    let vcols = vec![
        VirtualColumn::row_number_with_offset("rn_a", 100),
        VirtualColumn::row_number_with_offset("rn_b", 200),
    ];
    for filters in [
        // rn_a == 105 (file row 5) AND rn_b == 210 (file row 10)
        vec![
            ScanFilter::from(col("rn_a").eq(105i64)),
            ScanFilter::from(col("rn_b").eq(210i64)),
        ],
        // rn_a in [100..=110] (file 0..=10) AND rn_b in [215..=225] (file 15..=25)
        vec![
            ScanFilter::from(col("rn_a").between(100i64, 110i64)),
            ScanFilter::from(col("rn_b").between(215i64, 225i64)),
        ],
        // Out-of-domain i128 literal on Int64 virtual column folds to AlwaysFalse.
        vec![ScanFilter::from(row_number().eq(i128::from(i64::MAX) + 1))],
        // Empty IN list on virtual column folds to AlwaysFalse.
        vec![ScanFilter::from(row_number().is_in(Vec::<i64>::new()))],
        // Contradictory same-target virtual predicates fold statically.
        vec![
            ScanFilter::from(row_number().ge(20i64)),
            ScanFilter::from(row_number().le(10i64)),
        ],
    ] {
        // Fresh lazy ParquetFile per case so DECODE_ONLY below does not populate
        // this handle's chunk cache across loop iterations.
        let case_lazy = ParquetFile::open(
            &fixture.bytes,
            OpenOptions::new()
                .with_footer_mode(FooterMode::Lazy)
                .with_page_index(PageIndexPolicy::Skip),
        )
        .unwrap();
        let src = RecordingSource::new(fixture.bytes.clone(), IoHints::REMOTE);
        let mut scan = case_lazy
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id", "score"]))
                    .with_virtual_columns(vcols.clone())
                    .with_filters(filters.clone()),
            )
            .unwrap();
        assert_eq!(scan.planned_row_range().unwrap(), None);
        assert_eq!(case_lazy.footer().decoded_chunk_count(), Some(0));
        let (batches, skips) = drive_pull_scan(&mut scan, &src);
        assert!(batches.is_empty());
        assert_eq!(src.read_count(), 0);
        assert_eq!(case_lazy.footer().decoded_chunk_count(), Some(0));
        assert_eq!(
            skips,
            vec![
                (0, SkipReason::StatsPruned),
                (1, SkipReason::Empty),
                (2, SkipReason::StatsPruned),
                (3, SkipReason::StatsPruned),
                (4, SkipReason::StatsPruned),
            ]
        );

        // DECODE_ONLY also yields 0 rows.
        let decode_only_batches: Vec<RecordBatch> = lazy_pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_virtual_columns(vcols.clone())
                    .with_filters(filters)
                    .with_pruning(PruningOptions::DECODE_ONLY),
            )
            .unwrap()
            .into_reader(fixture.bytes.clone())
            .collect::<Result<_, _>>()
            .unwrap();
        assert!(decode_only_batches.is_empty());
    }

    // Disjoint intersection between `Rows::exclude_ranges` and a virtual
    // predicate within the same RG -> planned_row_range == None, 0 lazy chunk
    // decodes, 0 I/O, StatsPruned (static) / DynamicFilterPruned (dynamic),
    // AND `set_row_group_filter_enabled(0, false)` restores the non-excluded rows!
    {
        let disjoint_lazy = ParquetFile::open(
            &fixture.bytes,
            OpenOptions::new()
                .with_footer_mode(FooterMode::Lazy)
                .with_page_index(PageIndexPolicy::Skip),
        )
        .unwrap();
        let mut static_disjoint = disjoint_lazy
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_rows(Rows::exclude_ranges([10..20, 27..112]))
                    .with_filter(row_number().between(10i64, 19i64)),
            )
            .unwrap();
        assert_eq!(static_disjoint.planned_row_range().unwrap(), None);
        assert_eq!(disjoint_lazy.footer().decoded_chunk_count(), Some(0));
        let src = RecordingSource::new(fixture.bytes.clone(), IoHints::REMOTE);
        let (batches, skips) = drive_pull_scan(&mut static_disjoint, &src);
        assert!(batches.is_empty());
        assert_eq!(skips, vec![(0, SkipReason::StatsPruned)]);
        assert_eq!(src.read_count(), 0);
        assert_eq!(disjoint_lazy.footer().decoded_chunk_count(), Some(0));

        let dyn_disjoint_pred = MutableDynamicPred::new(Some(ValuePredicate::Range {
            lower: Some((ScalarValue::Int64(10), true)),
            upper: Some((ScalarValue::Int64(19), true)),
        }));
        let mut dyn_disjoint = disjoint_lazy
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_rows(Rows::exclude_ranges([10..20, 27..112]))
                    .with_filter(ScanFilter::dynamic(
                        row_number(),
                        dyn_disjoint_pred as Arc<dyn DynamicPredicateSource>,
                    )),
            )
            .unwrap();
        assert_eq!(dyn_disjoint.planned_row_range().unwrap(), None);
        let (batches, skips) = drive_pull_scan(&mut dyn_disjoint, &src);
        assert!(batches.is_empty());
        assert_eq!(skips, vec![(0, SkipReason::DynamicFilterPruned)]);
        assert_eq!(src.read_count(), 0);
        assert_eq!(disjoint_lazy.footer().decoded_chunk_count(), Some(0));

        // Disabling filters on RG 0 restores RG 0's surviving non-excluded rows (0..10, 20..27).
        let mut bypassed = disjoint_lazy
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_virtual_columns(vec![VirtualColumn::row_number("rn")])
                    .with_rows(Rows::exclude_ranges([10..20, 27..112]))
                    .with_filter(row_number().between(10i64, 19i64)),
            )
            .unwrap();
        assert_eq!(bypassed.planned_row_range().unwrap(), None);
        assert!(bypassed.set_row_group_filter_enabled(0, false));
        assert_eq!(bypassed.planned_row_range().unwrap(), Some(0..27));
        let (batches, skips) = drive_pull_scan(&mut bypassed, &src);
        assert!(skips.is_empty());
        let got: Vec<i64> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<arrow_array::types::Int64Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        let want: Vec<i64> = (0..10).chain(20..27).collect();
        assert_eq!(got, want);
        assert_eq!(disjoint_lazy.footer().decoded_chunk_count(), Some(0));
    }

    // Compatible cross-offset intersection: rn_a >= 105 (file >= 5) AND rn_b <= 212 (file <= 12).
    let fresh_lazy = ParquetFile::open(
        &fixture.bytes,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    let compat_scan = fresh_lazy
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vcols)
                .with_filter(col("rn_a").ge(105i64))
                .with_filter(col("rn_b").le(212i64)),
        )
        .unwrap();
    assert_eq!(compat_scan.planned_row_range().unwrap(), Some(5..13));
    assert_eq!(fresh_lazy.footer().decoded_chunk_count(), Some(0));
    let compat_batches: Vec<RecordBatch> = compat_scan
        .into_reader(fixture.bytes.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    let got_a: Vec<i64> = compat_batches
        .iter()
        .flat_map(|b| {
            b.column(1)
                .as_primitive::<arrow_array::types::Int64Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    let got_b: Vec<i64> = compat_batches
        .iter()
        .flat_map(|b| {
            b.column(2)
                .as_primitive::<arrow_array::types::Int64Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(got_a, (105..=112).collect::<Vec<i64>>());
    assert_eq!(got_b, (205..=212).collect::<Vec<i64>>());

    // 2. Physical + virtual name collision (`VirtualColumn::row_number("id")`).
    let dummy_dyn = MutableDynamicPred::new(None);
    let dummy_col_filter = Arc::new(ModArrayFilter {
        modulus: 2,
        remainder: 0,
        passes_null: false,
    });
    let noop_batch: Arc<dyn BatchFilter> =
        Arc::new(|b: &RecordBatch| Ok(BooleanArray::from(vec![true; b.num_rows()])));

    let collision_filters = vec![
        ("pred_col_id", ScanFilter::from(col("id").eq(0i64))),
        (
            "dynamic_col_id",
            ScanFilter::dynamic(
                col("id"),
                Arc::clone(&dummy_dyn) as Arc<dyn DynamicPredicateSource>,
            ),
        ),
        (
            "column_hook_col_id",
            ScanFilter::Column {
                column: col("id"),
                filter: Arc::clone(&dummy_col_filter) as Arc<dyn ColumnFilter>,
            },
        ),
        (
            "batch_names_id",
            ScanFilter::Batch {
                columns: Columns::names(["id"]),
                filter: Arc::clone(&noop_batch),
            },
        ),
        (
            "batch_selectors_col_id",
            ScanFilter::Batch {
                columns: Columns::from([col("id")]),
                filter: Arc::clone(&noop_batch),
            },
        ),
    ];
    for (label, filter) in collision_filters {
        let err = fresh_lazy
            .scan(
                ScanOptions::new()
                    .with_virtual_columns(vec![VirtualColumn::row_number("id")])
                    .with_filter(filter),
            )
            .unwrap_err();
        assert_invalid_input(&err, label);
    }

    // Explicit `row_number()` and `ColumnSelector::leaf(0)` / `path(["id"])`
    // succeed unambiguously even when virtual column is named `"id"`.
    let unambig_batches: Vec<RecordBatch> = fresh_lazy
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vec![VirtualColumn::row_number("id")])
                .with_filter(row_number().between(0i64, 4i64))
                .with_filter(ColumnSelector::path(["id"]).ge(0i64))
                .with_filter(ScanFilter::Batch {
                    columns: Columns::from([ColumnSelector::leaf(0), row_number()]),
                    filter: Arc::new(|b: &RecordBatch| {
                        Ok(BooleanArray::from(vec![true; b.num_rows()]))
                    }),
                }),
        )
        .unwrap()
        .into_reader(fixture.bytes.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    let unambig_rns: Vec<i64> = unambig_batches
        .iter()
        .flat_map(|b| {
            b.column(1)
                .as_primitive::<arrow_array::types::Int64Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(unambig_rns, vec![0, 1, 2, 3, 4]);

    // 3. Duplicate virtual column name collision (`"v"` registered twice).
    let dup_vcols = vec![
        VirtualColumn::row_number("v"),
        VirtualColumn::row_group_index("v"),
    ];
    let dup_collision_filters = vec![
        ("dup_pred", ScanFilter::from(col("v").eq(0i64))),
        (
            "dup_dynamic",
            ScanFilter::dynamic(
                col("v"),
                Arc::clone(&dummy_dyn) as Arc<dyn DynamicPredicateSource>,
            ),
        ),
        (
            "dup_column",
            ScanFilter::Column {
                column: col("v"),
                filter: Arc::clone(&dummy_col_filter) as Arc<dyn ColumnFilter>,
            },
        ),
        (
            "dup_batch_names",
            ScanFilter::Batch {
                columns: Columns::names(["v"]),
                filter: Arc::clone(&noop_batch),
            },
        ),
        (
            "dup_batch_selectors",
            ScanFilter::Batch {
                columns: Columns::from([col("v")]),
                filter: Arc::clone(&noop_batch),
            },
        ),
    ];
    for (label, filter) in dup_collision_filters {
        let err = fresh_lazy
            .scan(
                ScanOptions::new()
                    .with_virtual_columns(dup_vcols.clone())
                    .with_filter(filter),
            )
            .unwrap_err();
        assert_invalid_input(&err, label);
    }
    // Explicit row_number() & row_group_index() still succeed with duplicate virtual names.
    let dup_ok: Vec<RecordBatch> = fresh_lazy
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(dup_vcols)
                .with_filter(row_number().eq(3i64))
                .with_filter(row_group_index().eq(0i64)),
        )
        .unwrap()
        .into_reader(fixture.bytes.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(dup_ok.len(), 1);
    assert_eq!(dup_ok[0].num_rows(), 1);

    // 4. Non-UTF8 & wrong-type predicates on virtual columns -> InvalidInput.
    let wrong_type_filters: Vec<(&str, ScanFilter)> = vec![
        ("rn_eq_str", ScanFilter::from(row_number().eq("abc"))),
        (
            "rn_eq_non_utf8",
            ScanFilter::from(row_number().eq(b"\xff\xfe\x80".as_slice())),
        ),
        (
            "rg_starts_with_str",
            ScanFilter::from(row_group_index().starts_with("0")),
        ),
        (
            "rg_ends_with_str",
            ScanFilter::from(row_group_index().ends_with("0")),
        ),
        (
            "rn_contains_str",
            ScanFilter::from(row_number().contains("1")),
        ),
        ("rn_like_str", ScanFilter::from(row_number().like("1%"))),
        ("rn_eq_bool", ScanFilter::from(row_number().eq(true))),
        ("rn_eq_f64", ScanFilter::from(row_number().eq(1.5f64))),
        (
            "registered_non_utf8_starts_with",
            ScanFilter::from(col("rn_pos").starts_with(b"\x80\xff")),
        ),
    ];
    for (label, filter) in wrong_type_filters {
        let err = fresh_lazy
            .scan(
                ScanOptions::new()
                    .with_virtual_columns(vec![VirtualColumn::row_number_with_offset("rn_pos", 10)])
                    .with_filter(filter),
            )
            .unwrap_err();
        assert_invalid_input(&err, label);
    }

    // Dynamic virtual filter returning wrong-type predicate surfaces InvalidInput at poll time.
    let bad_dyn =
        MutableDynamicPred::new(Some(ValuePredicate::Eq(ScalarValue::from("not_an_int"))));
    let mut bad_dyn_scan = fresh_lazy
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vec![VirtualColumn::row_number("rn")])
                .with_filter(ScanFilter::dynamic(
                    row_number(),
                    bad_dyn as Arc<dyn DynamicPredicateSource>,
                )),
        )
        .unwrap();
    let dyn_err = bad_dyn_scan.poll_batch().unwrap_err();
    assert_invalid_input(&dyn_err, "wrong-type dynamic virtual predicate");

    // 5. Exclusion bounds & offset overflow validation errors.
    let total = fixture.rows.len() as u64;
    let oob_excl = fresh_lazy
        .scan(ScanOptions::new().with_rows(Rows::exclude_indices([total])))
        .unwrap_err();
    assert_invalid_input(&oob_excl, "Rows::exclude_indices out of bounds");

    let bad_mask_len = fresh_lazy
        .scan(ScanOptions::new().with_rows(Rows::exclude_mask(BooleanBuffer::new_unset(3))))
        .unwrap_err();
    assert_invalid_input(&bad_mask_len, "Rows::exclude_mask wrong length");

    let oob_grp_excl = fresh_lazy
        .scan(
            ScanOptions::new().with_rows(
                Rows::builder()
                    .row_group(0, GroupRows::exclude_indices([fixture.rg_sizes[0]]))
                    .build(),
            ),
        )
        .unwrap_err();
    assert_invalid_input(&oob_grp_excl, "GroupRows::exclude_indices out of bounds");

    let bad_grp_mask = fresh_lazy
        .scan(
            ScanOptions::new().with_rows(
                Rows::builder()
                    .row_group(0, GroupRows::exclude_mask(BooleanBuffer::new_unset(2)))
                    .build(),
            ),
        )
        .unwrap_err();
    assert_invalid_input(&bad_grp_mask, "GroupRows::exclude_mask wrong length");

    let overflow_err =
        fresh_lazy
            .scan(ScanOptions::new().with_virtual_columns(vec![
                VirtualColumn::row_number_with_offset("overflow", i64::MAX),
            ]))
            .unwrap_err();
    assert!(
        matches!(overflow_err.kind(), ParquetErrorKind::General(_)),
        "expected General overflow error, got {overflow_err:?}"
    );
}

#[test]
fn async_reader_parity_virtual_filters_exclusions_offsets_and_lazy_footer() {
    let fixture = build_differential_fixture();
    let total = fixture.rows.len();

    // Open lazily via ParquetFile::open_async with a Pending-yielding async source.
    let open_src = YieldingAsyncSource::new(fixture.bytes.clone(), IoHints::REMOTE, 2);
    let lazy_pf = block_on_yielding(ParquetFile::open_async(
        &open_src,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    ))
    .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    // 1. Pure-virtual Columns::None + virtual filters + exclusions + negative/i64::MIN
    //    and positive offsets -> 0 data reads & 0 lazy chunk decodes!
    let excl_bits: Vec<bool> = (0..total).map(|i| i % 4 == 0).collect();
    let pure_opts = ScanOptions::new()
        .with_columns(Columns::None)
        .with_virtual_columns(vec![
            VirtualColumn::row_number_with_offset("rn_pos", 1_000_000),
            VirtualColumn::row_number_with_offset("rn_min", i64::MIN),
            VirtualColumn::row_group_index("rg"),
        ])
        .with_rows(Rows::exclude_mask(make_sliced_bool_buf(&excl_bits, 9)))
        .with_filter(col("rn_pos").between(1_000_010i64, 1_000_090i64))
        .with_filter(row_group_index().not_in([1i64, 3i64]))
        .with_offset(2)
        .with_limit(20)
        .with_batch_size(6);

    let zero_io_src = YieldingAsyncSource::new(fixture.bytes.clone(), IoHints::REMOTE, 2);
    let async_pure = read_async_all(zero_io_src.clone(), &lazy_pf, pure_opts.clone());
    assert_eq!(zero_io_src.read_count(), 0);
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    let sync_pure: Vec<RecordBatch> = lazy_pf
        .scan(pure_opts)
        .unwrap()
        .into_reader(fixture.bytes.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    let extract_triple = |batches: &[RecordBatch]| -> Vec<(i64, i64, i64)> {
        batches
            .iter()
            .flat_map(|b| {
                let c0 = b.column(0).as_primitive::<arrow_array::types::Int64Type>();
                let c1 = b.column(1).as_primitive::<arrow_array::types::Int64Type>();
                let c2 = b.column(2).as_primitive::<arrow_array::types::Int64Type>();
                (0..b.num_rows())
                    .map(|i| (c0.value(i), c1.value(i), c2.value(i)))
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let expected_pure: Vec<(i64, i64, i64)> = fixture
        .rows
        .iter()
        .filter(|r| !excl_bits[r.file_row as usize])
        .filter(|r| (10..=90).contains(&r.file_row) && r.rg_idx != 1 && r.rg_idx != 3)
        .skip(2)
        .take(20)
        .map(|r| {
            (
                r.file_row + 1_000_000,
                i64::MIN + r.file_row,
                r.rg_idx as i64,
            )
        })
        .collect();
    assert_eq!(extract_triple(&async_pure), expected_pure);
    assert_eq!(extract_triple(&sync_pure), expected_pure);

    // 2. AsyncParquetReader::open_with direct entry point with physical + virtual
    //    filters, exclusions, and FilterFirst.
    let direct_opts = ScanOptions::new()
        .with_columns(Columns::names(["id", "score"]))
        .with_virtual_columns(vec![
            VirtualColumn::row_number_with_offset("rn_neg", -1000),
            VirtualColumn::row_group_index("rg"),
        ])
        .with_rows(Rows::exclude_indices([0, 5, 27, 62, 111]))
        .with_filter(col("rn_neg").ge(-980i64))
        .with_filter(col("score").gt(-10i64).or_null())
        .with_filter(ScanFilter::Batch {
            columns: Columns::names(["score", "rn_neg"]),
            filter: Arc::new(|b: &RecordBatch| {
                let scores = b.column(0).as_primitive::<arrow_array::types::Int64Type>();
                let rns = b.column(1).as_primitive::<arrow_array::types::Int64Type>();
                Ok(BooleanArray::from(
                    (0..b.num_rows())
                        .map(|i| scores.is_null(i) || (scores.value(i) + rns.value(i)) % 2 == 0)
                        .collect::<Vec<_>>(),
                ))
            }),
        })
        .with_fetch_policy(FetchPolicy::FilterFirst)
        .with_io_hints(IoHints::REMOTE)
        .with_offset(3)
        .with_limit(18)
        .with_batch_size(5);

    let mut direct_reader = block_on_yielding(AsyncParquetReader::open_with(
        YieldingAsyncSource::new(fixture.bytes.clone(), IoHints::REMOTE, 2),
        direct_opts.clone(),
    ))
    .unwrap();
    let mut direct_batches = Vec::new();
    while let Some(batch) = block_on_yielding(direct_reader.next_batch()).unwrap() {
        direct_batches.push(batch);
    }

    let sync_direct: Vec<RecordBatch> =
        ParquetReader::open_with(fixture.bytes.clone(), direct_opts)
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();

    let extract_direct = |batches: &[RecordBatch]| -> Vec<(i64, Option<i64>, i64, i64)> {
        batches
            .iter()
            .flat_map(|b| {
                let ids = b.column(0).as_primitive::<arrow_array::types::Int64Type>();
                let scores = b.column(1).as_primitive::<arrow_array::types::Int64Type>();
                let rns = b.column(2).as_primitive::<arrow_array::types::Int64Type>();
                let rgs = b.column(3).as_primitive::<arrow_array::types::Int64Type>();
                (0..b.num_rows())
                    .map(|i| {
                        (
                            ids.value(i),
                            scores.is_valid(i).then(|| scores.value(i)),
                            rns.value(i),
                            rgs.value(i),
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    };

    let deleted = [0i64, 5, 27, 62, 111];
    let expected_direct: Vec<(i64, Option<i64>, i64, i64)> = fixture
        .rows
        .iter()
        .filter(|r| !deleted.contains(&r.file_row))
        .filter(|r| r.file_row - 1000 >= -980)
        .filter(|r| r.score.is_none_or(|s| s > -10))
        .filter(|r| r.score.is_none_or(|s| (s + (r.file_row - 1000)) % 2 == 0))
        .skip(3)
        .take(18)
        .map(|r| (r.id, r.score, r.file_row - 1000, r.rg_idx as i64))
        .collect();
    assert_eq!(extract_direct(&direct_batches), expected_direct);
    assert_eq!(extract_direct(&sync_direct), expected_direct);
}

#[test]
fn exclude_range_and_cumulative_virtual_column_builders_end_to_end() {
    use std::ops::Bound;

    let fixture = build_differential_fixture();
    let total = fixture.rows.len() as u64;
    let lazy_pf = ParquetFile::open(
        &fixture.bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    let read_file_rows = |rows: Rows| -> Vec<i64> {
        let batches: Vec<RecordBatch> = lazy_pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_rows(rows)
                    .with_virtual_column(VirtualColumn::row_number("rn"))
                    .with_batch_size(11),
            )
            .unwrap()
            .into_reader(fixture.bytes.clone())
            .collect::<Result<_, _>>()
            .unwrap();
        batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<arrow_array::types::Int64Type>()
                    .values()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect()
    };

    let all_rns: Vec<i64> = fixture.rows.iter().map(|r| r.file_row).collect();
    assert_eq!(
        read_file_rows(Rows::exclude_range(..20)),
        all_rns[20..].to_vec()
    );
    assert_eq!(
        read_file_rows(Rows::exclude_range(..=20)),
        all_rns[21..].to_vec()
    );
    assert_eq!(
        read_file_rows(Rows::exclude_range(90..)),
        all_rns[..90].to_vec()
    );
    assert_eq!(
        read_file_rows(Rows::exclude_range(10..80)),
        all_rns[..10]
            .iter()
            .chain(&all_rns[80..])
            .copied()
            .collect::<Vec<_>>()
    );
    assert_eq!(
        read_file_rows(Rows::exclude_range(10..=80)),
        all_rns[..10]
            .iter()
            .chain(&all_rns[81..])
            .copied()
            .collect::<Vec<_>>()
    );
    assert_eq!(
        read_file_rows(Rows::exclude_range((
            Bound::Excluded(5),
            Bound::Included(9)
        ))),
        all_rns[..6]
            .iter()
            .chain(&all_rns[10..])
            .copied()
            .collect::<Vec<_>>()
    );
    assert!(read_file_rows(Rows::exclude_range(..)).is_empty());
    // Empty, inverted, and OOB ranges (including u64::MAX..=u64::MAX) exclude 0 rows.
    assert_eq!(read_file_rows(Rows::exclude_range(15..15)), all_rns);
    #[expect(
        clippy::reversed_empty_ranges,
        reason = "intentionally testing inverted file row exclusion range"
    )]
    let inverted_file_range = 50..10;
    assert_eq!(
        read_file_rows(Rows::exclude_range(inverted_file_range)),
        all_rns
    );
    assert_eq!(
        read_file_rows(Rows::exclude_range(total..total + 100)),
        all_rns
    );
    assert_eq!(
        read_file_rows(Rows::exclude_range(u64::MAX..=u64::MAX)),
        all_rns
    );
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    // Per-RG `GroupRows::exclude_range` across open/inclusive/full/inverted/OOB bounds.
    let rg0_base = fixture.rg_offsets[0] as i64;
    let rg2_base = fixture.rg_offsets[2] as i64;
    let rg2_len = fixture.rg_sizes[2];
    let rg3_base = fixture.rg_offsets[3] as i64;
    let rg3_len = fixture.rg_sizes[3];
    let rg4_base = fixture.rg_offsets[4] as i64;
    let rg4_len = fixture.rg_sizes[4];

    #[expect(
        clippy::reversed_empty_ranges,
        reason = "intentionally testing inverted group row exclusion range"
    )]
    let inverted_group_range = 10..2;
    let grp_rows = Rows::builder()
        .row_group(0, GroupRows::exclude_range(..22))
        .row_group(2, GroupRows::exclude_range(5..))
        .row_group(3, GroupRows::exclude_range(3..=15))
        .row_group(4, GroupRows::exclude_range(..))
        .row_group(4, GroupRows::exclude_range(inverted_group_range))
        .row_group(4, GroupRows::exclude_range(usize::MAX..=usize::MAX))
        .build();
    let mut scan = lazy_pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(grp_rows)
                .with_virtual_column(VirtualColumn::row_number("rn")),
        )
        .unwrap();
    let (batches, skips) = drive_pull_scan(&mut scan, &fixture.bytes);
    assert_eq!(skips, vec![(4, SkipReason::Empty)]);
    let got_grp: Vec<i64> = batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_primitive::<arrow_array::types::Int64Type>()
                .values()
                .iter()
                .copied()
                .collect::<Vec<_>>()
        })
        .collect();
    let mut want_grp: Vec<i64> = Vec::new();
    want_grp.extend((22..fixture.rg_sizes[0]).map(|i| rg0_base + i as i64));
    want_grp.extend((0..5.min(rg2_len)).map(|i| rg2_base + i as i64));
    want_grp.extend((0..3).chain(16..rg3_len).map(|i| rg3_base + i as i64));
    want_grp.extend((0..rg4_len).map(|i| rg4_base + i as i64));
    want_grp.extend((0..rg4_len).map(|i| rg4_base + i as i64));
    assert_eq!(got_grp, want_grp);

    // Cumulative `with_virtual_column` + `with_virtual_columns(IntoIterator)` ordering
    // and filtering by registered names across repeated calls.
    let cum_opts = ScanOptions::new()
        .with_columns(Columns::names(["id"]))
        .with_virtual_column(VirtualColumn::row_number("rn0"))
        .with_virtual_columns([
            VirtualColumn::row_number_with_offset("rn_plus", 1_000),
            VirtualColumn::row_group_index("rg0"),
        ])
        .with_virtual_columns(std::iter::once(VirtualColumn::row_number_with_offset(
            "rn_neg", -10,
        )))
        .with_virtual_column(VirtualColumn::row_group_index("rg1"))
        .with_rows(Rows::exclude_range(5..total))
        .with_filter(col("rn_plus").ge(1_002i64))
        .with_filter(col("rn_neg").le(-7i64));
    let cum_batches: Vec<RecordBatch> = lazy_pf
        .scan(cum_opts)
        .unwrap()
        .into_reader(fixture.bytes.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(cum_batches.len(), 1);
    let out = &cum_batches[0];
    let schema = out.schema();
    let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(names, vec!["id", "rn0", "rn_plus", "rg0", "rn_neg", "rg1"]);
    assert_eq!(
        out.column(1)
            .as_primitive::<arrow_array::types::Int64Type>()
            .values()
            .as_ref(),
        &[2, 3]
    );
    assert_eq!(
        out.column(2)
            .as_primitive::<arrow_array::types::Int64Type>()
            .values()
            .as_ref(),
        &[1_002, 1_003]
    );
    assert_eq!(
        out.column(3)
            .as_primitive::<arrow_array::types::Int64Type>()
            .values()
            .as_ref(),
        &[0, 0]
    );
    assert_eq!(
        out.column(4)
            .as_primitive::<arrow_array::types::Int64Type>()
            .values()
            .as_ref(),
        &[-8, -7]
    );
    assert_eq!(
        out.column(5)
            .as_primitive::<arrow_array::types::Int64Type>()
            .values()
            .as_ref(),
        &[0, 0]
    );
}
