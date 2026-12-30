//! Public API composition and equivalence invariants across `par1-reader` and
//! `par1-arrow`:
//!
//! 1. Plan mutation equivalence (`set_row_group_filter_enabled` in both
//!    directions across Arrow and Native pull/blocking/async drivers).
//! 2. Virtual projection non-interference (stripping virtual columns preserves
//!    physical values, types, nullability, and metadata identically across
//!    Native `IrBatch` and Arrow `RecordBatch`).
//! 3. Schema hint composition, field-order invariance, and virtual-field
//!    exclusion invariance (including nested structs, Thrift `PARQUET:field_id`
//!    precedence, and embedded metadata preservation).
//! 4. Coordinate selection equivalence across `Rows`, `GroupRows`, and
//!    `row_number()` range predicates, including empty row groups and
//!    `planned_row_range()`.
//! 5. Deterministic seeded randomized differential matrix across footer mode,
//!    pruning, filter order, fetch policy, driver, projection, selection, and
//!    row-group boundary plan mutations against an in-memory reference
//!    evaluator with `planned_row_range()` soundness assertions.

use std::collections::{BTreeSet, HashMap};
use std::future::Future;
use std::io;
use std::ops::{Bound, Range};
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

use arrow_array::builder::FixedSizeBinaryBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, Int64Type};
use arrow_array::{
    Array, BooleanArray, DictionaryArray, Float64Array, Int32Array, Int64Array, ListArray,
    MapArray, RecordBatch, StringArray, StringViewArray, StructArray,
};
use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, FieldRef, Fields, Schema};
use bytes::Bytes;
use par1_arrow::convert::{batch_to_arrow, schema_to_arrow};
use par1_arrow::reader::{
    AsyncReadAt, ColumnFilter, ColumnSelector, Columns, DynamicPredicateSource, FetchPolicy,
    FilterOrder, FooterMode, GroupRows, IoFuture, IoHints, OpenOptions, PageIndexPolicy,
    ParquetFile, ParquetScan, PruningOptions, RangeKind, ReadAt, RowGroupIndex, RowNumber, Rows,
    ScalarValue, ScanFilter, ScanOptions, ScanPoll, SchemaOptions, ValuePredicate, VirtualColumn,
    col, is_virtual_column, row_group_index, row_number,
};
use par1_ir::bitmap::BitBuilder;
use par1_ir::schema::{IrSchema, IrType};
use par1_ir::{BitBuf, IrBatch, IrColumn};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_writer::ArrowWriterOptions;
use parquet::data_type::{
    ByteArray, ByteArrayType, Int32Type as PqInt32Type, Int64Type as PqInt64Type,
};
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use parquet::schema::types::ColumnPath;

use crate::common::reference_eval::{assert_arrays_eq_exact, assert_batches_eq_exact};

// ============================================================================
// Deterministic seeded PRNG (SplitMix64, zero external RNG dependency)
// ============================================================================

#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        assert!(upper > 0);
        (self.next_u64() % (upper as u64)) as usize
    }

    fn next_bool(&mut self, num: u64, den: u64) -> bool {
        (self.next_u64() % den) < num
    }

    fn choose<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.next_usize(items.len())]
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.next_usize(i + 1);
            items.swap(i, j);
        }
    }
}

// ============================================================================
// Storage sources, async executor, and pull / blocking / async drivers
// ============================================================================

#[derive(Clone)]
struct HintedSource {
    bytes: Bytes,
    hints: IoHints,
}

impl HintedSource {
    fn remote(bytes: Bytes) -> Self {
        Self {
            bytes,
            hints: IoHints::REMOTE,
        }
    }
}

impl ReadAt for HintedSource {
    fn size(&self) -> io::Result<u64> {
        Ok(self.bytes.len() as u64)
    }

    fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
        self.bytes.read_at(range)
    }

    fn hints(&self) -> IoHints {
        self.hints
    }
}

struct YieldingFuture<T> {
    remaining_pending: usize,
    value: Option<T>,
}

impl<T> Unpin for YieldingFuture<T> {}

impl<T> Future for YieldingFuture<T> {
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

#[derive(Clone)]
struct YieldingAsyncSource {
    bytes: Bytes,
    hints: IoHints,
    pending_polls: usize,
}

impl YieldingAsyncSource {
    fn remote(bytes: Bytes, pending_polls: usize) -> Self {
        Self {
            bytes,
            hints: IoHints::REMOTE,
            pending_polls,
        }
    }
}

impl AsyncReadAt for YieldingAsyncSource {
    fn size(&self) -> IoFuture<u64> {
        Box::pin(YieldingFuture {
            remaining_pending: self.pending_polls,
            value: Some(Ok(self.bytes.len() as u64)),
        })
    }

    fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
        Box::pin(YieldingFuture {
            remaining_pending: self.pending_polls,
            value: Some(self.bytes.read_at(range)),
        })
    }

    fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
        let size = self.bytes.len() as u64;
        let start = size.saturating_sub(len);
        Some(Box::pin(YieldingFuture {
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
    for _ in 0..200_000 {
        if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return out;
        }
    }
    panic!("yielding future failed to complete within poll budget");
}

fn drive_arrow_pull(scan: &mut ParquetScan, bytes: &Bytes) -> Vec<RecordBatch> {
    let mut out = Vec::new();
    let mut reqs = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(batch) => out.push(batch),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                assert!(!reqs.is_empty(), "NeedIo returned without pending requests");
                for req in std::mem::take(&mut reqs) {
                    let slice = bytes.slice(req.range.start as usize..req.range.end as usize);
                    scan.complete(req.id, slice).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    out
}

fn drive_arrow_blocking(scan: ParquetScan, bytes: Bytes) -> Vec<RecordBatch> {
    scan.into_reader(HintedSource::remote(bytes))
        .collect::<Result<_, _>>()
        .unwrap()
}

fn drive_arrow_async(scan: ParquetScan, bytes: Bytes) -> Vec<RecordBatch> {
    let mut reader = scan.into_async_reader(YieldingAsyncSource::remote(bytes, 1));
    let mut out = Vec::new();
    while let Some(batch) = block_on_yielding(reader.next_batch()).unwrap() {
        out.push(batch);
    }
    out
}

fn drive_native_pull(scan: &mut par1_reader::ParquetScan, bytes: &Bytes) -> Vec<IrBatch> {
    let mut out = Vec::new();
    let mut reqs = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(batch) => out.push(batch),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                assert!(!reqs.is_empty(), "NeedIo returned without pending requests");
                for req in std::mem::take(&mut reqs) {
                    let slice = bytes.slice(req.range.start as usize..req.range.end as usize);
                    scan.complete(req.id, slice).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    out
}

fn drive_native_blocking(scan: par1_reader::ParquetScan, bytes: Bytes) -> Vec<IrBatch> {
    scan.into_reader(HintedSource::remote(bytes))
        .collect::<Result<_, _>>()
        .unwrap()
}

fn drive_native_async(scan: par1_reader::ParquetScan, bytes: Bytes) -> Vec<IrBatch> {
    let mut reader = scan.into_async_reader(YieldingAsyncSource::remote(bytes, 1));
    let mut out = Vec::new();
    while let Some(batch) = block_on_yielding(reader.next_batch()).unwrap() {
        out.push(batch);
    }
    out
}

fn ir_batches_to_arrow(batches: Vec<IrBatch>) -> Vec<RecordBatch> {
    batches
        .into_iter()
        .map(|b| batch_to_arrow(b).unwrap())
        .collect()
}

/// Builds a sliced Arrow `BooleanBuffer` with non-zero bit offset surrounded by
/// alternating sentinel bits to catch any bit-offset bugs.
fn make_sliced_bool_buf(bits: &[bool], bit_offset: usize) -> BooleanBuffer {
    let trailing = 17usize;
    let mut padded = Vec::with_capacity(bit_offset + bits.len() + trailing);
    for i in 0..bit_offset {
        padded.push(i % 2 == 0);
    }
    padded.extend_from_slice(bits);
    for i in 0..trailing {
        padded.push(i % 2 == 1);
    }
    let sliced = BooleanBuffer::from(padded).slice(bit_offset, bits.len());
    assert_eq!(sliced.offset(), bit_offset);
    assert_eq!(sliced.len(), bits.len());
    sliced
}

/// Builds a sliced native `BitBuf` with non-zero bit offset surrounded by
/// alternating sentinel bits.
fn make_sliced_bit_buf(bits: &[bool], bit_offset: usize) -> BitBuf {
    let trailing = 19usize;
    let mut bb = BitBuilder::new(bit_offset + bits.len() + trailing);
    for i in 0..bit_offset {
        bb.append(i % 2 == 0);
    }
    for &b in bits {
        bb.append(b);
    }
    for i in 0..trailing {
        bb.append(i % 2 == 1);
    }
    let sliced = bb.finish_bit_buf().slice(bit_offset, bits.len()).unwrap();
    assert_eq!(sliced.len(), bits.len());
    sliced
}

/// Recursively verifies that no physical Arrow field (including nested struct,
/// list, and map descendants) carries any `parquet.virtual.*` extension
/// metadata.
fn assert_no_virtual_metadata_in_schema(schema: &Schema, context: &str) {
    fn check_field(field: &Field, path: &str, context: &str) {
        assert!(
            !is_virtual_column(field),
            "{context}: physical field `{path}` unexpectedly carries virtual extension metadata: {:?}",
            field.metadata()
        );
        match field.data_type() {
            DataType::Struct(children) => {
                for child in children {
                    check_field(child, &format!("{path}.{}", child.name()), context);
                }
            }
            DataType::List(item)
            | DataType::LargeList(item)
            | DataType::ListView(item)
            | DataType::LargeListView(item)
            | DataType::FixedSizeList(item, _) => {
                check_field(item, &format!("{path}[]"), context);
            }
            DataType::Map(entries, _) => {
                check_field(entries, &format!("{path}{{}}"), context);
            }
            _ => {}
        }
    }
    for field in schema.fields() {
        check_field(field, field.name(), context);
    }
}

/// Strips trailing virtual columns from an Arrow `RecordBatch`, returning only
/// the leading `phys_count` physical columns and their schema/metadata.
fn strip_arrow_virtuals(batch: &RecordBatch, phys_count: usize) -> RecordBatch {
    let schema = batch.schema();
    let phys_schema = Arc::new(Schema::new_with_metadata(
        schema.fields()[..phys_count].to_vec(),
        schema.metadata().clone(),
    ));
    if phys_count == 0 {
        RecordBatch::try_new_with_options(
            phys_schema,
            Vec::new(),
            &arrow_array::RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )
        .unwrap()
    } else {
        RecordBatch::try_new(phys_schema, batch.columns()[..phys_count].to_vec()).unwrap()
    }
}

/// Strips trailing virtual columns from a native `IrBatch`, returning only the
/// leading `phys_count` physical columns and their schema/metadata.
fn strip_ir_virtuals(batch: &IrBatch, phys_count: usize) -> IrBatch {
    let schema = batch.schema();
    let phys_schema = Arc::new(IrSchema::new_with_metadata(
        schema.fields()[..phys_count].to_vec(),
        schema.metadata().clone(),
    ));
    IrBatch::try_new(
        phys_schema,
        batch.columns()[..phys_count].to_vec(),
        batch.num_rows(),
    )
    .unwrap()
}

// ============================================================================
// Fixtures
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct MatrixRow {
    id: i64,
    grp: i64,
    score: Option<i64>,
    bloom_key: i64,
    dict_tag: Option<String>,
    plain_note: Option<String>,
    meta: Option<(i32, Option<String>)>,
    file_row: i64,
    rg_idx: usize,
}

struct MatrixFixture {
    bytes: Bytes,
    rg_sizes: Vec<usize>,
    rg_offsets: Vec<usize>,
    rows: Vec<MatrixRow>,
}

/// Multi-row-group Parquet file with:
/// - Caller-supplied RG sizes (including genuine 0-row RGs)
/// - Flat PLAIN, nullable, dictionary, and Bloom-filter columns
/// - Nested nullable `meta: Struct { weight: Int32 (non-null), tag: Utf8 (nullable) }`
/// - Page-level statistics (`ColumnIndex` + `OffsetIndex`, <= 6 rows/page)
fn build_matrix_fixture(rg_sizes: &[usize]) -> MatrixFixture {
    let pq_schema = Arc::new(
        parse_message_type(
            "message root {
                REQUIRED INT64 id;
                REQUIRED INT64 grp;
                OPTIONAL INT64 score;
                REQUIRED INT64 bloom_key;
                OPTIONAL BYTE_ARRAY dict_tag (UTF8);
                OPTIONAL BYTE_ARRAY plain_note (UTF8);
                OPTIONAL group meta {
                    REQUIRED INT32 weight;
                    OPTIONAL BYTE_ARRAY tag (UTF8);
                }
            }",
        )
        .unwrap(),
    );

    let props = Arc::new(
        WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_data_page_row_count_limit(6)
            .set_write_batch_size(4)
            .set_column_dictionary_enabled("id".into(), false)
            .set_column_dictionary_enabled("grp".into(), false)
            .set_column_dictionary_enabled("score".into(), false)
            .set_column_dictionary_enabled("bloom_key".into(), false)
            .set_column_bloom_filter_enabled("bloom_key".into(), true)
            .set_column_dictionary_enabled("dict_tag".into(), true)
            .set_column_dictionary_enabled("plain_note".into(), false)
            .set_column_dictionary_enabled(
                ColumnPath::new(vec!["meta".to_owned(), "weight".to_owned()]),
                false,
            )
            .set_column_dictionary_enabled(
                ColumnPath::new(vec!["meta".to_owned(), "tag".to_owned()]),
                false,
            )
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
        let mut meta_weight_vals = Vec::new();
        let mut meta_weight_defs = Vec::with_capacity(count);
        let mut meta_tag_vals = Vec::new();
        let mut meta_tag_defs = Vec::with_capacity(count);

        for local in 0..count {
            let id = file_row * 10 + (local as i64 % 3);
            let grp = (rg_idx as i64) * 1000 + local as i64;
            let score = if (file_row + local as i64) % 5 == 0 {
                None
            } else {
                Some(((file_row * 7 + rg_idx as i64 * 11) % 37) - 18)
            };
            let bloom_key = if local == 0 {
                0
            } else if local + 1 == count {
                1000
            } else if rg_idx % 2 == 0 && local == count / 2 {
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
                2 => Some(format!("rg{rg_idx}-caf\u{00e9}-{local}")),
                3 => Some(format!("hit-{rg_idx}-{local:02}")),
                4 => Some(format!("pad-{local:02}-{}", "x".repeat((local % 4) * 6))),
                _ => Some(format!("tail-{rg_idx}-{local}")),
            };
            let meta = if (file_row + local as i64) % 4 == 0 {
                None
            } else {
                let w = ((rg_idx as i32) * 100) + (local as i32 * 3) - 10;
                let t = if local % 3 == 0 {
                    None
                } else {
                    Some(format!("m{rg_idx}-{local}"))
                };
                Some((w, t))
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
            if let Some((w, ref mt)) = meta {
                meta_weight_vals.push(w);
                meta_weight_defs.push(1i16);
                if let Some(s) = mt {
                    meta_tag_vals.push(ByteArray::from(s.as_str()));
                    meta_tag_defs.push(2i16);
                } else {
                    meta_tag_defs.push(1i16);
                }
            } else {
                meta_weight_defs.push(0i16);
                meta_tag_defs.push(0i16);
            }

            rows.push(MatrixRow {
                id,
                grp,
                score,
                bloom_key,
                dict_tag,
                plain_note,
                meta,
                file_row,
                rg_idx,
            });
            file_row += 1;
        }

        let mut rg_writer = writer.next_row_group().unwrap();
        {
            let mut c = rg_writer.next_column().unwrap().unwrap();
            c.typed::<PqInt64Type>()
                .write_batch(&ids, None, None)
                .unwrap();
            c.close().unwrap();
        }
        {
            let mut c = rg_writer.next_column().unwrap().unwrap();
            c.typed::<PqInt64Type>()
                .write_batch(&grps, None, None)
                .unwrap();
            c.close().unwrap();
        }
        {
            let mut c = rg_writer.next_column().unwrap().unwrap();
            c.typed::<PqInt64Type>()
                .write_batch(&score_vals, Some(&score_defs), None)
                .unwrap();
            c.close().unwrap();
        }
        {
            let mut c = rg_writer.next_column().unwrap().unwrap();
            c.typed::<PqInt64Type>()
                .write_batch(&bloom_keys, None, None)
                .unwrap();
            c.close().unwrap();
        }
        {
            let mut c = rg_writer.next_column().unwrap().unwrap();
            c.typed::<ByteArrayType>()
                .write_batch(&tag_vals, Some(&tag_defs), None)
                .unwrap();
            c.close().unwrap();
        }
        {
            let mut c = rg_writer.next_column().unwrap().unwrap();
            c.typed::<ByteArrayType>()
                .write_batch(&note_vals, Some(&note_defs), None)
                .unwrap();
            c.close().unwrap();
        }
        {
            let mut c = rg_writer.next_column().unwrap().unwrap();
            c.typed::<PqInt32Type>()
                .write_batch(&meta_weight_vals, Some(&meta_weight_defs), None)
                .unwrap();
            c.close().unwrap();
        }
        {
            let mut c = rg_writer.next_column().unwrap().unwrap();
            c.typed::<ByteArrayType>()
                .write_batch(&meta_tag_vals, Some(&meta_tag_defs), None)
                .unwrap();
            c.close().unwrap();
        }
        rg_writer.close().unwrap();
    }
    writer.close().unwrap();

    let bytes = Bytes::from(out);
    let pf = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    assert_eq!(pf.num_row_groups(), rg_sizes.len());
    assert_eq!(pf.num_rows() as usize, rows.len());
    let pi = pf.page_index().expect("page index must be loaded");
    for (rg_idx, &count) in rg_sizes.iter().enumerate() {
        assert_eq!(pf.row_group(rg_idx).unwrap().num_rows() as usize, count);
        if count >= 12 {
            assert!(
                pi.offset_index(rg_idx, 0).unwrap().page_locations().len() >= 2,
                "RG {rg_idx} should span multiple pages"
            );
        }
    }

    MatrixFixture {
        bytes,
        rg_sizes: rg_sizes.to_vec(),
        rg_offsets,
        rows,
    }
}

/// Builds a rich multi-RG Parquet file carrying Thrift `PARQUET:field_id`,
/// custom field/schema metadata, `Utf8View`, `Dictionary(Int32, Utf8)`,
/// `FixedSizeBinary(16)` with `arrow.uuid`, `Float64` (`-0.0`, `+0.0`, `NaN`),
/// nested `Struct`, nested `List<Struct>`, and nested `Map<Utf8, Int64>`.
fn build_rich_metadata_fixture(skip_arrow_metadata: bool, include_field_ids: bool) -> Bytes {
    let with_meta = |mut f: Field, fid: &str, custom: Option<(&str, &str)>| -> Field {
        let mut m = HashMap::new();
        if include_field_ids {
            m.insert("PARQUET:field_id".to_owned(), fid.to_owned());
        }
        if let Some((k, v)) = custom {
            m.insert(k.to_owned(), v.to_owned());
        }
        if !m.is_empty() {
            f = f.with_metadata(m);
        }
        f
    };

    let mut uuid_meta = HashMap::new();
    if include_field_ids {
        uuid_meta.insert("PARQUET:field_id".to_owned(), "4".to_owned());
    }
    if !skip_arrow_metadata {
        uuid_meta.insert("ARROW:extension:name".to_owned(), "arrow.uuid".to_owned());
        uuid_meta.insert("ARROW:extension:metadata".to_owned(), String::new());
    }
    uuid_meta.insert("col.kind".to_owned(), "entity_uuid".to_owned());

    let profile_fields = Fields::from(vec![
        with_meta(
            Field::new("score", DataType::Int64, false),
            "11",
            Some(("child.doc", "profile_score")),
        ),
        with_meta(
            Field::new("label", DataType::Utf8View, true),
            "12",
            Some(("child.doc", "profile_label")),
        ),
    ]);

    let item_struct_fields = Fields::from(vec![
        with_meta(
            Field::new("k", DataType::Utf8, false),
            "22",
            Some(("item.key", "k_meta")),
        ),
        with_meta(
            Field::new("v", DataType::Int32, true),
            "23",
            Some(("item.val", "v_meta")),
        ),
    ]);
    let list_item_field = Arc::new(with_meta(
        Field::new(
            "element",
            DataType::Struct(item_struct_fields.clone()),
            true,
        ),
        "21",
        Some(("list.elem", "el_meta")),
    ));

    let map_key_field = Arc::new(with_meta(
        Field::new("key", DataType::Utf8, false),
        "32",
        Some(("map.k", "mk")),
    ));
    let map_val_field = Arc::new(with_meta(
        Field::new("value", DataType::Int64, true),
        "33",
        Some(("map.v", "mv")),
    ));
    let map_entries_fields = Fields::from(vec![map_key_field, map_val_field]);
    let map_entries_field = Arc::new(with_meta(
        Field::new(
            "entries",
            DataType::Struct(map_entries_fields.clone()),
            false,
        ),
        "31",
        Some(("map.entries", "me")),
    ));

    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            with_meta(
                Field::new("id", DataType::Int64, false),
                "1",
                Some(("col.doc", "primary_id")),
            ),
            with_meta(
                Field::new("name", DataType::Utf8View, true),
                "2",
                Some(("col.doc", "display_name")),
            ),
            with_meta(
                Field::new(
                    "dict_tag",
                    DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                    true,
                ),
                "3",
                Some(("col.doc", "category")),
            ),
            Field::new("uuid_col", DataType::FixedSizeBinary(16), true).with_metadata(uuid_meta),
            with_meta(
                Field::new("metric", DataType::Float64, true),
                "5",
                Some(("col.unit", "ratio")),
            ),
            with_meta(
                Field::new("profile", DataType::Struct(profile_fields.clone()), true),
                "10",
                Some(("struct.doc", "user_profile")),
            ),
            with_meta(
                Field::new("items", DataType::List(Arc::clone(&list_item_field)), true),
                "20",
                Some(("list.doc", "line_items")),
            ),
            with_meta(
                Field::new(
                    "attrs",
                    DataType::Map(Arc::clone(&map_entries_field), false),
                    true,
                ),
                "30",
                Some(("map.doc", "attributes")),
            ),
        ],
        HashMap::from([
            ("table.owner".to_owned(), "par1_tests".to_owned()),
            ("schema.rev".to_owned(), "v2".to_owned()),
        ]),
    ));

    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(6)
        .set_write_batch_size(4)
        .build();
    let writer_opts = ArrowWriterOptions::new()
        .with_properties(props)
        .with_skip_arrow_metadata(skip_arrow_metadata);

    let mut out = Vec::new();
    let mut writer =
        ArrowWriter::try_new_with_options(&mut out, Arc::clone(&schema), writer_opts).unwrap();

    let rg_sizes = [11usize, 13, 9];
    let mut global_row = 0usize;
    for (rg_idx, &n) in rg_sizes.iter().enumerate() {
        let mut ids = Vec::with_capacity(n);
        let mut names: Vec<Option<String>> = Vec::with_capacity(n);
        let mut dict_keys: Vec<Option<i32>> = Vec::with_capacity(n);
        let mut uuid_builder = FixedSizeBinaryBuilder::with_capacity(n, 16);
        let mut metrics: Vec<Option<f64>> = Vec::with_capacity(n);

        let mut prof_scores = Vec::with_capacity(n);
        let mut prof_labels: Vec<Option<String>> = Vec::with_capacity(n);
        let mut prof_valid = Vec::with_capacity(n);

        let mut list_offsets = Vec::with_capacity(n + 1);
        list_offsets.push(0i32);
        let mut list_valid = Vec::with_capacity(n);
        let mut item_ks: Vec<String> = Vec::new();
        let mut item_vs: Vec<Option<i32>> = Vec::new();
        let mut item_valid: Vec<bool> = Vec::new();

        let mut map_offsets = Vec::with_capacity(n + 1);
        map_offsets.push(0i32);
        let mut map_valid = Vec::with_capacity(n);
        let mut map_ks: Vec<String> = Vec::new();
        let mut map_vs: Vec<Option<i64>> = Vec::new();

        for local in 0..n {
            let g = global_row;
            ids.push((g as i64) * 10 + rg_idx as i64);
            names.push(if g.is_multiple_of(4) {
                None
            } else if g % 4 == 1 {
                Some(format!("short-{g}"))
            } else {
                Some(format!(
                    "long-view-payload-rg{rg_idx}-row{g:03}-caf\u{00e9}"
                ))
            });
            dict_keys.push(if g.is_multiple_of(5) {
                None
            } else {
                Some((g % 3) as i32)
            });
            if g.is_multiple_of(3) {
                uuid_builder.append_null();
            } else {
                let mut u = [0u8; 16];
                u[0] = rg_idx as u8;
                u[1] = local as u8;
                u[15] = (g & 0xff) as u8;
                uuid_builder.append_value(u).unwrap();
            }
            metrics.push(match g % 6 {
                0 => None,
                1 => Some(-0.0f64),
                2 => Some(0.0f64),
                3 => Some(f64::NAN),
                4 => Some((g as f64) * 0.25),
                _ => Some(-((g as f64) + 1.5)),
            });

            if g % 5 == 2 {
                prof_valid.push(false);
                prof_scores.push(0);
                prof_labels.push(None);
            } else {
                prof_valid.push(true);
                prof_scores.push((g as i64) * 3 - 5);
                prof_labels.push(if local % 2 == 0 {
                    Some(format!("prof-rg{rg_idx}-{local:02}-longstring"))
                } else {
                    None
                });
            }

            if g % 4 == 3 {
                list_valid.push(false);
            } else {
                list_valid.push(true);
                let len = local % 3;
                for j in 0..len {
                    if j == 1 && local % 2 == 1 {
                        item_valid.push(false);
                        item_ks.push(String::new());
                        item_vs.push(None);
                    } else {
                        item_valid.push(true);
                        item_ks.push(format!("k{rg_idx}_{local}_{j}"));
                        item_vs.push((j % 2 == 0).then_some((g * 10 + j) as i32));
                    }
                }
            }
            list_offsets.push(item_ks.len() as i32);

            if g % 5 == 4 {
                map_valid.push(false);
            } else {
                map_valid.push(true);
                let len = (local + 1) % 3;
                for j in 0..len {
                    map_ks.push(format!("a{j}"));
                    map_vs.push((j != 1).then_some((g as i64) * 100 + j as i64));
                }
            }
            map_offsets.push(map_ks.len() as i32);

            global_row += 1;
        }

        let dict_values = Arc::new(StringArray::from(vec!["red", "green", "blue"]));
        let dict_arr =
            DictionaryArray::<Int32Type>::try_new(Int32Array::from(dict_keys), dict_values)
                .unwrap();

        let profile_arr = StructArray::try_new(
            profile_fields.clone(),
            vec![
                Arc::new(Int64Array::from(prof_scores)),
                Arc::new(StringViewArray::from(prof_labels)),
            ],
            Some(NullBuffer::from(prof_valid)),
        )
        .unwrap();

        let item_struct = StructArray::try_new(
            item_struct_fields.clone(),
            vec![
                Arc::new(StringArray::from(item_ks)),
                Arc::new(Int32Array::from(item_vs)),
            ],
            Some(NullBuffer::from(item_valid)),
        )
        .unwrap();
        let list_arr = ListArray::try_new(
            Arc::clone(&list_item_field),
            OffsetBuffer::new(list_offsets.into()),
            Arc::new(item_struct),
            Some(NullBuffer::from(list_valid)),
        )
        .unwrap();

        let map_entries = StructArray::try_new(
            map_entries_fields.clone(),
            vec![
                Arc::new(StringArray::from(map_ks)),
                Arc::new(Int64Array::from(map_vs)),
            ],
            None,
        )
        .unwrap();
        let map_arr = MapArray::try_new(
            Arc::clone(&map_entries_field),
            OffsetBuffer::new(map_offsets.into()),
            map_entries,
            Some(NullBuffer::from(map_valid)),
            false,
        )
        .unwrap();

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringViewArray::from(names)),
                Arc::new(dict_arr),
                Arc::new(uuid_builder.finish()),
                Arc::new(Float64Array::from(metrics)),
                Arc::new(profile_arr),
                Arc::new(list_arr),
                Arc::new(map_arr),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    Bytes::from(out)
}

// ============================================================================
// Reusable dynamic and opaque filter implementations (Arrow + Native)
// ============================================================================

struct StaticDynamicFilter {
    pred: Option<ValuePredicate>,
    generation: AtomicU64,
}

impl StaticDynamicFilter {
    fn new(pred: Option<ValuePredicate>) -> Arc<Self> {
        Arc::new(Self {
            pred,
            generation: AtomicU64::new(1),
        })
    }
}

impl DynamicPredicateSource for StaticDynamicFilter {
    fn snapshot(&self) -> par1_arrow::reader::PredicateSnapshot {
        par1_arrow::reader::PredicateSnapshot::new(
            self.generation.load(Ordering::Acquire),
            self.pred.clone(),
        )
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
}

struct ModArrayFilter {
    modulus: i64,
    remainder: i64,
    passes_null: bool,
}

impl ColumnFilter for ModArrayFilter {
    fn filter(&self, values: &dyn Array) -> par1_arrow::reader::Result<BooleanArray> {
        let arr = values.as_primitive::<Int64Type>();
        Ok(BooleanArray::from_iter((0..arr.len()).map(|i| {
            if arr.is_null(i) {
                Some(self.passes_null)
            } else {
                Some(arr.value(i).rem_euclid(self.modulus) == self.remainder)
            }
        })))
    }

    fn passes_null(&self) -> bool {
        self.passes_null
    }
}

struct NativeModColumnFilter {
    modulus: i64,
    remainder: i64,
    passes_null: bool,
}

impl par1_reader::ColumnFilter for NativeModColumnFilter {
    fn filter(&self, column: &IrColumn, _ty: &IrType) -> par1_format::errors::Result<BitBuf> {
        let vals = column.as_scalar_slice::<i64>().unwrap();
        let mut bb = BitBuilder::new(column.len());
        for (i, &v) in vals.iter().enumerate() {
            if !column.is_valid(i) {
                bb.append(self.passes_null);
            } else {
                bb.append(v.rem_euclid(self.modulus) == self.remainder);
            }
        }
        Ok(bb.finish_bit_buf())
    }

    fn passes_null(&self) -> bool {
        self.passes_null
    }
}

struct ArrowIdPlusRnBatchFilter {
    modulus: i64,
}

impl par1_arrow::reader::BatchFilter for ArrowIdPlusRnBatchFilter {
    fn filter(&self, batch: &RecordBatch) -> par1_arrow::reader::Result<BooleanArray> {
        let ids = batch.column(0).as_primitive::<Int64Type>();
        let rns = batch.column(1).as_primitive::<Int64Type>();
        Ok(BooleanArray::from_iter((0..batch.num_rows()).map(|i| {
            Some((ids.value(i) + rns.value(i)).rem_euclid(self.modulus) != 0)
        })))
    }
}

struct NativeIdPlusRnBatchFilter {
    modulus: i64,
}

impl par1_reader::BatchFilter for NativeIdPlusRnBatchFilter {
    fn filter(&self, batch: &IrBatch) -> par1_format::errors::Result<BitBuf> {
        let ids = batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
        let rns = batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
        let mut bb = BitBuilder::new(batch.num_rows());
        for (&id, &rn) in ids.iter().zip(rns) {
            bb.append((id + rn).rem_euclid(self.modulus) != 0);
        }
        Ok(bb.finish_bit_buf())
    }
}

// ============================================================================
// Invariant 1: Plan mutation equivalence
// ============================================================================

#[test]
fn plan_mutation_equivalence_arrow_and_native() {
    let fixture = build_matrix_fixture(&[17, 0, 23, 19, 15]);
    let dyn_rn = StaticDynamicFilter::new(Some(ValuePredicate::Range {
        lower: Some((ScalarValue::Int64(10), true)),
        upper: Some((ScalarValue::Int64(65), true)),
    }));
    let dyn_rg = StaticDynamicFilter::new(Some(ValuePredicate::In(
        vec![
            ScalarValue::Int64(0),
            ScalarValue::Int64(2),
            ScalarValue::Int64(3),
        ]
        .into(),
    )));

    for footer_mode in [FooterMode::Eager, FooterMode::Lazy] {
        let open_arrow = OpenOptions::new()
            .with_footer_mode(footer_mode)
            .with_page_index(PageIndexPolicy::Required);
        let pf_arrow = ParquetFile::open(&fixture.bytes, open_arrow).unwrap();

        let open_native = par1_reader::OpenOptions::new()
            .with_footer_mode(footer_mode)
            .with_page_index(PageIndexPolicy::Required);
        let pf_native = par1_reader::ParquetFile::open(&fixture.bytes, open_native).unwrap();

        for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
            for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
                for with_vcols in [false, true] {
                    // Build matching Arrow & Native ScanOptions with physical
                    // predicates, virtual predicates, dynamic virtual filters,
                    // opaque physical + virtual callbacks, and optional
                    // materialized virtual columns.
                    let make_arrow_opts = |rows: Rows| {
                        let mut opts = ScanOptions::new()
                            .with_columns(Columns::names(["id", "score", "dict_tag", "meta"]))
                            .with_rows(rows)
                            .with_pruning(pruning)
                            .with_fetch_policy(policy)
                            .with_io_hints(IoHints::REMOTE)
                            .with_batch_size(5)
                            .with_filter(col("grp").ge(5i64))
                            .with_filter(
                                col("dict_tag").is_in(["alpha", "beta", "gamma"]).or_null(),
                            )
                            .with_filter(row_number().between(4i64, 68i64))
                            .with_filter(ScanFilter::dynamic(
                                row_number(),
                                Arc::clone(&dyn_rn) as Arc<dyn DynamicPredicateSource>,
                            ))
                            .with_filter(ScanFilter::dynamic(
                                row_group_index(),
                                Arc::clone(&dyn_rg) as Arc<dyn DynamicPredicateSource>,
                            ))
                            .with_filter(ScanFilter::Column {
                                column: col("score"),
                                filter: Arc::new(ModArrayFilter {
                                    modulus: 2,
                                    remainder: 0,
                                    passes_null: true,
                                }),
                            })
                            .with_filter(ScanFilter::Column {
                                column: row_number(),
                                filter: Arc::new(ModArrayFilter {
                                    modulus: 3,
                                    remainder: 1,
                                    passes_null: false,
                                }),
                            })
                            .with_filter(ScanFilter::Batch {
                                columns: Columns::selectors([col("id"), row_number()]),
                                filter: Arc::new(ArrowIdPlusRnBatchFilter { modulus: 5 }),
                            });
                        if with_vcols {
                            opts = opts
                                .with_virtual_columns(vec![
                                    VirtualColumn::row_number_with_offset("rn_shifted", 1000),
                                    VirtualColumn::row_group_index("rg_out"),
                                ])
                                .with_filter(col("rn_shifted").le(1060i64));
                        }
                        opts
                    };

                    let make_native_opts = |rows: par1_reader::Rows| {
                        let mut opts = par1_reader::ScanOptions::new()
                            .with_columns(Columns::names(["id", "score", "dict_tag", "meta"]))
                            .with_rows(rows)
                            .with_pruning(pruning)
                            .with_fetch_policy(policy)
                            .with_io_hints(IoHints::REMOTE)
                            .with_batch_size(5)
                            .with_filter(col("grp").ge(5i64))
                            .with_filter(
                                col("dict_tag").is_in(["alpha", "beta", "gamma"]).or_null(),
                            )
                            .with_filter(row_number().between(4i64, 68i64))
                            .with_filter(par1_reader::ScanFilter::dynamic(
                                row_number(),
                                Arc::clone(&dyn_rn) as Arc<dyn DynamicPredicateSource>,
                            ))
                            .with_filter(par1_reader::ScanFilter::dynamic(
                                row_group_index(),
                                Arc::clone(&dyn_rg) as Arc<dyn DynamicPredicateSource>,
                            ))
                            .with_filter(par1_reader::ScanFilter::Column {
                                column: col("score"),
                                filter: Arc::new(NativeModColumnFilter {
                                    modulus: 2,
                                    remainder: 0,
                                    passes_null: true,
                                }),
                            })
                            .with_filter(par1_reader::ScanFilter::Column {
                                column: row_number(),
                                filter: Arc::new(NativeModColumnFilter {
                                    modulus: 3,
                                    remainder: 1,
                                    passes_null: false,
                                }),
                            })
                            .with_filter(par1_reader::ScanFilter::Batch {
                                columns: Columns::selectors([col("id"), row_number()]),
                                filter: Arc::new(NativeIdPlusRnBatchFilter { modulus: 5 }),
                            });
                        if with_vcols {
                            opts = opts
                                .with_virtual_columns(vec![
                                    par1_reader::VirtualColumn::row_number_with_offset(
                                        "rn_shifted",
                                        1000,
                                    ),
                                    par1_reader::VirtualColumn::row_group_index("rg_out"),
                                ])
                                .with_filter(col("rn_shifted").le(1060i64));
                        }
                        opts
                    };

                    // Duplicate, reordered plan including the empty RG 1: [3, 0, 3, 2, 1, 4].
                    let plan_rgs = [3usize, 0, 3, 2, 1, 4];
                    let toggle_rgs = [3usize, 2, 4];

                    let arrow_plan = |all_filtered: bool| {
                        let mut b = Rows::builder();
                        for &rg in &plan_rgs {
                            if all_filtered || !toggle_rgs.contains(&rg) {
                                b.push_row_group(rg, ..);
                            } else {
                                b.push_row_group_unfiltered(rg, ..);
                            }
                        }
                        b.build()
                    };
                    let native_plan = |all_filtered: bool| {
                        let mut b = par1_reader::Rows::builder();
                        for &rg in &plan_rgs {
                            if all_filtered || !toggle_rgs.contains(&rg) {
                                b.push_row_group(rg, ..);
                            } else {
                                b.push_row_group_unfiltered(rg, ..);
                            }
                        }
                        b.build()
                    };

                    let ctx = format!(
                        "footer={footer_mode:?} pruning={pruning:?} policy={policy:?} vcols={with_vcols}"
                    );

                    // 1a. Arrow: filtered from start == row_group_unfiltered -> enable(true)
                    let mut arrow_filt_ref =
                        pf_arrow.scan(make_arrow_opts(arrow_plan(true))).unwrap();
                    let arrow_filt_range = arrow_filt_ref.planned_row_range().unwrap();
                    let arrow_filt_pull = drive_arrow_pull(&mut arrow_filt_ref, &fixture.bytes);

                    let mut arrow_enable_pull_scan =
                        pf_arrow.scan(make_arrow_opts(arrow_plan(false))).unwrap();
                    let arrow_unfilt_range_before =
                        arrow_enable_pull_scan.planned_row_range().unwrap();
                    for &rg in &toggle_rgs {
                        assert!(
                            arrow_enable_pull_scan.set_row_group_filter_enabled(rg, true),
                            "{ctx}: expected enable({rg}) to change plan"
                        );
                    }
                    assert_eq!(
                        arrow_enable_pull_scan.planned_row_range().unwrap(),
                        arrow_filt_range,
                        "{ctx}: planned_row_range after enabling filters must match filtered-from-start"
                    );
                    let arrow_enable_pull =
                        drive_arrow_pull(&mut arrow_enable_pull_scan, &fixture.bytes);
                    assert_batches_eq_exact(&arrow_enable_pull, &arrow_filt_pull, &ctx);

                    let mut arrow_enable_blocking_scan =
                        pf_arrow.scan(make_arrow_opts(arrow_plan(false))).unwrap();
                    for &rg in &toggle_rgs {
                        assert!(arrow_enable_blocking_scan.set_row_group_filter_enabled(rg, true));
                    }
                    let arrow_enable_blocking =
                        drive_arrow_blocking(arrow_enable_blocking_scan, fixture.bytes.clone());
                    assert_batches_eq_exact(&arrow_enable_blocking, &arrow_filt_pull, &ctx);

                    let mut arrow_enable_async_scan =
                        pf_arrow.scan(make_arrow_opts(arrow_plan(false))).unwrap();
                    for &rg in &toggle_rgs {
                        assert!(arrow_enable_async_scan.set_row_group_filter_enabled(rg, true));
                    }
                    let arrow_enable_async =
                        drive_arrow_async(arrow_enable_async_scan, fixture.bytes.clone());
                    assert_batches_eq_exact(&arrow_enable_async, &arrow_filt_pull, &ctx);

                    // 1b. Arrow: unfiltered from start == filtered -> disable(false)
                    let mut arrow_unfilt_ref =
                        pf_arrow.scan(make_arrow_opts(arrow_plan(false))).unwrap();
                    assert_eq!(
                        arrow_unfilt_ref.planned_row_range().unwrap(),
                        arrow_unfilt_range_before,
                        "{ctx}: unfiltered-from-start planned_row_range mismatch"
                    );
                    let arrow_unfilt_pull = drive_arrow_pull(&mut arrow_unfilt_ref, &fixture.bytes);

                    let mut arrow_disable_pull_scan =
                        pf_arrow.scan(make_arrow_opts(arrow_plan(true))).unwrap();
                    assert_eq!(
                        arrow_disable_pull_scan.planned_row_range().unwrap(),
                        arrow_filt_range
                    );
                    for &rg in &toggle_rgs {
                        assert!(
                            arrow_disable_pull_scan.set_row_group_filter_enabled(rg, false),
                            "{ctx}: expected disable({rg}) to change plan"
                        );
                    }
                    assert_eq!(
                        arrow_disable_pull_scan.planned_row_range().unwrap(),
                        arrow_unfilt_range_before,
                        "{ctx}: planned_row_range after disabling filters must match unfiltered-from-start"
                    );
                    let arrow_disable_pull =
                        drive_arrow_pull(&mut arrow_disable_pull_scan, &fixture.bytes);
                    assert_batches_eq_exact(&arrow_disable_pull, &arrow_unfilt_pull, &ctx);

                    let mut arrow_disable_blocking_scan =
                        pf_arrow.scan(make_arrow_opts(arrow_plan(true))).unwrap();
                    for &rg in &toggle_rgs {
                        assert!(
                            arrow_disable_blocking_scan.set_row_group_filter_enabled(rg, false)
                        );
                    }
                    let arrow_disable_blocking =
                        drive_arrow_blocking(arrow_disable_blocking_scan, fixture.bytes.clone());
                    assert_batches_eq_exact(&arrow_disable_blocking, &arrow_unfilt_pull, &ctx);

                    let mut arrow_disable_async_scan =
                        pf_arrow.scan(make_arrow_opts(arrow_plan(true))).unwrap();
                    for &rg in &toggle_rgs {
                        assert!(arrow_disable_async_scan.set_row_group_filter_enabled(rg, false));
                    }
                    let arrow_disable_async =
                        drive_arrow_async(arrow_disable_async_scan, fixture.bytes.clone());
                    assert_batches_eq_exact(&arrow_disable_async, &arrow_unfilt_pull, &ctx);

                    // 1c. Native pull / blocking / async parity for both directions.
                    let mut nat_enable_pull_scan = pf_native
                        .scan(make_native_opts(native_plan(false)))
                        .unwrap();
                    assert_eq!(
                        nat_enable_pull_scan.planned_row_range().unwrap(),
                        arrow_unfilt_range_before
                    );
                    for &rg in &toggle_rgs {
                        assert!(nat_enable_pull_scan.set_row_group_filter_enabled(rg, true));
                    }
                    assert_eq!(
                        nat_enable_pull_scan.planned_row_range().unwrap(),
                        arrow_filt_range
                    );
                    let nat_enable_pull = ir_batches_to_arrow(drive_native_pull(
                        &mut nat_enable_pull_scan,
                        &fixture.bytes,
                    ));
                    assert_batches_eq_exact(&nat_enable_pull, &arrow_filt_pull, &ctx);

                    let mut nat_enable_blocking_scan = pf_native
                        .scan(make_native_opts(native_plan(false)))
                        .unwrap();
                    for &rg in &toggle_rgs {
                        assert!(nat_enable_blocking_scan.set_row_group_filter_enabled(rg, true));
                    }
                    let nat_enable_blocking = ir_batches_to_arrow(drive_native_blocking(
                        nat_enable_blocking_scan,
                        fixture.bytes.clone(),
                    ));
                    assert_batches_eq_exact(&nat_enable_blocking, &arrow_filt_pull, &ctx);

                    let mut nat_enable_async_scan = pf_native
                        .scan(make_native_opts(native_plan(false)))
                        .unwrap();
                    for &rg in &toggle_rgs {
                        assert!(nat_enable_async_scan.set_row_group_filter_enabled(rg, true));
                    }
                    let nat_enable_async = ir_batches_to_arrow(drive_native_async(
                        nat_enable_async_scan,
                        fixture.bytes.clone(),
                    ));
                    assert_batches_eq_exact(&nat_enable_async, &arrow_filt_pull, &ctx);

                    let mut nat_disable_pull_scan =
                        pf_native.scan(make_native_opts(native_plan(true))).unwrap();
                    for &rg in &toggle_rgs {
                        assert!(nat_disable_pull_scan.set_row_group_filter_enabled(rg, false));
                    }
                    assert_eq!(
                        nat_disable_pull_scan.planned_row_range().unwrap(),
                        arrow_unfilt_range_before
                    );
                    let nat_disable_pull = ir_batches_to_arrow(drive_native_pull(
                        &mut nat_disable_pull_scan,
                        &fixture.bytes,
                    ));
                    assert_batches_eq_exact(&nat_disable_pull, &arrow_unfilt_pull, &ctx);

                    let mut nat_disable_blocking_scan =
                        pf_native.scan(make_native_opts(native_plan(true))).unwrap();
                    for &rg in &toggle_rgs {
                        assert!(nat_disable_blocking_scan.set_row_group_filter_enabled(rg, false));
                    }
                    let nat_disable_blocking = ir_batches_to_arrow(drive_native_blocking(
                        nat_disable_blocking_scan,
                        fixture.bytes.clone(),
                    ));
                    assert_batches_eq_exact(&nat_disable_blocking, &arrow_unfilt_pull, &ctx);

                    let mut nat_disable_async_scan =
                        pf_native.scan(make_native_opts(native_plan(true))).unwrap();
                    for &rg in &toggle_rgs {
                        assert!(nat_disable_async_scan.set_row_group_filter_enabled(rg, false));
                    }
                    let nat_disable_async = ir_batches_to_arrow(drive_native_async(
                        nat_disable_async_scan,
                        fixture.bytes.clone(),
                    ));
                    assert_batches_eq_exact(&nat_disable_async, &arrow_unfilt_pull, &ctx);
                }
            }
        }
    }

    // 1d. Mid-scan boundary mutation on a duplicate-RG plan `[2, 0, 2, 3]`:
    //     let first occurrence of RG 2 run filtered, then at RG boundary
    //     (before RG 0 and second RG 2 start) disable filters on RG 2 and
    //     enable filters on RG 3. Output must equal the equivalent static plan.
    let pf = ParquetFile::open(
        &fixture.bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let static_mid_rows = Rows::builder()
        .row_group(2, ..)
        .row_group(0, ..)
        .row_group_unfiltered(2, ..)
        .row_group(3, ..)
        .build();
    let initial_mid_rows = Rows::builder()
        .row_group(2, ..)
        .row_group(0, ..)
        .row_group(2, ..)
        .row_group_unfiltered(3, ..)
        .build();
    let mid_opts = |rows: Rows| {
        ScanOptions::new()
            .with_columns(Columns::names(["id", "dict_tag"]))
            .with_virtual_columns(vec![
                VirtualColumn::row_number("rn"),
                VirtualColumn::row_group_index("rg"),
            ])
            .with_rows(rows)
            .with_filter(col("grp").ge(2005i64))
            .with_filter(row_number().le(55i64))
            .with_batch_size(4)
            .with_offset(2)
            .with_limit(20)
    };
    let expected_mid = drive_arrow_blocking(
        pf.scan(mid_opts(static_mid_rows)).unwrap(),
        fixture.bytes.clone(),
    );

    let mut mid_scan = pf.scan(mid_opts(initial_mid_rows)).unwrap();
    let mut mutated = false;
    let mut got_mid = Vec::new();
    let mut reqs = Vec::new();
    loop {
        if !mutated
            && mid_scan.is_at_row_group_boundary()
            && mid_scan.peek_row_group_index() == Some(0)
        {
            assert!(mid_scan.set_row_group_filter_enabled(2, false));
            assert!(mid_scan.set_row_group_filter_enabled(3, true));
            mutated = true;
        }
        match mid_scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => got_mid.push(b),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::NeedIo => {
                mid_scan.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    let slice = fixture
                        .bytes
                        .slice(req.range.start as usize..req.range.end as usize);
                    mid_scan.complete(req.id, slice).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert!(mutated, "mid-scan boundary mutation must have triggered");
    assert_batches_eq_exact(
        &got_mid,
        &expected_mid,
        "mid-scan duplicate-RG boundary mutation",
    );
}

// ============================================================================
// Invariant 2: Virtual projection non-interference
// ============================================================================

#[test]
fn virtual_projection_non_interference_arrow_and_native() {
    let bytes = build_rich_metadata_fixture(false, true);

    let pf_arrow = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    // Sanity-check that the rich fixture actually preserves every tested
    // Arrow type, extension metadata, Thrift field_id, and custom metadata.
    let arrow_schema = pf_arrow.arrow_schema();
    assert_eq!(
        arrow_schema
            .metadata()
            .get("table.owner")
            .map(String::as_str),
        Some("par1_tests")
    );
    assert_eq!(
        arrow_schema
            .field(0)
            .metadata()
            .get("PARQUET:field_id")
            .map(String::as_str),
        Some("1")
    );
    assert_eq!(arrow_schema.field(1).data_type(), &DataType::Utf8View);
    assert!(matches!(
        arrow_schema.field(2).data_type(),
        DataType::Dictionary(_, _)
    ));
    assert_eq!(
        arrow_schema
            .field(3)
            .metadata()
            .get("ARROW:extension:name")
            .map(String::as_str),
        Some("arrow.uuid")
    );
    assert!(matches!(
        arrow_schema.field(5).data_type(),
        DataType::Struct(_)
    ));
    assert!(matches!(
        arrow_schema.field(6).data_type(),
        DataType::List(_)
    ));
    assert!(matches!(
        arrow_schema.field(7).data_type(),
        DataType::Map(_, _)
    ));
    // Confirm nested metadata & Thrift PARQUET:field_id actually survived round-trip.
    if let DataType::Struct(children) = arrow_schema.field(5).data_type() {
        assert_eq!(
            children[0]
                .metadata()
                .get("PARQUET:field_id")
                .map(String::as_str),
            Some("11")
        );
        assert_eq!(
            children[1].metadata().get("child.doc").map(String::as_str),
            Some("profile_label")
        );
    }
    if let DataType::List(elem) = arrow_schema.field(6).data_type() {
        assert_eq!(
            elem.metadata().get("PARQUET:field_id").map(String::as_str),
            Some("21")
        );
    }
    if let DataType::Map(entries, _) = arrow_schema.field(7).data_type() {
        assert_eq!(
            entries
                .metadata()
                .get("PARQUET:field_id")
                .map(String::as_str),
            Some("31")
        );
    }

    // Native ParquetFile opened both directly (with force_view_types to test
    // native Utf8View + Thrift PARQUET:field_id) and via `into_native()`
    // (preserving embedded Arrow metadata in `IrSchema`).
    let pf_native_direct = par1_reader::ParquetFile::open(
        &bytes,
        par1_reader::OpenOptions::new()
            .with_page_index(PageIndexPolicy::Required)
            .with_schema(par1_reader::SchemaOptions::new().with_force_view_types(true)),
    )
    .unwrap();
    let pf_native_embedded = pf_arrow.clone().into_native();

    // Build diverse virtual column sets, including ExtensionType-tagged fields
    // with nullable=true and extra metadata alongside positive/negative offsets.
    let ext_rn_field: FieldRef = Arc::new(
        Field::new("_ext_pos", DataType::Int64, true)
            .with_metadata(HashMap::from([
                ("PARQUET:field_id".to_owned(), "2147483545".to_owned()),
                ("vcol.tag".to_owned(), "pos".to_owned()),
            ]))
            .with_extension_type(RowNumber),
    );
    let ext_rg_field: FieldRef =
        Arc::new(Field::new("_ext_rg", DataType::Int64, true).with_extension_type(RowGroupIndex));
    assert!(is_virtual_column(&ext_rn_field));
    assert!(is_virtual_column(&ext_rg_field));

    let vcol_sets: Vec<(&str, Vec<VirtualColumn>)> = vec![
        ("row_number_zero", vec![VirtualColumn::row_number("_rn")]),
        (
            "row_number_pos_neg_and_rg",
            vec![
                VirtualColumn::row_number_with_offset("_rn_pos", 50_000),
                VirtualColumn::row_number_with_offset("_rn_neg", -250),
                VirtualColumn::row_group_index("_rg"),
            ],
        ),
        (
            "extension_tagged_and_plain",
            vec![
                VirtualColumn::try_from(&ext_rn_field).unwrap(),
                VirtualColumn::try_from(&ext_rg_field).unwrap(),
                VirtualColumn::row_number_with_offset("_rn_dup", 17),
            ],
        ),
    ];

    let projections = vec![
        ("all_columns", Columns::All),
        (
            "subset_nested_and_ext",
            Columns::names(["id", "name", "uuid_col", "profile", "items", "attrs"]),
        ),
        ("field_ids_subset", Columns::field_ids([1, 2, 3, 5, 10, 30])),
    ];

    let row_configs = vec![
        ("all_rows", Rows::all(), 0usize, None),
        (
            "exclude_indices_offset_limit",
            Rows::exclude_indices([0, 3, 11, 15, 24, 32]),
            2,
            Some(14),
        ),
        ("exclude_range", Rows::exclude_range(7..16), 1, Some(18)),
        (
            "per_rg_exclude_indices",
            Rows::builder()
                .row_group(2, GroupRows::exclude_indices([0, 4, 8]))
                .row_group(0, GroupRows::exclude_indices([1, 2, 10]))
                .row_group(1, GroupRows::exclude_range(3..7))
                .build(),
            1,
            Some(15),
        ),
    ];

    for (proj_name, cols) in &projections {
        for (row_name, rows, offset, limit) in &row_configs {
            let mut base_opts = ScanOptions::new()
                .with_columns(cols.clone())
                .with_rows(rows.clone())
                .with_filter(col("id").ge(10i64))
                .with_filter(
                    ColumnSelector::path(["profile", "score"])
                        .ge(0i64)
                        .or_null(),
                )
                .with_batch_size(5)
                .with_offset(*offset);
            if let Some(lim) = *limit {
                base_opts = base_opts.with_limit(lim);
            }

            let base_scan = pf_arrow.scan(base_opts.clone()).unwrap();
            let base_schema = Arc::clone(base_scan.schema());
            let phys_count = base_schema.fields().len();
            let base_batches = drive_arrow_blocking(base_scan, bytes.clone());

            for (vc_name, vcols) in &vcol_sets {
                let ctx = format!("proj={proj_name} rows={row_name} vcols={vc_name}");
                let mut opts_with_vc = base_opts.clone().with_virtual_columns(vcols.clone());
                // Also test with a virtual filter on the first virtual column in one variant
                // by matching baseline with an equivalent 0-based `row_number()` filter.
                let use_vfilter = *vc_name == "row_number_zero";
                if use_vfilter {
                    opts_with_vc = opts_with_vc.with_filter(col("_rn").ge(4i64));
                }

                let (expected_schema, expected_batches) = if use_vfilter {
                    let s = pf_arrow
                        .scan(base_opts.clone().with_filter(row_number().ge(4i64)))
                        .unwrap();
                    let sc = Arc::clone(s.schema());
                    let bs = drive_arrow_blocking(s, bytes.clone());
                    (sc, bs)
                } else {
                    (Arc::clone(&base_schema), base_batches.clone())
                };

                // Arrow pull, blocking, and async must all preserve physical
                // schema, metadata, nullability, types, and bit-exact values.
                let mut pull_scan = pf_arrow.scan(opts_with_vc.clone()).unwrap();
                assert_eq!(
                    pull_scan.schema().fields().len(),
                    phys_count + vcols.len(),
                    "{ctx}"
                );
                let stripped_schema = Schema::new_with_metadata(
                    pull_scan.schema().fields()[..phys_count].to_vec(),
                    pull_scan.schema().metadata().clone(),
                );
                assert_eq!(
                    stripped_schema, *expected_schema,
                    "{ctx}: stripped Arrow schema (types/nullability/metadata) must match physical-only"
                );
                assert_no_virtual_metadata_in_schema(&stripped_schema, &ctx);

                let pull_stripped: Vec<RecordBatch> = drive_arrow_pull(&mut pull_scan, &bytes)
                    .into_iter()
                    .map(|b| strip_arrow_virtuals(&b, phys_count))
                    .collect();
                assert_batches_eq_exact(&pull_stripped, &expected_batches, &ctx);

                let async_stripped: Vec<RecordBatch> =
                    drive_arrow_async(pf_arrow.scan(opts_with_vc).unwrap(), bytes.clone())
                        .into_iter()
                        .map(|b| strip_arrow_virtuals(&b, phys_count))
                        .collect();
                assert_batches_eq_exact(&async_stripped, &expected_batches, &ctx);
            }
        }
    }

    // Native `IrSchema` + `IrBatch` non-interference on both direct native
    // open (with `force_view_types`) and embedded-metadata native file.
    for (label, pf_nat) in [
        ("native_direct", &pf_native_direct),
        ("native_embedded", &pf_native_embedded),
    ] {
        let base_opts = par1_reader::ScanOptions::new()
            .with_columns(Columns::All)
            .with_rows(par1_reader::Rows::exclude_indices([2, 12, 25]))
            .with_filter(col("id").ge(20i64))
            .with_batch_size(6)
            .with_offset(1)
            .with_limit(20);
        let base_scan = pf_nat.scan(base_opts.clone()).unwrap();
        let base_ir_schema = Arc::clone(base_scan.schema());
        let phys_count = base_ir_schema.len();
        let base_ir = drive_native_blocking(base_scan, bytes.clone());
        let base_arrow = ir_batches_to_arrow(base_ir);

        let nat_vcols = vec![
            par1_reader::VirtualColumn::row_number("rn"),
            par1_reader::VirtualColumn::row_number_with_offset("rn_pos", 10_000),
            par1_reader::VirtualColumn::row_number_with_offset("rn_neg", -100),
            par1_reader::VirtualColumn::row_group_index("rg"),
        ];
        let mut vc_scan = pf_nat
            .scan(base_opts.with_virtual_columns(nat_vcols))
            .unwrap();
        let stripped_ir_schema = IrSchema::new_with_metadata(
            vc_scan.schema().fields()[..phys_count].to_vec(),
            vc_scan.schema().metadata().clone(),
        );
        assert_eq!(
            stripped_ir_schema, *base_ir_schema,
            "{label}: stripped IrSchema must match physical-only IrSchema identically"
        );
        let stripped_ir_batches: Vec<IrBatch> = drive_native_pull(&mut vc_scan, &bytes)
            .into_iter()
            .map(|b| strip_ir_virtuals(&b, phys_count))
            .collect();
        let stripped_arrow = ir_batches_to_arrow(stripped_ir_batches);
        assert_batches_eq_exact(&stripped_arrow, &base_arrow, label);
    }
}

// ============================================================================
// Invariant 3: Schema hint composition & order/virtual invariance
// ============================================================================

#[test]
fn schema_hint_composition_and_order_virtual_invariance() {
    let virtual_pos =
        |name: &str| Field::new(name, DataType::Int64, false).with_extension_type(RowNumber);
    let virtual_rg =
        |name: &str| Field::new(name, DataType::Int64, true).with_extension_type(RowGroupIndex);

    // Test BOTH:
    // (a) A file WITH Thrift PARQUET:field_id and embedded ARROW:schema
    //     (verifying Thrift field_id precedence and embedded metadata
    //     preservation on unmentioned columns like `uuid_col` and `dict_tag`),
    // (b) A file WITHOUT embedded ARROW:schema and WITHOUT Thrift field_ids
    //     (verifying hint Utf8View/field_id/metadata application).
    for (case_name, skip_arrow_meta, include_field_ids) in [
        ("with_embedded_and_thrift_ids", false, true),
        ("no_embedded_no_thrift_ids", true, false),
    ] {
        let bytes = build_rich_metadata_fixture(skip_arrow_meta, include_field_ids);
        let raw_pf = ParquetFile::open(
            &bytes,
            OpenOptions::new()
                .with_footer_mode(FooterMode::Lazy)
                .with_page_index(PageIndexPolicy::Required),
        )
        .unwrap();

        let id_hint = Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([
            ("PARQUET:field_id".to_owned(), "901".to_owned()),
            ("hint.note".to_owned(), "id_hinted".to_owned()),
        ]));
        let name_hint =
            Field::new("name", DataType::Utf8View, true).with_metadata(HashMap::from([
                ("PARQUET:field_id".to_owned(), "902".to_owned()),
                ("hint.note".to_owned(), "name_hinted".to_owned()),
            ]));

        let prof_score_hint =
            Field::new("score", DataType::Int64, false).with_metadata(HashMap::from([
                ("PARQUET:field_id".to_owned(), "911".to_owned()),
                ("hint.child".to_owned(), "score_hinted".to_owned()),
            ]));
        let prof_label_hint =
            Field::new("label", DataType::Utf8View, true).with_metadata(HashMap::from([
                ("PARQUET:field_id".to_owned(), "912".to_owned()),
                ("hint.child".to_owned(), "label_hinted".to_owned()),
            ]));

        let profile_base = Field::new(
            "profile",
            DataType::Struct(Fields::from(vec![
                prof_score_hint.clone(),
                prof_label_hint.clone(),
            ])),
            true,
        )
        .with_metadata(HashMap::from([
            ("PARQUET:field_id".to_owned(), "910".to_owned()),
            ("hint.struct".to_owned(), "profile_hinted".to_owned()),
        ]));
        let profile_with_virtuals_reordered = Field::new(
            "profile",
            DataType::Struct(Fields::from(vec![
                Field::new("extra_nested_evolved", DataType::Boolean, true),
                prof_label_hint.clone(),
                virtual_pos("_nested_pos"),
                virtual_pos("label"), // collides in name with physical child, excluded before match
                prof_score_hint.clone(),
                virtual_rg("_nested_rg"),
            ])),
            true,
        )
        .with_metadata(HashMap::from([
            ("PARQUET:field_id".to_owned(), "910".to_owned()),
            ("hint.struct".to_owned(), "profile_hinted".to_owned()),
        ]));

        let schema_meta = HashMap::from([("hint.table".to_owned(), "evolved_v3".to_owned())]);

        let hint_base = Arc::new(Schema::new_with_metadata(
            vec![id_hint.clone(), name_hint.clone(), profile_base.clone()],
            schema_meta.clone(),
        ));
        let hint_plus_vpos = Arc::new(Schema::new_with_metadata(
            vec![
                id_hint.clone(),
                name_hint.clone(),
                profile_base.clone(),
                virtual_pos("_pos"),
            ],
            schema_meta.clone(),
        ));
        let hint_reordered = Arc::new(Schema::new_with_metadata(
            vec![profile_base.clone(), name_hint.clone(), id_hint.clone()],
            schema_meta.clone(),
        ));
        let hint_superset = Arc::new(Schema::new_with_metadata(
            vec![
                name_hint.clone(),
                Field::new("extra_evolved", DataType::Utf8, true),
                virtual_pos("id"), // virtual field sharing physical column name
                profile_with_virtuals_reordered,
                id_hint.clone(),
                virtual_pos("_pos"),
                virtual_rg("_rg"),
            ],
            schema_meta.clone(),
        ));

        let pf_base = raw_pf.with_schema_hint(Arc::clone(&hint_base)).unwrap();
        let base_schema = Arc::clone(pf_base.arrow_schema());
        assert_no_virtual_metadata_in_schema(&base_schema, case_name);

        // Verify Thrift PARQUET:field_id precedence vs hint fallback and
        // embedded metadata preservation on unmentioned columns.
        if include_field_ids {
            assert_eq!(
                base_schema
                    .field(0)
                    .metadata()
                    .get("PARQUET:field_id")
                    .map(String::as_str),
                Some("1"),
                "{case_name}: authoritative Thrift PARQUET:field_id must win over hint"
            );
            assert_eq!(
                base_schema
                    .field(0)
                    .metadata()
                    .get("hint.note")
                    .map(String::as_str),
                Some("id_hinted")
            );
            assert_eq!(
                base_schema
                    .field(3)
                    .metadata()
                    .get("ARROW:extension:name")
                    .map(String::as_str),
                Some("arrow.uuid"),
                "{case_name}: unmentioned column must keep embedded arrow.uuid metadata"
            );
            assert!(
                matches!(base_schema.field(2).data_type(), DataType::Dictionary(_, _)),
                "{case_name}: unmentioned dictionary column must keep embedded Dictionary type"
            );
            let DataType::Struct(prof_children) = base_schema.field(5).data_type() else {
                panic!("profile must be Struct");
            };
            assert_eq!(
                prof_children[0]
                    .metadata()
                    .get("PARQUET:field_id")
                    .map(String::as_str),
                Some("11"),
                "{case_name}: nested Thrift PARQUET:field_id must win over hint"
            );
            assert_eq!(
                prof_children[1]
                    .metadata()
                    .get("hint.child")
                    .map(String::as_str),
                Some("label_hinted")
            );
        } else {
            assert_eq!(
                base_schema
                    .field(0)
                    .metadata()
                    .get("PARQUET:field_id")
                    .map(String::as_str),
                Some("901"),
                "{case_name}: hint PARQUET:field_id must apply when file lacks Thrift ids"
            );
            assert_eq!(base_schema.field(1).data_type(), &DataType::Utf8View);
            let DataType::Struct(prof_children) = base_schema.field(5).data_type() else {
                panic!("profile must be Struct");
            };
            assert_eq!(prof_children[1].data_type(), &DataType::Utf8View);
            assert_eq!(
                prof_children[1]
                    .metadata()
                    .get("PARQUET:field_id")
                    .map(String::as_str),
                Some("912")
            );
        }

        let scan_opts = ScanOptions::new()
            .with_columns(Columns::All)
            .with_virtual_columns(vec![
                VirtualColumn::row_number("_rn"),
                VirtualColumn::row_group_index("_rg"),
            ])
            .with_rows(Rows::exclude_indices([0, 7, 19]))
            .with_filter(col("id").ge(10i64))
            .with_batch_size(6);
        let base_batches =
            drive_arrow_blocking(pf_base.scan(scan_opts.clone()).unwrap(), bytes.clone());

        // Replacement (non-accumulating) check: apply an unrelated hint first,
        // then replace with `hint_base`.
        let other_hint = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
                    "stale.key".to_owned(),
                    "must_not_persist".to_owned(),
                )])),
            ],
            HashMap::from([("stale.table".to_owned(), "gone".to_owned())]),
        ));
        let pf_replaced = raw_pf
            .with_schema_hint(other_hint)
            .unwrap()
            .with_schema_hint(Arc::clone(&hint_base))
            .unwrap();

        let variants: Vec<(&str, ParquetFile)> = vec![
            (
                "plus_virtual_pos",
                raw_pf.with_schema_hint(hint_plus_vpos).unwrap(),
            ),
            (
                "reordered",
                raw_pf.with_schema_hint(hint_reordered).unwrap(),
            ),
            (
                "reordered_extra_evolved_and_virtuals",
                raw_pf.with_schema_hint(hint_superset).unwrap(),
            ),
            ("replaced_previous_hint", pf_replaced),
        ];

        for (variant_name, pf_var) in variants {
            let ctx = format!("{case_name}/{variant_name}");
            assert_eq!(
                pf_var.arrow_schema(),
                &base_schema,
                "{ctx}: resolved arrow_schema() must be identical"
            );
            assert_no_virtual_metadata_in_schema(pf_var.arrow_schema(), &ctx);

            let scan = pf_var.scan(scan_opts.clone()).unwrap();
            assert_eq!(
                scan.schema().fields()[..base_schema.fields().len()],
                base_schema.fields()[..],
                "{ctx}: scan output physical schema must match"
            );
            let var_batches = drive_arrow_blocking(scan, bytes.clone());
            assert_batches_eq_exact(&var_batches, &base_batches, &ctx);
        }
    }

    // Also verify `parquet.virtual.*` metadata on list elements / map values
    // inside a schema hint is stripped without leaking into the physical schema.
    let bytes_for_container = build_rich_metadata_fixture(true, false);
    let pf_container = ParquetFile::open(&bytes_for_container, OpenOptions::default()).unwrap();
    let map_entries_clean = Arc::new(Field::new(
        "entries",
        DataType::Struct(Fields::from(vec![
            Arc::new(Field::new("key", DataType::Utf8View, false)),
            Arc::new(Field::new("value", DataType::Int64, true)),
        ])),
        false,
    ));
    let map_entries_with_virtual_val = Arc::new(Field::new(
        "entries",
        DataType::Struct(Fields::from(vec![
            Arc::new(Field::new("key", DataType::Utf8View, false)),
            Arc::new(Field::new("value", DataType::Int64, true).with_extension_type(RowNumber)),
        ])),
        false,
    ));
    let hint_clean_map = Arc::new(Schema::new(vec![Field::new(
        "attrs",
        DataType::Map(map_entries_clean, false),
        true,
    )]));
    let hint_virt_map = Arc::new(Schema::new(vec![Field::new(
        "attrs",
        DataType::Map(map_entries_with_virtual_val, false),
        true,
    )]));
    let pf_clean_map = pf_container.with_schema_hint(hint_clean_map).unwrap();
    let pf_virt_map = pf_container.with_schema_hint(hint_virt_map).unwrap();
    assert_eq!(pf_clean_map.arrow_schema(), pf_virt_map.arrow_schema());
    assert_no_virtual_metadata_in_schema(pf_virt_map.arrow_schema(), "map_value_virtual_stripped");
    let bm1 = drive_arrow_blocking(
        pf_clean_map.scan(ScanOptions::default()).unwrap(),
        bytes_for_container.clone(),
    );
    let bm2 = drive_arrow_blocking(
        pf_virt_map.scan(ScanOptions::default()).unwrap(),
        bytes_for_container,
    );
    assert_batches_eq_exact(&bm1, &bm2, "map_value_virtual_stripped");

    // Also verify `SchemaOptions::with_use_embedded_arrow_schema(false)` keeps
    // hint invariance cleanly.
    let bytes = build_rich_metadata_fixture(false, true);
    let pf_no_emb = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_schema(SchemaOptions::new().with_use_embedded_arrow_schema(false)),
    )
    .unwrap();
    let h1 = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8View, true),
    ]));
    let h2 = Arc::new(Schema::new(vec![
        Field::new("name", DataType::Utf8View, true),
        Field::new("extra_col", DataType::Int32, true),
        Field::new("id", DataType::Int64, false),
        virtual_pos("_pos"),
        virtual_rg("_rg"),
    ]));
    let a = pf_no_emb.with_schema_hint(h1).unwrap();
    let b = pf_no_emb.with_schema_hint(h2).unwrap();
    assert_eq!(a.arrow_schema(), b.arrow_schema());
    assert_no_virtual_metadata_in_schema(b.arrow_schema(), "no_embedded_schema_option");
    let ba = drive_arrow_blocking(a.scan(ScanOptions::default()).unwrap(), bytes.clone());
    let bb = drive_arrow_blocking(b.scan(ScanOptions::default()).unwrap(), bytes);
    assert_batches_eq_exact(&ba, &bb, "no_embedded_schema_option");
}

// ============================================================================
// Invariant 4: Coordinate selection equivalence
// ============================================================================

#[test]
fn coordinate_selection_equivalence() {
    // Leading, middle, and trailing empty RGs surrounding non-empty RGs:
    // RG 0: 0 rows, RG 1: 13 rows (0..13), RG 2: 0 rows, RG 3: 19 rows (13..32),
    // RG 4: 11 rows (32..43), RG 5: 0 rows. Total = 43 rows.
    let fixture = build_matrix_fixture(&[0, 13, 0, 19, 11, 0]);
    let file_rows = fixture.rows.len() as u64;
    assert_eq!(file_rows, 43);

    for footer_mode in [FooterMode::Eager, FooterMode::Lazy] {
        let pf_arrow = ParquetFile::open(
            &fixture.bytes,
            OpenOptions::new()
                .with_footer_mode(footer_mode)
                .with_page_index(PageIndexPolicy::Required),
        )
        .unwrap();
        let pf_native = par1_reader::ParquetFile::open(
            &fixture.bytes,
            par1_reader::OpenOptions::new()
                .with_footer_mode(footer_mode)
                .with_page_index(PageIndexPolicy::Required),
        )
        .unwrap();

        let run_equiv = |label: &str,
                         lhs_rows: Rows,
                         lhs_extra_filter: Option<ScanFilter>,
                         rhs_rows: Rows,
                         rhs_extra_filter: Option<ScanFilter>,
                         nat_lhs_rows: par1_reader::Rows,
                         nat_lhs_filter: Option<par1_reader::ScanFilter>,
                         nat_rhs_rows: par1_reader::Rows,
                         nat_rhs_filter: Option<par1_reader::ScanFilter>| {
            for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
                for (with_phys_filter, offset, limit) in
                    [(false, 0usize, None), (true, 0, None), (true, 2, Some(7))]
                {
                    let build_arrow = |rows: Rows, extra: Option<ScanFilter>| {
                        let mut opts = ScanOptions::new()
                            .with_columns(Columns::names(["id", "score", "dict_tag"]))
                            .with_virtual_columns(vec![
                                VirtualColumn::row_number("rn"),
                                VirtualColumn::row_number_with_offset("rn_off", 500),
                                VirtualColumn::row_group_index("rg"),
                            ])
                            .with_rows(rows)
                            .with_pruning(pruning)
                            .with_io_hints(IoHints::REMOTE)
                            .with_batch_size(4)
                            .with_offset(offset);
                        if let Some(lim) = limit {
                            opts = opts.with_limit(lim);
                        }
                        if with_phys_filter {
                            opts = opts
                                .with_filter(col("score").ge(-5i64).or_null())
                                .with_filter(col("dict_tag").ne("delta").or_null());
                        }
                        if let Some(f) = extra {
                            opts = opts.with_filter(f);
                        }
                        opts
                    };

                    let mut lhs_scan = pf_arrow
                        .scan(build_arrow(lhs_rows.clone(), lhs_extra_filter.clone()))
                        .unwrap();
                    let mut rhs_scan = pf_arrow
                        .scan(build_arrow(rhs_rows.clone(), rhs_extra_filter.clone()))
                        .unwrap();

                    let ctx = format!(
                        "{label} footer={footer_mode:?} pruning={pruning:?} \
                         phys_filter={with_phys_filter} off={offset} lim={limit:?}"
                    );
                    assert_eq!(
                        lhs_scan.planned_row_range().unwrap(),
                        rhs_scan.planned_row_range().unwrap(),
                        "{ctx}: planned_row_range() mismatch"
                    );
                    let lhs_batches = drive_arrow_pull(&mut lhs_scan, &fixture.bytes);
                    let rhs_batches = drive_arrow_pull(&mut rhs_scan, &fixture.bytes);
                    assert_batches_eq_exact(&lhs_batches, &rhs_batches, &ctx);

                    // Cross-check Native pull equivalence on the same case.
                    if pruning == PruningOptions::ALL && !with_phys_filter {
                        let build_nat =
                            |rows: par1_reader::Rows, extra: Option<par1_reader::ScanFilter>| {
                                let mut opts = par1_reader::ScanOptions::new()
                                    .with_columns(Columns::names(["id", "score", "dict_tag"]))
                                    .with_virtual_columns(vec![
                                        par1_reader::VirtualColumn::row_number("rn"),
                                        par1_reader::VirtualColumn::row_number_with_offset(
                                            "rn_off", 500,
                                        ),
                                        par1_reader::VirtualColumn::row_group_index("rg"),
                                    ])
                                    .with_rows(rows)
                                    .with_pruning(pruning)
                                    .with_batch_size(4)
                                    .with_offset(offset);
                                if let Some(lim) = limit {
                                    opts = opts.with_limit(lim);
                                }
                                if let Some(f) = extra {
                                    opts = opts.with_filter(f);
                                }
                                opts
                            };
                        let mut nl = pf_native
                            .scan(build_nat(nat_lhs_rows.clone(), nat_lhs_filter.clone()))
                            .unwrap();
                        let mut nr = pf_native
                            .scan(build_nat(nat_rhs_rows.clone(), nat_rhs_filter.clone()))
                            .unwrap();
                        assert_eq!(
                            nl.planned_row_range().unwrap(),
                            nr.planned_row_range().unwrap(),
                            "{ctx} (native): planned_row_range() mismatch"
                        );
                        let nl_b = ir_batches_to_arrow(drive_native_pull(&mut nl, &fixture.bytes));
                        let nr_b = ir_batches_to_arrow(drive_native_pull(&mut nr, &fixture.bytes));
                        assert_batches_eq_exact(&nl_b, &nr_b, &ctx);
                        assert_batches_eq_exact(&nl_b, &lhs_batches, &ctx);
                    }
                }
            }
        };

        // 4a. Rows::range(bounds) == row_number().in_range(bounds) across
        //     bounded, half-open, inclusive, unbounded, empty, inverted, and
        //     past-EOF clamped ranges.
        type RangeBoundsCase = (
            &'static str,
            (Bound<u64>, Bound<u64>),
            (Bound<i64>, Bound<i64>),
        );
        let range_cases: Vec<RangeBoundsCase> = vec![
            (
                "bounded_cross_empty_rg",
                (Bound::Included(10), Bound::Excluded(20)),
                (Bound::Included(10), Bound::Excluded(20)),
            ),
            (
                "open_start_to_boundary",
                (Bound::Unbounded, Bound::Excluded(13)),
                (Bound::Unbounded, Bound::Excluded(13)),
            ),
            (
                "open_end_from_boundary",
                (Bound::Included(13), Bound::Unbounded),
                (Bound::Included(13), Bound::Unbounded),
            ),
            (
                "closed_range_exact_rg",
                (Bound::Included(13), Bound::Included(31)),
                (Bound::Included(13), Bound::Included(31)),
            ),
            (
                "open_start_inclusive",
                (Bound::Unbounded, Bound::Included(32)),
                (Bound::Unbounded, Bound::Included(32)),
            ),
            (
                "full_unbounded",
                (Bound::Unbounded, Bound::Unbounded),
                (Bound::Unbounded, Bound::Unbounded),
            ),
            (
                "empty_equal_bounds",
                (Bound::Included(13), Bound::Excluded(13)),
                (Bound::Included(13), Bound::Excluded(13)),
            ),
            (
                "inverted_bounds",
                (Bound::Included(25), Bound::Excluded(10)),
                (Bound::Included(25), Bound::Excluded(10)),
            ),
            (
                "clamped_past_eof",
                (Bound::Included(30), Bound::Excluded(file_rows + 50)),
                (
                    Bound::Included(30),
                    Bound::Excluded((file_rows + 50) as i64),
                ),
            ),
            (
                "entirely_past_eof",
                (
                    Bound::Included(file_rows + 5),
                    Bound::Excluded(file_rows + 20),
                ),
                (
                    Bound::Included((file_rows + 5) as i64),
                    Bound::Excluded((file_rows + 20) as i64),
                ),
            ),
        ];

        for (name, u_bounds, i_bounds) in range_cases {
            run_equiv(
                &format!("range_vs_rn_{name}"),
                Rows::range(u_bounds),
                None,
                Rows::all(),
                Some(row_number().in_range(i_bounds).into()),
                par1_reader::Rows::range(u_bounds),
                None,
                par1_reader::Rows::all(),
                Some(row_number().in_range(i_bounds).into()),
            );
        }

        // 4b. Rows::exclude_indices(deleted) == Rows::indices(complement(deleted))
        let deleted_sets: Vec<(&str, Vec<u64>)> = vec![
            ("empty_deleted", vec![]),
            ("all_deleted", (0..file_rows).collect()),
            ("single_first", vec![0]),
            ("single_last", vec![file_rows - 1]),
            ("rg_boundaries", vec![0, 12, 13, 31, 32, 42]),
            // Unsorted with duplicates, wiping out RG 1 entirely (0..13) plus sparse rows.
            (
                "unsorted_dups_and_whole_rg",
                vec![
                    35, 12, 0, 5, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 5, 20, 31, 32, 42, 35,
                ],
            ),
            (
                "sparse_every_third",
                (0..file_rows).filter(|x| x % 3 == 0).collect(),
            ),
        ];
        for (name, deleted) in deleted_sets {
            let del_set: BTreeSet<u64> = deleted.iter().copied().collect();
            let complement: Vec<u64> = (0..file_rows).filter(|x| !del_set.contains(x)).collect();
            run_equiv(
                &format!("exclude_indices_{name}"),
                Rows::exclude_indices(deleted.clone()),
                None,
                Rows::indices(complement.clone()),
                None,
                par1_reader::Rows::exclude_indices(deleted),
                None,
                par1_reader::Rows::indices(complement),
                None,
            );
        }

        // 4c. Rows::exclude_range(a..b) == Rows::ranges([0..a, b..file_rows])
        let exclude_range_cases: Vec<(&str, u64, u64)> = vec![
            ("interior_straddling_empty_rg", 10, 22),
            ("exact_first_nonempty_rg", 0, 13),
            ("exact_middle_nonempty_rg", 13, 32),
            ("tail_past_eof", 35, file_rows + 40),
            ("empty_range", 15, 15),
            ("inverted_range", 25, 12),
            ("all_rows", 0, file_rows),
            ("beyond_eof_noop", file_rows + 5, file_rows + 25),
        ];
        for (name, a, b) in exclude_range_cases {
            let ranges = if a >= b || a >= file_rows {
                std::iter::once(0..file_rows).collect()
            } else {
                let mut rs = Vec::new();
                if a > 0 {
                    rs.push(0..a.min(file_rows));
                }
                if b < file_rows {
                    rs.push(b..file_rows);
                }
                rs
            };
            run_equiv(
                &format!("exclude_range_{name}"),
                Rows::exclude_range(a..b),
                None,
                Rows::ranges(ranges.clone()),
                None,
                par1_reader::Rows::exclude_range(a..b),
                None,
                par1_reader::Rows::ranges(ranges),
                None,
            );
        }

        // Also verify `Rows::exclude_range` with open/inclusive/full bounds
        // (`..b`, `a..`, `a..=b`, `..`).
        run_equiv(
            "exclude_range_open_start",
            Rows::exclude_range(..13),
            None,
            Rows::ranges(std::iter::once(13..file_rows)),
            None,
            par1_reader::Rows::exclude_range(..13),
            None,
            par1_reader::Rows::ranges(std::iter::once(13..file_rows)),
            None,
        );
        run_equiv(
            "exclude_range_open_end",
            Rows::exclude_range(32..),
            None,
            Rows::ranges(std::iter::once(0..32)),
            None,
            par1_reader::Rows::exclude_range(32..),
            None,
            par1_reader::Rows::ranges(std::iter::once(0..32)),
            None,
        );
        run_equiv(
            "exclude_range_inclusive",
            Rows::exclude_range(13..=31),
            None,
            Rows::ranges([0..13, 32..file_rows]),
            None,
            par1_reader::Rows::exclude_range(13..=31),
            None,
            par1_reader::Rows::ranges([0..13, 32..file_rows]),
            None,
        );
        run_equiv(
            "exclude_range_full",
            Rows::exclude_range(..),
            None,
            Rows::none(),
            None,
            par1_reader::Rows::exclude_range(..),
            None,
            par1_reader::Rows::none(),
            None,
        );

        // 4d. GroupRows::exclude_indices(deleted) == GroupRows::indices(complement(deleted))
        //     across explicit Rows::builder() entries including empty RGs,
        //     all-excluded RGs, and sparse exclusions.
        let per_rg_deleted: &[(usize, Vec<usize>)] = &[
            (0, vec![]),
            (1, vec![12, 0, 5, 5, 11]),
            (2, vec![]),
            (3, (0..19).collect()), // all excluded
            (4, vec![0, 2, 4, 6, 8, 10]),
            (5, vec![]),
        ];
        let mut arrow_excl_b = Rows::builder();
        let mut arrow_comp_b = Rows::builder();
        let mut nat_excl_b = par1_reader::Rows::builder();
        let mut nat_comp_b = par1_reader::Rows::builder();
        for (rg, del) in per_rg_deleted {
            let n = fixture.rg_sizes[*rg];
            let del_set: BTreeSet<usize> = del.iter().copied().collect();
            let comp: Vec<usize> = (0..n).filter(|i| !del_set.contains(i)).collect();
            arrow_excl_b.push_row_group(*rg, GroupRows::exclude_indices(del.clone()));
            arrow_comp_b.push_row_group(*rg, GroupRows::indices(comp.clone()));
            nat_excl_b.push_row_group(*rg, par1_reader::GroupRows::exclude_indices(del.clone()));
            nat_comp_b.push_row_group(*rg, par1_reader::GroupRows::indices(comp));
        }
        run_equiv(
            "group_rows_exclude_indices",
            arrow_excl_b.build(),
            None,
            arrow_comp_b.build(),
            None,
            nat_excl_b.build(),
            None,
            nat_comp_b.build(),
            None,
        );

        // Also check GroupRows::exclude_range(a..b) == GroupRows::ranges([0..a, b..rg_rows]).
        run_equiv(
            "group_rows_exclude_range",
            Rows::builder()
                .row_group(0, GroupRows::exclude_range(0..5))
                .row_group(1, GroupRows::exclude_range(3..9))
                .row_group(3, GroupRows::exclude_range(0..19))
                .row_group(4, GroupRows::exclude_range(5..20))
                .build(),
            None,
            Rows::builder()
                .row_group(0, GroupRows::none())
                .row_group(1, GroupRows::ranges([0..3, 9..13]))
                .row_group(3, GroupRows::none())
                .row_group(4, GroupRows::ranges(std::iter::once(0..5)))
                .build(),
            None,
            par1_reader::Rows::builder()
                .row_group(0, par1_reader::GroupRows::exclude_range(0..5))
                .row_group(1, par1_reader::GroupRows::exclude_range(3..9))
                .row_group(3, par1_reader::GroupRows::exclude_range(0..19))
                .row_group(4, par1_reader::GroupRows::exclude_range(5..20))
                .build(),
            None,
            par1_reader::Rows::builder()
                .row_group(0, par1_reader::GroupRows::none())
                .row_group(1, par1_reader::GroupRows::ranges([0..3, 9..13]))
                .row_group(3, par1_reader::GroupRows::none())
                .row_group(4, par1_reader::GroupRows::ranges(std::iter::once(0..5)))
                .build(),
            None,
        );

        // Also check GroupRows::exclude_mask(m) == GroupRows::mask(!m) with
        // non-zero sliced bit offsets.
        let rg1_del_bits: Vec<bool> = (0..13).map(|i| i % 3 == 1).collect();
        let rg1_keep_bits: Vec<bool> = rg1_del_bits.iter().map(|&b| !b).collect();
        let rg3_del_bits: Vec<bool> = (0..19).map(|i| !(4..=15).contains(&i)).collect();
        let rg3_keep_bits: Vec<bool> = rg3_del_bits.iter().map(|&b| !b).collect();
        run_equiv(
            "group_rows_exclude_mask_sliced",
            Rows::builder()
                .row_group(
                    1,
                    GroupRows::exclude_mask(make_sliced_bool_buf(&rg1_del_bits, 5)),
                )
                .row_group(2, GroupRows::exclude_mask(make_sliced_bool_buf(&[], 3)))
                .row_group(
                    3,
                    GroupRows::exclude_mask(make_sliced_bool_buf(&rg3_del_bits, 11)),
                )
                .build(),
            None,
            Rows::builder()
                .row_group(1, GroupRows::mask(make_sliced_bool_buf(&rg1_keep_bits, 7)))
                .row_group(2, GroupRows::mask(make_sliced_bool_buf(&[], 9)))
                .row_group(3, GroupRows::mask(make_sliced_bool_buf(&rg3_keep_bits, 13)))
                .build(),
            None,
            par1_reader::Rows::builder()
                .row_group(
                    1,
                    par1_reader::GroupRows::exclude_mask(make_sliced_bit_buf(&rg1_del_bits, 5)),
                )
                .row_group(
                    2,
                    par1_reader::GroupRows::exclude_mask(make_sliced_bit_buf(&[], 3)),
                )
                .row_group(
                    3,
                    par1_reader::GroupRows::exclude_mask(make_sliced_bit_buf(&rg3_del_bits, 11)),
                )
                .build(),
            None,
            par1_reader::Rows::builder()
                .row_group(
                    1,
                    par1_reader::GroupRows::mask(make_sliced_bit_buf(&rg1_keep_bits, 7)),
                )
                .row_group(2, par1_reader::GroupRows::mask(make_sliced_bit_buf(&[], 9)))
                .row_group(
                    3,
                    par1_reader::GroupRows::mask(make_sliced_bit_buf(&rg3_keep_bits, 13)),
                )
                .build(),
            None,
        );
    }
}

// ============================================================================
// Invariant 5: Seeded randomized differential matrix across all 8 axes
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DriverKind {
    NativePull,
    NativeBlocking,
    NativeAsync,
    ArrowPull,
    ArrowBlocking,
    ArrowAsync,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProjKind {
    PhysicalOnly,
    VirtualOnly,
    Mixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SelKind {
    All,
    Sparse,
    Mask,
    Exclusion,
}

#[derive(Clone, Debug)]
enum RefFilter {
    GrpGe(i64),
    GrpLe(i64),
    ScoreGeOrNull(i64, bool),
    BloomEq(i64),
    DictTagIn(Vec<&'static str>, bool),
    NoteContains(&'static str),
    MetaWeightGe(i32, bool),
    RowNumRange(i64, i64),
    RgIn(Vec<i64>),
    NamedVirtualGe {
        name: String,
        offset: i64,
        bound: i64,
    },
    DynamicRowNum(Option<(i64, i64)>),
    OpaqueScoreMod {
        modulus: i64,
        remainder: i64,
        passes_null: bool,
    },
    OpaqueRnMod {
        modulus: i64,
        remainder: i64,
    },
    OpaqueBatchIdPlusRn {
        modulus: i64,
    },
}

impl RefFilter {
    fn eval(&self, r: &MatrixRow) -> bool {
        match self {
            Self::GrpGe(v) => r.grp >= *v,
            Self::GrpLe(v) => r.grp <= *v,
            Self::ScoreGeOrNull(v, null_ok) => match r.score {
                Some(s) => s >= *v,
                None => *null_ok,
            },
            Self::BloomEq(v) => r.bloom_key == *v,
            Self::DictTagIn(vs, null_ok) => match &r.dict_tag {
                Some(t) => vs.contains(&t.as_str()),
                None => *null_ok,
            },
            Self::NoteContains(needle) => {
                r.plain_note.as_deref().is_some_and(|s| s.contains(needle))
            }
            Self::MetaWeightGe(v, null_ok) => match r.meta {
                Some((w, _)) => w >= *v,
                None => *null_ok,
            },
            Self::RowNumRange(lo, hi) => r.file_row >= *lo && r.file_row <= *hi,
            Self::RgIn(rgs) => rgs.contains(&(r.rg_idx as i64)),
            Self::NamedVirtualGe { offset, bound, .. } => r.file_row + *offset >= *bound,
            Self::DynamicRowNum(None) => true,
            Self::DynamicRowNum(Some((lo, hi))) => r.file_row >= *lo && r.file_row <= *hi,
            Self::OpaqueScoreMod {
                modulus,
                remainder,
                passes_null,
            } => match r.score {
                Some(s) => s.rem_euclid(*modulus) == *remainder,
                None => *passes_null,
            },
            Self::OpaqueRnMod { modulus, remainder } => {
                r.file_row.rem_euclid(*modulus) == *remainder
            }
            Self::OpaqueBatchIdPlusRn { modulus } => (r.id + r.file_row).rem_euclid(*modulus) != 0,
        }
    }

    fn to_arrow(&self) -> ScanFilter {
        match self {
            Self::GrpGe(v) => col("grp").ge(*v).into(),
            Self::GrpLe(v) => col("grp").le(*v).into(),
            Self::ScoreGeOrNull(v, null_ok) => {
                let c = col("score").ge(*v);
                if *null_ok {
                    c.or_null().into()
                } else {
                    c.into()
                }
            }
            Self::BloomEq(v) => col("bloom_key").eq(*v).into(),
            Self::DictTagIn(vs, null_ok) => {
                let c = col("dict_tag").is_in(vs.iter().copied());
                if *null_ok {
                    c.or_null().into()
                } else {
                    c.into()
                }
            }
            Self::NoteContains(needle) => col("plain_note").contains(*needle).into(),
            Self::MetaWeightGe(v, null_ok) => {
                let c = ColumnSelector::path(["meta", "weight"]).ge(*v);
                if *null_ok {
                    c.or_null().into()
                } else {
                    c.into()
                }
            }
            Self::RowNumRange(lo, hi) => row_number().between(*lo, *hi).into(),
            Self::RgIn(rgs) => row_group_index().is_in(rgs.iter().copied()).into(),
            Self::NamedVirtualGe { name, bound, .. } => col(name.as_str()).ge(*bound).into(),
            Self::DynamicRowNum(bounds) => ScanFilter::dynamic(
                row_number(),
                StaticDynamicFilter::new(bounds.map(|(lo, hi)| ValuePredicate::Range {
                    lower: Some((ScalarValue::Int64(lo), true)),
                    upper: Some((ScalarValue::Int64(hi), true)),
                })) as Arc<dyn DynamicPredicateSource>,
            ),
            Self::OpaqueScoreMod {
                modulus,
                remainder,
                passes_null,
            } => ScanFilter::Column {
                column: col("score"),
                filter: Arc::new(ModArrayFilter {
                    modulus: *modulus,
                    remainder: *remainder,
                    passes_null: *passes_null,
                }),
            },
            Self::OpaqueRnMod { modulus, remainder } => ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(ModArrayFilter {
                    modulus: *modulus,
                    remainder: *remainder,
                    passes_null: false,
                }),
            },
            Self::OpaqueBatchIdPlusRn { modulus } => ScanFilter::Batch {
                columns: Columns::selectors([col("id"), row_number()]),
                filter: Arc::new(ArrowIdPlusRnBatchFilter { modulus: *modulus }),
            },
        }
    }

    fn to_native(&self) -> par1_reader::ScanFilter {
        match self {
            Self::GrpGe(v) => col("grp").ge(*v).into(),
            Self::GrpLe(v) => col("grp").le(*v).into(),
            Self::ScoreGeOrNull(v, null_ok) => {
                let c = col("score").ge(*v);
                if *null_ok {
                    c.or_null().into()
                } else {
                    c.into()
                }
            }
            Self::BloomEq(v) => col("bloom_key").eq(*v).into(),
            Self::DictTagIn(vs, null_ok) => {
                let c = col("dict_tag").is_in(vs.iter().copied());
                if *null_ok {
                    c.or_null().into()
                } else {
                    c.into()
                }
            }
            Self::NoteContains(needle) => col("plain_note").contains(*needle).into(),
            Self::MetaWeightGe(v, null_ok) => {
                let c = ColumnSelector::path(["meta", "weight"]).ge(*v);
                if *null_ok {
                    c.or_null().into()
                } else {
                    c.into()
                }
            }
            Self::RowNumRange(lo, hi) => row_number().between(*lo, *hi).into(),
            Self::RgIn(rgs) => row_group_index().is_in(rgs.iter().copied()).into(),
            Self::NamedVirtualGe { name, bound, .. } => col(name.as_str()).ge(*bound).into(),
            Self::DynamicRowNum(bounds) => par1_reader::ScanFilter::dynamic(
                row_number(),
                StaticDynamicFilter::new(bounds.map(|(lo, hi)| ValuePredicate::Range {
                    lower: Some((ScalarValue::Int64(lo), true)),
                    upper: Some((ScalarValue::Int64(hi), true)),
                })) as Arc<dyn DynamicPredicateSource>,
            ),
            Self::OpaqueScoreMod {
                modulus,
                remainder,
                passes_null,
            } => par1_reader::ScanFilter::Column {
                column: col("score"),
                filter: Arc::new(NativeModColumnFilter {
                    modulus: *modulus,
                    remainder: *remainder,
                    passes_null: *passes_null,
                }),
            },
            Self::OpaqueRnMod { modulus, remainder } => par1_reader::ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(NativeModColumnFilter {
                    modulus: *modulus,
                    remainder: *remainder,
                    passes_null: false,
                }),
            },
            Self::OpaqueBatchIdPlusRn { modulus } => par1_reader::ScanFilter::Batch {
                columns: Columns::selectors([col("id"), row_number()]),
                filter: Arc::new(NativeIdPlusRnBatchFilter { modulus: *modulus }),
            },
        }
    }
}

#[derive(Clone, Debug)]
struct RefPlanEntry {
    rg: usize,
    mask: Vec<bool>,
    apply_filters: bool,
    skipped: bool,
}

#[derive(Clone, Debug)]
enum RefVCol {
    RowNum {
        name: String,
        offset: i64,
        ext_tagged: bool,
    },
    RgIdx {
        name: String,
        ext_tagged: bool,
    },
}

impl RefVCol {
    fn name(&self) -> &str {
        match self {
            Self::RowNum { name, .. } | Self::RgIdx { name, .. } => name,
        }
    }

    fn to_arrow(&self) -> VirtualColumn {
        match self {
            Self::RowNum {
                name,
                offset,
                ext_tagged,
            } => {
                if *ext_tagged {
                    let field: FieldRef = Arc::new(
                        Field::new(name, DataType::Int64, false).with_extension_type(RowNumber),
                    );
                    VirtualColumn::RowNumber {
                        field,
                        offset: *offset,
                    }
                } else {
                    VirtualColumn::row_number_with_offset(name, *offset)
                }
            }
            Self::RgIdx { name, ext_tagged } => {
                if *ext_tagged {
                    let field: FieldRef = Arc::new(
                        Field::new(name, DataType::Int64, false).with_extension_type(RowGroupIndex),
                    );
                    VirtualColumn::RowGroupIndex { field }
                } else {
                    VirtualColumn::row_group_index(name)
                }
            }
        }
    }

    fn to_native(&self) -> par1_reader::VirtualColumn {
        par1_reader::VirtualColumn::try_from(self.to_arrow()).unwrap()
    }

    fn eval(&self, row: &MatrixRow) -> i64 {
        match self {
            Self::RowNum { offset, .. } => row.file_row + *offset,
            Self::RgIdx { .. } => row.rg_idx as i64,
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
struct ExpectedOutputRow {
    id: Option<i64>,
    score: ProjVal<i64>,
    dict_tag: ProjVal<String>,
    plain_note: ProjVal<String>,
    meta: ProjVal<(i32, Option<String>)>,
    virtuals: Vec<i64>,
}

fn reference_eval_plan(
    fixture: &MatrixFixture,
    plan: &[RefPlanEntry],
    filters: &[RefFilter],
    phys_cols: &[&'static str],
    vcols: &[RefVCol],
    offset: usize,
    limit: Option<usize>,
) -> (Vec<ExpectedOutputRow>, Vec<u64>) {
    let mut offset_rem = offset;
    let mut limit_rem = limit;
    let mut rows_out = Vec::new();
    let mut file_indices = Vec::new();

    for entry in plan {
        if entry.skipped || limit_rem == Some(0) {
            continue;
        }
        let base = fixture.rg_offsets[entry.rg];
        for (local, &selected) in entry.mask.iter().enumerate() {
            if !selected {
                continue;
            }
            let row = &fixture.rows[base + local];
            if entry.apply_filters && !filters.iter().all(|f| f.eval(row)) {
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
            let virtuals = vcols.iter().map(|vc| vc.eval(row)).collect();
            rows_out.push(ExpectedOutputRow {
                id: phys_cols.contains(&"id").then_some(row.id),
                score: ProjVal::from_opt(phys_cols.contains(&"score"), row.score),
                dict_tag: ProjVal::from_opt(phys_cols.contains(&"dict_tag"), row.dict_tag.clone()),
                plain_note: ProjVal::from_opt(
                    phys_cols.contains(&"plain_note"),
                    row.plain_note.clone(),
                ),
                meta: ProjVal::from_opt(phys_cols.contains(&"meta"), row.meta.clone()),
                virtuals,
            });
            file_indices.push(row.file_row as u64);
        }
    }
    (rows_out, file_indices)
}

fn decode_output_batches(
    batches: &[RecordBatch],
    expected_schema_names: &[String],
    phys_cols: &[&'static str],
    vcols: &[RefVCol],
    ctx: &str,
) -> Vec<ExpectedOutputRow> {
    let ordered_phys: Vec<&'static str> = ["id", "score", "dict_tag", "plain_note", "meta"]
        .into_iter()
        .filter(|c| phys_cols.contains(c))
        .collect();
    let mut out = Vec::new();
    for batch in batches {
        let got_names: Vec<String> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(
            got_names, expected_schema_names,
            "{ctx}: batch schema names"
        );
        for row_idx in 0..batch.num_rows() {
            let mut col_i = 0usize;
            let mut id = None;
            let mut score = ProjVal::Omitted;
            let mut dict_tag = ProjVal::Omitted;
            let mut plain_note = ProjVal::Omitted;
            let mut meta = ProjVal::Omitted;
            for &name in &ordered_phys {
                match name {
                    "id" => {
                        let a = batch.column(col_i).as_primitive::<Int64Type>();
                        assert!(a.is_valid(row_idx));
                        id = Some(a.value(row_idx));
                    }
                    "score" => {
                        let a = batch.column(col_i).as_primitive::<Int64Type>();
                        score =
                            ProjVal::from_opt(true, a.is_valid(row_idx).then(|| a.value(row_idx)));
                    }
                    "dict_tag" => {
                        let a = batch.column(col_i).as_string::<i32>();
                        dict_tag = ProjVal::from_opt(
                            true,
                            a.is_valid(row_idx).then(|| a.value(row_idx).to_owned()),
                        );
                    }
                    "plain_note" => {
                        let a = batch.column(col_i).as_string::<i32>();
                        plain_note = ProjVal::from_opt(
                            true,
                            a.is_valid(row_idx).then(|| a.value(row_idx).to_owned()),
                        );
                    }
                    "meta" => {
                        let s = batch.column(col_i).as_struct();
                        if s.is_null(row_idx) {
                            meta = ProjVal::Null;
                        } else {
                            let ws = s.column(0).as_primitive::<Int32Type>();
                            let ts = s.column(1).as_string::<i32>();
                            let tag = ts.is_valid(row_idx).then(|| ts.value(row_idx).to_owned());
                            meta = ProjVal::Value((ws.value(row_idx), tag));
                        }
                    }
                    other => panic!("unexpected column {other}"),
                }
                col_i += 1;
            }
            let mut virtuals = Vec::with_capacity(vcols.len());
            for vc in vcols {
                assert_eq!(batch.schema().field(col_i).name(), vc.name());
                let a = batch.column(col_i).as_primitive::<Int64Type>();
                assert_eq!(a.null_count(), 0);
                virtuals.push(a.value(row_idx));
                col_i += 1;
            }
            out.push(ExpectedOutputRow {
                id,
                score,
                dict_tag,
                plain_note,
                meta,
                virtuals,
            });
        }
    }
    out
}

#[derive(Clone, Debug)]
enum BoundaryMutation {
    SetFilterEnabled { target_rg: usize, enabled: bool },
    SkipRowGroup { target_rg: usize },
    TightenLimit { remaining: usize },
}

/// Applies a randomized mutation to `ref_plan` (starting from the unstarted
/// suffix beginning at `next_rg`), updating `effective_limit` in place.
fn apply_ref_mutation(
    ref_plan: &mut [RefPlanEntry],
    next_rg: Option<usize>,
    emitted_so_far: usize,
    effective_limit: &mut Option<usize>,
    has_filters: bool,
    mutation: &BoundaryMutation,
) {
    match *mutation {
        BoundaryMutation::SetFilterEnabled { target_rg, enabled } => {
            if !has_filters {
                return;
            }
            let Some(nr) = next_rg else { return };
            let Some(pos) = ref_plan.iter().position(|e| e.rg == nr) else {
                return;
            };
            for entry in &mut ref_plan[pos..] {
                if entry.rg == target_rg && !entry.skipped {
                    entry.apply_filters = enabled;
                }
            }
        }
        BoundaryMutation::SkipRowGroup { target_rg } => {
            let Some(nr) = next_rg else { return };
            let Some(pos) = ref_plan.iter().position(|e| e.rg == nr) else {
                return;
            };
            for entry in &mut ref_plan[pos..] {
                if entry.rg == target_rg {
                    entry.skipped = true;
                }
            }
        }
        BoundaryMutation::TightenLimit { remaining } => {
            let cap = emitted_so_far.saturating_add(remaining);
            *effective_limit = Some(effective_limit.map_or(cap, |cur| cur.min(cap)));
        }
    }
}

struct BoundarySnapshot {
    emitted_before: usize,
    planned: Option<Range<u64>>,
    expected_remaining_under_plan: Vec<u64>,
    widen_epoch: usize,
}

/// Verifies that every recorded boundary snapshot's `planned_row_range()` is:
/// 1. A sound superset of all remaining rows that would be emitted under the
///    plan active at that boundary, and
/// 2. For every snapshot at or after the final widening mutation
///    (`set_row_group_filter_enabled(_, false)`), a sound superset of all
///    actually emitted remaining file row numbers.
fn assert_planned_ranges_sound(
    snapshots: &[BoundarySnapshot],
    final_widen_epoch: usize,
    emitted_file_indices: &[u64],
    ctx: &str,
) {
    let check_subset = |planned: &Option<Range<u64>>, rows: &[u64], label: &str, emitted: usize| {
        if rows.is_empty() {
            return;
        }
        let range = planned.as_ref().unwrap_or_else(|| {
            panic!(
                "{ctx} ({label}): planned_row_range() returned None while {} rows remained ({rows:?})",
                rows.len()
            )
        });
        for &row_idx in rows {
            assert!(
                range.contains(&row_idx),
                "{ctx} ({label}): planned_row_range() {range:?} missed remaining file row {row_idx} \
                 (emitted_before={emitted})"
            );
        }
    };

    for snap in snapshots {
        check_subset(
            &snap.planned,
            &snap.expected_remaining_under_plan,
            "plan_at_boundary",
            snap.emitted_before,
        );
        if snap.widen_epoch == final_widen_epoch {
            check_subset(
                &snap.planned,
                &emitted_file_indices[snap.emitted_before..],
                "actual_remaining",
                snap.emitted_before,
            );
        }
    }
}

/// Builds a randomized file-level or per-RG selection together with its exact
/// distinct-RG reference plan entries.
fn generate_selection(
    rng: &mut SplitMix64,
    fixture: &MatrixFixture,
    kind: SelKind,
) -> (Rows, par1_reader::Rows, Vec<RefPlanEntry>) {
    let total = fixture.rows.len();
    let split_mask = |mask: &[bool]| -> Vec<RefPlanEntry> {
        let mut entries = Vec::new();
        for (rg, &len) in fixture.rg_sizes.iter().enumerate() {
            let start = fixture.rg_offsets[rg];
            let slice = mask[start..start + len].to_vec();
            if slice.iter().any(|&b| b) {
                entries.push(RefPlanEntry {
                    rg,
                    mask: slice,
                    apply_filters: true,
                    skipped: false,
                });
            }
        }
        entries
    };

    match kind {
        SelKind::All => {
            let entries = fixture
                .rg_sizes
                .iter()
                .enumerate()
                .map(|(rg, &len)| RefPlanEntry {
                    rg,
                    mask: vec![true; len],
                    apply_filters: true,
                    skipped: false,
                })
                .collect();
            (Rows::all(), par1_reader::Rows::all(), entries)
        }
        SelKind::Sparse => match rng.next_usize(4) {
            0 => {
                // Sparse file indices (unsorted with occasional duplicates).
                let count = rng.next_usize(total / 2 + 1);
                let mut idxs = Vec::with_capacity(count);
                let mut mask = vec![false; total];
                for _ in 0..count {
                    let i = rng.next_usize(total);
                    idxs.push(i as u64);
                    mask[i] = true;
                }
                (
                    Rows::indices(idxs.clone()),
                    par1_reader::Rows::indices(idxs),
                    split_mask(&mask),
                )
            }
            1 => {
                // Union of sparse file ranges (including clamped/empty).
                let mut ranges = Vec::new();
                let mut mask = vec![false; total];
                for _ in 0..=rng.next_usize(4) {
                    let a = rng.next_usize(total + 5);
                    let b = rng.next_usize(total + 10);
                    ranges.push(a as u64..b as u64);
                    let s = a.min(total);
                    let e = b.min(total);
                    if s < e {
                        mask[s..e].fill(true);
                    }
                }
                (
                    Rows::ranges(ranges.clone()),
                    par1_reader::Rows::ranges(ranges),
                    split_mask(&mask),
                )
            }
            2 => {
                // Single file range.
                let a = rng.next_usize(total + 4);
                let b = rng.next_usize(total + 8);
                let mut mask = vec![false; total];
                let s = a.min(total);
                let e = b.min(total);
                if s < e {
                    mask[s..e].fill(true);
                }
                (
                    Rows::range(a as u64..b as u64),
                    par1_reader::Rows::range(a as u64..b as u64),
                    split_mask(&mask),
                )
            }
            _ => {
                // Explicit per-RG builder with reordered distinct RGs and mixed
                // filtered/unfiltered flags.
                let mut rgs: Vec<usize> = (0..fixture.rg_sizes.len()).collect();
                rng.shuffle(&mut rgs);
                let take = 1 + rng.next_usize(rgs.len());
                rgs.truncate(take);
                let mut ab = Rows::builder();
                let mut nb = par1_reader::Rows::builder();
                let mut entries = Vec::new();
                for rg in rgs {
                    let len = fixture.rg_sizes[rg];
                    let apply_filters = rng.next_bool(2, 3);
                    let mut m = vec![false; len];
                    let (ag, ng) = if len == 0 {
                        (GroupRows::all(), par1_reader::GroupRows::all())
                    } else if rng.next_bool(1, 2) {
                        let a = rng.next_usize(len + 2);
                        let b = rng.next_usize(len + 3);
                        let s = a.min(len);
                        let e = b.min(len);
                        if s < e {
                            m[s..e].fill(true);
                        }
                        (GroupRows::range(a..b), par1_reader::GroupRows::range(a..b))
                    } else {
                        let mut idxs = Vec::new();
                        for (i, slot) in m.iter_mut().enumerate() {
                            if rng.next_bool(1, 2) {
                                idxs.push(i);
                                *slot = true;
                            }
                        }
                        (
                            GroupRows::indices(idxs.clone()),
                            par1_reader::GroupRows::indices(idxs),
                        )
                    };
                    if apply_filters {
                        ab.push_row_group(rg, ag);
                        nb.push_row_group(rg, ng);
                    } else {
                        ab.push_row_group_unfiltered(rg, ag);
                        nb.push_row_group_unfiltered(rg, ng);
                    }
                    entries.push(RefPlanEntry {
                        rg,
                        mask: m,
                        apply_filters,
                        skipped: false,
                    });
                }
                (ab.build(), nb.build(), entries)
            }
        },
        SelKind::Mask => {
            if rng.next_bool(1, 2) {
                let bits: Vec<bool> = (0..total).map(|_| rng.next_bool(3, 5)).collect();
                let off = 1 + rng.next_usize(15);
                (
                    Rows::mask(make_sliced_bool_buf(&bits, off)),
                    par1_reader::Rows::mask(make_sliced_bit_buf(&bits, off)),
                    split_mask(&bits),
                )
            } else {
                let mut rgs: Vec<usize> = (0..fixture.rg_sizes.len()).collect();
                rng.shuffle(&mut rgs);
                let mut ab = Rows::builder();
                let mut nb = par1_reader::Rows::builder();
                let mut entries = Vec::new();
                for rg in rgs {
                    let len = fixture.rg_sizes[rg];
                    let bits: Vec<bool> = (0..len).map(|_| rng.next_bool(3, 5)).collect();
                    let off = 1 + rng.next_usize(13);
                    let apply_filters = rng.next_bool(2, 3);
                    let ag = GroupRows::mask(make_sliced_bool_buf(&bits, off));
                    let ng = par1_reader::GroupRows::mask(make_sliced_bit_buf(&bits, off));
                    if apply_filters {
                        ab.push_row_group(rg, ag);
                        nb.push_row_group(rg, ng);
                    } else {
                        ab.push_row_group_unfiltered(rg, ag);
                        nb.push_row_group_unfiltered(rg, ng);
                    }
                    entries.push(RefPlanEntry {
                        rg,
                        mask: bits,
                        apply_filters,
                        skipped: false,
                    });
                }
                (ab.build(), nb.build(), entries)
            }
        }
        SelKind::Exclusion => match rng.next_usize(5) {
            0 => {
                // Rows::exclude_indices
                let mut del = Vec::new();
                let mut mask = vec![true; total];
                for _ in 0..rng.next_usize(total / 2 + 1) {
                    let i = rng.next_usize(total);
                    del.push(i as u64);
                    mask[i] = false;
                }
                (
                    Rows::exclude_indices(del.clone()),
                    par1_reader::Rows::exclude_indices(del),
                    split_mask(&mask),
                )
            }
            1 => {
                // Rows::exclude_range
                let a = rng.next_usize(total + 3);
                let b = rng.next_usize(total + 6);
                let mut mask = vec![true; total];
                let s = a.min(total);
                let e = b.min(total);
                if s < e {
                    mask[s..e].fill(false);
                }
                (
                    Rows::exclude_range(a as u64..b as u64),
                    par1_reader::Rows::exclude_range(a as u64..b as u64),
                    split_mask(&mask),
                )
            }
            2 => {
                // Rows::exclude_ranges
                let mut rs = Vec::new();
                let mut mask = vec![true; total];
                for _ in 0..=rng.next_usize(3) {
                    let a = rng.next_usize(total + 3);
                    let b = rng.next_usize(total + 6);
                    rs.push(a as u64..b as u64);
                    let s = a.min(total);
                    let e = b.min(total);
                    if s < e {
                        mask[s..e].fill(false);
                    }
                }
                (
                    Rows::exclude_ranges(rs.clone()),
                    par1_reader::Rows::exclude_ranges(rs),
                    split_mask(&mask),
                )
            }
            3 => {
                // Rows::exclude_mask with non-zero sliced bit offset
                let del_bits: Vec<bool> = (0..total).map(|_| rng.next_bool(2, 5)).collect();
                let keep_bits: Vec<bool> = del_bits.iter().map(|&b| !b).collect();
                let off = 1 + rng.next_usize(15);
                (
                    Rows::exclude_mask(make_sliced_bool_buf(&del_bits, off)),
                    par1_reader::Rows::exclude_mask(make_sliced_bit_buf(&del_bits, off)),
                    split_mask(&keep_bits),
                )
            }
            _ => {
                // Per-RG GroupRows exclusions (indices, range, mask)
                let mut rgs: Vec<usize> = (0..fixture.rg_sizes.len()).collect();
                rng.shuffle(&mut rgs);
                let mut ab = Rows::builder();
                let mut nb = par1_reader::Rows::builder();
                let mut entries = Vec::new();
                for rg in rgs {
                    let len = fixture.rg_sizes[rg];
                    let apply_filters = rng.next_bool(2, 3);
                    let (ag, ng, keep) = match rng.next_usize(3) {
                        0 => {
                            let mut del = Vec::new();
                            let mut keep = vec![true; len];
                            for (i, slot) in keep.iter_mut().enumerate() {
                                if rng.next_bool(1, 3) {
                                    del.push(i);
                                    *slot = false;
                                }
                            }
                            (
                                GroupRows::exclude_indices(del.clone()),
                                par1_reader::GroupRows::exclude_indices(del),
                                keep,
                            )
                        }
                        1 => {
                            let a = rng.next_usize(len + 2);
                            let b = rng.next_usize(len + 4);
                            let mut keep = vec![true; len];
                            let s = a.min(len);
                            let e = b.min(len);
                            if s < e {
                                keep[s..e].fill(false);
                            }
                            (
                                GroupRows::exclude_range(a..b),
                                par1_reader::GroupRows::exclude_range(a..b),
                                keep,
                            )
                        }
                        _ => {
                            let del_bits: Vec<bool> =
                                (0..len).map(|_| rng.next_bool(1, 3)).collect();
                            let keep: Vec<bool> = del_bits.iter().map(|&b| !b).collect();
                            let off = 1 + rng.next_usize(11);
                            (
                                GroupRows::exclude_mask(make_sliced_bool_buf(&del_bits, off)),
                                par1_reader::GroupRows::exclude_mask(make_sliced_bit_buf(
                                    &del_bits, off,
                                )),
                                keep,
                            )
                        }
                    };
                    if apply_filters {
                        ab.push_row_group(rg, ag);
                        nb.push_row_group(rg, ng);
                    } else {
                        ab.push_row_group_unfiltered(rg, ag);
                        nb.push_row_group_unfiltered(rg, ng);
                    }
                    entries.push(RefPlanEntry {
                        rg,
                        mask: keep,
                        apply_filters,
                        skipped: false,
                    });
                }
                (ab.build(), nb.build(), entries)
            }
        },
    }
}

#[test]
fn seeded_randomized_differential_matrix() {
    let fixture = build_matrix_fixture(&[17, 0, 23, 19, 15]);
    let total = fixture.rows.len();

    let pf_arrow_eager = ParquetFile::open(
        &fixture.bytes,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Eager)
            .with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let pf_arrow_lazy = ParquetFile::open(
        &fixture.bytes,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let pf_native_eager = par1_reader::ParquetFile::open(
        &fixture.bytes,
        par1_reader::OpenOptions::new()
            .with_footer_mode(FooterMode::Eager)
            .with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let pf_native_lazy = par1_reader::ParquetFile::open(
        &fixture.bytes,
        par1_reader::OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();

    let mut rng = SplitMix64::new(0x51a7_c0de_2026_0911);

    // Axis coverage counters to prove every setting across all 8 axes runs.
    let mut cov_footer = [0usize; 2];
    let mut cov_pruning = [0usize; 2];
    let mut cov_order = [0usize; 2];
    let mut cov_fetch = [0usize; 3];
    let mut cov_driver = [0usize; 6];
    let mut cov_proj = [0usize; 3];
    let mut cov_sel = [0usize; 4];
    let mut cov_mut_enable = 0usize;
    let mut cov_mut_disable = 0usize;
    let mut cov_mut_skip = 0usize;
    let mut cov_mut_limit = 0usize;
    let mut fired_mid_scan_mutations = 0usize;
    let mut arrow_pull_mutations = 0usize;
    let mut native_pull_mutations = 0usize;
    let filter_first_page_requests = AtomicUsize::new(0);

    let all_drivers = [
        DriverKind::NativePull,
        DriverKind::NativeBlocking,
        DriverKind::NativeAsync,
        DriverKind::ArrowPull,
        DriverKind::ArrowBlocking,
        DriverKind::ArrowAsync,
    ];
    let all_projs = [
        ProjKind::PhysicalOnly,
        ProjKind::VirtualOnly,
        ProjKind::Mixed,
    ];
    let all_sels = [
        SelKind::All,
        SelKind::Sparse,
        SelKind::Mask,
        SelKind::Exclusion,
    ];
    let all_fetches = [
        FetchPolicy::Eager,
        FetchPolicy::FilterFirst,
        FetchPolicy::Adaptive,
    ];

    const TRIALS: usize = 60;
    for trial in 0..TRIALS {
        // Cycle deterministically through primary axes early, then sample
        // freely so every combination gets broad coverage.
        let footer_idx = if trial < 24 {
            trial % 2
        } else {
            rng.next_usize(2)
        };
        let pruning_idx = if trial < 24 {
            (trial / 2) % 2
        } else {
            rng.next_usize(2)
        };
        let order_idx = if trial < 24 {
            (trial / 4) % 2
        } else {
            rng.next_usize(2)
        };
        let fetch_idx = if trial < 24 {
            trial % 3
        } else {
            rng.next_usize(3)
        };
        let driver_idx = if trial < 24 {
            trial % 6
        } else {
            rng.next_usize(6)
        };
        let proj_idx = if trial < 24 {
            (trial / 3) % 3
        } else {
            rng.next_usize(3)
        };
        let sel_idx = if trial < 24 {
            trial % 4
        } else {
            rng.next_usize(4)
        };

        let footer_mode = if footer_idx == 0 {
            FooterMode::Eager
        } else {
            FooterMode::Lazy
        };
        let pruning = if pruning_idx == 0 {
            PruningOptions::ALL
        } else {
            PruningOptions::DECODE_ONLY
        };
        let filter_order = if order_idx == 0 {
            FilterOrder::Fixed
        } else {
            FilterOrder::Adaptive
        };
        let fetch_policy = all_fetches[fetch_idx];
        let driver = all_drivers[driver_idx];
        let proj_kind = all_projs[proj_idx];
        let sel_kind = all_sels[sel_idx];

        cov_footer[footer_idx] += 1;
        cov_pruning[pruning_idx] += 1;
        cov_order[order_idx] += 1;
        cov_fetch[fetch_idx] += 1;
        cov_driver[driver_idx] += 1;
        cov_proj[proj_idx] += 1;
        cov_sel[sel_idx] += 1;

        // Projection
        let all_phys = ["id", "score", "dict_tag", "plain_note", "meta"];
        let mut phys_cols: Vec<&'static str> = match proj_kind {
            ProjKind::VirtualOnly => Vec::new(),
            ProjKind::PhysicalOnly | ProjKind::Mixed => {
                let mut picked: Vec<&'static str> = all_phys
                    .iter()
                    .copied()
                    .filter(|_| rng.next_bool(3, 5))
                    .collect();
                if picked.is_empty() {
                    picked.push(rng.choose(&all_phys));
                }
                picked
            }
        };
        phys_cols.sort_by_key(|c| all_phys.iter().position(|x| x == c).unwrap());

        let vcols: Vec<RefVCol> = match proj_kind {
            ProjKind::PhysicalOnly => Vec::new(),
            ProjKind::VirtualOnly => {
                // Occasionally include pure `Columns::None` with 0 virtuals,
                // mostly 1..=3 virtuals.
                if trial % 18 == 17 {
                    Vec::new()
                } else {
                    vec![
                        RefVCol::RowNum {
                            name: "_rn".to_owned(),
                            offset: rng.choose(&[0i64, 1000, -50]),
                            ext_tagged: rng.next_bool(1, 2),
                        },
                        RefVCol::RgIdx {
                            name: "_rg".to_owned(),
                            ext_tagged: rng.next_bool(1, 2),
                        },
                    ]
                }
            }
            ProjKind::Mixed => {
                let mut vs = vec![RefVCol::RowNum {
                    name: "_rn_mix".to_owned(),
                    offset: rng.choose(&[0i64, 5000, -100]),
                    ext_tagged: rng.next_bool(1, 2),
                }];
                if rng.next_bool(2, 3) {
                    vs.push(RefVCol::RgIdx {
                        name: "_rg_mix".to_owned(),
                        ext_tagged: rng.next_bool(1, 2),
                    });
                }
                vs
            }
        };

        let columns = if phys_cols.is_empty() {
            Columns::None
        } else {
            Columns::names(phys_cols.iter().copied())
        };

        // Filters (0..=3 conjunctive filters mixing physical, virtual, dynamic,
        // and opaque callbacks)
        let mut filters = Vec::new();
        let filter_count = rng.next_usize(4);
        for _ in 0..filter_count {
            let f = match rng.next_usize(12) {
                0 => RefFilter::GrpGe(rng.choose(&[0, 5, 2005, 3003])),
                1 => RefFilter::GrpLe(rng.choose(&[2018, 3015, 4010])),
                2 => RefFilter::ScoreGeOrNull(rng.choose(&[-10, 0, 5]), rng.next_bool(1, 2)),
                3 => RefFilter::BloomEq(rng.choose(&[0, 501, 1000])),
                4 => RefFilter::DictTagIn(
                    if rng.next_bool(1, 2) {
                        vec!["alpha", "gamma"]
                    } else {
                        vec!["beta", "delta"]
                    },
                    rng.next_bool(1, 2),
                ),
                5 => RefFilter::NoteContains(rng.choose(&["hit-", "rg", "x"])),
                6 => RefFilter::MetaWeightGe(rng.choose(&[-5, 100, 220]), rng.next_bool(1, 2)),
                7 => {
                    let lo = rng.next_usize(total / 2) as i64;
                    let hi = lo + 10 + rng.next_usize(total) as i64;
                    RefFilter::RowNumRange(lo, hi)
                }
                8 => {
                    let mut rgs: Vec<i64> = (0..fixture.rg_sizes.len() as i64)
                        .filter(|_| rng.next_bool(3, 5))
                        .collect();
                    if rgs.is_empty() {
                        rgs.push(2);
                    }
                    RefFilter::RgIn(rgs)
                }
                9 => {
                    let bounds = if rng.next_bool(3, 4) {
                        let lo = rng.next_usize(total / 2) as i64;
                        Some((lo, lo + 25))
                    } else {
                        None
                    };
                    RefFilter::DynamicRowNum(bounds)
                }
                10 => {
                    if let Some(RefVCol::RowNum { name, offset, .. }) = vcols.first() {
                        RefFilter::NamedVirtualGe {
                            name: name.clone(),
                            offset: *offset,
                            bound: *offset + rng.next_usize(total / 2) as i64,
                        }
                    } else {
                        RefFilter::OpaqueScoreMod {
                            modulus: 2,
                            remainder: rng.next_usize(2) as i64,
                            passes_null: rng.next_bool(1, 2),
                        }
                    }
                }
                _ => {
                    if rng.next_bool(1, 2) {
                        RefFilter::OpaqueRnMod {
                            modulus: 3,
                            remainder: rng.next_usize(3) as i64,
                        }
                    } else {
                        RefFilter::OpaqueBatchIdPlusRn { modulus: 4 }
                    }
                }
            };
            filters.push(f);
        }

        // Selection
        let (arrow_rows, native_rows, mut ref_plan) =
            generate_selection(&mut rng, &fixture, sel_kind);

        // Offset, limit, batch_size, window_bytes
        let offset = if rng.next_bool(1, 2) {
            0
        } else {
            rng.next_usize(8)
        };
        let initial_limit = if rng.next_bool(1, 2) {
            None
        } else {
            Some(rng.next_usize(25))
        };
        let batch_size = rng.choose(&[1usize, 3, 5, 11, 32]);
        let window_bytes = rng.choose(&[128usize, 512, 4096]);

        // Schedule RG-boundary mutations when running a pull driver!
        let is_pull = matches!(driver, DriverKind::ArrowPull | DriverKind::NativePull);
        let mut scheduled_mutations: Vec<(usize, BoundaryMutation)> = Vec::new();
        if is_pull && !ref_plan.is_empty() {
            // Up to 2 mutations: at boundary 0 (before start) and/or at a later
            // RG boundary mid-scan.
            let num_muts = 1 + rng.next_usize(2);
            for m_idx in 0..num_muts {
                let trigger_boundary = if m_idx == 0 { 0 } else { 1 + rng.next_usize(2) };
                let target_rg = ref_plan[rng.next_usize(ref_plan.len())].rg;
                let mutation = match (trial + m_idx) % 4 {
                    0 => BoundaryMutation::SetFilterEnabled {
                        target_rg,
                        enabled: true,
                    },
                    1 => BoundaryMutation::SetFilterEnabled {
                        target_rg,
                        enabled: false,
                    },
                    2 => BoundaryMutation::SkipRowGroup { target_rg },
                    _ => BoundaryMutation::TightenLimit {
                        remaining: rng.next_usize(12),
                    },
                };
                scheduled_mutations.push((trigger_boundary, mutation));
            }
        }

        let expected_schema_names: Vec<String> = phys_cols
            .iter()
            .map(|s| (*s).to_owned())
            .chain(vcols.iter().map(|vc| vc.name().to_owned()))
            .collect();

        let ctx = format!(
            "trial={trial} footer={footer_mode:?} pruning={pruning:?} order={filter_order:?} \
             fetch={fetch_policy:?} driver={driver:?} proj={proj_kind:?} sel={sel_kind:?} \
             off={offset} lim={initial_limit:?} bs={batch_size} muts={scheduled_mutations:?}"
        );

        let mut effective_limit = initial_limit;
        let mut boundary_snapshots: Vec<BoundarySnapshot> = Vec::new();
        let mut widen_epoch = 0usize;
        let has_filters = !filters.is_empty();

        let record_snapshot = |snapshots: &mut Vec<BoundarySnapshot>,
                               emitted_before: usize,
                               planned: Option<Range<u64>>,
                               plan_now: &[RefPlanEntry],
                               lim_now: Option<usize>,
                               epoch: usize| {
            let (_, idxs) = reference_eval_plan(
                &fixture, plan_now, &filters, &phys_cols, &vcols, offset, lim_now,
            );
            let remaining = if emitted_before <= idxs.len() {
                idxs[emitted_before..].to_vec()
            } else {
                Vec::new()
            };
            snapshots.push(BoundarySnapshot {
                emitted_before,
                planned,
                expected_remaining_under_plan: remaining,
                widen_epoch: epoch,
            });
        };

        let got_batches: Vec<RecordBatch> = match driver {
            DriverKind::ArrowPull | DriverKind::ArrowBlocking | DriverKind::ArrowAsync => {
                let pf = if footer_idx == 0 {
                    &pf_arrow_eager
                } else {
                    &pf_arrow_lazy
                };
                let mut opts = ScanOptions::new()
                    .with_columns(columns.clone())
                    .with_virtual_columns(vcols.iter().map(RefVCol::to_arrow))
                    .with_rows(arrow_rows)
                    .with_filters(filters.iter().map(RefFilter::to_arrow))
                    .with_pruning(pruning)
                    .with_filter_order(filter_order)
                    .with_fetch_policy(fetch_policy)
                    .with_io_hints(IoHints::REMOTE)
                    .with_batch_size(batch_size)
                    .with_window_bytes(window_bytes)
                    .with_offset(offset);
                if let Some(lim) = initial_limit {
                    opts = opts.with_limit(lim);
                }
                let mut scan = pf.scan(opts).unwrap();
                let scan_schema_names: Vec<String> = scan
                    .schema()
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect();
                assert_eq!(
                    scan_schema_names, expected_schema_names,
                    "{ctx}: scan schema"
                );
                record_snapshot(
                    &mut boundary_snapshots,
                    0,
                    scan.planned_row_range().unwrap(),
                    &ref_plan,
                    effective_limit,
                    widen_epoch,
                );

                match driver {
                    DriverKind::ArrowBlocking => drive_arrow_blocking(scan, fixture.bytes.clone()),
                    DriverKind::ArrowAsync => drive_arrow_async(scan, fixture.bytes.clone()),
                    DriverKind::ArrowPull => {
                        let mut batches = Vec::new();
                        let mut reqs = Vec::new();
                        let mut emitted_rows = 0usize;
                        let mut boundary_count = 0usize;
                        let mut applied = vec![false; scheduled_mutations.len()];
                        let mut last_boundary_peek = None;
                        let mut saw_initial_boundary = false;

                        loop {
                            if scan.is_at_row_group_boundary() {
                                let cur_peek = scan.peek_row_group_index();
                                let is_new_boundary =
                                    !saw_initial_boundary || cur_peek != last_boundary_peek;
                                if is_new_boundary {
                                    if saw_initial_boundary {
                                        boundary_count += 1;
                                    } else {
                                        saw_initial_boundary = true;
                                    }
                                    last_boundary_peek = cur_peek;

                                    for (idx, (trig, mutation)) in
                                        scheduled_mutations.iter().enumerate()
                                    {
                                        if !applied[idx] && *trig == boundary_count {
                                            arrow_pull_mutations += 1;
                                            if boundary_count > 0 {
                                                fired_mid_scan_mutations += 1;
                                            }
                                            match *mutation {
                                                BoundaryMutation::SetFilterEnabled {
                                                    target_rg,
                                                    enabled,
                                                } => {
                                                    let changed = scan
                                                        .set_row_group_filter_enabled(
                                                            target_rg, enabled,
                                                        );
                                                    if enabled {
                                                        cov_mut_enable += 1;
                                                    } else {
                                                        cov_mut_disable += 1;
                                                    }
                                                    if changed && !enabled {
                                                        widen_epoch += 1;
                                                    }
                                                }
                                                BoundaryMutation::SkipRowGroup { target_rg } => {
                                                    let _ = scan.skip_row_group(target_rg);
                                                    cov_mut_skip += 1;
                                                }
                                                BoundaryMutation::TightenLimit { remaining } => {
                                                    scan.tighten_limit(remaining);
                                                    cov_mut_limit += 1;
                                                }
                                            }
                                            apply_ref_mutation(
                                                &mut ref_plan,
                                                cur_peek,
                                                emitted_rows,
                                                &mut effective_limit,
                                                has_filters,
                                                mutation,
                                            );
                                            applied[idx] = true;
                                        }
                                    }
                                    record_snapshot(
                                        &mut boundary_snapshots,
                                        emitted_rows,
                                        scan.planned_row_range().unwrap(),
                                        &ref_plan,
                                        effective_limit,
                                        widen_epoch,
                                    );
                                }
                            }

                            match scan.poll_batch().unwrap() {
                                ScanPoll::Ready(b) => {
                                    emitted_rows += b.num_rows();
                                    batches.push(b);
                                }
                                ScanPoll::RowGroupSkipped { .. } => {}
                                ScanPoll::NeedIo => {
                                    scan.drain_requests(&mut reqs);
                                    for req in std::mem::take(&mut reqs) {
                                        if fetch_policy == FetchPolicy::FilterFirst
                                            && (req.kind == RangeKind::DataPage
                                                || req.page.is_some())
                                        {
                                            filter_first_page_requests
                                                .fetch_add(1, Ordering::Relaxed);
                                        }
                                        let slice = fixture.bytes.slice(
                                            req.range.start as usize..req.range.end as usize,
                                        );
                                        scan.complete(req.id, slice).unwrap();
                                    }
                                }
                                ScanPoll::Finished => {
                                    assert_eq!(scan.planned_row_range().unwrap(), None, "{ctx}");
                                    break;
                                }
                            }
                        }
                        batches
                    }
                    _ => unreachable!(),
                }
            }
            DriverKind::NativePull | DriverKind::NativeBlocking | DriverKind::NativeAsync => {
                let pf = if footer_idx == 0 {
                    &pf_native_eager
                } else {
                    &pf_native_lazy
                };
                let mut opts = par1_reader::ScanOptions::new()
                    .with_columns(columns.clone())
                    .with_virtual_columns(vcols.iter().map(RefVCol::to_native))
                    .with_rows(native_rows)
                    .with_filters(filters.iter().map(RefFilter::to_native))
                    .with_pruning(pruning)
                    .with_filter_order(filter_order)
                    .with_fetch_policy(fetch_policy)
                    .with_io_hints(IoHints::REMOTE)
                    .with_batch_size(batch_size)
                    .with_window_bytes(window_bytes)
                    .with_offset(offset);
                if let Some(lim) = initial_limit {
                    opts = opts.with_limit(lim);
                }
                let mut scan = pf.scan(opts).unwrap();
                let arrow_from_ir = schema_to_arrow(scan.schema()).unwrap();
                let scan_schema_names: Vec<String> = arrow_from_ir
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect();
                assert_eq!(
                    scan_schema_names, expected_schema_names,
                    "{ctx}: native scan schema"
                );
                record_snapshot(
                    &mut boundary_snapshots,
                    0,
                    scan.planned_row_range().unwrap(),
                    &ref_plan,
                    effective_limit,
                    widen_epoch,
                );

                let ir_batches = match driver {
                    DriverKind::NativeBlocking => {
                        drive_native_blocking(scan, fixture.bytes.clone())
                    }
                    DriverKind::NativeAsync => drive_native_async(scan, fixture.bytes.clone()),
                    DriverKind::NativePull => {
                        let mut batches = Vec::new();
                        let mut reqs = Vec::new();
                        let mut emitted_rows = 0usize;
                        let mut boundary_count = 0usize;
                        let mut applied = vec![false; scheduled_mutations.len()];
                        let mut last_boundary_peek = None;
                        let mut saw_initial_boundary = false;

                        loop {
                            if scan.is_at_row_group_boundary() {
                                let cur_peek = scan.peek_row_group_index();
                                let is_new_boundary =
                                    !saw_initial_boundary || cur_peek != last_boundary_peek;
                                if is_new_boundary {
                                    if saw_initial_boundary {
                                        boundary_count += 1;
                                    } else {
                                        saw_initial_boundary = true;
                                    }
                                    last_boundary_peek = cur_peek;

                                    for (idx, (trig, mutation)) in
                                        scheduled_mutations.iter().enumerate()
                                    {
                                        if !applied[idx] && *trig == boundary_count {
                                            native_pull_mutations += 1;
                                            if boundary_count > 0 {
                                                fired_mid_scan_mutations += 1;
                                            }
                                            match *mutation {
                                                BoundaryMutation::SetFilterEnabled {
                                                    target_rg,
                                                    enabled,
                                                } => {
                                                    let changed = scan
                                                        .set_row_group_filter_enabled(
                                                            target_rg, enabled,
                                                        );
                                                    if enabled {
                                                        cov_mut_enable += 1;
                                                    } else {
                                                        cov_mut_disable += 1;
                                                    }
                                                    if changed && !enabled {
                                                        widen_epoch += 1;
                                                    }
                                                }
                                                BoundaryMutation::SkipRowGroup { target_rg } => {
                                                    let _ = scan.skip_row_group(target_rg);
                                                    cov_mut_skip += 1;
                                                }
                                                BoundaryMutation::TightenLimit { remaining } => {
                                                    scan.tighten_limit(remaining);
                                                    cov_mut_limit += 1;
                                                }
                                            }
                                            apply_ref_mutation(
                                                &mut ref_plan,
                                                cur_peek,
                                                emitted_rows,
                                                &mut effective_limit,
                                                has_filters,
                                                mutation,
                                            );
                                            applied[idx] = true;
                                        }
                                    }
                                    record_snapshot(
                                        &mut boundary_snapshots,
                                        emitted_rows,
                                        scan.planned_row_range().unwrap(),
                                        &ref_plan,
                                        effective_limit,
                                        widen_epoch,
                                    );
                                }
                            }

                            match scan.poll_batch().unwrap() {
                                ScanPoll::Ready(b) => {
                                    emitted_rows += b.num_rows();
                                    batches.push(b);
                                }
                                ScanPoll::RowGroupSkipped { .. } => {}
                                ScanPoll::NeedIo => {
                                    scan.drain_requests(&mut reqs);
                                    for req in std::mem::take(&mut reqs) {
                                        if fetch_policy == FetchPolicy::FilterFirst
                                            && (req.kind == RangeKind::DataPage
                                                || req.page.is_some())
                                        {
                                            filter_first_page_requests
                                                .fetch_add(1, Ordering::Relaxed);
                                        }
                                        let slice = fixture.bytes.slice(
                                            req.range.start as usize..req.range.end as usize,
                                        );
                                        scan.complete(req.id, slice).unwrap();
                                    }
                                }
                                ScanPoll::Finished => {
                                    assert_eq!(scan.planned_row_range().unwrap(), None, "{ctx}");
                                    break;
                                }
                            }
                        }
                        batches
                    }
                    _ => unreachable!(),
                };
                ir_batches_to_arrow(ir_batches)
            }
        };

        let (expected_rows, expected_file_indices) = reference_eval_plan(
            &fixture,
            &ref_plan,
            &filters,
            &phys_cols,
            &vcols,
            offset,
            effective_limit,
        );
        let got_rows = decode_output_batches(
            &got_batches,
            &expected_schema_names,
            &phys_cols,
            &vcols,
            &ctx,
        );
        assert_eq!(got_rows, expected_rows, "{ctx}: emitted rows mismatch");
        assert_planned_ranges_sound(
            &boundary_snapshots,
            widen_epoch,
            &expected_file_indices,
            &ctx,
        );
    }

    // Assert every setting on all 8 axes was actually exercised.
    assert!(
        cov_footer.iter().all(|&c| c > 0),
        "footer coverage: {cov_footer:?}"
    );
    assert!(
        cov_pruning.iter().all(|&c| c > 0),
        "pruning coverage: {cov_pruning:?}"
    );
    assert!(
        cov_order.iter().all(|&c| c > 0),
        "filter_order coverage: {cov_order:?}"
    );
    assert!(
        cov_fetch.iter().all(|&c| c > 0),
        "fetch_policy coverage: {cov_fetch:?}"
    );
    assert!(
        cov_driver.iter().all(|&c| c > 0),
        "driver coverage: {cov_driver:?}"
    );
    assert!(
        cov_proj.iter().all(|&c| c > 0),
        "projection coverage: {cov_proj:?}"
    );
    assert!(
        cov_sel.iter().all(|&c| c > 0),
        "selection coverage: {cov_sel:?}"
    );
    assert!(cov_mut_enable > 0 && cov_mut_disable > 0 && cov_mut_skip > 0 && cov_mut_limit > 0);
    assert!(
        fired_mid_scan_mutations > 0,
        "must fire mid-scan RG-boundary mutations"
    );
    assert!(arrow_pull_mutations > 0 && native_pull_mutations > 0);
    assert!(
        filter_first_page_requests.load(Ordering::Relaxed) > 0,
        "FilterFirst with IoHints::REMOTE and page indexes must issue page-level requests"
    );

    // Explicitly cross-check exact Arrow == Native parity across all 6 drivers
    // on a single complex query with nested struct, virtual columns, sliced
    // exclusion mask, physical + virtual + dynamic + opaque filters, and
    // FilterFirst.
    let del_bits: Vec<bool> = (0..total).map(|i| i % 7 == 2).collect();
    let shared_dyn = StaticDynamicFilter::new(Some(ValuePredicate::Range {
        lower: Some((ScalarValue::Int64(5), true)),
        upper: Some((ScalarValue::Int64(68), true)),
    }));
    let arrow_opts = ScanOptions::new()
        .with_columns(Columns::names(["id", "score", "dict_tag", "meta"]))
        .with_virtual_columns(vec![
            VirtualColumn::row_number_with_offset("rn", 200),
            VirtualColumn::row_group_index("rg"),
        ])
        .with_rows(Rows::exclude_mask(make_sliced_bool_buf(&del_bits, 9)))
        .with_filter(col("score").ge(-5i64).or_null())
        .with_filter(ScanFilter::dynamic(
            row_number(),
            Arc::clone(&shared_dyn) as Arc<dyn DynamicPredicateSource>,
        ))
        .with_filter(ScanFilter::Column {
            column: row_number(),
            filter: Arc::new(ModArrayFilter {
                modulus: 2,
                remainder: 1,
                passes_null: false,
            }),
        })
        .with_fetch_policy(FetchPolicy::FilterFirst)
        .with_io_hints(IoHints::REMOTE)
        .with_batch_size(4)
        .with_offset(1)
        .with_limit(18);

    let native_opts = par1_reader::ScanOptions::new()
        .with_columns(Columns::names(["id", "score", "dict_tag", "meta"]))
        .with_virtual_columns(vec![
            par1_reader::VirtualColumn::row_number_with_offset("rn", 200),
            par1_reader::VirtualColumn::row_group_index("rg"),
        ])
        .with_rows(par1_reader::Rows::exclude_mask(make_sliced_bit_buf(
            &del_bits, 9,
        )))
        .with_filter(col("score").ge(-5i64).or_null())
        .with_filter(par1_reader::ScanFilter::dynamic(
            row_number(),
            shared_dyn as Arc<dyn DynamicPredicateSource>,
        ))
        .with_filter(par1_reader::ScanFilter::Column {
            column: row_number(),
            filter: Arc::new(NativeModColumnFilter {
                modulus: 2,
                remainder: 1,
                passes_null: false,
            }),
        })
        .with_fetch_policy(FetchPolicy::FilterFirst)
        .with_io_hints(IoHints::REMOTE)
        .with_batch_size(4)
        .with_offset(1)
        .with_limit(18);

    let mut a_pull_scan = pf_arrow_lazy.scan(arrow_opts.clone()).unwrap();
    let a_pull = drive_arrow_pull(&mut a_pull_scan, &fixture.bytes);
    let a_block = drive_arrow_blocking(
        pf_arrow_eager.scan(arrow_opts.clone()).unwrap(),
        fixture.bytes.clone(),
    );
    let a_async = drive_arrow_async(
        pf_arrow_lazy.scan(arrow_opts).unwrap(),
        fixture.bytes.clone(),
    );
    let mut n_pull_scan = pf_native_lazy.scan(native_opts.clone()).unwrap();
    let n_pull = ir_batches_to_arrow(drive_native_pull(&mut n_pull_scan, &fixture.bytes));
    let n_block = ir_batches_to_arrow(drive_native_blocking(
        pf_native_eager.scan(native_opts.clone()).unwrap(),
        fixture.bytes.clone(),
    ));
    let n_async = ir_batches_to_arrow(drive_native_async(
        pf_native_lazy.scan(native_opts).unwrap(),
        fixture.bytes.clone(),
    ));

    for (name, batches) in [
        ("arrow_blocking", &a_block),
        ("arrow_async", &a_async),
        ("native_pull", &n_pull),
        ("native_blocking", &n_block),
        ("native_async", &n_async),
    ] {
        assert_batches_eq_exact(batches, &a_pull, name);
        // Also assert array-level equality on each batch if non-empty.
        if !batches.is_empty() && !a_pull.is_empty() {
            assert_eq!(batches[0].schema(), a_pull[0].schema(), "{name}: schema");
            assert_arrays_eq_exact(batches[0].column(0), a_pull[0].column(0), name);
        }
    }
}

// ============================================================================
// 6. Schema Resolution & Arrow Extension Preservation Invariants
// ============================================================================

#[test]
fn schema_resolution_and_extension_preservation_end_to_end_invariants() {
    use std::sync::Mutex;

    use arrow_array::BinaryArray;
    use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
    use par1_arrow::reader::{BatchFilter, FieldMatching, ParquetErrorKind};
    use par1_arrow::schema::PARQUET_FIELD_ID_META_KEY;
    use par1_arrow::schema::read::{ArrowSchemaOptions, parquet_to_arrow};

    let ext = |name: &str, payload: &str, user_k: &str, user_v: &str| {
        HashMap::from([
            (EXTENSION_TYPE_NAME_KEY.to_owned(), name.to_owned()),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), payload.to_owned()),
            (user_k.to_owned(), user_v.to_owned()),
        ])
    };

    // Build an Arrow-backed Parquet file with embedded ARROW:schema covering:
    // - s_view (Utf8View, ext.a)
    // - s_utf8 (Utf8, ext.a)
    // - s_override (Utf8View, ext.emb)
    // - s_orphan (Utf8, ext.keep)
    // - pt (Struct<x: Int32, y: Int32>, ext.pt)
    // - outer (Struct<a: Struct<p: Int32, q: Int32> (ext.inner), b: Int32>, ext.outer)
    // - items (List<Struct<s: Utf8, n: Int32> (ext.elem)>, ext.list)
    // - m (Map<Utf8, Struct<v1: Int32, v2: Int32> (ext.val)> (ext.entries, sorted=false), ext.map)
    let pt_fields = Fields::from(vec![
        Field::new("x", DataType::Int32, false).with_metadata(ext("ext.pt_x", "px", "x.k", "1")),
        Field::new("y", DataType::Int32, false),
    ]);
    let inner_fields = Fields::from(vec![
        Field::new("p", DataType::Int32, false),
        Field::new("q", DataType::Int32, false),
    ]);
    let inner_field = Arc::new(
        Field::new("a", DataType::Struct(inner_fields.clone()), false).with_metadata(ext(
            "ext.inner",
            "pi",
            "inner.keep",
            "1",
        )),
    );
    let outer_fields = Fields::from(vec![
        inner_field.clone(),
        Arc::new(Field::new("b", DataType::Int32, false).with_metadata(ext(
            "ext.outer_b",
            "pb",
            "b.k",
            "1",
        ))),
    ]);
    let elem_fields = Fields::from(vec![
        Field::new("s", DataType::Utf8, false),
        Field::new("n", DataType::Int32, false),
    ]);
    let elem_field = Arc::new(
        Field::new("item", DataType::Struct(elem_fields.clone()), false).with_metadata(ext(
            "ext.elem",
            "pe",
            "elem.keep",
            "1",
        )),
    );
    let val_fields = Fields::from(vec![
        Field::new("v1", DataType::Int32, false).with_metadata(ext("ext.m_v1", "pv1", "v1.k", "1")),
        Field::new("v2", DataType::Int32, false),
    ]);
    let val_field = Arc::new(
        Field::new("value", DataType::Struct(val_fields.clone()), false)
            .with_metadata(ext("ext.val", "pv", "val.keep", "1")),
    );
    let entries_fields = Fields::from(vec![
        Arc::new(Field::new("key", DataType::Utf8, false).with_metadata(ext(
            "ext.m_key",
            "pk",
            "mk.k",
            "1",
        ))),
        val_field.clone(),
    ]);
    let entries_field =
        Arc::new(
            Field::new("entries", DataType::Struct(entries_fields.clone()), false)
                .with_metadata(ext("ext.entries", "pent", "entries.keep", "1")),
        );

    let embedded_schema = Arc::new(Schema::new(vec![
        Field::new("s_view", DataType::Utf8View, false)
            .with_metadata(ext("ext.a", "pa", "u", "view")),
        Field::new("s_utf8", DataType::Utf8, false).with_metadata(ext("ext.a", "pa", "u", "utf8")),
        Field::new("s_override", DataType::Utf8View, false)
            .with_metadata(ext("ext.emb", "pemb", "u", "ov")),
        Field::new("s_orphan", DataType::Utf8, false)
            .with_metadata(ext("ext.keep", "pkeep", "u", "orph")),
        Field::new("pt", DataType::Struct(pt_fields.clone()), false)
            .with_metadata(ext("ext.pt", "ppt", "pt.keep", "1")),
        Field::new("outer", DataType::Struct(outer_fields.clone()), false).with_metadata(ext(
            "ext.outer",
            "pout",
            "outer.keep",
            "1",
        )),
        Field::new("items", DataType::List(elem_field.clone()), false).with_metadata(ext(
            "ext.list",
            "pl",
            "list.keep",
            "1",
        )),
        Field::new("m", DataType::Map(entries_field.clone(), false), false)
            .with_metadata(ext("ext.map", "pm", "map.keep", "1")),
    ]));

    let pt_arr = StructArray::new(
        pt_fields,
        vec![
            Arc::new(Int32Array::from(vec![10, 20, 30])),
            Arc::new(Int32Array::from(vec![100, 200, 300])),
        ],
        None,
    );
    let inner_arr = StructArray::new(
        inner_fields,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(Int32Array::from(vec![4, 5, 6])),
        ],
        None,
    );
    let outer_arr = StructArray::new(
        outer_fields,
        vec![
            Arc::new(inner_arr),
            Arc::new(Int32Array::from(vec![7, 8, 9])),
        ],
        None,
    );
    let elem_arr = StructArray::new(
        elem_fields,
        vec![
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
            Arc::new(Int32Array::from(vec![1, 2, 3])),
        ],
        None,
    );
    let list_arr = ListArray::new(
        elem_field,
        OffsetBuffer::new(vec![0i32, 1, 2, 3].into()),
        Arc::new(elem_arr),
        None,
    );
    let val_arr = StructArray::new(
        val_fields,
        vec![
            Arc::new(Int32Array::from(vec![11, 22, 33])),
            Arc::new(Int32Array::from(vec![44, 55, 66])),
        ],
        None,
    );
    let entries_arr = StructArray::new(
        entries_fields,
        vec![
            Arc::new(StringArray::from(vec!["k0", "k1", "k2"])),
            Arc::new(val_arr),
        ],
        None,
    );
    let map_arr = MapArray::new(
        entries_field,
        OffsetBuffer::new(vec![0i32, 1, 2, 3].into()),
        entries_arr,
        None,
        false,
    );

    let batch = RecordBatch::try_new(
        Arc::clone(&embedded_schema),
        vec![
            Arc::new(StringViewArray::from(vec!["v0", "v1", "v2"])),
            Arc::new(StringArray::from(vec!["u0", "u1", "u2"])),
            Arc::new(StringViewArray::from(vec!["o0", "o1", "o2"])),
            Arc::new(StringArray::from(vec!["r0", "r1", "r2"])),
            Arc::new(pt_arr),
            Arc::new(outer_arr),
            Arc::new(list_arr),
            Arc::new(map_arr),
        ],
    )
    .unwrap();

    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, Arc::clone(&embedded_schema), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let bytes = Bytes::from(buf);

    // Property 1 & 2: Final-type consistency & atomic replacement with force_view_types.
    let view_open =
        OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true));
    let file_view = ParquetFile::open(&bytes, view_open.clone()).unwrap();

    // Standalone force_view_types (no explicit hint): keeps Utf8View extensions, drops Utf8 extensions.
    assert_eq!(
        file_view.arrow_schema().field(0).data_type(),
        &DataType::Utf8View
    );
    assert_eq!(
        file_view.arrow_schema().field(0).extension_type_name(),
        Some("ext.a")
    );
    assert_eq!(
        file_view.arrow_schema().field(1).data_type(),
        &DataType::Utf8View
    );
    assert_eq!(
        file_view.arrow_schema().field(1).extension_type_name(),
        None
    );
    let fv_scan = file_view.scan(ScanOptions::new()).unwrap();
    let fv_expected = fv_scan.schema().clone();
    let fv_batches = drive_arrow_blocking(fv_scan, bytes.clone());
    assert_eq!(fv_batches[0].schema(), fv_expected);

    // Cross-path consistency (Property 4): parquet_to_arrow matches ParquetFile::open.
    let direct_arrow = parquet_to_arrow(
        file_view.parquet_schema(),
        file_view.footer().properties().key_value_metadata(),
        &ArrowSchemaOptions {
            use_embedded_arrow_schema: true,
            force_view_types: true,
            binary_as_string: false,
            int96: None,
        },
    )
    .unwrap();
    assert_eq!(
        file_view.arrow_schema().as_ref(),
        direct_arrow.schema().as_ref()
    );

    let explicit_view_hint = Arc::new(Schema::new(vec![
        // Plain Utf8 hint over embedded Utf8View(ext.a) + force_view_types -> final Utf8View keeps ext.a.
        Field::new("s_view", DataType::Utf8, false)
            .with_metadata(HashMap::from([("exp".to_owned(), "1".to_owned())])),
        // Plain Utf8 hint over embedded Utf8(ext.a) + force_view_types -> final Utf8View drops ext.a.
        Field::new("s_utf8", DataType::Utf8, false)
            .with_metadata(HashMap::from([("exp".to_owned(), "2".to_owned())])),
        // Explicit Utf8(ext.exp) invalidated by force_view_types -> drops ext.exp, never resurrects ext.emb.
        Field::new("s_override", DataType::Utf8, false)
            .with_metadata(ext("ext.exp", "pexp", "exp", "3")),
        // Orphan payload without name never leaks; embedded ext.keep is dropped by force_view_types here.
        Field::new("s_orphan", DataType::Utf8, false).with_metadata(HashMap::from([
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), "orphan".to_owned()),
            ("exp".to_owned(), "4".to_owned()),
        ])),
    ]));
    let hinted_view = file_view.with_schema_hint(explicit_view_hint).unwrap();
    let hv_schema = hinted_view.arrow_schema();
    assert_eq!(hv_schema.field(0).data_type(), &DataType::Utf8View);
    assert_eq!(hv_schema.field(0).extension_type_name(), Some("ext.a"));
    assert_eq!(hv_schema.field(0).extension_type_metadata(), Some("pa"));
    assert_eq!(hv_schema.field(1).data_type(), &DataType::Utf8View);
    assert_eq!(hv_schema.field(1).extension_type_name(), None);
    assert_eq!(hv_schema.field(1).extension_type_metadata(), None);
    assert_eq!(hv_schema.field(2).data_type(), &DataType::Utf8View);
    assert_eq!(hv_schema.field(2).extension_type_name(), None);
    assert_eq!(hv_schema.field(2).extension_type_metadata(), None);
    assert_eq!(hv_schema.field(3).data_type(), &DataType::Utf8View);
    assert_eq!(hv_schema.field(3).extension_type_name(), None);
    assert_eq!(hv_schema.field(3).extension_type_metadata(), None);
    let hv_scan = hinted_view.scan(ScanOptions::new()).unwrap();
    let hv_expected = hv_scan.schema().clone();
    let hv_batches = drive_arrow_blocking(hv_scan, bytes.clone());
    assert_eq!(hv_batches[0].schema(), hv_expected);

    // Without force_view_types: orphan payload in explicit is ignored and embedded ext.keep survives;
    // Map sorted=true hint drops ONLY ext.map while keeping ext.entries and ext.val.
    let file_default = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    let explicit_map_sorted = Arc::new(Schema::new(vec![
        Field::new("s_orphan", DataType::Utf8, false).with_metadata(HashMap::from([(
            EXTENSION_TYPE_METADATA_KEY.to_owned(),
            "orphan".to_owned(),
        )])),
        Field::new(
            "m",
            DataType::Map(
                Arc::new(Field::new(
                    "entries",
                    DataType::Struct(Fields::from(vec![
                        Field::new("key", DataType::Utf8, false),
                        Field::new(
                            "value",
                            DataType::Struct(Fields::from(vec![
                                Field::new("v1", DataType::Int32, false),
                                Field::new("v2", DataType::Int32, false),
                            ])),
                            false,
                        ),
                    ])),
                    false,
                )),
                true,
            ),
            false,
        ),
    ]));
    let hinted_default = file_default.with_schema_hint(explicit_map_sorted).unwrap();
    assert_eq!(
        hinted_default.arrow_schema().field(3).extension_type_name(),
        Some("ext.keep")
    );
    assert_eq!(
        hinted_default
            .arrow_schema()
            .field(3)
            .extension_type_metadata(),
        Some("pkeep")
    );
    let m_f = hinted_default.arrow_schema().field(7);
    assert_eq!(m_f.extension_type_name(), None);
    assert_eq!(
        m_f.metadata().get("map.keep").map(String::as_str),
        Some("1")
    );
    let DataType::Map(ent_f, true) = m_f.data_type() else {
        panic!("expected sorted Map");
    };
    assert_eq!(ent_f.extension_type_name(), Some("ext.entries"));
    let DataType::Struct(kv) = ent_f.data_type() else {
        panic!("expected entries Struct");
    };
    assert_eq!(kv[1].extension_type_name(), Some("ext.val"));
    let hd_scan = hinted_default.scan(ScanOptions::new()).unwrap();
    let hd_expected = hd_scan.schema().clone();
    let hd_batches = drive_arrow_blocking(hd_scan, bytes.clone());
    assert_eq!(hd_batches[0].schema(), hd_expected);

    // Property 3, 4 & 5: Nested partial projection + unchanged child extension preservation +
    // scan.schema() == RecordBatch::schema() + virtual column isolation + ScanFilter::Batch split.
    let seen_batch_filter_schemas: Arc<Mutex<Vec<Arc<Schema>>>> = Arc::new(Mutex::new(Vec::new()));
    struct CaptureBatchSchema(Arc<Mutex<Vec<Arc<Schema>>>>);
    impl BatchFilter for CaptureBatchSchema {
        fn filter(&self, batch: &RecordBatch) -> par1_arrow::reader::Result<BooleanArray> {
            self.0.lock().unwrap().push(batch.schema());
            Ok(BooleanArray::from(BooleanBuffer::new_set(batch.num_rows())))
        }
    }

    let partial_opts = ScanOptions::new()
        .with_columns(Columns::from([
            ColumnSelector::path(["pt", "x"]),
            ColumnSelector::path(["outer", "a", "p"]),
            ColumnSelector::path(["outer", "b"]),
            ColumnSelector::path(["items", "list", "item", "s"]),
            ColumnSelector::path(["m", "entries", "value", "v1"]),
        ]))
        .with_virtual_column(VirtualColumn::row_number("_pos"))
        .with_filter(row_number().ge(0_i64))
        .with_filter(ScanFilter::Batch {
            columns: Columns::from([ColumnSelector::path(["pt", "x"]), row_number()]),
            filter: Arc::new(CaptureBatchSchema(Arc::clone(&seen_batch_filter_schemas))),
        });
    let partial_scan = file_default.scan(partial_opts).unwrap();
    let expected_partial_schema = partial_scan.schema().clone();
    let partial_batches = drive_arrow_blocking(partial_scan, bytes.clone());
    assert_eq!(partial_batches.len(), 1);
    assert_eq!(partial_batches[0].schema(), expected_partial_schema);

    // Every partially projected container lost its extension while retaining user metadata,
    // AND unchanged selected children kept their own extensions.
    let ps = partial_batches[0].schema();
    assert_eq!(ps.field(0).extension_type_name(), None);
    assert_eq!(ps.field(0).extension_type_metadata(), None);
    assert_eq!(
        ps.field(0).metadata().get("pt.keep").map(String::as_str),
        Some("1")
    );
    let DataType::Struct(pt_kids) = ps.field(0).data_type() else {
        panic!("expected pt Struct");
    };
    assert_eq!(pt_kids[0].extension_type_name(), Some("ext.pt_x"));
    assert_eq!(pt_kids[0].extension_type_metadata(), Some("px"));

    assert_eq!(ps.field(1).extension_type_name(), None);
    let DataType::Struct(outer_kids) = ps.field(1).data_type() else {
        panic!("expected outer Struct");
    };
    assert_eq!(outer_kids[0].extension_type_name(), None);
    assert_eq!(outer_kids[1].extension_type_name(), Some("ext.outer_b"));
    assert_eq!(outer_kids[1].extension_type_metadata(), Some("pb"));

    assert_eq!(ps.field(2).extension_type_name(), None);
    let DataType::List(list_elem) = ps.field(2).data_type() else {
        panic!("expected List");
    };
    assert_eq!(list_elem.extension_type_name(), None);

    assert_eq!(ps.field(3).extension_type_name(), None);
    let DataType::Map(m_ent, false) = ps.field(3).data_type() else {
        panic!("expected Map");
    };
    assert_eq!(m_ent.extension_type_name(), None);
    let DataType::Struct(m_kv) = m_ent.data_type() else {
        panic!("expected entries Struct");
    };
    assert_eq!(m_kv[0].extension_type_name(), Some("ext.m_key"));
    assert_eq!(m_kv[1].extension_type_name(), None);
    let DataType::Struct(m_val_kids) = m_kv[1].data_type() else {
        panic!("expected map value Struct");
    };
    assert_eq!(m_val_kids[0].extension_type_name(), Some("ext.m_v1"));
    assert_eq!(ps.field(4).name(), "_pos");

    // ScanFilter::Batch saw narrowed `pt` without stale `ext.pt` while keeping `ext.pt_x` and `row_number`.
    {
        let captured = seen_batch_filter_schemas.lock().unwrap();
        assert!(!captured.is_empty());
        assert_eq!(captured[0].field(0).extension_type_name(), None);
        let DataType::Struct(bf_pt_kids) = captured[0].field(0).data_type() else {
            panic!("expected pt Struct in ScanFilter::Batch");
        };
        assert_eq!(bf_pt_kids[0].extension_type_name(), Some("ext.pt_x"));
        assert_eq!(captured[0].field(1).data_type(), &DataType::Int64);
    }

    // Output selects FULL `pt` (keeps `ext.pt`) while `ScanFilter::Batch` projects partial `pt.x`
    // + `row_number()` (must drop `ext.pt` in ScanFilter::Batch only without affecting output).
    let split_bf_schemas: Arc<Mutex<Vec<Arc<Schema>>>> = Arc::new(Mutex::new(Vec::new()));
    let full_pt_and_key_opts = ScanOptions::new()
        .with_columns(Columns::from([
            ColumnSelector::name("pt"),
            ColumnSelector::path(["m", "entries", "key"]),
        ]))
        .with_virtual_column(VirtualColumn::row_group_index("_rg"))
        .with_filter(ScanFilter::Batch {
            columns: Columns::from([ColumnSelector::path(["pt", "x"]), row_number()]),
            filter: Arc::new(CaptureBatchSchema(Arc::clone(&split_bf_schemas))),
        });
    let full_scan = file_default.scan(full_pt_and_key_opts).unwrap();
    let full_schema = full_scan.schema().clone();
    let full_batches = drive_arrow_blocking(full_scan, bytes.clone());
    assert_eq!(full_batches[0].schema(), full_schema);
    assert_eq!(full_schema.field(0).extension_type_name(), Some("ext.pt"));
    assert_eq!(full_schema.field(1).extension_type_name(), Some("ext.map"));
    {
        let split_captured = split_bf_schemas.lock().unwrap();
        assert!(!split_captured.is_empty());
        assert_eq!(split_captured[0].field(0).extension_type_name(), None);
        let DataType::Struct(sbf_kids) = split_captured[0].field(0).data_type() else {
            panic!("expected narrowed pt Struct");
        };
        assert_eq!(sbf_kids.len(), 1);
        assert_eq!(sbf_kids[0].extension_type_name(), Some("ext.pt_x"));
    }

    // Filter-only virtual column (no output virtual columns) keeps `scan.schema() == file.arrow_schema()`.
    let filter_only_virt_scan = file_default
        .scan(ScanOptions::new().with_filter(row_number().ge(0_i64)))
        .unwrap();
    assert_eq!(
        filter_only_virt_scan.schema().as_ref(),
        file_default.arrow_schema().as_ref()
    );
    let fov_batches = drive_arrow_blocking(filter_only_virt_scan, bytes.clone());
    assert_eq!(
        fov_batches[0].schema().as_ref(),
        file_default.arrow_schema().as_ref()
    );

    // Property 5b: Explicit hint containers with nested virtual children drop explicit extensions
    // AND do NOT resurrect embedded extensions (while a plain hint with no extension keeps embedded).
    let nested_virt_ext_hint = Arc::new(Schema::new(vec![
        Field::new(
            "pt",
            DataType::Struct(Fields::from(vec![
                Field::new("x", DataType::Int32, false),
                Field::new("y", DataType::Int32, false),
                Field::new("_pos", DataType::Int64, false).with_extension_type(RowNumber),
            ])),
            false,
        )
        .with_metadata(ext("ext.virt_struct", "pv", "struct.user", "ok")),
        Field::new(
            "items",
            DataType::List(Arc::new(
                Field::new(
                    "item",
                    DataType::Struct(Fields::from(vec![
                        Field::new("s", DataType::Utf8, false),
                        Field::new("n", DataType::Int32, false),
                        Field::new("_pos", DataType::Int64, false).with_extension_type(RowNumber),
                    ])),
                    false,
                )
                .with_metadata(ext("ext.virt_elem", "pe", "el.user", "ok")),
            )),
            false,
        )
        .with_metadata(ext("ext.virt_list", "pl", "ls.user", "ok")),
        Field::new(
            "m",
            DataType::Map(
                Arc::new(
                    Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            Field::new("key", DataType::Utf8, false),
                            Field::new(
                                "value",
                                DataType::Struct(Fields::from(vec![
                                    Field::new("v1", DataType::Int32, false),
                                    Field::new("v2", DataType::Int32, false),
                                    Field::new("_pos", DataType::Int64, false)
                                        .with_extension_type(RowNumber),
                                ])),
                                false,
                            )
                            .with_metadata(ext(
                                "ext.virt_val",
                                "pv",
                                "mv.user",
                                "ok",
                            )),
                        ])),
                        false,
                    )
                    .with_metadata(ext(
                        "ext.virt_entries",
                        "pe",
                        "me.user",
                        "ok",
                    )),
                ),
                false,
            ),
            false,
        )
        .with_metadata(ext("ext.virt_map", "pm", "mm.user", "ok")),
    ]));
    for use_emb in [true, false] {
        let base_file = ParquetFile::open(
            &bytes,
            OpenOptions::new()
                .with_schema(SchemaOptions::new().with_use_embedded_arrow_schema(use_emb)),
        )
        .unwrap();
        let hinted_nv = base_file
            .with_schema_hint(Arc::clone(&nested_virt_ext_hint))
            .unwrap();
        let nvs = hinted_nv.arrow_schema();
        // Struct: drops explicit ext.virt_struct and NEVER resurrects embedded ext.pt.
        assert_eq!(nvs.field(4).extension_type_name(), None);
        assert_eq!(nvs.field(4).extension_type_metadata(), None);
        assert_eq!(
            nvs.field(4)
                .metadata()
                .get("struct.user")
                .map(String::as_str),
            Some("ok")
        );
        // List + elem: drops explicit extensions and NEVER resurrects embedded ext.list / ext.elem.
        assert_eq!(nvs.field(6).extension_type_name(), None);
        let DataType::List(nv_elem) = nvs.field(6).data_type() else {
            panic!("expected List");
        };
        assert_eq!(nv_elem.extension_type_name(), None);
        // Map + entries + value: drops all three explicit extensions and NEVER resurrects embedded.
        assert_eq!(nvs.field(7).extension_type_name(), None);
        let DataType::Map(nv_ent, false) = nvs.field(7).data_type() else {
            panic!("expected Map");
        };
        assert_eq!(nv_ent.extension_type_name(), None);
        let DataType::Struct(nv_kv) = nv_ent.data_type() else {
            panic!("expected Map entries");
        };
        assert_eq!(nv_kv[1].extension_type_name(), None);
    }

    // Plain explicit Struct<x, y, _pos> with NO extension still preserves embedded `ext.pt`.
    let nested_virt_plain_hint = Arc::new(Schema::new(vec![Field::new(
        "pt",
        DataType::Struct(Fields::from(vec![
            Field::new("x", DataType::Int32, false),
            Field::new("y", DataType::Int32, false),
            Field::new("_pos", DataType::Int64, false).with_extension_type(RowNumber),
        ])),
        false,
    )]));
    let hinted_nv_plain = file_default
        .with_schema_hint(nested_virt_plain_hint)
        .unwrap();
    assert_eq!(
        hinted_nv_plain
            .arrow_schema()
            .field(4)
            .extension_type_name(),
        Some("ext.pt")
    );

    // Property 7: Chained hint replacement (A then B == B alone) with embedded enabled & disabled.
    let hint_a = Arc::new(Schema::new(vec![
        Field::new("s_utf8", DataType::LargeUtf8, false).with_metadata(ext(
            "ext.hint_a",
            "pa",
            "from_a",
            "1",
        )),
    ]));
    let hint_b = Arc::new(Schema::new(vec![
        Field::new("s_utf8", DataType::Utf8View, false).with_metadata(ext(
            "ext.hint_b",
            "pb",
            "from_b",
            "2",
        )),
    ]));
    for use_emb in [true, false] {
        let base = ParquetFile::open(
            &bytes,
            OpenOptions::new()
                .with_schema(SchemaOptions::new().with_use_embedded_arrow_schema(use_emb)),
        )
        .unwrap();
        let chained = base
            .with_schema_hint(Arc::clone(&hint_a))
            .unwrap()
            .with_schema_hint(Arc::clone(&hint_b))
            .unwrap();
        let direct = base.with_schema_hint(Arc::clone(&hint_b)).unwrap();
        assert_eq!(chained.arrow_schema(), direct.arrow_schema());
        assert!(
            !chained
                .arrow_schema()
                .field(1)
                .metadata()
                .contains_key("from_a")
        );
        let b_chained =
            drive_arrow_blocking(chained.scan(ScanOptions::new()).unwrap(), bytes.clone());
        let b_direct =
            drive_arrow_blocking(direct.scan(ScanOptions::new()).unwrap(), bytes.clone());
        assert_batches_eq_exact(&b_chained, &b_direct, "chained_hint_replacement");
    }

    // Property 6: Requested schema ignores inference options, honors FieldId rename/reorder,
    // rejects incompatible/missing schemas, and strips invalidated parent extension on partial scan.
    let req_pair_fields = Fields::from(vec![
        Field::new("first", DataType::Int32, false).with_metadata(HashMap::from([(
            PARQUET_FIELD_ID_META_KEY.to_owned(),
            "103".to_owned(),
        )])),
        Field::new("second", DataType::Int32, false).with_metadata(HashMap::from([(
            PARQUET_FIELD_ID_META_KEY.to_owned(),
            "104".to_owned(),
        )])),
    ]);
    let req_base_schema = Arc::new(Schema::new(vec![
        Field::new("s_raw", DataType::Binary, false).with_metadata(HashMap::from([(
            PARQUET_FIELD_ID_META_KEY.to_owned(),
            "101".to_owned(),
        )])),
        Field::new("pair", DataType::Struct(req_pair_fields.clone()), false).with_metadata(
            HashMap::from([(PARQUET_FIELD_ID_META_KEY.to_owned(), "102".to_owned())]),
        ),
    ]));
    let req_batch = RecordBatch::try_new(
        Arc::clone(&req_base_schema),
        vec![
            Arc::new(BinaryArray::from_vec(vec![b"hello", b"world"])),
            Arc::new(StructArray::new(
                req_pair_fields,
                vec![
                    Arc::new(Int32Array::from(vec![1, 2])),
                    Arc::new(Int32Array::from(vec![3, 4])),
                ],
                None,
            )),
        ],
    )
    .unwrap();
    let mut req_buf = Vec::new();
    let mut req_writer =
        ArrowWriter::try_new(&mut req_buf, Arc::clone(&req_base_schema), None).unwrap();
    req_writer.write(&req_batch).unwrap();
    req_writer.close().unwrap();
    let req_bytes = Bytes::from(req_buf);

    let req_file_opts = OpenOptions::new().with_schema(
        SchemaOptions::new()
            .with_force_view_types(true)
            .with_binary_as_string(true)
            .with_field_matching(FieldMatching::FieldId),
    );
    let req_file = ParquetFile::open(&req_bytes, req_file_opts).unwrap();

    // Requested schema reorders and renames by FieldId and keeps Binary (NOT overridden by binary_as_string/force_view_types).
    let requested = Arc::new(Schema::new(vec![
        Field::new(
            "renamed_pair",
            DataType::Struct(Fields::from(vec![
                Field::new("a", DataType::Int32, false).with_metadata(HashMap::from([
                    (PARQUET_FIELD_ID_META_KEY.to_owned(), "103".to_owned()),
                    (EXTENSION_TYPE_NAME_KEY.to_owned(), "ext.req_a".to_owned()),
                ])),
                Field::new("b", DataType::Int32, false).with_metadata(HashMap::from([(
                    PARQUET_FIELD_ID_META_KEY.to_owned(),
                    "104".to_owned(),
                )])),
            ])),
            false,
        )
        .with_metadata(HashMap::from([
            (PARQUET_FIELD_ID_META_KEY.to_owned(), "102".to_owned()),
            (
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                "ext.req_pair".to_owned(),
            ),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), "prp".to_owned()),
            ("req.user".to_owned(), "keep".to_owned()),
        ])),
        Field::new("renamed_bin", DataType::Binary, false).with_metadata(HashMap::from([
            (PARQUET_FIELD_ID_META_KEY.to_owned(), "101".to_owned()),
            (EXTENSION_TYPE_NAME_KEY.to_owned(), "ext.req_bin".to_owned()),
        ])),
    ]));
    let remapped = req_file.with_requested_schema(requested).unwrap();
    assert_eq!(remapped.arrow_schema().field(0).name(), "renamed_pair");
    assert_eq!(
        remapped.arrow_schema().field(0).extension_type_name(),
        Some("ext.req_pair")
    );
    assert_eq!(
        remapped.arrow_schema().field(1).data_type(),
        &DataType::Binary
    );
    assert_eq!(
        remapped.arrow_schema().field(1).extension_type_name(),
        Some("ext.req_bin")
    );
    let full_remapped_scan = remapped.scan(ScanOptions::new()).unwrap();
    let full_remapped_schema = full_remapped_scan.schema().clone();
    let full_remapped_batches = drive_arrow_blocking(full_remapped_scan, req_bytes.clone());
    assert_eq!(full_remapped_batches[0].schema(), full_remapped_schema);

    // Partial scan projection on requested schema strips `ext.req_pair` from `renamed_pair`
    // while keeping unchanged selected child `ext.req_a`.
    let req_part_scan = remapped
        .scan(ScanOptions::new().with_columns(Columns::from([ColumnSelector::field_id(103)])))
        .unwrap();
    let req_part_schema = req_part_scan.schema().clone();
    let req_part_batches = drive_arrow_blocking(req_part_scan, req_bytes.clone());
    assert_eq!(req_part_batches[0].schema(), req_part_schema);
    assert_eq!(req_part_schema.field(0).extension_type_name(), None);
    assert_eq!(
        req_part_schema
            .field(0)
            .metadata()
            .get("req.user")
            .map(String::as_str),
        Some("keep")
    );
    let DataType::Struct(req_part_kids) = req_part_schema.field(0).data_type() else {
        panic!("expected Struct");
    };
    assert_eq!(req_part_kids[0].extension_type_name(), Some("ext.req_a"));

    // Missing, duplicate, and incompatible requested schemas fail with InvalidInput.
    for bad_req in [
        Arc::new(Schema::new(vec![
            Field::new("missing", DataType::Int32, true).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_owned(),
                "999".to_owned(),
            )])),
        ])),
        Arc::new(Schema::new(vec![
            Field::new("dup1", DataType::Binary, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_owned(),
                "101".to_owned(),
            )])),
            Field::new("dup2", DataType::Binary, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_owned(),
                "101".to_owned(),
            )])),
        ])),
        Arc::new(Schema::new(vec![
            Field::new("wrong_ty", DataType::Int64, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_owned(),
                "101".to_owned(),
            )])),
        ])),
    ] {
        let err = req_file.with_requested_schema(bad_req).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
    }
}

#[test]
fn schema_extension_preservation_end_to_end_int96_binary_as_string_dict_and_uuid() {
    use arrow_schema::TimeUnit;
    use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
    use par1_arrow::schema::{ARROW_SCHEMA_META_KEY, embed_arrow_schema};
    use parquet::data_type::{FixedLenByteArray, FixedLenByteArrayType, Int96, Int96Type};
    use parquet::file::metadata::KeyValue as PqKeyValue;

    let ext = |name: &str, payload: &str, k: &str, v: &str| {
        HashMap::from([
            (EXTENSION_TYPE_NAME_KEY.to_owned(), name.to_owned()),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), payload.to_owned()),
            (k.to_owned(), v.to_owned()),
        ])
    };

    // Build a raw Parquet file containing INT96 (x2), unannotated BYTE_ARRAY (x2),
    // STRING (for ordered dict toggle), and FLBA(16) UUID with embedded ARROW:schema.
    let mut dict_ord_field = Field::new(
        "dict_ord",
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        false,
    )
    .with_metadata(ext("ext.dict", "pd", "u", "dict"));
    dict_ord_field = dict_ord_field.with_dict_is_ordered(true);

    let embedded_arrow = Schema::new(vec![
        Field::new(
            "ts96_ms",
            DataType::Timestamp(TimeUnit::Millisecond, None),
            false,
        )
        .with_metadata(ext("ext.ts_ms", "pms", "u", "1")),
        Field::new(
            "ts96_ns",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            false,
        )
        .with_metadata(ext("ext.ts_ns", "pns", "u", "2")),
        Field::new("raw_bin", DataType::Binary, false)
            .with_metadata(ext("ext.bin", "pb", "u", "3")),
        Field::new(
            "raw_bin_dict",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Binary)),
            false,
        )
        .with_metadata(ext("ext.bin_dict", "pbd", "u", "4")),
        dict_ord_field,
        Field::new("uuid_col", DataType::FixedSizeBinary(16), false).with_metadata(ext(
            "arrow.uuid",
            "",
            "u",
            "6",
        )),
    ]);

    let mut kv_opt = None;
    embed_arrow_schema(&embedded_arrow, &mut kv_opt);
    let encoded_schema = kv_opt
        .unwrap()
        .into_iter()
        .find(|kv| kv.key() == ARROW_SCHEMA_META_KEY)
        .and_then(|kv| kv.value().map(str::to_owned))
        .unwrap();

    let pq_schema = Arc::new(
        parse_message_type(
            "message root {
                REQUIRED INT96 ts96_ms;
                REQUIRED INT96 ts96_ns;
                REQUIRED BINARY raw_bin;
                REQUIRED BINARY raw_bin_dict;
                REQUIRED BINARY dict_ord (STRING);
                REQUIRED FIXED_LEN_BYTE_ARRAY (16) uuid_col (UUID);
            }",
        )
        .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_key_value_metadata(Some(vec![PqKeyValue::new(
                ARROW_SCHEMA_META_KEY.to_owned(),
                encoded_schema,
            )]))
            .build(),
    );

    let mut int96_val = Int96::new();
    int96_val.set_data(0, 0, 2_440_588 + 20_000);
    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, pq_schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    for _ in 0..2 {
        let mut col = rg.next_column().unwrap().unwrap();
        col.typed::<Int96Type>()
            .write_batch(&[int96_val, int96_val], None, None)
            .unwrap();
        col.close().unwrap();
    }
    for payload in [&b"alpha"[..], &b"beta"[..], &b"gamma"[..]] {
        let mut col = rg.next_column().unwrap().unwrap();
        col.typed::<ByteArrayType>()
            .write_batch(
                &[ByteArray::from(payload), ByteArray::from(payload)],
                None,
                None,
            )
            .unwrap();
        col.close().unwrap();
    }
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let u = FixedLenByteArray::from(vec![0x11u8; 16]);
        col.typed::<FixedLenByteArrayType>()
            .write_batch(&[u.clone(), u], None, None)
            .unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();
    let bytes = Bytes::from(buf);

    // 1. Unset INT96 override keeps both `ext.ts_ms` and `ext.ts_ns`, plus all other extensions.
    let f_default = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    assert_eq!(
        f_default.arrow_schema().field(0).extension_type_name(),
        Some("ext.ts_ms")
    );
    assert_eq!(
        f_default.arrow_schema().field(1).extension_type_name(),
        Some("ext.ts_ns")
    );
    assert_eq!(
        f_default.arrow_schema().field(2).extension_type_name(),
        Some("ext.bin")
    );
    assert_eq!(
        f_default.arrow_schema().field(3).extension_type_name(),
        Some("ext.bin_dict")
    );
    assert_eq!(
        f_default.arrow_schema().field(4).extension_type_name(),
        Some("ext.dict")
    );
    assert_eq!(
        f_default.arrow_schema().field(5).extension_type_name(),
        Some("arrow.uuid")
    );
    assert_eq!(
        f_default.arrow_schema().field(5).extension_type_metadata(),
        Some("")
    );
    let b_def = drive_arrow_blocking(f_default.scan(ScanOptions::new()).unwrap(), bytes.clone());
    assert_eq!(
        b_def[0].schema().as_ref(),
        f_default.arrow_schema().as_ref()
    );

    // 2. Explicit `with_int96_time_unit(Nanosecond)` + `with_binary_as_string(true)`:
    //    - ts96_ms -> Timestamp(ns) drops ext.ts_ms
    //    - ts96_ns -> Timestamp(ns) keeps ext.ts_ns
    //    - raw_bin -> Utf8 drops ext.bin
    //    - raw_bin_dict -> Dict(I32, Utf8) drops ext.bin_dict
    let opts_ns_str = SchemaOptions::new()
        .with_int96_time_unit(TimeUnit::Nanosecond)
        .with_binary_as_string(true);
    assert_eq!(
        opts_ns_str.int96_time_unit_override(),
        Some(TimeUnit::Nanosecond)
    );
    let f_ns_str = ParquetFile::open(&bytes, OpenOptions::new().with_schema(opts_ns_str)).unwrap();
    assert_eq!(
        f_ns_str.arrow_schema().field(0).data_type(),
        &DataType::Timestamp(TimeUnit::Nanosecond, None)
    );
    assert_eq!(f_ns_str.arrow_schema().field(0).extension_type_name(), None);
    assert_eq!(
        f_ns_str
            .arrow_schema()
            .field(0)
            .metadata()
            .get("u")
            .map(String::as_str),
        Some("1")
    );
    assert_eq!(
        f_ns_str.arrow_schema().field(1).extension_type_name(),
        Some("ext.ts_ns")
    );
    assert_eq!(
        f_ns_str.arrow_schema().field(2).data_type(),
        &DataType::Utf8
    );
    assert_eq!(f_ns_str.arrow_schema().field(2).extension_type_name(), None);
    assert_eq!(
        f_ns_str.arrow_schema().field(3).data_type(),
        &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
    );
    assert_eq!(f_ns_str.arrow_schema().field(3).extension_type_name(), None);
    let b_ns = drive_arrow_blocking(f_ns_str.scan(ScanOptions::new()).unwrap(), bytes.clone());
    assert_eq!(b_ns[0].schema().as_ref(), f_ns_str.arrow_schema().as_ref());

    // 3. Explicit `with_int96_timezone("UTC")` changes timezone None -> Some("UTC") on both INT96 leaves,
    //    dropping both ext.ts_ms and ext.ts_ns.
    let f_tz = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_schema(SchemaOptions::new().with_int96_timezone("UTC")),
    )
    .unwrap();
    assert_eq!(f_tz.arrow_schema().field(0).extension_type_name(), None);
    assert_eq!(f_tz.arrow_schema().field(1).extension_type_name(), None);

    // 4. Explicit hint toggling `dict_is_ordered` (true -> false) keeps `ext.dict`, and
    //    plain `FixedSizeBinary(16)` hint over Parquet UUID keeps `arrow.uuid`.
    let explicit_toggle = Arc::new(Schema::new(vec![
        Field::new(
            "dict_ord",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            false,
        )
        .with_dict_is_ordered(false),
        Field::new("uuid_col", DataType::FixedSizeBinary(16), false)
            .with_metadata(HashMap::from([("extra".to_owned(), "ok".to_owned())])),
    ]));
    let f_toggled = f_default.with_schema_hint(explicit_toggle).unwrap();
    assert_eq!(
        f_toggled.arrow_schema().field(4).dict_is_ordered(),
        Some(false)
    );
    assert_eq!(
        f_toggled.arrow_schema().field(4).extension_type_name(),
        Some("ext.dict")
    );
    assert_eq!(
        f_toggled.arrow_schema().field(5).extension_type_name(),
        Some("arrow.uuid")
    );
    assert_eq!(
        f_toggled.arrow_schema().field(5).extension_type_metadata(),
        Some("")
    );
    let b_tog = drive_arrow_blocking(f_toggled.scan(ScanOptions::new()).unwrap(), bytes);
    assert_eq!(
        b_tog[0].schema().as_ref(),
        f_toggled.arrow_schema().as_ref()
    );
}

#[test]
fn schema_map_entry_names_and_container_slot_name_policy_end_to_end() {
    use arrow_array::{ArrayRef, Int64Array, ListArray, MapArray, StructArray};
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::Fields;

    let ext = |name: &str, payload: &str, keep: &str| {
        HashMap::from([
            ("ARROW:extension:name".to_owned(), name.to_owned()),
            ("ARROW:extension:metadata".to_owned(), payload.to_owned()),
            ("keep".to_owned(), keep.to_owned()),
        ])
    };

    let entries_field = Arc::new(
        Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("key", DataType::Int64, false),
                Field::new("value", DataType::Int64, true),
            ])),
            false,
        )
        .with_metadata(ext("emb.pair", "ep", "e_emb")),
    );
    let list_item_field = Arc::new(Field::new("item", DataType::Int64, true));
    let write_schema = Arc::new(Schema::new(vec![
        Field::new("m", DataType::Map(Arc::clone(&entries_field), false), true)
            .with_metadata(ext("emb.map", "em", "m_emb")),
        Field::new("l", DataType::List(Arc::clone(&list_item_field)), true)
            .with_metadata(ext("emb.list", "el", "l_emb")),
    ]));

    let map_entries = StructArray::try_new(
        Fields::from(vec![
            Field::new("key", DataType::Int64, false),
            Field::new("value", DataType::Int64, true),
        ]),
        vec![
            Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
            Arc::new(Int64Array::from(vec![Some(10), Some(20)])) as ArrayRef,
        ],
        None,
    )
    .unwrap();
    let map_arr = MapArray::try_new(
        Arc::clone(&entries_field),
        OffsetBuffer::new(vec![0, 2].into()),
        map_entries,
        None,
        false,
    )
    .unwrap();
    let list_arr = ListArray::try_new(
        Arc::clone(&list_item_field),
        OffsetBuffer::new(vec![0, 2].into()),
        Arc::new(Int64Array::from(vec![Some(7), Some(8)])),
        None,
    )
    .unwrap();
    let batch = RecordBatch::try_new(
        Arc::clone(&write_schema),
        vec![
            Arc::new(map_arr) as ArrayRef,
            Arc::new(list_arr) as ArrayRef,
        ],
    )
    .unwrap();

    // Write without embedded ARROW:schema first (Parquet `key_value`/`key`/`value` + `element`)
    // and also with embedded ARROW:schema (testing non-resurrection).
    let mut writer_plain = par1_arrow::writer::ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&write_schema),
        par1_arrow::writer::WriteOptions::new().with_embed_arrow_schema(false),
    )
    .unwrap();
    writer_plain.write(&batch).unwrap();
    let (_, raw_plain) = writer_plain.finish_into_inner().unwrap();
    let bytes_plain = Bytes::from(raw_plain);

    let mut writer_emb = par1_arrow::writer::ParquetWriter::try_new_with(
        Vec::new(),
        Arc::clone(&write_schema),
        par1_arrow::writer::WriteOptions::new().with_embed_arrow_schema(true),
    )
    .unwrap();
    writer_emb.write(&batch).unwrap();
    let (_, raw_emb) = writer_emb.finish_into_inner().unwrap();
    let bytes_emb = Bytes::from(raw_emb);

    let matching_hint = Arc::new(Schema::new(vec![
        Field::new(
            "m",
            DataType::Map(
                Arc::new(
                    Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            Field::new("key", DataType::Int64, false),
                            Field::new("value", DataType::Int64, true),
                        ])),
                        false,
                    )
                    .with_metadata(ext("example.pair", "pp", "e_match")),
                ),
                false,
            ),
            true,
        )
        .with_metadata(ext("example.map", "pm", "m_match")),
        Field::new(
            "l",
            DataType::List(Arc::new(Field::new("custom_item", DataType::Int64, true))),
            true,
        )
        .with_metadata(ext("example.list", "pl", "l_match")),
    ]));

    let renamed_kv_hint = Arc::new(Schema::new(vec![
        Field::new(
            "m",
            DataType::Map(
                Arc::new(
                    Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            Field::new("custom_key", DataType::Int64, false),
                            Field::new("custom_value", DataType::Int64, true),
                        ])),
                        false,
                    )
                    .with_metadata(ext("example.pair", "pp", "e_ren")),
                ),
                false,
            ),
            true,
        )
        .with_metadata(ext("example.map", "pm", "m_ren")),
    ]));

    // 1. Matching key/value names keep both map and entries extensions; List element slot name
    //    differences (`custom_item` vs `element`) also keep the list extension.
    let f_match = ParquetFile::open(&bytes_plain, OpenOptions::default())
        .unwrap()
        .with_schema_hint(matching_hint)
        .unwrap();
    let b_match = drive_arrow_blocking(
        f_match.scan(ScanOptions::new()).unwrap(),
        bytes_plain.clone(),
    );
    let schema_match = b_match[0].schema();
    assert_eq!(schema_match.as_ref(), f_match.arrow_schema().as_ref());
    assert_eq!(
        schema_match.field(0).extension_type_name(),
        Some("example.map")
    );
    let DataType::Map(entries_out, false) = schema_match.field(0).data_type() else {
        panic!("expected Map");
    };
    assert_eq!(entries_out.extension_type_name(), Some("example.pair"));
    assert_eq!(
        schema_match.field(1).extension_type_name(),
        Some("example.list")
    );

    // 2. Mismatched Map key/value names strip both `example.map` and `example.pair` on both plain
    //    files and files with embedded extensions (never resurrecting `emb.map` / `emb.pair`).
    for bytes in [bytes_plain, bytes_emb] {
        let f_ren = ParquetFile::open(&bytes, OpenOptions::default())
            .unwrap()
            .with_schema_hint(Arc::clone(&renamed_kv_hint))
            .unwrap();
        let b_ren = drive_arrow_blocking(f_ren.scan(ScanOptions::new()).unwrap(), bytes);
        let schema_ren = b_ren[0].schema();
        assert_eq!(schema_ren.as_ref(), f_ren.arrow_schema().as_ref());
        let map_field = schema_ren.field(0);
        assert_eq!(map_field.extension_type_name(), None);
        assert_eq!(map_field.extension_type_metadata(), None);
        assert_eq!(
            map_field.metadata().get("keep").map(String::as_str),
            Some("m_ren")
        );
        let DataType::Map(entries_out, false) = map_field.data_type() else {
            panic!("expected Map");
        };
        assert_eq!(entries_out.extension_type_name(), None);
        assert_eq!(entries_out.extension_type_metadata(), None);
        assert_eq!(
            entries_out.metadata().get("keep").map(String::as_str),
            Some("e_ren")
        );
    }
}
