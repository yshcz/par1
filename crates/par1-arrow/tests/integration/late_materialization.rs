//! End-to-end tests for bloom-filter I/O pruning, page-index I/O pruning,
//! sparse per-leaf `OffsetIndex` page fetching, `FetchPolicy::FilterFirst`
//! late materialization, `FetchPolicy::Adaptive`, repeated `List` sparse page
//! skipping + `rep[0] == 0` enforcement, and `batch_bytes` / `window_bytes`
//! memory budgets, diffed against `common::reference_eval`.

use crate::common;

use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::builder::{Int32Builder, ListBuilder};
use arrow_array::*;
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use common::reference_eval::{ReferenceQuery, assert_batches_eq_exact, evaluate_file};
use par1_arrow::reader::*;
use par1_arrow::writer::{
    BloomFilterPosition, BloomFilterProperties, EnabledStatistics, ParquetWriter, WriterProperties,
    WriterVersion,
};
use par1_format::metadata::{
    ColumnIndex, FileMetaData, MetadataOptions, OffsetIndex, PageLocation, RowGroupMetaData,
    read_footer, write_footer,
};
use par1_format::page_header::{
    DataPageV1Header, PageHeaderOptions, read_page_header, write_data_page_v1_header,
};
use par1_format::schema::ColumnPath;
use par1_format::types::{BoundaryOrder, CompressionCodec, Encoding};

// ---------------------------------------------------------------------------
// Recording ReadAt source and helper drivers

struct RecordingSource {
    bytes: Bytes,
    hints: IoHints,
    ranges: Mutex<Vec<Range<u64>>>,
    rounds: AtomicU64,
}

impl RecordingSource {
    fn new(bytes: Bytes, hints: IoHints) -> Self {
        Self {
            bytes,
            hints,
            ranges: Mutex::new(Vec::new()),
            rounds: AtomicU64::new(0),
        }
    }

    fn clear(&self) {
        self.ranges.lock().unwrap().clear();
        self.rounds.store(0, Ordering::Relaxed);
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
    fn size(&self) -> std::io::Result<u64> {
        Ok(self.bytes.len() as u64)
    }

    fn read_at(&self, range: Range<u64>) -> std::io::Result<Bytes> {
        self.ranges.lock().unwrap().push(range.clone());
        Ok(self.bytes.slice(range.start as usize..range.end as usize))
    }

    fn read_ranges(&self, ranges: &[Range<u64>]) -> std::io::Result<Vec<Bytes>> {
        self.rounds.fetch_add(1, Ordering::Relaxed);
        ranges
            .iter()
            .map(|range| self.read_at(range.clone()))
            .collect()
    }

    fn hints(&self) -> IoHints {
        self.hints
    }
}

struct FaultingSource {
    bytes: Bytes,
    fault_at: u64,
    failures: AtomicU64,
}

impl ReadAt for FaultingSource {
    fn size(&self) -> std::io::Result<u64> {
        Ok(self.bytes.len() as u64)
    }

    fn read_at(&self, range: Range<u64>) -> std::io::Result<Bytes> {
        if range.contains(&self.fault_at) {
            self.failures.fetch_add(1, Ordering::Relaxed);
            return Err(std::io::Error::other("page read failed"));
        }
        self.bytes.read_at(range)
    }

    fn hints(&self) -> IoHints {
        IoHints::REMOTE
    }
}

fn chunk_span(chunk: &par1_format::metadata::ColumnChunkMetaData) -> Range<u64> {
    let start = match chunk.dictionary_page_offset {
        Some(d) if d > 0 && d < chunk.data_page_offset => d as u64,
        _ => chunk.data_page_offset as u64,
    };
    start..(start + chunk.total_compressed_size as u64)
}

fn write_par1_rgs(batches: &[RecordBatch], props: WriterProperties) -> Bytes {
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new(&mut out, batches[0].schema(), Some(props)).unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
    }
    writer.close().unwrap();
    Bytes::from(out)
}

fn rewrite_footer(
    bytes: &Bytes,
    mutate: impl FnOnce(&mut FileMetaData, &mut [RowGroupMetaData]),
) -> Bytes {
    let meta = read_footer(bytes, &MetadataOptions::new()).unwrap();
    let mut file_meta = meta.file_metadata.clone();
    let mut row_groups = meta.row_groups.to_vec();
    mutate(&mut file_meta, &mut row_groups);
    let mut out = bytes.to_vec();
    write_footer(&mut out, &file_meta, &row_groups, false).unwrap();
    Bytes::from(out)
}

fn answer_all(decoder: &mut FileDecoder, source: &dyn ReadAt) -> Vec<IoRequest> {
    let mut reqs = Vec::new();
    decoder.drain_requests(&mut reqs);
    assert!(!reqs.is_empty(), "NeedIo with no drained requests");
    for req in &reqs {
        let data = source.read_at(req.range.clone()).unwrap();
        decoder.complete(req.id, data).unwrap();
    }
    reqs
}

fn drive_batches(
    decoder: &mut FileDecoder,
    source: &dyn ReadAt,
) -> (Vec<RecordBatch>, Vec<(usize, SkipReason)>) {
    let mut batches = Vec::new();
    let mut skips = Vec::new();
    loop {
        match decoder.poll_batch().unwrap() {
            PollDecode::Ready(b) => batches.push(b),
            PollDecode::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            PollDecode::NeedIo => {
                answer_all(decoder, source);
            }
            PollDecode::Finished => break,
        }
    }
    (batches, skips)
}

#[test]
fn adaptive_unindexed_fetch_uses_complete_row_group_hits_before_offset() {
    const ROWS: usize = 64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("keep", DataType::Boolean, false),
        Field::new("id", DataType::Int64, false),
    ]));
    let batches: Vec<_> = (0..4)
        .map(|rg| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(BooleanArray::from_iter(
                        (0..ROWS).map(|i| Some(rg % 2 == 1 && i == 0)),
                    )),
                    Arc::new(Int64Array::from_iter_values(
                        (0..ROWS).map(|i| (rg * ROWS + i) as i64),
                    )),
                ],
            )
            .unwrap()
        })
        .collect();
    let file = write_par1_rgs(
        &batches,
        WriterProperties::builder()
            .set_compression(CompressionCodec::UNCOMPRESSED.into())
            .set_dictionary_enabled(false)
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .set_offset_index_disabled(true)
            .set_max_row_group_row_count(Some(ROWS))
            .build(),
    );
    let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();
    let row_groups = &meta.parquet_metadata().row_groups;
    assert_eq!(row_groups.len(), 4);
    let payload_size = row_groups[0].columns[1].total_compressed_size as u64;
    assert!(row_groups.iter().all(|rg| {
        rg.columns[1].total_compressed_size as u64 == payload_size
            && rg
                .columns
                .iter()
                .all(|c| c.column_index_offset.is_none() && c.offset_index_offset.is_none())
    }));
    let hints = IoHints::REMOTE.with_coalesce_gap(2 * payload_size / 3);
    assert!(
        payload_size / 2 <= hints.coalesce_gap() && hints.coalesce_gap() < 3 * payload_size / 4
    );
    let mut decoder = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_projection(Projection::Names(vec!["id".into()]))
            .with_filter(Filter::Pred {
                target: ColumnTarget::Name("keep".into()),
                pred: ColumnPred::Eq(ScalarValue::Bool(true)),
                null_allowed: false,
            })
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_fetch_policy(FetchPolicy::Adaptive)
            .with_io_hints(hints)
            .with_offset(1),
    )
    .unwrap();
    let mut waves: [Vec<Vec<u32>>; 4] = std::array::from_fn(|_| Vec::new());
    let mut ids = Vec::new();
    loop {
        match decoder.poll_batch().unwrap() {
            PollDecode::NeedIo => {
                let requests = answer_all(&mut decoder, &file);
                let rg = requests[0].row_group.unwrap();
                assert!(requests.iter().all(|r| r.row_group == Some(rg)));
                let mut leaves: Vec<_> = requests.iter().filter_map(|r| r.column).collect();
                leaves.sort_unstable();
                waves[rg as usize].push(leaves);
            }
            PollDecode::Ready(batch) => ids.extend(
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied(),
            ),
            PollDecode::RowGroupSkipped { .. } => {}
            PollDecode::Finished => break,
        }
    }
    // The hit in RG 1 consumes OFFSET without emitting anything. Its payload
    // is never needed, but the hit still moves RG 2 to a combined fetch.
    assert_eq!(
        waves,
        [
            vec![vec![0]],
            vec![vec![0]],
            vec![vec![0, 1]],
            vec![vec![0], vec![1]]
        ]
    );
    assert_eq!(ids, [(3 * ROWS) as i64]);
}

struct ModArrayEval(i32);

impl ArrayFilter for ModArrayEval {
    fn filter(&self, array: &dyn Array) -> Result<BooleanArray> {
        let a = array.as_any().downcast_ref::<Int32Array>().unwrap();
        Ok(BooleanArray::from_iter(
            a.iter().map(|v| Some(v.is_some_and(|x| x % self.0 == 0))),
        ))
    }
}

struct DynamicSwitch {
    generation: AtomicU64,
    pred: Mutex<Option<ColumnPred>>,
}

impl DynamicSwitch {
    fn new(initial: Option<ColumnPred>) -> Arc<Self> {
        Arc::new(Self {
            generation: AtomicU64::new(0),
            pred: Mutex::new(initial),
        })
    }

    fn set(&self, pred: ColumnPred) {
        *self.pred.lock().unwrap() = Some(pred);
        self.generation.fetch_add(1, Ordering::Release);
    }
}

impl DynamicFilter for DynamicSwitch {
    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn current(&self) -> Option<ColumnPred> {
        self.pred.lock().unwrap().clone()
    }
}

#[derive(Debug)]
struct OverridePageIndex {
    inner: Arc<dyn PageIndexProvider>,
    override_offset: HashMap<(usize, usize), Arc<OffsetIndex>>,
}

impl PageIndexProvider for OverridePageIndex {
    fn column_index(&self, row_group: usize, leaf: usize) -> Option<Arc<ColumnIndex>> {
        self.inner.column_index(row_group, leaf)
    }

    fn offset_index(&self, row_group: usize, leaf: usize) -> Option<Arc<OffsetIndex>> {
        if let Some(oi) = self.override_offset.get(&(row_group, leaf)) {
            return Some(Arc::clone(oi));
        }
        self.inner.offset_index(row_group, leaf)
    }

    fn has_column_indexes(&self) -> bool {
        self.inner.has_column_indexes()
    }

    fn has_offset_indexes(&self) -> bool {
        self.inner.has_offset_indexes() || !self.override_offset.is_empty()
    }

    fn memory_size(&self) -> usize {
        self.inner.memory_size()
    }
}

#[test]
fn failed_adjacent_filter_prefetch_does_not_fail_the_first_batch() {
    const PAGE_ROWS: usize = 64;
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new((0..2 * PAGE_ROWS as i32).collect::<Int32Array>())],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_data_page_row_count_limit(PAGE_ROWS)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_dictionary_enabled(false)
        .set_compression(CompressionCodec::UNCOMPRESSED.into())
        .build();
    let bytes = write_par1_rgs(&[batch], props);
    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let metadata = ParquetReader::open_metadata(&bytes, open).unwrap();
    let index = metadata.page_index().unwrap().offset_index(0, 0).unwrap();
    let [first, second] = index.page_locations.as_slice() else {
        panic!("expected two data pages");
    };
    assert_eq!(
        first.offset + i64::from(first.compressed_page_size),
        second.offset
    );
    let source = FaultingSource {
        bytes,
        fault_at: second.offset as u64,
        failures: AtomicU64::new(0),
    };
    let mut reader = ParquetReader::from_metadata(
        &source,
        metadata,
        ReadOptions::new()
            .with_batch_size(PAGE_ROWS)
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_filter(Filter::Pred {
                target: ColumnTarget::Name("k".into()),
                pred: ColumnPred::Range {
                    lower: None,
                    upper: Some((ScalarValue::Int32(100), false)),
                },
                null_allowed: false,
            }),
    )
    .unwrap();

    let first = reader.next().unwrap().unwrap();
    let values = first
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert!(values.values().iter().copied().eq(0..PAGE_ROWS as i32));
    let prefetch_failures = source.failures.load(Ordering::Relaxed);
    assert!(prefetch_failures > 0, "expected a failed speculative read");
    assert!(matches!(reader.next(), Some(Err(_))));
    assert!(source.failures.load(Ordering::Relaxed) > prefetch_failures);
}

#[test]
fn remote_filter_first_bounds_physical_overread_and_keeps_dense_reads_coalesced() {
    const PAGE_ROWS: usize = 64;
    const ROWS: usize = 16 * PAGE_ROWS;
    let schema = Arc::new(Schema::new(vec![
        Field::new("left", DataType::Int64, false),
        Field::new("keep", DataType::Boolean, false),
        Field::new("right", DataType::Int64, false),
    ]));
    let props = WriterProperties::builder()
        .set_data_page_row_count_limit(PAGE_ROWS)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_dictionary_enabled(false)
        .set_compression(CompressionCodec::UNCOMPRESSED.into())
        .build();

    for clustered in [true, false] {
        let selected = |row: usize| {
            let page = row / PAGE_ROWS;
            if clustered {
                // Entire matching pages separated by several rejected pages.
                matches!(page, 2 | 10)
            } else {
                // Isolated matches in many, but not all, pages.
                !page.is_multiple_of(3) && matches!(row % PAGE_ROWS, 1 | 47)
            }
        };
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new((0..ROWS as i64).collect::<Int64Array>()),
                Arc::new((0..ROWS).map(selected).collect::<BooleanArray>()),
                Arc::new((0..ROWS as i64).map(|row| -row).collect::<Int64Array>()),
            ],
        )
        .unwrap();
        let bytes = write_par1_rgs(std::slice::from_ref(&batch), props.clone());
        let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
        // Open and index I/O are separate from the physical scan reads below.
        let metadata = ParquetReader::open_metadata(&bytes, open).unwrap();
        let read = |hints, filter: Option<Filter>, batch_size| {
            let source = RecordingSource::new(bytes.clone(), hints);
            let mut options = ReadOptions::new()
                .with_projection(Projection::names(["left", "right"]))
                .with_batch_size(batch_size)
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_pruning(PruningOptions::DECODE_ONLY);
            if let Some(filter) = filter {
                options = options.with_filter(filter);
            }
            let batches = ParquetReader::from_metadata(&source, metadata.clone(), options)
                .unwrap()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            let ranges = source.ranges.into_inner().unwrap();
            let total: u64 = ranges.iter().map(|range| range.end - range.start).sum();
            (batches, total, ranges.len())
        };
        let filter = Filter::Pred {
            target: ColumnTarget::Name("keep".into()),
            pred: ColumnPred::Eq(ScalarValue::Bool(true)),
            null_allowed: false,
        };
        let uncapped = IoHints::REMOTE.with_max_coalesce_overread_percent(None);
        let exact = uncapped.with_coalesce_gap(0);
        let (expected, useful, exact_calls) = read(exact, Some(filter.clone()), 4 * PAGE_ROWS);
        let (unbounded, old_bytes, _) = read(uncapped, Some(filter.clone()), 4 * PAGE_ROWS);
        let (bounded, new_bytes, new_calls) = read(IoHints::REMOTE, Some(filter), 4 * PAGE_ROWS);

        assert_batches_eq_exact(&bounded, &expected, "bounded remote filter-first");
        assert_batches_eq_exact(&unbounded, &expected, "uncapped remote filter-first");
        let rows = bounded.iter().flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        });
        assert!(rows.eq((0..ROWS).filter(|&row| selected(row)).map(|row| row as i64)));
        assert!(old_bytes > useful + useful / 4, "clustered={clustered}");
        assert!((useful..=useful + useful / 4).contains(&new_bytes));
        assert!(new_calls <= exact_calls);

        // Reading both payload chunks without a filter should still be one
        // call: it is worth bridging the small, unprojected Boolean chunk.
        let (dense_expected, dense_useful, dense_exact_calls) = read(exact, None, ROWS);
        let (dense, dense_bytes, dense_calls) = read(IoHints::REMOTE, None, ROWS);
        let (_, old_dense_bytes, old_dense_calls) = read(uncapped, None, ROWS);
        assert_batches_eq_exact(&dense, &dense_expected, "dense remote read");
        assert_eq!(dense_exact_calls, 2);
        assert_eq!(dense_calls, 1);
        assert_eq!(
            (dense_bytes, dense_calls),
            (old_dense_bytes, old_dense_calls)
        );
        assert!(dense_bytes > dense_useful);
    }
}

#[test]
fn filter_first_limits_required_payload_to_last_needed_survivor() {
    const PAGE_ROWS: usize = 64;
    const ROWS: usize = 8 * PAGE_ROWS;
    let schema = Arc::new(Schema::new(vec![
        Field::new("keep", DataType::Boolean, false),
        Field::new("id", DataType::Int64, false),
    ]));
    let batches: Vec<_> = (0..2)
        .map(|rg| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(BooleanArray::from_iter((0..ROWS).map(|i| Some(i % 8 == 1)))),
                    Arc::new(Int64Array::from_iter_values(
                        (0..ROWS).map(|i| (rg * ROWS + i) as i64),
                    )),
                ],
            )
            .unwrap()
        })
        .collect();
    let file = write_par1_rgs(
        &batches,
        WriterProperties::builder()
            .set_compression(CompressionCodec::UNCOMPRESSED.into())
            .set_dictionary_enabled(false)
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_data_page_row_count_limit(PAGE_ROWS)
            .set_max_row_group_row_count(Some(ROWS))
            .build(),
    );
    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let metadata = ParquetReader::open_metadata(&file, open).unwrap();
    let index = metadata.page_index().unwrap().offset_index(0, 1).unwrap();
    assert_eq!(index.page_locations.len(), 8);
    assert_eq!(metadata.parquet_metadata().row_groups.len(), 2);
    let hints = IoHints::REMOTE.with_coalesce_gap(0);
    for offset in [0, 6] {
        for policy in [FetchPolicy::FilterFirst, FetchPolicy::RowGroup] {
            let source = RecordingSource::new(file.clone(), hints);
            let mut decoder = FileDecoder::try_new(
                metadata.clone(),
                ReadOptions::new()
                    .with_batch_size(ROWS)
                    .with_prefetch_bytes(0)
                    .with_fetch_policy(policy)
                    .with_io_hints(hints)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_projection(Projection::names(["id"]))
                    .with_filter(Filter::Pred {
                        target: ColumnTarget::Name("keep".into()),
                        pred: ColumnPred::Eq(ScalarValue::Bool(true)),
                        null_allowed: false,
                    })
                    .with_offset(offset)
                    .with_limit(10),
            )
            .unwrap();
            let mut required_pages = Vec::new();
            let mut ids = Vec::new();
            let mut batches = 0;
            loop {
                match decoder.poll_batch().unwrap() {
                    PollDecode::NeedIo => {
                        for req in answer_all(&mut decoder, &source) {
                            assert_eq!(req.row_group, Some(0));
                            if req.column == Some(1)
                                && req.intent == IoIntent::Required
                                && req.kind == RangeKind::DataPage
                            {
                                required_pages.push(req.page.unwrap());
                            }
                        }
                    }
                    PollDecode::Ready(batch) => {
                        batches += 1;
                        ids.extend(
                            batch
                                .column(0)
                                .as_any()
                                .downcast_ref::<Int64Array>()
                                .unwrap()
                                .values()
                                .iter()
                                .copied(),
                        );
                    }
                    PollDecode::RowGroupSkipped { .. } => {}
                    PollDecode::Finished => break,
                }
            }
            let expected: Vec<_> = (offset..offset + 10).map(|i| (8 * i + 1) as i64).collect();
            assert_eq!(ids, expected, "{policy:?}, offset={offset}");
            assert_eq!(batches, 1);
            if policy == FetchPolicy::FilterFirst {
                assert_eq!(required_pages, [0, 1]);
                for p in &index.page_locations[2..] {
                    let start = p.offset as u64;
                    assert_eq!(
                        source.bytes_overlapping(start..start + p.compressed_page_size as u64),
                        0
                    );
                }
            }
        }
    }
}

#[test]
fn limit_payload_prefix_survives_byte_budget_short_reads() {
    const ROWS: usize = 512;
    let schema = Arc::new(Schema::new(vec![
        Field::new("keep", DataType::Boolean, false),
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let payload: StringArray = (0..ROWS)
        .map(|row| {
            Some(if row < 10 {
                "x".repeat(400)
            } else {
                "y".into()
            })
        })
        .collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(BooleanArray::from_iter(
                (0..ROWS).map(|i| Some(i < 20 || i % 8 == 1)),
            )),
            Arc::new(Int64Array::from_iter_values((0..ROWS).map(|i| i as i64))),
            Arc::new(payload),
        ],
    )
    .unwrap();
    let file = write_par1_rgs(
        &[batch],
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_data_page_row_count_limit(64)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build(),
    );
    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let metadata = ParquetReader::open_metadata(&file, open).unwrap();
    for policy in [FetchPolicy::FilterFirst, FetchPolicy::RowGroup] {
        let mut decoder = FileDecoder::try_new(
            metadata.clone(),
            ReadOptions::new()
                .with_batch_size(ROWS)
                .with_batch_bytes(1024)
                .with_window_bytes(1 << 20)
                .with_prefetch_bytes(0)
                .with_fetch_policy(policy)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_projection(Projection::names(["id", "payload"]))
                .with_filter(Filter::Pred {
                    target: ColumnTarget::Name("keep".into()),
                    pred: ColumnPred::Eq(ScalarValue::Bool(true)),
                    null_allowed: false,
                })
                .with_offset(2)
                .with_limit(10),
        )
        .unwrap();
        let (batches, _) = drive_batches(&mut decoder, &file);
        assert!(batches.len() > 1, "{policy:?} must short-read payload");
        let ids: Vec<_> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(ids, (2..12).collect::<Vec<_>>(), "{policy:?}");
    }
}

#[test]
fn payload_lookahead_honors_survivor_budget_and_stages_pages_in_order() {
    const PAGE_ROWS: usize = 64;
    const ROWS: usize = 8 * PAGE_ROWS;
    let selected = [1, 3, 129, 134, 257, 385];
    let schema = Arc::new(Schema::new(vec![
        Field::new("keep", DataType::Boolean, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let payload: StringArray = (0..ROWS).map(|row| Some(format!("value-{row}"))).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(
                (0..ROWS)
                    .map(|row| selected.contains(&row))
                    .collect::<BooleanArray>(),
            ),
            Arc::new(payload),
        ],
    )
    .unwrap();
    let bytes = write_par1_rgs(
        &[batch],
        WriterProperties::builder()
            .set_data_page_row_count_limit(PAGE_ROWS)
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_dictionary_enabled(true)
            .build(),
    );
    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let metadata = ParquetReader::open_metadata(&bytes, open).unwrap();
    let index = metadata.page_index().unwrap().offset_index(0, 1).unwrap();
    assert_eq!(index.page_locations.len(), 8);

    for (offset, limit, budget, pages, decline, tighten) in [
        (0, 6, 1 << 20, &[2, 4, 6][..], false, false),
        (0, 6, 1 << 20, &[2, 4, 6], true, false),
        (0, 6, 1 << 20, &[2, 4, 6], false, true),
        (0, 2, 1 << 20, &[], false, false),
        (1, 2, 1 << 20, &[2], false, false),
        (4, 1, 1 << 20, &[4], false, false),
        (0, 6, 0, &[], false, false),
        (0, 6, 1, &[], false, false),
    ] {
        let source = RecordingSource::new(bytes.clone(), IoHints::REMOTE);
        let mut decoder = FileDecoder::try_new(
            metadata.clone(),
            ReadOptions::new()
                .with_batch_size(ROWS)
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_io_hints(IoHints::REMOTE)
                .with_prefetch_bytes(budget)
                .with_projection(Projection::names(["payload"]))
                .with_offset(offset)
                .with_limit(limit)
                .with_filter(Filter::Pred {
                    target: ColumnTarget::Name("keep".into()),
                    pred: ColumnPred::Eq(ScalarValue::Bool(true)),
                    null_allowed: false,
                }),
        )
        .unwrap();
        assert!(matches!(decoder.poll_batch().unwrap(), PollDecode::NeedIo));
        answer_all(&mut decoder, &source);
        assert!(matches!(decoder.poll_batch().unwrap(), PollDecode::NeedIo));
        let mut requests = Vec::new();
        decoder.drain_requests(&mut requests);
        assert!(requests.iter().any(|r| r.column == Some(1)
            && r.kind == RangeKind::DictionaryPage
            && r.intent == IoIntent::Required));
        let optional: Vec<_> = requests
            .iter()
            .filter(|r| r.intent == IoIntent::Prefetch)
            .map(|r| {
                assert_eq!(r.column, Some(1));
                assert_eq!(r.kind, RangeKind::DataPage);
                let ord = r.page.unwrap();
                let p = &index.page_locations[ord as usize];
                assert_eq!(
                    r.range,
                    p.offset as u64..p.offset as u64 + p.compressed_page_size as u64
                );
                ord
            })
            .collect();
        assert_eq!(
            optional, pages,
            "offset={offset}, limit={limit}, budget={budget}"
        );

        // Answer speculative data before the required dictionary and head.
        // Nothing should be fed to the sparse leaf out of ordinal order.
        let mut outstanding_tails = Vec::new();
        for r in requests.into_iter().rev() {
            if r.intent == IoIntent::Prefetch && tighten {
                outstanding_tails.push(r.id);
            } else if r.intent == IoIntent::Prefetch && decline {
                if r.page == Some(2) {
                    decoder.decline(r.id).unwrap();
                } else {
                    decoder.fail(r.id, std::io::Error::other("speculative read failed"));
                }
            } else {
                decoder
                    .complete(r.id, source.read_at(r.range).unwrap())
                    .unwrap();
            }
        }
        if tighten {
            let PollDecode::Ready(head) = decoder.poll_batch().unwrap() else {
                panic!("the required head must not wait for a speculative page");
            };
            assert_eq!(head.num_rows(), 2);
            decoder.tighten_limit(0);
            for id in outstanding_tails {
                decoder.fail(id, std::io::Error::other("out-of-limit page failed"));
            }
            assert!(matches!(
                decoder.poll_batch().unwrap(),
                PollDecode::Finished
            ));
            let mut unused = Vec::new();
            decoder.drain_requests(&mut unused);
            assert!(unused.is_empty());
            continue;
        }
        let (batches, _) = drive_batches(&mut decoder, &source);
        let actual: Vec<_> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap()
                    .iter()
            })
            .map(|value| value.unwrap().to_owned())
            .collect();
        let expected: Vec<_> = selected
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(|row| format!("value-{row}"))
            .collect();
        assert_eq!(actual, expected);
        for ord in [1, 3, 5, 7] {
            let page = &index.page_locations[ord];
            let start = page.offset as u64;
            assert_eq!(
                source.bytes_overlapping(start..start + page.compressed_page_size as u64),
                0
            );
        }
    }
}

#[test]
fn payload_lookahead_bounds_duplicate_runs_and_long_rejected_gaps() {
    const PAGE_ROWS: usize = 512;
    const ROWS: usize = 128 * 1024;
    let schema = Arc::new(Schema::new(vec![
        Field::new("keep", DataType::Boolean, false),
        Field::new("payload", DataType::Int32, false),
    ]));
    let survives =
        |row: usize| row == 1 || row == ROWS - 1 || (row / PAGE_ROWS == 2 && row.is_multiple_of(2));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new((0..ROWS).map(survives).collect::<BooleanArray>()),
            Arc::new((0..ROWS as i32).collect::<Int32Array>()),
        ],
    )
    .unwrap();
    let bytes = write_par1_rgs(
        &[batch],
        WriterProperties::builder()
            .set_data_page_row_count_limit(PAGE_ROWS)
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_dictionary_enabled(false)
            .build(),
    );
    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let metadata = ParquetReader::open_metadata(&bytes, open).unwrap();
    let mut decoder = FileDecoder::try_new(
        metadata,
        ReadOptions::new()
            .with_batch_size(ROWS)
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_io_hints(IoHints::REMOTE)
            .with_projection(Projection::names(["payload"]))
            .with_filter(Filter::Pred {
                target: ColumnTarget::Name("keep".into()),
                pred: ColumnPred::Eq(ScalarValue::Bool(true)),
                null_allowed: false,
            }),
    )
    .unwrap();
    assert!(matches!(decoder.poll_batch().unwrap(), PollDecode::NeedIo));
    answer_all(&mut decoder, &bytes);
    assert!(matches!(decoder.poll_batch().unwrap(), PollDecode::NeedIo));
    let requests = answer_all(&mut decoder, &bytes);
    let speculative: Vec<_> = requests
        .iter()
        .filter(|request| request.intent == IoIntent::Prefetch)
        .map(|request| request.page.unwrap())
        .collect();
    assert_eq!(speculative, [2]);
    let (batches, _) = drive_batches(&mut decoder, &bytes);
    let rows = batches.iter().flat_map(|b| {
        b.column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .iter()
            .copied()
    });
    assert!(rows.eq((0..ROWS).filter(|&row| survives(row)).map(|row| row as i32)));
}

#[test]
fn payload_lookahead_reduces_total_rounds_without_delaying_first_batch() {
    const PAGE_ROWS: usize = 100;
    const ROWS: usize = 20 * PAGE_ROWS;
    let schema = Arc::new(Schema::new(vec![
        Field::new("keep", DataType::Boolean, false),
        Field::new("payload", DataType::Int32, false),
    ]));
    let props = WriterProperties::builder()
        .set_data_page_row_count_limit(PAGE_ROWS)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_dictionary_enabled(false)
        .set_compression(CompressionCodec::UNCOMPRESSED.into())
        .build();
    for clustered in [false, true] {
        let survives = |row: usize| {
            if clustered {
                matches!(row / PAGE_ROWS, 2 | 10)
            } else {
                (row / PAGE_ROWS).is_multiple_of(2) && matches!(row % PAGE_ROWS, 1 | 51)
            }
        };
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new((0..ROWS).map(survives).collect::<BooleanArray>()),
                Arc::new((0..ROWS as i32).collect::<Int32Array>()),
            ],
        )
        .unwrap();
        let bytes = write_par1_rgs(&[batch], props.clone());
        let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
        let metadata = ParquetReader::open_metadata(&bytes, open).unwrap();
        let read = |budget| {
            let hints = IoHints::REMOTE.with_coalesce_gap(0);
            let source = RecordingSource::new(bytes.clone(), hints);
            let mut reader = ParquetReader::from_metadata(
                &source,
                metadata.clone(),
                ReadOptions::new()
                    .with_projection(Projection::names(["payload"]))
                    .with_batch_size(ROWS)
                    .with_prefetch_bytes(budget)
                    .with_fetch_policy(FetchPolicy::FilterFirst)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_filter(Filter::Pred {
                        target: ColumnTarget::Name("keep".into()),
                        pred: ColumnPred::Eq(ScalarValue::Bool(true)),
                        null_allowed: false,
                    }),
            )
            .unwrap();
            let first = reader.next().unwrap().unwrap();
            let first_round = source.rounds.load(Ordering::Relaxed);
            let mut batches = vec![first];
            batches.extend(reader.map(Result::unwrap));
            let total_rounds = source.rounds.load(Ordering::Relaxed);
            (batches, first_round, total_rounds)
        };
        let (off, first_off, total_off) = read(0);
        let (on, first_on, total_on) = read(1 << 20);
        assert_batches_eq_exact(&off, &on, "payload prefetch round comparison");
        assert_eq!(first_on, first_off);
        assert!(
            total_on < total_off,
            "clustered={clustered}, rounds off={total_off}, on={total_on}"
        );
    }
}

#[test]
fn prefetched_nested_pages_are_reused_when_handing_off_a_row_group() {
    const PAGE_ROWS: usize = 32;
    const ROWS: usize = 5 * PAGE_ROWS;
    let selected = [1, 2 * PAGE_ROWS + 1, 4 * PAGE_ROWS + 1];
    let mut lists = ListBuilder::new(Int32Builder::new());
    for row in 0..ROWS as i32 {
        lists.values().append_value(row);
        lists.values().append_value(-row);
        lists.append(true);
    }
    let lists = lists.finish();
    let schema = Arc::new(Schema::new(vec![
        Field::new("keep", DataType::Boolean, false),
        Field::new("items", lists.data_type().clone(), false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(
                (0..ROWS)
                    .map(|row| selected.contains(&row))
                    .collect::<BooleanArray>(),
            ),
            Arc::new(lists),
        ],
    )
    .unwrap();
    let bytes = write_par1_rgs(
        &[batch],
        WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(true)
            .set_data_page_row_count_limit(PAGE_ROWS)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build(),
    );
    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let metadata = ParquetReader::open_metadata(&bytes, open).unwrap();
    let index = metadata.page_index().unwrap().offset_index(0, 1).unwrap();
    let ordinals = selected.map(|row| {
        let ordinal = index
            .page_locations
            .partition_point(|p| p.first_row_index <= row as i64)
            - 1;
        ordinal as u32
    });
    assert!(ordinals[0] + 1 < ordinals[1] && ordinals[1] + 1 < ordinals[2]);
    let filter = Filter::Pred {
        target: ColumnTarget::Name("keep".into()),
        pred: ColumnPred::Eq(ScalarValue::Bool(true)),
        null_allowed: false,
    };
    for handoff_after_batch in [false, true] {
        let mut decoder = FileDecoder::try_new(
            metadata.clone(),
            ReadOptions::new()
                .with_io_hints(IoHints::REMOTE)
                .with_projection(Projection::names(["items"]))
                .with_batch_size(ROWS)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_filter(filter.clone()),
        )
        .unwrap();
        assert!(matches!(decoder.poll_batch().unwrap(), PollDecode::NeedIo));
        answer_all(&mut decoder, &bytes);
        assert!(matches!(decoder.poll_batch().unwrap(), PollDecode::NeedIo));
        let mut requests = Vec::new();
        decoder.drain_requests(&mut requests);
        let speculative: Vec<_> = requests
            .iter()
            .filter(|r| r.intent == IoIntent::Prefetch && r.column == Some(1))
            .map(|r| r.page.unwrap())
            .collect();
        assert_eq!(speculative, ordinals[1..]);
        let mut outstanding_tail = None;
        for req in &requests {
            if req.intent == IoIntent::Prefetch
                && req.column == Some(1)
                && req.page == Some(ordinals[2])
            {
                outstanding_tail = Some(req);
            } else {
                decoder
                    .complete(req.id, bytes.read_at(req.range.clone()).unwrap())
                    .unwrap();
            }
        }
        assert!(outstanding_tail.is_some());

        let mut batches = Vec::new();
        if handoff_after_batch {
            let PollDecode::Ready(batch) = decoder.poll_batch().unwrap() else {
                panic!("expected a batch before handoff");
            };
            batches.push(batch);
        }
        loop {
            match decoder.poll_row_group().unwrap() {
                PollDecode::NeedIo => {
                    for req in answer_all(&mut decoder, &bytes) {
                        assert!(!requests.iter().any(|previous| previous.range == req.range));
                    }
                    if let Some(req) = outstanding_tail.take() {
                        decoder
                            .complete(req.id, bytes.read_at(req.range.clone()).unwrap())
                            .unwrap();
                    }
                }
                PollDecode::Ready(rg) => batches.extend(rg.map(Result::unwrap)),
                PollDecode::Finished => break,
                other @ PollDecode::RowGroupSkipped { .. } => {
                    panic!("unexpected poll during handoff: {other:?}")
                }
            }
        }
        let rows: Vec<_> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<ListArray>()
                    .unwrap()
                    .iter()
            })
            .map(|row| {
                let row = row.unwrap();
                row.as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(rows, selected.map(|r| vec![r as i32, -(r as i32)]));
    }
}

// ---------------------------------------------------------------------------
// 1. Misaligned OffsetIndex boundaries, 0 boundary re-decompressions, 0 payload I/O

#[test]
fn misaligned_offset_index_filter_first_zero_redecompression_and_zero_payload_io() {
    let n = 360usize;
    let struct_fields = Fields::from(vec![Field::new("inner", DataType::Int32, false)]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, true),
        Field::new("s", DataType::Struct(struct_fields.clone()), true),
    ]));

    let k: Int32Array = (0..n as i32).collect();
    // Large strings force many smaller pages on `payload` (~30 rows/page) while
    // `k` uses larger row-count pages (~100 rows/page), guaranteeing misaligned
    // page boundaries between filter and payload leaves.
    let payload: StringArray = (0..n)
        .map(|i| {
            if i % 17 == 0 {
                None
            } else {
                Some(format!("row-{i:04}-{}", "x".repeat(120)))
            }
        })
        .collect();
    let inner: Int32Array = (0..n as i32).map(|i| i * 10).collect();
    let struct_nulls = NullBuffer::from((0..n).map(|i| i % 5 != 0).collect::<Vec<_>>());
    let s = StructArray::new(struct_fields, vec![Arc::new(inner)], Some(struct_nulls));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(k), Arc::new(payload), Arc::new(s)],
    )
    .unwrap();

    let props = WriterProperties::builder()
        .set_compression(CompressionCodec::ZSTD.into())
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(100)
        .set_data_page_size_limit(4 * 1024)
        .set_max_row_group_row_count(Some(n))
        .build();
    let file = write_par1_rgs(&[batch], props);

    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let meta = ParquetReader::open_metadata(&file, open).unwrap();
    let pi = meta.page_index().expect("page index loaded");
    let oi_k = pi.offset_index(0, 0).expect("k offset index");
    let oi_payload = pi.offset_index(0, 1).expect("payload offset index");
    let oi_s = pi.offset_index(0, 2).expect("s offset index");
    let k_starts: Vec<i64> = oi_k
        .page_locations
        .iter()
        .map(|l| l.first_row_index)
        .collect();
    let p_starts: Vec<i64> = oi_payload
        .page_locations
        .iter()
        .map(|l| l.first_row_index)
        .collect();
    assert!(k_starts.len() >= 3, "k pages: {k_starts:?}");
    assert!(
        p_starts.len() > k_starts.len(),
        "payload pages: {p_starts:?}"
    );
    assert_ne!(k_starts, p_starts, "boundaries must be misaligned");

    let total_pages = (oi_k.page_locations.len()
        + oi_payload.page_locations.len()
        + oi_s.page_locations.len()) as u64;

    // A) Straddling window size (batch_size = 50) across misaligned pages under
    //    FilterFirst: exact parity AND 0 boundary page re-decompressions!
    let filter_every_third = Filter::Column {
        target: ColumnTarget::Name("k".into()),
        filter: Arc::new(ModArrayEval(3)),
    };
    let expected = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery {
            filters: vec![filter_every_third.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    let source = RecordingSource::new(file.clone(), IoHints::LOCAL);
    let mut decoder = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_filter(filter_every_third)
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_batch_size(50)
            .with_io_hints(IoHints::LOCAL),
    )
    .unwrap();
    let (got, skips) = drive_batches(&mut decoder, &source);
    assert!(skips.is_empty(), "{skips:?}");
    assert_batches_eq_exact(&got, &expected.batches, "misaligned FilterFirst mod3");
    // Every page in the RG is decompressed AT MOST ONCE (0 re-decompressions).
    let metrics = decoder.metrics();
    assert!(
        metrics.pages_decompressed <= total_pages,
        "boundary re-decompression detected: decompressed={} > total_pages={}",
        metrics.pages_decompressed,
        total_pages
    );
    assert!(metrics.pages_decompressed > 0);

    // B) 0-survivor filter under FilterFirst -> ZERO payload bytes read!
    let payload_span = chunk_span(&meta.parquet_metadata().row_groups[0].columns[1]);
    let s_span = chunk_span(&meta.parquet_metadata().row_groups[0].columns[2]);
    let zero_filter = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::Eq(ScalarValue::Int32(999_999)),
        null_allowed: false,
    };
    source.clear();
    let mut decoder_zero = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_filter(zero_filter)
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_batch_size(50)
            .with_io_hints(IoHints::LOCAL),
    )
    .unwrap();
    let (got_zero, skips_zero) = drive_batches(&mut decoder_zero, &source);
    assert!(got_zero.is_empty());
    assert_eq!(skips_zero, vec![(0, SkipReason::FilteredOut)]);
    assert_eq!(source.bytes_overlapping(payload_span), 0);
    assert_eq!(source.bytes_overlapping(s_span), 0);

    // C) Single surviving row near the end (row 350) under FilterFirst ->
    //    only the trailing payload page is read, NOT early payload pages!
    let single_filter = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::Eq(ScalarValue::Int32(350)),
        null_allowed: false,
    };
    let expected_single = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery {
            filters: vec![single_filter.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    source.clear();
    let mut decoder_single = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_filter(single_filter)
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_batch_size(50)
            .with_io_hints(IoHints::LOCAL),
    )
    .unwrap();
    let (got_single, _) = drive_batches(&mut decoder_single, &source);
    assert_batches_eq_exact(
        &got_single,
        &expected_single.batches,
        "FilterFirst single trailing survivor",
    );
    let first_payload_page = &oi_payload.page_locations[0];
    let first_payload_range = first_payload_page.offset as u64
        ..(first_payload_page.offset as u64 + first_payload_page.compressed_page_size as u64);
    assert_eq!(
        source.bytes_overlapping(first_payload_range),
        0,
        "early payload page must not be read when only row 350 survives"
    );
    assert!(decoder_single.metrics().pages_skipped > 0);
}

// ---------------------------------------------------------------------------
// 2. Skipped page with intentionally corrupted CRC bytes succeeds

#[test]
fn skipped_page_corrupted_crc_succeeds_for_page_index_and_filter_first() {
    let n = 300usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Utf8, false),
    ]));
    let k: Int32Array = (0..n as i32).collect();
    let v: StringArray = (0..n)
        .map(|i| Some(format!("val-{i:04}-{}", "z".repeat(80))))
        .collect();
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(k), Arc::new(v)]).unwrap();

    let props = WriterProperties::builder()
        .set_compression(CompressionCodec::SNAPPY.into())
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_page_checksum_enabled(true)
        .set_data_page_row_count_limit(50)
        .set_data_page_size_limit(2 * 1024)
        .set_max_row_group_row_count(Some(n))
        .build();
    let clean_file = write_par1_rgs(&[batch], props);

    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let clean_meta = ParquetReader::open_metadata(&clean_file, open.clone()).unwrap();
    let pi = clean_meta.page_index().unwrap();
    let oi_k = pi.offset_index(0, 0).unwrap();
    let oi_v = pi.offset_index(0, 1).unwrap();
    assert!(oi_k.page_locations.len() >= 3);
    assert!(oi_v.page_locations.len() >= 3);

    // Flip the last byte of a data page body (triggers ChecksumMismatch if read).
    let corrupt_page = |base: &Bytes, loc: &PageLocation| -> Bytes {
        let mut raw = base.to_vec();
        let start = loc.offset as usize;
        let end = start + loc.compressed_page_size as usize;
        let (_, header_len) =
            read_page_header(&raw[start..end], &PageHeaderOptions::new()).unwrap();
        let body_last = end - 1;
        assert!(body_last >= start + header_len);
        raw[body_last] ^= 0xFF;
        Bytes::from(raw)
    };

    // Case A: Corrupt middle page of `k` (page 1) and prune it via Page Index.
    let k_p1 = &oi_k.page_locations[1];
    let k_p1_end = oi_k.page_locations[2].first_row_index as i32;
    let corrupt_k_file = corrupt_page(&clean_file, k_p1);

    // Unfiltered read with verify_checksums(true) MUST fail with ChecksumMismatch.
    let err = ParquetReader::from_decoder(
        corrupt_k_file.clone(),
        FileDecoder::try_new(
            ParquetReader::open_metadata(&corrupt_k_file, open.clone()).unwrap(),
            ReadOptions::new().with_verify_checksums(true),
        )
        .unwrap(),
    )
    .collect::<Result<Vec<_>>>()
    .unwrap_err();
    assert!(
        matches!(err, ParquetError::ChecksumMismatch { .. }),
        "expected ChecksumMismatch, got {err:?}"
    );

    // Filter selecting only rows >= k_p1_end prunes page 1 via Page Index -> succeeds!
    let filter_after_p1 = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::Range {
            lower: Some((ScalarValue::Int32(k_p1_end), true)),
            upper: None,
        },
        null_allowed: false,
    };
    let expected_a = evaluate_file(
        &clean_file,
        &clean_meta,
        &ReferenceQuery {
            filters: vec![filter_after_p1.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let got_a: Vec<RecordBatch> = ParquetReader::from_decoder(
        corrupt_k_file.clone(),
        FileDecoder::try_new(
            ParquetReader::open_metadata(&corrupt_k_file, open.clone()).unwrap(),
            ReadOptions::new()
                .with_filter(filter_after_p1)
                .with_fetch_policy(FetchPolicy::RowGroup)
                .with_verify_checksums(true),
        )
        .unwrap(),
    )
    .collect::<Result<_>>()
    .unwrap();
    assert_batches_eq_exact(
        &got_a,
        &expected_a.batches,
        "corrupt page skipped via PageIndex",
    );

    // Case B: Corrupt middle page of payload `v` (page 1), disable Page Index
    // pruning, and skip payload page 1 via FilterFirst (survivors in page 0 and
    // page 2 only within a single wide window)!
    let v_p1 = &oi_v.page_locations[1];
    let v_p1_start = v_p1.first_row_index as i32;
    let v_p1_end = oi_v.page_locations[2].first_row_index as i32;
    assert!(v_p1_start > 0 && v_p1_end < n as i32);
    let corrupt_v_file = corrupt_page(&clean_file, v_p1);

    let filter_skip_v_p1 = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::In(Arc::from([
            ScalarValue::Int32(0),
            ScalarValue::Int32(v_p1_end + 1),
        ])),
        null_allowed: false,
    };
    let expected_b = evaluate_file(
        &clean_file,
        &clean_meta,
        &ReferenceQuery {
            filters: vec![filter_skip_v_p1.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let got_b: Vec<RecordBatch> = ParquetReader::from_decoder(
        corrupt_v_file.clone(),
        FileDecoder::try_new(
            ParquetReader::open_metadata(&corrupt_v_file, open).unwrap(),
            ReadOptions::new()
                .with_filter(filter_skip_v_p1)
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(true)
                .with_batch_size(300),
        )
        .unwrap(),
    )
    .collect::<Result<_>>()
    .unwrap();
    assert_batches_eq_exact(
        &got_b,
        &expected_b.batches,
        "corrupt payload page skipped via FilterFirst",
    );
}

// ---------------------------------------------------------------------------
// 3. Partial corrupt OffsetIndex graceful degradation

#[test]
fn partial_corrupt_offset_index_degrades_gracefully_per_column() {
    let n = 200usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Utf8, false),
    ]));
    let a: Int32Array = (0..n as i32).collect();
    let b: StringArray = (0..n).map(|i| Some(format!("b-{i:04}"))).collect();
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(a), Arc::new(b)]).unwrap();

    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(50)
        .set_max_row_group_row_count(Some(n))
        .build();
    let file = write_par1_rgs(&[batch], props);

    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let base_meta = ParquetReader::open_metadata(&file, open).unwrap();
    let orig_pi = base_meta.page_index().unwrap().clone();

    // Corrupt OffsetIndex on column 1 (`b`): duplicate first_row_index = 0 (0-row continuation).
    let mut bad_oi = OffsetIndex::default();
    let mut l0 = PageLocation::default();
    l0.offset = base_meta.parquet_metadata().row_groups[0].columns[1].data_page_offset;
    l0.compressed_page_size = 16;
    l0.first_row_index = 0;
    let mut l1 = l0;
    l1.offset += 16;
    l1.first_row_index = 0;
    bad_oi.page_locations = vec![l0, l1];

    let mut override_offset = HashMap::new();
    override_offset.insert((0, 1), Arc::new(bad_oi));
    let meta = base_meta.with_page_index(Arc::new(OverridePageIndex {
        inner: orig_pi,
        override_offset,
    }));

    let filter = Filter::Pred {
        target: ColumnTarget::Name("a".into()),
        pred: ColumnPred::Range {
            lower: Some((ScalarValue::Int32(120), true)),
            upper: Some((ScalarValue::Int32(160), false)),
        },
        null_allowed: false,
    };
    let expected = evaluate_file(
        &file,
        &base_meta,
        &ReferenceQuery {
            filters: vec![filter.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    for policy in [FetchPolicy::RowGroup, FetchPolicy::FilterFirst] {
        let got: Vec<RecordBatch> = ParquetReader::from_decoder(
            file.clone(),
            FileDecoder::try_new(
                meta.clone(),
                ReadOptions::new()
                    .with_filter(filter.clone())
                    .with_fetch_policy(policy)
                    .with_batch_size(32),
            )
            .unwrap(),
        )
        .collect::<Result<_>>()
        .unwrap();
        assert_batches_eq_exact(
            &got,
            &expected.batches,
            &format!("partial corrupt OffsetIndex ({policy:?})"),
        );
    }
}

// ---------------------------------------------------------------------------
// Nested RowGroup payload decoding after filtering.

#[test]
fn row_group_nested_payload_skips_crc_in_gaps_with_misaligned_pages() {
    let n = 96usize;
    let mut lists = ListBuilder::new(Int32Builder::new());
    for i in 0..n as i32 {
        if i % 9 == 0 {
            lists.append_null();
        } else {
            for j in 0..i % 4 {
                lists
                    .values()
                    .append_option((j % 2 == 0).then_some(i * 10 + j));
            }
            lists.append(true);
        }
    }
    let fields = Fields::from(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, true),
    ]);
    let nested = StructArray::new(
        fields,
        vec![
            Arc::new(Int32Array::from_iter_values((0..n as i32).map(|i| i * -11))),
            Arc::new(Int32Array::from_iter(
                (0..n as i32).map(|i| (i % 6 != 0).then_some(i * 7)),
            )),
        ],
        Some(NullBuffer::from_iter((0..n).map(|i| i % 5 != 0))),
    );
    let batch = RecordBatch::try_from_iter([
        (
            "k",
            Arc::new(Int32Array::from_iter_values(0..n as i32)) as ArrayRef,
        ),
        ("s", Arc::new(nested) as ArrayRef),
        ("items", Arc::new(lists.finish()) as ArrayRef),
    ])
    .unwrap();
    let filter = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::In(Arc::from([3, 5, 55, 57, 86, 90].map(ScalarValue::Int32))),
        null_allowed: false,
    };
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let props = WriterProperties::builder()
            .set_writer_version(version)
            .set_compression(CompressionCodec::SNAPPY.into())
            .set_dictionary_enabled(true)
            .set_page_checksum_enabled(true)
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_data_page_row_count_limit(12)
            .set_column_data_page_row_count_limit(ColumnPath::new(vec!["s".into(), "a".into()]), 8)
            .set_column_data_page_row_count_limit(ColumnPath::new(vec!["s".into(), "b".into()]), 16)
            .set_max_row_group_row_count(Some(n))
            .build();
        let clean = write_par1_rgs(std::slice::from_ref(&batch), props);
        let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
        let meta = ParquetReader::open_metadata(&clean, open).unwrap();
        let index = meta.page_index().unwrap();
        let mut corrupt = clean.to_vec();
        let mut boundaries = Vec::new();
        for leaf in 1..=3 {
            let oi = index.offset_index(0, leaf).unwrap();
            let pages = &oi.page_locations;
            boundaries.push(pages[1].first_row_index);
            let corrupt_loc = pages
                .windows(2)
                .find(|pair| pair[0].first_row_index >= 16 && pair[1].first_row_index <= 48)
                .map(|pair| &pair[0])
                .expect("a complete payload page inside the gap");
            let end = (corrupt_loc.offset + i64::from(corrupt_loc.compressed_page_size)) as usize;
            corrupt[end - 1] ^= 0xff;
        }
        boundaries.sort_unstable();
        boundaries.dedup();
        assert!(
            boundaries.len() >= 2,
            "fixture needs misaligned payload pages"
        );
        let corrupt = Bytes::from(corrupt);
        let err = ParquetReader::from_metadata(
            corrupt.clone(),
            meta.clone(),
            ReadOptions::new().with_verify_checksums(true),
        )
        .unwrap()
        .collect::<Result<Vec<_>>>()
        .unwrap_err();
        assert!(matches!(err, ParquetError::ChecksumMismatch { .. }));

        let expected = evaluate_file(
            &clean,
            &meta,
            &ReferenceQuery {
                filters: vec![filter.clone()],
                offset: 1,
                limit: Some(4),
                ..Default::default()
            },
        )
        .unwrap();
        let options = |policy| {
            ReadOptions::new()
                .with_filter(filter.clone())
                .with_fetch_policy(policy)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(true)
                .with_batch_size(64)
                .with_offset(1)
                .with_limit(4)
        };
        let payload = chunk_span(&meta.parquet_metadata().row_groups[0].columns[3]);
        for policy in [FetchPolicy::RowGroup, FetchPolicy::FilterFirst] {
            let src = RecordingSource::new(corrupt.clone(), IoHints::IN_MEMORY);
            let mut reader =
                ParquetReader::from_metadata(&src, meta.clone(), options(policy)).unwrap();
            let got = reader.by_ref().collect::<Result<Vec<_>>>().unwrap();
            assert_batches_eq_exact(&got, &expected.batches, &format!("{version:?} {policy:?}"));
            assert!(
                reader.metrics().pages_skipped >= 3,
                "{version:?} {policy:?}"
            );
            let read = src.bytes_overlapping(payload.clone());
            if policy == FetchPolicy::RowGroup {
                assert_eq!(read, payload.end - payload.start, "full chunk fetched once");
            } else {
                assert!(
                    read < payload.end - payload.start,
                    "omits skipped pages at I/O"
                );
            }
        }

        let actual_start = index.offset_index(0, 3).unwrap().page_locations[1].first_row_index;
        assert!(actual_start > 1);
        let probe_meta = if version == WriterVersion::PARQUET_2_0 {
            // Data Page v2 headers carry authoritative `num_rows`, so a shifted
            // monotonic `OffsetIndex` must not misalign contiguous reads.
            let mut wrong_rows = (*index.offset_index(0, 3).unwrap()).clone();
            wrong_rows.page_locations[1].first_row_index -= 1;
            meta.clone().with_page_index(Arc::new(OverridePageIndex {
                inner: Arc::clone(index),
                override_offset: HashMap::from([((0, 3), Arc::new(wrong_rows))]),
            }))
        } else {
            // Data Page v1 headers lack `num_rows`, so contiguous skipping
            // trusts a validated `OffsetIndex`; callers recover from a broken
            // index by opening with `PageIndexPolicy::Skip`.
            let skip_index = OpenOptions::new().with_page_index(PageIndexPolicy::Skip);
            ParquetReader::open_metadata(&clean, skip_index).unwrap()
        };
        let got = ParquetReader::from_metadata(
            clean.clone(),
            probe_meta,
            ReadOptions::new()
                .with_filter(Filter::Pred {
                    target: ColumnTarget::Name("k".into()),
                    pred: ColumnPred::Eq(ScalarValue::Int32(actual_start as i32)),
                    null_allowed: false,
                })
                .with_fetch_policy(FetchPolicy::RowGroup)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(true)
                .with_batch_size(64)
                .with_limit(1),
        )
        .unwrap()
        .collect::<Result<Vec<_>>>()
        .unwrap();
        assert_batches_eq_exact(
            &got,
            &[batch.slice(actual_start as usize, 1)],
            &format!("{version:?}: row alignment must match expected row"),
        );

        for truncated in [false, true] {
            let mut invalid = (*index.offset_index(0, 3).unwrap()).clone();
            if truncated {
                invalid.page_locations.pop().unwrap();
            } else {
                invalid.page_locations[1].first_row_index = 0;
            }
            let fallback = meta.clone().with_page_index(Arc::new(OverridePageIndex {
                inner: Arc::clone(index),
                override_offset: HashMap::from([((0, 3), Arc::new(invalid))]),
            }));
            let got = ParquetReader::from_metadata(
                clean.clone(),
                fallback,
                options(FetchPolicy::RowGroup),
            )
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
            assert_batches_eq_exact(&got, &expected.batches, "unusable List index falls back");
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Repeated List V1 & V2 sparse page skipping + synthetic rep[0] != 0 error

#[test]
fn repeated_list_v1_and_v2_sparse_page_skipping_and_rep_nonzero_rejection() {
    let n = 240usize;
    let mut list_builder = ListBuilder::new(Int32Builder::new());
    for i in 0..n as i32 {
        if i % 11 == 0 {
            list_builder.append_null();
        } else if i % 7 == 0 {
            list_builder.append(true); // empty list
        } else {
            for j in 0..(i % 5 + 1) {
                if (i + j) % 6 == 0 {
                    list_builder.values().append_null();
                } else {
                    list_builder.values().append_value(i * 100 + j);
                }
            }
            list_builder.append(true);
        }
    }
    let lists = list_builder.finish();
    let k: Int32Array = (0..n as i32).collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("items", lists.data_type().clone(), true),
    ]));
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(k), Arc::new(lists)]).unwrap();

    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let props = WriterProperties::builder()
            .set_writer_version(version)
            .set_compression(CompressionCodec::SNAPPY.into())
            .set_dictionary_enabled(false)
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_data_page_row_count_limit(40)
            .set_max_row_group_row_count(Some(n))
            .build();
        let file = write_par1_rgs(std::slice::from_ref(&batch), props);

        let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
        let meta = ParquetReader::open_metadata(&file, open).unwrap();
        let oi_items = meta.page_index().unwrap().offset_index(0, 1).unwrap();
        assert!(oi_items.page_locations.len() >= 4);

        // Select rows in page 0 and page 4+, skipping middle pages of `items`.
        let filter = Filter::Pred {
            target: ColumnTarget::Name("k".into()),
            pred: ColumnPred::In(Arc::from([
                ScalarValue::Int32(5),
                ScalarValue::Int32(195),
                ScalarValue::Int32(235),
            ])),
            null_allowed: false,
        };
        let expected = evaluate_file(
            &file,
            &meta,
            &ReferenceQuery {
                filters: vec![filter.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        for policy in [FetchPolicy::RowGroup, FetchPolicy::FilterFirst] {
            let got: Vec<RecordBatch> = ParquetReader::from_decoder(
                file.clone(),
                FileDecoder::try_new(
                    meta.clone(),
                    ReadOptions::new()
                        .with_filter(filter.clone())
                        .with_fetch_policy(policy)
                        .with_batch_size(30),
                )
                .unwrap(),
            )
            .collect::<Result<_>>()
            .unwrap();
            assert_batches_eq_exact(
                &got,
                &expected.batches,
                &format!("repeated list {version:?} {policy:?}"),
            );
        }

        // Nested batch_bytes cap splits repeated List batches while preserving exact parity.
        let expected_full = evaluate_file(&file, &meta, &ReferenceQuery::default()).unwrap();
        let got_nested_budget: Vec<RecordBatch> = ParquetReader::from_decoder(
            file.clone(),
            FileDecoder::try_new(
                meta.clone(),
                ReadOptions::new()
                    .with_batch_size(8192)
                    .with_batch_bytes(512),
            )
            .unwrap(),
        )
        .collect::<Result<_>>()
        .unwrap();
        assert_batches_eq_exact(
            &got_nested_budget,
            &expected_full.batches,
            &format!("nested list batch_bytes {version:?}"),
        );
        assert!(
            got_nested_budget.len() > 2,
            "small batch_bytes must split repeated List batches ({version:?}): got {}",
            got_nested_budget.len()
        );
    }

    // Synthetic rep[0] != 0 rejection when jumping into an indexed repeated page.
    let props_uncomp = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_compression(CompressionCodec::UNCOMPRESSED.into())
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(40)
        .set_max_row_group_row_count(Some(n))
        .build();
    let v1_file = write_par1_rgs(&[batch], props_uncomp);
    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let v1_meta = ParquetReader::open_metadata(&v1_file, open).unwrap();
    let orig_oi = v1_meta.page_index().unwrap().offset_index(0, 1).unwrap();
    assert!(orig_oi.page_locations.len() >= 2);
    let p1 = &orig_oi.page_locations[1];

    // Syntactically valid V1 page whose first repetition level is 1 (not 0).
    let mut fake_body = Vec::new();
    fake_body.extend_from_slice(&2u32.to_le_bytes());
    fake_body.extend_from_slice(&[8u8, 1u8]); // RLE run of 4 rep levels = 1
    fake_body.extend_from_slice(&2u32.to_le_bytes());
    fake_body.extend_from_slice(&[8u8, 3u8]); // RLE run of 4 def levels = 3
    for v in 0..4i32 {
        fake_body.extend_from_slice(&v.to_le_bytes());
    }
    let mut fake_page = Vec::new();
    write_data_page_v1_header(
        &mut fake_page,
        &DataPageV1Header {
            uncompressed_size: fake_body.len(),
            compressed_size: fake_body.len(),
            crc: None,
            num_values: 4,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        },
    )
    .unwrap();
    fake_page.extend_from_slice(&fake_body);
    assert!(
        fake_page.len() <= p1.compressed_page_size as usize,
        "fake page must fit in original slot"
    );

    let mut bad_bytes = v1_file.to_vec();
    let p1_off = p1.offset as usize;
    bad_bytes[p1_off..p1_off + fake_page.len()].copy_from_slice(&fake_page);
    let bad_file = Bytes::from(bad_bytes);

    let mut patched_oi = (*orig_oi).clone();
    patched_oi.page_locations[1].compressed_page_size = fake_page.len() as i32;
    let mut override_offset = HashMap::new();
    override_offset.insert((0, 1), Arc::new(patched_oi));
    let bad_meta = v1_meta.with_page_index(Arc::new(OverridePageIndex {
        inner: v1_meta.page_index().unwrap().clone(),
        override_offset,
    }));

    let target_row = p1.first_row_index as i32;
    let res: Result<Vec<RecordBatch>> = ParquetReader::from_decoder(
        bad_file,
        FileDecoder::try_new(
            bad_meta,
            ReadOptions::new()
                .with_filter(Filter::Pred {
                    target: ColumnTarget::Name("k".into()),
                    pred: ColumnPred::Eq(ScalarValue::Int32(target_row)),
                    null_allowed: false,
                })
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_pruning(PruningOptions::DECODE_ONLY),
        )
        .unwrap(),
    )
    .collect();
    assert!(
        res.is_err(),
        "jumping into a page with rep[0] != 0 must fail"
    );
}

// ---------------------------------------------------------------------------
// 5. Whole-SBBF Bloom pruning end-to-end (1-RTT & 2-RTT, -0.0, IN, PLAIN)

#[test]
fn bloom_filter_pruning_one_rtt_two_rtt_signed_zero_in_partial_and_plain_fallback() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("f", DataType::Float32, false),
        Field::new("plain_tag", DataType::Utf8, false),
    ]));
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(1..=100)),
            Arc::new(Float32Array::from_iter_values(
                (0..100).map(|i| if i == 10 { -0.0_f32 } else { 1.5_f32 }),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..100).map(|i| format!("rg0-plain-{i}")),
            )),
        ],
    )
    .unwrap();
    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(1001..=1100)),
            Arc::new(Float32Array::from_iter_values((0..100).map(|_| 10.0_f32))),
            Arc::new(StringArray::from_iter_values(
                (0..100).map(|i| format!("rg1-plain-{i}")),
            )),
        ],
    )
    .unwrap();

    let bf = BloomFilterProperties::builder()
        .with_fpp(0.001)
        .with_max_ndv(128)
        .try_build()
        .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(100))
        .set_bloom_filter_position(BloomFilterPosition::End)
        .set_column_bloom_filter_properties(ColumnPath::from("id"), bf.clone())
        .set_column_bloom_filter_properties(ColumnPath::from("f"), bf.clone())
        .set_column_bloom_filter_properties(ColumnPath::from("plain_tag"), bf)
        .set_column_dictionary_enabled(ColumnPath::from("plain_tag"), false)
        .build();
    let file_1rtt = write_par1_rgs(&[rg0, rg1], props);
    let file_2rtt = rewrite_footer(&file_1rtt, |_, rgs| {
        for rg in rgs {
            for col in &mut rg.columns {
                col.bloom_filter_length = None;
            }
        }
    });

    let mut bloom_only = PruningOptions::DECODE_ONLY;
    bloom_only.bloom_filters = true;

    for (label, file) in [("1-RTT", file_1rtt), ("2-RTT", file_2rtt)] {
        let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();
        let rg0_data_span = chunk_span(&meta.parquet_metadata().row_groups[0].columns[0]);
        let rg1_data_span = chunk_span(&meta.parquet_metadata().row_groups[1].columns[0]);
        let source = RecordingSource::new(file.clone(), IoHints::LOCAL);

        // A) Missing value prunes BOTH RGs with SkipReason::BloomPruned & 0 data chunk I/O.
        source.clear();
        let mut dec_miss = FileDecoder::try_new(
            meta.clone(),
            ReadOptions::new()
                .with_filter(Filter::Pred {
                    target: ColumnTarget::Name("id".into()),
                    pred: ColumnPred::Eq(ScalarValue::Int64(500)),
                    null_allowed: false,
                })
                .with_pruning(bloom_only),
        )
        .unwrap();
        let (got_miss, skips_miss) = drive_batches(&mut dec_miss, &source);
        assert!(got_miss.is_empty(), "{label}");
        assert_eq!(
            skips_miss,
            vec![(0, SkipReason::BloomPruned), (1, SkipReason::BloomPruned)],
            "{label}"
        );
        assert_eq!(source.bytes_overlapping(rg0_data_span), 0, "{label}");
        assert_eq!(
            source.bytes_overlapping(rg1_data_span.clone()),
            0,
            "{label}"
        );

        // B) Eq(+0.0) keeps RG 0 (which stored -0.0!), prunes RG 1 via Bloom!
        let f_zero = Filter::Pred {
            target: ColumnTarget::Name("f".into()),
            pred: ColumnPred::Eq(ScalarValue::Float32(0.0)),
            null_allowed: false,
        };
        let expected_zero = evaluate_file(
            &file,
            &meta,
            &ReferenceQuery {
                filters: vec![f_zero.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        source.clear();
        let mut dec_zero = FileDecoder::try_new(
            meta.clone(),
            ReadOptions::new()
                .with_filter(f_zero)
                .with_pruning(bloom_only),
        )
        .unwrap();
        let (got_zero, skips_zero) = drive_batches(&mut dec_zero, &source);
        assert_batches_eq_exact(&got_zero, &expected_zero.batches, &format!("{label} +0.0"));
        assert_eq!(skips_zero, vec![(1, SkipReason::BloomPruned)], "{label}");
        assert_eq!(source.bytes_overlapping(rg1_data_span), 0, "{label}");

        // C) IN(999, 50) partial miss keeps RG 0, prunes RG 1!
        let f_in = Filter::Pred {
            target: ColumnTarget::Name("id".into()),
            pred: ColumnPred::In(Arc::from([ScalarValue::Int64(999), ScalarValue::Int64(50)])),
            null_allowed: false,
        };
        let expected_in = evaluate_file(
            &file,
            &meta,
            &ReferenceQuery {
                filters: vec![f_in.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        source.clear();
        let mut dec_in = FileDecoder::try_new(
            meta.clone(),
            ReadOptions::new()
                .with_filter(f_in)
                .with_pruning(bloom_only),
        )
        .unwrap();
        let (got_in, skips_in) = drive_batches(&mut dec_in, &source);
        assert_batches_eq_exact(&got_in, &expected_in.batches, &format!("{label} IN"));
        assert_eq!(skips_in, vec![(1, SkipReason::BloomPruned)], "{label}");

        // D) PLAIN-encoded chunk hit is NOT falsely dropped, and miss prunes RG 1.
        let f_plain = Filter::Pred {
            target: ColumnTarget::Name("plain_tag".into()),
            pred: ColumnPred::Eq(ScalarValue::Bytes(Bytes::from_static(b"rg0-plain-42"))),
            null_allowed: false,
        };
        let expected_plain = evaluate_file(
            &file,
            &meta,
            &ReferenceQuery {
                filters: vec![f_plain.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        let mut dec_plain = FileDecoder::try_new(
            meta,
            ReadOptions::new()
                .with_filter(f_plain)
                .with_pruning(bloom_only),
        )
        .unwrap();
        let (got_plain, skips_plain) = drive_batches(&mut dec_plain, &source);
        assert_batches_eq_exact(
            &got_plain,
            &expected_plain.batches,
            &format!("{label} PLAIN"),
        );
        assert_eq!(skips_plain, vec![(1, SkipReason::BloomPruned)], "{label}");
    }
}

// ---------------------------------------------------------------------------
// 6. Mixed poll_batch -> poll_row_group under FilterFirst, DynamicFilter,
//    Projection::None, FetchPolicy::Adaptive, and batch_bytes / window_bytes

#[test]
fn mixed_handoff_dynamic_filter_projection_none_adaptive_and_budgets() {
    let n = 200usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let make_rg = |base: i32| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from_iter_values(base..base + n as i32)),
                Arc::new(StringArray::from_iter_values(
                    (0..n).map(|i| format!("rg{base}-{i:04}-{}", "p".repeat(160))),
                )),
            ],
        )
        .unwrap()
    };
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(40)
        .set_data_page_size_limit(4 * 1024)
        .set_max_row_group_row_count(Some(n))
        .build();
    let file = write_par1_rgs(&[make_rg(0), make_rg(1000)], props);
    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let meta = ParquetReader::open_metadata(&file, open).unwrap();

    // A) Mixed poll_batch() -> poll_row_group() mid-RG under FilterFirst!
    let filter_even = Filter::Column {
        target: ColumnTarget::Name("k".into()),
        filter: Arc::new(ModArrayEval(2)),
    };
    let expected_mixed = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery {
            filters: vec![filter_even.clone()],
            offset: 5,
            limit: Some(120),
            ..Default::default()
        },
    )
    .unwrap();
    let mut dec_mixed = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_filter(filter_even)
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_batch_size(30)
            .with_offset(5)
            .with_limit(120),
    )
    .unwrap();
    let mut got_mixed = Vec::new();
    loop {
        match dec_mixed.poll_batch().unwrap() {
            PollDecode::Ready(b) => {
                got_mixed.push(b);
                break;
            }
            PollDecode::NeedIo => {
                answer_all(&mut dec_mixed, &file);
            }
            other => panic!("unexpected before first batch: {other:?}"),
        }
    }
    assert!(!dec_mixed.is_at_row_group_boundary());
    loop {
        match dec_mixed.poll_row_group().unwrap() {
            PollDecode::Ready(rg) => {
                let mut rg_batches: Vec<RecordBatch> = rg.map(Result::unwrap).collect();
                got_mixed.append(&mut rg_batches);
            }
            PollDecode::RowGroupSkipped { .. } => {}
            PollDecode::NeedIo => {
                answer_all(&mut dec_mixed, &file);
            }
            PollDecode::Finished => break,
        }
    }
    assert_batches_eq_exact(
        &got_mixed,
        &expected_mixed.batches,
        "mixed poll_batch -> poll_row_group FilterFirst",
    );

    // B) DynamicFilter tightening mid-RG (None -> k < 10) under FilterFirst.
    let dyn_filter = DynamicSwitch::new(None);
    let mut dec_dyn = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_filter(Filter::Dynamic {
                target: ColumnTarget::Name("k".into()),
                source: Arc::clone(&dyn_filter) as Arc<dyn DynamicFilter>,
            })
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_batch_size(50),
    )
    .unwrap();
    let mut dyn_rows = 0usize;
    let mut dyn_skips = Vec::new();
    let mut tightened = false;
    loop {
        match dec_dyn.poll_batch().unwrap() {
            PollDecode::Ready(b) => {
                dyn_rows += b.num_rows();
                if !tightened {
                    tightened = true;
                    dyn_filter.set(ColumnPred::Range {
                        lower: None,
                        upper: Some((ScalarValue::Int32(10), false)),
                    });
                }
            }
            PollDecode::RowGroupSkipped { row_group, reason } => {
                dyn_skips.push((row_group, reason));
            }
            PollDecode::NeedIo => {
                answer_all(&mut dec_dyn, &file);
            }
            PollDecode::Finished => break,
        }
    }
    assert_eq!(
        dyn_rows, 50,
        "only window 0 (50 rows) should pass before tightening to k < 10"
    );
    assert_eq!(dyn_skips, vec![(1, SkipReason::DynamicFilterPruned)]);

    // C) Projection::None + FilterFirst -> 0 payload I/O and exact count!
    let filter_range = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::Range {
            lower: Some((ScalarValue::Int32(25), true)),
            upper: Some((ScalarValue::Int32(1025), false)),
        },
        null_allowed: false,
    };
    let expected_none = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery {
            projection: Projection::None,
            filters: vec![filter_range.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let src_none = RecordingSource::new(file.clone(), IoHints::LOCAL);
    let mut dec_none = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_projection(Projection::None)
            .with_filter(filter_range)
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_batch_size(40),
    )
    .unwrap();
    let (got_none, _) = drive_batches(&mut dec_none, &src_none);
    assert_batches_eq_exact(
        &got_none,
        &expected_none.batches,
        "Projection::None + FilterFirst",
    );
    assert_eq!(
        got_none.len(),
        2,
        "one coalesced 0-column batch per surviving RG"
    );
    assert_eq!(
        src_none.bytes_overlapping(chunk_span(
            &meta.parquet_metadata().row_groups[0].columns[1]
        )),
        0
    );

    // D) FetchPolicy::Adaptive: IN_MEMORY uses 1-RTT RowGroup (reads payload),
    //    whereas REMOTE with small coalesce_gap and <= 25% filter share uses
    //    FilterFirst (0 payload bytes read on 0-survivor RG!).
    let payload_rg0 = chunk_span(&meta.parquet_metadata().row_groups[0].columns[1]);
    let zero_filter = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::Eq(ScalarValue::Int32(-1)),
        null_allowed: false,
    };
    let src_mem = RecordingSource::new(file.clone(), IoHints::IN_MEMORY);
    let mut dec_mem = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_filter(zero_filter.clone())
            .with_fetch_policy(FetchPolicy::Adaptive)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_io_hints(IoHints::IN_MEMORY),
    )
    .unwrap();
    let (b_mem, _) = drive_batches(&mut dec_mem, &src_mem);
    assert!(b_mem.is_empty());
    assert!(src_mem.bytes_overlapping(payload_rg0.clone()) > 0);

    let remote_hints = IoHints::REMOTE.with_coalesce_gap(1024);
    let src_remote = RecordingSource::new(file.clone(), remote_hints);
    let mut dec_remote = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_filter(zero_filter)
            .with_fetch_policy(FetchPolicy::Adaptive)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_io_hints(remote_hints),
    )
    .unwrap();
    let (b_remote, _) = drive_batches(&mut dec_remote, &src_remote);
    assert!(b_remote.is_empty());
    assert_eq!(
        src_remote.bytes_overlapping(payload_rg0),
        0,
        "Adaptive should pick FilterFirst when filter share <= 25% and payload > coalesce_gap"
    );

    // E) batch_bytes and window_bytes budgets cut batches smaller while preserving exact parity.
    let expected_all = evaluate_file(&file, &meta, &ReferenceQuery::default()).unwrap();
    let got_budgeted: Vec<RecordBatch> = ParquetReader::from_decoder(
        file.clone(),
        FileDecoder::try_new(
            meta.clone(),
            ReadOptions::new()
                .with_batch_size(8192)
                .with_batch_bytes(2 * 1024)
                .with_window_bytes(2 * 1024),
        )
        .unwrap(),
    )
    .collect::<Result<_>>()
    .unwrap();
    assert_batches_eq_exact(&got_budgeted, &expected_all.batches, "batch_bytes budget");
    assert!(
        got_budgeted.len() > 2,
        "small batch_bytes must split wide batches: got {} batches",
        got_budgeted.len()
    );
    assert!(
        got_budgeted.iter().all(|b| b.num_rows() < n),
        "each batch must be capped below full RG rows"
    );

    // F) FilterFirst recovers without error when every IoIntent::Prefetch request is declined.
    let mut dec_decline = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_filter(Filter::Pred {
                target: ColumnTarget::Name("k".into()),
                pred: ColumnPred::Range {
                    lower: Some((ScalarValue::Int32(25), true)),
                    upper: Some((ScalarValue::Int32(1025), false)),
                },
                null_allowed: false,
            })
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_batch_size(40)
            .with_prefetch_bytes(64 * 1024),
    )
    .unwrap();
    let expected_decline = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery {
            filters: vec![Filter::Pred {
                target: ColumnTarget::Name("k".into()),
                pred: ColumnPred::Range {
                    lower: Some((ScalarValue::Int32(25), true)),
                    upper: Some((ScalarValue::Int32(1025), false)),
                },
                null_allowed: false,
            }],
            ..Default::default()
        },
    )
    .unwrap();
    let mut got_decline = Vec::new();
    let mut declined_prefetches = 0usize;
    loop {
        match dec_decline.poll_batch().unwrap() {
            PollDecode::Ready(b) => got_decline.push(b),
            PollDecode::RowGroupSkipped { .. } => {}
            PollDecode::NeedIo => {
                let mut reqs = Vec::new();
                dec_decline.drain_requests(&mut reqs);
                for req in reqs {
                    if req.intent == IoIntent::Prefetch {
                        declined_prefetches += 1;
                        dec_decline.decline(req.id).unwrap();
                    } else {
                        let bytes = file.read_at(req.range.clone()).unwrap();
                        dec_decline.complete(req.id, bytes).unwrap();
                    }
                }
            }
            PollDecode::Finished => break,
        }
    }
    assert!(
        declined_prefetches > 0,
        "FilterFirst with prefetch_bytes should issue at least one next-window Prefetch"
    );
    assert_batches_eq_exact(
        &got_decline,
        &expected_decline.batches,
        "FilterFirst prefetch decline recovery",
    );
}

// ---------------------------------------------------------------------------
// 7. Lazy PageIndexLoader pruning (OpenOptions::default() without preloaded index)

#[test]
fn lazy_page_index_pruning_skips_rg_and_pages_with_zero_chunk_io() {
    let n = 200usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]));
    // Page 0: 0..49, Page 1: 100..149, Page 2: 200..249, Page 3: 300..349
    // RG stats span [0, 349] so `k == 75` passes RG stats, but Page Index
    // proves zero pages contain 75 -> PageIndexPruned with 0 data chunk I/O!
    let k: Int32Array = (0..n as i32).map(|i| (i / 50) * 100 + (i % 50)).collect();
    let v: Int32Array = (0..n as i32).collect();
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(k), Arc::new(v)]).unwrap();

    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(50)
        .set_max_row_group_row_count(Some(n))
        .build();
    let file = write_par1_rgs(&[batch], props);

    // Default OpenOptions has PageIndexPolicy::Skip -> FileDecoder lazily loads PageIndex!
    let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();
    assert!(meta.page_index().is_none());

    let k_span = chunk_span(&meta.parquet_metadata().row_groups[0].columns[0]);
    let v_span = chunk_span(&meta.parquet_metadata().row_groups[0].columns[1]);
    let source = RecordingSource::new(file.clone(), IoHints::LOCAL);

    let mut dec = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new().with_filter(Filter::Pred {
            target: ColumnTarget::Name("k".into()),
            pred: ColumnPred::Eq(ScalarValue::Int32(75)),
            null_allowed: false,
        }),
    )
    .unwrap();
    let (got, skips) = drive_batches(&mut dec, &source);
    assert!(got.is_empty());
    assert_eq!(skips, vec![(0, SkipReason::PageIndexPruned)]);
    assert_eq!(source.bytes_overlapping(k_span), 0);
    assert_eq!(source.bytes_overlapping(v_span), 0);

    // Matching only page 2 (200..249) lazily loads PageIndex and fetches ONLY page 2!
    let f_page2 = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::Eq(ScalarValue::Int32(210)),
        null_allowed: false,
    };
    let expected = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery {
            filters: vec![f_page2.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    source.clear();
    let mut dec2 = FileDecoder::try_new(meta, ReadOptions::new().with_filter(f_page2)).unwrap();
    let (got2, skips2) = drive_batches(&mut dec2, &source);
    assert!(skips2.is_empty());
    assert_batches_eq_exact(&got2, &expected.batches, "lazy PageIndex single page");
    assert!(dec2.metrics().pages_skipped >= 6);
}

// ---------------------------------------------------------------------------
// 8. FilterFirst Projection::None handoff, tighten_limit, cancel restoration,
//    and Page-Index-aware next-window filter prefetching

#[test]
fn filter_first_projection_none_handoff_tighten_cancel_and_prefetch_gaps() {
    let n = 200usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Utf8, false),
    ]));
    let make_rg = |base: i32| {
        let k: Int32Array = (0..n as i32).map(|i| base + i).collect();
        let v: StringArray = (0..n).map(|i| Some(format!("val-{base}-{i:04}"))).collect();
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(k), Arc::new(v)]).unwrap()
    };
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(50)
        .set_max_row_group_row_count(Some(n))
        .build();
    let file = write_par1_rgs(&[make_rg(0), make_rg(1000)], props);
    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let meta = ParquetReader::open_metadata(&file, open.clone()).unwrap();

    // Helper: drive `dec` through `poll_batch()` until at least `need_io_steps`
    // rounds of filter I/O have been answered and the decoder pauses at NeedIo
    // mid-RG (with window 0 already evaluated and page 1+ still pending).
    let step_until_mid_rg = |dec: &mut FileDecoder, need_io_steps: usize| {
        for _ in 0..need_io_steps {
            match dec.poll_batch().unwrap() {
                PollDecode::NeedIo => {
                    answer_all(dec, &file);
                }
                other => panic!("expected NeedIo while advancing mid-RG, got {other:?}"),
            }
        }
        assert!(
            matches!(dec.poll_batch().unwrap(), PollDecode::NeedIo),
            "decoder should pause at NeedIo mid-RG waiting for next window's filter page"
        );
    };

    // A) Projection::None + FilterFirst mid-RG handoff to poll_row_group()
    //    when window 0 matched rows (k < 30) and later windows match 0 rows:
    //    carried proj_none_rows must be emitted (never dropped or OffsetSkipped).
    let filter_first_30 = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::Range {
            lower: None,
            upper: Some((ScalarValue::Int32(30), false)),
        },
        null_allowed: false,
    };
    let mut dec_handoff = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_projection(Projection::None)
            .with_filter(filter_first_30)
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_window_bytes(64)
            .with_prefetch_bytes(0)
            .with_offset(5)
            .with_limit(100),
    )
    .unwrap();
    step_until_mid_rg(&mut dec_handoff, 1);

    let mut handoff_rows = 0usize;
    let mut handoff_skips = Vec::new();
    loop {
        match dec_handoff.poll_row_group().unwrap() {
            PollDecode::Ready(mut rg) => {
                for b in &mut rg {
                    handoff_rows += b.unwrap().num_rows();
                }
                dec_handoff.report_row_group(rg.into_report());
            }
            PollDecode::RowGroupSkipped { row_group, reason } => {
                handoff_skips.push((row_group, reason));
            }
            PollDecode::NeedIo => {
                answer_all(&mut dec_handoff, &file);
            }
            PollDecode::Finished => break,
        }
    }
    assert_eq!(
        handoff_rows, 25,
        "carried Projection::None rows (30 - offset 5 = 25) must survive mid-RG handoff"
    );
    assert_eq!(handoff_skips, vec![(1, SkipReason::FilteredOut)]);

    // B) Projection::None + FilterFirst mid-RG tighten_limit:
    //    (i) tighten below accumulated proj_none_rows -> exact tightened count,
    //    (ii) tighten above accumulated proj_none_rows -> total capped at tighten arg,
    //    (iii) tighten to 0 -> 0 rows and LimitReached.
    let filter_all_rg0 = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::Range {
            lower: None,
            upper: Some((ScalarValue::Int32(500), false)),
        },
        null_allowed: false,
    };
    for (tighten_to, expected_rows, expect_limit_skip) in
        [(10, 10, false), (65, 65, false), (0, 0, true)]
    {
        let mut dec = FileDecoder::try_new(
            meta.clone(),
            ReadOptions::new()
                .with_projection(Projection::None)
                .with_filter(filter_all_rg0.clone())
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_window_bytes(64)
                .with_prefetch_bytes(0),
        )
        .unwrap();
        step_until_mid_rg(&mut dec, 1);
        dec.tighten_limit(tighten_to);
        let (batches, skips) = drive_batches(&mut dec, &file);
        let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(
            total, expected_rows,
            "Projection::None tighten_limit({tighten_to}) must cap total emitted rows"
        );
        if expect_limit_skip {
            assert_eq!(
                skips,
                vec![(0, SkipReason::LimitReached), (1, SkipReason::LimitReached)]
            );
        }
    }

    // C1) Mid-RG skip_row_group(0) after FilterFirst consumed part of offset_left:
    //     offset_left must be restored so RG 1 skips the full offset (80).
    let filter_all = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::Range {
            lower: Some((ScalarValue::Int32(0), true)),
            upper: None,
        },
        null_allowed: false,
    };
    let mut dec_skip = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_filter(filter_all.clone())
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_window_bytes(64)
            .with_prefetch_bytes(0)
            .with_offset(80)
            .with_limit(20),
    )
    .unwrap();
    step_until_mid_rg(&mut dec_skip, 1);
    assert!(dec_skip.skip_row_group(0));
    let (got_skip, skips_skip) = drive_batches(&mut dec_skip, &file);
    let expected_rg1_offset = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery {
            row_groups: Some(vec![RowGroupSpec::all(1)]),
            filters: vec![filter_all.clone()],
            offset: 80,
            limit: Some(20),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(skips_skip, vec![(0, SkipReason::CallerSkipped)]);
    assert_batches_eq_exact(
        &got_skip,
        &expected_rg1_offset.batches,
        "skip_row_group restores FilterFirst offset_left",
    );

    // C2) Mid-RG set_row_group_filter_enabled(0, false) on Projection::None + FilterFirst
    //     after window 0 deducted both offset_left and limit_left: both must be restored!
    let mut dec_toggle = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_projection(Projection::None)
            .with_filter(filter_all)
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_window_bytes(64)
            .with_prefetch_bytes(0)
            .with_offset(10)
            .with_limit(50),
    )
    .unwrap();
    step_until_mid_rg(&mut dec_toggle, 1);
    assert!(dec_toggle.set_row_group_filter_enabled(0, false));
    let (got_toggle, _) = drive_batches(&mut dec_toggle, &file);
    let total_toggle: usize = got_toggle.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(
        total_toggle, 50,
        "set_row_group_filter_enabled must restore FilterFirst offset_left and limit_left"
    );

    // D) FilterFirst next-window prefetch skips Page-Index-pruned filter pages:
    //    5 pages of 50 rows with disjoint key ranges; filter matches page 0 and page 4.
    //    Pages 1, 2, 3 of `k` must receive 0 bytes of I/O (including Prefetch).
    let n5 = 250usize;
    let k5: Int32Array = (0..n5 as i32).map(|i| (i / 50) * 100 + (i % 50)).collect();
    let v5: StringArray = (0..n5).map(|i| Some(format!("p-{i:04}"))).collect();
    let b5 = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(k5), Arc::new(v5)]).unwrap();
    let props5 = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(50)
        .set_max_row_group_row_count(Some(n5))
        .build();
    let file5 = write_par1_rgs(&[b5], props5);
    let meta5 = ParquetReader::open_metadata(&file5, open).unwrap();
    let oi_k5 = meta5.page_index().unwrap().offset_index(0, 0).unwrap();
    assert_eq!(oi_k5.page_locations.len(), 5);

    let filter_p0_p4 = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::In(Arc::from([ScalarValue::Int32(10), ScalarValue::Int32(410)])),
        null_allowed: false,
    };
    let expected_p0_p4 = evaluate_file(
        &file5,
        &meta5,
        &ReferenceQuery {
            filters: vec![filter_p0_p4.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let src5 = RecordingSource::new(file5.clone(), IoHints::LOCAL);
    let mut dec5 = FileDecoder::try_new(
        meta5,
        ReadOptions::new()
            .with_filter(filter_p0_p4)
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_window_bytes(64)
            .with_prefetch_bytes(256 * 1024),
    )
    .unwrap();
    let (got5, skips5) = drive_batches(&mut dec5, &src5);
    assert!(skips5.is_empty());
    assert_batches_eq_exact(
        &got5,
        &expected_p0_p4.batches,
        "FilterFirst prefetch skips Page-Index-pruned filter pages",
    );
    for (idx, loc) in oi_k5.page_locations[1..=3].iter().enumerate() {
        let skipped_ord = idx + 1;
        let span = loc.offset as u64..(loc.offset as u64 + loc.compressed_page_size as u64);
        assert_eq!(
            src5.bytes_overlapping(span),
            0,
            "pruned filter page {skipped_ord} must never be fetched or prefetched"
        );
    }
}

#[test]
fn boundary_order_ascending_and_descending_page_index_pruning() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("asc_i", DataType::Int32, true),
        Field::new("desc_i", DataType::Int32, true),
        Field::new("asc_f", DataType::Float64, true),
        Field::new("desc_s", DataType::Utf8, true),
        Field::new("payload", DataType::Utf8, false),
    ]));

    let num_pages = 10usize;
    let rows_per_page = 50usize;
    let total_rows = num_pages * rows_per_page;

    let mut asc_i = Vec::with_capacity(total_rows);
    let mut desc_i = Vec::with_capacity(total_rows);
    let mut asc_f = Vec::with_capacity(total_rows);
    let mut desc_s = Vec::with_capacity(total_rows);
    let mut payload = Vec::with_capacity(total_rows);

    for p in 0..num_pages {
        for r in 0..rows_per_page {
            let row_idx = p * rows_per_page + r;
            // Overlapping ASCENDING Int32 with an all-null page (p == 4) and mixed nulls on p == 2.
            let ai = if p == 4 || (p == 2 && r % 10 == 0) {
                None
            } else {
                let base = (p as i32) * 100;
                // Spans [base, base + 130], overlapping next page by 30.
                Some(base + ((r as i32) * 130) / ((rows_per_page - 1) as i32))
            };
            asc_i.push(ai);

            // Overlapping DESCENDING Int32 with an all-null page (p == 5) and mixed nulls on p == 7.
            let di = if p == 5 || (p == 7 && r % 10 == 0) {
                None
            } else {
                let rev = (num_pages - 1 - p) as i32;
                let base = rev * 100;
                Some(base + ((r as i32) * 130) / ((rows_per_page - 1) as i32))
            };
            desc_i.push(di);

            // ASCENDING Float64 with -0.0-only page (p == 3) and +0.0..1.0 page (p == 4).
            let af = match p {
                0..=2 => Some(-10.0 + (p as f64) * 3.0 + (r as f64) * 0.02),
                3 => Some(-0.0_f64),
                4 => Some(0.0_f64 + (r as f64) * 0.02),
                _ => Some((p as f64) * 2.0 + (r as f64) * 0.05),
            };
            asc_f.push(af);

            // DESCENDING Utf8 with overlapping bounds and an all-null page (p == 2).
            let ds = if p == 2 {
                None
            } else {
                let rev = num_pages - 1 - p;
                let bucket = if r == rows_per_page - 1 { rev + 1 } else { rev };
                Some(format!("p{bucket:02}-{r:03}"))
            };
            desc_s.push(ds);
            payload.push(format!("row-{row_idx:04}"));
        }
    }

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(asc_i)),
            Arc::new(Int32Array::from(desc_i)),
            Arc::new(Float64Array::from(asc_f)),
            Arc::new(StringArray::from(desc_s)),
            Arc::new(StringArray::from(payload)),
        ],
    )
    .unwrap();

    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(rows_per_page)
        .set_max_row_group_row_count(Some(total_rows))
        .build();
    let file = write_par1_rgs(&[batch], props);
    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let meta = ParquetReader::open_metadata(&file, open).unwrap();
    let pi = meta.page_index().expect("page index present");

    assert_eq!(
        pi.column_index(0, 0).unwrap().boundary_order(),
        BoundaryOrder::ASCENDING
    );
    assert_eq!(
        pi.column_index(0, 1).unwrap().boundary_order(),
        BoundaryOrder::DESCENDING
    );
    assert_eq!(
        pi.column_index(0, 2).unwrap().boundary_order(),
        BoundaryOrder::ASCENDING
    );
    assert_eq!(
        pi.column_index(0, 3).unwrap().boundary_order(),
        BoundaryOrder::DESCENDING
    );

    let queries: Vec<(&str, Vec<Filter>)> = vec![
        (
            "asc_i overlap eq false",
            vec![Filter::Pred {
                target: ColumnTarget::Name("asc_i".into()),
                pred: ColumnPred::Eq(ScalarValue::Int32(215)),
                null_allowed: false,
            }],
        ),
        (
            "asc_i overlap eq true",
            vec![Filter::Pred {
                target: ColumnTarget::Name("asc_i".into()),
                pred: ColumnPred::Eq(ScalarValue::Int32(215)),
                null_allowed: true,
            }],
        ),
        (
            "asc_i multi-in",
            vec![Filter::Pred {
                target: ColumnTarget::Name("asc_i".into()),
                pred: ColumnPred::In(Arc::from([ScalarValue::Int32(50), ScalarValue::Int32(710)])),
                null_allowed: false,
            }],
        ),
        (
            "desc_i range false",
            vec![Filter::Pred {
                target: ColumnTarget::Name("desc_i".into()),
                pred: ColumnPred::Range {
                    lower: Some((ScalarValue::Int32(150), false)),
                    upper: Some((ScalarValue::Int32(350), true)),
                },
                null_allowed: false,
            }],
        ),
        (
            "desc_i range true",
            vec![Filter::Pred {
                target: ColumnTarget::Name("desc_i".into()),
                pred: ColumnPred::Range {
                    lower: Some((ScalarValue::Int32(150), false)),
                    upper: Some((ScalarValue::Int32(350), true)),
                },
                null_allowed: true,
            }],
        ),
        (
            "asc_f eq +0.0 retains -0.0 page",
            vec![Filter::Pred {
                target: ColumnTarget::Name("asc_f".into()),
                pred: ColumnPred::Eq(ScalarValue::Float64(0.0)),
                null_allowed: false,
            }],
        ),
        (
            "desc_s starts_with false",
            vec![Filter::Pred {
                target: ColumnTarget::Name("desc_s".into()),
                pred: ColumnPred::StartsWith(Bytes::from_static(b"p03")),
                null_allowed: false,
            }],
        ),
        (
            "desc_s starts_with true",
            vec![Filter::Pred {
                target: ColumnTarget::Name("desc_s".into()),
                pred: ColumnPred::StartsWith(Bytes::from_static(b"p03")),
                null_allowed: true,
            }],
        ),
    ];

    for (label, filters) in &queries {
        let expected = evaluate_file(
            &file,
            &meta,
            &ReferenceQuery {
                filters: filters.clone(),
                ..Default::default()
            },
        )
        .unwrap();

        for policy in [FetchPolicy::RowGroup, FetchPolicy::FilterFirst] {
            let src = RecordingSource::new(file.clone(), IoHints::LOCAL);
            let mut opts = ReadOptions::new()
                .with_fetch_policy(policy)
                .with_prefetch_bytes(0);
            for f in filters {
                opts = opts.with_filter(f.clone());
            }
            let mut dec = FileDecoder::try_new(meta.clone(), opts).unwrap();
            let (got, _) = drive_batches(&mut dec, &src);
            assert_batches_eq_exact(&got, &expected.batches, &format!("{label} ({policy:?})"));
        }
    }

    // Verify pruned middle pages of `asc_i` receive 0 bytes of I/O on a selective IN query.
    let oi_asc = pi.offset_index(0, 0).unwrap();
    assert_eq!(oi_asc.page_locations.len(), num_pages);
    let src = RecordingSource::new(file.clone(), IoHints::LOCAL);
    let mut dec = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_filter(Filter::Pred {
                target: ColumnTarget::Name("asc_i".into()),
                pred: ColumnPred::In(Arc::from([ScalarValue::Int32(50), ScalarValue::Int32(815)])),
                null_allowed: false,
            })
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_prefetch_bytes(0),
    )
    .unwrap();
    let _ = drive_batches(&mut dec, &src);
    // Pages 2..=6 cannot contain 50 (<= 130) or 815 (>= 700), and page 4 is all-null.
    for (offset_idx, loc) in oi_asc.page_locations[2..=6].iter().enumerate() {
        let page_idx = offset_idx + 2;
        let span = loc.offset as u64..(loc.offset as u64 + loc.compressed_page_size as u64);
        assert_eq!(
            src.bytes_overlapping(span),
            0,
            "pruned asc_i page {page_idx} must receive 0 bytes of I/O"
        );
    }
}

#[test]
fn decoupled_struct_leaf_filters_preserve_null_semantics_and_skip_zero_match_siblings() {
    let bbox_fields = Fields::from(vec![
        Field::new("xmin", DataType::Float32, true),
        Field::new("ymin", DataType::Float32, true),
    ]);
    let names_fields = Fields::from(vec![
        Field::new("primary", DataType::Utf8, true),
        Field::new(
            "extra",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
    ]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("bbox", DataType::Struct(bbox_fields.clone()), true),
        Field::new("names", DataType::Struct(names_fields.clone()), true),
    ]));

    let make_rg = |rg_idx: usize, rows: usize| -> RecordBatch {
        let base = (rg_idx * 1000) as i32;
        let ids: ArrayRef = Arc::new(Int32Array::from_iter_values(base..base + rows as i32));

        let bbox_nulls = NullBuffer::from_iter((0..rows).map(|i| i % 7 != 0));
        let xmin: ArrayRef = Arc::new(Float32Array::from_iter((0..rows).map(|i| {
            if i % 7 == 0 || i % 11 == 0 {
                None
            } else {
                Some(((i % 60) as f32) - 20.0)
            }
        })));
        let ymin: ArrayRef = Arc::new(Float32Array::from_iter((0..rows).map(|i| {
            if i % 7 == 0 || i % 13 == 0 {
                None
            } else {
                Some(((i % 40) as f32) - 10.0)
            }
        })));
        let bbox: ArrayRef = Arc::new(StructArray::new(
            bbox_fields.clone(),
            vec![xmin, ymin],
            Some(bbox_nulls),
        ));

        let names_nulls = NullBuffer::from_iter((0..rows).map(|i| i % 9 != 0));
        let primary: ArrayRef = Arc::new(StringArray::from_iter((0..rows).map(|i| {
            if i % 9 == 0 || i % 17 == 0 {
                None
            } else if rg_idx == 1 {
                // Min/max spans "needle-a".."needle-z" so stats cannot prune RG 1,
                // while zero rows actually equal "needle-alpha".
                Some(if i % 2 == 0 { "needle-a" } else { "needle-z" })
            } else if i % 23 == 3 {
                Some("needle-alpha")
            } else if i % 2 == 0 {
                Some("needle-a")
            } else {
                Some("needle-z")
            }
        })));
        let mut extra_b = ListBuilder::new(Int32Builder::new());
        for i in 0..rows {
            if i % 9 == 0 {
                extra_b.append_null();
            } else {
                extra_b.values().append_value(base + i as i32);
                extra_b.values().append_value(base + (i as i32) * 2);
                extra_b.append(true);
            }
        }
        let extra: ArrayRef = Arc::new(extra_b.finish());
        let names: ArrayRef = Arc::new(StructArray::new(
            names_fields.clone(),
            vec![primary, extra],
            Some(names_nulls),
        ));

        RecordBatch::try_new(Arc::clone(&schema), vec![ids, bbox, names]).unwrap()
    };

    let batches = vec![make_rg(0, 128), make_rg(1, 128), make_rg(2, 128)];
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(128))
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .build();
    let file = write_par1_rgs(&batches, props);
    let open = OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true));
    let meta = ParquetReader::open_metadata(&file, open).unwrap();

    // Leaf indices: 0=id, 1=bbox.xmin, 2=bbox.ymin, 3=names.primary, 4=names.extra
    let queries: Vec<(&str, Projection, Vec<Filter>)> = vec![
        (
            "same-leaf range + sibling on unprojected bbox",
            Projection::names(["id"]),
            vec![
                Filter::Pred {
                    target: ColumnTarget::Path(vec!["bbox".into(), "xmin".into()]),
                    pred: ColumnPred::Range {
                        lower: Some((ScalarValue::Float32(-10.0), true)),
                        upper: None,
                    },
                    null_allowed: false,
                },
                Filter::Pred {
                    target: ColumnTarget::Path(vec!["bbox".into(), "xmin".into()]),
                    pred: ColumnPred::Range {
                        lower: None,
                        upper: Some((ScalarValue::Float32(25.0), true)),
                    },
                    null_allowed: false,
                },
                Filter::Pred {
                    target: ColumnTarget::Path(vec!["bbox".into(), "ymin".into()]),
                    pred: ColumnPred::Range {
                        lower: Some((ScalarValue::Float32(5.0), true)),
                        upper: None,
                    },
                    null_allowed: false,
                },
            ],
        ),
        (
            "IS NULL on optional struct leaf includes struct-null and leaf-null",
            Projection::names(["id", "bbox"]),
            vec![Filter::Pred {
                target: ColumnTarget::Path(vec!["bbox".into(), "xmin".into()]),
                pred: ColumnPred::IsNull,
                null_allowed: false,
            }],
        ),
        (
            "IS NOT NULL on optional struct leaf excludes struct-null and leaf-null",
            Projection::names(["id", "bbox"]),
            vec![Filter::Pred {
                target: ColumnTarget::Path(vec!["bbox".into(), "xmin".into()]),
                pred: ColumnPred::IsNotNull,
                null_allowed: false,
            }],
        ),
        (
            "projected struct filtered on primary leaf",
            Projection::names(["id", "names"]),
            vec![Filter::Pred {
                target: ColumnTarget::Path(vec!["names".into(), "primary".into()]),
                pred: ColumnPred::Eq(ScalarValue::Bytes(Bytes::from_static(b"needle-alpha"))),
                null_allowed: false,
            }],
        ),
        (
            "null_allowed=true comparison on optional struct leaf",
            Projection::names(["id", "names"]),
            vec![Filter::Pred {
                target: ColumnTarget::Path(vec!["names".into(), "primary".into()]),
                pred: ColumnPred::Eq(ScalarValue::Bytes(Bytes::from_static(b"needle-alpha"))),
                null_allowed: true,
            }],
        ),
    ];

    for (label, projection, filters) in &queries {
        let expected = evaluate_file(
            &file,
            &meta,
            &ReferenceQuery {
                projection: projection.clone(),
                filters: filters.clone(),
                ..Default::default()
            },
        )
        .unwrap();

        for policy in [FetchPolicy::RowGroup, FetchPolicy::FilterFirst] {
            let src = RecordingSource::new(file.clone(), IoHints::REMOTE);
            let mut opts = ReadOptions::new()
                .with_projection(projection.clone())
                .with_fetch_policy(policy)
                .with_prefetch_bytes(0);
            for f in filters {
                opts = opts.with_filter(f.clone());
            }
            let mut dec = FileDecoder::try_new(meta.clone(), opts).unwrap();
            let (got, _) = drive_batches(&mut dec, &src);
            assert_batches_eq_exact(&got, &expected.batches, &format!("{label} ({policy:?})"));
        }
    }

    // Verify zero-match RG 1 fetches only filter leaf `names.primary` (leaf 3)
    // and skips sibling leaf `names.extra` (leaf 4) completely under FilterFirst.
    let rg1_primary_span = chunk_span(&meta.parquet_metadata().row_groups[1].columns[3]);
    let rg1_extra_span = chunk_span(&meta.parquet_metadata().row_groups[1].columns[4]);
    let src = RecordingSource::new(file.clone(), IoHints::REMOTE);
    let mut dec = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_projection(Projection::names(["id", "names"]))
            .with_filter(Filter::Pred {
                target: ColumnTarget::Path(vec!["names".into(), "primary".into()]),
                pred: ColumnPred::Eq(ScalarValue::Bytes(Bytes::from_static(b"needle-alpha"))),
                null_allowed: false,
            })
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_prefetch_bytes(0),
    )
    .unwrap();
    let (got, skipped) = drive_batches(&mut dec, &src);
    assert_eq!(
        skipped,
        vec![(1, SkipReason::FilteredOut)],
        "RG 1 must be filtered out at runtime after evaluating names.primary"
    );
    assert!(
        src.bytes_overlapping(rg1_primary_span) > 0,
        "filter leaf names.primary in RG 1 must be fetched for evaluation"
    );
    assert_eq!(
        src.bytes_overlapping(rg1_extra_span),
        0,
        "zero-match RG 1 sibling leaf names.extra must receive 0 bytes of I/O"
    );
    let total_rows: usize = got.iter().map(RecordBatch::num_rows).sum();
    assert!(total_rows > 0, "RG 0 and RG 2 must emit matching rows");
}

#[test]
fn join_following_windows_coalesces_sparse_nested_outputs_and_respects_budget() {
    use arrow_array::ListArray;
    use arrow_buffer::OffsetBuffer;

    let rows = 2_000usize;
    let hits: [usize; 10] = [5, 290, 510, 770, 1020, 1280, 1510, 1790, 1950, 1995];

    let k: ArrayRef = Arc::new(Int32Array::from_iter_values((0..rows).map(|i| {
        if hits.contains(&i) {
            42
        } else {
            i as i32 + 100
        }
    })));
    let struct_fields = Fields::from(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("label", DataType::Utf8, true),
    ]);
    let sa: ArrayRef = Arc::new(Int32Array::from_iter(
        (0..rows).map(|i| if i % 13 == 0 { None } else { Some(i as i32) }),
    ));
    let sl: ArrayRef =
        Arc::new(StringArray::from_iter((0..rows).map(|i| {
            Some(format!("struct_payload_row_{i:04}_beyond_inline"))
        })));
    let s_col: ArrayRef = Arc::new(StructArray::new(struct_fields, vec![sa, sl], None));

    let item_field = Arc::new(Field::new("item", DataType::Utf8, true));
    let mut offsets = vec![0i32];
    let mut vals: Vec<Option<String>> = Vec::new();
    for i in 0..rows {
        let count = (i % 4) + 1;
        for j in 0..count {
            vals.push(Some(format!("list_entry_{i:04}_{j}_long_value")));
        }
        offsets.push(vals.len() as i32);
    }
    let l_col: ArrayRef = Arc::new(ListArray::new(
        item_field,
        OffsetBuffer::new(offsets.into()),
        Arc::new(StringArray::from(vals)),
        None,
    ));

    let batch = RecordBatch::try_from_iter([("k", k), ("s", s_col), ("l", l_col)]).unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows))
        .set_data_page_row_count_limit(128)
        .build();
    let file = write_par1_rgs(&[batch], props);
    let open = OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true));
    let meta = ParquetReader::open_metadata(&file, open).unwrap();

    let pred = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::Eq(ScalarValue::Int32(42)),
        null_allowed: false,
    };

    // 1. Both FilterOnly (k not projected) and FilterAndOutput (k projected)
    //    coalesce all 10 sparse hits across the 2000-row RG into a single batch.
    for (label, proj) in [
        ("output_only_nested", Projection::names(["s", "l"])),
        (
            "flat_filter_plus_nested",
            Projection::names(["k", "s", "l"]),
        ),
    ] {
        let expected = evaluate_file(
            &file,
            &meta,
            &ReferenceQuery {
                projection: proj.clone(),
                filters: vec![pred.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        let src = RecordingSource::new(file.clone(), IoHints::LOCAL);
        let mut dec = FileDecoder::try_new(
            meta.clone(),
            ReadOptions::new()
                .with_projection(proj)
                .with_filter(pred.clone())
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(256)
                .with_fetch_policy(FetchPolicy::RowGroup),
        )
        .unwrap();
        let (got, _) = drive_batches(&mut dec, &src);
        assert_batches_eq_exact(&got, &expected.batches, label);
        assert_eq!(
            got.len(),
            1,
            "{label}: sparse multi-window RG should coalesce into 1 batch"
        );
        assert_eq!(got[0].num_rows(), hits.len());
    }

    // 2. Small batch_size caps survivors per batch without losing rows.
    let expected_all = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery {
            projection: Projection::names(["s", "l"]),
            filters: vec![pred.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let src = RecordingSource::new(file.clone(), IoHints::LOCAL);
    let mut dec = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_projection(Projection::names(["s", "l"]))
            .with_filter(pred.clone())
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_batch_size(4)
            .with_fetch_policy(FetchPolicy::RowGroup),
    )
    .unwrap();
    let (got, _) = drive_batches(&mut dec, &src);
    assert_batches_eq_exact(&got, &expected_all.batches, "capped batch_size=4");
    assert!(got.iter().all(|b| b.num_rows() <= 4));

    // 3. OFFSET + LIMIT remains exact when nested outputs are present.
    let expected_slice = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery {
            projection: Projection::names(["s", "l"]),
            filters: vec![pred.clone()],
            offset: 2,
            limit: Some(5),
            ..Default::default()
        },
    )
    .unwrap();
    let src = RecordingSource::new(file, IoHints::LOCAL);
    let mut dec = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_projection(Projection::names(["s", "l"]))
            .with_filter(pred)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_batch_size(256)
            .with_offset(2)
            .with_limit(5)
            .with_fetch_policy(FetchPolicy::RowGroup),
    )
    .unwrap();
    let (got_slice, _) = drive_batches(&mut dec, &src);
    assert_batches_eq_exact(&got_slice, &expected_slice.batches, "offset+limit nested");
}

#[test]
fn shared_page_cache_avoids_duplicate_decompression_for_decoupled_struct_filters() {
    use arrow_array::Float64Array;

    let n = 600usize;
    let names_fields = Fields::from(vec![
        Field::new("primary", DataType::Utf8, true),
        Field::new("lang", DataType::Utf8, true),
    ]);
    let primary: ArrayRef = Arc::new(StringArray::from_iter((0..n).map(|i| {
        if i % 40 == 7 {
            Some(format!("San Francisco District {i:04}"))
        } else {
            Some(format!("Other Place Name Entry {i:04}"))
        }
    })));
    let lang: ArrayRef = Arc::new(StringArray::from_iter(
        (0..n).map(|i| Some(if i % 2 == 0 { "en" } else { "es" })),
    ));
    let names_struct: ArrayRef =
        Arc::new(StructArray::new(names_fields, vec![primary, lang], None));

    let bbox_fields = Fields::from(vec![
        Field::new("xmin", DataType::Float64, false),
        Field::new("xmax", DataType::Float64, false),
    ]);
    let xmin: ArrayRef = Arc::new(Float64Array::from_iter_values((0..n).map(|i| i as f64)));
    let xmax: ArrayRef = Arc::new(Float64Array::from_iter_values(
        (0..n).map(|i| (i as f64) + 1.0),
    ));
    let bbox_struct: ArrayRef = Arc::new(StructArray::new(bbox_fields, vec![xmin, xmax], None));

    let batch = RecordBatch::try_from_iter([("names", names_struct), ("bbox", bbox_struct)])
        .expect("build batch");

    // Dictionary-encoded ZSTD for `names.*` and PLAIN ZSTD for `bbox.*`.
    let props = WriterProperties::builder()
        .set_compression(CompressionCodec::ZSTD.into())
        .set_page_checksum_enabled(true)
        .set_dictionary_enabled(true)
        .set_column_dictionary_enabled(ColumnPath::new(vec!["bbox".into(), "xmin".into()]), false)
        .set_column_dictionary_enabled(ColumnPath::new(vec!["bbox".into(), "xmax".into()]), false)
        .set_max_row_group_row_count(Some(n))
        .build();
    let file = write_par1_rgs(std::slice::from_ref(&batch), props);
    let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();

    // 1. Decoupled dictionary-encoded `names.primary` LIKE filter + projected
    //    `names` struct: shared `primary` dict+data pages must decompress once.
    let like_filter = Filter::Pred {
        target: ColumnTarget::Path(vec!["names".into(), "primary".into()]),
        pred: ColumnPred::Like {
            pattern: Bytes::from_static(b"%San %"),
            escape: Some(b'\\'),
            negated: false,
        },
        null_allowed: false,
    };
    let expected_names = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery {
            projection: Projection::names(["names"]),
            filters: vec![like_filter.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    for policy in [FetchPolicy::RowGroup, FetchPolicy::FilterFirst] {
        let src = RecordingSource::new(file.clone(), IoHints::LOCAL);
        let mut dec = FileDecoder::try_new(
            meta.clone(),
            ReadOptions::new()
                .with_projection(Projection::names(["names"]))
                .with_filter(like_filter.clone())
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(true)
                .with_fetch_policy(policy),
        )
        .unwrap();
        let (got, _) = drive_batches(&mut dec, &src);
        assert_batches_eq_exact(&got, &expected_names.batches, "shared dict struct filter");
        let metrics = dec.metrics();
        // 2 leaves (`primary`, `lang`), each with 1 dict + 1 data page = 4
        // pages max (without SharedPageCache, `primary` would decompress twice
        // -> 6 pages).
        assert!(
            metrics.pages_decompressed <= 4,
            "{policy:?}: expected shared dict+data pages to decompress once (<= 4 total), got {}",
            metrics.pages_decompressed
        );
    }

    // 2. Decoupled PLAIN ZSTD `bbox.xmin` range filter + projected `bbox`
    //    struct: shared `xmin` data page must decompress once (2 total across
    //    `xmin` + `xmax`, not 3).
    let range_filter = Filter::Pred {
        target: ColumnTarget::Path(vec!["bbox".into(), "xmin".into()]),
        pred: ColumnPred::Range {
            lower: Some((ScalarValue::Float64(450.0), true)),
            upper: None,
        },
        null_allowed: false,
    };
    let expected_bbox = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery {
            projection: Projection::names(["bbox"]),
            filters: vec![range_filter.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    for policy in [FetchPolicy::RowGroup, FetchPolicy::FilterFirst] {
        let src = RecordingSource::new(file.clone(), IoHints::LOCAL);
        let mut dec = FileDecoder::try_new(
            meta.clone(),
            ReadOptions::new()
                .with_projection(Projection::names(["bbox"]))
                .with_filter(range_filter.clone())
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(true)
                .with_fetch_policy(policy),
        )
        .unwrap();
        let (got, _) = drive_batches(&mut dec, &src);
        assert_batches_eq_exact(&got, &expected_bbox.batches, "shared plain struct filter");
        let metrics = dec.metrics();
        assert_eq!(
            metrics.pages_decompressed, 2,
            "{policy:?}: expected 1 decompression for shared xmin + 1 for xmax = 2, got {}",
            metrics.pages_decompressed
        );
    }
}

#[test]
fn filter_first_sparse_repeated_batched_mask_survives_multiple_windows() {
    use arrow_buffer::OffsetBuffer;

    let n = 400usize;
    // Clustered ~25% mask (runs of 12 surviving rows separated by 36-row gaps)
    // across many small OffsetIndex pages so `FilterFirst` delivers incremental
    // sparse page windows and `NestedDecoder::read_selected_ir` runs batched
    // `take_selected_mask_repeated` across multiple windows without poisoning
    // `ahead.ended`.
    let key = Int32Array::from_iter_values((0..n).map(|i| i32::from((i % 48) < 12)));
    let mut vals: Vec<Option<String>> = Vec::new();
    let mut offsets = vec![0i32];
    for i in 0..n {
        let len = (i % 4) + 1;
        for j in 0..len {
            vals.push(Some(format!("item-{i:04}-{j}-payload")));
        }
        offsets.push(vals.len() as i32);
    }
    let list_col: ArrayRef = Arc::new(ListArray::new(
        Arc::new(Field::new("item", DataType::Utf8, true)),
        OffsetBuffer::new(offsets.into()),
        Arc::new(StringArray::from(vals)),
        None,
    ));
    let batch = RecordBatch::try_from_iter([("k", Arc::new(key) as ArrayRef), ("l", list_col)])
        .expect("build batch");

    let props = WriterProperties::builder()
        .set_data_page_row_count_limit(24)
        .set_max_row_group_row_count(Some(n))
        .build();
    let file = write_par1_rgs(std::slice::from_ref(&batch), props);
    let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();

    let pred = Filter::Pred {
        target: ColumnTarget::Name("k".into()),
        pred: ColumnPred::Eq(ScalarValue::Int32(1)),
        null_allowed: false,
    };
    let expected = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery {
            projection: Projection::names(["l"]),
            filters: vec![pred.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    let src = RecordingSource::new(file.clone(), IoHints::REMOTE);
    let mut dec = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_projection(Projection::names(["l"]))
            .with_filter(pred)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_batch_size(64)
            .with_fetch_policy(FetchPolicy::FilterFirst),
    )
    .unwrap();
    let (got, _) = drive_batches(&mut dec, &src);
    assert_batches_eq_exact(&got, &expected.batches, "filter_first sparse multi-window");
    let total_rows: usize = got.iter().map(RecordBatch::num_rows).sum();
    assert!(
        total_rows >= 96,
        "expected >= 96 matching rows across windows, got {total_rows}"
    );
}
