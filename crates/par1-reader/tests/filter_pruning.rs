//! End-to-end differential tests for row filters, external `RowSelection`,
//! row-group statistics pruning, `Projection::None` with filter-only columns,
//! `set_row_group_filter_enabled`, and static/dynamic global `OFFSET`/`LIMIT`
//! across `ParquetReader`, `FileDecoder::poll_batch`,
//! `FileDecoder::poll_row_group`, and mixed hand-off.

mod common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::types::Float16Type;
use arrow_array::*;
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Fields};
use bytes::Bytes;
use common::reference_eval::{ReferenceQuery, assert_batches_eq_exact, evaluate_file, schema_of};
use par1_format::metadata::{
    FileMetaData, MetadataOptions, RowGroupMetaData, read_footer, write_footer,
};
use par1_format::schema::{SchemaDescriptor, Type as SchemaType};
use par1_format::statistics::{MinMaxEncoding, StatValue, Statistics};
use par1_format::types::{
    ColumnOrder, ConvertedType, DecimalType, IntType, LogicalType, Repetition, SortOrder,
    Type as PhysicalType,
};
use par1_reader::*;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::{EnabledStatistics, WriterProperties};

type F16 = <Float16Type as ArrowPrimitiveType>::Native;

// ---------------------------------------------------------------------------
// Helpers: counting ReadAt, Parquet writers, footer patcher, and drivers

struct CountingSource {
    bytes: Bytes,
    bytes_read: AtomicU64,
    ranges_read: Mutex<Vec<std::ops::Range<u64>>>,
}

impl CountingSource {
    fn new(bytes: Bytes) -> Self {
        Self {
            bytes,
            bytes_read: AtomicU64::new(0),
            ranges_read: Mutex::new(Vec::new()),
        }
    }

    fn reset_counts(&self) {
        self.bytes_read.store(0, Ordering::SeqCst);
        self.ranges_read.lock().unwrap().clear();
    }

    fn bytes_read(&self) -> u64 {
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
        self.ranges_read.lock().unwrap().push(range.clone());
        Ok(self.bytes.slice(range.start as usize..range.end as usize))
    }
}

fn write_parquet_rgs(batches: &[RecordBatch]) -> Bytes {
    write_parquet_rgs_with_props(
        batches,
        WriterProperties::builder()
            .set_max_row_group_row_count(Some(usize::MAX))
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build(),
    )
}

fn write_parquet_rgs_with_props(batches: &[RecordBatch], props: WriterProperties) -> Bytes {
    assert!(!batches.is_empty());
    let mut out = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut out, batches[0].schema(), Some(props)).unwrap();
    for (idx, b) in batches.iter().enumerate() {
        writer.write(b).unwrap();
        if idx + 1 < batches.len() {
            writer.flush().unwrap();
        }
    }
    writer.close().unwrap();
    Bytes::from(out)
}

/// Rewrites the trailing Parquet footer of `bytes` while preserving all data
/// pages at their original byte offsets.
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

fn answer_io(decoder: &mut FileDecoder, source: &dyn ReadAt) {
    let mut reqs = Vec::new();
    decoder.drain_requests(&mut reqs);
    assert!(!reqs.is_empty(), "NeedIo with no drained requests");
    for req in reqs {
        let data = source.read_at(req.range).unwrap();
        decoder.complete(req.id, data).unwrap();
    }
}

fn run_poll_batch(
    mut decoder: FileDecoder,
    source: &dyn ReadAt,
) -> (Vec<RecordBatch>, Vec<(usize, SkipReason)>, DecodeMetrics) {
    let mut batches = Vec::new();
    let mut skips = Vec::new();
    loop {
        match decoder.poll_batch().unwrap() {
            PollDecode::Ready(batch) => batches.push(batch),
            PollDecode::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            PollDecode::NeedIo => answer_io(&mut decoder, source),
            PollDecode::Finished => break,
        }
    }
    (batches, skips, decoder.metrics())
}

fn run_poll_row_group(
    mut decoder: FileDecoder,
    source: &dyn ReadAt,
) -> (Vec<RecordBatch>, Vec<(usize, SkipReason)>, DecodeMetrics) {
    let mut batches = Vec::new();
    let mut skips = Vec::new();
    loop {
        match decoder.poll_row_group().unwrap() {
            PollDecode::Ready(mut rg) => {
                for batch in rg.by_ref() {
                    batches.push(batch.unwrap());
                }
                decoder.report_row_group(rg.into_report());
            }
            PollDecode::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            PollDecode::NeedIo => answer_io(&mut decoder, source),
            PollDecode::Finished => break,
        }
    }
    (batches, skips, decoder.metrics())
}

/// Runs `query` via `ParquetReader`, `FileDecoder::poll_batch`, and
/// `FileDecoder::poll_row_group` across `batch_sizes` and asserts bit-exact
/// equivalence against `common::reference_eval::evaluate_file`.
fn assert_matches_reference(
    source: &Bytes,
    meta: &ReaderMetadata,
    query: &ReferenceQuery,
    batch_sizes: &[usize],
    label: &str,
) {
    let expected = evaluate_file(source, meta, query).unwrap();
    for &batch_size in batch_sizes {
        let build = || {
            let mut b = FileDecoderBuilder::new(meta.clone())
                .with_projection(query.projection.clone())
                .with_offset(query.offset)
                .with_batch_size(batch_size)
                .with_filters(query.filters.clone());
            if let Some(specs) = &query.row_groups {
                b = b.with_row_group_specs(specs.clone());
            }
            if let Some(limit) = query.limit {
                b = b.with_limit(limit);
            }
            b
        };

        // 1) ParquetReader
        let reader_batches: Vec<RecordBatch> = build()
            .build_reader(source.clone())
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_batches_eq_exact(
            &reader_batches,
            &expected.batches,
            &format!("{label} [ParquetReader bs={batch_size}]"),
        );

        // 2) FileDecoder::poll_batch
        let (pb_batches, _, _) = run_poll_batch(build().build().unwrap(), source);
        assert_batches_eq_exact(
            &pb_batches,
            &expected.batches,
            &format!("{label} [poll_batch bs={batch_size}]"),
        );

        // 3) FileDecoder::poll_row_group
        let (prg_batches, _, _) = run_poll_row_group(build().build().unwrap(), source);
        assert_batches_eq_exact(
            &prg_batches,
            &expected.batches,
            &format!("{label} [poll_row_group bs={batch_size}]"),
        );
    }
}

struct MutableDynamicFilter {
    generation: AtomicU64,
    pred: Mutex<Option<ColumnPredicate>>,
}

impl MutableDynamicFilter {
    fn new(initial: Option<ColumnPredicate>) -> Arc<Self> {
        Arc::new(Self {
            generation: AtomicU64::new(0),
            pred: Mutex::new(initial),
        })
    }

    fn set(&self, pred: Option<ColumnPredicate>) {
        *self.pred.lock().unwrap() = pred;
        self.generation.fetch_add(1, Ordering::SeqCst);
    }
}

impl DynamicColumnFilter for MutableDynamicFilter {
    fn generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    fn current(&self) -> Option<ColumnPredicate> {
        self.pred.lock().unwrap().clone()
    }
}

struct TracingArrayEvaluator {
    tag: &'static str,
    trace: Arc<Mutex<Vec<&'static str>>>,
    null_matches: bool,
    predicate: fn(&dyn Array) -> BooleanArray,
}

impl ArrayEvaluator for TracingArrayEvaluator {
    fn evaluate(&self, values: &dyn Array) -> Result<BooleanArray> {
        self.trace.lock().unwrap().push(self.tag);
        Ok((self.predicate)(values))
    }

    fn null_matches(&self) -> bool {
        self.null_matches
    }
}

fn three_rg_int_file() -> Bytes {
    let schema = schema_of(vec![
        Field::new("id", DataType::Int32, true),
        Field::new("tag", DataType::Utf8, true),
    ]);
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(0), Some(1), Some(2), Some(3)])),
            Arc::new(StringArray::from(vec![
                Some("r0_0"),
                Some("r0_1"),
                Some("r0_2"),
                Some("r0_3"),
            ])),
        ],
    )
    .unwrap();
    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![
                Some(10),
                Some(11),
                Some(12),
                Some(13),
            ])),
            Arc::new(StringArray::from(vec![
                Some("r1_0"),
                Some("r1_1"),
                Some("r1_2"),
                Some("r1_3"),
            ])),
        ],
    )
    .unwrap();
    let rg2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![
                Some(20),
                Some(21),
                Some(22),
                Some(23),
            ])),
            Arc::new(StringArray::from(vec![
                Some("r2_0"),
                Some("r2_1"),
                Some("r2_2"),
                Some("r2_3"),
            ])),
        ],
    )
    .unwrap();
    write_parquet_rgs(&[rg0, rg1, rg2])
}

// ---------------------------------------------------------------------------
// 1. Duplicate/reordered RG plan [1, 1, 2, 1, 0], selections, offset/limit,
//    skip_row_group, tighten_limit, set_row_group_filter_enabled

#[test]
fn duplicate_reordered_plan_selections_offset_limit_and_mutations() {
    let bytes = three_rg_int_file();
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    let specs = vec![
        RowGroupSpec::all(1).with_selection(RowSelection::from_ranges(4, [0..1, 2..3])),
        RowGroupSpec::all(1)
            .with_selection(RowSelection::from_ranges(4, [1..2, 3..4]))
            .with_apply_filters(false),
        RowGroupSpec::all(2).with_selection(RowSelection::from_ranges(4, [0..2, 3..4])),
        RowGroupSpec::all(1).with_selection(RowSelection::all(4)),
        RowGroupSpec::all(0).with_selection(RowSelection::from_ranges(4, std::iter::once(1..3))),
    ];
    let filter = Filter::Column {
        target: ColumnTarget::Name("id".into()),
        predicate: ColumnPredicate::Range {
            lower: Some((ScalarValue::Int32(11), true)),
            upper: Some((ScalarValue::Int32(22), true)),
        },
        null_allowed: false,
    };

    // Full static/dynamic check against reference_eval with OFFSET 1 LIMIT 1 and broader limits.
    for (offset, limit) in [(1, Some(1)), (0, None), (2, Some(3)), (5, Some(10))] {
        let mut q = ReferenceQuery::new()
            .with_row_group_specs(specs.clone())
            .with_filter(filter.clone())
            .with_offset(offset);
        if let Some(l) = limit {
            q = q.with_limit(l);
        }
        assert_matches_reference(
            &bytes,
            &meta,
            &q,
            &[1, 2, 4],
            &format!("dup_plan off={offset} lim={limit:?}"),
        );
    }

    // Dynamic plan mutations mid-read:
    // Start RG 1 (occ 0, selection [0, 2] -> id [10, 12], filter id>=11 -> emits id=12).
    // While RG 1 (occ 0) is active or right after its batch, call:
    // - set_row_group_filter_enabled(0, false) -> upcoming RG 0 disables filter (returns true)
    // - skip_row_group(1) -> upcoming occurrences of RG 1 (occ 1 and occ 3) are CallerSkipped
    // - tighten_limit(3) -> limits remaining rows to 3 (RG 2 emits 2 rows [20, 21], RG 0 emits 1 row [1])
    let mut decoder = FileDecoderBuilder::new(meta.clone())
        .with_row_group_specs(specs.clone())
        .with_filter(filter.clone())
        .with_batch_size(1)
        .build()
        .unwrap();

    // Disable filter on RG 0 before it reaches front.
    assert!(decoder.set_row_group_filter_enabled(0, false));
    // Calling again with same state returns false (no upcoming entry changed).
    assert!(!decoder.set_row_group_filter_enabled(0, false));

    let mut actual_batches = Vec::new();
    let mut skips = Vec::new();
    let mut mutated = false;
    loop {
        match decoder.poll_batch().unwrap() {
            PollDecode::Ready(batch) => {
                actual_batches.push(batch);
                if !mutated {
                    mutated = true;
                    // Skip remaining occurrences of RG 1 (occ 1 and occ 3).
                    assert!(decoder.skip_row_group(1));
                    // Tighten remaining limit to 3 rows after this first row.
                    decoder.tighten_limit(3);
                }
            }
            PollDecode::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            PollDecode::NeedIo => answer_io(&mut decoder, &bytes),
            PollDecode::Finished => break,
        }
    }

    // Expected: RG 1 occ 0 -> [12]; RG 1 occ 1 -> CallerSkipped;
    // RG 2 -> selection [20, 21, 23] & id<=22 -> [20, 21];
    // RG 1 occ 3 -> CallerSkipped;
    // RG 0 -> selection [1, 2] with filter disabled -> [1] (limit 3 reached!).
    let expected_specs = vec![
        specs[0].clone(),
        specs[2].clone(),
        specs[4].clone().with_apply_filters(false),
    ];
    let expected_q = ReferenceQuery::new()
        .with_row_group_specs(expected_specs)
        .with_filter(filter)
        .with_limit(4);
    let expected = evaluate_file(&bytes, &meta, &expected_q).unwrap();
    assert_batches_eq_exact(&actual_batches, &expected.batches, "mid-read mutations");
    assert_eq!(
        skips,
        vec![
            (1, SkipReason::CallerSkipped),
            (1, SkipReason::CallerSkipped),
        ]
    );
}

// ---------------------------------------------------------------------------
// 2. Mid-RG poll_batch -> poll_row_group hand-off (discontinuous & filtered)

#[test]
fn mid_rg_poll_batch_to_poll_row_group_handoff_discontinuous_and_filtered() {
    let bytes = three_rg_int_file();
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    // Case A: Discontinuous selection without filters.
    let specs_a = vec![
        RowGroupSpec::all(0).with_selection(RowSelection::from_ranges(4, [0..1, 2..4])),
        RowGroupSpec::all(2).with_selection(RowSelection::from_ranges(4, std::iter::once(1..3))),
    ];
    let query_a = ReferenceQuery::new().with_row_group_specs(specs_a.clone());
    let expected_a = evaluate_file(&bytes, &meta, &query_a).unwrap();

    let mut dec_a = FileDecoderBuilder::new(meta.clone())
        .with_row_group_specs(specs_a)
        .with_batch_size(1)
        .build()
        .unwrap();
    let mut out_a = Vec::new();
    // Pull 1 batch from RG 0 via poll_batch.
    loop {
        match dec_a.poll_batch().unwrap() {
            PollDecode::Ready(b) => {
                out_a.push(b);
                break;
            }
            PollDecode::NeedIo => answer_io(&mut dec_a, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(!dec_a.is_at_row_group_boundary());
    // Switch to poll_row_group mid-RG and finish reading.
    let (rest_a, _, _) = run_poll_row_group(dec_a, &bytes);
    out_a.extend(rest_a);
    assert_batches_eq_exact(&out_a, &expected_a.batches, "handoff discontinuous");

    // Case B: Active filter + OFFSET + LIMIT + mid-RG poll_batch -> poll_row_group.
    let filter = Filter::Column {
        target: ColumnTarget::Name("id".into()),
        predicate: ColumnPredicate::NotEq(ScalarValue::Int32(1)),
        null_allowed: false,
    };
    let query_b = ReferenceQuery::new()
        .with_filter(filter.clone())
        .with_offset(1)
        .with_limit(5);
    let expected_b = evaluate_file(&bytes, &meta, &query_b).unwrap();

    let mut dec_b = FileDecoderBuilder::new(meta.clone())
        .with_filter(filter)
        .with_offset(1)
        .with_limit(5)
        .with_batch_size(1)
        .build()
        .unwrap();
    let mut out_b = Vec::new();
    loop {
        match dec_b.poll_batch().unwrap() {
            PollDecode::Ready(b) => {
                out_b.push(b);
                break;
            }
            PollDecode::NeedIo => answer_io(&mut dec_b, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    }
    let (rest_b, _, _) = run_poll_row_group(dec_b, &bytes);
    out_b.extend(rest_b);
    assert_batches_eq_exact(
        &out_b,
        &expected_b.batches,
        "handoff filtered with offset+limit",
    );
}

// ---------------------------------------------------------------------------
// 3. RG whose survivors are 100% consumed by OFFSET (0 emitted rows)

#[test]
fn rg_fully_consumed_by_offset_advances_exact_remainder_to_fully_matched_next_rg() {
    let bytes = three_rg_int_file();
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    // Filter `id >= 2`:
    // - RG 0 ([0, 1, 2, 3]): Partial -> 2 survivors [2, 3], 100% consumed by OFFSET 3!
    // - RG 1 ([10, 11, 12, 13]): AllMatched (fully_matched static RG!) -> must see remaining OFFSET 1
    //   (NOT 3, and NOT preempted before RG 0!), emitting [11, 12] under LIMIT 2!
    let filter = Filter::Column {
        target: ColumnTarget::Name("id".into()),
        predicate: ColumnPredicate::Range {
            lower: Some((ScalarValue::Int32(2), true)),
            upper: None,
        },
        null_allowed: false,
    };
    let query = ReferenceQuery::new()
        .with_filter(filter.clone())
        .with_offset(3)
        .with_limit(2);
    assert_matches_reference(&bytes, &meta, &query, &[1, 2, 8], "offset consumes rg0");

    // Verify exact SkipReason::OffsetSkipped on RG 0 and LimitReached on RG 2.
    let dec = FileDecoderBuilder::new(meta.clone())
        .with_filter(filter.clone())
        .with_offset(3)
        .with_limit(2)
        .with_batch_size(2)
        .build()
        .unwrap();
    let (_, skips_pb, _) = run_poll_batch(dec, &bytes);
    assert_eq!(
        skips_pb,
        vec![
            (0, SkipReason::OffsetSkipped),
            (2, SkipReason::LimitReached),
        ]
    );

    let dec2 = FileDecoderBuilder::new(meta)
        .with_filter(filter)
        .with_offset(3)
        .with_limit(2)
        .with_batch_size(2)
        .build()
        .unwrap();
    let (_, skips_prg, _) = run_poll_row_group(dec2, &bytes);
    assert_eq!(
        skips_prg,
        vec![
            (0, SkipReason::OffsetSkipped),
            (2, SkipReason::LimitReached),
        ]
    );
}

// ---------------------------------------------------------------------------
// 4. DynamicColumnFilter None -> x < 10 mid-RG + DynamicFilterPruned

#[test]
fn dynamic_filter_tightens_mid_rg_and_prunes_later_rg() {
    let schema = schema_of(vec![Field::new("x", DataType::Int32, false)]);
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![0, 5, 10, 15, 2, 12, 7, 20]))],
    )
    .unwrap();
    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![50, 60, 70, 80]))],
    )
    .unwrap();
    let bytes = write_parquet_rgs(&[rg0, rg1]);
    let counting = CountingSource::new(bytes.clone());
    let meta = ReaderMetadata::open(&counting, OpenConfig::default()).unwrap();
    counting.reset_counts();

    let dyn_filter = MutableDynamicFilter::new(None);
    let mut decoder = FileDecoderBuilder::new(meta)
        .with_filter(Filter::DynamicColumn {
            target: ColumnTarget::Name("x".into()),
            source: dyn_filter.clone(),
        })
        .with_batch_size(4)
        .build()
        .unwrap();

    // Window 0 (rows 0..4): dynamic filter is None -> emits [0, 5, 10, 15].
    let first = loop {
        match decoder.poll_batch().unwrap() {
            PollDecode::Ready(b) => break b,
            PollDecode::NeedIo => answer_io(&mut decoder, &counting),
            other => panic!("unexpected {other:?}"),
        }
    };
    let bytes_after_rg0 = counting.bytes_read();
    assert_eq!(
        first
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap(),
        &Int32Array::from(vec![0, 5, 10, 15])
    );

    // Mid-RG transition: None -> x < 10.
    dyn_filter.set(Some(ColumnPredicate::Range {
        lower: None,
        upper: Some((ScalarValue::Int32(10), false)),
    }));

    // Remaining window of RG 0 ([2, 12, 7, 20]) filters to [2, 7];
    // RG 1 ([50..80]) is skipped via DynamicFilterPruned with 0 extra I/O!
    let (rest, skips, _) = run_poll_batch(decoder, &counting);
    assert_eq!(counting.bytes_read(), bytes_after_rg0);
    assert_eq!(skips, vec![(1, SkipReason::DynamicFilterPruned)]);
    assert_eq!(rest.len(), 1);
    assert_eq!(
        rest[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap(),
        &Int32Array::from(vec![2, 7])
    );
}

// ---------------------------------------------------------------------------
// 5. FilterOrder::Fixed with Filter::Batch before Filter::Column (trace)

#[test]
fn filter_order_fixed_runs_batch_before_column_eval() {
    let schema = schema_of(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
        ],
    )
    .unwrap();
    let bytes = write_parquet_rgs(&[batch]);
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    // Fixed order: Batch registered FIRST, ColumnEval registered SECOND.
    let trace_fixed = Arc::new(Mutex::new(Vec::new()));
    let tf1 = Arc::clone(&trace_fixed);
    let tf2 = Arc::clone(&trace_fixed);
    let filters_fixed = vec![
        Filter::Batch {
            projection: Projection::names(["a", "b"]),
            evaluator: Arc::new(move |b: &RecordBatch| {
                tf1.lock().unwrap().push("batch");
                let col_a = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                Ok((0..col_a.len())
                    .map(|i| Some(col_a.value(i) >= 2))
                    .collect())
            }),
        },
        Filter::ColumnEval {
            target: ColumnTarget::Name("b".into()),
            evaluator: Arc::new(TracingArrayEvaluator {
                tag: "col_eval",
                trace: tf2,
                null_matches: false,
                predicate: |arr| {
                    let b = arr.as_any().downcast_ref::<Int32Array>().unwrap();
                    (0..b.len()).map(|i| Some(b.value(i) <= 30)).collect()
                },
            }),
        },
    ];

    let dec_fixed = FileDecoderBuilder::new(meta.clone())
        .with_filters(filters_fixed.clone())
        .with_filter_order(FilterOrder::Fixed)
        .build()
        .unwrap();
    let (out_fixed, _, _) = run_poll_batch(dec_fixed, &bytes);
    assert_eq!(*trace_fixed.lock().unwrap(), vec!["batch", "col_eval"]);
    assert_eq!(
        out_fixed.iter().map(RecordBatch::num_rows).sum::<usize>(),
        2
    );

    // Adaptive order runs ColumnEval before Batch.
    let trace_adapt = Arc::new(Mutex::new(Vec::new()));
    let ta1 = Arc::clone(&trace_adapt);
    let ta2 = Arc::clone(&trace_adapt);
    let filters_adapt = vec![
        Filter::Batch {
            projection: Projection::names(["a", "b"]),
            evaluator: Arc::new(move |b: &RecordBatch| {
                ta1.lock().unwrap().push("batch");
                let col_a = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                Ok((0..col_a.len())
                    .map(|i| Some(col_a.value(i) >= 2))
                    .collect())
            }),
        },
        Filter::ColumnEval {
            target: ColumnTarget::Name("b".into()),
            evaluator: Arc::new(TracingArrayEvaluator {
                tag: "col_eval",
                trace: ta2,
                null_matches: false,
                predicate: |arr| {
                    let b = arr.as_any().downcast_ref::<Int32Array>().unwrap();
                    (0..b.len()).map(|i| Some(b.value(i) <= 30)).collect()
                },
            }),
        },
    ];
    let dec_adapt = FileDecoderBuilder::new(meta)
        .with_filters(filters_adapt)
        .with_filter_order(FilterOrder::Adaptive)
        .build()
        .unwrap();
    let _ = run_poll_batch(dec_adapt, &bytes);
    assert_eq!(*trace_adapt.lock().unwrap(), vec!["col_eval", "batch"]);
}

// ---------------------------------------------------------------------------
// 6. UInt8 Eq(-1) + null_allowed=true and IsNull AND Eq(7, null_allowed=true)

#[test]
fn uint8_out_of_domain_null_allowed_and_is_null_conjunction() {
    let schema = schema_of(vec![Field::new("u", DataType::UInt8, true)]);
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(UInt8Array::from(vec![
            Some(0),
            None,
            Some(7),
            Some(255),
            None,
        ]))],
    )
    .unwrap();
    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(UInt8Array::from(vec![Some(1), Some(2), Some(3)]))],
    )
    .unwrap();
    let bytes = write_parquet_rgs(&[rg0, rg1]);
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    // UInt8 Eq(-1) + null_allowed = true -> keeps NULL rows only (RG 1 pruned!).
    let q1 = ReferenceQuery::new().with_filter(Filter::Column {
        target: ColumnTarget::Name("u".into()),
        predicate: ColumnPredicate::Eq(ScalarValue::Int64(-1)),
        null_allowed: true,
    });
    assert_matches_reference(&bytes, &meta, &q1, &[1, 3, 8], "uint8 eq(-1) null_allowed");

    // IsNull AND Eq(7, null_allowed = true) -> keeps NULL rows only.
    let q2 = ReferenceQuery::new().with_filters([
        Filter::Column {
            target: ColumnTarget::Name("u".into()),
            predicate: ColumnPredicate::IsNull,
            null_allowed: false,
        },
        Filter::Column {
            target: ColumnTarget::Name("u".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(7)),
            null_allowed: true,
        },
    ]);
    assert_matches_reference(&bytes, &meta, &q2, &[1, 3, 8], "is_null AND eq(7, true)");
}

// ---------------------------------------------------------------------------
// 7. Float ±0.0 (preserving sign bits) and NaN counterexamples

#[test]
fn float_zero_sign_bits_and_nan_pruning_counterexamples() {
    let schema = schema_of(vec![Field::new("f", DataType::Float32, true)]);

    // RG 0: [5.0, NaN] with TYPE_DEFINED_ORDER, min = max = 5.0, nan_count = None.
    // RG 1: [-0.0, -0.0] with IEEE_754_TOTAL_ORDER (must match Eq(+0.0) and preserve -0.0 bits!).
    // RG 2: [NaN, NULL] (must match IsNotNull for NaN only!).
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Float32Array::from(vec![
            Some(5.0),
            Some(f32::NAN),
        ]))],
    )
    .unwrap();
    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Float32Array::from(vec![Some(-0.0), Some(-0.0)]))],
    )
    .unwrap();
    let rg2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Float32Array::from(vec![Some(f32::NAN), None]))],
    )
    .unwrap();

    let raw_type_defined = write_parquet_rgs(&[rg0.clone(), rg2.clone()]);
    let td_bytes = rewrite_footer(&raw_type_defined, |file_meta, row_groups| {
        file_meta.column_orders = Some(vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)]);
        row_groups[0].columns[0].statistics = Some(
            Statistics::new(Some(StatValue::from(5.0f32)), Some(StatValue::from(5.0f32)))
                .with_null_count(Some(0)),
        );
        row_groups[1].columns[0].statistics = Some(
            Statistics::new(None, None)
                .with_null_count(Some(1))
                .with_nan_count(Some(1)),
        );
    });
    let td_meta = ReaderMetadata::open(&td_bytes, OpenConfig::default()).unwrap();

    // NotEq(5.0) on RG 0 (min == max == 5.0, nan_count == None) MUST return the NaN row!
    assert_matches_reference(
        &td_bytes,
        &td_meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("f".into()),
            predicate: ColumnPredicate::NotEq(ScalarValue::Float32(5.0)),
            null_allowed: false,
        }),
        &[1, 4],
        "float NotEq(5.0) with nan_count=None",
    );

    // [NaN, NULL] + IsNotNull -> keeps NaN rows, excludes NULL!
    assert_matches_reference(
        &td_bytes,
        &td_meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("f".into()),
            predicate: ColumnPredicate::IsNotNull,
            null_allowed: false,
        }),
        &[1, 4],
        "float [NaN, NULL] IsNotNull",
    );

    // IEEE_754_TOTAL_ORDER -0.0-only RG + Eq(+0.0) -> preserves -0.0 sign bits!
    let raw_ieee = write_parquet_rgs(&[rg1]);
    let ieee_bytes = rewrite_footer(&raw_ieee, |file_meta, row_groups| {
        file_meta.column_orders = Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]);
        row_groups[0].columns[0].statistics = Some(
            Statistics::new(
                Some(StatValue::from(-0.0f32)),
                Some(StatValue::from(-0.0f32)),
            )
            .with_null_count(Some(0)),
        );
    });
    let ieee_meta = ReaderMetadata::open(&ieee_bytes, OpenConfig::default()).unwrap();
    assert_matches_reference(
        &ieee_bytes,
        &ieee_meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("f".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Float32(0.0)),
            null_allowed: false,
        }),
        &[1, 4],
        "IEEE_754_TOTAL_ORDER -0.0 == +0.0 sign bits",
    );
}

// ---------------------------------------------------------------------------
// 8. Utf8Mode::Replace on [F0 90 80 80, F1, F2 80 80 80] + x < U+10000

#[test]
fn utf8_replace_mode_does_not_prune_invalid_utf8_order_predicate() {
    let schema = schema_of(vec![Field::new("s", DataType::Binary, false)]);
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(BinaryArray::from_vec(vec![
            &[0xF0, 0x90, 0x80, 0x80],
            &[0xF1],
            &[0xF2, 0x80, 0x80, 0x80],
        ]))],
    )
    .unwrap();
    let bytes = write_parquet_rgs(&[batch]);

    let mut open_cfg = OpenConfig::default();
    open_cfg.schema.binary_as_string = true;
    open_cfg.schema.utf8_mode = Utf8Mode::Replace;
    let meta = ReaderMetadata::open(&bytes, open_cfg).unwrap();

    // `s < U+10000`: invalid byte [F1] replaces to U+FFFD (< U+10000), so it MUST match!
    let q = ReferenceQuery::new().with_filter(Filter::Column {
        target: ColumnTarget::Name("s".into()),
        predicate: ColumnPredicate::Range {
            lower: None,
            upper: Some((
                ScalarValue::Bytes(Bytes::from("\u{10000}".as_bytes().to_vec())),
                false,
            )),
        },
        null_allowed: false,
    });
    assert_matches_reference(&bytes, &meta, &q, &[1, 4], "utf8 replace s < U+10000");
}

// ---------------------------------------------------------------------------
// 9. Legacy PARQUET-686 2B decimal, PARQUET-251 CDH vs 1.5.0, empty decimal,
//    FLOAT16 non-representable, INT32->UInt8 wrapping

#[test]
fn legacy_stats_parquet_686_251_empty_decimal_float16_and_uint8_wrapping() {
    // A) PARQUET-686: true 2-byte FLBA(2) DECIMAL [00 7f (127), 00 80 (128), 01 00 (256)].
    let fsb_schema = schema_of(vec![Field::new("d", DataType::FixedSizeBinary(2), false)]);
    let fsb_batch = RecordBatch::try_new(
        fsb_schema,
        vec![Arc::new(
            FixedSizeBinaryArray::try_from_iter(
                [[0x00u8, 0x7f], [0x00, 0x80], [0x01, 0x00]].into_iter(),
            )
            .unwrap(),
        )],
    )
    .unwrap();
    let dec_raw = write_parquet_rgs(&[fsb_batch]);
    let dec_bytes = rewrite_footer(&dec_raw, |file_meta, row_groups| {
        let leaf = SchemaType::primitive_builder("d", PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_repetition(Repetition::REQUIRED)
            .with_length(2)
            .with_logical_type(Some(LogicalType::Decimal(DecimalType {
                precision: 4,
                scale: 0,
            })))
            .with_converted_type(Some(ConvertedType::DECIMAL))
            .with_precision(4)
            .with_scale(0)
            .build()
            .unwrap();
        let root = SchemaType::group_builder("schema")
            .with_fields(vec![SchemaType::Primitive(Arc::new(leaf))])
            .build()
            .unwrap();
        let sd = Arc::new(SchemaDescriptor::new(root));
        file_meta.schema_descr = sd;
        file_meta.column_orders = None;
        file_meta.key_value_metadata = None;
        file_meta.created_by = Some("parquet-mr version 1.8.0".to_owned());
        // Signed byte-by-byte legacy writer recorded min=[00 80] (128) and max=[01 00] (256),
        // or [00 80]..[00 7f] — either way DeprecatedOnly FLBA decimal must be distrusted.
        row_groups[0].columns[0].statistics = Some(
            Statistics::new(
                Some(StatValue::new(&[0x00, 0x80])),
                Some(StatValue::new(&[0x01, 0x00])),
            )
            .with_null_count(Some(0))
            .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly),
        );
    });
    let dec_meta = ReaderMetadata::open(&dec_bytes, OpenConfig::default()).unwrap();
    assert_matches_reference(
        &dec_bytes,
        &dec_meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("d".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int128(127)),
            null_allowed: false,
        }),
        &[2],
        "PARQUET-686 legacy 2B FLBA decimal == 127",
    );

    // B) PARQUET-251: parquet-mr 1.5.0 (corrupt DeprecatedOnly min==max -> MUST NOT prune)
    //    vs parquet-mr 1.5.0-cdh5.5.0 (trusted DeprecatedOnly min==max -> StatsPruned, 0 bytes read).
    let str_schema = schema_of(vec![Field::new("s", DataType::Utf8, false)]);
    let str_batch = RecordBatch::try_new(
        str_schema,
        vec![Arc::new(StringArray::from(vec!["target", "target"]))],
    )
    .unwrap();
    let str_raw = write_parquet_rgs(&[str_batch]);

    // 1.5.0 with bogus corrupted min==max="bogus" must NOT prune when querying "target".
    let mr150_bytes = rewrite_footer(&str_raw, |file_meta, row_groups| {
        file_meta.column_orders = None;
        file_meta.created_by = Some("parquet-mr version 1.5.0".to_owned());
        row_groups[0].columns[0].statistics = Some(
            Statistics::new(
                Some(StatValue::new(b"bogus")),
                Some(StatValue::new(b"bogus")),
            )
            .with_null_count(Some(0))
            .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly),
        );
    });
    let mr150_meta = ReaderMetadata::open(&mr150_bytes, OpenConfig::default()).unwrap();
    assert_matches_reference(
        &mr150_bytes,
        &mr150_meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("s".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"target"))),
            null_allowed: false,
        }),
        &[4],
        "PARQUET-251 1.5.0 ignores corrupt min==max",
    );

    // 1.5.0-cdh5.5.0 with valid min==max="target" DOES prune "other" with 0 data bytes read!
    let cdh_bytes = rewrite_footer(&str_raw, |file_meta, row_groups| {
        file_meta.column_orders = None;
        file_meta.created_by = Some("parquet-mr version 1.5.0-cdh5.5.0".to_owned());
        row_groups[0].columns[0].statistics = Some(
            Statistics::new(
                Some(StatValue::new(b"target")),
                Some(StatValue::new(b"target")),
            )
            .with_null_count(Some(0))
            .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly),
        );
    });
    let cdh_source = CountingSource::new(cdh_bytes);
    let cdh_meta = ReaderMetadata::open(&cdh_source, OpenConfig::default()).unwrap();
    cdh_source.reset_counts();
    let cdh_dec = FileDecoderBuilder::new(cdh_meta)
        .with_filter(Filter::Column {
            target: ColumnTarget::Name("s".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"other"))),
            null_allowed: false,
        })
        .build()
        .unwrap();
    let (cdh_out, cdh_skips, _) = run_poll_batch(cdh_dec, &cdh_source);
    assert!(cdh_out.is_empty());
    assert_eq!(cdh_skips, vec![(0, SkipReason::StatsPruned)]);
    assert_eq!(cdh_source.bytes_read(), 0);

    // C) Empty BYTE_ARRAY DECIMAL (b"" -> 0).
    let bin_schema = schema_of(vec![Field::new("dec", DataType::Binary, false)]);
    let bin_batch = RecordBatch::try_new(
        bin_schema,
        vec![Arc::new(BinaryArray::from_vec(vec![&[], &[0x05]]))],
    )
    .unwrap();
    let bin_raw = write_parquet_rgs(&[bin_batch]);
    let empty_dec_bytes = rewrite_footer(&bin_raw, |file_meta, row_groups| {
        let leaf = SchemaType::primitive_builder("dec", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(Some(LogicalType::Decimal(DecimalType {
                precision: 10,
                scale: 2,
            })))
            .with_converted_type(Some(ConvertedType::DECIMAL))
            .with_precision(10)
            .with_scale(2)
            .build()
            .unwrap();
        let root = SchemaType::group_builder("schema")
            .with_fields(vec![SchemaType::Primitive(Arc::new(leaf))])
            .build()
            .unwrap();
        let sd = Arc::new(SchemaDescriptor::new(root));
        file_meta.column_orders = Some(FileMetaData::column_orders_for(&sd));
        file_meta.schema_descr = sd;
        file_meta.key_value_metadata = None;
        row_groups[0].columns[0].statistics = Some(
            Statistics::new(Some(StatValue::new(&[])), Some(StatValue::new(&[0x05])))
                .with_null_count(Some(0)),
        );
    });
    let empty_dec_meta = ReaderMetadata::open(&empty_dec_bytes, OpenConfig::default()).unwrap();
    assert_matches_reference(
        &empty_dec_bytes,
        &empty_dec_meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("dec".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int128(0)),
            null_allowed: false,
        }),
        &[2],
        "empty BYTE_ARRAY decimal == 0",
    );

    // D) FLOAT16 non-representable f32 scalar (`1.0001_f32`).
    let f16_schema = schema_of(vec![Field::new("h", DataType::Float16, true)]);
    let f16_batch = RecordBatch::try_new(
        f16_schema,
        vec![Arc::new(Float16Array::from(vec![
            Some(F16::from_f32(1.0)),
            None,
            Some(F16::from_f32(2.0)),
        ]))],
    )
    .unwrap();
    let f16_bytes = write_parquet_rgs(&[f16_batch]);
    let f16_meta = ReaderMetadata::open(&f16_bytes, OpenConfig::default()).unwrap();
    for null_allowed in [false, true] {
        assert_matches_reference(
            &f16_bytes,
            &f16_meta,
            &ReferenceQuery::new().with_filter(Filter::Column {
                target: ColumnTarget::Name("h".into()),
                predicate: ColumnPredicate::Eq(ScalarValue::Float32(1.0001)),
                null_allowed,
            }),
            &[2],
            &format!("FLOAT16 non-representable null_allowed={null_allowed}"),
        );
    }

    // E) INT32 UINT_8 wrapping 256 -> 0_u8: stats have min=1, max=256,
    //    query `u == 0` MUST NOT prune the RG and MUST return the wrapped 0 row!
    let i32_schema = schema_of(vec![Field::new("u", DataType::Int32, false)]);
    let i32_batch = RecordBatch::try_new(
        i32_schema,
        vec![Arc::new(Int32Array::from(vec![1i32, 256]))],
    )
    .unwrap();
    let i32_raw = write_parquet_rgs(&[i32_batch]);
    let u8_wrap_bytes = rewrite_footer(&i32_raw, |file_meta, row_groups| {
        let leaf = SchemaType::primitive_builder("u", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(Some(LogicalType::Integer(IntType {
                bit_width: 8,
                is_signed: false,
            })))
            .with_converted_type(Some(ConvertedType::UINT_8))
            .build()
            .unwrap();
        let root = SchemaType::group_builder("schema")
            .with_fields(vec![SchemaType::Primitive(Arc::new(leaf))])
            .build()
            .unwrap();
        let sd = Arc::new(SchemaDescriptor::new(root));
        file_meta.column_orders = Some(FileMetaData::column_orders_for(&sd));
        file_meta.schema_descr = sd;
        file_meta.key_value_metadata = None;
        row_groups[0].columns[0].statistics = Some(
            Statistics::new(Some(StatValue::from(1u32)), Some(StatValue::from(256u32)))
                .with_null_count(Some(0)),
        );
    });
    let u8_wrap_meta = ReaderMetadata::open(&u8_wrap_bytes, OpenConfig::default()).unwrap();
    assert_matches_reference(
        &u8_wrap_bytes,
        &u8_wrap_meta,
        &ReferenceQuery::new().with_filter(Filter::Column {
            target: ColumnTarget::Name("u".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(0)),
            null_allowed: false,
        }),
        &[2],
        "INT32 UINT_8 wrapping 256 -> 0",
    );
}

// ---------------------------------------------------------------------------
// 10. optional struct s { required int x; } with s = NULL (child slot 0)

#[test]
fn optional_struct_null_ancestor_synthesis_preserves_buffers() {
    let x_field = Arc::new(Field::new("x", DataType::Int32, false));
    let s_fields = Fields::from(vec![Arc::clone(&x_field)]);
    let s_struct = StructArray::try_new(
        s_fields.clone(),
        // Child slot 1 holds 0 even though parent struct slot 1 is NULL!
        vec![Arc::new(Int32Array::from(vec![0, 0, 5]))],
        Some(NullBuffer::from(vec![true, false, true])),
    )
    .unwrap();
    let schema = schema_of(vec![
        Field::new("s", DataType::Struct(s_fields), true),
        Field::new("k", DataType::Int32, false),
    ]);
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(s_struct),
            Arc::new(Int32Array::from(vec![100, 200, 300])),
        ],
    )
    .unwrap();
    let bytes = write_parquet_rgs(&[batch]);
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    // Test both FilterAndOutput (Projection::All) and FilterOnly (Projection::names(["k"]) & None).
    for proj in [Projection::All, Projection::names(["k"]), Projection::None] {
        // s.x == 0: MUST match row 0 ONLY (row 1 has s = NULL -> logically NULL!).
        assert_matches_reference(
            &bytes,
            &meta,
            &ReferenceQuery::new()
                .with_projection(proj.clone())
                .with_filter(Filter::Column {
                    target: ColumnTarget::Path(vec!["s".into(), "x".into()]),
                    predicate: ColumnPredicate::Eq(ScalarValue::Int32(0)),
                    null_allowed: false,
                }),
            &[1, 3],
            &format!("struct s.x == 0 proj={proj:?}"),
        );

        // s.x IS NULL: MUST match row 1 ONLY!
        assert_matches_reference(
            &bytes,
            &meta,
            &ReferenceQuery::new()
                .with_projection(proj.clone())
                .with_filter(Filter::Column {
                    target: ColumnTarget::Path(vec!["s".into(), "x".into()]),
                    predicate: ColumnPredicate::IsNull,
                    null_allowed: false,
                }),
            &[1, 3],
            &format!("struct s.x IS NULL proj={proj:?}"),
        );
    }

    // Verify original parent & child validity buffers remain intact on Projection::All
    // when selecting row 1 via `s.x IS NULL`.
    let reader = FileDecoderBuilder::new(meta)
        .with_filter(Filter::Column {
            target: ColumnTarget::Path(vec!["s".into(), "x".into()]),
            predicate: ColumnPredicate::IsNull,
            null_allowed: false,
        })
        .build_reader(bytes)
        .unwrap();
    let out: Vec<RecordBatch> = reader.map(Result::unwrap).collect();
    assert_eq!(out.len(), 1);
    let s_out = out[0]
        .column(0)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(s_out.len(), 1);
    assert!(s_out.is_null(0));
    // Required child array remains non-nullable (zero child nulls).
    assert_eq!(s_out.column(0).null_count(), 0);
}

// ---------------------------------------------------------------------------
// 11. Projection::None + FilterOnly, Filter::Batch on List/Map, ColumnEval,
//     RG stats skip (0 bytes read), and fully_matched FilterOnly bypass

#[test]
fn projection_none_batch_list_map_column_eval_stats_skip_and_fully_matched_bypass() {
    // A) Projection::None + FilterOnly across 3 RGs with OFFSET + LIMIT.
    let bytes = three_rg_int_file();
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();
    let q_none = ReferenceQuery::new()
        .with_projection(Projection::None)
        .with_filter(Filter::Column {
            target: ColumnTarget::Name("id".into()),
            predicate: ColumnPredicate::Range {
                lower: Some((ScalarValue::Int32(2), true)),
                upper: Some((ScalarValue::Int32(21), true)),
            },
            null_allowed: false,
        })
        .with_offset(1)
        .with_limit(5);
    assert_matches_reference(
        &bytes,
        &meta,
        &q_none,
        &[1, 2, 8],
        "Projection::None + FilterOnly + offset/limit",
    );

    // B) RG stats skip (0 data bytes read) AND fully_matched FilterOnly chunk bypass!
    // RG 0: id in [0..3], RG 1: id in [10..13], RG 2: id in [20..23].
    // Project ONLY `tag` (OutputOnly), filter on `id >= 10 AND id <= 15` (FilterOnly):
    // - RG 0 -> StatsPruned (0 bytes read!)
    // - RG 1 -> AllMatched (fully_matched: ONLY `tag` chunk read, `id` FilterOnly chunk NOT fetched!)
    // - RG 2 -> StatsPruned (0 bytes read!)
    let counting = CountingSource::new(bytes.clone());
    let c_meta = ReaderMetadata::open(&counting, OpenConfig::default()).unwrap();
    counting.reset_counts();
    let tag_leaf = c_meta.leaf_mapping().leaf_for_name("tag").unwrap();
    let rg1_tag_bytes =
        c_meta.parquet_metadata().row_groups[1].columns[tag_leaf].total_compressed_size as u64;

    let dec = FileDecoderBuilder::new(c_meta.clone())
        .with_projection(Projection::names(["tag"]))
        .with_filter(Filter::Column {
            target: ColumnTarget::Name("id".into()),
            predicate: ColumnPredicate::Range {
                lower: Some((ScalarValue::Int32(10), true)),
                upper: Some((ScalarValue::Int32(15), true)),
            },
            null_allowed: false,
        })
        .build()
        .unwrap();
    let (out, skips, metrics) = run_poll_batch(dec, &counting);
    assert_eq!(
        skips,
        vec![(0, SkipReason::StatsPruned), (2, SkipReason::StatsPruned),]
    );
    assert_eq!(metrics.row_groups_pruned, 2);
    assert_eq!(metrics.row_groups_read, 1);
    assert_eq!(counting.bytes_read(), rg1_tag_bytes);
    assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 4);

    // C) Filter::Batch on repeated List & Map + Filter::ColumnEval (null_matches true/false).
    let list_item = Arc::new(Field::new("item", DataType::Int32, true));
    let list_arr = ListArray::try_new(
        Arc::clone(&list_item),
        OffsetBuffer::new(vec![0i32, 2, 2, 4].into()),
        Arc::new(Int32Array::from(vec![1, 2, 10, 20])),
        None,
    )
    .unwrap();

    let mut map_builder = arrow_array::builder::MapBuilder::new(
        None,
        arrow_array::builder::StringBuilder::new(),
        arrow_array::builder::Int32Builder::new(),
    );
    map_builder.keys().append_value("k1");
    map_builder.values().append_value(100);
    map_builder.append(true).unwrap();
    map_builder.append(false).unwrap(); // NULL map row
    map_builder.keys().append_value("k2");
    map_builder.values().append_value(200);
    map_builder.append(true).unwrap();
    let map_arr = map_builder.finish();

    let opt_col = Int32Array::from(vec![Some(5), None, Some(15)]);
    let nested_schema = schema_of(vec![
        Field::new("xs", list_arr.data_type().clone(), false),
        Field::new("mp", map_arr.data_type().clone(), true),
        Field::new("v", DataType::Int32, true),
    ]);
    let nested_batch = RecordBatch::try_new(
        nested_schema,
        vec![Arc::new(list_arr), Arc::new(map_arr), Arc::new(opt_col)],
    )
    .unwrap();
    let nested_bytes = write_parquet_rgs(&[nested_batch]);
    let nested_meta = ReaderMetadata::open(&nested_bytes, OpenConfig::default()).unwrap();

    // Keep rows where list is non-empty OR map is null, AND ColumnEval on `v` (`v >= 5`, null_matches=true).
    let batch_filter = Filter::Batch {
        projection: Projection::names(["xs", "mp"]),
        evaluator: Arc::new(|b: &RecordBatch| {
            let xs = b.column(0).as_any().downcast_ref::<ListArray>().unwrap();
            let mp = b.column(1).as_any().downcast_ref::<MapArray>().unwrap();
            let mut out = Vec::with_capacity(b.num_rows());
            for i in 0..b.num_rows() {
                out.push(Some(!xs.value(i).is_empty() || mp.is_null(i)));
            }
            Ok(BooleanArray::from(out))
        }),
    };
    let trace = Arc::new(Mutex::new(Vec::new()));
    let col_eval_filter = Filter::ColumnEval {
        target: ColumnTarget::Name("v".into()),
        evaluator: Arc::new(TracingArrayEvaluator {
            tag: "v_eval",
            trace,
            null_matches: true,
            predicate: |arr| {
                let a = arr.as_any().downcast_ref::<Int32Array>().unwrap();
                (0..a.len())
                    .map(|i| a.is_valid(i).then(|| a.value(i) >= 10))
                    .collect()
            },
        }),
    };
    let q_nested = ReferenceQuery::new().with_filters([batch_filter, col_eval_filter]);
    assert_matches_reference(
        &nested_bytes,
        &nested_meta,
        &q_nested,
        &[1, 2, 4],
        "Filter::Batch(List/Map) + ColumnEval(null_matches=true)",
    );
}

// ---------------------------------------------------------------------------
// 12. Sparse coalescing across Utf8View, BinaryView, Dictionary, and FilteredOut

#[test]
fn sparse_coalescing_view_dictionary_and_filtered_out_skip_reason() {
    let n = 40;
    let ids: Int32Array = (0..n).collect();
    let views: StringArray = (0..n)
        .map(|i| {
            (i % 7 != 0).then(|| {
                if i % 2 == 0 {
                    format!("short_{i}")
                } else {
                    format!("longer_view_payload_value_{i:04}")
                }
            })
        })
        .collect();
    let bins: BinaryArray = (0..n)
        .map(|i| {
            (i % 5 != 0).then(|| {
                if i % 3 == 0 {
                    vec![i as u8; 4]
                } else {
                    vec![i as u8; 24]
                }
            })
        })
        .collect();
    let dict_vals = StringArray::from(vec!["red", "green", "blue"]);
    let dict_keys: Int32Array = (0..n).map(|i| (i % 9 != 0).then_some(i % 3)).collect();
    let dict = DictionaryArray::try_new(dict_keys, Arc::new(dict_vals)).unwrap();

    let schema = schema_of(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("sv", DataType::Utf8, true),
        Field::new("bv", DataType::Binary, true),
        Field::new("dc", dict.data_type().clone(), true),
    ]);
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(ids),
            Arc::new(views),
            Arc::new(bins),
            Arc::new(dict),
        ],
    )
    .unwrap();
    let bytes = write_parquet_rgs(&[rg0]);

    let mut open_cfg = OpenConfig::default();
    open_cfg.schema.force_view_types = true;
    let meta = ReaderMetadata::open(&bytes, open_cfg).unwrap();

    // Sparse filter (matches ~1/5 of rows via In) forces multiple windows to coalesce
    // into batches of size 3 and 7 across Utf8View, BinaryView, and Dictionary.
    let sparse_filter = Filter::Column {
        target: ColumnTarget::Name("id".into()),
        predicate: ColumnPredicate::In(Arc::from([
            ScalarValue::Int32(1),
            ScalarValue::Int32(6),
            ScalarValue::Int32(11),
            ScalarValue::Int32(16),
            ScalarValue::Int32(21),
            ScalarValue::Int32(26),
            ScalarValue::Int32(31),
            ScalarValue::Int32(36),
        ])),
        null_allowed: false,
    };
    let q_sparse = ReferenceQuery::new()
        .with_filter(sparse_filter)
        .with_offset(1)
        .with_limit(6);
    assert_matches_reference(
        &bytes,
        &meta,
        &q_sparse,
        &[3, 7],
        "sparse view + dictionary coalescing",
    );

    // Filter that survives RG stats (`id in [0..39]`) but matches 0 rows (`id == 100` disabled stats)
    // reports SkipReason::FilteredOut with row_groups_read == 1 and row_groups_pruned == 0.
    let mut no_stats = PruningOptions::ALL;
    no_stats.row_group_stats = false;
    let dec = FileDecoderBuilder::new(meta)
        .with_pruning(no_stats)
        .with_filter(Filter::Column {
            target: ColumnTarget::Name("id".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(999)),
            null_allowed: false,
        })
        .build()
        .unwrap();
    let (out, skips, metrics) = run_poll_batch(dec, &bytes);
    assert!(out.is_empty());
    assert_eq!(skips, vec![(0, SkipReason::FilteredOut)]);
    assert_eq!(metrics.row_groups_read, 1);
    assert_eq!(metrics.row_groups_pruned, 0);
}

// ---------------------------------------------------------------------------
// 13. tighten_limit with buffered ready_batches & discontinuous static row_range

#[test]
fn tighten_limit_trims_dynamic_ready_batches_and_preserves_discontinuous_row_range() {
    // Window size = batch_size = 3:
    // RG 0 has 12 rows:
    //   window 0 (0..3): [10, 0, 0] -> 1 survivor (10)
    //   window 1 (3..6): [20, 30, 40] -> 3 survivors -> coalescing emits 3 ([10, 20, 30])
    //                    and buffers 1 row ([40]) in `ready_batches`!
    //   window 2 (6..9): [50, 60, 70] -> 3 more survivors
    //   window 3 (9..12): [80, 90, 100] -> 3 more survivors
    // Even better: batch_size = 4:
    //   window 0 (0..4): [10, 0, 0, 0] -> 1 survivor
    //   window 1 (4..8): [20, 30, 40, 50] -> 4 survivors -> emits 4 ([10, 20, 30, 40])
    //                    and buffers 1 row ([50])? Make window 0 have 2 survivors and
    //                    window 1 have 4 survivors -> emits 4, buffers 2 ([40, 50])!
    let schema = schema_of(vec![Field::new("x", DataType::Int32, false)]);
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![
            10, 0, 20, 0, // window 0: 2 survivors [10, 20]
            30, 40, 50, 60, // window 1: 4 survivors -> emits 4 [10..40], buffers 2 [50, 60]
            70, 80, 90, 100, // window 2: 4 survivors [70..100]
        ]))],
    )
    .unwrap();
    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![200, 210, 220, 230]))],
    )
    .unwrap();
    let bytes = write_parquet_rgs(&[rg0, rg1]);
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    let filter = Filter::Column {
        target: ColumnTarget::Name("x".into()),
        predicate: ColumnPredicate::Range {
            lower: Some((ScalarValue::Int32(1), true)),
            upper: None,
        },
        null_allowed: false,
    };

    for (tighten_to, expected_extra) in [
        (0usize, vec![]),
        (1, vec![50]),
        (2, vec![50, 60]),
        (4, vec![50, 60, 70, 80]),
    ] {
        let mut dec = FileDecoderBuilder::new(meta.clone())
            .with_filter(filter.clone())
            .with_batch_size(4)
            .build()
            .unwrap();
        let first = loop {
            match dec.poll_batch().unwrap() {
                PollDecode::Ready(b) => break b,
                PollDecode::NeedIo => answer_io(&mut dec, &bytes),
                other => panic!("unexpected {other:?}"),
            }
        };
        assert_eq!(
            first
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap(),
            &Int32Array::from(vec![10, 20, 30, 40])
        );
        // `ready_batches` now holds 2 buffered rows [50, 60].
        dec.tighten_limit(tighten_to);
        let (rest, _, _) = run_poll_batch(dec, &bytes);
        let got: Vec<i32> = rest
            .iter()
            .flat_map(|b| {
                let a = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                (0..a.len()).map(|i| a.value(i)).collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(
            got, expected_extra,
            "tighten_limit({tighten_to}) with 2 buffered ready rows"
        );
    }

    // Discontinuous static selection `[0..2, 7..12]` (12 rows):
    // emit 2 rows (`0..2`), then `tighten_limit(3)` and switch to `poll_row_group()`.
    // `row_range().end` must NOT shrink to `2 + 3 = 5` (remaining rows live at `7..10`).
    let specs =
        vec![RowGroupSpec::all(0).with_selection(RowSelection::from_ranges(12, [0..2, 7..12]))];
    let mut static_dec = FileDecoderBuilder::new(meta)
        .with_row_group_specs(specs)
        .with_batch_size(2)
        .build()
        .unwrap();
    let b0 = loop {
        match static_dec.poll_batch().unwrap() {
            PollDecode::Ready(b) => break b,
            PollDecode::NeedIo => answer_io(&mut static_dec, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    };
    assert_eq!(b0.num_rows(), 2);
    static_dec.tighten_limit(3);
    let PollDecode::Ready(mut rest_rg) = static_dec.poll_row_group().unwrap() else {
        panic!("expected remaining RowGroupDecoder");
    };
    assert!(
        rest_rg.row_range().end >= 10,
        "discontinuous row_range end {:?} must cover remaining rows at 7..10",
        rest_rg.row_range()
    );
    let rest_vals: Vec<i32> = rest_rg
        .by_ref()
        .flat_map(|r| {
            let b = r.unwrap();
            let a = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
            (0..a.len()).map(|i| a.value(i)).collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(rest_vals, vec![60, 70, 80]);
}

// ---------------------------------------------------------------------------
// 11. FilterOrder::Adaptive: differential parity, cold-start, intra-RG and
//     cross-RG reordering, RowGroupReport metrics, and report fault tolerance

#[test]
fn adaptive_filter_order_differential_matches_reference_eval() {
    let schema = schema_of(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("opt_tag", DataType::Utf8, true),
        Field::new("score", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]);
    let make_rg = |rg: i32, n: i32| -> RecordBatch {
        let base = rg * 1000;
        let ids: Int32Array = (0..n).map(|i| base + i).collect();
        let tags: StringArray = (0..n)
            .map(|i| {
                if i % 7 == 0 {
                    None
                } else {
                    Some(format!("t{}", i % 5))
                }
            })
            .collect();
        let scores: Int64Array = (0..n).map(|i| ((i * 13 + rg * 7) % 100) as i64).collect();
        let payloads: StringArray = (0..n)
            .map(|i| Some(format!("rg{rg}-row{i}-{}", "x".repeat((i % 20) as usize))))
            .collect();
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(ids),
                Arc::new(tags),
                Arc::new(scores),
                Arc::new(payloads),
            ],
        )
        .unwrap()
    };

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(400))
        .set_data_page_row_count_limit(80)
        .set_write_batch_size(40)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let bytes =
        write_parquet_rgs_with_props(&[make_rg(0, 400), make_rg(1, 400), make_rg(2, 400)], props);
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    let dyn_source = MutableDynamicFilter::new(Some(ColumnPredicate::Range {
        lower: Some((ScalarValue::Int64(10), true)),
        upper: Some((ScalarValue::Int64(85), true)),
    }));
    let filters = vec![
        // Intentionally put Batch and ColumnEval first so Adaptive reorders them.
        Filter::Batch {
            projection: Projection::names(["id", "score"]),
            evaluator: Arc::new(|b: &RecordBatch| {
                let ids = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                let scores = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
                Ok((0..b.num_rows())
                    .map(|i| Some((ids.value(i) as i64 + scores.value(i)) % 3 != 0))
                    .collect())
            }),
        },
        Filter::ColumnEval {
            target: ColumnTarget::Name("payload".into()),
            evaluator: Arc::new(TracingArrayEvaluator {
                tag: "payload_eval",
                trace: Arc::new(Mutex::new(Vec::new())),
                null_matches: false,
                predicate: |arr| {
                    let s = arr.as_any().downcast_ref::<StringArray>().unwrap();
                    (0..s.len()).map(|i| Some(s.value(i).len() >= 12)).collect()
                },
            }),
        },
        Filter::DynamicColumn {
            target: ColumnTarget::Name("score".into()),
            source: Arc::clone(&dyn_source) as Arc<dyn DynamicColumnFilter>,
        },
        Filter::Column {
            target: ColumnTarget::Name("opt_tag".into()),
            predicate: ColumnPredicate::IsNotNull,
            null_allowed: false,
        },
        Filter::Column {
            target: ColumnTarget::Name("opt_tag".into()),
            predicate: ColumnPredicate::In(Arc::from([
                ScalarValue::Bytes(Bytes::from_static(b"t1")),
                ScalarValue::Bytes(Bytes::from_static(b"t3")),
                ScalarValue::Bytes(Bytes::from_static(b"t4")),
            ])),
            null_allowed: false,
        },
    ];

    let specs = vec![
        RowGroupSpec::all(0).with_selection(RowSelection::from_ranges(400, [0..150, 210..390])),
        RowGroupSpec::all(1)
            .with_selection(RowSelection::from_ranges(400, std::iter::once(50..350))),
        RowGroupSpec::all(2),
    ];

    for (projection, offset, limit, label) in [
        (
            Projection::names(["id", "payload"]),
            0usize,
            None,
            "adaptive_full",
        ),
        (
            Projection::names(["id", "score", "payload"]),
            17usize,
            Some(45),
            "adaptive_offset_limit",
        ),
        (Projection::None, 5usize, Some(30), "adaptive_proj_none"),
    ] {
        let query = ReferenceQuery {
            projection: projection.clone(),
            row_groups: Some(specs.clone()),
            offset,
            limit,
            filters: filters.clone(),
        };
        let expected = evaluate_file(&bytes, &meta, &query).unwrap();

        for &batch_size in &[32usize, 128, 512] {
            for policy in [
                FetchPolicy::RowGroup,
                FetchPolicy::FilterFirst,
                FetchPolicy::Adaptive,
            ] {
                let mut builder = FileDecoderBuilder::new(meta.clone())
                    .with_projection(projection.clone())
                    .with_row_group_specs(specs.clone())
                    .with_offset(offset)
                    .with_batch_size(batch_size)
                    .with_filters(filters.clone())
                    .with_filter_order(FilterOrder::Adaptive)
                    .with_fetch_policy(policy);
                if let Some(lim) = limit {
                    builder = builder.with_limit(lim);
                }
                let (got, _, _) = run_poll_batch(builder.build().unwrap(), &bytes);
                assert_batches_eq_exact(
                    &got,
                    &expected.batches,
                    &format!("{label} [poll_batch policy={policy:?} bs={batch_size}]"),
                );

                // Also verify poll_row_group() with report_row_group() matches bit-for-bit.
                let mut rg_builder = FileDecoderBuilder::new(meta.clone())
                    .with_projection(projection.clone())
                    .with_row_group_specs(specs.clone())
                    .with_offset(offset)
                    .with_batch_size(batch_size)
                    .with_filters(filters.clone())
                    .with_filter_order(FilterOrder::Adaptive)
                    .with_fetch_policy(policy);
                if let Some(lim) = limit {
                    rg_builder = rg_builder.with_limit(lim);
                }
                let (got_rg, _, _) = run_poll_row_group(rg_builder.build().unwrap(), &bytes);
                assert_batches_eq_exact(
                    &got_rg,
                    &expected.batches,
                    &format!("{label} [poll_row_group policy={policy:?} bs={batch_size}]"),
                );
            }
        }
    }
}

#[test]
fn adaptive_cold_start_runs_is_null_and_column_before_batch_while_fixed_preserves_batch_first() {
    let schema = schema_of(vec![
        Field::new("opt_col", DataType::Int32, true),
        Field::new("fixed_col", DataType::Int32, false),
    ]);
    // Every row has `opt_col` = Some(...) except one row with fixed_col = 999,
    // and we disable RG stats pruning so the filters run on the window itself.
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                None,
            ])),
            Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50])),
        ],
    )
    .unwrap();
    let bytes = write_parquet_rgs(&[batch]);
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    // Register Batch FIRST, then IsNull (keeps only row 4 where fixed_col == 50),
    // then fixed-width Eq(999) (drops row 4 -> 0 survivors before Batch!).
    let batch_calls_adaptive = Arc::new(AtomicU64::new(0));
    let bca = Arc::clone(&batch_calls_adaptive);
    let make_filters = |counter: Arc<AtomicU64>| {
        vec![
            Filter::Batch {
                projection: Projection::names(["opt_col", "fixed_col"]),
                evaluator: Arc::new(move |b: &RecordBatch| {
                    counter.fetch_add(1, Ordering::SeqCst);
                    Ok(BooleanArray::from(vec![true; b.num_rows()]))
                }),
            },
            Filter::Column {
                target: ColumnTarget::Name("fixed_col".into()),
                predicate: ColumnPredicate::Eq(ScalarValue::Int32(999)),
                null_allowed: false,
            },
            Filter::Column {
                target: ColumnTarget::Name("opt_col".into()),
                predicate: ColumnPredicate::IsNull,
                null_allowed: false,
            },
        ]
    };

    // Adaptive: IsNull (tier 0) -> fixed_col Eq(999) (tier 2) eliminates all rows,
    // so Batch (tier 5) is short-circuited and NEVER invoked!
    let mut no_stats = PruningOptions::ALL;
    no_stats.row_group_stats = false;
    no_stats.page_index = false;
    let dec_adapt = FileDecoderBuilder::new(meta.clone())
        .with_filters(make_filters(bca))
        .with_filter_order(FilterOrder::Adaptive)
        .with_pruning(no_stats)
        .build()
        .unwrap();
    let (out_adapt, _, _) = run_poll_batch(dec_adapt, &bytes);
    assert!(out_adapt.is_empty());
    assert_eq!(
        batch_calls_adaptive.load(Ordering::SeqCst),
        0,
        "Adaptive cold-start must run IsNull and Column before Batch and short-circuit"
    );

    // Fixed: Batch is registered first, so it MUST run before IsNull and Column!
    let batch_calls_fixed = Arc::new(AtomicU64::new(0));
    let bcf = Arc::clone(&batch_calls_fixed);
    let dec_fixed = FileDecoderBuilder::new(meta)
        .with_filters(make_filters(bcf))
        .with_filter_order(FilterOrder::Fixed)
        .with_pruning(no_stats)
        .build()
        .unwrap();
    let (out_fixed, _, _) = run_poll_batch(dec_fixed, &bytes);
    assert!(out_fixed.is_empty());
    assert_eq!(
        batch_calls_fixed.load(Ordering::SeqCst),
        1,
        "FilterOrder::Fixed must keep caller registration order with Batch first"
    );
}

#[test]
fn adaptive_reorders_within_rg_and_across_rgs_via_report_row_group() {
    let schema = schema_of(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]);
    let make_rg = |n: i32| -> RecordBatch {
        // Make `a` much smaller compressed (all zeros) than `b` (0..n unique values)
        // so cold-start always places the `a` filter before the `b` filter.
        let a: Int32Array = (0..n).map(|_| 0).collect();
        let b: Int32Array = (0..n).collect();
        let payload: StringArray = (0..n).map(|i| Some(format!("p-{i:05}"))).collect();
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(a), Arc::new(b), Arc::new(payload)],
        )
        .unwrap()
    };
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(512))
        .set_data_page_row_count_limit(64)
        .set_write_batch_size(64)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let bytes = write_parquet_rgs_with_props(&[make_rg(512), make_rg(512), make_rg(512)], props);
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    // Two ColumnEval filters on the same tier (tier 4, same column "a" vs "b"):
    // - Filter 0 ("unselective"): passes 100% of rows (0 drops)
    // - Filter 1 ("selective"): keeps only 5% of rows (drops 95%)
    // Cold-start places Filter 0 first because both are tier 4 on identical-size
    // columns (or registration id 0 < id 1).
    let make_eval_filters = |trace: Arc<Mutex<Vec<&'static str>>>| {
        let t0 = Arc::clone(&trace);
        let t1 = Arc::clone(&trace);
        vec![
            Filter::ColumnEval {
                target: ColumnTarget::Name("a".into()),
                evaluator: Arc::new(TracingArrayEvaluator {
                    tag: "unselective",
                    trace: t0,
                    null_matches: false,
                    predicate: |arr| BooleanArray::from(vec![true; arr.len()]),
                }),
            },
            Filter::ColumnEval {
                target: ColumnTarget::Name("b".into()),
                evaluator: Arc::new(TracingArrayEvaluator {
                    tag: "selective",
                    trace: t1,
                    null_matches: false,
                    predicate: |arr| {
                        let b = arr.as_any().downcast_ref::<Int32Array>().unwrap();
                        (0..b.len()).map(|i| Some(b.value(i) % 20 == 0)).collect()
                    },
                }),
            },
        ]
    };

    // 1. Intra-RG dynamic reordering across windows (batch_size = 128 => 4 windows/RG):
    // Window 0 runs ["unselective", "selective"], then Window 1..3 flip to
    // ["selective", "unselective"]!
    let intra_trace = Arc::new(Mutex::new(Vec::new()));
    let mut dec_rg = FileDecoderBuilder::new(meta.clone())
        .with_row_groups([0])
        .with_batch_size(128)
        .with_filters(make_eval_filters(Arc::clone(&intra_trace)))
        .with_filter_order(FilterOrder::Adaptive)
        .build()
        .unwrap();
    let rg0 = loop {
        match dec_rg.poll_row_group().unwrap() {
            PollDecode::Ready(rg) => break rg,
            PollDecode::NeedIo => answer_io(&mut dec_rg, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    };
    let mut rg0 = rg0;
    let rg0_rows: usize = rg0.by_ref().map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(rg0_rows, 26); // 0, 20, 40, ..., 500 -> 26 rows
    let report0 = rg0.into_report();
    assert_eq!(report0.row_group, 0);
    assert_eq!(report0.rows_emitted, 26);
    assert_eq!(report0.filter_metrics.len(), 2);
    // Filter 0 dropped 0 rows; Filter 1 dropped 512 - 26 = 486 rows.
    assert_eq!(report0.filter_metrics[0].rows_dropped(), 0);
    assert_eq!(report0.filter_metrics[1].rows_dropped(), 486);
    assert!(
        report0.filter_metrics[0].rows_in < 512,
        "after flipping selective ahead of unselective, unselective sees fewer than all 512 rows (saw {})",
        report0.filter_metrics[0].rows_in
    );
    let survival = report0
        .pages_survival_ratio
        .expect("filtered RG must report pages_survival_ratio");
    assert!(
        (0.0..=1.0).contains(&survival),
        "pages_survival_ratio must be in [0, 1], got {survival}"
    );
    {
        let log = intra_trace.lock().unwrap();
        // Window 0 cold-start order: unselective then selective.
        assert_eq!(&log[0..2], &["unselective", "selective"]);
        // Window 1+ adapted order: selective runs FIRST!
        assert_eq!(
            log[2], "selective",
            "second window must reorder selective ahead of unselective: {log:?}"
        );
    }

    // 2. Cross-RG propagation via FileDecoder::report_row_group():
    // Run RG 0, feed report_row_group(report0), then verify RG 1 starts its
    // VERY FIRST window with "selective" first!
    let cross_trace = Arc::new(Mutex::new(Vec::new()));
    let mut dec_cross = FileDecoderBuilder::new(meta.clone())
        .with_row_groups([0, 1])
        .with_batch_size(512) // 1 window per RG so RG 0 only runs 1 window!
        .with_filters(make_eval_filters(Arc::clone(&cross_trace)))
        .with_filter_order(FilterOrder::Adaptive)
        .build()
        .unwrap();
    let mut got_reports = Vec::new();
    loop {
        match dec_cross.poll_row_group().unwrap() {
            PollDecode::Ready(mut rg) => {
                for b in rg.by_ref() {
                    let _ = b.unwrap();
                }
                let rep = rg.into_report();
                got_reports.push(rep.clone());
                dec_cross.report_row_group(rep);
            }
            PollDecode::NeedIo => answer_io(&mut dec_cross, &bytes),
            PollDecode::RowGroupSkipped { .. } => {}
            PollDecode::Finished => break,
        }
    }
    assert_eq!(got_reports.len(), 2);
    {
        let log = cross_trace.lock().unwrap();
        assert_eq!(
            *log,
            vec!["unselective", "selective", "selective", "unselective"],
            "RG 0 runs cold-start order; RG 1 starts immediately with learned order from report_row_group"
        );
    }
    // On RG 1, unselective ran SECOND so it only saw the 26 surviving rows!
    assert_eq!(got_reports[1].filter_metrics[1].rows_in, 512);
    assert_eq!(got_reports[1].filter_metrics[1].rows_out, 26);
    assert_eq!(got_reports[1].filter_metrics[0].rows_in, 26);
    assert_eq!(got_reports[1].filter_metrics[0].rows_out, 26);

    // 3. Cross-RG propagation in poll_batch() (no manual report_row_group needed):
    let batch_trace = Arc::new(Mutex::new(Vec::new()));
    let dec_batch = FileDecoderBuilder::new(meta.clone())
        .with_row_groups([0, 1])
        .with_batch_size(512)
        .with_filters(make_eval_filters(Arc::clone(&batch_trace)))
        .with_filter_order(FilterOrder::Adaptive)
        .with_fetch_policy(FetchPolicy::RowGroup)
        .build()
        .unwrap();
    let _ = run_poll_batch(dec_batch, &bytes);
    assert_eq!(
        *batch_trace.lock().unwrap(),
        vec!["unselective", "selective", "selective", "unselective"],
        "poll_batch must propagate filter feedback from RG 0 to RG 1"
    );

    // 4. FilterOrder::Fixed never reorders even across windows or RGs:
    let fixed_trace = Arc::new(Mutex::new(Vec::new()));
    let dec_fixed = FileDecoderBuilder::new(meta)
        .with_row_groups([0, 1])
        .with_batch_size(256)
        .with_filters(make_eval_filters(Arc::clone(&fixed_trace)))
        .with_filter_order(FilterOrder::Fixed)
        .build()
        .unwrap();
    let _ = run_poll_batch(dec_fixed, &bytes);
    let fixed_log = fixed_trace.lock().unwrap();
    assert_eq!(fixed_log.len(), 8);
    for pair in fixed_log.as_chunks::<2>().0 {
        assert_eq!(pair, &["unselective", "selective"]);
    }
}

#[test]
fn dropped_duplicated_and_reordered_reports_never_corrupt_offset_limit_or_adaptive_state() {
    let schema = schema_of(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("k", DataType::Int32, false),
    ]);
    let make_rg = |rg: i32| -> RecordBatch {
        let base = rg * 100;
        let ids: Int32Array = (0..100).map(|i| base + i).collect();
        let ks: Int32Array = (0..100).map(|i| i % 5).collect();
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(ks)]).unwrap()
    };
    let bytes = write_parquet_rgs(&[make_rg(0), make_rg(1), make_rg(2), make_rg(3)]);
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    let filters = vec![
        Filter::Column {
            target: ColumnTarget::Name("k".into()),
            predicate: ColumnPredicate::Range {
                lower: Some((ScalarValue::Int32(0), true)),
                upper: Some((ScalarValue::Int32(10), true)),
            },
            null_allowed: false,
        },
        Filter::Column {
            target: ColumnTarget::Name("k".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(2)),
            null_allowed: false,
        },
    ];
    let query = ReferenceQuery {
        projection: Projection::All,
        row_groups: None,
        offset: 13,
        limit: Some(37),
        filters: filters.clone(),
    };
    let expected = evaluate_file(&bytes, &meta, &query).unwrap();

    let mut dec = FileDecoderBuilder::new(meta)
        .with_offset(13)
        .with_limit(37)
        .with_batch_size(16)
        .with_filters(filters)
        .with_filter_order(FilterOrder::Adaptive)
        .build()
        .unwrap();

    let mut batches = Vec::new();
    let mut deferred_reports = Vec::new();
    let mut rg_seen = 0usize;
    loop {
        match dec.poll_row_group().unwrap() {
            PollDecode::Ready(mut rg) => {
                for b in rg.by_ref() {
                    batches.push(b.unwrap());
                }
                let rep = rg.into_report();
                match rg_seen {
                    0 => {
                        // Drop RG 0's report completely.
                    }
                    1 => {
                        // Duplicate RG 1's report 5 times.
                        for _ in 0..5 {
                            dec.report_row_group(rep.clone());
                        }
                    }
                    _ => {
                        // Hold later reports to deliver out of order.
                        deferred_reports.push(rep);
                    }
                }
                rg_seen += 1;
            }
            PollDecode::RowGroupSkipped { .. } => {}
            PollDecode::NeedIo => answer_io(&mut dec, &bytes),
            PollDecode::Finished => break,
        }
    }
    // Deliver remaining reports in reverse order after completion.
    for rep in deferred_reports.into_iter().rev() {
        dec.report_row_group(rep);
    }

    assert_batches_eq_exact(
        &batches,
        &expected.batches,
        "missing/duplicated/reordered report_row_group must not affect OFFSET/LIMIT",
    );
}

#[test]
fn pages_survival_ratio_ignores_offset_limit_and_resets_on_mid_rg_handoff() {
    let schema = schema_of(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]);
    let make_rg = |n: i32| -> RecordBatch {
        let ids: Int32Array = (0..n).collect();
        let payload: StringArray = (0..n)
            .map(|i| Some(format!("row-{i:05}-payload")))
            .collect();
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(payload)]).unwrap()
    };
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(512))
        .set_data_page_row_count_limit(64)
        .set_write_batch_size(64)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let bytes = write_parquet_rgs_with_props(&[make_rg(512), make_rg(512)], props);
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    // A) 100%-passing ColumnEval filter with OFFSET consuming all of RG 0 and
    // LIMIT stopping RG 1 after 1 page (64 rows of 512): both RGs must report
    // pages_survival_ratio == 1.0 (never 0.0 from OFFSET or 1/8 from LIMIT!).
    let pass_all = Filter::ColumnEval {
        target: ColumnTarget::Name("id".into()),
        evaluator: Arc::new(TracingArrayEvaluator {
            tag: "pass_all",
            trace: Arc::new(Mutex::new(Vec::new())),
            null_matches: false,
            predicate: |arr| BooleanArray::from(vec![true; arr.len()]),
        }),
    };
    let mut dec_off_lim = FileDecoderBuilder::new(meta.clone())
        .with_projection(Projection::names(["payload"]))
        .with_offset(512)
        .with_limit(64)
        .with_batch_size(64)
        .with_filter(pass_all)
        .build()
        .unwrap();
    let mut skipped_rg0 = false;
    let mut rg1_report = None;
    loop {
        match dec_off_lim.poll_row_group().unwrap() {
            PollDecode::RowGroupSkipped {
                row_group: 0,
                reason: SkipReason::OffsetSkipped,
            } => skipped_rg0 = true,
            PollDecode::Ready(mut rg) => {
                let rows: usize = rg.by_ref().map(|b| b.unwrap().num_rows()).sum();
                assert_eq!(rows, 64);
                rg1_report = Some(rg.into_report());
            }
            PollDecode::NeedIo => answer_io(&mut dec_off_lim, &bytes),
            PollDecode::Finished => break,
            other @ PollDecode::RowGroupSkipped { .. } => panic!("unexpected {other:?}"),
        }
    }
    assert!(skipped_rg0);
    let rep1 = rg1_report.expect("RG 1 report");
    assert_eq!(
        rep1.pages_survival_ratio,
        Some(1.0),
        "LIMIT after 1 page of a 100%-passing filter must report 1.0 over evaluated pages"
    );

    // Also verify OFFSET consuming 100% of a handed-out RG (without global
    // resolve-and-skip): use OFFSET = 500 on 1 RG so 12 rows remain and all 8
    // pages are evaluated with 100% filter pass -> ratio must be 1.0.
    let pass_all2 = Filter::ColumnEval {
        target: ColumnTarget::Name("id".into()),
        evaluator: Arc::new(TracingArrayEvaluator {
            tag: "pass_all2",
            trace: Arc::new(Mutex::new(Vec::new())),
            null_matches: false,
            predicate: |arr| BooleanArray::from(vec![true; arr.len()]),
        }),
    };
    let mut dec_off = FileDecoderBuilder::new(meta.clone())
        .with_row_groups([0])
        .with_projection(Projection::names(["payload"]))
        .with_offset(500)
        .with_batch_size(64)
        .with_filter(pass_all2)
        .build()
        .unwrap();
    let rg_off = loop {
        match dec_off.poll_row_group().unwrap() {
            PollDecode::Ready(rg) => break rg,
            PollDecode::NeedIo => answer_io(&mut dec_off, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    };
    let mut rg_off = rg_off;
    let emitted: usize = rg_off.by_ref().map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(emitted, 12);
    let rep_off = rg_off.into_report();
    assert_eq!(
        rep_off.pages_survival_ratio,
        Some(1.0),
        "OFFSET-consumed pages must still count as surviving filter pages"
    );

    // B) Mid-RG hand-off (`poll_batch()` -> `poll_row_group()`):
    // First half (rows 0..256, 4 pages) passes 100%; second half (rows 256..512,
    // 4 pages) passes 0%. After `poll_batch()` consumes the first half and hands
    // off the second half, the handed-out decoder's `into_report()` MUST report
    // `pages_survival_ratio == Some(0.0)` (no leakage from pre-handoff pages!).
    let first_half_only = Filter::ColumnEval {
        target: ColumnTarget::Name("id".into()),
        evaluator: Arc::new(TracingArrayEvaluator {
            tag: "first_half",
            trace: Arc::new(Mutex::new(Vec::new())),
            null_matches: false,
            predicate: |arr| {
                let ids = arr.as_any().downcast_ref::<Int32Array>().unwrap();
                (0..ids.len()).map(|i| Some(ids.value(i) < 256)).collect()
            },
        }),
    };
    let mut dec_handoff = FileDecoderBuilder::new(meta)
        .with_row_groups([0])
        .with_projection(Projection::names(["payload"]))
        .with_batch_size(128)
        .with_fetch_policy(FetchPolicy::RowGroup)
        .with_filter(first_half_only)
        .build()
        .unwrap();
    let mut pre_rows = 0usize;
    while pre_rows < 256 {
        match dec_handoff.poll_batch().unwrap() {
            PollDecode::Ready(b) => pre_rows += b.num_rows(),
            PollDecode::NeedIo => answer_io(&mut dec_handoff, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(pre_rows, 256);
    let mut handed = loop {
        match dec_handoff.poll_row_group().unwrap() {
            PollDecode::Ready(rg) => break rg,
            PollDecode::NeedIo => answer_io(&mut dec_handoff, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    };
    let post_rows: usize = handed.by_ref().map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(post_rows, 0);
    let rep_post = handed.into_report();
    assert_eq!(
        rep_post.pages_survival_ratio,
        Some(0.0),
        "mid-RG hand_off must reset payload page trackers so pre-handoff survivors do not leak"
    );
}

#[test]
fn post_handoff_dynamic_filter_generation_bump_invalidates_stale_adaptive_prior() {
    let schema = schema_of(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let make_rg = |n: i32| -> RecordBatch {
        let a: Int32Array = (0..n).collect();
        let b: Int32Array = (0..n).collect();
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(a), Arc::new(b)]).unwrap()
    };
    let bytes = write_parquet_rgs(&[make_rg(256), make_rg(256)]);
    let meta = ReaderMetadata::open(&bytes, OpenConfig::default()).unwrap();

    struct CountingPassEval(Arc<AtomicU64>);
    impl ArrayEvaluator for CountingPassEval {
        fn evaluate(&self, values: &dyn Array) -> par1_reader::Result<BooleanArray> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(BooleanArray::from(vec![true; values.len()]))
        }
    }

    // Filter 0: ColumnEval on `b` (0 drops on RG 0 -> Bucket 2 in prior_feedback).
    // Filter 1: DynamicColumn on `a` (starts `a >= 0`, 0 drops on RG 0 -> Bucket 2
    // in prior_feedback; bumped to `a == -999` after RG 1 hand-off).
    let dyn_filter = MutableDynamicFilter::new(Some(ColumnPredicate::Range {
        lower: Some((ScalarValue::Int32(0), true)),
        upper: None,
    }));
    let eval_calls = Arc::new(AtomicU64::new(0));
    let filters = vec![
        Filter::ColumnEval {
            target: ColumnTarget::Name("b".into()),
            evaluator: Arc::new(CountingPassEval(Arc::clone(&eval_calls))),
        },
        Filter::DynamicColumn {
            target: ColumnTarget::Name("a".into()),
            source: Arc::clone(&dyn_filter) as Arc<dyn DynamicColumnFilter>,
        },
    ];

    let mut no_stats = PruningOptions::ALL;
    no_stats.row_group_stats = false;
    no_stats.page_index = false;
    let mut dec = FileDecoderBuilder::new(meta)
        .with_batch_size(32)
        .with_filters(filters)
        .with_filter_order(FilterOrder::Adaptive)
        .with_pruning(no_stats)
        .build()
        .unwrap();

    // 1. Poll and complete RG 0; report its metrics back to FileDecoder.
    let mut rg0 = loop {
        match dec.poll_row_group().unwrap() {
            PollDecode::Ready(rg) => break rg,
            PollDecode::NeedIo => answer_io(&mut dec, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    };
    let rg0_rows: usize = rg0.by_ref().map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(rg0_rows, 256);
    assert!(eval_calls.load(Ordering::SeqCst) > 0);
    dec.report_row_group(rg0.into_report());

    // 2. Poll RG 1 (ActiveFilters::new captures prior_feedback + initial
    //    dynamic generation 0 while RG 1 is prepared).
    let mut rg1 = loop {
        match dec.poll_row_group().unwrap() {
            PollDecode::Ready(rg) => break rg,
            PollDecode::NeedIo => answer_io(&mut dec, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    };

    // 3. Tighten DynamicColumnFilter AFTER hand-off and BEFORE RG 1 window 0.
    eval_calls.store(0, Ordering::SeqCst);
    dyn_filter.set(Some(ColumnPredicate::Eq(ScalarValue::Int32(-999))));

    // RG 1 window 0 (32 rows, below MIN_ADAPTIVE_SAMPLES) must detect generation
    // 0 -> 1 before evaluating filters, invalidate the stale Bucket 2 prior for
    // DynamicColumn (promoting it to Bucket 1 ahead of Bucket 2 ColumnEval), run
    // DynamicColumn first, drop every row, and short-circuit ColumnEval so it
    // runs 0 times across all windows of RG 1.
    let rg1_rows: usize = rg1.by_ref().map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(rg1_rows, 0);
    assert_eq!(
        eval_calls.load(Ordering::SeqCst),
        0,
        "post-handoff dynamic generation bump must invalidate stale prior before window 0"
    );
    let rep1 = rg1.into_report();
    assert_eq!(rep1.filter_metrics[1].rows_in, 256);
    assert_eq!(rep1.filter_metrics[1].rows_out, 0);
    assert_eq!(rep1.filter_metrics[0].rows_in, 0);
}
