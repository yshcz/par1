//! End-to-end differential tests for row filters, external `RowSelection`,
//! row-group statistics pruning, `Projection::None` with filter-only columns,
//! `set_row_group_filter_enabled`, and static/dynamic global `OFFSET`/`LIMIT`
//! across `ParquetReader`, `FileDecoder::poll_batch`,
//! `FileDecoder::poll_row_group`, and mixed hand-off.

use crate::common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::types::Float16Type;
use arrow_array::*;
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Fields};
use bytes::Bytes;
use common::reference_eval::{ReferenceQuery, assert_batches_eq_exact, evaluate_file, schema_of};
use par1_arrow::reader::*;
use par1_format::metadata::{
    FileMetaData, MetadataOptions, RowGroupMetaData, decode_footer, encode_footer,
};
use par1_format::schema::{SchemaDescriptor, Type as SchemaType};
use par1_format::statistics::{MinMaxEncoding, StatValue, Statistics};
use par1_format::types::{
    ColumnOrder, ConvertedType, DecimalType, IntType, LogicalType, Repetition, SortOrder,
    Type as PhysicalType,
};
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
    let meta = decode_footer(bytes, &MetadataOptions::new()).unwrap();
    let mut file_meta = meta.file_metadata().clone();
    let mut row_groups = meta.row_groups().to_vec();
    mutate(&mut file_meta, &mut row_groups);
    let mut out = bytes.to_vec();
    encode_footer(&mut out, &file_meta, &row_groups, false).unwrap();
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
    meta: &PreparedMetadata,
    query: &ReferenceQuery,
    batch_sizes: &[usize],
    label: &str,
) {
    let expected = evaluate_file(source, meta, query).unwrap();
    for &batch_size in batch_sizes {
        let options = || {
            let mut opts = ReadOptions::new()
                .with_projection(query.projection.clone())
                .with_offset(query.offset)
                .with_batch_size(batch_size)
                .with_filters(query.filters.clone());
            if let Some(specs) = &query.row_groups {
                opts = opts.with_row_group_specs(specs.clone());
            }
            if let Some(limit) = query.limit {
                opts = opts.with_limit(limit);
            }
            opts
        };

        // 1) ParquetReader
        let reader_batches: Vec<RecordBatch> =
            ParquetReader::from_metadata(source.clone(), meta.clone(), options())
                .unwrap()
                .map(Result::unwrap)
                .collect();
        assert_batches_eq_exact(
            &reader_batches,
            &expected.batches,
            &format!("{label} [ParquetReader bs={batch_size}]"),
        );

        // 2) FileDecoder::poll_batch
        let (pb_batches, _, _) = run_poll_batch(
            FileDecoder::try_new(meta.clone(), options()).unwrap(),
            source,
        );
        assert_batches_eq_exact(
            &pb_batches,
            &expected.batches,
            &format!("{label} [poll_batch bs={batch_size}]"),
        );

        // 3) FileDecoder::poll_row_group
        let (prg_batches, _, _) = run_poll_row_group(
            FileDecoder::try_new(meta.clone(), options()).unwrap(),
            source,
        );
        assert_batches_eq_exact(
            &prg_batches,
            &expected.batches,
            &format!("{label} [poll_row_group bs={batch_size}]"),
        );
    }
}

struct MutableDynamicFilter {
    generation: AtomicU64,
    pred: Mutex<Option<ColumnPred>>,
}

impl MutableDynamicFilter {
    fn new(initial: Option<ColumnPred>) -> Arc<Self> {
        Arc::new(Self {
            generation: AtomicU64::new(0),
            pred: Mutex::new(initial),
        })
    }

    fn set(&self, pred: Option<ColumnPred>) {
        *self.pred.lock().unwrap() = pred;
        self.generation.fetch_add(1, Ordering::SeqCst);
    }
}

impl DynamicFilter for MutableDynamicFilter {
    fn generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    fn current(&self) -> Option<ColumnPred> {
        self.pred.lock().unwrap().clone()
    }
}

struct TracingArrayFilter {
    tag: &'static str,
    trace: Arc<Mutex<Vec<&'static str>>>,
    null_matches: bool,
    predicate: fn(&dyn Array) -> BooleanArray,
}

impl ArrayFilter for TracingArrayFilter {
    fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
        self.trace.lock().unwrap().push(self.tag);
        Ok((self.predicate)(values))
    }

    fn passes_null(&self) -> bool {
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    let specs = vec![
        RowGroupSpec::all(1).with_selection(RowSelection::from_ranges(4, [0..1, 2..3])),
        RowGroupSpec::all(1)
            .with_selection(RowSelection::from_ranges(4, [1..2, 3..4]))
            .with_apply_filters(false),
        RowGroupSpec::all(2).with_selection(RowSelection::from_ranges(4, [0..2, 3..4])),
        RowGroupSpec::all(1).with_selection(RowSelection::all(4)),
        RowGroupSpec::all(0).with_selection(RowSelection::from_ranges(4, std::iter::once(1..3))),
    ];
    let filter = Filter::Pred {
        target: ColumnTarget::Name("id".into()),
        pred: ColumnPred::Range {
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
    let mut decoder = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_row_group_specs(specs.clone())
            .with_filter(filter.clone())
            .with_batch_size(1),
    )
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    // Case A: Discontinuous selection without filters.
    let specs_a = vec![
        RowGroupSpec::all(0).with_selection(RowSelection::from_ranges(4, [0..1, 2..4])),
        RowGroupSpec::all(2).with_selection(RowSelection::from_ranges(4, std::iter::once(1..3))),
    ];
    let query_a = ReferenceQuery::new().with_row_group_specs(specs_a.clone());
    let expected_a = evaluate_file(&bytes, &meta, &query_a).unwrap();

    let mut dec_a = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_row_group_specs(specs_a)
            .with_batch_size(1),
    )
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
    let filter = Filter::Pred {
        target: ColumnTarget::Name("id".into()),
        pred: ColumnPred::NotEq(ScalarValue::Int32(1)),
        null_allowed: false,
    };
    let query_b = ReferenceQuery::new()
        .with_filter(filter.clone())
        .with_offset(1)
        .with_limit(5);
    let expected_b = evaluate_file(&bytes, &meta, &query_b).unwrap();

    let mut dec_b = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_filter(filter)
            .with_offset(1)
            .with_limit(5)
            .with_batch_size(1),
    )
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    // Filter `id >= 2`:
    // - RG 0 ([0, 1, 2, 3]): Partial -> 2 survivors [2, 3], 100% consumed by OFFSET 3!
    // - RG 1 ([10, 11, 12, 13]): AllMatched (fully_matched static RG!) -> must see remaining OFFSET 1
    //   (NOT 3, and NOT preempted before RG 0!), emitting [11, 12] under LIMIT 2!
    let filter = Filter::Pred {
        target: ColumnTarget::Name("id".into()),
        pred: ColumnPred::Range {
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
    let dec = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_filter(filter.clone())
            .with_offset(3)
            .with_limit(2)
            .with_batch_size(2),
    )
    .unwrap();
    let (_, skips_pb, _) = run_poll_batch(dec, &bytes);
    assert_eq!(
        skips_pb,
        vec![
            (0, SkipReason::OffsetSkipped),
            (2, SkipReason::LimitReached),
        ]
    );

    let dec2 = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_filter(filter)
            .with_offset(3)
            .with_limit(2)
            .with_batch_size(2),
    )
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
// 4. DynamicFilter None -> x < 10 mid-RG + DynamicFilterPruned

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
    let meta = ParquetReader::open_metadata(&counting, OpenOptions::default()).unwrap();
    counting.reset_counts();

    let dyn_filter = MutableDynamicFilter::new(None);
    let mut decoder = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_filter(Filter::Dynamic {
                target: ColumnTarget::Name("x".into()),
                source: dyn_filter.clone(),
            })
            .with_batch_size(4),
    )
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
    dyn_filter.set(Some(ColumnPred::Range {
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    // Fixed order: Batch registered FIRST, ColumnEval registered SECOND.
    let trace_fixed = Arc::new(Mutex::new(Vec::new()));
    let tf1 = Arc::clone(&trace_fixed);
    let tf2 = Arc::clone(&trace_fixed);
    let filters_fixed = vec![
        Filter::Batch {
            projection: Projection::names(["a", "b"]),
            filter: Arc::new(move |b: &RecordBatch| {
                tf1.lock().unwrap().push("batch");
                let col_a = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                Ok((0..col_a.len())
                    .map(|i| Some(col_a.value(i) >= 2))
                    .collect())
            }),
        },
        Filter::Column {
            target: ColumnTarget::Name("b".into()),
            filter: Arc::new(TracingArrayFilter {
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

    let dec_fixed = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_filters(filters_fixed.clone())
            .with_filter_order(FilterOrder::Fixed),
    )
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
            filter: Arc::new(move |b: &RecordBatch| {
                ta1.lock().unwrap().push("batch");
                let col_a = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                Ok((0..col_a.len())
                    .map(|i| Some(col_a.value(i) >= 2))
                    .collect())
            }),
        },
        Filter::Column {
            target: ColumnTarget::Name("b".into()),
            filter: Arc::new(TracingArrayFilter {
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
    let dec_adapt = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_filters(filters_adapt)
            .with_filter_order(FilterOrder::Adaptive),
    )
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    // UInt8 Eq(-1) + null_allowed = true -> keeps NULL rows only (RG 1 pruned!).
    let q1 = ReferenceQuery::new().with_filter(Filter::Pred {
        target: ColumnTarget::Name("u".into()),
        pred: ColumnPred::Eq(ScalarValue::Int64(-1)),
        null_allowed: true,
    });
    assert_matches_reference(&bytes, &meta, &q1, &[1, 3, 8], "uint8 eq(-1) null_allowed");

    // IsNull AND Eq(7, null_allowed = true) -> keeps NULL rows only.
    let q2 = ReferenceQuery::new().with_filters([
        Filter::Pred {
            target: ColumnTarget::Name("u".into()),
            pred: ColumnPred::IsNull,
            null_allowed: false,
        },
        Filter::Pred {
            target: ColumnTarget::Name("u".into()),
            pred: ColumnPred::Eq(ScalarValue::Int32(7)),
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
        file_meta.set_column_orders(Some(vec![ColumnOrder::TYPE_DEFINED_ORDER(
            SortOrder::SIGNED,
        )]));
        row_groups[0].column_mut(0).set_statistics(Some(
            Statistics::new(Some(StatValue::from(5.0f32)), Some(StatValue::from(5.0f32)))
                .with_null_count(Some(0)),
        ));
        row_groups[1].column_mut(0).set_statistics(Some(
            Statistics::new(None, None)
                .with_null_count(Some(1))
                .with_nan_count(Some(1)),
        ));
    });
    let td_meta = ParquetReader::open_metadata(&td_bytes, OpenOptions::default()).unwrap();

    // NotEq(5.0) on RG 0 (min == max == 5.0, nan_count == None) MUST return the NaN row!
    assert_matches_reference(
        &td_bytes,
        &td_meta,
        &ReferenceQuery::new().with_filter(Filter::Pred {
            target: ColumnTarget::Name("f".into()),
            pred: ColumnPred::NotEq(ScalarValue::Float32(5.0)),
            null_allowed: false,
        }),
        &[1, 4],
        "float NotEq(5.0) with nan_count=None",
    );

    // [NaN, NULL] + IsNotNull -> keeps NaN rows, excludes NULL!
    assert_matches_reference(
        &td_bytes,
        &td_meta,
        &ReferenceQuery::new().with_filter(Filter::Pred {
            target: ColumnTarget::Name("f".into()),
            pred: ColumnPred::IsNotNull,
            null_allowed: false,
        }),
        &[1, 4],
        "float [NaN, NULL] IsNotNull",
    );

    // IEEE_754_TOTAL_ORDER -0.0-only RG + Eq(+0.0) -> preserves -0.0 sign bits!
    let raw_ieee = write_parquet_rgs(&[rg1]);
    let ieee_bytes = rewrite_footer(&raw_ieee, |file_meta, row_groups| {
        file_meta.set_column_orders(Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]));
        row_groups[0].column_mut(0).set_statistics(Some(
            Statistics::new(
                Some(StatValue::from(-0.0f32)),
                Some(StatValue::from(-0.0f32)),
            )
            .with_null_count(Some(0)),
        ));
    });
    let ieee_meta = ParquetReader::open_metadata(&ieee_bytes, OpenOptions::default()).unwrap();
    assert_matches_reference(
        &ieee_bytes,
        &ieee_meta,
        &ReferenceQuery::new().with_filter(Filter::Pred {
            target: ColumnTarget::Name("f".into()),
            pred: ColumnPred::Eq(ScalarValue::Float32(0.0)),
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

    let open_cfg = OpenOptions::new().with_schema(
        SchemaOptions::new()
            .with_binary_as_string(true)
            .with_utf8_mode(Utf8Mode::Replace),
    );
    let meta = ParquetReader::open_metadata(&bytes, open_cfg).unwrap();

    // `s < U+10000`: invalid byte [F1] replaces to U+FFFD (< U+10000), so it MUST match!
    let q = ReferenceQuery::new().with_filter(Filter::Pred {
        target: ColumnTarget::Name("s".into()),
        pred: ColumnPred::Range {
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
        file_meta.set_schema_descr(sd);
        file_meta.set_column_orders(None);
        file_meta.set_key_value_metadata(None);
        file_meta.set_created_by(Some("parquet-mr version 1.8.0".to_owned()));
        // Signed byte-by-byte legacy writer recorded min=[00 80] (128) and max=[01 00] (256),
        // or [00 80]..[00 7f] — either way DeprecatedOnly FLBA decimal must be distrusted.
        row_groups[0].column_mut(0).set_statistics(Some(
            Statistics::new(
                Some(StatValue::new(&[0x00, 0x80])),
                Some(StatValue::new(&[0x01, 0x00])),
            )
            .with_null_count(Some(0))
            .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly),
        ));
    });
    let dec_meta = ParquetReader::open_metadata(&dec_bytes, OpenOptions::default()).unwrap();
    assert_matches_reference(
        &dec_bytes,
        &dec_meta,
        &ReferenceQuery::new().with_filter(Filter::Pred {
            target: ColumnTarget::Name("d".into()),
            pred: ColumnPred::Eq(ScalarValue::Int128(127)),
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
        file_meta.set_column_orders(None);
        file_meta.set_created_by(Some("parquet-mr version 1.5.0".to_owned()));
        row_groups[0].column_mut(0).set_statistics(Some(
            Statistics::new(
                Some(StatValue::new(b"bogus")),
                Some(StatValue::new(b"bogus")),
            )
            .with_null_count(Some(0))
            .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly),
        ));
    });
    let mr150_meta = ParquetReader::open_metadata(&mr150_bytes, OpenOptions::default()).unwrap();
    assert_matches_reference(
        &mr150_bytes,
        &mr150_meta,
        &ReferenceQuery::new().with_filter(Filter::Pred {
            target: ColumnTarget::Name("s".into()),
            pred: ColumnPred::Eq(ScalarValue::Bytes(Bytes::from_static(b"target"))),
            null_allowed: false,
        }),
        &[4],
        "PARQUET-251 1.5.0 ignores corrupt min==max",
    );

    // 1.5.0-cdh5.5.0 with valid min==max="target" DOES prune "other" with 0 data bytes read!
    let cdh_bytes = rewrite_footer(&str_raw, |file_meta, row_groups| {
        file_meta.set_column_orders(None);
        file_meta.set_created_by(Some("parquet-mr version 1.5.0-cdh5.5.0".to_owned()));
        row_groups[0].column_mut(0).set_statistics(Some(
            Statistics::new(
                Some(StatValue::new(b"target")),
                Some(StatValue::new(b"target")),
            )
            .with_null_count(Some(0))
            .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly),
        ));
    });
    let cdh_source = CountingSource::new(cdh_bytes);
    let cdh_meta = ParquetReader::open_metadata(&cdh_source, OpenOptions::default()).unwrap();
    cdh_source.reset_counts();
    let cdh_dec = FileDecoder::try_new(
        cdh_meta,
        ReadOptions::new().with_filter(Filter::Pred {
            target: ColumnTarget::Name("s".into()),
            pred: ColumnPred::Eq(ScalarValue::Bytes(Bytes::from_static(b"other"))),
            null_allowed: false,
        }),
    )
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
        file_meta.set_column_orders(Some(FileMetaData::column_orders_for(&sd)));
        file_meta.set_schema_descr(sd);
        file_meta.set_key_value_metadata(None);
        row_groups[0].column_mut(0).set_statistics(Some(
            Statistics::new(Some(StatValue::new(&[])), Some(StatValue::new(&[0x05])))
                .with_null_count(Some(0)),
        ));
    });
    let empty_dec_meta =
        ParquetReader::open_metadata(&empty_dec_bytes, OpenOptions::default()).unwrap();
    assert_matches_reference(
        &empty_dec_bytes,
        &empty_dec_meta,
        &ReferenceQuery::new().with_filter(Filter::Pred {
            target: ColumnTarget::Name("dec".into()),
            pred: ColumnPred::Eq(ScalarValue::Int128(0)),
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
    let f16_meta = ParquetReader::open_metadata(&f16_bytes, OpenOptions::default()).unwrap();
    for null_allowed in [false, true] {
        assert_matches_reference(
            &f16_bytes,
            &f16_meta,
            &ReferenceQuery::new().with_filter(Filter::Pred {
                target: ColumnTarget::Name("h".into()),
                pred: ColumnPred::Eq(ScalarValue::Float32(1.0001)),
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
        file_meta.set_column_orders(Some(FileMetaData::column_orders_for(&sd)));
        file_meta.set_schema_descr(sd);
        file_meta.set_key_value_metadata(None);
        row_groups[0].column_mut(0).set_statistics(Some(
            Statistics::new(Some(StatValue::from(1u32)), Some(StatValue::from(256u32)))
                .with_null_count(Some(0)),
        ));
    });
    let u8_wrap_meta =
        ParquetReader::open_metadata(&u8_wrap_bytes, OpenOptions::default()).unwrap();
    assert_matches_reference(
        &u8_wrap_bytes,
        &u8_wrap_meta,
        &ReferenceQuery::new().with_filter(Filter::Pred {
            target: ColumnTarget::Name("u".into()),
            pred: ColumnPred::Eq(ScalarValue::Int32(0)),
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    // Test both FilterAndOutput (Projection::All) and FilterOnly (Projection::names(["k"]) & None).
    for proj in [Projection::All, Projection::names(["k"]), Projection::None] {
        // s.x == 0: MUST match row 0 ONLY (row 1 has s = NULL -> logically NULL!).
        assert_matches_reference(
            &bytes,
            &meta,
            &ReferenceQuery::new()
                .with_projection(proj.clone())
                .with_filter(Filter::Pred {
                    target: ColumnTarget::Path(vec!["s".into(), "x".into()]),
                    pred: ColumnPred::Eq(ScalarValue::Int32(0)),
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
                .with_filter(Filter::Pred {
                    target: ColumnTarget::Path(vec!["s".into(), "x".into()]),
                    pred: ColumnPred::IsNull,
                    null_allowed: false,
                }),
            &[1, 3],
            &format!("struct s.x IS NULL proj={proj:?}"),
        );
    }

    // Verify original parent & child validity buffers remain intact on Projection::All
    // when selecting row 1 via `s.x IS NULL`.
    let reader = ParquetReader::from_metadata(
        bytes,
        meta,
        ReadOptions::new().with_filter(Filter::Pred {
            target: ColumnTarget::Path(vec!["s".into(), "x".into()]),
            pred: ColumnPred::IsNull,
            null_allowed: false,
        }),
    )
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();
    let q_none = ReferenceQuery::new()
        .with_projection(Projection::None)
        .with_filter(Filter::Pred {
            target: ColumnTarget::Name("id".into()),
            pred: ColumnPred::Range {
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
    let c_meta = ParquetReader::open_metadata(&counting, OpenOptions::default()).unwrap();
    counting.reset_counts();
    let tag_leaf = c_meta.leaf_mapping().leaf_for_name("tag").unwrap();
    let rg1_tag_bytes = c_meta.parquet_metadata().row_groups()[1]
        .column(tag_leaf)
        .total_compressed_size() as u64;

    let dec = FileDecoder::try_new(
        c_meta.clone(),
        ReadOptions::new()
            .with_projection(Projection::names(["tag"]))
            .with_filter(Filter::Pred {
                target: ColumnTarget::Name("id".into()),
                pred: ColumnPred::Range {
                    lower: Some((ScalarValue::Int32(10), true)),
                    upper: Some((ScalarValue::Int32(15), true)),
                },
                null_allowed: false,
            }),
    )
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
    let nested_meta = ParquetReader::open_metadata(&nested_bytes, OpenOptions::default()).unwrap();

    // Keep rows where list is non-empty OR map is null, AND ColumnEval on `v` (`v >= 5`, null_matches=true).
    let batch_filter = Filter::Batch {
        projection: Projection::names(["xs", "mp"]),
        filter: Arc::new(|b: &RecordBatch| {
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
    let col_eval_filter = Filter::Column {
        target: ColumnTarget::Name("v".into()),
        filter: Arc::new(TracingArrayFilter {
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

    let open_cfg = OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true));
    let meta = ParquetReader::open_metadata(&bytes, open_cfg).unwrap();

    // Sparse filter (matches ~1/5 of rows via In) forces multiple windows to coalesce
    // into batches of size 3 and 7 across Utf8View, BinaryView, and Dictionary.
    let sparse_filter = Filter::Pred {
        target: ColumnTarget::Name("id".into()),
        pred: ColumnPred::In(Arc::from([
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
    let dec = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_pruning(no_stats)
            .with_filter(Filter::Pred {
                target: ColumnTarget::Name("id".into()),
                pred: ColumnPred::Eq(ScalarValue::Int32(999)),
                null_allowed: false,
            }),
    )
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    let filter = Filter::Pred {
        target: ColumnTarget::Name("x".into()),
        pred: ColumnPred::Range {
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
        let mut dec = FileDecoder::try_new(
            meta.clone(),
            ReadOptions::new()
                .with_filter(filter.clone())
                .with_batch_size(4),
        )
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
    let mut static_dec = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_row_group_specs(specs)
            .with_batch_size(2),
    )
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    let dyn_source = MutableDynamicFilter::new(Some(ColumnPred::Range {
        lower: Some((ScalarValue::Int64(10), true)),
        upper: Some((ScalarValue::Int64(85), true)),
    }));
    let filters = vec![
        // Intentionally put Batch and ColumnEval first so Adaptive reorders them.
        Filter::Batch {
            projection: Projection::names(["id", "score"]),
            filter: Arc::new(|b: &RecordBatch| {
                let ids = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                let scores = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
                Ok((0..b.num_rows())
                    .map(|i| Some((ids.value(i) as i64 + scores.value(i)) % 3 != 0))
                    .collect())
            }),
        },
        Filter::Column {
            target: ColumnTarget::Name("payload".into()),
            filter: Arc::new(TracingArrayFilter {
                tag: "payload_eval",
                trace: Arc::new(Mutex::new(Vec::new())),
                null_matches: false,
                predicate: |arr| {
                    let s = arr.as_any().downcast_ref::<StringArray>().unwrap();
                    (0..s.len()).map(|i| Some(s.value(i).len() >= 12)).collect()
                },
            }),
        },
        Filter::Dynamic {
            target: ColumnTarget::Name("score".into()),
            source: Arc::clone(&dyn_source) as Arc<dyn DynamicFilter>,
        },
        Filter::Pred {
            target: ColumnTarget::Name("opt_tag".into()),
            pred: ColumnPred::IsNotNull,
            null_allowed: false,
        },
        Filter::Pred {
            target: ColumnTarget::Name("opt_tag".into()),
            pred: ColumnPred::In(Arc::from([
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
                let mut options = ReadOptions::new()
                    .with_projection(projection.clone())
                    .with_row_group_specs(specs.clone())
                    .with_offset(offset)
                    .with_batch_size(batch_size)
                    .with_filters(filters.clone())
                    .with_filter_order(FilterOrder::Adaptive)
                    .with_fetch_policy(policy);
                if let Some(lim) = limit {
                    options = options.with_limit(lim);
                }
                let (got, _, _) =
                    run_poll_batch(FileDecoder::try_new(meta.clone(), options).unwrap(), &bytes);
                assert_batches_eq_exact(
                    &got,
                    &expected.batches,
                    &format!("{label} [poll_batch policy={policy:?} bs={batch_size}]"),
                );

                // Also verify poll_row_group() with report_row_group() matches bit-for-bit.
                let mut rg_options = ReadOptions::new()
                    .with_projection(projection.clone())
                    .with_row_group_specs(specs.clone())
                    .with_offset(offset)
                    .with_batch_size(batch_size)
                    .with_filters(filters.clone())
                    .with_filter_order(FilterOrder::Adaptive)
                    .with_fetch_policy(policy);
                if let Some(lim) = limit {
                    rg_options = rg_options.with_limit(lim);
                }
                let (got_rg, _, _) = run_poll_row_group(
                    FileDecoder::try_new(meta.clone(), rg_options).unwrap(),
                    &bytes,
                );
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    // Register Batch FIRST, then IsNull (keeps only row 4 where fixed_col == 50),
    // then fixed-width Eq(999) (drops row 4 -> 0 survivors before Batch!).
    let batch_calls_adaptive = Arc::new(AtomicU64::new(0));
    let bca = Arc::clone(&batch_calls_adaptive);
    let make_filters = |counter: Arc<AtomicU64>| {
        vec![
            Filter::Batch {
                projection: Projection::names(["opt_col", "fixed_col"]),
                filter: Arc::new(move |b: &RecordBatch| {
                    counter.fetch_add(1, Ordering::SeqCst);
                    Ok(BooleanArray::from(vec![true; b.num_rows()]))
                }),
            },
            Filter::Pred {
                target: ColumnTarget::Name("fixed_col".into()),
                pred: ColumnPred::Eq(ScalarValue::Int32(999)),
                null_allowed: false,
            },
            Filter::Pred {
                target: ColumnTarget::Name("opt_col".into()),
                pred: ColumnPred::IsNull,
                null_allowed: false,
            },
        ]
    };

    // Adaptive: IsNull (tier 0) -> fixed_col Eq(999) (tier 2) eliminates all rows,
    // so Batch (tier 5) is short-circuited and NEVER invoked!
    let mut no_stats = PruningOptions::ALL;
    no_stats.row_group_stats = false;
    no_stats.page_index = false;
    let dec_adapt = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_filters(make_filters(bca))
            .with_filter_order(FilterOrder::Adaptive)
            .with_pruning(no_stats),
    )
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
    let dec_fixed = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_filters(make_filters(bcf))
            .with_filter_order(FilterOrder::Fixed)
            .with_pruning(no_stats),
    )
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
        .set_dictionary_enabled(false)
        .set_max_row_group_row_count(Some(512))
        .set_data_page_row_count_limit(64)
        .set_write_batch_size(64)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let bytes = write_parquet_rgs_with_props(&[make_rg(512), make_rg(512), make_rg(512)], props);
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    // Two ColumnEval filters on the same tier (tier 4, same column "a" vs "b"):
    // - Filter 0 ("unselective"): passes 100% of rows (0 drops)
    // - Filter 1 ("selective"): keeps only 5% of rows (drops 95%)
    // Cold-start places Filter 0 first because both are tier 4 on identical-size
    // columns (or registration id 0 < id 1).
    let make_eval_filters = |trace: Arc<Mutex<Vec<&'static str>>>| {
        let t0 = Arc::clone(&trace);
        let t1 = Arc::clone(&trace);
        vec![
            Filter::Column {
                target: ColumnTarget::Name("a".into()),
                filter: Arc::new(TracingArrayFilter {
                    tag: "unselective",
                    trace: t0,
                    null_matches: false,
                    predicate: |arr| BooleanArray::from(vec![true; arr.len()]),
                }),
            },
            Filter::Column {
                target: ColumnTarget::Name("b".into()),
                filter: Arc::new(TracingArrayFilter {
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
    let mut dec_rg = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_row_groups([0])
            .with_batch_size(128)
            .with_filters(make_eval_filters(Arc::clone(&intra_trace)))
            .with_filter_order(FilterOrder::Adaptive),
    )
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
    let mut dec_cross = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_row_groups([0, 1])
            .with_batch_size(512) // 1 window per RG so RG 0 only runs 1 window!
            .with_filters(make_eval_filters(Arc::clone(&cross_trace)))
            .with_filter_order(FilterOrder::Adaptive),
    )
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
    let dec_batch = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_row_groups([0, 1])
            .with_batch_size(512)
            .with_filters(make_eval_filters(Arc::clone(&batch_trace)))
            .with_filter_order(FilterOrder::Adaptive)
            .with_fetch_policy(FetchPolicy::RowGroup),
    )
    .unwrap();
    let _ = run_poll_batch(dec_batch, &bytes);
    assert_eq!(
        *batch_trace.lock().unwrap(),
        vec!["unselective", "selective", "selective", "unselective"],
        "poll_batch must propagate filter feedback from RG 0 to RG 1"
    );

    // 4. FilterOrder::Fixed never reorders even across windows or RGs:
    let fixed_trace = Arc::new(Mutex::new(Vec::new()));
    let dec_fixed = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_row_groups([0, 1])
            .with_batch_size(256)
            .with_filters(make_eval_filters(Arc::clone(&fixed_trace)))
            .with_filter_order(FilterOrder::Fixed),
    )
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    let filters = vec![
        Filter::Pred {
            target: ColumnTarget::Name("k".into()),
            pred: ColumnPred::Range {
                lower: Some((ScalarValue::Int32(0), true)),
                upper: Some((ScalarValue::Int32(10), true)),
            },
            null_allowed: false,
        },
        Filter::Pred {
            target: ColumnTarget::Name("k".into()),
            pred: ColumnPred::Eq(ScalarValue::Int32(2)),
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

    let mut dec = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_offset(13)
            .with_limit(37)
            .with_batch_size(16)
            .with_filters(filters)
            .with_filter_order(FilterOrder::Adaptive),
    )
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    // A) 100%-passing ColumnEval filter with OFFSET consuming all of RG 0 and
    // LIMIT stopping RG 1 after 1 page (64 rows of 512): both RGs must report
    // pages_survival_ratio == 1.0 (never 0.0 from OFFSET or 1/8 from LIMIT!).
    let pass_all = Filter::Column {
        target: ColumnTarget::Name("id".into()),
        filter: Arc::new(TracingArrayFilter {
            tag: "pass_all",
            trace: Arc::new(Mutex::new(Vec::new())),
            null_matches: false,
            predicate: |arr| BooleanArray::from(vec![true; arr.len()]),
        }),
    };
    let mut dec_off_lim = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_projection(Projection::names(["payload"]))
            .with_offset(512)
            .with_limit(64)
            .with_batch_size(64)
            .with_filter(pass_all),
    )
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
    let pass_all2 = Filter::Column {
        target: ColumnTarget::Name("id".into()),
        filter: Arc::new(TracingArrayFilter {
            tag: "pass_all2",
            trace: Arc::new(Mutex::new(Vec::new())),
            null_matches: false,
            predicate: |arr| BooleanArray::from(vec![true; arr.len()]),
        }),
    };
    let mut dec_off = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_row_groups([0])
            .with_projection(Projection::names(["payload"]))
            .with_offset(500)
            .with_batch_size(64)
            .with_filter(pass_all2),
    )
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
    let first_half_only = Filter::Column {
        target: ColumnTarget::Name("id".into()),
        filter: Arc::new(TracingArrayFilter {
            tag: "first_half",
            trace: Arc::new(Mutex::new(Vec::new())),
            null_matches: false,
            predicate: |arr| {
                let ids = arr.as_any().downcast_ref::<Int32Array>().unwrap();
                (0..ids.len()).map(|i| Some(ids.value(i) < 256)).collect()
            },
        }),
    };
    let mut dec_handoff = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_row_groups([0])
            .with_projection(Projection::names(["payload"]))
            .with_batch_size(128)
            .with_fetch_policy(FetchPolicy::RowGroup)
            .with_filter(first_half_only),
    )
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
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    struct CountingPassEval(Arc<AtomicU64>);
    impl ArrayFilter for CountingPassEval {
        fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(BooleanArray::from(vec![true; values.len()]))
        }
    }

    // Filter 0: ColumnEval on `b` (0 drops on RG 0 -> Bucket 2 in prior_feedback).
    // Filter 1: DynamicColumn on `a` (starts `a >= 0`, 0 drops on RG 0 -> Bucket 2
    // in prior_feedback; bumped to `a == -999` after RG 1 hand-off).
    let dyn_filter = MutableDynamicFilter::new(Some(ColumnPred::Range {
        lower: Some((ScalarValue::Int32(0), true)),
        upper: None,
    }));
    let eval_calls = Arc::new(AtomicU64::new(0));
    let filters = vec![
        Filter::Column {
            target: ColumnTarget::Name("b".into()),
            filter: Arc::new(CountingPassEval(Arc::clone(&eval_calls))),
        },
        Filter::Dynamic {
            target: ColumnTarget::Name("a".into()),
            source: Arc::clone(&dyn_filter) as Arc<dyn DynamicFilter>,
        },
    ];

    let mut no_stats = PruningOptions::ALL;
    no_stats.row_group_stats = false;
    no_stats.page_index = false;
    let mut dec = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_batch_size(32)
            .with_filters(filters)
            .with_filter_order(FilterOrder::Adaptive)
            .with_pruning(no_stats),
    )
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

    // 2. Poll RG 1 (FilterChain::new captures prior_feedback + initial
    //    dynamic generation 0 while RG 1 is prepared).
    let mut rg1 = loop {
        match dec.poll_row_group().unwrap() {
            PollDecode::Ready(rg) => break rg,
            PollDecode::NeedIo => answer_io(&mut dec, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    };

    // 3. Tighten DynamicFilter AFTER hand-off and BEFORE RG 1 window 0.
    eval_calls.store(0, Ordering::SeqCst);
    dyn_filter.set(Some(ColumnPred::Eq(ScalarValue::Int32(-999))));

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

// ---------------------------------------------------------------------------
// Dictionary filter pre-evaluation, whole-page skip, and nulls-only tests

fn write_par1_rgs_with_props(
    batches: &[RecordBatch],
    options: par1_arrow::writer::WriteOptions,
) -> Bytes {
    let mut out = Vec::new();
    let mut writer =
        par1_arrow::writer::ParquetWriter::try_new_with(&mut out, batches[0].schema(), options)
            .unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
    }
    writer.finish().unwrap();
    Bytes::from(out)
}

/// Corrupts the last byte of every data page (by 0-based data-page ordinal)
/// matching `corrupt_predicate` inside `col_idx` of row group 0.
fn corrupt_column_data_pages(
    base: &Bytes,
    col_idx: usize,
    mut corrupt_predicate: impl FnMut(usize, &par1_format::page_header::PageHeader) -> bool,
) -> (Bytes, usize) {
    use par1_format::page_header::{PageHeaderOptions, PageKind, decode_page_header};

    let meta = decode_footer(base, &MetadataOptions::new()).unwrap();
    let cc = meta.row_groups()[0].column(col_idx);
    let chunk_start = cc
        .dictionary_page_offset()
        .map_or_else(|| cc.data_page_offset(), |d| d.min(cc.data_page_offset()))
        as usize;
    let chunk_end = chunk_start + cc.total_compressed_size() as usize;

    let mut raw = base.to_vec();
    let mut pos = chunk_start;
    let mut data_ord = 0usize;
    let mut corrupted = 0usize;
    while pos < chunk_end {
        let (hdr, hdr_len) =
            decode_page_header(&raw[pos..chunk_end], &PageHeaderOptions::new()).unwrap();
        let body_start = pos + hdr_len;
        let body_end = body_start + hdr.compressed_size;
        if matches!(hdr.kind, PageKind::DataPage(_) | PageKind::DataPageV2(_)) {
            if corrupt_predicate(data_ord, &hdr) {
                assert!(body_end > body_start);
                raw[body_end - 1] ^= 0xFF;
                corrupted += 1;
            }
            data_ord += 1;
        }
        pos = body_end;
    }
    (Bytes::from(raw), corrupted)
}

fn sv_str(s: &str) -> ScalarValue {
    ScalarValue::Bytes(Bytes::copy_from_slice(s.as_bytes()))
}

#[cfg(feature = "snap")]
#[test]
fn dict_zero_match_skips_whole_pages_without_decompression_or_crc() {
    use par1_arrow::writer::{
        Compression as WCompression, DataPageVersion, StatisticsLevel as WStats,
        WriteOptions as WOpts,
    };

    let n = 1024usize;
    let schema = schema_of(vec![
        Field::new("cat", DataType::Utf8, true),
        Field::new("payload", DataType::Int32, false),
    ]);
    let cats: StringArray = (0..n)
        .map(|i| {
            if i % 7 == 0 {
                None
            } else {
                Some(format!("category-{:02}", i % 8))
            }
        })
        .collect();
    let payload: Int32Array = (0..n as i32).collect();
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(cats), Arc::new(payload)]).unwrap();

    let props = WOpts::new()
        .with_compression(WCompression::SNAPPY)
        .with_dictionary(true)
        .with_page_checksums(true)
        .with_data_page_rows(128)
        .with_data_page_bytes(512)
        .with_statistics(WStats::None)
        .with_max_row_group_rows(Some(n));
    let clean = write_par1_rgs_with_props(&[batch], props);

    // Corrupt ALL data pages of `cat` (leaving its dictionary page intact).
    let (corrupt, num_data_pages) = corrupt_column_data_pages(&clean, 0, |_, _| true);
    assert!(
        num_data_pages >= 4,
        "expected multiple RLE_DICTIONARY data pages, got {num_data_pages}"
    );

    let filter = Filter::Pred {
        target: ColumnTarget::Name("cat".into()),
        pred: ColumnPred::Eq(sv_str("never-present")),
        null_allowed: false,
    };

    // Both FilterOnly (`payload` only) and FilterAndOutput (`All`) skip every
    // RLE_DICTIONARY data page with 0 matches, bypassing decompression & CRC!
    for projection in [Projection::names(["payload"]), Projection::All] {
        let meta = ParquetReader::open_metadata(&corrupt, OpenOptions::default()).unwrap();
        let dec = FileDecoder::try_new(
            meta,
            ReadOptions::new()
                .with_projection(projection.clone())
                .with_batch_size(200)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(true)
                .with_filter(filter.clone()),
        )
        .unwrap();
        let (batches, _, metrics) = run_poll_batch(dec, &corrupt);
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, 0, "projection {projection:?}");
        assert!(
            metrics.pages_skipped >= num_data_pages as u64,
            "projection {projection:?}: expected >= {num_data_pages} skipped pages, got {metrics:?}"
        );
        // Only the dictionary page of `cat` is decompressed (<= 1); skipped data
        // pages and output payload pages are never decompressed.
        assert!(
            metrics.pages_decompressed <= 1,
            "projection {projection:?}: skipped data pages must not decompress: {metrics:?}"
        );
    }

    // Disabling `dictionary_pages` forces row-level decode, hitting ChecksumMismatch.
    let mut no_dict_pruning = PruningOptions::DECODE_ONLY;
    no_dict_pruning.dictionary_pages = false;
    let meta = ParquetReader::open_metadata(&corrupt, OpenOptions::default()).unwrap();
    let err = ParquetReader::from_metadata(
        corrupt,
        meta,
        ReadOptions::new()
            .with_projection(Projection::names(["payload"]))
            .with_pruning(no_dict_pruning)
            .with_verify_checksums(true)
            .with_filter(filter),
    )
    .unwrap()
    .collect::<Result<Vec<_>>>()
    .unwrap_err();
    assert!(
        matches!(
            err.kind(),
            par1_arrow::reader::ParquetErrorKind::ChecksumMismatch { .. }
        ),
        "expected ChecksumMismatch when dictionary_pages=false, got {err:?}"
    );

    // Data Page V2 optional column with num_nulls == 0 still skips whole pages
    // even when `null_allowed == true` (because header proves zero nulls exist).
    let v2_cats: StringArray = (0..n)
        .map(|i| Some(format!("v2-cat-{:02}", i % 6)))
        .collect();
    let v2_payload: Int32Array = (0..n as i32).collect();
    let v2_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(v2_cats), Arc::new(v2_payload)],
    )
    .unwrap();
    let v2_props = WOpts::new()
        .with_data_page_version(DataPageVersion::V2)
        .with_compression(WCompression::SNAPPY)
        .with_dictionary(true)
        .with_page_checksums(true)
        .with_data_page_rows(128)
        .with_data_page_bytes(512)
        .with_statistics(WStats::None)
        .with_max_row_group_rows(Some(n));
    let v2_clean = write_par1_rgs_with_props(&[v2_batch], v2_props);
    let (v2_corrupt, v2_pages) = corrupt_column_data_pages(&v2_clean, 0, |_, _| true);
    assert!(v2_pages >= 4);
    let v2_meta = ParquetReader::open_metadata(&v2_corrupt, OpenOptions::default()).unwrap();
    let v2_dec = FileDecoder::try_new(
        v2_meta,
        ReadOptions::new()
            .with_projection(Projection::names(["payload"]))
            .with_batch_size(200)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_verify_checksums(true)
            .with_filter(Filter::Pred {
                target: ColumnTarget::Name("cat".into()),
                pred: ColumnPred::Eq(sv_str("absent")),
                null_allowed: true,
            }),
    )
    .unwrap();
    let (v2_batches, _, v2_metrics) = run_poll_batch(v2_dec, &v2_corrupt);
    assert_eq!(
        v2_batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        0
    );
    assert!(v2_metrics.pages_skipped >= v2_pages as u64);
    assert!(v2_metrics.pages_decompressed <= 1);
}

#[test]
fn dict_single_multi_float_sign_bits_utf8_replace_and_array_evaluator() {
    use par1_format::schema::{GroupType, PrimitiveType};
    use parquet::basic::Compression;

    // 1. Int32 (RLE + bitpacked runs), Float64 (-0.0, +0.0, NaN, NULL), Utf8.
    let n = 1024usize;
    let schema = schema_of(vec![
        Field::new("k_rle", DataType::Int32, true),
        Field::new("k_bp", DataType::Int32, false),
        Field::new("f", DataType::Float64, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("payload", DataType::Int32, false),
    ]);
    // Long runs for RLE + alternating values for bit-packed runs.
    let k_rle: Int32Array = (0..n)
        .map(|i| {
            if i % 53 == 0 {
                None
            } else if i < 512 {
                Some((i / 64) as i32)
            } else {
                Some((i % 9) as i32)
            }
        })
        .collect();
    let k_bp: Int32Array = (0..n).map(|i| ((i * 7 + 3) % 13) as i32).collect();
    let f_vals = [-0.0_f64, 0.0_f64, f64::NAN, 1.5_f64, -2.5_f64];
    let f: Float64Array = (0..n)
        .map(|i| {
            if i % 11 == 0 {
                None
            } else {
                Some(f_vals[i % f_vals.len()])
            }
        })
        .collect();
    let s: StringArray = (0..n)
        .map(|i| {
            if i % 17 == 0 {
                None
            } else {
                Some(format!("tag-{:02}", i % 10))
            }
        })
        .collect();
    let payload: Int32Array = (0..n as i32).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(k_rle),
            Arc::new(k_bp),
            Arc::new(f),
            Arc::new(s),
            Arc::new(payload),
        ],
    )
    .unwrap();

    let props = WriterProperties::builder()
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(true)
        .set_data_page_row_count_limit(128)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_max_row_group_row_count(Some(n))
        .build();
    let bytes = write_parquet_rgs_with_props(&[batch], props);
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    // Test single_hit (Eq), multi_hit (In / Range), NotEq with NULL/NaN, and
    // float ±0.0 preserving exact sign bits in output!
    let cases: Vec<(&str, Projection, Vec<Filter>)> = vec![
        (
            "single_hit_rle_filter_only",
            Projection::names(["payload"]),
            vec![Filter::Pred {
                target: ColumnTarget::Name("k_rle".into()),
                pred: ColumnPred::Eq(ScalarValue::Int32(3)),
                null_allowed: false,
            }],
        ),
        (
            "single_hit_bp_filter_and_output",
            Projection::All,
            vec![Filter::Pred {
                target: ColumnTarget::Name("k_bp".into()),
                pred: ColumnPred::Eq(ScalarValue::Int32(5)),
                null_allowed: false,
            }],
        ),
        (
            "multi_hit_in_utf8_filter_only",
            Projection::names(["payload"]),
            vec![Filter::Pred {
                target: ColumnTarget::Name("s".into()),
                pred: ColumnPred::In(Arc::from([
                    sv_str("tag-01"),
                    sv_str("tag-05"),
                    sv_str("tag-09"),
                ])),
                null_allowed: false,
            }],
        ),
        (
            "float_eq_zero_preserves_neg_zero_and_excludes_nan",
            Projection::names(["f", "payload"]),
            vec![Filter::Pred {
                target: ColumnTarget::Name("f".into()),
                pred: ColumnPred::Eq(ScalarValue::Float64(0.0)),
                null_allowed: false,
            }],
        ),
        (
            "float_not_eq_zero_keeps_nan_filter_only",
            Projection::names(["payload"]),
            vec![Filter::Pred {
                target: ColumnTarget::Name("f".into()),
                pred: ColumnPred::NotEq(ScalarValue::Float64(0.0)),
                null_allowed: false,
            }],
        ),
        (
            "dict_zero_match_with_null_allowed_true",
            Projection::names(["payload"]),
            vec![Filter::Pred {
                target: ColumnTarget::Name("s".into()),
                pred: ColumnPred::Eq(sv_str("not-in-dict")),
                null_allowed: true,
            }],
        ),
    ];

    for (label, proj, filters) in cases {
        let query = ReferenceQuery {
            projection: proj,
            filters,
            ..Default::default()
        };
        assert_matches_reference(&bytes, &meta, &query, &[64, 199, 512], label);
    }

    // Explicitly verify `-0.0` sign bit preservation in output for `f == 0.0`.
    let zero_batches: Vec<RecordBatch> = ParquetReader::from_metadata(
        bytes.clone(),
        meta.clone(),
        ReadOptions::new()
            .with_projection(Projection::names(["f"]))
            .with_batch_size(97)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_filter(Filter::Pred {
                target: ColumnTarget::Name("f".into()),
                pred: ColumnPred::Eq(ScalarValue::Float64(0.0)),
                null_allowed: false,
            }),
    )
    .unwrap()
    .map(Result::unwrap)
    .collect();
    let mut neg_zeros = 0usize;
    let mut pos_zeros = 0usize;
    for b in &zero_batches {
        let arr = b.column(0).as_any().downcast_ref::<Float64Array>().unwrap();
        for i in 0..arr.len() {
            let bits = arr.value(i).to_bits();
            if bits == (-0.0_f64).to_bits() {
                neg_zeros += 1;
            } else if bits == (0.0_f64).to_bits() {
                pos_zeros += 1;
            } else {
                panic!("unexpected float value {}", arr.value(i));
            }
        }
    }
    assert!(neg_zeros > 0 && pos_zeros > 0);

    // 2. ArrayFilter evaluated ONCE on dictionary across 16 windows (64 rows
    //    each) for BOTH FilterOnly and FilterAndOutput!
    struct CountingStringEval {
        calls: Arc<AtomicU64>,
        null_matches: bool,
    }
    impl ArrayFilter for CountingStringEval {
        fn passes_null(&self) -> bool {
            self.null_matches
        }
        fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let s = values.as_any().downcast_ref::<StringArray>().unwrap();
            Ok((0..s.len())
                .map(|i| Some(!s.is_null(i) && (s.value(i) == "tag-02" || s.value(i) == "tag-07")))
                .collect())
        }
    }

    for (label, proj, null_matches) in [
        (
            "col_eval_filter_only",
            Projection::names(["payload"]),
            false,
        ),
        ("col_eval_filter_and_output", Projection::All, true),
    ] {
        let calls = Arc::new(AtomicU64::new(0));
        let filter = Filter::Column {
            target: ColumnTarget::Name("s".into()),
            filter: Arc::new(CountingStringEval {
                calls: Arc::clone(&calls),
                null_matches,
            }),
        };
        let expected = evaluate_file(
            &bytes,
            &meta,
            &ReferenceQuery {
                projection: proj.clone(),
                filters: vec![filter.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        calls.store(0, Ordering::SeqCst);

        let actual: Vec<RecordBatch> = ParquetReader::from_metadata(
            bytes.clone(),
            meta.clone(),
            ReadOptions::new()
                .with_projection(proj)
                .with_batch_size(64)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(filter),
        )
        .unwrap()
        .map(Result::unwrap)
        .collect();
        assert_batches_eq_exact(&actual, &expected.batches, label);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "{label}: ArrayFilter must run once on the dictionary, not per window"
        );
    }

    // 3. ArrayFilter on Arrow DataType::Dictionary(Int32, Utf8) target falls
    //    back so evaluators downcasting to DictionaryArray<Int32Type> work.
    struct DictArrayExpectingEval;
    impl ArrayFilter for DictArrayExpectingEval {
        fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
            let dict = values
                .as_any()
                .downcast_ref::<DictionaryArray<arrow_array::types::Int32Type>>()
                .expect("evaluator must receive DictionaryArray<Int32Type>");
            let vals = dict
                .values()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            Ok((0..dict.len())
                .map(|i| {
                    if dict.is_null(i) {
                        Some(false)
                    } else {
                        Some(vals.value(dict.keys().value(i) as usize) == "tag-03")
                    }
                })
                .collect())
        }
    }
    let req_schema = schema_of(vec![
        Field::new(
            "s",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ),
        Field::new("payload", DataType::Int32, false),
    ]);
    let dict_meta = meta.with_requested_schema(req_schema).unwrap();
    let dict_eval_batches: Vec<RecordBatch> = ParquetReader::from_metadata(
        bytes.clone(),
        dict_meta,
        ReadOptions::new()
            .with_projection(Projection::names(["payload"]))
            .with_batch_size(128)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_filter(Filter::Column {
                target: ColumnTarget::Name("s".into()),
                filter: Arc::new(DictArrayExpectingEval),
            }),
    )
    .unwrap()
    .map(Result::unwrap)
    .collect();
    let expected_tag3 = evaluate_file(
        &bytes,
        &meta,
        &ReferenceQuery {
            projection: Projection::names(["payload"]),
            filters: vec![Filter::Pred {
                target: ColumnTarget::Name("s".into()),
                pred: ColumnPred::Eq(sv_str("tag-03")),
                null_allowed: false,
            }],
            ..Default::default()
        },
    )
    .unwrap();
    assert_batches_eq_exact(
        &dict_eval_batches,
        &expected_tag3.batches,
        "array_evaluator_on_arrow_dictionary_target",
    );

    // 4. Utf8Mode::Replace reflects post-replacement UTF-8 dictionary values.
    let bin_schema = schema_of(vec![
        Field::new("txt", DataType::Binary, true),
        Field::new("id", DataType::Int32, false),
    ]);
    let mut bin_builder = arrow_array::builder::BinaryBuilder::new();
    for i in 0..256usize {
        match i % 4 {
            0 => bin_builder.append_null(),
            1 => bin_builder.append_value(b"good"),
            2 => bin_builder.append_value(b"bad\xffval"),
            _ => bin_builder.append_value(b"other"),
        }
    }
    let bin_batch = RecordBatch::try_new(
        Arc::clone(&bin_schema),
        vec![
            Arc::new(bin_builder.finish()),
            Arc::new((0..256i32).collect::<Int32Array>()),
        ],
    )
    .unwrap();
    let bin_props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .set_data_page_row_count_limit(64)
        .set_statistics_enabled(EnabledStatistics::None)
        .build();
    let bin_bytes = write_parquet_rgs_with_props(std::slice::from_ref(&bin_batch), bin_props);
    // Mark `txt` as LogicalType::String in the footer so Utf8Mode::Replace runs.
    let utf8_bad_bytes = rewrite_footer(&bin_bytes, |file_meta, _| {
        let mut fields = file_meta.schema_descr().root().fields().to_vec();
        fields[0] = SchemaType::Primitive(Arc::new(
            PrimitiveType::builder("txt", PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(LogicalType::String)
                .with_converted_type(ConvertedType::UTF8)
                .build()
                .unwrap(),
        ));
        let root = GroupType::builder(file_meta.schema_descr().root().name())
            .with_fields(fields)
            .build()
            .unwrap();
        file_meta.set_schema_descr(Arc::new(SchemaDescriptor::new(root)));
    });
    let replace_cfg =
        OpenOptions::new().with_schema(SchemaOptions::new().with_utf8_mode(Utf8Mode::Replace));
    let replace_meta = ParquetReader::open_metadata(&utf8_bad_bytes, replace_cfg.clone()).unwrap();
    let replace_filter = Filter::Pred {
        target: ColumnTarget::Name("txt".into()),
        pred: ColumnPred::Eq(sv_str("bad\u{FFFD}val")),
        null_allowed: false,
    };
    for proj in [Projection::names(["id"]), Projection::All] {
        let query = ReferenceQuery {
            projection: proj,
            filters: vec![replace_filter.clone()],
            ..Default::default()
        };
        assert_matches_reference(
            &utf8_bad_bytes,
            &replace_meta,
            &query,
            &[32, 100],
            "utf8_replace_dict_filter",
        );
    }

    // 4b. `ColumnPred::Like` under `Utf8Mode::Replace` on both dictionary
    //     and PLAIN encodings must match post-replacement U+FFFD characters.
    let plain_bin_props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(64)
        .set_statistics_enabled(EnabledStatistics::None)
        .build();
    let plain_bin_bytes = write_parquet_rgs_with_props(&[bin_batch], plain_bin_props);
    let utf8_bad_plain_bytes = rewrite_footer(&plain_bin_bytes, |file_meta, _| {
        let mut fields = file_meta.schema_descr().root().fields().to_vec();
        fields[0] = SchemaType::Primitive(Arc::new(
            PrimitiveType::builder("txt", PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(LogicalType::String)
                .with_converted_type(ConvertedType::UTF8)
                .build()
                .unwrap(),
        ));
        let root = GroupType::builder(file_meta.schema_descr().root().name())
            .with_fields(fields)
            .build()
            .unwrap();
        file_meta.set_schema_descr(Arc::new(SchemaDescriptor::new(root)));
    });
    let plain_replace_meta =
        ParquetReader::open_metadata(&utf8_bad_plain_bytes, replace_cfg).unwrap();
    for (label, bytes, meta) in [
        ("dict", &utf8_bad_bytes, &replace_meta),
        ("plain", &utf8_bad_plain_bytes, &plain_replace_meta),
    ] {
        for (pat, negated) in [
            (b"bad_val".as_slice(), false),
            (b"%_val".as_slice(), false),
            ("bad\u{FFFD}%".as_bytes(), false),
            ("%\u{FFFD}%".as_bytes(), false),
            (b"bad_val".as_slice(), true),
        ] {
            let query = ReferenceQuery {
                projection: Projection::All,
                filters: vec![Filter::Pred {
                    target: ColumnTarget::Name("txt".into()),
                    pred: ColumnPred::Like {
                        pattern: Bytes::copy_from_slice(pat),
                        escape: Some(b'\\'),
                        negated,
                    },
                    null_allowed: false,
                }],
                ..Default::default()
            };
            assert_matches_reference(
                bytes,
                meta,
                &query,
                &[32, 100],
                &format!("utf8_replace_like_{label}_neg{negated}"),
            );
        }
    }
}

#[test]
fn dict_mixed_rle_dictionary_and_plain_fallback_chunk() {
    use par1_format::page_header::{PageHeaderOptions, PageKind, decode_page_header};
    use par1_format::types::Encoding as FmtEncoding;

    // Small dictionary page size limit forces early pages in RLE_DICTIONARY and
    // later pages in the same column chunk to fall back to PLAIN.
    let n = 1024usize;
    let schema = schema_of(vec![
        Field::new("s", DataType::Utf8, true),
        Field::new("id", DataType::Int32, false),
    ]);
    let s: StringArray = (0..n)
        .map(|i| {
            if i % 19 == 0 {
                None
            } else if i < 256 {
                // Low cardinality -> stays in dictionary for initial pages.
                Some(format!("small-{}", i % 4))
            } else {
                // High cardinality -> overflows tiny dictionary limit -> PLAIN pages.
                Some(format!("unique-value-{i:06}-{}", "x".repeat(24)))
            }
        })
        .collect();
    let id: Int32Array = (0..n as i32).collect();
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(s), Arc::new(id)]).unwrap();

    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .set_dictionary_page_size_limit(256)
        .set_data_page_row_count_limit(64)
        .set_data_page_size_limit(1024)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_max_row_group_row_count(Some(n))
        .build();
    let bytes = write_parquet_rgs_with_props(&[batch], props);

    // Verify the chunk actually contains BOTH dictionary-encoded and PLAIN data pages!
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();
    let cc = meta.parquet_metadata().row_groups()[0].column(0);
    let start = cc
        .dictionary_page_offset()
        .map_or_else(|| cc.data_page_offset(), |d| d.min(cc.data_page_offset()))
        as usize;
    let end = start + cc.total_compressed_size() as usize;
    let mut pos = start;
    let mut dict_pages = 0usize;
    let mut plain_pages = 0usize;
    while pos < end {
        let (hdr, hdr_len) =
            decode_page_header(&bytes[pos..end], &PageHeaderOptions::new()).unwrap();
        match hdr.kind {
            PageKind::DataPage(v1) => match v1.encoding.known() {
                Some(FmtEncoding::RLE_DICTIONARY | FmtEncoding::PLAIN_DICTIONARY) => {
                    dict_pages += 1
                }
                Some(FmtEncoding::PLAIN) => plain_pages += 1,
                _ => {}
            },
            PageKind::DataPageV2(v2) => match v2.encoding.known() {
                Some(FmtEncoding::RLE_DICTIONARY | FmtEncoding::PLAIN_DICTIONARY) => {
                    dict_pages += 1
                }
                Some(FmtEncoding::PLAIN) => plain_pages += 1,
                _ => {}
            },
            _ => {}
        }
        pos += hdr_len + hdr.compressed_size;
    }
    assert!(
        dict_pages > 0 && plain_pages > 0,
        "expected mixed dict + plain chunk, got dict={dict_pages}, plain={plain_pages}"
    );

    // Test predicates hitting dict pages only, plain pages only, and both,
    // with window sizes straddling the dict -> plain page boundary.
    let filters = vec![
        Filter::Pred {
            target: ColumnTarget::Name("s".into()),
            pred: ColumnPred::In(Arc::from([
                sv_str("small-2"),
                sv_str(&format!("unique-value-000500-{}", "x".repeat(24))),
            ])),
            null_allowed: false,
        },
        Filter::Pred {
            target: ColumnTarget::Name("s".into()),
            pred: ColumnPred::Eq(sv_str(&format!("unique-value-000777-{}", "x".repeat(24)))),
            null_allowed: false,
        },
        Filter::Column {
            target: ColumnTarget::Name("s".into()),
            filter: Arc::new(TracingArrayFilter {
                tag: "mixed",
                trace: Arc::new(Mutex::new(Vec::new())),
                null_matches: true,
                predicate: |arr| {
                    let s = arr.as_any().downcast_ref::<StringArray>().unwrap();
                    (0..s.len())
                        .map(|i| {
                            Some(
                                !s.is_null(i)
                                    && (s.value(i) == "small-1" || s.value(i).contains("000600")),
                            )
                        })
                        .collect()
                },
            }),
        },
    ];

    for (idx, filter) in filters.into_iter().enumerate() {
        for proj in [Projection::names(["id"]), Projection::All] {
            let query = ReferenceQuery {
                projection: proj,
                filters: vec![filter.clone()],
                ..Default::default()
            };
            assert_matches_reference(
                &bytes,
                &meta,
                &query,
                &[100, 300, 1024],
                &format!("mixed_dict_plain_{idx}"),
            );
        }
    }
}

#[test]
fn dict_lossy_unused_entry_falls_back_without_error() {
    use par1_format::schema::{GroupType, PrimitiveType};

    // Physical INT64 annotated as DECIMAL(9, 2), requested as Decimal32(9, 2).
    // Rows 0..128 hold in-range values (100, 200); rows 128..256 hold an
    // overflowing i64 value (i32::MAX + 500) that lives in the dictionary page.
    // Reading only rows 0..128 via RowSelection must NOT fail on the unused
    // overflowing dictionary entry!
    let n = 256usize;
    let schema = schema_of(vec![
        Field::new("dec", DataType::Int64, true),
        Field::new("id", DataType::Int32, false),
    ]);
    let dec: Int64Array = (0..n)
        .map(|i| {
            if i % 13 == 0 {
                None
            } else if i < 128 {
                Some(if i % 2 == 0 { 100 } else { 200 })
            } else {
                Some(i64::from(i32::MAX) + 500)
            }
        })
        .collect();
    let id: Int32Array = (0..n as i32).collect();
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(dec), Arc::new(id)]).unwrap();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .set_data_page_row_count_limit(64)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_max_row_group_row_count(Some(n))
        .build();
    let raw_bytes = write_parquet_rgs_with_props(&[batch], props);

    // Annotate physical INT64 column `dec` as DECIMAL(9, 2).
    let dec_bytes = rewrite_footer(&raw_bytes, |file_meta, _| {
        let mut fields = file_meta.schema_descr().root().fields().to_vec();
        fields[0] = SchemaType::Primitive(Arc::new(
            PrimitiveType::builder("dec", PhysicalType::INT64)
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(LogicalType::Decimal(DecimalType {
                    precision: 9,
                    scale: 2,
                }))
                .with_converted_type(ConvertedType::DECIMAL)
                .with_precision(9)
                .with_scale(2)
                .build()
                .unwrap(),
        ));
        let root = GroupType::builder(file_meta.schema_descr().root().name())
            .with_fields(fields)
            .build()
            .unwrap();
        file_meta.set_schema_descr(Arc::new(SchemaDescriptor::new(root)));
    });

    let base_meta = ParquetReader::open_metadata(&dec_bytes, OpenOptions::default()).unwrap();
    let req_schema = schema_of(vec![
        Field::new("dec", DataType::Decimal32(9, 2), true),
        Field::new("id", DataType::Int32, false),
    ]);
    let meta = base_meta.with_requested_schema(req_schema).unwrap();

    // Selecting only rows 0..128 (none of which select the overflowing dict entry)
    // with a filter on `dec == 100` succeeds without failing on the unused
    // overflowing entry, and matches exact expected rows (and matches reading
    // with dictionary_pages disabled).
    let sel = RowSelection::from_ranges(n, std::iter::once(0..128));
    let filter = Filter::Pred {
        target: ColumnTarget::Name("dec".into()),
        pred: ColumnPred::Eq(ScalarValue::Int128(100)),
        null_allowed: false,
    };
    let expected_ids: Vec<i32> = (0..128i32).filter(|&i| i % 13 != 0 && i % 2 == 0).collect();
    let expected_dec: Decimal32Array = expected_ids
        .iter()
        .map(|_| Some(100i32))
        .collect::<Decimal32Array>()
        .with_precision_and_scale(9, 2)
        .unwrap();
    let expected_all = RecordBatch::try_new(
        schema_of(vec![
            Field::new("dec", DataType::Decimal32(9, 2), true),
            Field::new("id", DataType::Int32, false),
        ]),
        vec![
            Arc::new(expected_dec),
            Arc::new(Int32Array::from(expected_ids.clone())),
        ],
    )
    .unwrap();
    let expected_id_only = RecordBatch::try_new(
        schema_of(vec![Field::new("id", DataType::Int32, false)]),
        vec![Arc::new(Int32Array::from(expected_ids))],
    )
    .unwrap();

    for (label, proj, expected_batch) in [
        (
            "lossy_filter_only",
            Projection::names(["id"]),
            &expected_id_only,
        ),
        ("lossy_filter_and_output", Projection::All, &expected_all),
    ] {
        for bs in [32usize, 128] {
            let actual: Vec<RecordBatch> = ParquetReader::from_metadata(
                dec_bytes.clone(),
                meta.clone(),
                ReadOptions::new()
                    .with_projection(proj.clone())
                    .with_row_group_specs(vec![RowGroupSpec::all(0).with_selection(sel.clone())])
                    .with_batch_size(bs)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_filter(filter.clone()),
            )
            .unwrap()
            .map(Result::unwrap)
            .collect();
            assert_batches_eq_exact(
                &actual,
                std::slice::from_ref(expected_batch),
                &format!("{label}_bs{bs}"),
            );
        }
    }

    // Reading rows that DO reference the overflowing entry (128..256) still fails.
    let err = ParquetReader::from_metadata(
        dec_bytes,
        meta,
        ReadOptions::new()
            .with_projection(Projection::All)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_filter(filter),
    )
    .unwrap()
    .collect::<Result<Vec<_>>>()
    .unwrap_err();
    assert!(
        err.to_string().contains("does not fit a 32-bit decimal"),
        "expected overflow error when reading overflowing rows, got {err:?}"
    );
}

#[test]
fn dictionary_dynamic_filter_observes_tightening_during_snapshot() {
    #[derive(Default)]
    struct TightenDuringSnapshot {
        reads_until_tightening: AtomicU64,
        generation: AtomicU64,
    }

    impl DynamicFilter for TightenDuringSnapshot {
        fn generation(&self) -> u64 {
            let previous = self.generation.load(Ordering::SeqCst);
            let countdown = self.reads_until_tightening.load(Ordering::SeqCst);
            if countdown != 0 && self.reads_until_tightening.fetch_sub(1, Ordering::SeqCst) == 1 {
                // The generation sample is already taken. Publish the tighter
                // predicate before the decoder can ask for current().
                self.generation.store(previous + 1, Ordering::SeqCst);
            }
            previous
        }

        fn current(&self) -> Option<ColumnPred> {
            Some(if self.generation.load(Ordering::SeqCst) == 0 {
                ColumnPred::In(Arc::from([ScalarValue::Int32(1), ScalarValue::Int32(2)]))
            } else {
                ColumnPred::Eq(ScalarValue::Int32(2))
            })
        }
    }

    let schema = schema_of(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("payload", DataType::Int32, false),
    ]);
    let payload: Int32Array = (0..384).collect();
    let keys: Int32Array = (0..384).map(|i| if i < 128 { 1 } else { i % 4 }).collect();
    let batch = RecordBatch::try_new(schema, vec![Arc::new(keys), Arc::new(payload)]).unwrap();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .set_data_page_row_count_limit(128)
        .set_statistics_enabled(EnabledStatistics::None)
        .build();
    let bytes = write_parquet_rgs_with_props(&[batch], props);
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    let run = |dictionary_pages| {
        let source = Arc::new(TightenDuringSnapshot::default());
        let mut pruning = PruningOptions::DECODE_ONLY;
        pruning.dictionary_pages = dictionary_pages;
        let mut dec = FileDecoder::try_new(
            meta.clone(),
            ReadOptions::new()
                .with_projection(Projection::names(["payload"]))
                .with_batch_size(128)
                .with_fetch_policy(FetchPolicy::RowGroup)
                .with_filter_order(FilterOrder::Fixed)
                .with_pruning(pruning)
                .with_filter(Filter::Dynamic {
                    target: ColumnTarget::Name("k".into()),
                    source: Arc::clone(&source) as Arc<dyn DynamicFilter>,
                }),
        )
        .unwrap();
        let mut rg = loop {
            match dec.poll_row_group().unwrap() {
                PollDecode::Ready(rg) => break rg,
                PollDecode::NeedIo => answer_io(&mut dec, &bytes),
                other => panic!("unexpected {other:?}"),
            }
        };
        let payloads = |batch: &RecordBatch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        };
        let first = payloads(&rg.next().unwrap().unwrap());
        assert_eq!(first, (0..128).collect::<Vec<_>>());
        // With dictionary evaluation, this first window used to prime the old
        // mask. Tighten on the next window's second generation read (after
        // the pre-window adaptive check, just before reading the predicate).
        source.reads_until_tightening.store(2, Ordering::SeqCst);
        let remaining: Vec<_> = rg.flat_map(|batch| payloads(&batch.unwrap())).collect();
        assert_eq!(source.generation.load(Ordering::SeqCst), 1);
        remaining
    };
    let expected: Vec<_> = (128..384).filter(|i| i % 4 == 2).collect();
    let enabled = run(true);
    assert_eq!(enabled, expected);
    assert_eq!(enabled, run(false));
}

#[test]
fn dynamic_filter_generation_bump_and_dictionary_budget_fail_open() {
    let n = 512usize;
    let schema = schema_of(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("payload", DataType::Int32, false),
    ]);
    let k: Int32Array = (0..n).map(|i| (i % 4) as i32).collect();
    let payload: Int32Array = (0..n as i32).collect();
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(k), Arc::new(payload)]).unwrap();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .set_data_page_row_count_limit(128)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_max_row_group_row_count(Some(n))
        .build();
    let bytes = write_parquet_rgs_with_props(&[batch], props);
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    // A) DynamicFilter uses the current predicate on each window.
    let dyn_src = MutableDynamicFilter::new(Some(ColumnPred::Eq(ScalarValue::Int32(1))));
    let mut dec = FileDecoder::try_new(
        meta.clone(),
        ReadOptions::new()
            .with_projection(Projection::All)
            .with_batch_size(32)
            .with_window_bytes(512)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_filter(Filter::Dynamic {
                target: ColumnTarget::Name("k".into()),
                source: Arc::clone(&dyn_src) as Arc<dyn DynamicFilter>,
            }),
    )
    .unwrap();
    let mut rg = loop {
        match dec.poll_row_group().unwrap() {
            PollDecode::Ready(rg) => break rg,
            PollDecode::NeedIo => answer_io(&mut dec, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    };
    let b0 = rg.next().unwrap().unwrap();
    let k0 = b0.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert!(!k0.is_empty());
    assert!(k0.values().iter().all(|&v| v == 1));

    // Bump generation 0 -> 1 to `k == 2`: the next window uses the new input.
    dyn_src.set(Some(ColumnPred::Eq(ScalarValue::Int32(2))));
    let b1 = rg.next().unwrap().unwrap();
    let k1 = b1.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert!(!k1.is_empty());
    assert!(k1.values().iter().all(|&v| v == 2));

    // Bump generation 1 -> 2 to `k == 999` (0 matches): remaining pages yield 0 rows.
    dyn_src.set(Some(ColumnPred::Eq(ScalarValue::Int32(999))));
    let rem_rows: usize = rg.map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(rem_rows, 0);

    // B) DictionaryMemoryBudget fail-open when prefetch_bytes == 0: falls back
    //    to row-level evaluation and matches reference_eval.
    struct CountingIntEval(Arc<AtomicU64>);
    impl ArrayFilter for CountingIntEval {
        fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
            self.0.fetch_add(1, Ordering::SeqCst);
            let ints = values.as_any().downcast_ref::<Int32Array>().unwrap();
            Ok((0..ints.len()).map(|i| Some(ints.value(i) == 3)).collect())
        }
    }
    let calls = Arc::new(AtomicU64::new(0));
    let filter = Filter::Column {
        target: ColumnTarget::Name("k".into()),
        filter: Arc::new(CountingIntEval(Arc::clone(&calls))),
    };
    let expected = evaluate_file(
        &bytes,
        &meta,
        &ReferenceQuery {
            projection: Projection::names(["payload"]),
            filters: vec![filter.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    calls.store(0, Ordering::SeqCst);

    let actual: Vec<RecordBatch> = ParquetReader::from_metadata(
        bytes,
        meta,
        ReadOptions::new()
            .with_projection(Projection::names(["payload"]))
            .with_batch_size(64)
            .with_prefetch_bytes(0)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_filter(filter),
    )
    .unwrap()
    .map(Result::unwrap)
    .collect();
    assert_batches_eq_exact(&actual, &expected.batches, "dict_budget_zero_fail_open");
    assert!(
        calls.load(Ordering::SeqCst) > 1,
        "prefetch_bytes=0 must disable dictionary caching and fall back to per-window eval"
    );
}

#[cfg(feature = "snap")]
#[test]
fn reads_nulls_only_bypasses_required_and_v2_pages_and_matches_reference() {
    use par1_arrow::writer::{
        Compression as WCompression, DataPageVersion as WVer, StatisticsLevel as WStats,
        WriteOptions as WOpts,
    };

    // 1. Required column (max_def == 0) with SNAPPY + CRC: corrupt EVERY data
    //    page body of `req_col` and run FilterOnly IsNull & IsNotNull with
    //    verify_checksums(true). Both must succeed with 0 decompression and
    //    pages_skipped == num_data_pages!
    let n = 512usize;
    let req_schema = schema_of(vec![
        Field::new("req_col", DataType::Utf8, false),
        Field::new("payload", DataType::Int32, false),
    ]);
    let req_col: StringArray = (0..n).map(|i| Some(format!("req-val-{i:04}"))).collect();
    let payload: Int32Array = (0..n as i32).collect();
    let req_batch = RecordBatch::try_new(
        Arc::clone(&req_schema),
        vec![Arc::new(req_col), Arc::new(payload)],
    )
    .unwrap();
    let req_props = WOpts::new()
        .with_compression(WCompression::SNAPPY)
        .with_dictionary(false)
        .with_page_checksums(true)
        .with_data_page_rows(128)
        .with_statistics(WStats::None)
        .with_max_row_group_rows(Some(n));
    let req_clean = write_par1_rgs_with_props(&[req_batch], req_props);
    let (req_corrupt, req_pages) = corrupt_column_data_pages(&req_clean, 0, |_, _| true);
    assert!(req_pages >= 4);

    let req_clean_meta = ParquetReader::open_metadata(&req_clean, OpenOptions::default()).unwrap();
    let req_corrupt_meta =
        ParquetReader::open_metadata(&req_corrupt, OpenOptions::default()).unwrap();
    for (pred, expect_rows) in [(ColumnPred::IsNull, 0usize), (ColumnPred::IsNotNull, n)] {
        let filter = Filter::Pred {
            target: ColumnTarget::Name("req_col".into()),
            pred: pred.clone(),
            null_allowed: false,
        };
        let expected = evaluate_file(
            &req_clean,
            &req_clean_meta,
            &ReferenceQuery {
                projection: Projection::names(["payload"]),
                filters: vec![filter.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        let dec = FileDecoder::try_new(
            req_corrupt_meta.clone(),
            ReadOptions::new()
                .with_projection(Projection::names(["payload"]))
                .with_batch_size(97)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(true)
                .with_filter(filter),
        )
        .unwrap();
        let (batches, _, metrics) = run_poll_batch(dec, &req_corrupt);
        assert_batches_eq_exact(&batches, &expected.batches, "reads_nulls_only_required");
        let got_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(got_rows, expect_rows);
        assert!(
            metrics.pages_skipped >= req_pages as u64,
            "required nulls-only fast path must skip all {req_pages} pages: {metrics:?}"
        );
        if expect_rows == 0 {
            assert_eq!(metrics.pages_decompressed, 0);
        }
    }

    // 2. Data Page V2 optional column with 3 distinct page patterns:
    //    - Page 0 (rows 0..128): 0 nulls (num_nulls == 0) -> bypassed without decompression/CRC!
    //    - Page 1 (rows 128..256): all nulls (num_nulls == 128) -> bypassed without decompression/CRC!
    //    - Page 2 (rows 256..384): mixed nulls -> PageStage::LevelsOpened (0 value decompression!)
    let v2_n = 384usize;
    let opt_schema = schema_of(vec![
        Field::new("opt_col", DataType::Utf8, true),
        Field::new("payload", DataType::Int32, false),
    ]);
    let opt_col: StringArray = (0..v2_n)
        .map(|i| {
            if i < 128 {
                Some(format!("nonnull-p0-{i:04}-{}", "a".repeat(32)))
            } else if i < 256 || i % 3 == 0 {
                None
            } else {
                Some(format!("mixed-p2-{i:04}-{}", "b".repeat(32)))
            }
        })
        .collect();
    let v2_payload: Int32Array = (0..v2_n as i32).collect();
    let v2_batch = RecordBatch::try_new(
        Arc::clone(&opt_schema),
        vec![Arc::new(opt_col), Arc::new(v2_payload)],
    )
    .unwrap();
    let v2_props = WOpts::new()
        .with_data_page_version(WVer::V2)
        .with_compression(WCompression::SNAPPY)
        .with_dictionary(false)
        .with_page_checksums(true)
        .with_data_page_rows(128)
        .with_statistics(WStats::None)
        .with_max_row_group_rows(Some(v2_n));
    let v2_clean = write_par1_rgs_with_props(std::slice::from_ref(&v2_batch), v2_props);

    // Corrupt pages 0 (num_nulls == 0) and 1 (num_nulls == 128) of `opt_col`,
    // leaving page 2 (mixed) intact.
    let (v2_corrupt, v2_corrupted_count) = corrupt_column_data_pages(&v2_clean, 0, |ord, hdr| {
        if let par1_format::page_header::PageKind::DataPageV2(v2) = hdr.kind {
            if ord == 0 {
                assert_eq!(v2.num_nulls, Some(0));
                return true;
            }
            if ord == 1 {
                assert_eq!(v2.num_nulls, Some(v2.num_values));
                return true;
            }
        }
        false
    });
    assert_eq!(v2_corrupted_count, 2);

    let v2_clean_meta = ParquetReader::open_metadata(&v2_clean, OpenOptions::default()).unwrap();
    let v2_corrupt_meta =
        ParquetReader::open_metadata(&v2_corrupt, OpenOptions::default()).unwrap();
    for (label, pred) in [
        ("v2_is_null", ColumnPred::IsNull),
        ("v2_is_not_null", ColumnPred::IsNotNull),
    ] {
        let filter = Filter::Pred {
            target: ColumnTarget::Name("opt_col".into()),
            pred,
            null_allowed: false,
        };
        let expected = evaluate_file(
            &v2_clean,
            &v2_clean_meta,
            &ReferenceQuery {
                projection: Projection::None,
                filters: vec![filter.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        // Projection::None with opt_col as FilterOnly: opt_col MUST decompress 0
        // pages (pages 0 & 1 skipped whole, page 2 reads V2 uncompressed levels only)!
        let dec = FileDecoder::try_new(
            v2_corrupt_meta.clone(),
            ReadOptions::new()
                .with_projection(Projection::None)
                .with_batch_size(70)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(true)
                .with_filter(filter.clone()),
        )
        .unwrap();
        let (batches, _, metrics) = run_poll_batch(dec, &v2_corrupt);
        assert_batches_eq_exact(&batches, &expected.batches, label);
        assert_eq!(
            metrics.pages_decompressed, 0,
            "{label}: V2 nulls-only fast path must decompress 0 pages (got {metrics:?})"
        );
        assert_eq!(
            metrics.pages_skipped, 2,
            "{label}: V2 pages 0 and 1 must be counted in pages_skipped (got {metrics:?})"
        );

        // Also check with Projection::names(["payload"]) across straddling windows.
        let expected_payload = evaluate_file(
            &v2_clean,
            &v2_clean_meta,
            &ReferenceQuery {
                projection: Projection::names(["payload"]),
                filters: vec![filter.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        for bs in [50usize, 128, 200] {
            let dec = FileDecoder::try_new(
                v2_corrupt_meta.clone(),
                ReadOptions::new()
                    .with_projection(Projection::names(["payload"]))
                    .with_batch_size(bs)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_verify_checksums(true)
                    .with_filter(filter.clone()),
            )
            .unwrap();
            let (batches, _, _) = run_poll_batch(dec, &v2_corrupt);
            assert_batches_eq_exact(
                &batches,
                &expected_payload.batches,
                &format!("{label}_payload_bs{bs}"),
            );
        }
    }

    // 3. Data Page V1 optional column with mixed nulls: deferred value skips
    //    match reference_eval across page-straddling windows.
    let v1_props = WOpts::new()
        .with_data_page_version(WVer::V1)
        .with_compression(WCompression::SNAPPY)
        .with_dictionary(false)
        .with_data_page_rows(128)
        .with_statistics(WStats::None)
        .with_max_row_group_rows(Some(v2_n));
    let v1_bytes = write_par1_rgs_with_props(&[v2_batch], v1_props);
    let v1_meta = ParquetReader::open_metadata(&v1_bytes, OpenOptions::default()).unwrap();
    for (label, pred) in [
        ("v1_is_null", ColumnPred::IsNull),
        ("v1_is_not_null", ColumnPred::IsNotNull),
    ] {
        let query = ReferenceQuery {
            projection: Projection::names(["payload"]),
            filters: vec![Filter::Pred {
                target: ColumnTarget::Name("opt_col".into()),
                pred,
                null_allowed: false,
            }],
            ..Default::default()
        };
        assert_matches_reference(&v1_bytes, &v1_meta, &query, &[47, 128, 300], label);
    }
}
